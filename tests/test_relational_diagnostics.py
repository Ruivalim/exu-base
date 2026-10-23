"""The relational diagnostic generator: its oracles, its pairs and what it must not leak."""

from __future__ import annotations

import copy
import hashlib
import importlib.util
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import pytest
from helpers import FakeTokenizer, tiny_decoder_tokenizer, truncation_problems

from exu import DecoderSequenceBuilder, SequenceBuilder, SequenceConfig, TrainingExample, load_jsonl

SCRIPT = Path(__file__).parents[1] / "scripts" / "generate_relational_diagnostics.py"
spec = importlib.util.spec_from_file_location("generate_relational_diagnostics", SCRIPT)
relational = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = relational  # dataclasses resolve their annotations through it
spec.loader.exec_module(relational)

# Four pairs per family and split walk the whole pair-type pattern once.
SMALL = {"train": 4, "validation": 4, "test": 4}


@pytest.fixture(scope="module")
def sample() -> list[dict]:
    return relational.generate(relational.DEFAULT_SEED, SMALL)


@pytest.fixture(scope="module")
def full() -> list[dict]:
    return relational.generate()


def pairs_of(records: list[dict]) -> dict[str, list[dict]]:
    cases: dict[str, list[dict]] = defaultdict(list)
    for record in records:
        cases[record["case_id"]].append(record)
    return cases


def first_pair(records: list[dict], pair_type: str, family: str | None = None) -> list[dict]:
    return next(
        copy.deepcopy(rows)
        for rows in pairs_of(records).values()
        if rows[0]["metadata"]["pair_type"] == pair_type
        and (family is None or rows[0]["family"] == family)
    )


def answer(record: dict) -> str:
    return record["question"]["options"][record["target"].index(1.0)]["name"]


def values_in_text(record: dict) -> dict[str, int]:
    """The numbers the model reads, parsed back out of the option texts."""
    return {
        option["name"]: int(re.search(r"\d+", option["description"]).group())
        for option in record["question"]["options"]
    }


# Counts.


def test_the_default_set_is_960_rows_in_480_pairs(full) -> None:
    counts = relational.counts(full)

    assert counts["rows"] == 960
    assert counts["pairs"] == 480
    assert counts["rows_by_split"] == {"test": 320, "train": 480, "validation": 160}
    for family in relational.FAMILIES:
        assert counts["pairs_by_family_and_split"][family] == {
            "test": 40,
            "train": 60,
            "validation": 20,
        }
    assert counts["pairs_by_type"]["generalization_control"] == 120
    assert counts["iia_counterexample_pairs"] == counts["pairs_by_type"]["relevant_set_change"]


def test_every_pair_is_two_rows_sharing_case_and_split(full) -> None:
    for case_id, rows in pairs_of(full).items():
        assert len(rows) == 2, case_id
        assert {row["split"] for row in rows} == {rows[0]["split"]}
        assert sorted(row["metadata"]["variant"] for row in rows) == ["a", "b"]


# Wrong oracle.


def test_median_oracle_on_known_examples() -> None:
    assert relational.median_answer({"a": 10, "b": 40, "c": 25}) == "c"
    assert relational.median_answer({"a": 5, "b": 1, "c": 9, "d": 7, "e": 3}) == "a"


def test_the_mean_counterexample_separates_median_from_mean() -> None:
    values = {"a": 1, "b": 2, "c": 3, "d": 4, "e": 100}

    assert relational.median_answer(values) == "c"
    assert relational.mean_nearest(values) == "d"


def test_median_oracle_refuses_an_even_count_or_a_tie() -> None:
    with pytest.raises(ValueError, match="odd"):
        relational.median_answer({"a": 1, "b": 2})
    with pytest.raises(ValueError, match="distinct"):
        relational.median_answer({"a": 1, "b": 1, "c": 2})


def test_proximity_oracles_on_known_examples() -> None:
    # Range 10..50, midpoint 30: 28 is nearer than 35.
    assert relational.midpoint_nearest({"a": 10, "b": 28, "c": 35, "d": 50}) == "b"
    # Adding 90 moves the midpoint to 50: now 35 is nearer than 28.
    assert relational.midpoint_nearest({"a": 10, "b": 28, "c": 35, "e": 90}) == "c"
    assert relational.nearest({"a": 10, "b": 28}, 12) == "a"
    with pytest.raises(ValueError, match="equally near"):
        relational.nearest({"a": 10, "b": 20}, 15)
    with pytest.raises(ValueError, match="equally near"):
        relational.nearest({"a": 10, "b": 21}, 15, margin=1)


def test_residual_route_on_known_examples() -> None:
    scopes = {"x": frozenset({"refunds", "invoices"}), "y": frozenset({"login"})}

    assert relational.residual_route("refunds", scopes, "desk") == "x"
    assert relational.residual_route("shipping", scopes, "desk") == "desk"
    contested = scopes | {"z": frozenset({"refunds"})}
    assert relational.residual_route("refunds", contested, "desk") == "desk"


def test_ordinal_level_is_inclusive_and_refuses_a_gap() -> None:
    bands = [(0, 9), (10, 19), (20, 29)]

    assert relational.ordinal_level(10, bands) == 1
    assert relational.ordinal_level(9, bands) == 0
    assert relational.ordinal_level(29, bands) == 2
    with pytest.raises(ValueError, match="0 bands"):
        relational.ordinal_level(30, bands)


def test_targets_follow_the_numbers_the_model_reads(full) -> None:
    """Re-derive every numeric target from the option text, not from the generator."""
    for record in full:
        family = record["family"]
        if family == "median":
            assert answer(record) == relational.median_answer(values_in_text(record))
        elif family == "proximity" and record["metadata"]["pair_type"] != "irrelevant_set_change":
            assert answer(record) == relational.midpoint_nearest(values_in_text(record))


def test_averaging_fails_every_median_counterexample(full) -> None:
    for rows in pairs_of(full).values():
        if rows[0]["family"] != "median" or rows[0]["metadata"]["pair_type"] != (
            "relevant_set_change"
        ):
            continue
        larger = max(rows, key=lambda row: len(row["target"]))
        assert relational.mean_nearest(values_in_text(larger)) != answer(larger)


# Leakage between splits.


def test_templates_are_reserved_to_one_split(full) -> None:
    seen: dict[str, set[str]] = defaultdict(set)
    for record in full:
        seen[record["metadata"]["template"]].add(record["split"])
    for template, splits in seen.items():
        assert splits == {relational.template_split(template)}, template


def test_held_out_templates_are_not_numeric_substitutions() -> None:
    def skeletons(template) -> set[str]:
        texts = [
            getattr(template, name, None)
            for name in (
                "instruction",
                "describe",
                "state",
                "fixed_instruction",
                "fixed_state",
                "ticket",
                "level",
            )
        ]
        return {relational.skeleton(text) for text in texts if text}

    for family in relational.FAMILIES:
        by_split: dict[str, set[str]] = defaultdict(set)
        for template in relational.TEMPLATES:
            if template.family == family:
                by_split[template.split] |= skeletons(template)
        assert not by_split["test"] & by_split["train"], family
        assert not by_split["validation"] & by_split["train"], family
        assert not by_split["test"] & by_split["validation"], family


def test_generated_instructions_do_not_cross_splits(full) -> None:
    by_split: dict[str, set[str]] = defaultdict(set)
    for record in full:
        by_split[record["split"]].add(relational.skeleton(record["question"]["instruction"]))
    assert not by_split["test"] & by_split["train"]
    assert not by_split["validation"] & by_split["train"]


def test_a_pair_split_across_partitions_is_reported(sample) -> None:
    records = copy.deepcopy(sample)
    records[1]["split"] = "test"

    problems = relational.validate_records(records)

    assert any("split" in problem for problem in problems)


# False counterexamples.


def test_generated_pairs_validate(full) -> None:
    assert relational.validate_records(full) == []


def test_a_changed_shared_text_is_not_a_counterexample(sample) -> None:
    first, second = first_pair(sample, "relevant_set_change")
    shared = answer(first)
    for option in second["question"]["options"]:
        if option["name"] == shared:
            option["description"] += " today"

    problems = relational.validate_pair(first, second)

    assert any("changed text" in problem for problem in problems)


def test_a_renamed_shared_candidate_is_not_a_counterexample(sample) -> None:
    first, second = first_pair(sample, "relevant_set_change")
    renamed = answer(first)
    for option in second["question"]["options"]:
        if option["name"] == renamed:
            option["name"] = renamed + " Two"

    problems = relational.validate_pair(first, second)

    assert any("renamed" in problem for problem in problems)


def test_a_changed_state_is_not_a_counterexample(sample) -> None:
    for family in ("median", "proximity", "residual_route"):
        first, second = first_pair(sample, "relevant_set_change", family)
        key = next(iter(second["state"]))
        second["state"][key] += " Urgent."

        assert any("state" in problem for problem in relational.validate_pair(first, second))


def test_a_set_change_without_a_reversal_is_not_a_counterexample(sample) -> None:
    first, second = first_pair(sample, "irrelevant_set_change")
    for row in (first, second):
        row["metadata"]["pair_type"] = "relevant_set_change"
        row["metadata"]["iia_counterexample"] = "true"

    problems = relational.validate_pair(first, second)

    assert any("reverse" in problem for problem in problems)


def test_an_ordinal_control_never_counts_as_a_counterexample(sample) -> None:
    first, second = first_pair(sample, "generalization_control")
    texts = {o["name"]: o["description"] for o in first["question"]["options"]}
    reindexed = [
        o["name"] for o in second["question"]["options"] if texts.get(o["name"]) != o["description"]
    ]
    assert reindexed  # a shared name with another text: no IIA comparison is possible
    for row in (first, second):
        row["metadata"]["iia_counterexample"] = "true"

    assert any("IIA" in problem for problem in relational.validate_pair(first, second))


def test_an_order_only_pair_must_keep_options_and_answer(sample) -> None:
    first, second = first_pair(sample, "order_only")
    assert relational.validate_pair(first, second) == []
    second["question"]["options"] = first["question"]["options"]
    second["target"] = first["target"]

    assert any("change the order" in p for p in relational.validate_pair(first, second))


# Position shortcut.


def test_no_fixed_position_solves_a_family(full) -> None:
    for family in relational.FAMILIES:
        for split in relational.SPLIT_PAIRS:
            rows = [r for r in full if r["family"] == family and r["split"] == split]
            best = max(Counter(r["target"].index(1.0) for r in rows).values())
            assert best / len(rows) <= 0.4, (family, split, best / len(rows))
        pairs = [rows for rows in pairs_of(full).values() if rows[0]["family"] == family]
        both = Counter(
            rows[0]["target"].index(1.0)
            for rows in pairs
            if rows[0]["target"].index(1.0) == rows[1]["target"].index(1.0)
        )
        assert max(both.values(), default=0) / len(pairs) <= 0.15, family


# Reproducibility.


def test_the_same_seed_gives_the_same_records_and_hashes(tmp_path) -> None:
    one = relational.generate(7, SMALL)
    two = relational.generate(7, SMALL)

    assert one == two
    assert relational.jsonl(one) == relational.jsonl(two)
    assert relational.jsonl(relational.generate(8, SMALL)) != relational.jsonl(one)

    relational.write(tmp_path / "one", one, 7, force=False)
    relational.write(tmp_path / "two", two, 7, force=False)
    manifests = [json.loads((tmp_path / d / "manifest.json").read_text()) for d in ("one", "two")]
    assert manifests[0] == manifests[1]
    written = (tmp_path / "one" / "records.jsonl").read_bytes()
    assert manifests[0]["sha256"]["records.jsonl"] == hashlib.sha256(written).hexdigest()


def test_a_pair_does_not_depend_on_how_many_are_generated(sample, full) -> None:
    by_id = {record["id"]: record for record in full}

    assert all(by_id[record["id"]] == record for record in sample)


def test_the_cli_writes_a_manifest_and_refuses_to_overwrite(tmp_path, capsys) -> None:
    output = tmp_path / "relational"

    assert relational.main(["--seed", "3", "--output", str(output)]) == 0
    manifest = json.loads((output / "manifest.json").read_text())
    assert manifest["seed"] == 3
    assert manifest["version"] == relational.VERSION
    assert manifest["counts"]["rows"] == 960
    assert manifest["split_rule"]
    assert len(load_jsonl(output / "records.jsonl")) == 960
    with pytest.raises(SystemExit, match="--force"):
        relational.main(["--seed", "3", "--output", str(output)])
    assert relational.main(["--seed", "3", "--output", str(output), "--force"]) == 0


# Targets.


def test_every_target_is_a_one_hot_aligned_with_its_options(full) -> None:
    for record in full:
        example = TrainingExample.from_record(record)
        assert len(example.target) == example.option_count
        assert sorted(example.target) == [0.0] * (example.option_count - 1) + [1.0]


def test_an_invalid_target_is_reported(sample) -> None:
    records = copy.deepcopy(sample)
    records[0]["target"] = records[0]["target"][:-1]
    records[2]["target"] = [0.5] * len(records[2]["target"])

    problems = relational.validate_records(records)

    assert any(records[0]["id"] in p and "target" in p for p in problems)
    assert any(records[2]["id"] in p and "sum to one" in p for p in problems)


# Leaks into the state.


def test_the_state_carries_no_answer_and_no_oracle_data(full) -> None:
    for record in full:
        assert relational.leak_problems(record) == []
        assert set(record["state"]) <= relational.STATE_KEYS


def test_a_leaked_answer_is_reported(sample) -> None:
    record = copy.deepcopy(sample[0])
    record["state"]["request"] += f" Pick {answer(record)}."

    assert relational.leak_problems(record)


def test_a_state_with_an_oracle_field_is_reported(sample) -> None:
    record = copy.deepcopy(sample[0])
    record["state"]["median"] = "42"

    assert relational.leak_problems(record)


# Truncation.

ROOMY = SequenceConfig(max_length=768, header_budget=256)


def test_nothing_is_cut_by_either_builder(full) -> None:
    examples = [TrainingExample.from_record(record) for record in full]

    assert truncation_problems(examples, SequenceBuilder(FakeTokenizer(), ROOMY)) == []
    decoder = DecoderSequenceBuilder(tiny_decoder_tokenizer(), ROOMY)
    assert truncation_problems(examples, decoder) == []


def test_the_truncation_check_catches_a_cut(sample) -> None:
    examples = [TrainingExample.from_record(record) for record in sample]
    tight = SequenceConfig(max_length=48, header_budget=40, max_option_tokens=4)

    problems = truncation_problems(examples, SequenceBuilder(FakeTokenizer(), tight))

    assert len(problems) == len(examples)
