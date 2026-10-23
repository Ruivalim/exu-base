"""The executable-policy pilot: its oracle at the boundaries, its grouping and its records."""

from __future__ import annotations

import copy
import hashlib
import importlib.util
import itertools
import json
import sys
from collections import defaultdict
from pathlib import Path

import pytest
from helpers import FakeTokenizer, tiny_decoder_tokenizer, truncation_problems

from exu import DecoderSequenceBuilder, SequenceBuilder, SequenceConfig, TrainingExample, load_jsonl

SCRIPT = Path(__file__).parents[1] / "scripts" / "generate_policy_diagnostics.py"
spec = importlib.util.spec_from_file_location("generate_policy_diagnostics", SCRIPT)
policy = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = policy  # dataclasses resolve their annotations through it
spec.loader.exec_module(policy)

Threshold, Rule = policy.Threshold, policy.Rule
SEED = policy.DEFAULT_SEED


@pytest.fixture(scope="module")
def records() -> list[dict]:
    return policy.generate(SEED)


def rule() -> Rule:
    return Rule(Threshold("amount", "<=", 100), "kind", "gift", Threshold("days", "<", 30))


def label(record: dict) -> bool:
    return record["target"] == [0.0, 1.0]


# Counts.


def test_the_pilot_is_400_rows_in_calibration_and_test_only(records) -> None:
    counts = policy.counts(records)

    assert counts["rows"] == 400
    assert counts["cases"] == 100
    assert counts["rule_groups"] == 20
    assert {r["split"] for r in records} == {"calibration", "test"}
    assert counts["by_split"]["calibration"]["rows"] == counts["by_split"]["test"]["rows"] == 200


# Boundary conditions of the oracle.


@pytest.mark.parametrize(
    ("op", "at", "past", "inside"),
    [("<=", True, 11, 9), ("<", False, 11, 9), (">=", True, 9, 11), (">", False, 9, 11)],
)
def test_a_threshold_at_equality_past_it_and_inside(op, at, past, inside) -> None:
    threshold = Threshold("x", op, 10)

    assert threshold.holds({"x": 10}) is at
    assert threshold.holds({"x": past}) is False
    assert threshold.holds({"x": inside}) is True


@pytest.mark.parametrize("op", ["<=", "<", ">=", ">"])
def test_equivalent_and_negated_thresholds_over_every_integer(op) -> None:
    threshold = Threshold("x", op, 10)
    for x in range(-5, 30):
        state = {"x": x}
        assert threshold.equivalent().holds(state) is threshold.holds(state)
        assert threshold.negated().holds(state) is not threshold.holds(state)
    assert threshold.equivalent().canonical() == threshold.canonical()


def test_a_false_condition_makes_its_rule_irrelevant() -> None:
    state = {"amount": 50, "kind": "book", "days": 90}

    assert rule().approves(state)


def test_a_true_condition_enforces_its_rule() -> None:
    assert not rule().approves({"amount": 50, "kind": "gift", "days": 90})
    assert not rule().approves({"amount": 50, "kind": "gift", "days": 30})
    assert rule().approves({"amount": 50, "kind": "gift", "days": 29})


def test_the_base_rule_applies_whatever_the_condition() -> None:
    assert rule().approves({"amount": 100, "kind": "book", "days": 1})
    assert not rule().approves({"amount": 101, "kind": "book", "days": 1})
    assert not rule().approves({"amount": 101, "kind": "gift", "days": 1})


def test_every_probe_tests_what_it_says(records) -> None:
    groups = {group.id: group for group in policy.groups(SEED)}
    for record in records:
        group = groups[record["metadata"]["rule_group"]]
        base, conditional = group.rule.base, group.rule.conditional
        state = record["state"]
        probe = record["metadata"]["probe"]
        applies = group.rule.applies(state)
        if probe == "threshold_equal":
            assert state[base.field] == base.value
            assert label(record) is base.inclusive
        elif probe == "past_threshold":
            assert not base.holds(state) and not label(record)
        elif probe == "irrelevant_rule":
            assert not applies and not conditional.holds(state) and label(record)
        elif probe == "condition_violated":
            assert applies and not conditional.holds(state) and not label(record)
        else:
            assert probe == "condition_equal"
            assert applies and state[conditional.field] == conditional.value
            assert label(record) is conditional.inclusive
        if probe not in ("threshold_equal", "past_threshold"):
            assert base.holds(state)  # one thing at a time: the base rule passes


def test_equality_lands_on_both_labels(records) -> None:
    equal = [r for r in records if r["metadata"]["probe"].endswith("_equal")]

    assert {label(r) for r in equal} == {True, False}


# Paraphrases and equivalent thresholds stay one rule, in one group and split.


def test_every_phrasing_is_the_same_rule(records) -> None:
    for group in policy.groups(SEED):
        written = [policy.phrasing_rule(group.rule, p) for p in policy.PHRASINGS]
        assert len({rule.key() for rule in written}) == 1
        domain = group.domain
        grid = itertools.product(
            range(domain.base.low - 1, domain.base.high + 2),
            (domain.trigger_value, domain.other_values[0]),
            range(domain.conditional.low - 1, domain.conditional.high + 2, 3),
        )
        for base, trigger, conditional in grid:
            state = {domain.base.name: base, domain.trigger: trigger}
            state[domain.conditional.name] = conditional
            assert len({rule.approves(state) for rule in written}) == 1
        texts = {policy.policy_text(domain, group.rule, p) for p in policy.PHRASINGS}
        assert len(texts) == len(policy.PHRASINGS)


def test_phrasings_of_one_request_share_case_split_and_target(records) -> None:
    cases: dict[str, list[dict]] = defaultdict(list)
    for record in records:
        cases[record["case_id"]].append(record)
    for case_id, rows in cases.items():
        assert sorted(r["metadata"]["phrasing"] for r in rows) == sorted(policy.PHRASINGS)
        assert len({r["split"] for r in rows}) == 1, case_id
        assert len({json.dumps(r["state"], sort_keys=True) for r in rows}) == 1, case_id
        assert len({tuple(r["target"]) for r in rows}) == 1, case_id
        assert len({r["metadata"]["rule_group"] for r in rows}) == 1, case_id


def test_a_rule_group_never_crosses_splits(records) -> None:
    splits: dict[str, set[str]] = defaultdict(set)
    for record in records:
        splits[record["metadata"]["rule_group"]].add(record["split"])

    assert all(len(seen) == 1 for seen in splits.values())


def test_a_moved_row_is_reported(records) -> None:
    moved = copy.deepcopy(records)
    moved[0]["split"] = "test"

    problems = policy.validate_records(moved, SEED)

    assert any("spans splits" in problem for problem in problems)


def test_an_equivalent_rule_in_the_other_split_is_reported(records, monkeypatch) -> None:
    original = policy.groups(SEED)
    calibration = original[0]
    twin = policy.Group(calibration.domain, 1, calibration.rule.equivalent(), "test")
    monkeypatch.setattr(policy, "groups", lambda seed: [calibration, twin, *original[2:]])

    problems = policy.validate_records(records, SEED)

    assert "an equivalent rule appears in more than one split" in problems


# Labels and targets.


def test_the_labels_are_not_one_sided(records) -> None:
    for split in policy.SPLITS:
        rows = [r for r in records if r["split"] == split]
        share = sum(label(r) for r in rows) / len(rows)
        assert 0.35 <= share <= 0.65, (split, share)


def test_every_target_is_a_valid_noul_distribution(records) -> None:
    for record in records:
        example = TrainingExample.from_record(record)
        assert [o.name for o in example.question.options] == ["No", "Yes"]
        assert example.target in ((0.0, 1.0), (1.0, 0.0))
        assert example.context is not None


def test_a_target_that_disagrees_with_the_rule_is_reported(records) -> None:
    tampered = copy.deepcopy(records)
    tampered[0]["target"] = list(reversed(tampered[0]["target"]))

    problems = policy.validate_records(tampered, SEED)

    assert problems == [f"{tampered[0]['id']}: target disagrees with the rule"]


def test_the_generated_records_validate(records) -> None:
    assert policy.validate_records(records, SEED) == []


# Leaks into the state.


def test_the_state_holds_only_the_request_fields(records) -> None:
    groups = {group.id: group for group in policy.groups(SEED)}
    for record in records:
        assert policy.leak_problems(record, groups[record["metadata"]["rule_group"]]) == []
        assert record["context"] not in json.dumps(record["state"])


def test_a_leaked_label_or_extra_field_is_reported(records) -> None:
    group = policy.groups(SEED)[0]
    record = copy.deepcopy(records[0])
    record["state"]["note"] = "approve"

    problems = policy.leak_problems(record, group)

    assert any("unexpected state fields" in p for p in problems)
    assert any("'approve'" in p for p in problems)


# Reproducibility.


def test_the_same_seed_gives_the_same_records_and_hashes(tmp_path) -> None:
    one, two = policy.generate(5), policy.generate(5)

    assert one == two
    assert policy.jsonl(policy.generate(6)) != policy.jsonl(one)
    policy.write(tmp_path / "one", one, 5, force=False)
    policy.write(tmp_path / "two", two, 5, force=False)
    manifests = [json.loads((tmp_path / d / "manifest.json").read_text()) for d in ("one", "two")]
    assert manifests[0] == manifests[1]
    written = (tmp_path / "one" / "records.jsonl").read_bytes()
    assert manifests[0]["sha256"]["records.jsonl"] == hashlib.sha256(written).hexdigest()


def test_the_cli_writes_a_manifest_and_refuses_to_overwrite(tmp_path) -> None:
    output = tmp_path / "policy"

    assert policy.main(["--output", str(output)]) == 0
    manifest = json.loads((output / "manifest.json").read_text())
    assert manifest["seed"] == SEED
    assert manifest["counts"]["rows"] == 400
    assert manifest["split_rule"]
    assert len(load_jsonl(output / "records.jsonl", split="test")) == 200
    with pytest.raises(SystemExit, match="--force"):
        policy.main(["--output", str(output)])


# Truncation.


def test_nothing_is_cut_by_either_builder(records) -> None:
    examples = [TrainingExample.from_record(record) for record in records]
    config = SequenceConfig(max_length=768, header_budget=256)

    assert truncation_problems(examples, SequenceBuilder(FakeTokenizer(), config)) == []
    decoder = DecoderSequenceBuilder(tiny_decoder_tokenizer(), config)
    assert truncation_problems(examples, decoder) == []


def test_a_context_over_its_budget_is_reported(records) -> None:
    examples = [TrainingExample.from_record(record) for record in records[:8]]
    config = SequenceConfig(context_budget=8)

    problems = truncation_problems(examples, SequenceBuilder(FakeTokenizer(), config))

    assert len(problems) == len(examples)
