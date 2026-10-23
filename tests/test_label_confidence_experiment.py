from __future__ import annotations

import importlib.util
import json
import math
import sys
from pathlib import Path

import pytest
import torch
from helpers import save_tiny_checkpoint

from exu.data import TrainingExample, load_jsonl
from exu.runtime import DecisionRuntime

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    # Dataclasses look their module up while being defined.
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


compare = _load("compare_label_confidence")
export = _load("export_decision_logits")

OPTIONS = ("alpha", "beta", "gamma")


def _record(identifier: str, target, split: str = "calibration", options=OPTIONS) -> dict:
    return {
        "id": identifier,
        "split": split,
        "state": f"state of {identifier}",
        "question": {
            "kind": "choice",
            "instruction": "which one",
            "options": [{"name": name} for name in options],
        },
        "target": list(target),
    }


def _examples(tmp_path: Path, records: list[dict], split: str) -> list[TrainingExample]:
    path = tmp_path / f"{split}.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in records), encoding="utf-8")
    return load_jsonl(path, split)


def _exported(identifier: str, logits, temperature: float = 1.0, case: str | None = None,
              options=OPTIONS) -> dict:  # fmt: skip
    scaled = torch.tensor(logits, dtype=torch.float64) / temperature
    return {
        "id": identifier,
        "case_id": case or identifier.split("/")[0],
        "kind": "choice",
        "options": list(options),
        "logits": list(logits),
        "temperature": temperature,
        "probabilities": torch.softmax(scaled, 0).tolist(),
    }


def _rows(count: int, *, cases: int | None = None, right: bool | None = None, split="calibration"):
    """Rows whose top logit is option 0; the gold alternates unless ``right`` fixes it."""
    records, exported = [], []
    generator = torch.Generator().manual_seed(count)
    for index in range(count):
        case = f"c{index if cases is None else index % cases}"
        identifier = f"{case}/q{index}"
        hit = (index % 3 != 0) if right is None else right
        target = (1.0, 0.0, 0.0) if hit else (0.0, 1.0, 0.0)
        records.append(_record(identifier, target, split))
        noise = torch.randn(2, generator=generator).tolist()
        exported.append(
            _exported(
                identifier, [4.0 + abs(noise[0]), max(min(noise[1], 3.0), -3.0), -4.0], 1.3, case
            )
        )
    return records, exported


def test_join_refuses_missing_duplicate_and_reordered_questions(tmp_path) -> None:
    records = [_record("a/1", (1, 0, 0)), _record("a/2", (0, 1, 0))]
    examples = _examples(tmp_path, records, "calibration")
    good = [_exported("a/1", [1, 0, 0]), _exported("a/2", [0, 1, 0])]
    assert len(compare.join(good, examples)) == 2
    with pytest.raises(compare.ExperimentError, match="not exported"):
        compare.join(good[:1], examples)
    with pytest.raises(compare.ExperimentError, match="duplicate"):
        compare.join([*good, good[0]], examples)
    with pytest.raises(compare.ExperimentError, match="not in the dataset"):
        compare.join([*good, _exported("b/9", [0, 0, 1])], examples)
    reordered = dict(good[1], options=["beta", "alpha", "gamma"])
    with pytest.raises(compare.ExperimentError, match="options differ"):
        compare.join([good[0], reordered], examples)


def test_many_questions_of_few_cases_do_not_meet_the_case_floor(tmp_path) -> None:
    records, exported = _rows(200, cases=10)
    rows = compare.join(exported, _examples(tmp_path, records, "calibration"))
    fitted = compare.fit_confidence(rows)
    assert fitted["binary"]["status"] == "insufficient"
    assert fitted["hard_temperature"]["status"] == "insufficient"
    assert "10" in fitted["binary"]["reason"]


@pytest.mark.parametrize("right", [True, False])
def test_all_right_or_all_wrong_leaves_the_binary_arm_unfitted(tmp_path, right) -> None:
    records, exported = _rows(80, right=right)
    rows = compare.join(exported, _examples(tmp_path, records, "calibration"))
    fitted = compare.fit_confidence(rows)
    assert fitted["binary"]["status"] == "degenerate"
    assert "a" not in fitted["binary"] and "b" not in fitted["binary"]
    assert "binary" not in compare.confidences(rows[0], fitted)


def test_test_targets_never_reach_the_fit_or_the_predictions(tmp_path) -> None:
    cal_records, cal_export = _rows(90)
    test_records, test_export = _rows(40, split="test")
    calibration = compare.join(cal_export, _examples(tmp_path, cal_records, "calibration"))
    test = compare.join(test_export, _examples(tmp_path, test_records, "test"))
    fitted = compare.fit_confidence(calibration)
    flipped = [dict(r, target=list(reversed(r["target"]))) for r in test_records]
    (tmp_path / "flipped").mkdir()
    test_flipped = compare.join(test_export, _examples(tmp_path / "flipped", flipped, "test"))
    assert compare.fit_confidence(calibration) == fitted
    for row, other in zip(test, test_flipped, strict=True):
        assert compare.confidences(row, fitted) == compare.confidences(other, fitted)


def test_hard_temperature_divides_the_raw_logits_only(tmp_path) -> None:
    records, exported = _rows(90)
    rows = compare.join(exported, _examples(tmp_path, records, "calibration"))
    fitted = compare.fit_confidence(rows)
    hard = fitted["hard_temperature"]["temperature"]
    row = rows[0]
    expected = float(torch.softmax(torch.tensor(row.logits, dtype=torch.float64) / hard, 0).max())
    assert compare.confidences(row, fitted)["hard_temperature"] == pytest.approx(expected)
    doubled = float(
        torch.softmax(torch.tensor(row.logits, dtype=torch.float64) / (hard * 1.3), 0).max()
    )
    assert expected != pytest.approx(doubled)


def test_no_arm_touches_the_served_distribution(tmp_path) -> None:
    records, exported = _rows(90)
    rows = compare.join(exported, _examples(tmp_path, records, "calibration"))
    before = [row.probabilities for row in rows]
    fitted = compare.fit_confidence(rows)
    for row in rows:
        compare.confidences(row, fitted)
    compare.score_arms(rows, fitted)
    assert [row.probabilities for row in rows] == before
    assert compare.confidences(rows[0], fitted)["current"] == max(rows[0].probabilities)


def test_the_hard_label_survives_a_permutation_of_tied_options() -> None:
    label, tied = compare.hard_label(("beta", "alpha", "gamma"), (0.4, 0.4, 0.2))
    assert tied and ("beta", "alpha", "gamma")[label] == "alpha"
    label, tied = compare.hard_label(("gamma", "beta", "alpha"), (0.2, 0.4, 0.4))
    assert tied and ("gamma", "beta", "alpha")[label] == "alpha"
    assert compare.hard_label(OPTIONS, (0.1, 0.7, 0.2)) == (1, False)


def test_log_odds_and_bce_stay_finite_at_extreme_logits() -> None:
    margin = compare.winner_log_odds([10000.0, -10000.0, 0.0], 1.0)
    assert math.isfinite(margin) and margin > 1000
    assert compare.winner_log_odds([0.0, 0.0], 1.0) == pytest.approx(0.0)
    assert math.isfinite(compare._bce(1.0, 0.0)) and math.isfinite(compare._bce(0.0, 1.0))


def test_hard_temperature_is_not_a_function_of_the_aggregated_log_odds() -> None:
    # Same top-option log-odds under T = 1, different mass on the runners-up.
    concentrated = [2.0, math.log(1.0), -50.0]
    spread = [2.0, math.log(0.5), math.log(0.5)]
    first = compare.winner_log_odds(concentrated, 1.0)
    assert first == pytest.approx(compare.winner_log_odds(spread, 1.0), abs=1e-9)

    def at(logits, temperature):
        return float(torch.softmax(torch.tensor(logits) / temperature, 0).max())

    assert at(concentrated, 2.0) != pytest.approx(at(spread, 2.0), abs=1e-3)


def test_the_old_fit_stalls_where_the_new_one_moves() -> None:
    logits = torch.tensor([[200.0, 0.0]] * 70)
    target = torch.tensor([[0.0, 1.0]] * 70)
    mask = torch.ones_like(logits, dtype=torch.bool)
    old = compare.fit_old(logits, target, mask)
    assert old["temperature"] == pytest.approx(1.0, abs=1e-3)
    assert compare.stable_nll(logits, target, mask, 1.0) == pytest.approx(200.0, rel=1e-4)


def test_paired_interval_pairs_by_case_and_needs_shared_cases() -> None:
    interval = compare.paired_interval({"a": 0.1, "b": 0.3}, {"a": 0.2, "b": 0.5})
    assert interval["mean"] == pytest.approx(-0.15)
    assert interval["low"] <= interval["mean"] <= interval["high"] < 0
    with pytest.raises(compare.ExperimentError, match="shared cases"):
        compare.paired_interval({"a": 0.1}, {"b": 0.2})


def test_export_writes_raw_logits_cases_and_refuses_duplicates(tmp_path) -> None:
    save_tiny_checkpoint(tmp_path / "checkpoint")
    runtime = DecisionRuntime.load(tmp_path / "checkpoint", device="cpu")
    records = [_record("k1/a", (1, 0, 0), options=("billing", "support", "sales")),
               _record("k1/b", (0, 1, 0), options=("billing", "support", "sales"))]  # fmt: skip
    examples = _examples(tmp_path, records, "calibration")
    rows = list(export.export_rows(runtime, examples, batch_size=1))
    assert [row["case_id"] for row in rows] == ["k1", "k1"]
    assert rows[0]["case_rule"] == "id-prefix"
    assert rows[0]["options"] == ["billing", "support", "sales"]
    scaled = torch.softmax(torch.tensor(rows[0]["logits"]) / rows[0]["temperature"], 0)
    assert scaled.tolist() == pytest.approx(rows[0]["probabilities"], abs=1e-5)
    with pytest.raises(ValueError, match="duplicate id"):
        list(export.export_rows(runtime, [examples[0], examples[0]], batch_size=2))


def test_export_needs_a_case_it_can_name(tmp_path) -> None:
    examples = _examples(tmp_path, [_record("flat", (1, 0, 0))], "calibration")
    with pytest.raises(ValueError, match="no case_id"):
        export.case_of(examples[0])


def test_export_refuses_probabilities_that_are_not_the_logits_at_t() -> None:
    with pytest.raises(ValueError, match="do not match"):
        export._check_probabilities("x", [1.0, 0.0], 1.0, [0.5, 0.5])


def test_one_seed_never_advances_an_arm(tmp_path) -> None:
    cal_records, cal_export = _rows(90)
    test_records, test_export = _rows(60, split="test")
    calibration = compare.join(cal_export, _examples(tmp_path, cal_records, "calibration"))
    test = compare.join(test_export, _examples(tmp_path, test_records, "test"))
    run = compare.analyse(calibration, test)
    verdicts = compare.decide({"only": run})
    for verdict in verdicts.values():
        assert verdict["advances"] is False
        assert any("needs 3 seeds" in reason for reason in verdict["reasons"])
