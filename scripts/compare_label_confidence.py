"""Audit the temperature fix and compare four confidences for "the label is right".

    uv run python scripts/compare_label_confidence.py --data data.jsonl \
        --run s17 logits/s17.calibration.jsonl logits/s17.test.jsonl \
        --run s23 logits/s23.calibration.jsonl logits/s23.test.jsonl \
        --output artifacts/label-confidence

The inputs are ``export_decision_logits.py`` files, joined to the dataset by ``id``:
a missing, duplicated or reordered question is an error, never a skipped row.

Part 1 refits the checkpoint's temperature cells on the calibration logits twice,
with the NLL the package used before the fix (log of a clamped softmax) and with
the current one (``exu.calibration.fit_temperature``), and reports what changes on
the test split.

Part 2 keeps the served distribution fixed and compares four estimates of the
probability that its top label is the hard gold label:

- ``current``: the maximum served probability;
- ``hard_temperature``: the maximum of ``softmax(z / T_hard)`` on the raw logits,
  with ``T_hard`` fitted to the hard labels (one global value);
- ``binary``: ``sigmoid(a * m + b)``, ``a >= 0``, where ``m`` is the log-odds of the
  served top probability, pulled weakly toward the identity ``a = 1, b = 0``;
- ``constant``: the calibration split's hit rate, Laplace-smoothed.

Everything is fitted on calibration rows and scored on test rows. The hard label
is the option with the largest target, ties broken by option name, so a
permutation of the options cannot change it. Settings are module constants, fixed
before any test number was read.
"""

from __future__ import annotations

import argparse
import json
import math
import random
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from torch import Tensor

from exu.calibration import DEFAULT_BOUNDS, bucket_key, fit_temperature
from exu.data import TrainingExample, load_jsonl
from exu.metrics import expected_calibration_error

MIN_ROWS = 64
MIN_CASES = 64
MIN_RUNS = 3  # the gain has to point the same way on three seeds
IDENTITY_PULL = 1.0  # total weight of (a - 1)^2 + b^2, a weak pull toward identity
THRESHOLDS = (0.5, 0.7, 0.8, 0.9, 0.95)
ECE_BINS = (10, 15)
BOOTSTRAP = 2000
BOOTSTRAP_SEED = 20261022
BRIER_TOLERANCE = 0.002  # a binary Brier regression larger than this is relevant


class ExperimentError(ValueError):
    """Inputs that cannot be joined or compared."""


@dataclass(frozen=True, slots=True)
class Row:
    """One exported question joined to its record."""

    id: str
    case_id: str
    kind: str
    options: tuple[str, ...]
    logits: tuple[float, ...]
    temperature: float
    probabilities: tuple[float, ...]
    target: tuple[float, ...]


def read_export(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open(encoding="utf-8") as stream:
        for number, line in enumerate(stream, start=1):
            if line.strip():
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError as error:
                    raise ExperimentError(f"{path}:{number}: {error}") from error
    return rows


def join(exported: Sequence[dict[str, Any]], records: Sequence[TrainingExample]) -> list[Row]:
    """Pair every exported question with its record; refuse anything that does not match."""
    by_id: dict[str, TrainingExample] = {}
    for record in records:
        if record.example_id in by_id:
            raise ExperimentError(f"duplicate id {record.example_id!r} in the dataset")
        by_id[record.example_id] = record
    seen: set[str] = set()
    joined = []
    for item in exported:
        identifier = item["id"]
        if identifier in seen:
            raise ExperimentError(f"duplicate id {identifier!r} in the export")
        seen.add(identifier)
        record = by_id.get(identifier)
        if record is None:
            raise ExperimentError(f"exported id {identifier!r} is not in the dataset split")
        names = tuple(option.name for option in record.question.options)
        if tuple(item["options"]) != names:
            raise ExperimentError(f"{identifier}: exported options differ from the record's")
        if len(item["logits"]) != len(names) or len(item["probabilities"]) != len(names):
            raise ExperimentError(f"{identifier}: logits or probabilities do not fit the options")
        joined.append(
            Row(
                id=identifier,
                case_id=str(item["case_id"]),
                kind=item["kind"],
                options=names,
                logits=tuple(float(v) for v in item["logits"]),
                temperature=float(item["temperature"]),
                probabilities=tuple(float(v) for v in item["probabilities"]),
                target=record.target,
            )
        )
    missing = set(by_id) - seen
    if missing:
        raise ExperimentError(f"{len(missing)} dataset questions were not exported")
    return joined


def hard_label(options: Sequence[str], target: Sequence[float]) -> tuple[int, bool]:
    """Index of the gold option, ties broken by option name, and whether it was a tie."""
    best = max(target)
    tied = [index for index, value in enumerate(target) if math.isclose(value, best)]
    return min(tied, key=lambda index: options[index]), len(tied) > 1


def top_index(probabilities: Sequence[float]) -> int:
    """The served label: the first maximum, as the runtime picks it."""
    return max(range(len(probabilities)), key=lambda index: (probabilities[index], -index))


def winner_log_odds(logits: Sequence[float], temperature: float) -> float:
    """``log p / (1 - p)`` of the top option under ``softmax(z / T)``, without forming p."""
    scaled = torch.tensor(logits, dtype=torch.float64) / temperature
    winner = int(torch.argmax(scaled).item())
    others = torch.cat((scaled[:winner], scaled[winner + 1 :]))
    if others.numel() == 0:
        return math.inf
    return float(scaled[winner] - torch.logsumexp(others, dim=0))


def _padded(rows: Sequence[Row], field: str) -> tuple[Tensor, Tensor]:
    width = max(len(row.options) for row in rows)
    values = torch.zeros((len(rows), width), dtype=torch.float64)
    mask = torch.zeros((len(rows), width), dtype=torch.bool)
    for index, row in enumerate(rows):
        data = getattr(row, field)
        values[index, : len(data)] = torch.tensor(data, dtype=torch.float64)
        mask[index, : len(data)] = True
    return values, mask


def old_nll(logits: Tensor, target: Tensor, mask: Tensor, temperature: Tensor) -> Tensor:
    """The pre-fix NLL: log of a softmax clamped at the smallest normal float32."""
    scaled = (logits / temperature).masked_fill(~mask, -math.inf)
    probabilities = torch.softmax(scaled.float(), dim=-1)
    tiny = torch.finfo(torch.float32).tiny
    return -(target.float() * probabilities.clamp_min(tiny).log()).sum(dim=-1).mean()


def stable_nll(logits: Tensor, target: Tensor, mask: Tensor, temperature: float) -> float:
    scaled = (logits / temperature).masked_fill(~mask, -math.inf)
    log_probabilities = torch.log_softmax(scaled, dim=-1).masked_fill(~mask, 0.0)
    return float(-(target * log_probabilities).sum(dim=-1).mean())


def fit_old(logits: Tensor, target: Tensor, mask: Tensor, min_samples: int = 64) -> dict:
    """The pre-fix fit: the same bounded LBFGS as fit_temperature, on the old NLL."""
    rows = logits.size(0)
    if rows < min_samples:
        return {"temperature": 1.0, "fallback": True, "at_bound": False}
    low, high = DEFAULT_BOUNDS
    start = min(max(1.0, low + 1e-3 * (high - low)), high - 1e-3 * (high - low))
    raw = torch.tensor(math.log((start - low) / (high - start)), requires_grad=True)
    optimizer = torch.optim.LBFGS([raw], lr=0.1, max_iter=100, line_search_fn="strong_wolfe")
    data = logits.float(), target.float(), mask

    def closure() -> Tensor:
        optimizer.zero_grad()
        loss = old_nll(*data, low + (high - low) * torch.sigmoid(raw))
        loss.backward()
        return loss

    with torch.enable_grad():
        optimizer.step(closure)
    fitted = float(low + (high - low) * torch.sigmoid(raw).item())
    tolerance = 1e-3 * (high - low)
    return {
        "temperature": fitted,
        "fallback": False,
        "at_bound": fitted <= low + tolerance or fitted >= high - tolerance,
    }


def _cells(rows: Sequence[Row]) -> dict[str, list[int]]:
    cells: dict[str, list[int]] = defaultdict(list)
    for index, row in enumerate(rows):
        cells[f"type:{row.kind}"].append(index)
        cells[f"bucket:{bucket_key(row.kind, len(row.options))}"].append(index)
    return dict(sorted(cells.items()))


def _temperature_for(row: Row, temperatures: dict[str, float]) -> float:
    bucket = temperatures.get(f"bucket:{bucket_key(row.kind, len(row.options))}")
    if bucket is not None:
        return bucket
    return temperatures.get(f"type:{row.kind}", 1.0)


def audit(calibration: Sequence[Row], test: Sequence[Row]) -> dict[str, Any]:
    """Part 1: the same calibration logits, fitted before and after the fix."""
    logits, mask = _padded(calibration, "logits")
    target, _ = _padded(calibration, "target")
    cells, old_map, new_map = {}, {}, {}
    tiny = torch.finfo(torch.float32).tiny
    for key, selector in _cells(calibration).items():
        index = torch.tensor(selector)
        z, t, m = logits[index], target[index], mask[index]
        before = fit_old(z, t, m)
        after = fit_temperature(z.float(), t.float(), m)
        scaled = (z / before["temperature"]).masked_fill(~m, -math.inf)
        floored = (torch.softmax(scaled.float(), dim=-1) <= tiny) & (t > 0) & m
        served = {calibration[i].temperature for i in selector}
        cells[key] = {
            "rows": len(selector),
            "old_temperature": before["temperature"],
            "new_temperature": after.temperature,
            "served_temperatures": sorted(served),
            "old_nll_stable": stable_nll(z, t, m, before["temperature"]),
            "new_nll_stable": stable_nll(z, t, m, after.temperature),
            "floored_components": int(floored.sum()),
            "old_at_bound_or_fallback": before["at_bound"] or before["fallback"],
            "new_at_bound_or_fallback": after.at_bound or after.fallback,
        }
        if not before["fallback"]:
            old_map[key] = before["temperature"]
        if not after.fallback:
            new_map[key] = after.temperature
    test_logits, test_mask = _padded(test, "logits")
    test_target, _ = _padded(test, "target")

    def scored(temperatures: dict[str, float]) -> dict[str, float]:
        scale = torch.tensor([_temperature_for(row, temperatures) for row in test])
        scaled = (test_logits / scale[:, None]).masked_fill(~test_mask, -math.inf)
        log_p = torch.log_softmax(scaled, dim=-1).masked_fill(~test_mask, 0.0)
        p = log_p.exp() * test_mask
        top = p.max(dim=-1)
        gold = test_target.argmax(dim=-1)
        correct = (top.indices == gold).double()
        return {
            "nll": float(-(test_target * log_p).sum(-1).mean()),
            "brier": float(((p - test_target) ** 2).sum(-1).mean()),
            "ece_15": float(expected_calibration_error(top.values.float(), correct.float(), 15)),
        }

    return {
        "cells": cells,
        "test_with_old_fit": scored(old_map),
        "test_with_new_fit": scored(new_map),
    }


def _binary_fit(margins: Tensor, correct: Tensor) -> dict[str, Any]:
    """``sigmoid(a * m + b)`` with ``a >= 0``, pulled toward ``a = 1, b = 0``."""
    raw = torch.tensor(math.log(math.e - 1.0), dtype=torch.float64, requires_grad=True)
    bias = torch.zeros((), dtype=torch.float64, requires_grad=True)
    optimizer = torch.optim.LBFGS([raw, bias], max_iter=200, line_search_fn="strong_wolfe")
    finite = margins.clamp(-1e4, 1e4)

    def closure() -> Tensor:
        optimizer.zero_grad()
        slope = torch.nn.functional.softplus(raw)
        loss = torch.nn.functional.binary_cross_entropy_with_logits(
            slope * finite + bias, correct, reduction="sum"
        )
        loss = (loss + IDENTITY_PULL * ((slope - 1) ** 2 + bias**2)) / len(correct)
        loss.backward()
        return loss

    with torch.enable_grad():
        optimizer.step(closure)
    slope = float(torch.nn.functional.softplus(raw).item())
    return {"a": slope, "b": float(bias.item()), "at_bound": slope < 1e-6}


def _hard_temperature(rows: Sequence[Row], labels: Sequence[int]) -> Any:
    logits, mask = _padded(rows, "logits")
    one_hot = torch.zeros_like(logits)
    one_hot[torch.arange(len(rows)), torch.tensor(labels)] = 1.0
    return fit_temperature(logits.float(), one_hot.float(), mask, min_samples=MIN_ROWS)


def fit_confidence(calibration: Sequence[Row]) -> dict[str, Any]:
    """Every arm's parameters, from calibration rows only."""
    labels = [hard_label(row.options, row.target)[0] for row in calibration]
    correct = [float(top_index(row.probabilities) == label) for row, label in zip(calibration, labels, strict=True)]  # fmt: skip
    cases = len({row.case_id for row in calibration})
    hits = sum(correct)
    fitted: dict[str, Any] = {
        "rows": len(calibration),
        "cases": cases,
        "hits": hits,
        "constant": {"status": "ok", "value": (hits + 1) / (len(correct) + 2)},
    }
    if len(calibration) < MIN_ROWS or cases < MIN_CASES:
        reason = f"needs {MIN_ROWS} rows and {MIN_CASES} distinct cases, has {len(calibration)} and {cases}"  # fmt: skip
        for arm in ("hard_temperature", "binary"):
            fitted[arm] = {"status": "insufficient", "reason": reason}
        fitted["constant"] = {"status": "insufficient", "reason": reason}
        return fitted
    hard = _hard_temperature(calibration, labels)
    fitted["hard_temperature"] = {
        "status": "at_bound" if hard.at_bound else "ok",
        "temperature": hard.temperature,
    }
    if hits in (0, len(correct)):
        fitted["binary"] = {"status": "degenerate", "reason": "every calibration row is right or every one is wrong"}  # fmt: skip
    else:
        margins = torch.tensor([winner_log_odds(r.logits, r.temperature) for r in calibration])
        binary = _binary_fit(margins, torch.tensor(correct, dtype=torch.float64))
        fitted["binary"] = {"status": "at_bound" if binary["at_bound"] else "ok", **binary}
    return fitted


def confidences(row: Row, fitted: dict[str, Any]) -> dict[str, float]:
    """Each available arm's confidence for one row. The served vector is never changed."""
    out = {"current": max(row.probabilities)}
    if fitted["constant"]["status"] == "ok":
        out["constant"] = fitted["constant"]["value"]
    hard = fitted.get("hard_temperature", {})
    if hard.get("status") == "ok":
        scaled = torch.tensor(row.logits, dtype=torch.float64) / hard["temperature"]
        out["hard_temperature"] = float(torch.softmax(scaled, dim=0).max())
    binary = fitted.get("binary", {})
    if binary.get("status") == "ok":
        margin = max(min(winner_log_odds(row.logits, row.temperature), 1e4), -1e4)
        out["binary"] = float(torch.sigmoid(torch.tensor(binary["a"] * margin + binary["b"])))
    return out


def _bce(confidence: float, correct: float) -> float:
    clipped = min(max(confidence, 1e-12), 1 - 1e-12)
    return -(correct * math.log(clipped) + (1 - correct) * math.log(1 - clipped))


def score_arms(test: Sequence[Row], fitted: dict[str, Any], *, ties: bool = True) -> dict:
    """Test metrics per arm, with per-case BCE so arms can be compared by case."""
    per_arm: dict[str, list[tuple[str, float, float]]] = defaultdict(list)
    for row in test:
        label, tied = hard_label(row.options, row.target)
        if tied and not ties:
            continue
        correct = float(top_index(row.probabilities) == label)
        for arm, value in confidences(row, fitted).items():
            per_arm[arm].append((row.case_id, value, correct))
    result = {}
    for arm, items in per_arm.items():
        conf = torch.tensor([v for _, v, _ in items], dtype=torch.float64)
        hit = torch.tensor([c for _, _, c in items], dtype=torch.float64)
        case_bce: dict[str, list[float]] = defaultdict(list)
        for case, value, correct in items:
            case_bce[case].append(_bce(value, correct))
        order = torch.argsort(conf, descending=True, stable=True)
        risk = 1 - torch.cumsum(hit[order], 0) / torch.arange(1, len(hit) + 1)
        result[arm] = {
            "rows": len(items),
            "bce": sum(_bce(v, c) for _, v, c in items) / len(items),
            "brier": float(((conf - hit) ** 2).mean()),
            **{
                f"ece_{b}": float(expected_calibration_error(conf.float(), hit.float(), b))
                for b in ECE_BINS
            },  # fmt: skip
            "aurc": float(risk.mean()),
            "thresholds": {
                str(t): {
                    "coverage": float((conf >= t).double().mean()),
                    "accuracy": float(hit[conf >= t].mean()) if bool((conf >= t).any()) else None,
                }
                for t in THRESHOLDS
            },
            "case_bce": {case: sum(v) / len(v) for case, v in case_bce.items()},
        }
    return result


def paired_interval(treatment: dict[str, float], control: dict[str, float]) -> dict[str, float]:
    """Bootstrap over cases of the mean per-case BCE difference (treatment - control)."""
    cases = sorted(set(treatment) & set(control))
    if not cases:
        raise ExperimentError("no shared cases to pair")
    diffs = [treatment[c] - control[c] for c in cases]
    rng = random.Random(BOOTSTRAP_SEED)
    means = sorted(
        sum(diffs[rng.randrange(len(diffs))] for _ in diffs) / len(diffs) for _ in range(BOOTSTRAP)
    )
    return {
        "mean": sum(diffs) / len(diffs),
        "low": means[int(0.025 * BOOTSTRAP)],
        "high": means[int(0.975 * BOOTSTRAP) - 1],
        "cases": len(cases),
    }


def decide(runs: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """The plan's rule for each arm, over every run."""
    verdicts = {}
    for arm in ("hard_temperature", "binary"):
        reasons = []
        if len(runs) < MIN_RUNS:
            reasons.append(f"{len(runs)} run(s), the rule needs {MIN_RUNS} seeds")
        for name, run in runs.items():
            scores = run["test"]
            if arm not in scores:
                reasons.append(f"{name}: {run['fitted'][arm]['status']}")
                continue
            if not scores[arm]["bce"] < min(scores["current"]["bce"], scores["constant"]["bce"]):
                reasons.append(f"{name}: BCE not below current and constant")
            if run["intervals"][arm]["high"] >= 0:
                reasons.append(f"{name}: paired interval reaches zero")
            if scores[arm]["brier"] - scores["current"]["brier"] > BRIER_TOLERANCE:
                reasons.append(f"{name}: binary Brier regresses")
        verdicts[arm] = {"advances": not reasons, "reasons": reasons}
    return verdicts


def analyse(calibration: Sequence[Row], test: Sequence[Row]) -> dict[str, Any]:
    fitted = fit_confidence(calibration)
    scores = score_arms(test, fitted)
    intervals = {
        arm: paired_interval(scores[arm]["case_bce"], scores["current"]["case_bce"])
        for arm in scores
        if arm != "current"
    }
    no_ties = score_arms(test, fitted, ties=False)
    for table in (scores, no_ties):
        for value in table.values():
            value.pop("case_bce")
    return {
        "audit": audit(calibration, test),
        "fitted": fitted,
        "test": scores,
        "test_without_ties": no_ties,
        "intervals": intervals,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Temperature audit and label confidence.")
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--calibration-split", default="calibration")
    parser.add_argument("--test-split", default="test")
    parser.add_argument(
        "--run", nargs=3, action="append", required=True, metavar=("NAME", "CAL", "TEST")
    )
    parser.add_argument("--output", required=True, type=Path)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    cal_records = load_jsonl(args.data, args.calibration_split)
    test_records = load_jsonl(args.data, args.test_split)
    runs = {}
    for name, cal_path, test_path in args.run:
        if name in runs:
            raise ExperimentError(f"run name {name!r} given twice")
        calibration = join(read_export(Path(cal_path)), cal_records)
        test = join(read_export(Path(test_path)), test_records)
        runs[name] = analyse(calibration, test)
    result = {"runs": runs, "verdicts": decide(runs)}
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "label-confidence.json").write_text(
        json.dumps(result, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(result["verdicts"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
