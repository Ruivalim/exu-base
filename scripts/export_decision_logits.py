"""Export raw logits and probabilities of one checkpoint on one split of a dataset.

    uv run python scripts/export_decision_logits.py \
        --checkpoint runs/q35-08b-lora16-s17 --data data.jsonl --split calibration \
        --output artifacts/logits/q35-08b-lora16-s17.calibration.jsonl

One line per question, in the dataset's order, with the options in the order the
record gives them: ``id``, ``case_id``, ``kind``, ``options``, the raw ``logits``
before any temperature, the ``temperature`` the checkpoint's map applies to that
question, and the ``probabilities`` the runtime returns with it. No target is
written: a consumer joins the targets back from the dataset by ``id``, so the
export cannot drift from the labels it will be scored against.

``case_id`` is the record's own when it has one. Otherwise it is the id up to its
first ``/`` (the convention of the typed-decisions conversion), and the manifest
says which rule produced it.

A manifest next to the output (``<output>.manifest.json``) records the checkpoint,
the hashes of its config and of the dataset, the split, the temperature map, the
code revision and the counts, so the export can be rebuilt and checked.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from exu.data import TrainingExample, load_jsonl
from exu.runtime import DecisionRuntime

EXPORT_VERSION = 1


def case_of(example: TrainingExample) -> tuple[str, str]:
    """The case id of a record and the rule that produced it."""
    if example.case_id is not None:
        return example.case_id, "record"
    if "/" not in example.example_id:
        raise ValueError(
            f"record {example.example_id!r} has no case_id and its id has no '/' to derive one"
        )
    return example.example_id.split("/", 1)[0], "id-prefix"


def export_rows(runtime: DecisionRuntime, examples: Sequence[TrainingExample], batch_size: int):
    """Yield one export row per example, checking the probabilities against the logits."""
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    seen: set[str] = set()
    for start in range(0, len(examples), batch_size):
        chunk = examples[start : start + batch_size]
        decisions = runtime.decide_many(
            [(example.state, example.question, example.context) for example in chunk]
        )
        for example, decision in zip(chunk, decisions, strict=True):
            if example.example_id in seen:
                raise ValueError(f"duplicate id {example.example_id!r} in the dataset")
            seen.add(example.example_id)
            names = tuple(option.name for option in example.question.options)
            if decision.option_names != names:
                raise ValueError(f"{example.example_id}: runtime reordered the options")
            temperature = runtime.temperature.temperature(example.question.kind.value, len(names))
            _check_probabilities(example.example_id, decision.logits, temperature,
                                 decision.probabilities)  # fmt: skip
            case_id, rule = case_of(example)
            yield {
                "id": example.example_id,
                "case_id": case_id,
                "case_rule": rule,
                "kind": example.question.kind.value,
                "options": list(names),
                "logits": list(decision.logits),
                "temperature": temperature,
                "probabilities": list(decision.probabilities),
            }


def _check_probabilities(
    identifier: str, logits: Sequence[float], temperature: float, probabilities: Sequence[float]
) -> None:
    # The runtime's probabilities must be softmax(logits / T) with the T recorded
    # here, or "raw logits plus temperature" would not rebuild what was served.
    peak = max(logits)
    weights = [math.exp((value - peak) / temperature) for value in logits]
    total = sum(weights)
    for weight, served in zip(weights, probabilities, strict=True):
        if abs(weight / total - served) > 1e-4:
            raise ValueError(f"{identifier}: probabilities do not match softmax(logits / T)")


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def code_revision() -> str | None:
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
            cwd=Path(__file__).resolve().parent,
        )
    except (OSError, subprocess.CalledProcessError):
        return None
    return result.stdout.strip() or None


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Export raw logits and probabilities of one checkpoint on one split."
    )
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--data", required=True, type=Path, help="UTF-8 JSONL records")
    parser.add_argument("--split", required=True, help="split to export, e.g. calibration")
    parser.add_argument("--output", required=True, type=Path, help="JSONL to write")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--device", default="auto")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.output.exists():
        print(f"error: {args.output} exists, refusing to overwrite", file=sys.stderr)
        return 2
    examples = load_jsonl(args.data, args.split)
    runtime = DecisionRuntime.load(args.checkpoint, device=args.device)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    rules: dict[str, int] = {}
    partial = args.output.with_name(args.output.name + ".partial")
    try:
        with partial.open("w", encoding="utf-8") as stream:
            for row in export_rows(runtime, examples, args.batch_size):
                rules[row["case_rule"]] = rules.get(row["case_rule"], 0) + 1
                stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    except BaseException:
        partial.unlink(missing_ok=True)
        raise
    partial.rename(args.output)
    config = args.checkpoint / "exu.json"
    manifest: dict[str, Any] = {
        "export_version": EXPORT_VERSION,
        "checkpoint": str(args.checkpoint),
        "checkpoint_config_sha256": sha256_of(config) if config.exists() else None,
        "data": str(args.data),
        "data_sha256": sha256_of(args.data),
        "split": args.split,
        "rows": len(examples),
        "case_rules": rules,
        "option_order": "as in the record",
        "temperature_map": runtime.temperature.to_dict(),
        "device": str(runtime.device),
        "batch_size": args.batch_size,
        "code_revision": code_revision(),
        "output_sha256": sha256_of(args.output),
    }
    manifest_path = args.output.with_name(args.output.name + ".manifest.json")
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"rows": len(examples), "output": str(args.output)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
