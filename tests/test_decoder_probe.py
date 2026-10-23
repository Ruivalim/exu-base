from __future__ import annotations

import argparse
import copy
import importlib.util
import json
import math
import sys
from pathlib import Path

import pytest
import torch
from helpers import tiny_decoder, tiny_decoder_tokenizer

from exu import DecoderDecisionModel, ExuConfig
from exu.data import load_jsonl
from exu.decoder import DecoderSequenceBuilder
from exu.sequence import SequenceConfig

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "probe_boolq_plateau.py"
spec = importlib.util.spec_from_file_location("probe_boolq_plateau", SCRIPT)
assert spec is not None and spec.loader is not None
probe = importlib.util.module_from_spec(spec)
# Its dataclasses look their module up while being defined.
sys.modules[spec.name] = probe
spec.loader.exec_module(probe)

STATES = ["red green", "blue gold", "red", "green blue gold red", "gold", "blue red green"]


def _record(identifier: str, split: str, state: str, yes: bool) -> dict:
    return {
        "id": identifier,
        "split": split,
        "state": state,
        "question": {
            "kind": "noul",
            "instruction": "is it red",
            "options": [{"name": "No"}, {"name": "Yes"}],
        },
        "target": [0.0, 1.0] if yes else [1.0, 0.0],
    }


def _dataset(path: Path, *, train: int = 12, validation: int = 8) -> Path:
    rows = []
    for index in range(train):
        rows.append(_record(f"t{index:02d}", "train", STATES[index % 6], index % 2 == 0))
    for index in range(validation):
        rows.append(_record(f"v{index:02d}", "validation", STATES[index % 6], index % 2 == 1))
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    return path


@pytest.fixture
def tokenizer():
    return tiny_decoder_tokenizer()


@pytest.fixture
def builder(tokenizer):
    return DecoderSequenceBuilder(tokenizer, SequenceConfig(max_length=64, header_budget=48))


def _model(tokenizer):
    torch.manual_seed(0)
    return DecoderDecisionModel(
        tiny_decoder(len(tokenizer)), ExuConfig(encoder_name="tiny-qwen", backbone="decoder")
    )


def _args(data: Path, seed: int, **overrides) -> argparse.Namespace:
    values = {
        "data": data,
        "seed": seed,
        "max_updates": 2,
        "snapshot_every": 1,
        "probe_per_class": 4,
        "budget_minutes": 0.0,
        "device": "cpu",
    }
    values.update(overrides)
    return argparse.Namespace(**values)


TINY = probe.Recipe(model="tiny-qwen", max_length=64, batch_size=2, grad_accum=2)


def _run(tmp_path, tokenizer, seed: int, **overrides) -> dict:
    data = _dataset(tmp_path / "boolq.jsonl")
    return probe.train_probe(
        _args(data, seed, **overrides),
        TINY,
        tokenizer=tokenizer,
        model_factory=lambda: _model(tokenizer),
    )


def test_candidate_position_is_the_builders_not_a_token_search(tmp_path, builder, tokenizer):
    # The state says "yes" first, so a search for the id of "yes" would land in it.
    example = load_jsonl(_dataset(tmp_path / "d.jsonl"), "train")[0]
    encoded = [builder.build("yes " + example.state, example.question)]
    positions = probe.candidate_positions(builder, encoded)
    yes_id = tokenizer.convert_tokens_to_ids("yes")
    no_id = tokenizer.convert_tokens_to_ids("no")
    sequences = encoded[0].sequences
    assert sequences[0][positions[0]] == no_id
    assert sequences[1][positions[1]] == yes_id
    assert sequences[1].index(yes_id) < positions[1]
    assert all(position >= encoded[0].prefix_length for position in positions)


def test_candidate_position_refuses_a_sequence_without_the_decision_suffix(builder) -> None:
    class Encoded:
        sequences = ((5, 6, 7, 8),)
        prefix_length = 1

    with pytest.raises(probe.ProbeError, match="decision suffix"):
        probe.candidate_positions(builder, [Encoded()])


def test_padding_does_not_reach_either_readout(tmp_path, builder, tokenizer) -> None:
    model = _model(tokenizer)
    rows = load_jsonl(_dataset(tmp_path / "d.jsonl"), "train")
    short, long = rows[4], rows[3]
    assert len(short.state.split()) < len(long.state.split())
    together = probe.read_features(model, builder, [short, long], "cpu", batch_size=2)
    alone = [probe.read_features(model, builder, [row], "cpu") for row in (short, long)]
    for name in ("eos", "candidate", "logits"):
        for index in range(2):
            assert torch.allclose(together[name][index], alone[index][name][0], atol=1e-5)
    assert float(together["check"]) < 1e-4


def test_balanced_subset_is_balanced_fixed_and_refuses_a_short_class(tmp_path) -> None:
    rows = load_jsonl(_dataset(tmp_path / "d.jsonl", validation=8), "validation")
    first = probe.balanced_subset(rows, 3)
    assert [probe.label_of(e) for e in first].count(1) == 3
    assert [probe.label_of(e) for e in first].count(0) == 3
    assert [e.example_id for e in probe.balanced_subset(rows, 3)] == [e.example_id for e in first]
    with pytest.raises(probe.ProbeError, match="fewer than"):
        probe.balanced_subset(rows, 5)


def test_label_needs_two_options_and_no_tie(tmp_path) -> None:
    path = tmp_path / "tie.jsonl"
    record = _record("x", "train", "red", True)
    record["target"] = [0.5, 0.5]
    path.write_text(json.dumps(record) + "\n", encoding="utf-8")
    with pytest.raises(probe.ProbeError, match="tied"):
        probe.label_of(load_jsonl(path)[0])


def test_seeds_see_the_same_rows_and_the_same_number_of_updates(tmp_path, tokenizer) -> None:
    first = _run(tmp_path, tokenizer, 1)
    second = _run(tmp_path, tokenizer, 2)
    for key in ("train_ids_sha256", "probe_ids_sha256", "max_updates", "recipe"):
        assert first[key] == second[key]
    assert first["completed_updates"] == second["completed_updates"] == 2
    assert [s["update"] for s in first["snapshots"]] == [0, 1, 2]
    summary = probe.summarize([first, second])
    assert [s["seed"] for s in summary["seeds"]] == [1, 2]

    other = copy.deepcopy(second)
    other["probe_ids_sha256"] = "different"
    with pytest.raises(probe.ProbeError, match="not the same comparison"):
        probe.summarize([first, other])
    with pytest.raises(probe.ProbeError, match="share a seed"):
        probe.summarize([first, copy.deepcopy(first)])


def test_an_epoch_with_a_short_last_group_still_makes_every_update(tmp_path, tokenizer) -> None:
    # 12 rows in batches of 2 are 6 micro-batches; grad_accum 4 makes 2 updates.
    recipe = probe.Recipe(model="tiny-qwen", max_length=64, batch_size=2, grad_accum=4)
    record = probe.train_probe(
        _args(_dataset(tmp_path / "d.jsonl"), 3, max_updates=0, snapshot_every=5),
        recipe,
        tokenizer=tokenizer,
        model_factory=lambda: _model(tokenizer),
    )
    assert record["epoch_updates"] == 2
    assert record["completed_updates"] == 2
    assert record["snapshots"][-1]["update"] == 2


def test_more_updates_than_an_epoch_is_refused(tmp_path, tokenizer) -> None:
    with pytest.raises(probe.ProbeError, match="more than one epoch"):
        _run(tmp_path, tokenizer, 1, max_updates=50)


def test_an_exhausted_budget_is_reported_and_reads_inconclusive(tmp_path, tokenizer) -> None:
    record = _run(tmp_path, tokenizer, 1, budget_minutes=1e-9)
    assert record["status"] == "budget_exhausted"
    assert record["completed_updates"] < record["max_updates"]
    assert record["snapshots"][-1]["update"] == record["completed_updates"]
    summary = probe.summarize([record])
    assert any(finding.startswith("inconclusive") for finding in summary["findings"])


def _synthetic(train_loss: float, probe_nll: float, spread: float, probe_accuracy: float) -> dict:
    snapshot = {
        "update": 10,
        "probe_set": {"nll": probe_nll, "logit_margin_std": spread},
        "linear_probe": {
            "eos": {"accuracy": probe_accuracy, "nll": 0.5},
            "candidate": {"accuracy": 0.5, "nll": math.log(2.0)},
        },
    }
    updates = [{"train_loss": train_loss, "backbone_grad_norm": 1.0} for _ in range(8)]
    return {
        "seed": 1,
        "status": "complete",
        "snapshots": [snapshot, snapshot],
        "updates": updates,
        "train_ids_sha256": "a",
        "probe_ids_sha256": "b",
        "max_updates": 10,
        "recipe": {},
        "data_sha256": "c",
    }


def test_the_plateau_is_read_on_the_probe_set_not_on_the_training_loss() -> None:
    stuck = probe.signals(_synthetic(0.01, math.log(2.0), 0.001, 0.5))
    assert stuck["plateau"] is True
    learning = probe.signals(_synthetic(0.9, 0.45, 2.0, 0.5))
    assert learning["plateau"] is False


def test_findings_follow_the_decision_rule() -> None:
    eos_learns = probe.summarize([_synthetic(0.1, math.log(2.0), 0.001, 0.8)])
    assert any("optimization" in finding for finding in eos_learns["findings"])
    not_stuck = probe.summarize([_synthetic(0.1, 0.4, 2.0, 0.8)])
    assert any("not reproduced" in finding for finding in not_stuck["findings"])
    collapsed = _synthetic(0.1, math.log(2.0), 0.001, 0.5)
    for update in collapsed["updates"][-2:]:
        update["backbone_grad_norm"] = 1e-6
    assert any("numerics" in f for f in probe.summarize([collapsed])["findings"])


def test_linear_probe_finds_a_separable_signal_and_not_a_random_one() -> None:
    generator = torch.Generator().manual_seed(0)
    labels = torch.arange(64) % 2
    signal = torch.randn(64, 16, generator=generator)
    signal[:, 0] += labels.float() * 4.0 - 2.0
    assert probe.linear_probe(signal, labels)["accuracy"] > 0.85
    noise = torch.randn(64, 16, generator=generator)
    result = probe.linear_probe(noise, labels)
    assert result["accuracy"] < 0.8
    with pytest.raises(ValueError, match="rows"):
        probe.linear_probe(noise[:4], labels[:4])


def test_probe_folds_keep_both_labels_when_labels_alternate() -> None:
    # Folds by row index would put one label only in every held-out fold here.
    labels = torch.arange(64) % 2
    folds = probe.stratified_folds(labels, 4)
    for fold in range(4):
        held = labels[folds == fold]
        assert (held == 0).sum() == (held == 1).sum() == 8
