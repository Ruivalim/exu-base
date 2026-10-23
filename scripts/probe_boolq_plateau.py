"""A bounded probe of the balanced-BoolQ plateau of the decoder backbone.

On balanced BoolQ, one epoch of ``Qwen/Qwen3-0.6B`` with the decoder layout stayed at
exactly ``log 2`` on two seeds in three (BENCHMARKS.md, section 10). This script
reruns that recipe with every knob written out, and records what is needed to tell
the explanations apart:

- the training loss of every update, and the gradient norm of the head and of the
  backbone before clipping;
- at fixed updates, on a frozen, balanced probe set drawn from the validation
  split: the NLL against the ``uniform`` and ``prior`` bars, the Yes minus No logit,
  and how far apart the two candidates' representations are;
- the same representations read at two places, the end-of-sequence token the
  package reads and the candidate's own last token, and a linear probe fitted on
  each on the CPU (cross-validated on the probe set, the backbone frozen).

    uv run python scripts/probe_boolq_plateau.py run --data boolq-balanced.jsonl \
        --seed 17 --output artifacts/boolq-plateau
    uv run python scripts/probe_boolq_plateau.py summarize artifacts/boolq-plateau

``run`` writes ``seed-<seed>.json``. ``summarize`` refuses runs that did not see
the same training rows, probe rows and number of updates, and applies the decision
rule of the plan with the thresholds below, fixed before any run.

The second readout is a diagnostic. Nothing here changes the package's model or
writes a checkpoint.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import statistics
import sys
import time
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch
from torch import Tensor
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR

from exu.architecture import builder_for, model_from_pretrained
from exu.data import DecisionDataset, TrainingExample, load_jsonl
from exu.devices import autocast_context, resolve_device
from exu.model import ExuConfig, masked_log_softmax
from exu.scoring import proper_scoring_loss
from exu.sequence import SequenceConfig
from exu.train import lr_multiplier

PROBE_VERSION = 1
LOG2 = math.log(2.0)


@dataclass(frozen=True, slots=True)
class Recipe:
    """The section 10 BoolQ recipe, with the scheduler and warm-up written out."""

    model: str = "Qwen/Qwen3-0.6B"
    max_length: int = 512
    batch_size: int = 4
    grad_accum: int = 4
    encoder_lr: float = 1e-5
    head_lr: float = 1e-4
    weight_decay: float = 0.01
    max_grad_norm: float = 1.0
    lr_schedule: str = "constant"
    warmup_steps: int = 0
    spherical_weight: float = 0.75
    rps_weight: float = 1.0
    grad_checkpointing: bool = True


# Decision thresholds, fixed before the first run.
PLATEAU_NLL_MARGIN = 0.01  # probe-set NLL within this of log 2 ...
PLATEAU_LOGIT_SPREAD = 0.05  # ... and a Yes minus No logit spread under this
PROBE_MIN_ACCURACY = 0.60  # a linear probe "learns" at this held-out accuracy ...
PROBE_NLL_MARGIN = 0.02  # ... and a held-out NLL this far under log 2
GRADIENT_COLLAPSE = 0.01  # last-quarter median backbone norm under 1% of the first
PROBE_L2 = 1.0
PROBE_FOLDS = 4


class ProbeError(ValueError):
    """A run or a set of runs that cannot be compared or read."""


def label_of(example: TrainingExample) -> int:
    """The hard label of a two-option record: the index of its larger target."""
    if example.option_count != 2:
        raise ProbeError(f"{example.example_id}: the probe needs two options")
    first, second = example.target
    if first == second:
        raise ProbeError(f"{example.example_id}: a tied target has no hard label")
    return int(second > first)


def balanced_subset(
    examples: Sequence[TrainingExample], per_class: int, seed: int = 0
) -> list[TrainingExample]:
    """``per_class`` records of each label, drawn with a fixed seed, in id order."""
    if per_class < 1:
        raise ValueError("per_class must be positive")
    by_label: dict[int, list[TrainingExample]] = {0: [], 1: []}
    for example in examples:
        by_label[label_of(example)].append(example)
    rng = random.Random(seed)
    chosen: list[TrainingExample] = []
    for label, rows in sorted(by_label.items()):
        if len(rows) < per_class:
            raise ProbeError(f"label {label} has {len(rows)} rows, fewer than {per_class}")
        chosen += rng.sample(sorted(rows, key=lambda row: row.example_id), per_class)
    return sorted(chosen, key=lambda row: row.example_id)


def ids_hash(examples: Sequence[TrainingExample]) -> str:
    return hashlib.sha256("\n".join(e.example_id for e in examples).encode()).hexdigest()


def candidate_positions(builder: Any, encoded: Sequence[Any]) -> list[int]:
    """The position of each candidate's last token, from the builder's own sequences.

    Every sequence of the decoder layout ends with the builder's closing
    ``\\nDecision:`` and the end-of-sequence token. That suffix is encoded by the
    builder's tokenizer and checked against the actual sequence, so the position is
    never found by looking for a token id, and a tokenizer that merges across the
    boundary fails loudly instead of reading the wrong token.
    """
    tokenizer = builder.tokenizer
    suffix = (*tokenizer.encode("\nDecision:", add_special_tokens=False), tokenizer.eos_token_id)
    positions = []
    for item in encoded:
        for ids in item.sequences:
            if tuple(ids[-len(suffix) :]) != suffix:
                raise ProbeError("a sequence does not end with the builder's decision suffix")
            position = len(ids) - len(suffix) - 1
            if position < item.prefix_length:
                raise ProbeError("the candidate position falls inside the shared prefix")
            positions.append(position)
    return positions


@torch.no_grad()
def read_features(model, builder, examples, device, batch_size: int = 8) -> dict[str, Tensor]:
    """Logits and both readouts for every example, on the CPU in float32.

    ``eos`` is what the package's head reads, ``candidate`` the candidate's own last
    token. ``check`` is the largest gap between the logits rebuilt here and those of
    the package's forward pass on the same batch.
    """
    model.eval()
    eos_reads, candidate_reads, logits, gaps = [], [], [], []
    for start in range(0, len(examples), batch_size):
        chunk = examples[start : start + batch_size]
        encoded = [builder.build(e.state, e.question, e.context) for e in chunk]
        inputs = builder.tensors(encoded, device)
        candidates = torch.tensor(candidate_positions(builder, encoded), device=device)
        with autocast_context(device):
            hidden = model.backbone(
                input_ids=inputs["input_ids"],
                attention_mask=inputs["attention_mask"],
                use_cache=False,
            ).last_hidden_state
            rows = torch.arange(hidden.size(0), device=hidden.device)
            eos = hidden[rows, inputs["read_positions"]].float()
            candidate = hidden[rows, candidates].float()
            scores = model.score(model.norm(eos)).squeeze(-1).float()
            reference = model(**inputs).logits.float()
        width = len(chunk[0].question.options)
        packed = scores.view(len(chunk), width)
        gaps.append(float((packed - reference[:, :width]).abs().max().item()))
        eos_reads.append(eos.view(len(chunk), width, -1).cpu())
        candidate_reads.append(candidate.view(len(chunk), width, -1).cpu())
        logits.append(packed.cpu())
    return {
        "eos": torch.cat(eos_reads),
        "candidate": torch.cat(candidate_reads),
        "logits": torch.cat(logits),
        "check": torch.tensor(max(gaps)),
    }


def stratified_folds(labels: Tensor, folds: int) -> Tensor:
    """The fold of each row, by its position among the rows of its label.

    Folds by row index alone can put a single label in a held-out fold and tilt the
    training folds when labels come in a pattern; this keeps every fold's balance.
    """
    fold_of = torch.empty(labels.numel(), dtype=torch.long)
    for label in labels.unique():
        members = (labels == label).nonzero().flatten()
        fold_of[members] = torch.arange(members.numel()) % folds
    return fold_of


def linear_probe(
    features: Tensor, labels: Tensor, *, folds: int = PROBE_FOLDS, l2: float = PROBE_L2
) -> dict[str, float]:
    """Held-out accuracy and NLL of a logistic regression, stratified k-fold.

    Features are standardized with the training fold's statistics only. Fixed L2,
    fixed folds: nothing here is tuned on the result.
    """
    if features.dim() != 2 or labels.dim() != 1 or features.size(0) != labels.size(0):
        raise ValueError("features must be (rows, dims) and labels (rows,)")
    if features.size(0) < folds * 2:
        raise ValueError("too few rows for the folds")
    rows = features.size(0)
    fold_of = stratified_folds(labels, folds)
    correct, losses = 0, []
    for fold in range(folds):
        train, held = fold_of != fold, fold_of == fold
        x, y = features[train].double(), labels[train].double()
        mean, std = x.mean(0), x.std(0).clamp_min(1e-6)
        x = (x - mean) / std
        weight = torch.zeros(x.size(1), dtype=torch.float64, requires_grad=True)
        bias = torch.zeros((), dtype=torch.float64, requires_grad=True)
        optimizer = torch.optim.LBFGS([weight, bias], max_iter=200, line_search_fn="strong_wolfe")

        def closure(x=x, y=y, weight=weight, bias=bias, optimizer=optimizer) -> Tensor:
            optimizer.zero_grad()
            margin = x @ weight + bias
            loss = torch.nn.functional.binary_cross_entropy_with_logits(margin, y)
            loss = loss + l2 * weight.pow(2).sum() / x.size(0)
            loss.backward()
            return loss

        with torch.enable_grad():
            optimizer.step(closure)
        with torch.no_grad():
            margin = ((features[held].double() - mean) / std) @ weight + bias
            target = labels[held].double()
            losses.append(
                torch.nn.functional.binary_cross_entropy_with_logits(
                    margin, target, reduction="sum"
                ).item()
            )
            correct += int(((margin > 0).double() == target).sum().item())
    return {"accuracy": correct / rows, "nll": sum(losses) / rows}


def snapshot(model, builder, probe_rows, prior_yes: float, device, update: int) -> dict:
    """What the probe set says at one update. The backbone is not trained here."""
    features = read_features(model, builder, probe_rows, device)
    labels = torch.tensor([label_of(e) for e in probe_rows])
    logits = features["logits"]
    log_probabilities = torch.log_softmax(logits, dim=-1)
    nll = float(-log_probabilities[torch.arange(len(labels)), labels].mean().item())
    margin = logits[:, 1] - logits[:, 0]
    prior = torch.tensor([1.0 - prior_yes, prior_yes]).log()
    prior_nll = float(-prior[labels].mean().item())
    result: dict[str, Any] = {
        "update": update,
        "probe_set": {
            "rows": len(labels),
            "nll": nll,
            "uniform_nll": LOG2,
            "prior_nll": prior_nll,
            "accuracy": float(((margin > 0).long() == labels).float().mean().item()),
            "logit_margin_mean": float(margin.mean().item()),
            "logit_margin_std": float(margin.std().item()),
        },
        "readout_check_max_abs": float(features["check"].item()),
        "linear_probe": {},
    }
    for name in ("eos", "candidate"):
        reads = features[name]
        difference = reads[:, 1] - reads[:, 0]
        norms = difference.norm(dim=-1)
        cosine = torch.nn.functional.cosine_similarity(reads[:, 1], reads[:, 0], dim=-1)
        result[f"{name}_difference"] = {
            "norm_mean": float(norms.mean().item()),
            "norm_std": float(norms.std().item()),
            "cosine_mean": float(cosine.mean().item()),
        }
        result["linear_probe"][name] = linear_probe(difference, labels)
    return result


def train_probe(
    args: argparse.Namespace, recipe: Recipe, *, tokenizer: Any = None, model_factory: Any = None
) -> dict[str, Any]:
    """Train one seed and record it. ``tokenizer`` and ``model_factory`` are for tests."""
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    device = resolve_device(args.device)
    config = ExuConfig(encoder_name=recipe.model, backbone="decoder")
    if tokenizer is None:
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(recipe.model)
    # exu-train's default: a header budget of 192, or the whole sequence if shorter.
    sequence = SequenceConfig(
        max_length=recipe.max_length, header_budget=min(192, recipe.max_length)
    )
    builder = builder_for(tokenizer, sequence, config)
    train_rows = load_jsonl(args.data, "train")
    probe_rows = balanced_subset(load_jsonl(args.data, "validation"), args.probe_per_class)
    prior_yes = sum(label_of(e) for e in train_rows) / len(train_rows)

    model = model_from_pretrained(config) if model_factory is None else model_factory()
    if recipe.grad_checkpointing and hasattr(model.backbone, "gradient_checkpointing_enable"):
        model.backbone.gradient_checkpointing_enable()
    model = model.to(device)
    backbone_ids = {id(p) for p in model.backbone.parameters()}
    head = [p for p in model.parameters() if id(p) not in backbone_ids]
    optimizer = AdamW(
        [
            {"params": list(model.backbone.parameters()), "lr": recipe.encoder_lr},
            {"params": head, "lr": recipe.head_lr},
        ],
        weight_decay=recipe.weight_decay,
        foreach=False,
    )
    dataset = DecisionDataset(train_rows, builder)
    generator = torch.Generator().manual_seed(args.seed)
    loader = torch.utils.data.DataLoader(
        dataset,
        batch_size=recipe.batch_size,
        shuffle=True,
        collate_fn=dataset.collate,
        generator=generator,
    )
    epoch_updates = math.ceil(len(loader) / recipe.grad_accum)
    max_updates = args.max_updates or epoch_updates
    if max_updates > epoch_updates:
        raise ProbeError(f"--max-updates {max_updates} is more than one epoch ({epoch_updates})")
    scheduler = LambdaLR(
        optimizer,
        lambda u: lr_multiplier(u, max_updates, recipe.warmup_steps, recipe.lr_schedule),
    )

    record: dict[str, Any] = {
        "probe_version": PROBE_VERSION,
        "seed": args.seed,
        "recipe": asdict(recipe),
        "data": str(args.data),
        "data_sha256": _sha256(Path(args.data)),
        "train_rows": len(train_rows),
        "train_ids_sha256": ids_hash(train_rows),
        "probe_rows": len(probe_rows),
        "probe_ids_sha256": ids_hash(probe_rows),
        "probe_source": "validation split, balanced subset, sampling seed 0",
        "prior_yes_on_train": prior_yes,
        "max_updates": max_updates,
        "epoch_updates": epoch_updates,
        "budget_minutes": args.budget_minutes,
        "device": str(device),
        "updates": [],
        "snapshots": [],
    }
    started = time.monotonic()
    record["snapshots"].append(snapshot(model, builder, probe_rows, prior_yes, device, 0))
    _log(record["snapshots"][-1])
    model.train()
    update, pending, losses, group = 0, 0, [], recipe.grad_accum
    status = "complete"
    for index, batch in enumerate(loader):
        if pending == 0:
            # The last group of an epoch can be short; weigh it by its own size.
            group = min(recipe.grad_accum, len(loader) - index)
        moved = batch.to(device)
        with autocast_context(device):
            output = model(**moved.model_inputs())
            log_probabilities = masked_log_softmax(output.logits, moved.option_mask)
            loss = proper_scoring_loss(
                log_probabilities,
                moved.targets,
                moved.option_mask,
                moved.ordinal_mask,
                spherical_weight=recipe.spherical_weight,
                rps_weight=recipe.rps_weight,
            )
        (loss / group).backward()
        losses.append(float(loss.detach().item()))
        pending += 1
        if pending < group:
            continue
        head_norm = _norm(head)
        backbone_norm = _norm(model.backbone.parameters())
        total = float(torch.nn.utils.clip_grad_norm_(model.parameters(), recipe.max_grad_norm))
        lr = scheduler.get_last_lr()
        optimizer.step()
        scheduler.step()
        optimizer.zero_grad(set_to_none=True)
        update += 1
        record["updates"].append(
            {
                "update": update,
                "train_loss": sum(losses) / len(losses),
                "grad_norm": total,
                "head_grad_norm": head_norm,
                "backbone_grad_norm": backbone_norm,
                "lr": lr,
            }
        )
        pending, losses = 0, []
        if update % args.snapshot_every == 0 or update == max_updates:
            record["snapshots"].append(
                snapshot(model, builder, probe_rows, prior_yes, device, update)
            )
            _log(record["snapshots"][-1])
            model.train()
        if update >= max_updates:
            break
        if args.budget_minutes and (time.monotonic() - started) / 60 > args.budget_minutes:
            status = "budget_exhausted"
            break
    if status == "budget_exhausted" and record["snapshots"][-1]["update"] != update:
        record["snapshots"].append(snapshot(model, builder, probe_rows, prior_yes, device, update))
    record["status"] = status
    record["completed_updates"] = update
    record["seconds"] = time.monotonic() - started
    record["seconds_per_update"] = record["seconds"] / max(update, 1)
    return record


def signals(record: dict[str, Any]) -> dict[str, Any]:
    """The decision-rule signals of one run, with the fixed thresholds above."""
    first, last = record["snapshots"][0], record["snapshots"][-1]
    plateau = (
        last["probe_set"]["nll"] >= LOG2 - PLATEAU_NLL_MARGIN
        and last["probe_set"]["logit_margin_std"] < PLATEAU_LOGIT_SPREAD
    )

    def learns(probe: dict[str, float]) -> bool:
        return probe["accuracy"] >= PROBE_MIN_ACCURACY and probe["nll"] <= LOG2 - PROBE_NLL_MARGIN

    norms = [u["backbone_grad_norm"] for u in record["updates"]]
    quarter = max(len(norms) // 4, 1)
    collapsed = bool(norms) and statistics.median(norms[-quarter:]) < GRADIENT_COLLAPSE * max(
        statistics.median(norms[:quarter]), 1e-12
    )
    return {
        "seed": record["seed"],
        "status": record["status"],
        "plateau": plateau,
        "probe_set_nll": last["probe_set"]["nll"],
        "logit_margin_std": last["probe_set"]["logit_margin_std"],
        "eos_probe_learns": learns(last["linear_probe"]["eos"]),
        "candidate_probe_learns": learns(last["linear_probe"]["candidate"]),
        "eos_probe_learns_at_start": learns(first["linear_probe"]["eos"]),
        "candidate_probe_learns_at_start": learns(first["linear_probe"]["candidate"]),
        "gradient_collapsed": collapsed,
    }


def summarize(records: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Compare runs and read the plan's decision rule off their signals."""
    if not records:
        raise ProbeError("no runs to summarize")
    keys = ("train_ids_sha256", "probe_ids_sha256", "max_updates", "recipe", "data_sha256")
    for key in keys:
        if len({json.dumps(r[key], sort_keys=True) for r in records}) != 1:
            raise ProbeError(f"runs differ in {key}: not the same comparison")
    if len({r["seed"] for r in records}) != len(records):
        raise ProbeError("two runs share a seed")
    per_seed = [signals(r) for r in sorted(records, key=lambda r: r["seed"])]
    stuck = [s for s in per_seed if s["plateau"]]
    findings = []
    if any(s["status"] != "complete" for s in per_seed):
        findings.append("inconclusive: the budget ran out before the common number of updates")
    if not stuck:
        findings.append("plateau not reproduced: no seed ended on it under this budget")
    if any(s["gradient_collapsed"] for s in stuck):
        findings.append("gradient collapsed on a stuck seed: check execution and numerics first")
    if stuck and all(s["eos_probe_learns"] for s in stuck):
        findings.append("a probe at the EOS read learns where training does not: optimization")
    if stuck and all(s["candidate_probe_learns"] and not s["eos_probe_learns"] for s in stuck):
        findings.append("only the candidate-token read carries the answer: test that readout")
    if stuck and not findings:
        findings.append("inconclusive: the signals of the stuck seeds do not agree")
    return {"seeds": per_seed, "findings": findings}


def _norm(parameters) -> float:
    grads = [p.grad.detach().float().norm() for p in parameters if p.grad is not None]
    return float(torch.stack(grads).norm().item()) if grads else 0.0


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _log(item: dict[str, Any]) -> None:
    probe = item["probe_set"]
    print(
        f"update {item['update']}: probe nll {probe['nll']:.4f} margin std "
        f"{probe['logit_margin_std']:.4f} eos probe {item['linear_probe']['eos']['accuracy']:.3f}"
        f" candidate probe {item['linear_probe']['candidate']['accuracy']:.3f}",
        flush=True,
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Bounded probe of the balanced-BoolQ plateau.")
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run", help="train one seed and record the probe")
    run.add_argument("--data", required=True, type=Path)
    run.add_argument("--seed", required=True, type=int)
    run.add_argument("--output", required=True, type=Path, help="directory for seed-<s>.json")
    run.add_argument("--max-updates", type=int, default=0, help="0 is one epoch")
    run.add_argument("--snapshot-every", type=int, default=50)
    run.add_argument("--probe-per-class", type=int, default=256)
    run.add_argument("--budget-minutes", type=float, default=0.0, help="0 is no cap")
    run.add_argument("--device", default="auto")
    summary = commands.add_parser("summarize", help="compare the seeds of one directory")
    summary.add_argument("directory", type=Path)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "summarize":
        paths = sorted(args.directory.glob("seed-*.json"))
        result = summarize([json.loads(p.read_text(encoding="utf-8")) for p in paths])
        print(json.dumps(result, indent=2))
        return 0
    if args.snapshot_every < 1:
        raise SystemExit("--snapshot-every must be positive")
    target = args.output / f"seed-{args.seed}.json"
    if target.exists():
        print(f"error: {target} exists, refusing to overwrite", file=sys.stderr)
        return 2
    record = train_probe(args, Recipe())
    args.output.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"status": record["status"], "output": str(target)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
