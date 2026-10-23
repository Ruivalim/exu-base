"""Generate the executable-policy pilot: 400 rows, calibration and test only.

A policy has two integer thresholds: a base rule every request must meet, and a
conditional rule that applies only when a category field takes one value::

    Approve a refund request only if the amount is at most 120 dollars.
    If the item category is electronics, the days since purchase must also be
    under 30.

The question is ``noul`` ("does the request comply?"), the policy is the record's
``context`` and the request is its ``state``. The label comes from executing the
structured rule, never from an annotator.

Ten domains give two rule groups each (20 groups). Every group is written four
ways, ``metadata.phrasing``:

- ``canonical``: the rule as drawn.
- ``equivalent_threshold``: the same wording with each threshold restated across
  its boundary, "at most 120" as "under 121". Exact because every field is an
  integer.
- ``paraphrase``: another sentence structure, the canonical thresholds.
- ``paraphrase_equivalent``: a rule of denial, "deny when over 120", which is the
  same rule again.

and asked about five requests, ``metadata.probe``:

- ``threshold_equal``: the base field sits exactly on its threshold.
- ``past_threshold``: one step past it, on the failing side.
- ``irrelevant_rule``: the conditional rule does not apply (its condition is
  false) and the request would break it if it did.
- ``condition_violated``: the conditional rule applies and is broken.
- ``condition_equal``: the conditional rule applies and its field sits exactly
  on its threshold.

The four phrasings of one request share ``case_id``, and a whole rule group
shares ``metadata.rule_group`` and its split: half the groups are calibration,
half are test, and no group is equivalent to one in the other split. There is no
training split: this is a pilot for a model trained elsewhere.

Usage::

    uv run python scripts/generate_policy_diagnostics.py \\
        --seed 20261014 --output artifacts/policy-v1
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from exu.data import TrainingExample, load_jsonl

GENERATOR = "policy_diagnostics"
VERSION = "1"
DEFAULT_SEED = 20261014
DEFAULT_OUTPUT = Path("artifacts/policy-v1")
SPLITS = ("calibration", "test")
PHRASINGS = ("canonical", "equivalent_threshold", "paraphrase", "paraphrase_equivalent")
PROBES = (
    "threshold_equal",
    "past_threshold",
    "irrelevant_rule",
    "condition_violated",
    "condition_equal",
)
INSTRUCTION = "Does this {noun} comply with the policy in the context?"
SPLIT_RULE = (
    "Each domain has two rule groups; group 0 of every domain is calibration and group 1 "
    "is test, so the split is by rule group and never by row. All phrasings and probes of "
    "a group stay in its split, and the four phrasings of one request share case_id. "
    "Thresholds come from random.Random seeded with '<seed>:<domain>:<group>'."
)

UPPER, LOWER = "upper", "lower"
_WORDS = {
    "<=": "at most {v} {u}",
    "<": "under {v} {u}",
    ">=": "at least {v} {u}",
    ">": "over {v} {u}",
}
_PARAPHRASE = {
    "<=": "{v} {u} or less",
    "<": "less than {v} {u}",
    ">=": "{v} {u} or more",
    ">": "more than {v} {u}",
}
_OPS = {(UPPER, True): "<=", (UPPER, False): "<", (LOWER, True): ">=", (LOWER, False): ">"}
_NEGATE = {"<=": ">", "<": ">=", ">=": "<", ">": "<="}


@dataclass(frozen=True, slots=True)
class Threshold:
    """``field op value`` over integers."""

    field: str
    op: str
    value: int

    def holds(self, state: Mapping[str, Any]) -> bool:
        x = state[self.field]
        return {
            "<=": x <= self.value,
            "<": x < self.value,
            ">=": x >= self.value,
            ">": x > self.value,
        }[self.op]

    @property
    def inclusive(self) -> bool:
        return self.op in ("<=", ">=")

    def equivalent(self) -> Threshold:
        """The same set of integers written across the boundary: ``<= 5`` is ``< 6``."""
        op, value = {
            "<=": ("<", self.value + 1),
            "<": ("<=", self.value - 1),
            ">=": (">", self.value - 1),
            ">": (">=", self.value + 1),
        }[self.op]
        return Threshold(self.field, op, value)

    def negated(self) -> Threshold:
        """The integers this threshold refuses."""
        return Threshold(self.field, _NEGATE[self.op], self.value)

    def canonical(self) -> tuple[str, str, int]:
        """Inclusive form, so equivalent thresholds compare equal."""
        rule = self if self.inclusive else self.equivalent()
        return rule.field, rule.op, rule.value


@dataclass(frozen=True, slots=True)
class Rule:
    """Approve when ``base`` holds and, if ``trigger`` matches, ``conditional`` holds too."""

    base: Threshold
    trigger_field: str
    trigger_value: str
    conditional: Threshold

    def applies(self, state: Mapping[str, Any]) -> bool:
        return state[self.trigger_field] == self.trigger_value

    def approves(self, state: Mapping[str, Any]) -> bool:
        return self.base.holds(state) and (not self.applies(state) or self.conditional.holds(state))

    def equivalent(self) -> Rule:
        return replace(self, base=self.base.equivalent(), conditional=self.conditional.equivalent())

    def key(self) -> tuple[Any, ...]:
        """Equal for two rules that approve exactly the same integer requests."""
        return (
            self.base.canonical(),
            self.trigger_field,
            self.trigger_value,
            self.conditional.canonical(),
        )


@dataclass(frozen=True, slots=True)
class Field:
    name: str
    label: str
    unit: str
    low: int
    high: int
    direction: str


@dataclass(frozen=True, slots=True)
class Domain:
    id: str
    noun: str
    base: Field
    trigger: str
    trigger_label: str
    trigger_value: str
    other_values: tuple[str, ...]
    conditional: Field
    extra: tuple[str, str]
    """A field no rule reads, so a request carries more than the policy asks about."""


DOMAINS: tuple[Domain, ...] = (
    Domain(
        "refunds",
        "refund request",
        Field("amount_usd", "the amount", "dollars", 20, 500, UPPER),
        "item_category",
        "the item category",
        "electronics",
        ("clothing", "books", "toys"),
        Field("days_since_purchase", "the days since purchase", "days", 1, 120, UPPER),
        ("channel", "web"),
    ),
    Domain(
        "expenses",
        "expense claim",
        Field("claim_eur", "the claimed amount", "euros", 10, 900, UPPER),
        "expense_type",
        "the expense type",
        "travel",
        ("meals", "software", "training"),
        Field("receipt_age_days", "the receipt age", "days", 1, 90, UPPER),
        ("cost_centre", "operations"),
    ),
    Domain(
        "credit",
        "credit limit increase",
        Field("credit_score", "the credit score", "points", 500, 850, LOWER),
        "employment",
        "the employment type",
        "self-employed",
        ("salaried", "contract", "retired"),
        Field("months_of_statements", "the months of bank statements", "months", 1, 36, LOWER),
        ("branch", "online"),
    ),
    Domain(
        "shipping",
        "expedite request",
        Field("parcel_kg", "the parcel weight", "kilograms", 1, 70, UPPER),
        "destination",
        "the destination",
        "overseas",
        ("domestic", "regional", "remote"),
        Field("declared_value_usd", "the declared value", "dollars", 10, 2000, UPPER),
        ("carrier", "ground"),
    ),
    Domain(
        "access",
        "admin access request",
        Field("tenure_months", "the tenure", "months", 0, 120, LOWER),
        "employment",
        "the employment type",
        "contractor",
        ("employee", "intern", "partner"),
        Field("training_score", "the security training score", "points", 0, 100, LOWER),
        ("office", "remote"),
    ),
    Domain(
        "returns",
        "return request",
        Field("days_since_delivery", "the days since delivery", "days", 0, 90, UPPER),
        "condition",
        "the item condition",
        "opened",
        ("sealed", "damaged in transit", "defective"),
        Field("restock_fee_usd", "the restocking fee", "dollars", 0, 80, UPPER),
        ("store", "downtown"),
    ),
    Domain(
        "discounts",
        "discount request",
        Field("order_total_usd", "the order total", "dollars", 50, 5000, LOWER),
        "customer_tier",
        "the customer tier",
        "new",
        ("silver", "gold", "platinum"),
        Field("discount_percent", "the requested discount", "percent", 1, 40, UPPER),
        ("sales_rep", "north"),
    ),
    Domain(
        "rentals",
        "car rental booking",
        Field("driver_age", "the driver's age", "years", 18, 80, LOWER),
        "vehicle_class",
        "the vehicle class",
        "van",
        ("compact", "sedan", "suv"),
        Field("licence_years", "the years with a licence", "years", 0, 40, LOWER),
        ("pickup", "airport"),
    ),
    Domain(
        "grants",
        "grant application",
        Field("budget_k", "the budget", "thousand dollars", 5, 300, UPPER),
        "category",
        "the budget category",
        "equipment",
        ("travel", "staff", "events"),
        Field("quotes_attached", "the number of quotes attached", "quotes", 0, 6, LOWER),
        ("programme", "regional"),
    ),
    Domain(
        "overtime",
        "overtime request",
        Field("weekly_hours", "the hours already worked this week", "hours", 20, 60, UPPER),
        "shift",
        "the shift",
        "night",
        ("morning", "afternoon", "weekend"),
        Field("rest_hours", "the hours of rest since the last shift", "hours", 4, 24, LOWER),
        ("site", "plant two"),
    ),
)


@dataclass(frozen=True, slots=True)
class Group:
    domain: Domain
    index: int
    rule: Rule
    split: str

    @property
    def id(self) -> str:
        return f"{self.domain.id}-{self.index}"


def _threshold(rng: random.Random, field: Field, inclusive: bool) -> Threshold:
    # Away from the ends, so every probe value is in range.
    margin = max(2, (field.high - field.low) // 5)
    value = rng.randint(field.low + margin, field.high - margin)
    return Threshold(field.name, _OPS[field.direction, inclusive], value)


def build_group(seed: int, domain: Domain, index: int) -> Group:
    rng = random.Random(f"{seed}:{domain.id}:{index}")
    # Group 0 has an inclusive base and an exclusive conditional, group 1 the
    # reverse, so equality lands on both labels.
    rule = Rule(
        _threshold(rng, domain.base, index == 0),
        domain.trigger,
        domain.trigger_value,
        _threshold(rng, domain.conditional, index == 1),
    )
    return Group(domain, index, rule, SPLITS[index])


def groups(seed: int = DEFAULT_SEED) -> list[Group]:
    return [build_group(seed, domain, index) for domain in DOMAINS for index in (0, 1)]


# Requests. Each probe pins the fields it is about and draws the rest from the
# passing side, so a probe tests one thing.


def _passing(rng: random.Random, threshold: Threshold, field: Field) -> int:
    values = [v for v in range(field.low, field.high + 1) if threshold.holds({field.name: v})]
    return rng.choice(values)


def _failing(rng: random.Random, threshold: Threshold, field: Field) -> int:
    values = [v for v in range(field.low, field.high + 1) if not threshold.holds({field.name: v})]
    return rng.choice(values)


def _past(threshold: Threshold) -> int:
    """The first integer past the boundary on the failing side."""
    return threshold.value + 1 if threshold.op in ("<=", "<") else threshold.value - 1


def request(seed: int, group: Group, probe: str) -> dict[str, Any]:
    rng = random.Random(f"{seed}:{group.id}:{probe}")
    domain, rule = group.domain, group.rule
    state: dict[str, Any] = {
        "request_id": f"R-{rng.randrange(10000, 100000)}",
        domain.base.name: _passing(rng, rule.base, domain.base),
        domain.trigger: rng.choice(domain.other_values),
        domain.conditional.name: _passing(rng, rule.conditional, domain.conditional),
        domain.extra[0]: domain.extra[1],
    }
    if probe == "threshold_equal":
        state[domain.base.name] = rule.base.value
    elif probe == "past_threshold":
        state[domain.base.name] = _past(rule.base)
    elif probe == "irrelevant_rule":
        state[domain.conditional.name] = _failing(rng, rule.conditional, domain.conditional)
    elif probe == "condition_violated":
        state[domain.trigger] = domain.trigger_value
        state[domain.conditional.name] = _failing(rng, rule.conditional, domain.conditional)
    elif probe == "condition_equal":
        state[domain.trigger] = domain.trigger_value
        state[domain.conditional.name] = rule.conditional.value
    else:
        raise ValueError(f"unknown probe {probe!r}")
    return state


# Policy text. Every phrasing is rendered from a structured rule, and that rule is
# what the tests execute, so a phrasing cannot say one thing and be scored on
# another.


def _bound(threshold: Threshold, field: Field, words: Mapping[str, str]) -> str:
    return words[threshold.op].format(v=threshold.value, u=field.unit)


def phrasing_rule(rule: Rule, phrasing: str) -> Rule:
    """The structured rule a phrasing is written from."""
    return (
        rule.equivalent() if phrasing in ("equivalent_threshold", "paraphrase_equivalent") else rule
    )


def policy_text(domain: Domain, rule: Rule, phrasing: str) -> str:
    written = phrasing_rule(rule, phrasing)
    base, conditional = domain.base, domain.conditional
    if phrasing in ("canonical", "equivalent_threshold"):
        return (
            f"Approve a {domain.noun} only if {base.label} is "
            f"{_bound(written.base, base, _WORDS)}. If {domain.trigger_label} is "
            f"{domain.trigger_value}, {conditional.label} must also be "
            f"{_bound(written.conditional, conditional, _WORDS)}."
        )
    if phrasing == "paraphrase":
        return (
            f"A {domain.noun} qualifies when {base.label} comes to "
            f"{_bound(written.base, base, _PARAPHRASE)}. For {domain.trigger_value} cases "
            f"({domain.trigger_label}), {conditional.label} has to be "
            f"{_bound(written.conditional, conditional, _PARAPHRASE)} as well; other cases "
            "skip that check."
        )
    if phrasing == "paraphrase_equivalent":
        return (
            f"Deny any {domain.noun} where {base.label} is "
            f"{_bound(written.base.negated(), base, _WORDS)}. When {domain.trigger_label} is "
            f"{domain.trigger_value}, also deny it if {conditional.label} is "
            f"{_bound(written.conditional.negated(), conditional, _WORDS)}. Approve everything "
            "else."
        )
    raise ValueError(f"unknown phrasing {phrasing!r}")


def generate(seed: int = DEFAULT_SEED) -> list[dict[str, Any]]:
    records = []
    for group in groups(seed):
        for probe in PROBES:
            state = request(seed, group, probe)
            label = group.rule.approves(state)
            case_id = f"pol-{group.id}-{probe}"
            for phrasing in PHRASINGS:
                records.append(
                    {
                        "id": f"{case_id}-{phrasing}",
                        "case_id": case_id,
                        "split": group.split,
                        "family": f"policy-{group.domain.id}",
                        "language": "en",
                        "context": policy_text(group.domain, group.rule, phrasing),
                        "state": state,
                        "question": {
                            "kind": "noul",
                            "instruction": INSTRUCTION.format(noun=group.domain.noun),
                            "options": [{"name": "No"}, {"name": "Yes"}],
                        },
                        "target": [0.0, 1.0] if label else [1.0, 0.0],
                        "metadata": {
                            "generator": GENERATOR,
                            "generator_version": VERSION,
                            "rule_group": group.id,
                            "phrasing": phrasing,
                            "probe": probe,
                        },
                    }
                )
    problems = validate_records(records, seed)
    if problems:
        raise ValueError("generated records are invalid:\n" + "\n".join(problems[:20]))
    return records


def validate_records(records: Sequence[Mapping[str, Any]], seed: int) -> list[str]:
    """Load every record, re-execute its rule and check the grouping and the state."""
    problems: list[str] = []
    by_id = {group.id: group for group in groups(seed)}
    splits: dict[str, set[str]] = defaultdict(set)
    case_splits: dict[str, set[str]] = defaultdict(set)
    for record in records:
        try:
            TrainingExample.from_record(record)
        except ValueError as error:
            problems.append(f"{record.get('id')}: {error}")
            continue
        metadata = record["metadata"]
        group = by_id.get(metadata.get("rule_group", ""))
        if group is None:
            problems.append(f"{record['id']}: unknown rule group")
            continue
        splits[group.id].add(record["split"])
        case_splits[record["case_id"]].add(record["split"])
        state = record["state"]
        expected = phrasing_rule(group.rule, metadata["phrasing"]).approves(state)
        if record["target"] != ([0.0, 1.0] if expected else [1.0, 0.0]):
            problems.append(f"{record['id']}: target disagrees with the rule")
        problems.extend(leak_problems(record, group))
    for group_id, seen in splits.items():
        if seen != {by_id[group_id].split}:
            problems.append(f"{group_id}: rule group spans splits {sorted(seen)}")
    problems.extend(f"{case}: case spans splits" for case, s in case_splits.items() if len(s) > 1)
    keys: dict[tuple[Any, ...], set[str]] = defaultdict(set)
    for group in by_id.values():
        keys[group.rule.key()].add(group.split)
    if any(len(seen) > 1 for seen in keys.values()):
        problems.append("an equivalent rule appears in more than one split")
    return problems


def leak_problems(record: Mapping[str, Any], group: Group) -> list[str]:
    """The state holds the request's own fields, nothing the generator knows."""
    domain = group.domain
    allowed = {"request_id", domain.base.name, domain.trigger, domain.conditional.name}
    allowed.add(domain.extra[0])
    state = record["state"]
    problems = []
    if set(state) != allowed:
        problems.append(f"{record['id']}: unexpected state fields")
    text = json.dumps(state).lower()
    metadata = record["metadata"]
    for value in (metadata["probe"], metadata["phrasing"], metadata["rule_group"]):
        if value.lower() in text:
            problems.append(f"{record['id']}: the state contains {value!r}")
    for word in ("approve", "deny", "comply", "label", "target", "policy"):
        if word in text:
            problems.append(f"{record['id']}: the state contains {word!r}")
    return problems


def counts(records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    by_split: dict[str, dict[str, int]] = {}
    for split in SPLITS:
        rows = [r for r in records if r["split"] == split]
        by_split[split] = {
            "rows": len(rows),
            "cases": len({r["case_id"] for r in rows}),
            "rule_groups": len({r["metadata"]["rule_group"] for r in rows}),
            "yes": sum(r["target"][1] == 1.0 for r in rows),
        }
    return {
        "rows": len(records),
        "cases": len({r["case_id"] for r in records}),
        "rule_groups": len({r["metadata"]["rule_group"] for r in records}),
        "by_split": by_split,
        "rows_by_probe": dict(sorted(Counter(r["metadata"]["probe"] for r in records).items())),
    }


def jsonl(records: Sequence[Mapping[str, Any]]) -> str:
    return "".join(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n" for r in records)


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def manifest(records: Sequence[Mapping[str, Any]], seed: int) -> dict[str, Any]:
    return {
        "generator": GENERATOR,
        "version": VERSION,
        "seed": seed,
        "records": "records.jsonl",
        "counts": counts(records),
        "split_rule": SPLIT_RULE,
        "labels": "deterministic oracle: Rule.approves over the structured rule",
        "sha256": {
            "records.jsonl": sha256(jsonl(records).encode("utf-8")),
            "generator": sha256(Path(__file__).read_bytes()),
        },
    }


def write(output: Path, records: Sequence[Mapping[str, Any]], seed: int, force: bool) -> None:
    paths = (output / "records.jsonl", output / "manifest.json")
    if not force and any(path.exists() for path in paths):
        raise SystemExit(f"{output} already holds a generated set; pass --force to replace it")
    output.mkdir(parents=True, exist_ok=True)
    paths[0].write_text(jsonl(records), encoding="utf-8")
    paths[1].write_text(
        json.dumps(manifest(records, seed), indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    load_jsonl(paths[0])  # the package loader is the contract


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--force", action="store_true", help="replace an existing set")
    args = parser.parse_args(argv)
    records = generate(args.seed)
    write(args.output, records, args.seed, args.force)
    summary = counts(records)
    print(
        f"wrote {summary['rows']} rows, {summary['cases']} cases in "
        f"{summary['rule_groups']} rule groups to {args.output}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
