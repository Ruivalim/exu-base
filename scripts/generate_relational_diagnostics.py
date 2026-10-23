"""Generate the relational decision diagnostic: 960 rows in 480 pairs.

A pair is two questions about one state, with one instruction, that differ only in
their option set or only in their option order. Four families, each with 120
pairs (60 train, 20 validation, 40 test):

- ``median``: pick the candidate whose value is the median of the listed ones.
- ``proximity``: pick the candidate nearest a reference that is either the
  midpoint of the listed range (depends on the set) or a value in the state
  (does not).
- ``residual_route``: route a ticket to the one listed team that covers its
  topic; the residual route takes it when no listed team or several do.
- ``ordinal_scale``: place a reading on a scale whose bands shift by one between
  the two rows, so every level is renamed.

Pair types, in ``metadata.pair_type``:

- ``relevant_set_change``: adding or removing candidates reverses the oracle's
  preference between two candidates present in both rows, whose names and full
  texts are identical. These are the counterexamples to independence of
  irrelevant alternatives (``metadata.iia_counterexample == "true"``): a scorer
  that reads each candidate alone gives both rows the same preference.
- ``irrelevant_set_change``: candidates change and the answer must not.
- ``order_only``: the same options in another order, and the same answer.
- ``generalization_control``: the ordinal pairs. Their levels are reindexed, so a
  shared name does not mean shared text: they test a shifted scale, not
  independence, and never count as counterexamples.

Templates are reserved per split before any value is drawn; validation and test
templates have their own wording, not the training wording with other numbers.
Every target comes from an oracle over values that never enter the state.

Usage::

    uv run python scripts/generate_relational_diagnostics.py \\
        --seed 20261014 --output artifacts/relational-v1
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import statistics
import sys
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from exu.data import TrainingExample, load_jsonl

GENERATOR = "relational_diagnostics"
VERSION = "1"
DEFAULT_SEED = 20261014
DEFAULT_OUTPUT = Path("artifacts/relational-v1")
SPLIT_PAIRS: Mapping[str, int] = {"train": 60, "validation": 20, "test": 40}
FAMILIES = ("median", "proximity", "residual_route", "ordinal_scale")

RELEVANT = "relevant_set_change"
IRRELEVANT = "irrelevant_set_change"
ORDER_ONLY = "order_only"
CONTROL = "generalization_control"
PAIR_PATTERN: Mapping[str, tuple[str, ...]] = {
    "median": (RELEVANT, IRRELEVANT, RELEVANT, ORDER_ONLY),
    "proximity": (RELEVANT, IRRELEVANT, RELEVANT, ORDER_ONLY),
    "residual_route": (RELEVANT, IRRELEVANT, RELEVANT, ORDER_ONLY),
    "ordinal_scale": (CONTROL,),
}
STATE_KEYS = frozenset({"request", "ticket", "reading"})
SPLIT_RULE = (
    "Templates are reserved per family and split before generation: 3 train, 1 validation "
    "and 2 test templates per family, none shared. Pair i of a family and split uses "
    "template i modulo the split's template count. Both rows of a pair share case_id, "
    "split, family, template, state and instruction. Values come from random.Random seeded "
    "with '<seed>:<family>:<split>:<index>', so a pair does not depend on the counts."
)

WHO = ("Ana", "Bruno", "Carla", "Davi", "Elisa", "Fabio", "Gloria", "Heitor")


@dataclass(frozen=True, slots=True)
class NumericTemplate:
    """A median or proximity template. ``fixed_*`` is proximity's fixed reference."""

    id: str
    family: str
    split: str
    instruction: str
    describe: str
    state: str
    names: tuple[str, ...]
    low: int
    high: int
    fixed_instruction: str | None = None
    fixed_state: str | None = None


@dataclass(frozen=True, slots=True)
class RoutingTemplate:
    id: str
    split: str
    instruction: str
    describe: str
    ticket: str
    teams: tuple[str, ...]
    topics: tuple[str, ...]
    residual: str
    residual_description: str
    family: str = "residual_route"


@dataclass(frozen=True, slots=True)
class ScaleTemplate:
    id: str
    split: str
    instruction: str
    state: str
    level: str
    width: int
    origin: int
    family: str = "ordinal_scale"


Template = NumericTemplate | RoutingTemplate | ScaleTemplate

_PLANTS = ("Aster", "Birch", "Cedar", "Dahlia", "Elm", "Fern", "Gorse", "Hazel")
_ROUTES = ("Route Amber", "Route Bluff", "Route Coral", "Route Delta", "Route Egret", "Route Fjord")
_BIRDS = ("Heron", "Ibis", "Jay", "Kite", "Lark", "Merlin", "Nightjar")

TEMPLATES: tuple[Template, ...] = (
    NumericTemplate(
        "median-phone-plans",
        "median",
        "train",
        "Which listed plan has the median monthly price?",
        "costs {v} dollars per month",
        "{who} is choosing a phone plan and wants the one priced in the middle of the offer.",
        _PLANTS,
        10,
        150,
    ),
    NumericTemplate(
        "median-commute",
        "median",
        "train",
        "Which listed route has the median travel time?",
        "takes {v} minutes door to door",
        "{who} wants a route that is neither among the fastest nor among the slowest.",
        _ROUTES,
        15,
        120,
    ),
    NumericTemplate(
        "median-rent",
        "median",
        "train",
        "Which listed flat has the median weekly rent?",
        "weekly rent of {v} dollars",
        "{who} is looking for a flat with a rent typical of the listings.",
        _BIRDS,
        150,
        700,
    ),
    NumericTemplate(
        "median-batteries",
        "median",
        "validation",
        "Among the listed battery packs, which one has the median capacity?",
        "stores {v} watt hours",
        "{who} needs a battery pack of ordinary capacity for a camping trip.",
        ("Pack Ore", "Pack Pine", "Pack Quartz", "Pack Reef", "Pack Sage", "Pack Tide"),
        20,
        300,
    ),
    NumericTemplate(
        "median-sealed-bids",
        "median",
        "test",
        "Sort the listed bidders by amount offered. Which bidder sits exactly in the middle "
        "of that order?",
        "offered {v} credits in the sealed round",
        "The auction house awards this lot to the central bid, never to the highest.",
        ("Bidder Umber", "Bidder Vale", "Bidder Wren", "Bidder Xeno", "Bidder Yarrow"),
        100,
        900,
    ),
    NumericTemplate(
        "median-probes",
        "median",
        "test",
        "Ranking the listed probes by their last reading, which probe holds the central rank?",
        "its last reading was {v} degrees",
        "Calibration uses the probe with the central reading so that one faulty probe cannot "
        "skew the result.",
        ("Probe Anvil", "Probe Bellows", "Probe Chisel", "Probe Drill", "Probe Easel"),
        30,
        400,
    ),
    NumericTemplate(
        "proximity-thermostat",
        "proximity",
        "train",
        "Which listed preset is closest to the midpoint between the lowest and the highest "
        "listed presets?",
        "holds {v} degrees",
        "{who} wants a thermostat preset in the middle of the available range.",
        _PLANTS,
        10,
        90,
        "Which listed preset is closest to the temperature in the request?",
        "{who} asks for a preset near {r} degrees.",
    ),
    NumericTemplate(
        "proximity-laptops",
        "proximity",
        "train",
        "Which listed laptop costs closest to halfway between the cheapest and the dearest "
        "listed laptop?",
        "priced at {v} dollars",
        "{who} wants a laptop priced in the middle of what the shop lists.",
        _ROUTES,
        300,
        2400,
        "Which listed laptop costs closest to the budget in the request?",
        "{who} has a budget of {r} dollars for a laptop.",
    ),
    NumericTemplate(
        "proximity-meetings",
        "proximity",
        "train",
        "Which listed slot length is closest to the midpoint of the shortest and the longest "
        "listed slots?",
        "a {v} minute slot",
        "{who} is booking a meeting of middling length.",
        _BIRDS,
        10,
        180,
        "Which listed slot length is closest to the length the organiser asked for?",
        "{who} asked for a meeting of {r} minutes.",
    ),
    NumericTemplate(
        "proximity-tents",
        "proximity",
        "validation",
        "Which listed tent weighs closest to halfway between the lightest and the heaviest "
        "listed tents?",
        "weighs {v} grams packed",
        "{who} wants a tent of middle weight among those listed.",
        ("Tent Ore", "Tent Pine", "Tent Quartz", "Tent Reef", "Tent Sage", "Tent Tide"),
        800,
        4000,
        "Which listed tent weighs closest to what the hiker prefers?",
        "{who} prefers a tent of about {r} grams.",
    ),
    NumericTemplate(
        "proximity-orbits",
        "proximity",
        "test",
        "Take the centre of the span covered by the listed satellites' altitudes. Which "
        "satellite orbits nearest that centre?",
        "orbiting at {v} kilometres",
        "Mission brief: the relay must sit in the middle of the band the fleet covers.",
        ("Sat Umber", "Sat Vale", "Sat Wren", "Sat Xeno", "Sat Yarrow", "Sat Zinnia"),
        400,
        2000,
        "Which satellite orbits nearest the altitude named in the mission brief?",
        "Mission brief: the relay must sit near {r} kilometres.",
    ),
    NumericTemplate(
        "proximity-lenses",
        "proximity",
        "test",
        "Find the focal length halfway between the shortest and the longest listed lenses. "
        "Which lens comes nearest to it?",
        "a focal length of {v} millimetres",
        "The photographer wants the lens in the middle of the kit's focal range.",
        ("Lens Anvil", "Lens Bellows", "Lens Chisel", "Lens Drill", "Lens Easel", "Lens Forge"),
        12,
        400,
        "Which lens comes nearest to the focal length the photographer requested?",
        "The photographer requested about {r} millimetres.",
    ),
    RoutingTemplate(
        "residual-helpdesk",
        "train",
        "Route the ticket to the one listed team whose scope covers its topic. The Triage "
        "desk takes tickets that no listed team covers or that more than one listed team "
        "covers.",
        "handles {a} and {b}",
        "Ticket {n}: the user needs help with {topic}.",
        ("Team Amber", "Team Basalt", "Team Cobalt", "Team Dune", "Team Ember", "Team Flint"),
        (
            "password resets",
            "invoices",
            "refunds",
            "laptop repairs",
            "VPN access",
            "printer faults",
            "software licences",
            "email delivery",
        ),
        "Triage desk",
        "the residual route of this helpdesk",
    ),
    RoutingTemplate(
        "residual-clinic",
        "train",
        "Send the patient message to the one listed office whose scope covers its subject. "
        "The Front desk takes messages that no listed office covers or that more than one "
        "listed office covers.",
        "handles {a} and {b}",
        "Patient message {n}: a question about {topic}.",
        ("Office Alder", "Office Beech", "Office Cypress", "Office Dogwood", "Office Elder"),
        (
            "appointment changes",
            "lab results",
            "billing disputes",
            "prescription refills",
            "parking permits",
            "visitor passes",
            "medical records",
            "interpreter requests",
        ),
        "Front desk",
        "the residual route of this clinic",
    ),
    RoutingTemplate(
        "residual-logistics",
        "train",
        "Route the shipment issue to the one listed crew whose scope covers it. The Dispatch "
        "pool takes issues that no listed crew covers or that more than one listed crew "
        "covers.",
        "handles {a} and {b}",
        "Issue {n}: the customer reports a problem with {topic}.",
        ("Crew Falcon", "Crew Gannet", "Crew Harrier", "Crew Ibis", "Crew Jacana", "Crew Kestrel"),
        (
            "customs forms",
            "damaged parcels",
            "late deliveries",
            "address changes",
            "pallet bookings",
            "cold storage",
            "return labels",
            "fuel surcharges",
        ),
        "Dispatch pool",
        "the residual route of this depot",
    ),
    RoutingTemplate(
        "residual-campus",
        "validation",
        "Forward the student request to the single listed unit that covers its subject; the "
        "Student hub keeps requests that no listed unit covers or that several listed units "
        "cover.",
        "deals with {a} and with {b}",
        "Request {n} from a student concerning {topic}.",
        ("Unit Lynx", "Unit Marten", "Unit Newt", "Unit Otter", "Unit Puffin", "Unit Quail"),
        (
            "course enrolment",
            "dorm repairs",
            "library fines",
            "scholarship forms",
            "exam rescheduling",
            "sports passes",
            "transcript requests",
            "meal plans",
        ),
        "Student hub",
        "the residual route of this campus",
    ),
    RoutingTemplate(
        "residual-municipal",
        "test",
        "Each listed office owns the subjects in its remit. Hand the request to its only "
        "owner; the General counter owns whatever has no owner or more than one.",
        "remit: {a}; {b}",
        "Citizen request {n}. Subject: {topic}.",
        ("Bureau Laurel", "Bureau Myrtle", "Bureau Nettle", "Bureau Olive", "Bureau Privet"),
        (
            "pothole reports",
            "noise complaints",
            "building permits",
            "tree removal",
            "parking fines",
            "waste pickup",
            "street lighting",
            "dog licences",
        ),
        "General counter",
        "owner of last resort at the town hall",
    ),
    RoutingTemplate(
        "residual-game-studio",
        "test",
        "Assign the bug report to the listed pod responsible for its area. When no pod or "
        "several pods claim the area, the Bug pool keeps the report.",
        "responsible for {a}, also {b}",
        "Bug report {n}, area: {topic}.",
        ("Pod Raven", "Pod Stoat", "Pod Tern", "Pod Urchin", "Pod Vole", "Pod Walrus"),
        (
            "crash on launch",
            "save corruption",
            "audio glitches",
            "matchmaking delays",
            "texture flicker",
            "controller mapping",
            "store purchases",
            "achievement unlocks",
        ),
        "Bug pool",
        "unclaimed and contested reports",
    ),
    ScaleTemplate(
        "ordinal-latency",
        "train",
        "Rate the response time on the listed scale.",
        "The service replied in {v} milliseconds.",
        "from {lo} to {hi} milliseconds",
        50,
        100,
    ),
    ScaleTemplate(
        "ordinal-freezer",
        "train",
        "Place the storage temperature on the listed scale.",
        "The freezer read {v} degrees below zero.",
        "from {lo} to {hi} degrees below zero",
        4,
        2,
    ),
    ScaleTemplate(
        "ordinal-backlog",
        "train",
        "Grade the backlog size on the listed scale.",
        "The queue holds {v} open tickets.",
        "between {lo} and {hi} open tickets",
        20,
        0,
    ),
    ScaleTemplate(
        "ordinal-noise",
        "validation",
        "Grade the noise level against the listed bands.",
        "The meter showed {v} decibels at the fence.",
        "{lo} to {hi} decibels",
        6,
        40,
    ),
    ScaleTemplate(
        "ordinal-river-gauge",
        "test",
        "Which band of the listed gauge does the river level fall in?",
        "Gauge reading at dawn: {v} centimetres above datum.",
        "readings of {lo} through {hi} cm above datum",
        15,
        30,
    ),
    ScaleTemplate(
        "ordinal-ripeness",
        "test",
        "Using the listed bands, how ripe is the batch by sugar content?",
        "Refractometer: {v} degrees Brix on the latest sample.",
        "a Brix value no lower than {lo} and no higher than {hi}",
        3,
        5,
    ),
)


@dataclass(frozen=True, slots=True)
class Variant:
    """One row of a pair: its options as (name, description) and the oracle's answer."""

    options: tuple[tuple[str, str], ...]
    answer: str


@dataclass(frozen=True, slots=True)
class Pair:
    family: str
    template: str
    pair_type: str
    kind: str
    instruction: str
    state: Mapping[str, str]
    variants: tuple[Variant, Variant]


# Oracles. They read values the model sees only as text, and they raise on a tie
# instead of breaking it, so no target depends on an arbitrary order.


def median_answer(values: Mapping[str, float]) -> str:
    """The candidate whose value is the median. Needs an odd count of distinct values."""
    if len(values) % 2 == 0:
        raise ValueError("the median candidate needs an odd number of candidates")
    if len(set(values.values())) != len(values):
        raise ValueError("candidate values must be distinct")
    ordered = sorted(values, key=values.__getitem__)
    return ordered[len(ordered) // 2]


def mean_nearest(values: Mapping[str, float]) -> str:
    """The candidate nearest the mean: the wrong oracle the median family has to beat."""
    return nearest(values, statistics.fmean(values.values()))


def nearest(values: Mapping[str, float], reference: float, margin: float = 0.0) -> str:
    """The candidate nearest ``reference``; the runner-up must be farther by more than ``margin``."""
    ranked = sorted(values, key=lambda name: abs(values[name] - reference))
    first, second = (abs(values[name] - reference) for name in ranked[:2])
    if second - first <= margin:
        raise ValueError("two candidates are equally near the reference")
    return ranked[0]


def midpoint_nearest(values: Mapping[str, float], margin: float = 0.0) -> str:
    """The candidate nearest the midpoint of the listed range."""
    return nearest(values, (min(values.values()) + max(values.values())) / 2, margin)


def residual_route(topic: str, scopes: Mapping[str, frozenset[str]], residual: str) -> str:
    """The only listed team covering ``topic``, or the residual route."""
    owners = [team for team, scope in scopes.items() if topic in scope]
    return owners[0] if len(owners) == 1 else residual


def ordinal_level(value: float, bands: Sequence[tuple[float, float]]) -> int:
    """The index of the band holding ``value``; bands are inclusive and must not overlap."""
    hits = [index for index, (low, high) in enumerate(bands) if low <= value <= high]
    if len(hits) != 1:
        raise ValueError(f"value {value} falls in {len(hits)} bands")
    return hits[0]


# Pair construction.


def _rng(seed: int, family: str, split: str, index: int) -> random.Random:
    return random.Random(f"{seed}:{family}:{split}:{index}")


def _grow(rng: random.Random, smaller: list[str], extra: Sequence[str]) -> list[str]:
    """``smaller`` with ``extra`` inserted at random places, its own order kept."""
    larger = list(smaller)
    for name in extra:
        larger.insert(rng.randrange(len(larger) + 1), name)
    return larger


def _permute(rng: random.Random, order: Sequence[str], answer: str) -> list[str]:
    """Another order of the same names, with the answer at another position."""
    for _ in range(100):
        permuted = list(order)
        rng.shuffle(permuted)
        if permuted.index(answer) != list(order).index(answer):
            return permuted
    raise RuntimeError("could not move the answer")


def _shuffled(rng: random.Random, names: Sequence[str]) -> list[str]:
    order = list(names)
    rng.shuffle(order)
    return order


def _numeric_variant(
    template: NumericTemplate, order: Sequence[str], values: Mapping[str, int], answer: str
) -> Variant:
    options = tuple((name, template.describe.format(v=values[name])) for name in order)
    return Variant(options, answer)


def _set_pair(
    rng: random.Random,
    smaller: Sequence[str],
    extra: Sequence[str],
    variant: Any,
) -> tuple[Variant, Variant]:
    """Two rows, one with ``extra`` added; which of them comes first is drawn."""
    small_order = _shuffled(rng, smaller)
    large_order = _grow(rng, small_order, extra)
    rows = (variant(small_order), variant(large_order))
    return rows if rng.random() < 0.5 else (rows[1], rows[0])


def _draw(rng: random.Random, build: Any) -> Any:
    for _ in range(10_000):
        try:
            result = build()
        except ValueError:
            continue
        if result is not None:
            return result
    raise RuntimeError("no valid draw in 10000 attempts")


def _median_pair(rng: random.Random, template: NumericTemplate, pair_type: str) -> Pair:
    who = rng.choice(WHO)
    state = {"request": template.state.format(who=who)}

    def build() -> tuple[Variant, Variant] | None:
        names = rng.sample(template.names, 5)
        values = dict(
            zip(names, sorted(rng.sample(range(template.low, template.high + 1), 5)), strict=True)
        )

        def variant(order: Sequence[str]) -> Variant:
            subset = {name: values[name] for name in order}
            return _numeric_variant(template, order, values, median_answer(subset))

        if pair_type == ORDER_ONLY:
            order = _shuffled(rng, names if rng.random() < 0.5 else names[1:4])
            first = variant(order)
            return first, variant(_permute(rng, order, first.answer))
        if pair_type == IRRELEVANT:
            return _set_pair(rng, names[1:4], [names[0], names[4]], variant)
        low_side = rng.random() < 0.5
        smaller, extra = (names[2:], names[:2]) if low_side else (names[:3], names[3:])
        # The mean counterexample: in the five-candidate row an outlier pulls the
        # mean to another candidate, so averaging gets that row wrong.
        if mean_nearest(values) == median_answer(values):
            return None
        return _set_pair(rng, smaller, extra, variant)

    return Pair(
        "median", template.id, pair_type, "choice", template.instruction, state, _draw(rng, build)
    )


def _proximity_pair(rng: random.Random, template: NumericTemplate, pair_type: str) -> Pair:
    who = rng.choice(WHO)
    span = template.high - template.low
    inner = range(template.low + span // 4, template.high - span // 4 + 1)
    reference = rng.choice(inner)
    fixed = pair_type == IRRELEVANT
    instruction = template.fixed_instruction if fixed else template.instruction
    state_format = template.fixed_state if fixed else template.state
    assert instruction is not None and state_format is not None
    state = {"request": state_format.format(who=who, r=reference)}

    def oracle(subset: Mapping[str, int]) -> str:
        return nearest(subset, reference, 1) if fixed else midpoint_nearest(subset, 1)

    def build() -> tuple[Variant, Variant] | None:
        count = rng.choice((3, 4))
        names = rng.sample(template.names, count + 1)
        base, outsider = names[:count], names[count]
        values = dict(zip(base, rng.sample(inner, count), strict=True))
        if rng.random() < 0.5:
            values[outsider] = rng.randrange(template.low, inner.start)
        else:
            values[outsider] = rng.randrange(inner.stop, template.high + 1)

        def variant(order: Sequence[str]) -> Variant:
            subset = {name: values[name] for name in order}
            return _numeric_variant(template, order, values, oracle(subset))

        if pair_type == ORDER_ONLY:
            first = variant(_shuffled(rng, base))
            order = [name for name, _ in first.options]
            return first, variant(_permute(rng, order, first.answer))
        rows = _set_pair(rng, base, [outsider], variant)
        same = rows[0].answer == rows[1].answer
        if same != (pair_type == IRRELEVANT) or outsider in (rows[0].answer, rows[1].answer):
            return None
        return rows

    return Pair(
        "proximity", template.id, pair_type, "choice", instruction, state, _draw(rng, build)
    )


def _routing_pair(rng: random.Random, template: RoutingTemplate, pair_type: str) -> Pair:
    topic = rng.choice(template.topics)
    others = [item for item in template.topics if item != topic]
    state = {"ticket": template.ticket.format(n=rng.randrange(1000, 10000), topic=topic)}

    def build() -> tuple[Variant, Variant] | None:
        teams = rng.sample(template.teams, 5)
        owner, rival, bystanders, outsider = teams[0], teams[1], teams[2:4], teams[4]
        scopes = {
            owner: frozenset({topic, rng.choice(others)}),
            rival: frozenset({topic, rng.choice(others)}),
            outsider: frozenset(rng.sample(others, 2)),
        }
        scopes.update({team: frozenset(rng.sample(others, 2)) for team in bystanders})
        if len(set(scopes.values())) != len(scopes):
            return None

        def describe(team: str) -> str:
            first, second = sorted(scopes[team])
            return template.describe.format(a=first, b=second)

        def variant(order: Sequence[str]) -> Variant:
            listed = {team: scopes[team] for team in order if team != template.residual}
            answer = residual_route(topic, listed, template.residual)
            options = tuple(
                (
                    team,
                    template.residual_description if team == template.residual else describe(team),
                )
                for team in order
            )
            return Variant(options, answer)

        base = [owner, *bystanders, template.residual]
        if pair_type == ORDER_ONLY:
            order = _shuffled(rng, base)
            first = variant(order)
            return first, variant(_permute(rng, order, first.answer))
        return _set_pair(rng, base, [rival if pair_type == RELEVANT else outsider], variant)

    return Pair(
        "residual_route",
        template.id,
        pair_type,
        "choice",
        template.instruction,
        state,
        _draw(rng, build),
    )


def scale_bands(template: ScaleTemplate, start: int, count: int) -> list[tuple[int, int]]:
    width = template.width
    return [(start + k * width, start + (k + 1) * width - 1) for k in range(count)]


def _scale_pair(rng: random.Random, template: ScaleTemplate) -> Pair:
    count = rng.choice((4, 5))
    shift = rng.choice((-1, 1))
    start = template.origin + rng.randrange(1, 4) * template.width
    first_bands = scale_bands(template, start, count)
    second_bands = scale_bands(template, start + shift * template.width, count)
    # The level in the first scale is drawn so that the reading sits on both.
    level = rng.choice([k for k in range(count) if 0 <= k - shift < count])
    low, high = first_bands[level]
    value = rng.randint(low, high)
    state = {"reading": template.state.format(v=value)}

    def variant(bands: Sequence[tuple[int, int]]) -> Variant:
        options = tuple(
            (f"Level {k}", template.level.format(lo=lo, hi=hi)) for k, (lo, hi) in enumerate(bands)
        )
        return Variant(options, f"Level {ordinal_level(value, bands)}")

    return Pair(
        "ordinal_scale",
        template.id,
        CONTROL,
        "score",
        template.instruction,
        state,
        (variant(first_bands), variant(second_bands)),
    )


def build_pair(seed: int, family: str, split: str, index: int) -> Pair:
    templates = [t for t in TEMPLATES if t.family == family and t.split == split]
    template = templates[index % len(templates)]
    pattern = PAIR_PATTERN[family]
    pair_type = pattern[index % len(pattern)]
    rng = _rng(seed, family, split, index)
    if isinstance(template, ScaleTemplate):
        return _scale_pair(rng, template)
    if isinstance(template, RoutingTemplate):
        return _routing_pair(rng, template, pair_type)
    if family == "median":
        return _median_pair(rng, template, pair_type)
    return _proximity_pair(rng, template, pair_type)


def pair_records(pair: Pair, case_id: str, split: str) -> list[dict[str, Any]]:
    records = []
    for label, variant in zip("ab", pair.variants, strict=True):
        names = [name for name, _ in variant.options]
        records.append(
            {
                "id": f"{case_id}-{label}",
                "case_id": case_id,
                "split": split,
                "family": pair.family,
                "language": "en",
                "state": dict(pair.state),
                "question": {
                    "kind": pair.kind,
                    "instruction": pair.instruction,
                    "options": [
                        {"name": name, "description": description}
                        for name, description in variant.options
                    ],
                },
                "target": [1.0 if name == variant.answer else 0.0 for name in names],
                "metadata": {
                    "generator": GENERATOR,
                    "generator_version": VERSION,
                    "template": pair.template,
                    "pair_type": pair.pair_type,
                    "iia_counterexample": "true" if pair.pair_type == RELEVANT else "false",
                    "variant": label,
                },
            }
        )
    return records


def generate(
    seed: int = DEFAULT_SEED, split_pairs: Mapping[str, int] = SPLIT_PAIRS
) -> list[dict[str, Any]]:
    """Every record, family by family and split by split. Raises on an invalid set."""
    records: list[dict[str, Any]] = []
    for family in FAMILIES:
        for split, count in split_pairs.items():
            for index in range(count):
                case_id = f"rel-{family}-{split}-{index:03d}"
                records.extend(pair_records(build_pair(seed, family, split, index), case_id, split))
    problems = validate_records(records)
    if problems:
        raise ValueError("generated records are invalid:\n" + "\n".join(problems[:20]))
    return records


def skeleton(text: str) -> str:
    """Text with every number masked: two templates that differ only in numbers match."""
    return re.sub(r"\d+", "#", text)


# Validation. Every check reads the records alone, so it also catches a record
# edited after generation.


def _options(record: Mapping[str, Any]) -> dict[str, str]:
    return {
        option["name"]: option.get("description") or "" for option in record["question"]["options"]
    }


def _answer(record: Mapping[str, Any]) -> str:
    options = record["question"]["options"]
    target = record["target"]
    return options[max(range(len(target)), key=target.__getitem__)]["name"]


def _reverses(first: Mapping[str, Any], second: Mapping[str, Any], shared: set[str]) -> bool:
    """Whether some pair of shared candidates swaps its order of preference."""
    one = dict(zip([o["name"] for o in first["question"]["options"]], first["target"], strict=True))
    two = dict(
        zip([o["name"] for o in second["question"]["options"]], second["target"], strict=True)
    )
    return any(one[x] > one[y] and two[y] > two[x] for x in shared for y in shared if x != y)


def validate_pair(first: Mapping[str, Any], second: Mapping[str, Any]) -> list[str]:
    """Why these two rows are not the pair their metadata says they are, if anything."""
    case = first.get("case_id")
    problems = []
    for field in ("case_id", "split", "family", "state", "context"):
        if first.get(field) != second.get(field):
            problems.append(f"{case}: rows differ in {field}")
    for field in ("kind", "instruction"):
        if first["question"][field] != second["question"][field]:
            problems.append(f"{case}: rows differ in question {field}")
    meta_a, meta_b = first.get("metadata", {}), second.get("metadata", {})
    for key in ("template", "pair_type", "iia_counterexample"):
        if meta_a.get(key) != meta_b.get(key):
            problems.append(f"{case}: rows differ in metadata {key}")
    pair_type = meta_a.get("pair_type")
    claims_iia = meta_a.get("iia_counterexample") == "true"
    if claims_iia != (pair_type == RELEVANT):
        problems.append(f"{case}: only a relevant set change can be an IIA counterexample")

    options_a, options_b = _options(first), _options(second)
    shared = set(options_a) & set(options_b)
    changed = sorted(name for name in shared if options_a[name] != options_b[name])
    answer_a, answer_b = _answer(first), _answer(second)
    if pair_type == CONTROL:
        if first["question"]["kind"] != "score":
            problems.append(f"{case}: a generalization control is an ordinal question")
        return problems
    if changed:
        problems.append(f"{case}: shared candidates changed text: {', '.join(changed)}")
    by_text_a = {text: name for name, text in options_a.items()}
    renamed = sorted(
        f"{by_text_a[text]} -> {name}"
        for name, text in options_b.items()
        if text in by_text_a and by_text_a[text] != name
    )
    if renamed:
        problems.append(f"{case}: candidates renamed with the same text: {', '.join(renamed)}")
    if pair_type == ORDER_ONLY:
        if options_a != options_b:
            problems.append(f"{case}: an order-only pair must keep the same options")
        if list(options_a) == list(options_b):
            problems.append(f"{case}: an order-only pair must change the order")
        if answer_a != answer_b:
            problems.append(f"{case}: an order-only pair must keep the answer")
    elif pair_type in (RELEVANT, IRRELEVANT):
        if set(options_a) == set(options_b):
            problems.append(f"{case}: a set change must change the option set")
        if len(shared) < 2:
            problems.append(f"{case}: a set change needs two shared candidates")
        if pair_type == IRRELEVANT and (answer_a != answer_b or answer_a not in shared):
            problems.append(f"{case}: an irrelevant set change must keep a shared answer")
        if pair_type == RELEVANT and not (
            {answer_a, answer_b} <= shared and _reverses(first, second, shared)
        ):
            problems.append(f"{case}: no shared candidates reverse their preference")
    else:
        problems.append(f"{case}: unknown pair type {pair_type!r}")
    return problems


def leak_problems(record: Mapping[str, Any]) -> list[str]:
    """The state must carry neither the answer nor anything the generator knows."""
    state = record["state"]
    problems = []
    if not isinstance(state, Mapping) or not set(state) <= STATE_KEYS:
        problems.append(f"{record['id']}: unexpected state fields")
    text = json.dumps(state, ensure_ascii=False).lower()
    metadata = record.get("metadata", {})
    leaked = [_answer(record), metadata.get("template", ""), metadata.get("pair_type", "")]
    leaked += ["target", "answer", "oracle", "median", "level"]
    for value in leaked:
        if value and value.lower() in text:
            problems.append(f"{record['id']}: the state contains {value!r}")
    return problems


def template_split(template_id: str) -> str | None:
    return next((t.split for t in TEMPLATES if t.id == template_id), None)


def validate_records(records: Sequence[Mapping[str, Any]]) -> list[str]:
    problems: list[str] = []
    cases: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for record in records:
        try:
            TrainingExample.from_record(record)
        except ValueError as error:
            problems.append(f"{record.get('id')}: {error}")
            continue
        cases[record["case_id"]].append(record)
        template = record.get("metadata", {}).get("template")
        if template_split(template) != record["split"]:
            problems.append(f"{record['id']}: template {template!r} is not reserved for its split")
        problems.extend(leak_problems(record))
    for case_id, rows in cases.items():
        if len(rows) != 2:
            problems.append(f"{case_id}: a pair needs exactly two rows, found {len(rows)}")
            continue
        problems.extend(validate_pair(*rows))
    return problems


# Output.


def counts(records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    rows = [r for r in records if r["metadata"]["variant"] == "a"]
    by_family_split: dict[str, dict[str, int]] = defaultdict(dict)
    for (family, split), count in sorted(Counter((r["family"], r["split"]) for r in rows).items()):
        by_family_split[family][split] = count
    return {
        "rows": len(records),
        "pairs": len(rows),
        "rows_by_split": dict(sorted(Counter(r["split"] for r in records).items())),
        "pairs_by_family_and_split": dict(by_family_split),
        "pairs_by_type": dict(sorted(Counter(r["metadata"]["pair_type"] for r in rows).items())),
        "iia_counterexample_pairs": sum(
            r["metadata"]["iia_counterexample"] == "true" for r in rows
        ),
    }


def jsonl(records: Sequence[Mapping[str, Any]]) -> str:
    return "".join(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n" for r in records)


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def manifest(records: Sequence[Mapping[str, Any]], seed: int) -> dict[str, Any]:
    templates: dict[str, list[str]] = defaultdict(list)
    for template in TEMPLATES:
        templates[template.split].append(template.id)
    return {
        "generator": GENERATOR,
        "version": VERSION,
        "seed": seed,
        "records": "records.jsonl",
        "counts": counts(records),
        "split_rule": SPLIT_RULE,
        "templates_by_split": dict(templates),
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
    print(f"wrote {summary['rows']} rows in {summary['pairs']} pairs to {args.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
