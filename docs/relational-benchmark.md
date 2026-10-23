# Relational benchmark

A synthetic diagnostic for decisions that depend on the option set. It separates
two properties that are easy to conflate:

- **Order invariance**: the answer survives a permutation of the same options.
- **Set dependence**: the right answer changes because the set itself changed
  what the question means.

The decoder path scores every candidate in its own sequence (see `decoder.py`).
When the state, the question and a candidate's text are identical, that
candidate's logit cannot depend on the other options, so the preference between
two candidates cannot reverse when a third one is added. The pairs here are built
to require exactly that reversal. A model that passes the order pairs and fails
the set pairs is order invariant, not relational.

This page is the generator's specification. It carries no results, and the data
is synthetic plumbing for a structural question, not evidence of quality on real
decisions.

## Generating it

```bash
uv run python scripts/generate_relational_diagnostics.py \
  --seed 20261014 \
  --output artifacts/relational-v1
```

`--seed` defaults to 20261014 and `--output` to `artifacts/relational-v1`. The
script writes `records.jsonl` and `manifest.json` there and refuses to replace an
existing set unless given `--force`. `artifacts/` is gitignored: never commit the
output.

The records follow [dataset-format.md](dataset-format.md) and load with
`load_jsonl`, so `exu-train` and `exu-evaluate` read them as they are, with
`--train-split train`, `--validation-split validation` and `--test-split test`.

## Counts

960 rows in 480 pairs, the same for every seed:

| Split | Pairs per family | Rows |
| --- | ---: | ---: |
| train | 60 | 480 |
| validation | 20 | 160 |
| test | 40 | 320 |

Four families of 120 pairs each:

| Family (`family`) | Question | Pair types |
| --- | --- | --- |
| `median` | Which candidate's value is the median of the listed values? | relevant, irrelevant, order |
| `proximity` | Which candidate is nearest the midpoint of the listed range, or nearest a value given in the state? | relevant, irrelevant, order |
| `residual_route` | Which listed team owns the ticket's topic, with a residual route for none or several owners? | relevant, irrelevant, order |
| `ordinal_scale` | Which band of a scale holds the reading? (`score`) | generalization control |

The first three families cycle through relevant, irrelevant, relevant and order
pairs, so each has 60 relevant, 30 irrelevant and 30 order pairs. In all: 180
relevant set changes, 90 irrelevant set changes, 90 order-only pairs and 120
generalization controls.

## Pairs

Both rows of a pair share `case_id`, `split`, `family`, the template, the state
and the instruction. `metadata.pair_type` says what differs:

| `pair_type` | What changes | What the answer does | `iia_counterexample` |
| --- | --- | --- | --- |
| `relevant_set_change` | One or two candidates are added or removed | The preference between two candidates present in both rows reverses | `true` |
| `irrelevant_set_change` | One or two candidates are added or removed | Stays on the same shared candidate | `false` |
| `order_only` | The same options in another order, the answer at another position | Stays | `false` |
| `generalization_control` | The scale shifts by one band, so every level is renamed | Moves to the level that now holds the reading | `false` |

What makes a relevant pair a counterexample to independence of irrelevant
alternatives (IIA):

- The candidates present in both rows keep their **name and full text**
  (`name: description`) byte for byte. A candidate whose text changes, or whose
  text reappears under another name, voids the comparison.
- The oracle prefers shared candidate X to shared candidate Y in one row and Y
  to X in the other.
- Both answers are shared candidates, never the added one.

Examples of the reversal, one per family:

- **Median.** Plans at 14, 27 and 34 dollars: the median is 27. Add 43 and 126:
  the median is 34. The 27 and 34 plans are in both rows with the same text.
  The outliers also pull the mean of the five to 48.8, nearest 43: every median
  counterexample is built so that picking the candidate nearest the mean gets the
  larger row wrong.
- **Proximity.** Presets at 23, 38, 44 and 55: the range midpoint is 39, nearest
  38. Without 23 the midpoint is 46.5, nearest 44. The irrelevant pairs of this
  family use a reference written in the state ("a preset near 52 degrees"), which
  an added far candidate cannot move.
- **Residual route.** One team covers the ticket's topic: it owns the ticket.
  Add a second team that also covers it: the residual route owns it now. The
  first team and the residual route are in both rows with the same text.

The ordinal pairs are not counterexamples. `Level 1` names another band in the
second row, so a shared name does not mean a shared candidate. They test whether
a model reads a scale it has not seen in that position, and are reported apart.

## Templates and splits

Templates are reserved per family before any value is drawn: three for train,
one for validation and two for test, none shared (the list is in the manifest
under `templates_by_split`). A held-out template has its own instruction, option
wording, state wording and names: "Sort the listed bidders by amount offered.
Which bidder sits exactly in the middle of that order?" is a test template, "Which
listed plan has the median monthly price?" a training one. A test checks that no
held-out template matches a training template once every number is masked, so
none is the training wording with other numbers.

Pair `i` of a family and split uses template `i` modulo that split's template
count, and its values come from `random.Random("<seed>:<family>:<split>:<i>")`.
A pair is the same whatever the counts, so a small sample is a prefix of the
full set.

## Records

```json
{
  "id": "rel-median-train-000-a",
  "case_id": "rel-median-train-000",
  "split": "train",
  "family": "median",
  "language": "en",
  "state": {"request": "Elisa is choosing a phone plan and wants the one priced in the middle of the offer."},
  "question": {
    "kind": "choice",
    "instruction": "Which listed plan has the median monthly price?",
    "options": [
      {"name": "Hazel", "description": "costs 14 dollars per month"},
      {"name": "Fern", "description": "costs 43 dollars per month"},
      {"name": "Cedar", "description": "costs 27 dollars per month"},
      {"name": "Birch", "description": "costs 34 dollars per month"},
      {"name": "Elm", "description": "costs 126 dollars per month"}
    ]
  },
  "target": [0.0, 0.0, 0.0, 1.0, 0.0],
  "metadata": {
    "generator": "relational_diagnostics",
    "generator_version": "1",
    "template": "median-phone-plans",
    "pair_type": "relevant_set_change",
    "iia_counterexample": "true",
    "variant": "a"
  }
}
```

Targets are one-hot, from the oracle. `metadata.variant` is `a` or `b`; which
row of a set change is the larger one is drawn, so `a` is not always the smaller
set. `exu-evaluate --group-by metadata.pair_type` and `--group-by
metadata.template` split a report along these keys.

## What the generator checks

`generate` refuses to return a set that fails any of these, and the tests in
`tests/test_relational_diagnostics.py` check them again, with deliberately broken
records to show each check fires:

- **Oracles.** Median, nearest, midpoint, residual route and band lookup raise on
  a tie instead of breaking it. The tests run them on hand-made cases, including
  the mean counterexample, and re-derive every numeric target from the option
  text the model reads.
- **Pairs.** Each pair has two rows that agree on everything they must; a
  relevant pair has its reversal and identical shared candidates, an irrelevant
  pair keeps a shared answer, an order pair keeps its options and answer, and
  only a relevant pair claims to be an IIA counterexample.
- **Splits.** Every template appears only in its reserved split, and both rows of
  a pair share it.
- **State.** The state holds only `request`, `ticket` or `reading`, and contains
  neither the answer's name, nor the template or pair type, nor words such as
  `median`, `level` or `answer`. The values the oracle reads reach the model only
  through the option texts.
- **Position.** No fixed option position is right on more than 40% of the rows
  of any family and split, or on both rows of more than 15% of a family's pairs.
- **Targets.** Every target loads through `TrainingExample`, sums to one and has
  one entry per option.
- **Truncation.** The tests build every row with the encoder and decoder
  builders at `max_length=768` and `header_budget=256`, with word-level test
  tokenizers, and compare each against a build with unreachable budgets: nothing
  is cut. A real subword tokenizer makes more tokens than these; the longest
  row is 90 words and 436 characters in all, and a run with a tight budget
  should still check its own tokenizer, since a pair with a cut row says
  nothing about relations.

## Manifest

`manifest.json` holds the generator name and `version`, the `seed`, the `counts`
(rows, pairs, rows per split, pairs per family and split, pairs per type, IIA
counterexample pairs), the `split_rule` in words, `templates_by_split`, and
SHA-256 hashes of `records.jsonl` and of the generator script. The same seed and
the same script give the same records byte for byte, and so the same hashes.
