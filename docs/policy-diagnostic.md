# Policy diagnostic

A pilot set of executable policies: a request, a written policy, and the
question "does this request comply?", with a label computed by running the rule.
It probes the places where reading a policy usually goes wrong: a value sitting
exactly on a threshold, a conditional rule whose condition is false, and the
same rule written another way.

It is a pilot. It has no training split, 20 rule groups is a small number of
independent rules, and the labels are only as right as the oracle's reading of
its own rules (below). Nothing measured on it says how a model follows real
policies.

## Generating it

```bash
uv run python scripts/generate_policy_diagnostics.py \
  --seed 20261014 \
  --output artifacts/policy-v1
```

`--seed` defaults to 20261014 and `--output` to `artifacts/policy-v1`. The script
writes `records.jsonl` and `manifest.json` there and refuses to replace an
existing set unless given `--force`. Never commit the output.

## Counts

| Split | Rule groups | Cases | Rows | "Yes" rows |
| --- | ---: | ---: | ---: | ---: |
| calibration | 10 | 50 | 200 | 80 |
| test | 10 | 50 | 200 | 80 |

Ten domains (refunds, expenses, credit, shipping, access, returns, discounts,
rentals, grants, overtime), two rule groups each, five requests per group, four
phrasings per request. The majority class, `No`, is right on 60% of the rows.

## The rule and its oracle

A policy has a base threshold that every request must meet and a conditional
threshold that applies only when a category field takes one value:

> Approve a refund request only if the amount is at most 317 dollars. If the item
> category is electronics, the days since purchase must also be under 40 days.

The oracle is `Rule.approves`: the base threshold holds, and either the category
does not match or the conditional threshold holds too. Every field is an integer
and every threshold is one of `<=`, `<`, `>=` or `>`. A group's thresholds are
drawn from `random.Random("<seed>:<domain>:<group>")`, away from the ends of
the field's range. Group 0 has an inclusive base threshold and an exclusive
conditional one, group 1 the reverse, so equality falls on both labels.

## Probes

Each group asks about five requests, `metadata.probe`. A probe pins the fields
it is about and draws the others from the passing side, so it tests one thing:

| `probe` | The request | Label |
| --- | --- | --- |
| `threshold_equal` | The base field equals its threshold; the condition is false | Yes when the threshold is inclusive |
| `past_threshold` | The base field is one step past its threshold | No |
| `irrelevant_rule` | The condition is false and the conditional field breaks its threshold | Yes: that rule does not apply |
| `condition_violated` | The condition is true and the conditional field breaks its threshold | No |
| `condition_equal` | The condition is true and the conditional field equals its threshold | Yes when the threshold is inclusive |

## Phrasings

Each request is asked under four texts of the same rule, `metadata.phrasing`:

| `phrasing` | Text |
| --- | --- |
| `canonical` | "Approve ... only if the amount is at most 317 dollars." |
| `equivalent_threshold` | The same sentence with each threshold restated across its boundary: "under 318 dollars" |
| `paraphrase` | Another structure, the canonical thresholds: "qualifies when the amount comes to 317 dollars or less" |
| `paraphrase_equivalent` | A rule of denial over the restated thresholds: "Deny any refund request where the amount is at least 318 dollars ... Approve everything else." |

Every text is rendered from a structured rule, and the tests execute that rule
for every phrasing over the whole integer range of each field: all four approve
exactly the same requests, so they share one label. The equivalence is exact
only because the fields are integers; "under 318" and "at most 317" differ on
317.5.

## Grouping and splits

- The four phrasings of one request share `case_id`, the state and the target.
  A report on this set rests on 100 cases, not 400 rows.
- A rule group (`metadata.rule_group`, such as `refunds-0`) and all its rows
  stay in one split: group 0 of every domain is calibration, group 1 is test.
  An equivalent threshold or a paraphrase never lands in the other split.
- No rule in calibration is equivalent to one in test. Rules are compared in
  inclusive form, so `< 318` and `<= 317` are the same rule.

There is no training split on purpose: the set is for checking a model trained
elsewhere, with the calibration split for fitting temperatures and the test
split read once.

## Records

The policy is the record's `context`, the request its `state`, and the question
`noul` with the options `No` and `Yes`:

```json
{
  "id": "pol-refunds-0-threshold_equal-canonical",
  "case_id": "pol-refunds-0-threshold_equal",
  "split": "calibration",
  "family": "policy-refunds",
  "language": "en",
  "context": "Approve a refund request only if the amount is at most 317 dollars. If the item category is electronics, the days since purchase must also be under 40 days.",
  "state": {"request_id": "R-55738", "amount_usd": 317, "item_category": "clothing", "days_since_purchase": 14, "channel": "web"},
  "question": {
    "kind": "noul",
    "instruction": "Does this refund request comply with the policy in the context?",
    "options": [{"name": "No"}, {"name": "Yes"}]
  },
  "target": [0.0, 1.0],
  "metadata": {
    "generator": "policy_diagnostics",
    "generator_version": "1",
    "rule_group": "refunds-0",
    "phrasing": "canonical",
    "probe": "threshold_equal"
  }
}
```

The state holds the request's own fields and one field no rule reads
(`channel` above), nothing else: no label, probe, phrasing or group. `exu-evaluate
--group-by metadata.probe` and `--group-by metadata.phrasing` split a report
along them.

## What the generator checks

`generate` refuses a set that fails any of these, and
`tests/test_policy_diagnostics.py` checks them again, with broken records to
show each check fires:

- Every target equals the structured rule's verdict for its phrasing.
- Every rule group and every case sits in one split, and no equivalent rule
  crosses splits.
- The state has exactly the request's fields and none of the words `approve`,
  `deny`, `comply`, `label`, `target` or `policy`.
- Every record loads through `TrainingExample`.

The tests also pin the oracle at its boundaries (equality on each operator, one
step past it, a false condition, a true one), check that each probe tests what
its name says, that the same seed gives the same records and hashes, and that
the encoder and decoder builders at `max_length=768` and `header_budget=256`
cut nothing, context included. The longest row is 59 words and 400 characters
with its context, well inside the default `context_budget` of 256 tokens.

## Manifest

`manifest.json` holds the generator name and `version`, the `seed`, the `counts`
(rows, cases, rule groups, and per split rows, cases, groups and "Yes" rows,
rows per probe), the `split_rule` in words, how the labels are made, and SHA-256
hashes of `records.jsonl` and of the generator script.
