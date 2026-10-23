# Decoder diagnostics: the balanced-BoolQ plateau

On balanced BoolQ, one epoch of `Qwen/Qwen3-0.6B` with the decoder layout ended at
exactly `log 2` on two seeds in three, with a Yes minus No logit spread under 0.01
(`BENCHMARKS.md`, section 10). `scripts/probe_boolq_plateau.py` is a short,
bounded probe for telling the explanations of that plateau apart. It is a
diagnostic, not a remedy: it trains with the package's model, builder and loss,
writes no checkpoint, and changes nothing in the package.

## What it runs

The section 10 recipe, with every knob written out so a later default cannot move
the experiment:

| Setting | Value |
| --- | --- |
| Backbone | `Qwen/Qwen3-0.6B`, full fine-tune, float32 weights, autocast |
| Sequence | `--max-length 512`, header budget 192 |
| Batch | 4, gradient accumulation 4 (16 questions per update) |
| Learning rates | backbone `1e-5`, head `1e-4`, AdamW, weight decay 0.01 |
| Schedule | constant, no warm-up |
| Gradient clip | 1.0 |
| Loss | the default composite score (spherical 0.75, RPS 1.0) |
| Gradient checkpointing | on |

Every seed trains on the same rows (the whole balanced training split) for the
same number of updates; the seed changes the order and the head's initialisation.
The number of updates is set before the runs from the measured cost of a short
timing run, never from a quality curve, and a wall-clock cap per seed stops a run
that would exceed the GPU budget. A stopped run is recorded as
`budget_exhausted`, and a summary that contains one reads inconclusive.

```bash
uv run python scripts/probe_boolq_plateau.py run --data boolq-balanced.jsonl \
    --seed 17 --output artifacts/boolq-plateau --max-updates 402 \
    --snapshot-every 50 --budget-minutes 50
uv run python scripts/probe_boolq_plateau.py summarize artifacts/boolq-plateau
```

## What it records

Per update: the training loss, and the gradient norm of the head and of the
backbone before clipping.

At update 0 and at fixed updates after it, on a **probe set** of 256 rows of each
label drawn with a fixed seed from the validation split (the same rows for every
seed), with the backbone frozen for the measurement:

- the probe-set NLL next to the `uniform` bar (`log 2`) and the `prior` bar fitted
  on the training rows;
- the mean and spread of the Yes minus No logit;
- the distance between the two candidates' representations (norm of the
  difference, cosine), at two read positions;
- a linear probe on that difference at each position: L2-regularised logistic
  regression, four stratified folds of the probe set, fitted on the CPU.

The two read positions are the end-of-sequence token, which is what the package's
head reads, and the candidate's own last token. Both come from the builder's
sequences: the candidate position is the token before the builder's closing
`\nDecision:` and end-of-sequence, checked against the sequence itself, never a
token found by its id. A run also records how far the logits rebuilt from the
end-of-sequence read are from the package's own forward pass.

The training loss, the probe-set metrics and the linear probe are kept in separate
fields. The plateau is read off the probe set, not the training loss: on two
options the composite loss of a uniform guess is about 0.163, which looks like a
number that could fall.

## Reading the result

`summarize` refuses runs that did not share training rows, probe rows, update
budget or recipe, and applies these thresholds, fixed before the first run:

| Signal | Threshold |
| --- | --- |
| On the plateau | probe-set NLL within 0.01 of `log 2` and logit spread under 0.05 |
| A linear probe learns | held-out accuracy at least 0.60 and NLL at least 0.02 under `log 2` |
| The gradient collapsed | last-quarter median backbone norm under 1% of the first quarter's |

Then, for the seeds on the plateau:

- a probe at the end-of-sequence read learns while training does not: look at
  optimisation;
- only a probe at the candidate token learns: test that readout;
- the gradient collapsed: check execution and numerics before the architecture;
- no seed ends on the plateau: the short budget did not reproduce it, which is
  recorded as such.

A remedy found this way moves on to confirmation only if it recovers the stuck
seeds, improves their NLL by at least 0.02 and costs the seed that learned no
more than 0.01, in the same budget. These are triage criteria, not a statistical
guarantee. The result of the probe, or its inconclusion, is in `BENCHMARKS.md`
next to section 10.
