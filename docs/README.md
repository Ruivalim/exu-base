# Documentation

Two ways in. If you are here to train something, follow the
[usage guide](usage-guide.md) step by step. If you want the whole picture first,
with the reasoning and the traps, read the [Exu guide](exu-guide.md). Then pick
the reference that matches what you are doing.

| Document | Read it when |
| --- | --- |
| [usage-guide.md](usage-guide.md) | You have data and want a trained, calibrated checkpoint: the commands, the report, the failure modes |
| [exu-guide.md](exu-guide.md) | You are starting a model and want the whole picture, with the traps |
| [algorithm.md](algorithm.md) | You want the reward and policy-gradient math, and what the code does with it |
| [dataset-format.md](dataset-format.md) | You are writing or converting data |
| [checkpoints.md](checkpoints.md) | You are saving, loading or shipping a model |
| [evaluation.md](evaluation.md) | You are about to claim a number, or decide whether to ship |
| [relational-benchmark.md](relational-benchmark.md) | You want the synthetic pairs that separate set dependence from order invariance |
| [policy-diagnostic.md](policy-diagnostic.md) | You want the executable-policy pilot and what its oracle means |
| [decoder-diagnostics.md](decoder-diagnostics.md) | A decoder run sits at the uniform guess and you want to know why |
| [exu-guide.pt-BR.md](exu-guide.pt-BR.md) | You prefer to read the walkthrough in Portuguese |
| [usage-guide.pt-BR.md](usage-guide.pt-BR.md) | You prefer the training walkthrough in Portuguese |

## The short version

1. Fix the contract: state plus typed question in, distribution out.
2. Pick a bidirectional encoder with a mask token and a tokenizer that is
   efficient in your language.
3. Build one sequence per question with a marker per option, under an explicit
   token budget.
4. Convert labeled data into typed questions with distributions as targets.
5. Train the direct baseline first. It is the bar.
6. Add the RLCD policy and keep it only if it beats the baseline on held-out ECE
   or NLL.
7. Fit temperatures on held-out data, per type and option-count bucket.
8. Evaluate with the trivial baselines beside your numbers.
9. Export a portable checkpoint and exercise the real binary.
