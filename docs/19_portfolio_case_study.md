# AgentTrace portfolio case study

## Interpretable early-warning signals for coding-agent failure

Coding-agent benchmarks usually report resolve rate: whether a final patch passes.
That outcome hides the process that produced it. AgentTrace asks whether cheap,
model-agnostic telemetry from the first few actions can identify failure risk before
a run ends—and whether that signal survives leakage controls and domain shift.

## The research problem

Early prediction is easy to overstate. A monitor can appear useful because it sees
future trajectory length, because repeated attempts at the same task leak across
splits, or because task/model identity carries most of the signal. Raw PR-AUC can
also change when failure prevalence changes, making transfer comparisons look
better or worse without a corresponding change in ranking quality.

The study therefore focuses on incremental value beyond static priors rather than
asking only whether a model can predict failure at all.

## The design

AgentTrace evaluates 20,000 labeled trajectories at five fixed online checkpoints:
K = 3, 5, 10, 20, and 30 observable actions. It uses structural features such as
context exploration, repetition, edits, verification, errors, recovery, action
diversity, and output-volume dynamics.

The design keeps every `instance_id` in one split, selects calibration and alert
thresholds on validation data, bootstraps task clusters, and excludes future
actions, final length, and reference-patch properties from deployable models. It
also includes negative controls, grouped permutation importance, feature-family
ablations, subgroup calibration, and model/scaffold/domain transfer tests.

## What the results show

Telemetry adds little beyond static priors through K=10. By K=20–30, the paired
improvement becomes consistent: K=30 combined logistic reaches ROC-AUC 0.629 and
failure PR-AUC 0.705, while HGB reaches 0.644 and 0.718.

![Incremental telemetry value](../artifacts/protocol_completion/07_aggregate/figures/incremental_value.svg)

The improvement is real but operationally limited. K=30 HGB recalls 13.8% of
failures near 5% realized FPR and 22.9% near 10% realized FPR. At K=10,
held-out-scaffold ROC-AUC falls to 0.547–0.576. A monitor trained in one scaffold
should therefore not be assumed portable to another.

![Transfer matrix](../artifacts/protocol_completion/07_aggregate/figures/transfer_K10.svg)

No single behavioral family explains performance. At K=10, context exploration,
output volume, and action diversity have the largest grouped HGB permutation
importance, but even the largest ablation loss is only 0.006 failure PR-AUC.
These are predictive dependencies, not causal effects.

![Grouped permutation importance](../artifacts/protocol_completion/07_aggregate/figures/hgb_importance_K10.svg)

## Why the modest findings matter

The strongest result is not a large benchmark number. It is a bounded conclusion
that survives controls: structural telemetry adds moderate information after enough
behavior accumulates, while low-FPR sensitivity and scaffold transfer remain weak.

That conclusion demonstrates research judgment across experimental design,
leakage prevention, clustered uncertainty, calibration, negative controls,
interpretability, and domain-shift testing. It also shows why a CPU-only tabular
pipeline was the right tool: the research question concerned observable process
structure, not whether a larger neural monitor could absorb trajectory text.

## Verified resume bullets

> Built a leakage-safe behavioral evaluation pipeline over 20,000 coding-agent
> trajectories, evaluating 25 frozen models across five online checkpoints with
> task-grouped splits, clustered bootstrap uncertainty, calibration, controls,
> ablations, and domain-transfer tests.

> Showed that structural telemetry adds measurable failure-prediction value after
> 20–30 actions, while identifying limited low-FPR recall and degraded
> cross-scaffold transportability through negative controls, held-out transfer,
> and feature-family analysis.

## Project links

- [GitHub presentation notebook](../notebooks/01_results.ipynb)
- [Final report](17_final_report.md)
- [Claim audit](18_claim_audit.md)
- [Compact figures and tables](../artifacts/protocol_completion/07_aggregate/)
