# AgentTrace five-minute interview walkthrough

## 0:00–0:40 — Frame the question

“Coding-agent evaluation usually ends at resolve rate, but trajectories contain
observable process signals such as exploration, editing, testing, repetition, and
errors. I tested whether those cheap structural signals predict eventual failure
early, beyond model family, scaffold, language, and issue category, and whether
they transfer across agent domains.”

The goal was a controlled behavioral study, not a production stopping service.

## 0:40–1:25 — Explain the leakage-safe design

“I evaluated 20,000 trajectories at fixed K values of 3, 5, 10, 20, and 30
observable actions.”

Fixed K matters because a prefix such as “the first 25% of the run” requires knowing
the final trajectory length. That is future information and can make long failures
look predictable for the wrong reason.

All trajectories sharing an `instance_id` stay in one split. Repeated attempts at
the same task share difficulty and repository context; splitting them across train
and test would let the model learn task identity rather than transferable behavior.

## 1:25–2:10 — Describe evaluation beyond one ranking metric

“I compared coarse-static, telemetry-only, combined logistic, and nonlinear HGB
models using grouped held-out evaluation and clustered uncertainty.”

ROC-AUC measures ranking across thresholds. Failure PR-AUC focuses on the failure
class but changes with failure prevalence, so it is insufficient for cross-domain
comparison by itself. Brier score and log loss test probability quality, and
calibration matters because an alert threshold only has operational meaning when a
predicted risk is trustworthy. I also reported recall near 5% and 10% FPR budgets.

## 2:10–3:00 — Give the main result

“Telemetry adds little through K=10. At K=20–30, several pointwise paired intervals
exclude no improvement. At K=30, combined logistic reaches 0.629 ROC-AUC and 0.705
failure PR-AUC; HGB reaches 0.644 and 0.718.”

Those intervals were not familywise-adjusted across all five checkpoints and four
metrics, so I treat the exact emergence checkpoint as descriptive.

The operational ceiling is important: K=30 HGB catches only 13.8% of failures near
5% realized FPR and 22.9% near 10% realized FPR.

## 3:00–3:40 — Explain controls and interpretability

“Grouped-label permutation and arbitrary-hash controls stayed near chance. I also
included a deliberately non-deployable oracle using final length and
reference-patch properties.”

The oracle was useful as a diagnostic positive control: it showed the evaluation
could detect stronger signal when future information was intentionally introduced.
It was never treated as a valid feature set. Grouped permutation importance and
ablations showed distributed predictive dependence; neither was interpreted
causally.

## 3:40–4:25 — Explain transfer and why negative findings help

“Held-out-scaffold ROC-AUC at K=10 drops to roughly 0.547–0.576, weaker than
held-out-model transfer.”

The paired contrast quantifies that gap: scaffold transfer is about 0.068 ROC-AUC
lower for combined logistic and 0.070 lower for HGB, with both 95% task-cluster
intervals excluding zero. This was a post-release exploratory comparison; its
intervals are pointwise and unadjusted across supplemental contrasts.

That result prevents the convenient but unsupported claim that model-agnostic
features are automatically scaffold-agnostic. The modest and negative findings
make the study stronger because the design was capable of falsifying the desired
story. The conclusion is narrower and more credible: target-domain calibration and
validation remain necessary.

## 4:25–5:00 — Explain the compute choice and close

“The frozen core and seven completion stages ran on Kaggle CPU. The small no-refit
supplement ran locally on CPU from frozen outputs. Paid compute remained $0, with
no GPU, LLM inference, or neural training.”

A neural monitor was unnecessary because the estimand was the incremental value of
interpretable structural telemetry. Logistic regression, HGB, grouped splits,
clustered bootstrap uncertainty, calibration, controls, and transfer tests answered
that question directly while keeping the experiment repeatable under the frozen
configuration.

Close with: “AgentTrace demonstrates experimental design and research judgment as
much as model training: it identifies where behavioral telemetry helps, where it
does not, and what evidence would be required before deployment.”

## Likely follow-up questions

- **Why not use trajectory text?** It would change the question from cheap,
  model-agnostic telemetry to learned semantic monitoring and increase compute and
  privacy costs.
- **Why not optimize recall directly?** Thresholds must reflect an explicit false
  alarm cost; the study reports validation-selected operating points instead of
  inventing a production cost function.
- **Why cluster the bootstrap?** Multiple trajectories can share a task, so
  row-level resampling would overstate effective sample size and understate
  uncertainty.
- **What would come next?** Prospective target-scaffold validation, a specified
  intervention/cost model, and monitoring for calibration drift—not automatic
  deployment of the current benchmark.
- **Did every hypothesis work?** No. At K=10, H1 points in the opposite direction,
  H2 and H4 are inconclusive, H3 is mixed, and H5 is statistically aligned but
  practically tiny. That is part of the evidentiary record, not a result to hide.
- **Can a clean clone reproduce every historical byte?** No. It supports results
  inspection and computational replication from the pinned public source, but the
  historical raw, prediction, model, and checkpoint artifacts are not committed.

The detailed reconciliation is in the
[study scope and deviation record](21_study_scope_and_deviations.md).
