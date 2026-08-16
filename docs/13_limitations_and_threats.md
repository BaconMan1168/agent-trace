# 13 — Limitations and Threats to Validity

## 1. Synthetic trajectory corpus

Open-SWE-Traces was generated using coding-agent scaffolds/models on benchmark-style tasks. Results may not transfer directly to human-in-the-loop production coding sessions.

## 2. Model/scaffold coverage

The dataset spans two model families and two scaffolds, which is useful for transport tests but not representative of all coding agents.

A “model-agnostic” feature definition does not guarantee model-agnostic predictive performance.

## 3. Approximate sampling

The 20k design uses streaming/shard-aware approximate shuffling for free-compute feasibility rather than processing all 207,489 rows.

Mitigation:

- fixed seeds;
- four-domain quotas;
- sample-vs-source marginal audits;
- shard-stratified fallback.

## 4. Missing outcome labels

`resolved == -1` rows are excluded from supervised modeling. If missingness is systematic, the labeled cohort may be selected.

## 5. Parser construct validity

Canonical action families are deterministic heuristics over heterogeneous traces. Misclassification can attenuate or create apparent signals.

Mitigation:

- hand-verified fixtures;
- parser confidence;
- unknown category;
- high-confidence sensitivity subset.

## 6. Structural telemetry ceiling

Semantic reasoning errors may be invisible to tool/action telemetry. A clean-looking workflow can still implement the wrong fix.

This is not a flaw to hide; it is central to interpreting false negatives.

## 7. Observational inference

Associations between testing/context/repetition and success are not causal interventions. Agent capability and task difficulty can influence both behavior and outcome.

Mitigation:

- task grouping;
- covariate adjustment;
- planned within-task comparisons were not completed;
- oracle task-complexity sensitivity.

## 8. Benchmark labels

`resolved` reflects benchmark resolution, not necessarily code quality, maintainability, security, or user satisfaction.

## 9. Checkpoint survivor composition

Later K checkpoints include only trajectories long enough to reach K. This changes the evaluated risk set and can create survivor-selection differences across K.

Report `N_active(K)` and prevalence every time.

## 10. Calibration under shift

A classifier can retain AUC while losing probability calibration in a held-out model/scaffold. Cross-domain calibration is therefore mandatory rather than optional.

## 11. External validity of low-FPR alerts

Potential “saved actions/characters” are retrospective estimates, not measured deployment savings. AgentTrace does not actually terminate/restart runs.

## 12. Free-compute reproducibility

Kaggle/Colab quotas are external and may change. The methodological pipeline is CPU-light by design, but future platform policies are outside project control.

## 13. Conditional uncertainty

Cluster-bootstrap intervals quantify held-out task-cluster sampling uncertainty
conditional on the frozen sample, group split, fitted models, and tuning procedure.
They do not measure sensitivity to alternative sampling seeds, split assignments,
or model-training seeds.

## 14. Protocol deviations

The frozen split was grouped but not stratified, within-task analysis was not run,
and isotonic calibration was not compared. These and other scope boundaries are
listed in [the study deviation record](21_study_scope_and_deviations.md).
