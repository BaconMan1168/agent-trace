# 07 — Evaluation, Robustness, and Failure Analysis

## 1. Evaluation hierarchy

1. grouped held-out-task performance;
2. calibration / probability quality;
3. low-FPR warning utility;
4. cross-model/scaffold transfer;
5. subgroup robustness;
6. qualitative error analysis using allowed prefix evidence.

## 2. Threshold selection

Never choose thresholds on test data.

On validation select thresholds approximating:

- 5% false-positive rate among ultimately successful trajectories;
- 10% FPR.

Freeze and apply to test.

## 3. Why FPR matters

A false positive corresponds to flagging/terminating a run that would eventually succeed. Early-stop research therefore treats false-positive budgets as a practical collateral-damage constraint.

AgentTrace does not itself terminate anything, but uses the same operating-point logic to evaluate whether a monitor could plausibly be useful.

## 4. Lead-time analysis

After an alert, use the completed trajectory **only as an evaluation outcome** to calculate:

- remaining action count;
- remaining tool-output characters;
- remaining assistant characters.

These quantities are forbidden predictors but valid retrospective measures of potential savings.

Report median and IQR, not only means.

## 5. Cross-domain transfer

For every transfer experiment report:

- failure PR-AUC;
- Brier;
- calibration curve;
- realized FPR at globally frozen threshold;
- recall at that threshold.

Ranking can remain strong while calibration fails; this is one of the most interesting possible results.

## 6. False-positive analysis

Inspect a small stratified sample of successful runs that were strongly flagged.

Ask whether they show:

- transient test failures followed by recovery;
- legitimate long exploration;
- agent-specific workflow styles;
- repeated edits that eventually converge;
- parser misclassification.

Do not use an LLM judge. Use normalized timelines and deterministic evidence.

## 7. False-negative analysis

For failures not flagged early:

- did structural telemetry look clean?
- did failure emerge only after implementation?
- was failure semantic rather than process-based?
- did the parser miss important status information?
- is the task intrinsically difficult despite disciplined workflow?

This helps explain the ceiling of telemetry-only monitoring.

## 8. Unknown labels

`resolved == -1` is not supervised data.

Report:

- encounter rate by domain;
- language/category differences where available;
- sampled-known vs sampled-unknown covariate distributions.

Non-random unknownness is a potential selection-bias threat.

## 9. Parser robustness

Compare:

- all eligible parsed trajectories;
- high-confidence parser subset.

Large performance differences suggest the model is learning parser artifacts.

## 10. Class imbalance

Do not alter the held-out test distribution.

Class weights may be considered for training if validation shows benefit, but natural prevalence must be preserved for calibration metrics.

## 11. Uncertainty

All final predictive metric CIs use `instance_id` cluster bootstrap.

Model comparisons use identical bootstrap samples for paired differences.

## 12. Negative controls

Required:

- grouped label permutation;
- arbitrary hash feature;
- future-event mutation;
- diagnostic leakage oracle.

If a negative control unexpectedly predicts well, stop and investigate before reporting results.
