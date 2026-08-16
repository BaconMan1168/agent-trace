# Study scope, deviations, and evidence boundary

This document reconciles the pre-analysis plans with the study that was actually
executed. It is part of the current portfolio release and does not rewrite the
immutable Stage 7 audit generated before final reporting.

## Claim boundary

The frozen static baseline contains four coarse categorical covariates: model
family, scaffold, programming language, and issue category. It contains no issue
text, repository identity, issue length, learned task representation, or deployable
task-complexity measure. Therefore the primary result is incremental value beyond
those four covariates—not beyond all possible task priors.

The main predictive evidence uses fixed action checkpoints, `instance_id`-grouped
partitions, validation-only calibration and thresholds, and task-clustered
bootstrap intervals. It supports a conditional predictive result, not a causal
claim or a production stopping policy.

## Planned-to-executed reconciliation

| Planned item | Executed study | Consequence for interpretation |
|---|---|---|
| Grouped assignment approximately preserving outcome and domain covariates | `instance_id` groups were deterministically shuffled into 70/15/15 partitions; the frozen public release did not retain a split-balance table | Task leakage is prevented, but stratified balance is not claimed. Current code writes `split_balance.csv` for future replications. |
| Initial task information in the static model | Model family, scaffold, language, and category only | Claims use “coarse categorical covariates.” |
| Within-task centered or matched analysis | Not executed | Static task characteristics were not fully controlled in the association analysis. Grouping and clustered uncertainty do not substitute for this estimand. |
| Sigmoid default with optional isotonic comparison | Sigmoid calibration was used; isotonic sensitivity was not run | Calibration-method sensitivity remains unknown. |
| Confirmatory behavioral hypotheses | Seven K=10 coefficients were recovered from the frozen Stage 1 sensitivity output and Holm-corrected as a new displayed family in the release supplement | This post-release exploratory summary reconciles H1–H5 at K=10 but does not recover the original 35-coefficient core multiplicity family or the full planned confirmatory analysis. |
| H6 across five checkpoints and several metrics | Paired task-cluster bootstrap intervals were computed separately for each checkpoint and metric | These are pointwise intervals, not a familywise-adjusted omnibus test. The exact emergence checkpoint is descriptive. |
| Transfer evaluation | Point estimates were in the original aggregate; 1,000-draw task-cluster intervals and paired transfer-kind differences were derived later from frozen transfer predictions | No model was refit and no frozen prediction changed. |
| Multiple sample and split seeds | One final sample seed and one group-split seed | Bootstrap uncertainty is conditional on the realized sample, split, fitted models, and tuning procedure. |
| Unknown-label covariate comparison and assistant-character lead time | Required metadata were not retained by the frozen ETL | Both remain unavailable rather than being reconstructed post hoc. |

## Post-release K=10 hypothesis-association summary

The public table
[`hypothesis_associations_K10.csv`](../artifacts/release_supplement/hypothesis_associations_K10.csv)
contains seven coefficients from the K=10 joint GLM, adjusted for model family,
scaffold, language, and category, with `instance_id`-clustered standard errors and
a post-release Holm correction across the seven displayed coefficients. It is an
exploratory reconciliation, not the original 35-coefficient core family.

- H1 was contradicted at this checkpoint: more context actions before the first edit
  were associated with lower resolution odds (OR 0.895, 95% CI 0.859–0.934;
  Holm-adjusted p < 0.00001). This is observational and may reflect residual task
  difficulty or agent struggle.
- H2 was inconclusive for both test count and test-after-edit.
- H3 was supported for repeated bigrams (OR 0.935, 95% CI 0.902–0.969;
  Holm-adjusted p = 0.0014), while repeated-file edit churn was inconclusive.
- H4 was inconclusive for error rate.
- H5 matched the expected direction for edit-before-read, but the estimated effect
  was practically tiny (OR 0.996, 95% CI 0.994–0.998; Holm-adjusted p = 0.00014).

These results are deliberately reported alongside the predictive findings even
though several hypotheses were unsupported or opposed.

## Transfer uncertainty supplement

The release supplement derives post-release task-cluster bootstrap intervals from
the frozen Stage 2 predictions. In exploratory paired comparisons on identical
trajectories and cluster draws,
scaffold-transfer ROC-AUC was lower than held-out-model transfer by 0.068 for
combined logistic (95% interval 0.044–0.092 lower) and 0.070 for HGB
(0.044–0.094 lower). It was also lower than leave-one-domain-out transfer by 0.038
(0.017–0.060) and 0.049 (0.029–0.069), respectively.

These intervals are pointwise and were not multiplicity-adjusted across models,
metrics, or reference kinds. The held-out-model comparison is cleaner than the
leave-one-domain-out comparison, which uses more source domains and training data
than held-out-scaffold.

The source tables are
[`transfer_metric_cis_K10.csv`](../artifacts/release_supplement/transfer_metric_cis_K10.csv)
and
[`transfer_kind_differences_K10.csv`](../artifacts/release_supplement/transfer_kind_differences_K10.csv).

## Reproducibility levels

1. **Results inspection:** the committed notebook, compact tables, and figures are
   publicly runnable and integrity-checkable.
2. **Computational replication:** the public dataset, pinned revision, code, seeds,
   and runbooks can regenerate the workflow on hosted CPU, subject to current
   platform and dependency availability.
3. **Byte-identical historical replay:** not guaranteed from a clean clone because
   raw data, frozen intermediates, predictions, fitted objects, and stage ZIPs are
   intentionally not in the public repository.

Run `python -m src.reporting.verify_release` to verify all committed historical and
supplemental release outputs against their recorded sizes and SHA-256 digests.

The frozen core and Stages 1–7 ran on Kaggle CPU. The small no-refit supplement ran
locally on CPU from frozen outputs; total paid compute remained $0.
