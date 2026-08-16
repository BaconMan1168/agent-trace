# 06 — Predictive Modeling Plan

> **Historical plan:** sigmoid calibration was used throughout the frozen study;
> the optional isotonic comparison was not executed. See
> [`21_study_scope_and_deviations.md`](21_study_scope_and_deviations.md).

## 1. Target

At each fixed checkpoint K, estimate:

`P(resolved = 1 | information observable through action K)`

Failure risk is `1 - p_success`.

## 2. Core model set — CPU only

### M0 — prevalence baseline

Training-set success prevalence.

### M1 — static-prior logistic

Inputs:

- model family;
- scaffold;
- language;
- category;
- optional initial issue length.

This establishes what is predictable before behavior begins.

### M2 — telemetry-only logistic

Regularized logistic regression using online-safe prefix telemetry only.

### M3 — static + telemetry logistic

**Primary predictive model.**

This directly answers whether telemetry adds value beyond priors.

### M4 — HistGradientBoostingClassifier

Nonlinear CPU benchmark using the same online-safe information.

It tests whether interactions/nonlinearities materially improve predictive performance.

## 3. Explicit exclusions

Do not add:

- PyTorch;
- transformers;
- text embeddings;
- LLM classifiers;
- XGBoost/LightGBM unless a compelling CPU-only need emerges;
- Optuna;
- giant ensembles.

The project should showcase research discipline, not library count.

## 4. Preprocessing

Use scikit-learn `Pipeline` / `ColumnTransformer`.

Numerical:

- fold-fit median imputation if needed;
- log1p for registry-marked heavy tails;
- standardization for logistic models.

Categorical:

- one-hot encoding with unknown-safe handling.

All learned preprocessing fits within training folds only.

## 5. Hyperparameter search

Keep grids small.

### Logistic

Test a modest regularization grid, e.g. C = [0.1, 1, 10].

### HistGradientBoosting

Small grid over:

- learning rate;
- max leaf nodes;
- min samples leaf;
- L2 regularization.

Use 3-fold grouped CV within training only.

## 6. Primary metrics

### Discrimination

- ROC-AUC;
- PR-AUC with **failure as positive class**;
- PR-AUC with success as secondary.

Failure PR-AUC is particularly useful because the operational goal is catching failures.

### Probability quality

- Brier score;
- log loss.

### Calibration

- reliability diagram;
- calibration intercept/slope if stable;
- ECE as a descriptive summary.

### Operational warning metrics

At validation-selected failure-risk thresholds:

- failure recall at 5% FPR among successful runs;
- failure recall at 10% FPR;
- precision of alerts;
- fraction of all runs alerted.

## 7. Calibration protocol

Thresholding an early-warning monitor requires trustworthy probabilities.

Procedure:

1. train on train data;
2. choose calibration approach using validation only;
3. prefer sigmoid calibration as the default low-variance method;
4. compare isotonic only if validation sample size and stability support it;
5. freeze method;
6. evaluate final test once.

For grouped calibration, use precomputed group-safe folds where needed.

## 8. Incremental-value testing

At each K compare M1 vs M3 under identical test rows.

Report paired cluster-bootstrap CIs for:

- Δ failure PR-AUC;
- Δ ROC-AUC;
- Δ Brier;
- Δ log loss.

This is more scientifically informative than announcing one high AUC.

## 9. Feature-family ablations

Remove one family at a time from M3/M4:

- verification;
- context/exploration;
- repetition;
- editing/churn;
- errors/recovery;
- file concentration;
- output volume;
- workflow order.

Use identical splits and hyperparameter protocol.

## 10. Importance / interpretation

### Logistic

Use standardized coefficients with confidence intervals.

### HGB

Use permutation importance on held-out data, preferably grouped by feature family when correlations are high.

Do not rely on impurity importance.

SHAP is not required and should not be added merely for visuals.

## 11. Model-selection principle

The simple model wins if its performance is close and calibration/transfer are better.

If HGB improves IID AUC but degrades domain-transfer calibration, that is a substantive finding—not a reason to hide logistic regression.
