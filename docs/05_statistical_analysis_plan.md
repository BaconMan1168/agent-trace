# 05 — Statistical Analysis Plan

> **Historical plan:** the executed scope and deviations are recorded in
> [`21_study_scope_and_deviations.md`](21_study_scope_and_deviations.md). In the
> the public release includes a post-release K=10 summary with Holm correction
> across seven displayed coefficients. It does not recover the original
> 35-coefficient core family. H6 uses pointwise paired intervals across
> checkpoint/metric combinations rather than a familywise omnibus test.

## 1. Separate description, inference, and prediction

AgentTrace should not blur these questions:

- **description:** what differs between successful and failed trajectories?
- **inference:** what associations remain after adjustment and clustered uncertainty?
- **prediction:** what generalizes to held-out tasks?

Feature importance is not a replacement for inferential modeling.

## 2. Descriptive statistics

At each K, summarize major telemetry by outcome and domain.

For numeric features:

- N;
- missingness;
- median/IQR;
- mean/SD when useful;
- standardized mean difference;
- cluster-bootstrap CI for selected contrasts.

For categorical features:

- proportions;
- risk difference;
- odds ratio;
- chi-square/Fisher where appropriate.

Emphasize effect sizes over p-values.

## 3. Primary inferential model

Primary model: statsmodels binomial GLM/logistic regression with **cluster-robust standard errors by `instance_id`**.

Conceptual model:

`logit(P(resolved=1)) = telemetry + model + scaffold + language + category`

For selected sensitivity models add oracle reference-patch complexity, clearly labeled non-deployable.

Report:

- standardized coefficient;
- adjusted odds ratio;
- 95% CI;
- p-value;
- sample size and number of clusters.

## 4. Why cluster-robust uncertainty

Repeated trajectories from one task can share latent difficulty, repository structure, and benchmark properties. Treating them as IID would understate uncertainty.

## 5. Optional GEE sensitivity

Statsmodels GEE is appropriate for grouped correlated outcomes, but it is computationally heavier.

Run GEE for the small set of confirmatory features only if it fits comfortably within the free hosted CPU session.

If GEE is skipped due to runtime:

- do not replace it with paid compute;
- report cluster-robust GLM as primary;
- document the skipped sensitivity analysis.

## 6. Bootstrap

Resample `instance_id` clusters, not rows.

### Predictive metric CIs

Default B = 1,000 paired cluster bootstrap replicates.

### Inferential sensitivity

B = 500 for selected key contrasts if needed.

Use fixed NumPy RNG seeds.

Do not bootstrap every possible exploratory coefficient.

## 7. Permutation testing

For selected weak-assumption contrasts:

- permute outcome at the task/cluster level where design permits;
- or use paired within-task sign/permutation procedures.

Never independently shuffle repeated trajectories belonging to one task.

## 8. Nonlinearity

Potentially nonlinear features:

- exploration share;
- action entropy;
- error count;
- verification count;
- output volume.

Use a restrained approach:

- quantile-binned descriptive plots;
- one pre-specified spline/transform sensitivity for top features.

Avoid massive spline/interactions fishing.

## 9. Pre-specified interactions

Primary interaction checks:

- verification × scaffold;
- repetition × scaffold;
- verification × model;
- repetition × model;
- context-before-edit × scaffold.

These test transportability of behavioral mechanisms.

## 10. Multiple comparisons

Confirmatory hypotheses H1–H6:

- raw p-values plus Holm-adjusted p-values.

Large exploratory feature families:

- Benjamini–Hochberg FDR, q = 0.05.

## 11. Confounding demonstration

Include one explicit educational analysis motivated by prior work:

1. show a naive behavior/outcome relationship;
2. add task/agent controls or within-task comparison;
3. show how the estimate changes.

Final trajectory length may appear in this **post-hoc confounding demonstration only**, never as a deployable early predictor.

## 12. Robustness

Repeat key confirmatory effects:

- each scaffold separately;
- each model separately;
- high-confidence parser subset;
- top major languages;
- with/without oracle reference-patch controls;
- excluding extreme output-volume tails.

Call an effect robust only if direction and practical magnitude are reasonably stable.
