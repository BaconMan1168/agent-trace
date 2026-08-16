# 04 — Leakage, Splits, and Experimental Design

## 1. Primary leakage risk: repeated tasks

Open-SWE-Traces contains multiple trajectories for the same software `instance_id`, potentially across agent/model domains.

A random trajectory-level split can expose the same task to both training and test data, allowing task difficulty or repository particulars to leak.

**Non-negotiable rule:** all sampled rows with the same `instance_id` receive one split.

## 2. Frozen primary split

Target:

- train 70%
- validation 15%
- test 15%

Group = `instance_id`.

Use a deterministic grouped assignment and audit the observed balance of:

- outcome prevalence;
- model family;
- scaffold;
- language;
- category.

The frozen implementation randomly shuffles unique `instance_id` groups; it does
not perform outcome/covariate stratification. Persist the split mapping, hash it,
and save the observed balance audit. The historical public release did not retain
that audit; see [the deviation record](21_study_scope_and_deviations.md).

## 3. Grouped cross-validation

Within training only:

- `StratifiedGroupKFold(n_splits=3)` if feasible;
- otherwise `GroupKFold(n_splits=3)` plus balance audit.

Three folds are a deliberate free-compute choice.

All imputation, scaling, encoding, and feature selection occurs inside fold pipelines.

## 4. Checkpoint risk sets

At checkpoint K, only trajectories with at least K actions could have received an alarm at K.

For each K report:

- `N_active(K)`;
- success/failure prevalence in that risk set;
- domain composition.

Do not compare metric curves across K as though the evaluated population is identical.

## 5. Leakage blacklist

Forbidden in online predictors:

- `resolved`;
- `metadata.model_patch.*`;
- final patch size;
- full trajectory length;
- remaining steps;
- future action/test/error outcomes;
- any full-run aggregate calculated before truncation;
- any percentile-of-final-run checkpoint.

Reference-patch complexity is oracle information and can appear only in explicitly offline inferential sensitivity analyses.

## 6. Prefix-construction invariant

The implementation must:

1. truncate events to `event_idx <= K`;
2. then compute prefix aggregations.

Never compute a full-run aggregate and subsequently mask the output.

## 7. Automated leakage tests

Required tests:

### Future mutation test

Take a trajectory, alter every event after K, and verify every prefix feature remains identical.

### Forbidden-column scanner

Reject any model matrix whose feature name matches blacklist patterns.

### Group split test

Assert `instance_id` has exactly one split label.

### Outcome isolation test

Event parser source must not reference `resolved` except outside parsing functions/tests.

## 8. Task-difficulty controls

Recent research shows behavior–failure relationships can change after task difficulty is controlled.

Use:

1. group-aware evaluation;
2. model/scaffold/language/category covariates;
3. reference patch complexity in offline inference sensitivity only;
4. within-instance comparisons for tasks with success/failure variation when
   available;
5. cluster-robust uncertainty.

## 9. Within-task secondary analysis

For `instance_id`s with both resolved and unresolved sampled trajectories:

- compute within-task centered telemetry;
- compare successful vs failed trajectories on the same task;
- optionally fit a fixed-effect/matched formulation if stable.

This is powerful because all static task characteristics are implicitly controlled, but the estimand applies only to tasks exhibiting outcome variation.

**Release outcome:** this secondary analysis was not executed and is not used to
support the published association claims. See
[the deviation record](21_study_scope_and_deviations.md).

## 10. Domain-shift experiments

### Hold out model

- train MiniMax, test Qwen;
- train Qwen, test MiniMax.

### Hold out scaffold

- train OpenHands, test SWE-agent;
- reverse.

### Leave-one-domain-out

Four experiments, one for each model × scaffold target.

### Language shift

Optional for high-support languages only.

## 11. Negative controls

- permute labels at the `instance_id` level and verify performance collapses near chance;
- verify arbitrary trajectory hash has no signal;
- run a diagnostic-only leakage oracle with post-hoc features to demonstrate why they are forbidden;
- mutate future trajectory events and verify predictions at K do not change.

Leakage-oracle performance must never be reported as legitimate model performance.
