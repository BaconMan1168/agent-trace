# 01 — Research Protocol

## 1. Study objective

AgentTrace measures whether **structural, observable behavior in an early coding-agent trajectory prefix** adds information about eventual task resolution beyond four coarse categorical covariates: model family, scaffold, language, and issue category.

It deliberately separates:

- **coarse static covariates** — known before execution;
- **online prefix telemetry** — observed by action K;
- **oracle/post-hoc information** — available only from the benchmark solution or completed run.

Only the first two may enter a deployment-facing predictor.

## 2. Primary research questions

### RQ1 — Incremental value

Does early behavioral telemetry improve held-out success/failure prediction over
model family, scaffold, language, and issue category?

Primary contrast:

`M_prior` vs `M_prior+telemetry`

This is the central project claim.

### RQ2 — Earliest useful signal

At what fixed action checkpoint does telemetry become useful?

Primary checkpoints:

- K = 3
- K = 5
- K = 10
- K = 20
- K = 30

Fixed counts are online-safe. Percent-of-final-trajectory checkpoints are not.

### RQ3 — Behavioral mechanisms

Which interpretable early behaviors are associated with resolution after adjustment
for model family, scaffold, language, and issue category?

Focus families:

- evidence gathering before editing;
- validation/testing behavior;
- repetitive loops;
- repeated-file churn;
- tool/command errors and recovery;
- workflow ordering;
- output-volume escalation;
- file-touch concentration.

### RQ4 — Transportability

Do learned behavioral relationships generalize across:

- MiniMax → Qwen and Qwen → MiniMax;
- OpenHands → SWE-agent and reverse;
- each held-out model × scaffold domain;
- major programming languages?

### RQ5 — Interpretability vs nonlinear complexity

Does a CPU-only nonlinear tabular model materially outperform regularized logistic regression, and if so, is the gain stable under domain shift and calibration analysis?

## 3. Confirmatory hypotheses

Freeze these before outcome-conditioned exploratory plotting.

### H1 — Context before modification

More repository context gathering before the first edit is associated with higher resolution probability, conditional on observed task/agent factors.

### H2 — Verification

Early testing/validation activity is associated with higher resolution probability.

### H3 — Repetition / looping

Higher early repetitive-action intensity is associated with lower resolution probability.

### H4 — Error accumulation

Higher command/tool failure rates are associated with lower resolution probability.

### H5 — Premature commitment

Editing before any meaningful read/search behavior is associated with lower resolution probability.

### H6 — Telemetry increment

`M_prior+telemetry` improves failure PR-AUC and/or Brier score relative to `M_prior` at one or more pre-specified checkpoints, with uncertainty reported using task-cluster bootstrap.

H6 is about **incremental information**, not necessarily a huge raw AUC.

## 4. Exploratory questions

Label these exploratory:

- nonlinear optimum for exploration share;
- repeated edit–test cycles that distinguish productive persistence from looping;
- language-specific signals;
- scaffold/model interactions;
- behavioral archetypes;
- whether error recovery is more informative than raw error count;
- whether alertability differs by failure subtype inferred from deterministic process patterns.

Use FDR correction for large exploratory families.

## 5. Population and units

**Primary observational unit:** one trajectory.

**Dependence/grouping unit:** `instance_id`.

The dataset contains repeated trajectories per software task. They are not independent and must never be randomly split across train/test.

**Primary supervised cohort:**

- sampled public trajectories;
- `resolved ∈ {0,1}`;
- parseable enough to identify observable actions;
- at least K actions for checkpoint-specific risk-set analysis.

`resolved == -1` is excluded from supervised outcomes but retained in the sampling/missing-label audit.

## 6. Primary endpoint

`Y_i = 1` when the trajectory is resolved, else `0`.

For operational early warning, report failure probability as `1 - P(success)`.

## 7. Main estimands

### Predictive estimand

Out-of-sample discrimination and calibration among trajectories still active at checkpoint K.

### Incremental estimand

Difference in predictive metrics between static-prior and static+telemetry models under identical grouped splits.

### Inferential estimand

Adjusted association between a standardized telemetry feature and resolution probability/odds, accounting for clustering by task.

Do not describe this as causal.

### Transfer estimand

Performance and calibration degradation under held-out model/scaffold domains.

## 8. Pre-analysis freeze

Before inspecting outcome-conditioned feature results:

1. lock sample seed and target;
2. lock event taxonomy version;
3. lock feature registry;
4. lock forbidden variables;
5. lock grouped split seed;
6. lock K checkpoints;
7. lock primary metrics;
8. lock confirmatory hypotheses;
9. save configuration hashes.

Later deviations must be logged as exploratory or corrective.

## 9. What counts as a successful project

The project succeeds if it answers the questions rigorously, even if telemetry is weak.

Strong outcomes include:

- interpretable telemetry adds clear early predictive value;
- only certain signals transport across agent domains;
- logistic regression matches nonlinear models;
- calibration degrades under domain shift despite good AUC;
- task priors dominate and structural telemetry adds little;
- naive behavior conclusions change after task controls.

A defensible negative result is better than a fabricated “breakthrough.”
