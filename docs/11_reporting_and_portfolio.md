# 11 — Reporting and Portfolio Plan

## 1. Final deliverables

- polished GitHub repository;
- reproducible CPU-only pipeline;
- research report;
- 6–10 strong figures;
- saved result tables;
- concise final README;
- optional short blog/post after results exist.

## 2. Report outline

### Abstract

Question, sample, methods, main result, implication.

### 1. Introduction

Why final resolve rate hides process information and why early structural observability matters.

### 2. Related work

AgentStop, FailFast, behavioral-driver studies, trace diagnostics.

### 3. Data and sampling

Open-SWE-Traces, 4 domains, streaming sample, representativeness audit.

### 4. Trace normalization

Deterministic event taxonomy and parser validation.

### 5. Methods

Fixed prefixes, grouped split, statistical inference, calibrated models, transfer.

### 6. Results

- sample/parser audit;
- behavior associations;
- incremental telemetry value;
- time/checkpoint curve;
- calibration;
- transfer;
- ablations.

### 7. Failure analysis

False positives, false negatives, structurally invisible failures.

### 8. Limitations

Observational/synthetic data, approximate sampling, only two model families/scaffolds, parser heuristics, missing labels.

### 9. Conclusion

What cheap telemetry can/cannot tell us.

## 3. Portfolio framing

Lead with research choices rather than technology names:

- 20k target trajectories from 207,489-run source corpus;
- four model × scaffold domains;
- deterministic trace normalization;
- fixed online prefixes;
- task-grouped splits;
- clustered inference;
- calibrated failure prediction;
- domain-shift evaluation;
- $0 hosted CPU reproducibility.

Then let the stack support the story:

- Pandas for nested ETL and transformations;
- NumPy for vectorized telemetry/bootstrap;
- SciPy/statsmodels for inference;
- sklearn for calibrated grouped prediction.

## 4. Resume bullet templates

Do not invent numbers before results.

Template 1:

> Built a leakage-safe behavioral evaluation pipeline over **[N] coding-agent trajectories** from Open-SWE-Traces, normalizing heterogeneous tool traces into **[X] online telemetry features** and evaluating failure prediction at fixed execution checkpoints.

Template 2:

> Showed that structural telemetry adds measurable failure-prediction value after
> 20–30 actions, while task-clustered transfer tests identified substantially weaker
> cross-scaffold ranking performance.

## 5. What will make it look strong

- visible data-engineering difficulty;
- methods that respect repeated tasks;
- pre-registration-like discipline;
- confidence intervals, not just point metrics;
- calibration, not just AUC;
- cross-domain transfer;
- thoughtful negative controls;
- honest limitations;
- public reproducibility without paid services.

## 6. What will make it look weak

- 30 plots with no research question;
- training an unnecessary neural net;
- random row splits;
- hiding sample bias;
- tuning on test;
- claiming novelty contradicted by 2026 papers;
- turning the project into a Streamlit app before the analysis is complete;
- writing resume numbers before the final pipeline reproduces them.
