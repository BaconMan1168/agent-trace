# 10 — Literature Positioning and Novelty Guardrails

## 1. Do not use the original novelty claim

“Can we predict coding-agent failure before the run finishes?” is not novel by itself.

By mid-2026, multiple studies already address early termination/failure prediction and trajectory diagnostics.

## 2. Closest work

### AgentStop — Pham et al. (2026)

AgentStop predicts whether agent trajectories are likely to succeed using low-cost execution signals, including policy/runtime signals, and demonstrates early termination for coding/web tasks.

**AgentTrace distinction:**

- public multi-scaffold SWE trajectory corpus;
- deterministic cross-scaffold structural features;
- no token log-probabilities required;
- task-clustered statistical inference;
- explicit incremental value over model family, scaffold, language, and category;
- calibration and model/scaffold transportability.

### Fail-Fast, Restart-Smart — Wang et al. (2026)

FailFast trains a 0.6B learned monitor over observable trajectory prefixes and evaluates failure interception under false-positive budgets, plus restart strategies.

**AgentTrace distinction:**

- no neural/LLM monitor;
- structural telemetry instead of recent trajectory text;
- explanatory empirical analysis as a first-class goal;
- free CPU reproducibility;
- task-grouped association and prediction;
- calibration under scaffold/model shift.

### Beyond Resolution Rates — Mehtiyev & Assunção (2026)

Large-scale behavioral study of 9,374 trajectories / 19 agents. A major finding is that trajectory-length associations are confounded by task difficulty; context gathering and validation distinguish success more consistently.

**AgentTrace distinction:**

- fixed early prefixes rather than mainly completed-run behavior;
- held-out early-warning prediction;
- incremental-value benchmark;
- calibrated low-FPR operating points;
- 20k target sample from a newer large public corpus;
- explicit cross-domain predictor transport.

### What Resolve Rate Hides / TraceProbe — Shu et al. (2026)

TraceProbe normalizes heterogeneous trajectories into a canonical action taxonomy and applies deterministic diagnostics.

**AgentTrace distinction:**

- predictive rather than primarily diagnostic;
- fixed online prefix features;
- clustered inference;
- calibration/transfer;
- larger sampled corpus.

### Evidence-Conditioned Execution Layer — Xu et al. (2026)

This work studies premature modification before sufficient repository evidence and reports benefits from enforcing evidence conditions.

**AgentTrace relevance:**

It strengthens the motivation for testing context-before-edit and premature-commitment telemetry, while AgentTrace remains observational rather than an intervention study.

## 3. Safe contribution statement

Use:

> AgentTrace studies whether simple, interpretable coding-agent telemetry adds
> early predictive value beyond model family, scaffold, language, and issue
> category, and whether those signals remain calibrated across agent-domain shifts.

Good secondary framing:

> The project treats early failure warning as both a **prediction problem and a transportability problem**.

## 4. Claims to avoid

Never write:

- “first early failure predictor”;
- “first coding-agent trace analysis”;
- “first model-agnostic agent monitor” unless a new literature review establishes it;
- “causes success/failure” from observational coefficients;
- “representative random sample” if using finite-buffer streaming shuffle.

## 5. Potential standout outcomes

### A. Portable structural signals

A small set of features improves failure prediction and remains calibrated across domains.

### B. Domain-specific signals

Features appear strong IID but fail under model/scaffold shift. This is an important result about monitor portability.

### C. Simple model wins

Logistic regression matches HGB, strengthening the interpretability story.

### D. Priors dominate

Model family, scaffold, language, and issue category explain most predictive
information; structural telemetry adds little. This bounds the usefulness of cheap
monitors.

### E. Confounding reversal

Naive conclusions change after task-aware analysis, reinforcing the need for repeated-task controls.

## 6. Novelty check before release

Because this research area is moving quickly, repeat a literature search immediately before publishing the README/report.
