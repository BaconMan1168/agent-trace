# AgentTrace

## Interpretable Early-Warning Signals for Coding-Agent Failure

[![tests](https://github.com/BaconMan1168/agent-trace/actions/workflows/test.yml/badge.svg)](https://github.com/BaconMan1168/agent-trace/actions/workflows/test.yml)

**Status:** frozen study complete · [v1.0.0 public release](https://github.com/BaconMan1168/agent-trace/releases/tag/v1.0.0)<br>
**Scale:** 20,000 trajectories · 99,593 fixed-prefix rows · 25 frozen core models<br>
**Compute:** Kaggle CPU · $0 paid compute · no GPU, LLM inference, or neural training

> **Research question:** Which model-agnostic behavioral telemetry signals predict
> eventual coding-agent success early in a run, how much value do they add beyond
> task/model priors, and how well do those signals generalize across models and
> agent scaffolds?

Coding-agent evaluation usually ends with one number: whether the final patch
resolves the task. AgentTrace studies the process information hidden behind that
number—exploration, edits, tests, repetition, errors, recovery, and
validation—using cheap structural telemetry at fixed online checkpoints.

The contribution is a leakage-safe study of incremental predictive value,
calibration, low-FPR utility, and transportability. It is not a claim to introduce
early failure prediction or a production-ready stopping policy.

## Headline findings

- Telemetry adds little beyond static priors at K=3–10, but paired task-cluster
  bootstrap improvements become consistent by K=20–30.
- At K=30, combined logistic reaches ROC-AUC **0.629** and failure PR-AUC
  **0.705**; HGB reaches **0.644** and **0.718**, a modest nonlinear advantage.
- K=30 HGB catches only **13.8%** of failures near a 5% realized FPR and
  **22.9%** near a 10% realized FPR.
- Held-out-scaffold ROC-AUC at K=10 falls to **0.547–0.576**, making scaffold
  transfer the primary generalization weakness.
- Grouped-label permutation and arbitrary-hash controls remain near chance
  (ROC-AUC **0.513** and **0.495**), while a deliberately non-deployable
  future-information oracle reaches **0.704**.

![Incremental telemetry value becomes clear at K=20–30](artifacts/protocol_completion/07_aggregate/figures/incremental_value.svg)

**Main conclusion:** structural telemetry adds moderate incremental
failure-prediction value after approximately 20–30 observable actions, but low-FPR
sensitivity and cross-scaffold transportability remain limiting.

## How we validated the result

| Validation layer | What it established |
|---|---|
| Frozen design | Fixed K prefixes prevent final-length leakage; `instance_id`-grouped splits keep repeated task attempts together; calibration and thresholds use validation data only. |
| Stage 1 — Evaluation | Task-clustered intervals, calibration, subgroups, low-FPR recall, retrospective lead time, and error cases bound uncertainty and operational utility. |
| Stage 2 — Transfer | Held-out model, scaffold, and domain tests identify where the signal fails to transport. |
| Stages 3 and 5 — Interpretation | Ablation retrains without a feature family to test compensation; permutation importance scrambles a family for fixed HGB to measure current predictive dependence. Neither is causal. |
| Stage 4 — Controls | Grouped-label permutation, arbitrary hash, future mutation, and a diagnostic leakage oracle test noise rejection and prefix integrity. The oracle is non-deployable. |
| Stage 6 — Confirmation | Interactions, confounding adjustment, nonlinearity, GEE, and multiplicity correction test pre-specified associations under alternative specifications. |
| Stage 7 — Aggregation | Ten compact tables, seven figures, and machine-readable audit metadata make the evidence reviewable without raw or per-fit artifacts. |

Failure PR-AUC is prevalence-sensitive and is read alongside ROC-AUC, target
prevalence, Brier score, and log loss; lower Brier score and log loss are better.
Permutation importance is predictive, not causal. Retrospective lead time is
descriptive context, not a deployable feature.

## Explore the results

- [Presentation notebook](notebooks/01_results.ipynb) — an output-free walkthrough
  whose seven figures render directly on GitHub.
- [Final research report](docs/17_final_report.md) — the complete conventional
  research narrative and frozen-core-to-completion workflow.
- [Claim audit](docs/18_claim_audit.md) — every numerical statement mapped to
  committed aggregate evidence.
- [Portfolio case study](docs/19_portfolio_case_study.md) and
  [five-minute interview walkthrough](docs/20_interview_walkthrough.md).
- [Seven SVG figures](artifacts/protocol_completion/07_aggregate/figures/) and
  [ten compact tables](artifacts/protocol_completion/07_aggregate/tables/).

## Inspect or reproduce

For results-only review:

```bash
git clone https://github.com/BaconMan1168/agent-trace.git
cd agent-trace
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-results.txt
jupyter lab notebooks/01_results.ipynb
```

The notebook reads only the committed compact aggregate release and performs no
ETL, fitting, bootstrap, permutation, or new analysis. Execution is optional
because its narrative and figures render on GitHub without saved outputs.

Full reproduction is a separate Kaggle CPU workflow using dataset revision
`ad4805a5aa7de70d99cab0bb8f99b15304c76de0`, sampling seed `20260813`, and split
seed `131313`. Read the [compute contract](docs/00_compute_and_cost_contract.md),
[core runbook](docs/12_kaggle_execution_runbook.md),
[frozen-boundary addendum](docs/15_protocol_completion_addendum.md), and
[completion runbook](docs/16_protocol_completion_kaggle_runbook.md). Do not make
local full-model fitting part of ordinary review.

## Limitations

- The corpus contains benchmark-style coding-agent trajectories, not
  human-in-the-loop production sessions.
- Only two model families and two scaffolds are represented.
- Parser outputs inherit the limits of the source data and deterministic event
  taxonomy.
- Failure PR-AUC cannot be compared across domains in isolation because failure
  prevalence changes.
- Behavioral associations, ablations, and permutation importance are not causal
  effects.
- Low-FPR recall is too limited for autonomous early termination without new
  target-domain validation and an explicit cost model.

## Reproducibility boundary

The frozen core is anchored at commit `2779fa2`. All published stages ran on free
Kaggle CPU with no paid API, LLM inference, neural model, or locally generated
trajectories. Raw data, prefix tables, predictions, fitted models, per-fit runs,
and ZIP checkpoints remain untracked. See [INDEX.md](INDEX.md) for the complete
documentation map and [CITATIONS.md](CITATIONS.md) for research positioning and
sources.

The public portfolio signal is the complete research pipeline:

**nested traces → deterministic event normalization → leakage-safe prefixes →
vectorized telemetry → clustered inference → calibrated grouped ML → domain-shift
analysis → interpretable failure analysis**.
