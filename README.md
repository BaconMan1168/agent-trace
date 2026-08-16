# AgentTrace

## Interpretable Early-Warning Signals for Coding-Agent Failure

[![tests](https://github.com/BaconMan1168/agent-trace/actions/workflows/test.yml/badge.svg)](https://github.com/BaconMan1168/agent-trace/actions/workflows/test.yml)

**Status:** frozen study complete; compact results published<br>
**Scale:** 20,000 trajectories · 99,593 fixed-prefix rows · 25 frozen core models<br>
**Compute:** Kaggle CPU · $0 paid compute · no GPU, LLM inference, or neural training

> **Research question:** Which model-agnostic behavioral telemetry signals predict eventual coding-agent success early in a run, how much value do they add beyond task/model priors, and how well do those signals generalize across models and agent scaffolds?

Coding-agent evaluation usually ends with one number: whether the final patch
resolves the task. AgentTrace studies the process information hidden behind that
number—exploration, edits, tests, repetition, errors, recovery, and validation—using
only cheap structural telemetry available at fixed online checkpoints.

The contribution is a leakage-safe study of incremental predictive value,
calibration, low-FPR utility, and transportability. It is not a claim to introduce
early failure prediction or a production-ready stopping policy.

## Headline findings

- Telemetry adds little beyond static priors at K=3–10, but paired
  cluster-bootstrap improvements become consistent by K=20–30.
- At K=30, combined logistic reaches ROC-AUC **0.629** and failure PR-AUC
  **0.705**; HGB reaches **0.644** and **0.718**.
- K=30 HGB catches only **13.8%** of failures near a 5% realized FPR and
  **22.9%** near a 10% realized FPR.
- Held-out-scaffold ROC-AUC at K=10 falls to **0.547–0.576**, so
  target-domain validation remains necessary.
- Grouped-label permutation and arbitrary-hash controls remain near chance
  (ROC-AUC **0.513** and **0.495**), while a deliberately non-deployable
  future-information oracle reaches **0.704**.

![Incremental telemetry value becomes clear at K=20–30](artifacts/protocol_completion/07_aggregate/figures/incremental_value.svg)

**Main conclusion:** structural telemetry provides moderate incremental value once
enough behavior accumulates, but limited low-FPR recall and weak scaffold transfer
prevent treating the monitor as a universal stopping rule.

## Study design and leakage controls

| Design choice | Frozen implementation |
|---|---|
| Data | 20,000 labeled Open-SWE-Traces trajectories; 5,000 per model × scaffold domain |
| Online checkpoints | K = 3, 5, 10, 20, and 30 observable actions |
| Models | Prevalence, static logistic, telemetry logistic, combined logistic, and HGB |
| Splits | All trajectories for an `instance_id` stay in one train/validation/test partition |
| Uncertainty | Paired cluster bootstrap over `instance_id` for model differences |
| Operational evaluation | Calibration plus failure recall near 5% and 10% FPR budgets |
| Transfer | Held-out model, held-out scaffold, and leave-one-domain-out tests |

Key guardrails:

- K is a fixed action count, never a fraction of final trajectory length.
- Calibration and alert thresholds are chosen on validation data only.
- Future actions, full trajectory length, and reference-patch properties are
  excluded from deployable predictors.
- Failure PR-AUC is interpreted with target prevalence, ROC-AUC, Brier score,
  and log loss; lower Brier score and log loss are better.
- Permutation importance measures predictive dependence, not causal effects.
- The future-information oracle is a diagnostic leakage control and is always
  non-deployable; retrospective lead time is analysis context, not a feature.

The frozen core is anchored at commit `2779fa2`; its 25 fitted models must not be
rerun or modified. The seven completion stages read those artifacts without
refitting them.

## Explore the results

- [Presentation notebook](notebooks/01_results.ipynb) — an output-free walkthrough
  whose seven figures render directly on GitHub.
- [Final research report](docs/17_final_report.md) — methods, results, limitations,
  and interpretation.
- [Claim audit](docs/18_claim_audit.md) — numerical statements mapped to committed
  aggregate evidence.
- [Portfolio case study](docs/19_portfolio_case_study.md) and
  [five-minute interview walkthrough](docs/20_interview_walkthrough.md).
- [Seven SVG figures](artifacts/protocol_completion/07_aggregate/figures/) and
  [ten compact tables](artifacts/protocol_completion/07_aggregate/tables/).
- [Frozen protocol boundary](docs/15_protocol_completion_addendum.md) and
  [one-cell-per-stage Kaggle runbook](docs/16_protocol_completion_kaggle_runbook.md).
- [Literature positioning](docs/10_literature_positioning.md) and
  [bibliography](CITATIONS.md).

## Reproduce or inspect

### Results-only route

For reviewers who want to inspect the completed study without recomputation:

```bash
git clone https://github.com/BaconMan1168/agent-trace.git
cd agent-trace
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-results.txt
jupyter lab notebooks/01_results.ipynb
```

The notebook reads only
`artifacts/protocol_completion/07_aggregate/`. It performs no ETL, model fitting,
bootstrap, permutation, or new analysis. Execution is optional because the
narrative and figures render on GitHub without saved outputs.

### Full reproduction route

Full reproduction is a separate research workflow, not the portfolio quickstart.
Use Kaggle CPU, the frozen dataset revision
`ad4805a5aa7de70d99cab0bb8f99b15304c76de0`, sampling seed `20260813`, and split
seed `131313`.

1. Read the [compute contract](docs/00_compute_and_cost_contract.md) and
   [frozen protocol](docs/01_research_protocol.md).
2. Follow the [core Kaggle runbook](docs/12_kaggle_execution_runbook.md).
3. Respect the immutable frozen-core boundary in the
   [completion addendum](docs/15_protocol_completion_addendum.md).
4. Run the seven completion stages exactly as documented in the
   [one-cell-per-stage runbook](docs/16_protocol_completion_kaggle_runbook.md),
   preserving completion markers and download gates.
5. Verify checkpoint sizes and SHA-256 digests before restoring any stage.

Do not make local full-model fitting part of ordinary review.

## Limitations

- The corpus contains benchmark-style coding-agent trajectories, not
  human-in-the-loop production sessions.
- Only two model families and two scaffolds are represented.
- Parser outputs inherit the limits of the source data and deterministic event
  taxonomy.
- Failure PR-AUC changes with target failure prevalence and cannot be compared
  across domains in isolation.
- Behavioral associations and permutation importance are not causal effects.
- Low-FPR recall is too limited for autonomous early termination without new
  target-domain validation and an explicit cost model.

## CPU-only / $0 compute statement

All published stages ran on free Kaggle CPU. The study used no GPU, paid API,
LLM inference, neural model, or locally generated trajectories. Full ETL,
bootstrap, and model fitting are intentionally kept off the ordinary local
review path. If an analysis could not fit the free-hosted-CPU contract, the
protocol required simplifying it rather than moving to paid infrastructure.

See the [compute and cost contract](docs/00_compute_and_cost_contract.md) for the
complete boundary.

## Dataset and telemetry

AgentTrace uses NVIDIA Open-SWE-Traces, a 2026 corpus of 207,489 trajectories
across OpenHands and SWE-agent with MiniMax-M2.5 and Qwen3.5-122B. The study draws
a deterministic labeled sample rather than processing all 18.3 GB locally.

Telemetry includes action diversity, repeated bigrams and loops, context gathering
before the first edit, test/build/lint behavior, command errors and recovery,
file-touch concentration, workflow transitions, output-volume dynamics, and
edit/test cycling. No hidden chain-of-thought interpretation is required.

The CPU-only predictive benchmark compares prevalence, static-prior logistic,
telemetry-only logistic, combined logistic, and
`HistGradientBoostingClassifier`. Evaluation covers ranking, probability quality,
low-FPR warning performance, grouped uncertainty, transfer, and feature-family
ablations.

## Research positioning

AgentTrace occupies the gap between learned trajectory monitors and descriptive
trace taxonomies: large-sample, interpretable, leakage-safe telemetry analysis with
explicit incremental-value, calibration, and cross-domain tests, requiring no
learned LLM supervisor. See the [literature review](docs/10_literature_positioning.md)
before writing novelty claims.

## Repository map

```text
AgentTrace/
├── README.md
├── INDEX.md
├── CITATIONS.md
├── LICENSE
├── requirements.txt
├── requirements-results.txt
├── config/                       # frozen experiment and feature definitions
├── docs/                         # protocol, runbooks, final report, audits
├── src/                          # importable pipeline and analysis code
├── tests/                        # parser, leakage, statistics, and model tests
├── notebooks/
│   ├── 00_kaggle_run.ipynb
│   └── 01_results.ipynb
├── artifacts/protocol_completion/07_aggregate/
│   ├── tables/                   # 10 compact CSV tables
│   ├── figures/                  # 7 SVG figures
│   └── completion.json
└── .github/workflows/test.yml    # lightweight pytest CI only
```

The project’s portfolio signal is the research pipeline:

**nested traces → deterministic event normalization → leakage-safe prefixes →
vectorized telemetry → clustered inference → calibrated grouped ML → domain-shift
analysis → interpretable failure analysis**.
