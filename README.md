# AgentTrace
## Interpretable Early-Warning Signals for Coding-Agent Failure

**Status:** frozen core and protocol-completion analyses complete; compact results published
**Primary dataset:** NVIDIA Open-SWE-Traces  
**Compute requirement:** free hosted CPU only  
**Local model training:** none  
**Paid APIs:** none  
**LLM inference required:** none

> **Research question:** Which model-agnostic behavioral telemetry signals predict eventual coding-agent success early in a run, how much predictive value do they add beyond task/model priors, and how well do those signals generalize across models and agent scaffolds?

## Why this project

Coding-agent evaluation usually ends with one number: whether the final patch resolves the task. But the trajectory contains a richer behavioral record—repository exploration, edits, tests, repeated commands, errors, file revisits, and validation. Recent work shows two things that motivate AgentTrace:

1. early failure prediction is possible, but existing monitors may use learned neural supervisors, policy signals, or trajectory text; and
2. naive behavioral correlations can be badly confounded by task difficulty.

AgentTrace therefore asks a narrower and more interpretable question: **can cheap structural telemetry, available online and independent of hidden reasoning, add robust predictive information beyond what we already know about the task and agent?**

The intended contribution is not “the first coding-agent failure predictor.” It is a carefully controlled study of **incremental predictive value, behavioral mechanisms, calibration, and transportability**.

The core experiment is frozen at commit `2779fa2`. Its 25 fitted models must not be
rerun or modified. See `docs/15_protocol_completion_addendum.md` for the completion
boundary and `docs/16_protocol_completion_kaggle_runbook.md` for the staged hosted
execution.

## Results in brief

- Behavioral telemetry adds little beyond static priors at K=3–10, but the paired
  cluster-bootstrap improvement is positive across all primary metrics by K=20–30.
- At K=30, the combined logistic model reaches ROC-AUC 0.629 and failure PR-AUC
  0.705; HGB reaches 0.644 and 0.718.
- Low-FPR sensitivity remains limited: K=30 HGB catches 13.8% of failures near a
  5% realized FPR and 22.9% near a 10% realized FPR.
- Held-out-scaffold ROC-AUC at K=10 falls to 0.547–0.576, making target-domain
  validation a central requirement rather than an afterthought.
- Grouped-label permutation and arbitrary-hash controls remain near chance, while
  a deliberately non-deployable future-information oracle performs substantially
  better.

Read the [final report](docs/17_final_report.md), open the
[results notebook](notebooks/01_results.ipynb), or inspect the
[compact aggregate release](artifacts/protocol_completion/07_aggregate/).

## Dataset

AgentTrace uses NVIDIA's **Open-SWE-Traces** corpus, released in 2026. The source dataset contains **207,489 trajectories** (18.3 GB) across:

- **2 agent scaffolds:** OpenHands and SWE-agent;
- **2 model families:** MiniMax-M2.5 and Qwen3.5-122B;
- **4 model × scaffold domains** stored separately;
- **9 programming languages**;
- ordered trajectory histories containing assistant/tool interactions;
- a `resolved` outcome (`1`, `0`, or `-1` when unavailable);
- task and patch metadata.

The public study does **not** require downloading or processing all 18.3 GB. The default protocol draws a deterministic, approximately shuffled **20,000 labeled-trajectory sample**: 5,000 from each model × scaffold domain. The sampling method is validated against known source marginals and all repeated instances remain grouped during splitting.

Why 20,000? It is large enough for strong statistical and predictive analysis while staying realistic on free hosted CPU. The project explicitly prioritizes methodological quality over needless compute consumption.

## $0 / no-local-compute contract

The complete published experiment must be reproducible without paid infrastructure.

**Allowed:**
- Kaggle free CPU notebooks as the primary execution environment;
- Google Colab free CPU as a fallback;
- public Hugging Face dataset streaming;
- open-source Python libraries;
- ordinary local editing, Git, and browser use.

**Forbidden for the core experiment:**
- paid API calls;
- commercial LLM inference;
- local LLM inference;
- GPU-dependent training;
- PyTorch/neural-network training;
- generating new coding-agent trajectories;
- requiring the user's laptop to run full ETL, bootstrap, or model fitting.

If a planned analysis cannot complete under free hosted CPU constraints, it must be simplified rather than moved to paid/local compute. See `docs/00_compute_and_cost_contract.md`.

## Study design at a glance

### Fixed online checkpoints

Predictions are made after the first **K = 3, 5, 10, 20, and 30 observable agent actions**. A feature may use only events available by that checkpoint.

This deliberately avoids using “first 25% of the run,” because eventual trajectory length is future information.

### Behavioral telemetry

Examples include:

- action/tool entropy;
- repeated action bigrams and loops;
- context-gathering before the first edit;
- repeated-file reads and edits;
- test/build/lint behavior;
- command/tool error accumulation;
- file-touch concentration;
- exploration → implementation → verification transitions;
- output-volume slope and acceleration;
- edit/test cycling and recovery after errors.

No hidden chain-of-thought interpretation is required.

### Statistical analysis

- task-clustered descriptive statistics;
- standardized effect sizes and confidence intervals;
- binomial GLM with cluster-robust standard errors by `instance_id`;
- GEE only as a resource-permitting sensitivity analysis;
- instance-level bootstrap / permutation tests;
- pre-specified interactions for model/scaffold transportability;
- within-task successful-vs-failed comparisons where repeated outcomes permit them;
- multiplicity correction.

### Predictive analysis

CPU-only scikit-learn models:

1. prevalence baseline;
2. static-prior logistic regression;
3. telemetry-only logistic regression;
4. static + telemetry logistic regression (**primary predictive model**);
5. HistGradientBoostingClassifier (**nonlinear benchmark**).

Evaluation emphasizes not just ranking but **probability quality and operational warning performance**:

- ROC-AUC;
- PR-AUC for failure;
- Brier score and log loss;
- reliability/calibration curves;
- failure recall at 5% and 10% false-positive-rate budgets;
- alert lead actions;
- cross-model and cross-scaffold transfer;
- feature-family ablations.

## Key methodological guardrails

- All trajectories sharing an `instance_id` stay in the same train/validation/test partition.
- Sampling preserves natural outcome prevalence among labeled rows; it does not artificially balance success/failure.
- The final model patch, full trajectory length, remaining steps, and future actions are forbidden predictors.
- Reference-patch complexity may be used only as an **offline inferential sensitivity control**, never in the deployable early-warning predictor.
- Thresholds and calibration are selected using validation data only.
- Test-set performance is evaluated once after analysis choices are frozen.
- Bootstrap resampling occurs at the task/instance level, not the trajectory row level.
- Statistical association is not described as causal.

## Why the positioning is defensible

Several recent projects overlap with pieces of this problem:

- **AgentStop (2026)** uses low-cost execution signals to terminate likely failures early.
- **Fail-Fast, Restart-Smart (2026)** trains a 0.6B learned monitor on observable trajectory prefixes.
- **Beyond Resolution Rates (2026)** shows that task difficulty can reverse naive behavior–outcome conclusions and finds context gathering and validation associated with success.
- **TraceProbe / What Resolve Rate Hides (2026)** builds a deterministic action taxonomy for coding-agent trace diagnosis.

AgentTrace is designed around the gap left between them: **large-sample, interpretable, leakage-safe telemetry analysis with explicit incremental-value and cross-domain calibration tests, requiring no learned LLM supervisor.**

See `docs/10_literature_positioning.md` and `CITATIONS.md` before writing any novelty claims.

## Repository map

Start with `INDEX.md`.

```text
AgentTrace/
├── README.md
├── INDEX.md
├── CITATIONS.md
├── LICENSE
├── requirements.txt
├── pyproject.toml
├── .gitignore
├── config/
│   ├── experiment.yaml
│   └── features.yaml
├── docs/
│   ├── 00_compute_and_cost_contract.md
│   ├── 01_research_protocol.md
│   ├── 02_dataset_and_sampling.md
│   ├── 03_event_taxonomy_and_features.md
│   ├── 04_leakage_splits_and_design.md
│   ├── 05_statistical_analysis_plan.md
│   ├── 06_predictive_modeling_plan.md
│   ├── 07_evaluation_and_robustness.md
│   ├── 08_visualization_and_story.md
│   ├── 09_repo_and_reproducibility.md
│   ├── 10_literature_positioning.md
│   ├── 11_reporting_and_portfolio.md
│   ├── 12_kaggle_execution_runbook.md
│   ├── 13_limitations_and_threats.md
│   ├── 14_setup_checklist.md
│   ├── 15_protocol_completion_addendum.md
│   ├── 16_protocol_completion_kaggle_runbook.md
│   └── 17_final_report.md
├── src/                         # importable pipeline and analysis code
├── tests/                       # parser, leakage, statistics, and model tests
├── notebooks/
│   ├── 00_kaggle_run.ipynb
│   ├── 01_results.ipynb
│   └── README.md
├── data/
│   └── .gitkeep
├── artifacts/
│   └── .gitkeep
└── .private/                    # optional local notes; intentionally Git-ignored
```

## Expected final portfolio signal

The value of AgentTrace is the research pipeline:

**nested traces → deterministic event normalization → leakage-safe prefixes → vectorized telemetry → clustered statistical inference → calibrated grouped ML → domain-shift analysis → interpretable failure analysis**.

That provides substantial evidence of Pandas, NumPy, SciPy/statsmodels, scikit-learn, experimental design, data engineering, and research judgment without turning the project into another LLM application.
