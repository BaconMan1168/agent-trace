# AgentTrace — Index

This repository separates the frozen protocol/design record from the current
portfolio release. Documents 00–16 preserve what was planned and how the frozen
workflow was executed; documents 17–21 report, audit, and reconcile the released
study.

## Read in this order

1. **`README.md`** — current project framing, principal results, and verification path.
2. **`RELEASE_STATUS.json`** — current machine-readable portfolio status; distinct from the immutable historical aggregate audit.
3. **`docs/17_final_report.md`** — final methods, results, limitations, and reproducibility report.
4. **`docs/21_study_scope_and_deviations.md`** — planned-versus-executed analysis reconciliation.
5. **`docs/18_claim_audit.md`** — claim-by-claim mapping to committed evidence.

## Frozen protocol and execution record

Read these as dated design/execution records, with the scope document above taking
precedence when planned and executed work differ:

1. **`docs/00_compute_and_cost_contract.md`** — non-negotiable execution constraints.
2. **`docs/01_research_protocol.md`** — research questions, hypotheses, endpoints, and estimands.
3. **`docs/02_dataset_and_sampling.md`** — source dataset, 20k sampling design, data schemas, and audit rules.
4. **`docs/03_event_taxonomy_and_features.md`** — deterministic action normalization and telemetry definitions.
5. **`docs/04_leakage_splits_and_design.md`** — grouped splits, risk sets, leakage blacklist, negative controls.
6. **`docs/05_statistical_analysis_plan.md`** — effect sizes, clustered GLMs, bootstrapping, permutation tests, interactions.
7. **`docs/06_predictive_modeling_plan.md`** — CPU-only sklearn models, grouped CV, calibration, and ablations.
8. **`docs/07_evaluation_and_robustness.md`** — low-FPR utility, cross-domain transfer, error analysis, uncertainty.
9. **`docs/08_visualization_and_story.md`** — figures, tables, and narrative arc.
10. **`docs/09_repo_and_reproducibility.md`** — implementation structure, tests, provenance, configs, artifacts.
11. **`docs/10_literature_positioning.md`** — closest prior work and safe novelty language.
12. **`docs/11_reporting_and_portfolio.md`** — reporting plan and portfolio framing.
13. **`docs/12_kaggle_execution_runbook.md`** — core hosted-compute workflow.
14. **`docs/13_limitations_and_threats.md`** — planned limitations and current additions.
15. **`docs/14_setup_checklist.md`** — local verification and Kaggle handoff.
16. **`docs/15_protocol_completion_addendum.md`** — frozen-core boundary and pre-execution requirement matrix.
17. **`docs/16_protocol_completion_kaggle_runbook.md`** — protocol-completion workflow.
18. **`CITATIONS.md`** — research and technical sources supporting the design.

## Current release presentation

- **`docs/19_portfolio_case_study.md`** — concise portfolio narrative and verified resume bullets.
- **`docs/20_interview_walkthrough.md`** — timed five-minute explanation and follow-up questions.
- **`artifacts/release_supplement/`** — exploratory K=10 hypothesis summary and pointwise transfer uncertainty derived from frozen outputs.
- **`notebooks/01_results.ipynb`** — output-free visual walkthrough using only committed evidence.
- **`src/reporting/verify_release.py`** — SHA-256 and size verification for all 22 committed research outputs.

For a runnable visual walkthrough, use **`notebooks/01_results.ipynb`**. It reads
only committed evidence and performs no model fitting.

## Machine-readable controls

- `config/experiment.yaml` — sample target, checkpoints, split ratios, seeds, models, bootstrap counts, and free-compute limits.
- `config/features.yaml` — feature registry starter plus leakage blacklist.
- `requirements.txt` — CPU-only dependencies; deliberately no PyTorch, LLM SDK, or paid inference client.
- `.gitignore` — excludes raw/processed data, credentials, notebook caches, large artifacts, and private implementation scaffolding.

## Private coding-agent implementation material

The optional `.private/` directory is excluded from the public repository and may contain local implementation notes such as:

- `.private/AGENT_EXECUTION.md`
- `.private/QUALITY_GATES.md`
- `.private/DECISIONS.md`
- `.private/AGENT_HANDOFF_PROMPT.md`

If used, they may contain implementation sequencing, acceptance tests, and local agent instructions. Excluding them is repository hygiene; public research claims must remain accurate and reproducible.

## Hard stop conditions

The coding agent must stop and redesign—not spend money or use the laptop for heavy compute—if any core step requires:

- a paid API;
- an LLM inference endpoint;
- local model inference/training;
- GPU-only computation;
- processing all 18.3 GB when the sampled protocol suffices;
- test-set tuning;
- outcome leakage.
