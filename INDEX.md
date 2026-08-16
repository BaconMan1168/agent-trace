# AgentTrace — Index

This repository is intentionally organized so a coding agent can implement it sequentially while the public research design remains readable and defensible.

## Read in this order

1. **`README.md`** — project framing, study question, and $0/no-local-compute promise.
2. **`docs/00_compute_and_cost_contract.md`** — non-negotiable execution constraints.
3. **`docs/01_research_protocol.md`** — research questions, hypotheses, endpoints, and estimands.
4. **`docs/02_dataset_and_sampling.md`** — source dataset, 20k sampling design, data schemas, and audit rules.
5. **`docs/03_event_taxonomy_and_features.md`** — deterministic action normalization and telemetry definitions.
6. **`docs/04_leakage_splits_and_design.md`** — grouped splits, risk sets, leakage blacklist, negative controls.
7. **`docs/05_statistical_analysis_plan.md`** — effect sizes, clustered GLMs, bootstrapping, permutation tests, interactions.
8. **`docs/06_predictive_modeling_plan.md`** — CPU-only sklearn models, grouped CV, calibration, and ablations.
9. **`docs/07_evaluation_and_robustness.md`** — low-FPR utility, cross-domain transfer, error analysis, uncertainty.
10. **`docs/08_visualization_and_story.md`** — figures, tables, and narrative arc.
11. **`docs/09_repo_and_reproducibility.md`** — implementation structure, tests, provenance, configs, artifacts.
12. **`docs/10_literature_positioning.md`** — closest prior work and safe novelty language.
13. **`docs/11_reporting_and_portfolio.md`** — final report/README/resume presentation.
14. **`docs/12_kaggle_execution_runbook.md`** — exact free-hosted-compute workflow.
15. **`docs/13_limitations_and_threats.md`** — limitations that must be acknowledged.
16. **`docs/14_setup_checklist.md`** — exact local verification and Kaggle handoff.
17. **`CITATIONS.md`** — research and official technical sources supporting the design.
18. **`docs/15_protocol_completion_addendum.md`** — frozen core boundary and requirement-status matrix.
19. **`docs/16_protocol_completion_kaggle_runbook.md`** — one-cell-per-stage completion workflow.
20. **`docs/17_final_report.md`** — final methods, results, limitations, and reproducibility report.
21. **`docs/18_claim_audit.md`** — claim-by-claim mapping to compact aggregate evidence.
22. **`docs/19_portfolio_case_study.md`** — concise portfolio narrative and verified resume bullets.
23. **`docs/20_interview_walkthrough.md`** — timed five-minute explanation and follow-up questions.

For a runnable visual walkthrough, use **`notebooks/01_results.ipynb`**. It reads
only the committed compact aggregate release and performs no model fitting.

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
