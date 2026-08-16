# 15 — Frozen Protocol-Completion Addendum

> **Historical plan:** statuses below were frozen before protocol-completion
> execution. For current portfolio status and planned-to-executed reconciliation,
> see [`RELEASE_STATUS.json`](../RELEASE_STATUS.json) and
> [`21_study_scope_and_deviations.md`](21_study_scope_and_deviations.md).

**Frozen on:** 2026-08-15  
**Base commit:** `2779fa2`  
**Purpose:** complete pre-specified analyses without changing the completed core experiment.

## 1. Non-negotiable boundary

The 20,000-trajectory sample, normalized events, 99,593 prefix rows, grouped split,
25 core fitted models, calibration choices, thresholds, predictions, and core test
evaluation are frozen. Protocol-completion code may read those outputs but must
never modify or rerun `artifacts/models/`, sampling, parsing, or feature extraction.

Every new generated file belongs under `artifacts/protocol_completion/`. Each stage
has its own completion marker, refuses to run when that marker exists, and has no
overwrite option. Full-data stages run on Kaggle CPU only, one cell at a time.

## 2. Status definitions

- **complete** — frozen output exists or the requirement was already satisfied.
- **pending** — required protocol-completion code or hosted execution remains.
- **optional** — pre-specified sensitivity that may be skipped for documented free-CPU limits.
- **skipped** — deliberately not run, with the reason recorded in the final audit.

## 3. Requirement matrix

| ID | Requirement | Status | Frozen evidence or completion output |
|---|---|---|---|
| CORE-01 | 20,000 labeled trajectories, 5,000 per domain | complete | Frozen processed sample |
| CORE-02 | Prefix risk sets at K = 3, 5, 10, 20, 30 | complete | Frozen 99,593-row prefix table |
| CORE-03 | Descriptive and clustered confirmatory inference | complete | 400 descriptive rows, 35 GLM rows, 7 contrasts |
| CORE-04 | Five core models at every checkpoint | complete | 25 fitted models, 85 CV configurations |
| CORE-05 | Grouped held-out test predictions and operating points | complete | 74,605 predictions and `artifacts/models/test_evaluation_complete.json` |
| CORE-06 | Core signal-emergence/calibration figures and cost audit | complete | Three SVG figures and zero-cost audit |
| EVAL-01 | Paired `instance_id`-cluster bootstrap metric CIs | pending | `01_evaluation/metric_bootstrap.csv` |
| EVAL-02 | Paired M3−M1 and other declared model differences | pending | `01_evaluation/model_difference_bootstrap.csv` |
| EVAL-03 | Calibration intercept, slope, ECE, reliability bins at every K/model | pending | `01_evaluation/calibration_summary.csv`, `calibration_bins.csv` |
| EVAL-04 | Domain, scaffold, model-family, and supported-language subgroups | pending | `01_evaluation/subgroup_metrics.csv` |
| EVAL-05 | High-confidence parser sensitivity | pending | `01_evaluation/parser_sensitivity.csv` |
| EVAL-06 | Oracle-control and output-tail inferential sensitivities | pending | `01_evaluation/inferential_sensitivities.csv` |
| EVAL-07 | Retrospective lead actions/output/assistant characters | pending | `01_evaluation/lead_time_summary.csv` |
| EVAL-08 | Deterministic TP/FP/FN/TN case exports | pending | `01_evaluation/error_cases.csv`, `error_case_timelines.csv` |
| EVAL-09 | Unknown-label encounter and covariate audit | pending | `01_evaluation/unknown_label_audit.csv` |
| EXT-01 | Train MiniMax, test Qwen; train Qwen, test MiniMax | pending | `02_transfer/transfer_metrics.csv` |
| EXT-02 | Train OpenHands, test SWE-agent; reverse | pending | `02_transfer/transfer_metrics.csv` |
| EXT-03 | Four leave-one-model×scaffold-domain-out fits | pending | `02_transfer/transfer_metrics.csv` |
| EXT-04 | M3 and M4 leave-one-feature-family-out ablations | pending | `03_ablation/ablation_metrics.csv` |
| EXT-05 | Grouped-label permutation negative control | pending | `04_controls/negative_controls.csv` |
| EXT-06 | Deterministic arbitrary-hash negative control | pending | `04_controls/negative_controls.csv` |
| EXT-07 | Future-event mutation invariance control | pending | `04_controls/future_mutation.json` |
| EXT-08 | Diagnostic leakage oracle, clearly non-deployable | pending | `04_controls/negative_controls.csv` |
| EXT-09 | HGB held-out grouped feature-family permutation importance | pending | `05_importance/hgb_grouped_permutation.csv` |
| EXT-10 | Five pre-specified behavior × model/scaffold interactions | pending | `06_confirmation/interactions.csv` |
| EXT-11 | Naive-versus-adjusted confounding demonstration | pending | `06_confirmation/confounding.csv` |
| EXT-12 | Restricted nonlinear sensitivity for selected top features | pending | `06_confirmation/nonlinearity.csv` |
| EXT-13 | Confirmatory GEE sensitivity | optional | `06_confirmation/gee.csv` or audited skip reason |
| FINAL-01 | Aggregate compact tables and required figures | pending | `07_aggregate/tables/`, `07_aggregate/figures/` |
| FINAL-02 | Machine-readable compliance matrix with artifact checks | pending | `07_aggregate/protocol_audit.json` |
| FINAL-03 | Final project status and cost/reproducibility audit | pending | `07_aggregate/project_status.json` |
| FINAL-04 | Clean presentation notebook using saved outputs only | pending | `notebooks/01_results.ipynb` after all analyses finish |
| FINAL-05 | Final portfolio report with qualified claims | pending | Final report after all analyses finish |
| OPS-01 | CPU only; no GPU, paid APIs, LLM inference, or neural training | complete | Frozen compute contract; rechecked by every marker |
| OPS-02 | Separate Kaggle cell per stage | pending | Protocol-completion Kaggle runbook |
| OPS-03 | Resumable markers and no overwrite path | pending | One immutable marker per stage |
| OPS-04 | Download/checkpoint every stage in Kaggle Files | pending | Runbook checkpoint gate after every cell |
| OPS-05 | Commit only code, docs, compact tables, and figures | pending | Final Git audit; raw data/models remain ignored |

## 4. Frozen completion decisions

1. Evaluation-only analyses consume frozen test predictions, frozen validation
   thresholds, the frozen split mapping, prefix features, trajectory index, and
   normalized events. They do not refit a core model.
2. New transfer, ablation, control, and sensitivity fits are protocol extensions,
   not revisions of the 25 core models. Their fitted objects and predictions stay
   inside their stage directory and are not release-committed.
3. Transfer models fit on source-domain training groups, calibrate and select alert
   thresholds on source-domain validation groups, then evaluate untouched target-
   domain test groups. No target outcome informs fitting, calibration, or thresholds.
4. Bootstrap samples resample `instance_id` clusters and use identical draws for
   paired model differences. Degenerate single-class replicates are recorded and
   excluded from percentile intervals rather than silently converted to scores.
5. Calibration summaries use success probabilities consistently: Brier/log loss,
   logistic calibration intercept/slope, and count-weighted absolute-gap ECE.
6. Supported-language subgroup results require both outcome classes and a declared
   minimum row and cluster count. Sparse groups remain in an eligibility audit but
   do not receive unstable metrics.
7. Grouped permutation importance jointly permutes every raw column in one feature
   family on held-out rows. It reports score loss for failure PR-AUC and Brier; it
   does not use impurity importance.
8. Lead time and error-case timelines are retrospective evaluation artifacts only.
   They never enter a deployable feature matrix.
9. Unknown-label analysis uses the frozen sampling encounter/audit outputs. Unknown
   outcomes remain excluded from all supervised models.
10. Presentation notebook editing and final narrative claims wait until all required
    stages have completed and the aggregate audit passes.

## 5. Hosted execution sequence

1. `01_evaluation` — frozen-prediction uncertainty, calibration, subgroups,
   sensitivities, lead time, error cases, and unknown labels.
2. `02_transfer` — true held-out model/scaffold/domain fits.
3. `03_ablation` — M3/M4 feature-family ablations.
4. `04_controls` — required negative and leakage controls.
5. `05_importance` — HGB grouped permutation importance.
6. `06_confirmation` — interactions, confounding, nonlinearity, optional GEE.
7. `07_aggregate` — tables, figures, protocol audit, and project status.

The runner for each numbered stage validates prerequisite files, creates only its
own directory, writes outputs atomically, and writes its completion marker last.
