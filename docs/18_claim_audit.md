# Final report claim audit

This audit maps the principal numerical results in
[`17_final_report.md`](17_final_report.md) to the immutable compact aggregate under
`artifacts/protocol_completion/07_aggregate/` or the separately committed
frozen-evidence supplement under `artifacts/release_supplement/`. Values were
checked against the displayed filters at portfolio finalization; historical
aggregate files were not modified.

## Result claims

| Report claim | Committed evidence | Filter or row | Audit |
|---|---|---|---|
| K=10 combined-vs-static differences and paired intervals | [`incremental_value.csv`](../artifacts/protocol_completion/07_aggregate/tables/incremental_value.csv) | `checkpoint=10`, static → combined, ROC-AUC / failure PR-AUC / Brier | Matches; Brier is candidate minus reference and lower is better |
| K=20 and K=30 combined-vs-static improvements | [`incremental_value.csv`](../artifacts/protocol_completion/07_aggregate/tables/incremental_value.csv) | `checkpoint in {20,30}`, static → combined | Matches; paired cluster draws are recorded in the table |
| K=10 and K=30 model metrics, ECE, and calibration slopes | [`calibration.csv`](../artifacts/protocol_completion/07_aggregate/tables/calibration.csv) | `checkpoint in {10,30}` | Matches after displayed rounding; lower Brier/log loss/ECE are better |
| K=30 HGB ROC-AUC and failure-PR-AUC intervals | [`predictive_metric_cis.csv`](../artifacts/protocol_completion/07_aggregate/tables/predictive_metric_cis.csv) | `checkpoint=30`, `model=hist_gradient_boosting` | Matches paired cluster-bootstrap output |
| HGB-vs-combined failure-PR-AUC gain at five checkpoints | [`incremental_value.csv`](../artifacts/protocol_completion/07_aggregate/tables/incremental_value.csv) | combined → HGB, `metric=failure_pr_auc` | Range is 0.0131–0.0236; all paired intervals are above zero |
| K=30 low-FPR recall for HGB and combined logistic | [`ablations.csv`](../artifacts/protocol_completion/07_aggregate/tables/ablations.csv) | `ablation_family=__FULL__`, `checkpoint=30` | Matches; thresholds were validation-selected and FPRs shown are realized test FPRs |
| K=10 retrospective HGB lead actions | [`lead_time.csv`](../artifacts/protocol_completion/07_aggregate/tables/lead_time.csv) | `checkpoint=10`, `resolved=0`, targets 0.05 and 0.10 | Medians 80 and 77; descriptive only, never a deployable feature |
| K=10 grouped permutation importance | [`hgb_importance.csv`](../artifacts/protocol_completion/07_aggregate/tables/hgb_importance.csv) | `checkpoint=10`, `metric=failure_pr_auc` | Matches; interpreted as predictive dependence, not causality |
| K=10 HGB feature-family ablations | [`ablations.csv`](../artifacts/protocol_completion/07_aggregate/tables/ablations.csv) | `checkpoint=10`, HGB, non-full families | Matches; largest losses are 0.0060 and 0.0037 |
| K=10 held-out model, scaffold, and domain ROC-AUC ranges | [`transfer.csv`](../artifacts/protocol_completion/07_aggregate/tables/transfer.csv) | Group by `transfer_kind` and `model` | Matches after rounding; failure PR-AUC is not compared without target prevalence context |
| K=10 transfer intervals and paired transfer-kind differences | [`transfer_metric_cis_K10.csv`](../artifacts/release_supplement/transfer_metric_cis_K10.csv) and [`transfer_kind_differences_K10.csv`](../artifacts/release_supplement/transfer_kind_differences_K10.csv) | `metric=roc_auc`, combined logistic and HGB | Matches 1,000-draw task-cluster bootstrap; post-release paired contrasts reuse identical cluster draws and are pointwise/unadjusted |
| K=10 subgroup ROC-AUC and Brier ranges | [`subgroups.csv`](../artifacts/protocol_completion/07_aggregate/tables/subgroups.csv) | `model=hist_gradient_boosting`, `eligible=true` | Matches after rounding; no uniform-reliability claim is made |
| Negative controls and diagnostic oracle | [`negative_controls.csv`](../artifacts/protocol_completion/07_aggregate/tables/negative_controls.csv) | All three rows | Matches; the oracle uses future/diagnostic information and is non-deployable |
| Holm-adjusted interaction result | [`interactions.csv`](../artifacts/protocol_completion/07_aggregate/tables/interactions.csv) | repeated-bigram rate × model family | Matches after rounding; described as association heterogeneity, not causality |
| K=10 H1–H5 adjusted association summary | [`hypothesis_associations_K10.csv`](../artifacts/release_supplement/hypothesis_associations_K10.csv) | Seven displayed rows | Matches frozen Stage 1 sensitivities; post-release Holm correction applies only across these rows, not the original 35-coefficient core family |

## Design and provenance claims

| Claim | Committed evidence | Audit |
|---|---|---|
| Five checkpoints, 20,000 labeled trajectories, and 25 frozen core models | [`protocol_audit.json`](../artifacts/protocol_completion/07_aggregate/protocol_audit.json) and [`completion.json`](../artifacts/protocol_completion/07_aggregate/completion.json) | Matches frozen completion metadata |
| 99,593 frozen prefix rows | Frozen-core inventory recorded before aggregation | Cross-checked during completion; the compact aggregate intentionally contains only result summaries, so this count is not reconstructed from test-subset rows |
| 10 compact tables, 7 SVG figures, and 19 release outputs | [`completion.json`](../artifacts/protocol_completion/07_aggregate/completion.json) | Matches the recorded output manifest |
| CPU-only, no GPU, LLM inference, neural training, paid API, or paid compute | [`completion.json`](../artifacts/protocol_completion/07_aggregate/completion.json) and [`project_status.json`](../artifacts/protocol_completion/07_aggregate/project_status.json) | Matches machine-readable cost audit |
| Paired, task-clustered uncertainty | [`incremental_value.csv`](../artifacts/protocol_completion/07_aggregate/tables/incremental_value.csv) and [`predictive_metric_cis.csv`](../artifacts/protocol_completion/07_aggregate/tables/predictive_metric_cis.csv) | `paired_cluster_draws=true`; cluster counts are recorded |
| Current portfolio completion status | [`RELEASE_STATUS.json`](../RELEASE_STATUS.json) | Matches post-aggregation notebook, report, and Git-finalization evidence without rewriting the historical audit |

## Interpretation checks

- Failure PR-AUC is explicitly described as prevalence-sensitive.
- Lower Brier score and log loss are explicitly described as better.
- Paired intervals are called paired cluster-bootstrap intervals only where the
  committed table records paired cluster draws.
- Permutation importance and interaction estimates are not described as causal.
- The future-information oracle is always labeled diagnostic and non-deployable.
- Retrospective lead time is never presented as a deployable feature.
- Transfer results motivate target-domain validation; they are not evidence of
  universal portability.
- Checkpoint-wise incremental intervals are pointwise. They were not adjusted as a
  family across five checkpoints and four metrics.

The precise post-hoc confounding odds ratios remain omitted because that stage-level
table is not part of the committed release. The qualitative, explicitly
retrospective conclusion remains. The verifier checks the size and SHA-256 digest
of every output listed in both committed completion manifests:

```bash
python -m src.reporting.verify_release
```
