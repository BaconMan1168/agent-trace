# AgentTrace final report

## Abstract

AgentTrace asks whether inexpensive, model-agnostic structural telemetry can warn
about coding-agent failure before a run ends, beyond what is already known about
the task, model family, and agent scaffold. The study uses 20,000 labeled
Open-SWE-Traces trajectories across four model × scaffold domains and evaluates
fixed online prefixes at K = 3, 5, 10, 20, and 30 observable actions. All repeated
trajectories for an `instance_id` remain grouped during splitting and uncertainty
estimation.

Telemetry adds little beyond static priors through K=10, but its incremental value
becomes clear by K=20–30. At K=30, combined logistic reaches ROC-AUC 0.629 and
failure PR-AUC 0.705; a nonlinear HGB benchmark reaches 0.644 and 0.718. These are
moderate, not decisive, discrimination levels. Low-false-positive-rate recall
remains limited, and performance weakens under scaffold/domain transfer. The
result is therefore evidence for useful signal emergence—not a production-ready
automatic stopping rule.

## 1. Research question and contribution

Final resolve rate hides how a coding agent arrived at its outcome. AgentTrace
tests whether observable process structure—exploration, repetition, editing,
verification, errors, recovery, action diversity, and output-volume dynamics—adds
predictive information without reading hidden reasoning or training a learned LLM
supervisor.

The defensible contribution is a controlled study of incremental value,
calibration, low-FPR utility, and transportability. It is not a claim to introduce
early failure prediction itself. The positioning and closest prior work are
documented in [the literature review](10_literature_positioning.md) and
[bibliography](../CITATIONS.md).

## 2. Data and frozen design

The source is NVIDIA Open-SWE-Traces: 207,489 coding-agent trajectories spanning
OpenHands and SWE-agent with MiniMax-M2.5 and Qwen3.5-122B. AgentTrace uses a
deterministic 20,000-trajectory labeled sample, with 5,000 trajectories from each
model × scaffold domain. The frozen feature table contains 99,593 prefix rows.

The design fixes several leakage controls before test evaluation:

- K is an action count, never a fraction of final trajectory length;
- trajectories sharing an `instance_id` remain in one partition;
- calibration and alert thresholds use validation data only;
- future actions, final length, and reference-patch properties are excluded from
  deployable predictors;
- bootstrap draws resample `instance_id` clusters and are paired for model
  differences;
- failure PR-AUC is interpreted together with prevalence, ROC-AUC, Brier score,
  and log loss.

The 20,000 trajectories, 25 core fitted models, and core evaluation were frozen
at commit `2779fa2`. Protocol-completion stages read those artifacts but did not
modify or refit the core models.

The [claim audit](18_claim_audit.md) maps each numerical result below to its
committed aggregate table and records the direction used for lower-is-better
metrics.

![Sample audit](../artifacts/protocol_completion/07_aggregate/figures/sample_audit.svg)

## 3. Predictive signal emerges after enough behavior accumulates

At K=10, combined logistic improves over static logistic by 0.0091 ROC-AUC
(95% paired cluster-bootstrap interval −0.0024 to 0.0197) and 0.0106 failure
PR-AUC (−0.0003 to 0.0217). Its Brier difference is −0.0011 (−0.0029 to
0.0009). Each interval still includes no improvement.

By K=20, the combined model improves ROC-AUC by 0.0263 (0.0098 to 0.0405),
failure PR-AUC by 0.0331 (0.0171 to 0.0463), and lowers Brier by 0.0038 (the
candidate-minus-reference interval is −0.0062 to −0.0011). At K=30, the ROC-AUC
and failure-PR-AUC improvements are 0.0302 and 0.0370, while Brier falls by
0.0049 (candidate-minus-reference interval −0.0073 to −0.0025). All three
intervals exclude zero. Lower Brier score and log loss are better throughout.

This timing is substantively important: telemetry is not a strong replacement
for static priors in the first few actions. Its incremental value becomes
reproducible only once a meaningful behavioral history exists.

![Incremental telemetry value](../artifacts/protocol_completion/07_aggregate/figures/incremental_value.svg)

## 4. Nonlinearity helps, but the ceiling remains moderate

The held-out K=10 results are (lower Brier and ECE are better):

| Model | ROC-AUC | Failure PR-AUC | Brier | ECE |
|---|---:|---:|---:|---:|
| Static logistic | 0.596 | 0.667 | 0.236 | 0.031 |
| Combined logistic | 0.605 | 0.677 | 0.235 | 0.028 |
| HGB | 0.612 | 0.694 | 0.233 | 0.018 |

At K=30, combined logistic reaches ROC-AUC 0.629 and failure PR-AUC 0.705;
HGB reaches 0.644 and 0.718. For HGB, the cluster-bootstrap intervals are
0.619–0.667 for ROC-AUC and 0.687–0.749 for failure PR-AUC.

HGB improves failure PR-AUC over combined logistic at all five checkpoints by
0.013–0.024, with paired intervals above zero. Its broader ROC-AUC and
probability-score advantage becomes clear at K=20–30. This supports a modest
nonlinear benefit, not a claim that the outcomes are highly predictable.

## 5. Operational warning performance is limited

At the validation-selected K=30 HGB operating points, failure recall is 13.8% at
a 5.1% realized false-positive rate and 22.9% at a 9.3% realized false-positive
rate. Combined logistic catches 11.8% and 18.5% at its corresponding operating
points. Retrospectively, K=10 HGB alerts on failed runs have a median 80 remaining
actions at the 5% target and 77 at the 10% target, but retrospective lead time does
not rescue low alert sensitivity.

The practical interpretation is narrow: the monitor could identify a small,
higher-risk subset early, but it should not be presented as catching most failures
without unacceptable false alarms.

![Low-FPR warning performance](../artifacts/protocol_completion/07_aggregate/figures/low_fpr_K10.svg)

## 6. Behavioral information is distributed

At K=10, held-out grouped HGB permutation importance for failure PR-AUC is largest
for context exploration (mean deterioration 0.0123), output volume (0.0108), and
action diversity (0.0083). Repetition contributes a smaller 0.0033 deterioration;
the remaining families are close to zero at this checkpoint.

The complementary ablation test is even more conservative. Removing output volume
produces the largest K=10 HGB failure-PR-AUC loss, only 0.0060; removing context
exploration loses 0.0037. No single family explains performance. These quantities
describe predictive dependence and are not causal feature effects.

![Grouped permutation importance](../artifacts/protocol_completion/07_aggregate/figures/hgb_importance_K10.svg)

![Feature-family ablations](../artifacts/protocol_completion/07_aggregate/figures/ablation_K10.svg)

## 7. Transportability is the central weakness

At K=10, held-out-model ROC-AUC ranges from 0.580 to 0.606 across the two model
directions. Held-out-scaffold ROC-AUC is lower: 0.547–0.576. Leave-one-domain-out
ROC-AUC ranges from 0.562 to 0.606 for combined logistic and 0.562 to 0.600 for
HGB. Failure PR-AUC varies more widely because target failure prevalence changes,
so it must not be compared across domains in isolation.

The asymmetry matters. A monitor trained in one scaffold/domain should not be
assumed portable to another merely because its features are model-agnostic.
Target-domain calibration and validation remain necessary.

![Transfer matrix](../artifacts/protocol_completion/07_aggregate/figures/transfer_K10.svg)

## 8. Calibration and subgroup heterogeneity

Overall K=10 ECE is 0.028 for combined logistic and 0.018 for HGB. Calibration
slopes are 0.876 and 0.867, respectively, indicating some over-dispersion relative
to the ideal slope of one. Aggregate probability quality is reasonable, but it is
not uniform evidence for every subgroup.

Across eligible K=10 language groups, HGB ROC-AUC ranges from 0.501 to 0.664 and
Brier score from 0.219 to 0.262. Across the four model × scaffold domains, HGB
ROC-AUC ranges from 0.567 to 0.619. These ranges reinforce the transfer result:
aggregate calibration can coexist with weak or variable subgroup discrimination.

![K=10 calibration](../artifacts/protocol_completion/07_aggregate/figures/calibration_all_K10.svg)

## 9. Controls and confirmatory checks

The grouped-label permutation and arbitrary-hash controls behave as intended:
their ROC-AUC values are 0.513 and 0.495. A deliberately non-deployable oracle
using final length and reference-patch properties reaches ROC-AUC 0.704 and
failure PR-AUC 0.772. This contrast shows that the evaluation detects stronger
signal when future/diagnostic information is deliberately introduced. The
future-mutation invariant also passed, confirming that changing post-prefix events
does not alter frozen prefix features.

Of five pre-specified behavior × model/scaffold interactions, only repeated-bigram
rate × model family survives Holm correction (adjusted p=0.0078; interaction odds
ratio 1.10, 95% CI 1.04–1.17). This is evidence of association heterogeneity, not
causality. The optional confirmatory GEE completed successfully.

A post-hoc confounding demonstration attenuates the standardized association for
context actions before first edit as task/agent controls and then final trajectory
length are added. The final-length specification is explicitly retrospective and
non-deployable; it is diagnostic evidence about confounding, not an online model.

## 10. Limitations

1. The corpus contains benchmark-style coding-agent trajectories, not
   human-in-the-loop production sessions.
2. Only two model families and two scaffolds are represented; the transfer results
   already show that this scope matters.
3. Labels and parser outputs inherit the limitations of the source dataset and
   deterministic event taxonomy.
4. Failure PR-AUC is prevalence-sensitive, complicating raw comparisons across
   target domains.
5. Observational feature associations are not interventions and should not be
   described as causes of success or failure.
6. Low-FPR recall is too limited to justify autonomous early termination without
   further validation and a carefully specified cost model.
7. Assistant-content characters were not retained by the frozen ETL, and
   unknown-label covariates were not persisted; the audit records both limitations
   rather than reconstructing them after the core was frozen.

## 11. Reproducibility and protocol status

All seven protocol-completion stages ran on Kaggle CPU with no GPU, paid API, LLM
inference, or neural training. Each stage wrote an immutable completion marker and
downloadable checkpoint. The seven downloaded archives were verified locally
against their recorded byte sizes and SHA-256 digests before restoration.

The committed [aggregate completion marker](../artifacts/protocol_completion/07_aggregate/completion.json)
records 19 release outputs: 10 compact tables, 7 SVG figures, the protocol audit,
and project status. The immutable audit was generated before the final archive was
downloaded and before this notebook/report/Git-finalization phase, so it correctly
records 34 complete requirements and four then-pending manual/reporting gates. The
later download confirmation and reporting commits are external completion evidence;
the historical marker is not rewritten.

Raw trajectories, prefix tables, predictions, fitted objects, per-fit runs, and ZIP
checkpoints remain ignored. Only compact release tables, figures, audit metadata,
documentation, and the output-free presentation notebook are committed.

### Results-only inspection

Reviewers can install `requirements-results.txt` and open
[`notebooks/01_results.ipynb`](../notebooks/01_results.ipynb). The notebook reads
only the committed `07_aggregate` tables and figures; it does not run ETL, fitting,
bootstrap, permutation, or new analysis, and its figures render without execution.

### Full experimental reproduction

Researchers should use Kaggle CPU with dataset revision
`ad4805a5aa7de70d99cab0bb8f99b15304c76de0`, sample seed `20260813`, and split
seed `131313`. The [core runbook](12_kaggle_execution_runbook.md),
[frozen-boundary addendum](15_protocol_completion_addendum.md), and
[one-cell-per-stage completion runbook](16_protocol_completion_kaggle_runbook.md)
define the immutable markers, execution order, download gates, and checksum
verification. Full fitting is intentionally not part of the portfolio quickstart.

## 12. Conclusion

Cheap structural telemetry contains reproducible information about eventual
coding-agent failure, but the signal emerges gradually and transfers imperfectly.
The strongest defensible claim is that behavior adds moderate predictive value
beyond static task/agent priors by K=20–30. The strongest caution is equally
important: low-FPR recall and scaffold/domain shift prevent treating this monitor
as a universal stopping policy.
