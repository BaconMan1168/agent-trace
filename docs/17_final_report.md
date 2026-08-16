# AgentTrace final report

**Daniel Guirao** · Independent research project · August 2026 · Portfolio version 1.1.0

## Abstract

AgentTrace asks whether inexpensive, model-agnostic structural telemetry can warn
about coding-agent failure before a run ends, beyond model family, scaffold,
language, and issue category. The study uses 20,000 labeled
Open-SWE-Traces trajectories across four model × scaffold domains and evaluates
fixed online prefixes at K = 3, 5, 10, 20, and 30 observable actions. All repeated
trajectories for an `instance_id` remain grouped during splitting and uncertainty
estimation.

Telemetry adds little beyond those four static covariates through K=10. Pointwise
evidence appears at K=20–30, although the exact emergence checkpoint is not
familywise-confirmed. At K=30, combined logistic reaches
ROC-AUC 0.629 and failure PR-AUC 0.705; a nonlinear HGB benchmark reaches 0.644
and 0.718. These are
moderate, not decisive, discrimination levels. Low-false-positive-rate recall
remains limited, and performance weakens under scaffold/domain transfer. The
result is therefore evidence for useful signal emergence—not a production-ready
automatic stopping rule.

## Introduction and research question

Final resolve rate hides how a coding agent arrived at its outcome. AgentTrace
tests whether observable process structure—exploration, repetition, editing,
verification, errors, recovery, action diversity, and output-volume dynamics—adds
predictive information without reading hidden reasoning or training a learned LLM
supervisor.

The research question is: **which model-agnostic behavioral telemetry signals
predict eventual coding-agent success early in a run, how much value do they add
beyond model family, scaffold, language, and issue category, and how well do those
signals generalize across agent domains?**

The defensible contribution is a controlled study of incremental predictive value,
calibration, low-FPR utility, and transportability. It is not a claim to introduce
early failure prediction itself. The positioning and closest prior work are
documented in [the literature review](10_literature_positioning.md) and
[bibliography](../CITATIONS.md). The
[study scope and deviation record](21_study_scope_and_deviations.md) reconciles the
planned and executed analyses.

## Dataset

The source is NVIDIA Open-SWE-Traces: 207,489 coding-agent trajectories spanning
OpenHands and SWE-agent with MiniMax-M2.5 and Qwen3.5-122B. AgentTrace uses a
deterministic 20,000-trajectory labeled sample, with 5,000 trajectories from each
model × scaffold domain. The frozen feature table contains 99,593 prefix rows.

The study represents benchmark-style agent runs rather than production sessions.
Its two model families and two scaffolds support controlled within-corpus and
held-out-domain comparisons, but they do not represent the full population of
coding agents.

![Sample audit](../artifacts/protocol_completion/07_aggregate/figures/sample_audit.svg)

## Methodology

### Leakage-safe prefixes and splits

Each trajectory is represented at fixed K prefixes: the first 3, 5, 10, 20, or 30
observable actions. K is an action count, never a fraction of the final run. A
prefix such as “the first 25%” can be computed only after the final trajectory
length is known; using it would leak future information and could make long
failures appear predictable for the wrong reason. Fixed K makes every deployable
feature depend only on information observable at that checkpoint.

All trajectories sharing an `instance_id` remain in the same train, validation,
or test partition. Repeated attempts at one task share repository context and task
difficulty, so row-level random splits could let task identity cross the evaluation
boundary and overstate generalization. Learned preprocessing and grouped
cross-validation are confined to training data.

Future actions, final trajectory length, and reference-patch properties are
excluded from deployable predictors. A deterministic repository fixture separately
tests that changing post-prefix events does not change its prefix features; this
control did not rerun frozen real-data extraction.

### Predictive models

The frozen core compares five models at every checkpoint, for 25 fitted models in
total:

| Model | Information used | Role |
|---|---|---|
| Prevalence | Constant score fitted on training data and calibrated on validation data | Non-discriminating reference |
| Static logistic | Model family, scaffold, language, and issue category | Coarse information available before behavior begins |
| Telemetry logistic | Online-safe prefix telemetry only | Behavioral signal without the four static covariates |
| Combined logistic | Static features plus telemetry | Primary test of incremental telemetry value |
| HGB | The same online-safe combined information | CPU-only nonlinear benchmark |

The three logistic models use regularized logistic regression. HGB is
`HistGradientBoostingClassifier`; it tests whether nonlinearities and interactions
improve prediction beyond the additive logistic specification. Neither model class
is treated as a causal model.

### Calibration and threshold selection

Models fit on training data. Sigmoid calibration is then fitted on disjoint
validation rows, and failure-warning thresholds targeting 5% and 10% FPR are also
selected using validation data only. Calibration choices and thresholds are frozen
before the test set is evaluated. Realized test FPR can therefore differ from the
nominal validation target, as it should in an honest held-out evaluation.

### Evaluation metrics

The study evaluates complementary properties rather than relying on one score:

- **ROC-AUC** measures ranking across thresholds.
- **Failure PR-AUC** emphasizes the failure class, but is prevalence-sensitive and
  must be interpreted with target failure prevalence and other metrics.
- **Brier score** and **log loss** measure probability quality; lower values are
  better.
- **Calibration intercept, slope, ECE, and reliability curves** assess agreement
  between predicted probabilities and observed outcomes.
- **Low-FPR recall** measures the fraction of failures caught at
  validation-selected alert thresholds near operational false-positive budgets.

Uncertainty is estimated with a paired task-cluster bootstrap. Each draw resamples
`instance_id` clusters rather than individual rows, preserving dependence among
attempts at the same task. Model differences use identical cluster draws, so the
reported paired intervals quantify the incremental change on the same held-out
tasks.

## Evaluation and robustness framework

The frozen experiment and seven protocol-completion stages form one research
workflow. Completion stages read the frozen core or perform only the pre-specified
extension fits defined by the [frozen-boundary addendum](15_protocol_completion_addendum.md);
they do not revise the 25 core models.

| Workflow component | What it does | Question it answers |
|---|---|---|
| **Frozen core** | Deterministic sample, event parsing, fixed-prefix feature construction, `instance_id`-grouped models, and 74,605 frozen predictions | Is there leakage-safe predictive signal beyond the four static covariates? |
| **Stage 1 — Evaluation** | Task-clustered confidence intervals, calibration, subgroups, low-FPR recall, retrospective lead time, and error cases | How uncertain, calibrated, heterogeneous, and operationally useful is the frozen result? |
| **Stage 2 — Transfer** | Held-out model, scaffold, and model × scaffold domain evaluation | Does the signal transport to a different agent setting? |
| **Stage 3 — Ablation** | Retrain after removing each feature family | Can the remaining features compensate for the removed family? |
| **Stage 4 — Controls** | Grouped-label permutation, arbitrary hash, a deterministic future-mutation fixture, and a deliberately non-deployable leakage oracle | Does the pipeline reject noise, test prefix-boundary implementation, and detect intentionally leaked signal? |
| **Stage 5 — Permutation importance** | Keep fitted HGB fixed and scramble feature families on held-out data | What does the trained model currently depend on? |
| **Stage 6 — Confirmation** | Interactions, confounding adjustment, nonlinearity, GEE, and multiplicity correction | Which pre-specified associations survive alternative specifications and correction? |
| **Stage 7 — Aggregation** | Package evidence into 10 compact tables, 7 figures, and audit metadata | Can the principal evidence be reviewed without raw or per-fit artifacts? |

**Ablation and permutation importance answer different questions.** Ablation
retrains without a feature family and tests whether the remaining features can
compensate. Permutation importance keeps the trained model fixed, scrambles a
feature family at test time, and measures the model's current dependence on that
information. Correlated families can therefore look replaceable under ablation but
important to a fitted model under permutation. Neither procedure establishes
causality.

## Results

### Telemetry adds little at K=3–10; pointwise evidence appears at K=20–30

At K=10, combined logistic improves over static logistic by 0.0091 ROC-AUC
(95% paired task-cluster bootstrap interval −0.0024 to 0.0197) and 0.0106 failure
PR-AUC (−0.0003 to 0.0217). Its Brier difference is −0.0011 (−0.0029 to
0.0009). Each interval still includes no improvement.

By K=20, the combined model improves ROC-AUC by 0.0263 (0.0098 to 0.0405),
failure PR-AUC by 0.0331 (0.0171 to 0.0463), and lowers Brier by 0.0038 (the
candidate-minus-reference interval is −0.0062 to −0.0011). At K=30, the ROC-AUC
and failure-PR-AUC improvements are 0.0302 and 0.0370, while Brier falls by
0.0049 (candidate-minus-reference interval −0.0073 to −0.0025). All three
intervals exclude zero. Lower Brier score and log loss are better throughout.

This timing is central to the result: telemetry adds little to the four static
covariates in the first few actions. Its pointwise paired intervals exclude zero
for several metrics at K=20 and K=30.
The intervals were not multiplicity-adjusted across five checkpoints and four
metrics, so the exact emergence checkpoint is descriptive rather than a
familywise-confirmed boundary.

![Incremental telemetry value](../artifacts/protocol_completion/07_aggregate/figures/incremental_value.svg)

### HGB provides a modest nonlinear advantage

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
0.013–0.024, with pointwise paired intervals above zero. Its broader ROC-AUC and
probability-score pointwise intervals exclude zero at K=20–30. These comparisons
were not multiplicity-adjusted across checkpoints and metrics, so they support a
modest exploratory nonlinear benefit, not a familywise claim or evidence that the
outcomes are highly predictable.

### Low-FPR recall remains limited

At the validation-selected K=30 HGB operating points, failure recall is 13.8% at
a 5.1% realized false-positive rate and 22.9% at a 9.3% realized false-positive
rate. Combined logistic catches 11.8% and 18.5% at its corresponding operating
points. Retrospectively, K=10 HGB alerts on failed runs have a median 80 remaining
actions at the 5% target and 77 at the 10% target, but retrospective lead time is
descriptive context, not a deployable feature, and does not rescue low alert
sensitivity.

The monitor identifies a small, higher-risk subset early; it does not catch most
failures at these false-positive budgets.

![Low-FPR warning performance](../artifacts/protocol_completion/07_aggregate/figures/low_fpr_K10.svg)

### Predictive information is distributed across feature families

At K=10, held-out grouped HGB permutation importance for failure PR-AUC is largest
for context exploration (mean deterioration 0.0123), output volume (0.0108), and
action diversity (0.0083). Repetition contributes a smaller 0.0033 deterioration;
the remaining families are close to zero at this checkpoint.

The complementary ablation test is more conservative. Removing output volume
produces the largest K=10 HGB failure-PR-AUC loss, only 0.0060; removing context
exploration loses 0.0037. No single family explains performance. These quantities
describe predictive dependence and compensation, not causal feature effects.

![Grouped permutation importance](../artifacts/protocol_completion/07_aggregate/figures/hgb_importance_K10.svg)

![Feature-family ablations](../artifacts/protocol_completion/07_aggregate/figures/ablation_K10.svg)

### Exploratory paired contrasts identify weak scaffold transfer

At K=10, held-out-model ROC-AUC ranges from 0.580 to 0.606 across the two model
directions. Held-out-scaffold ROC-AUC is lower: 0.547–0.576. Leave-one-domain-out
ROC-AUC ranges from 0.562 to 0.606 for combined logistic and 0.562 to 0.600 for
HGB. Failure PR-AUC varies more widely because target failure prevalence changes,
so it must not be compared across domains in isolation.

The frozen-prediction release supplement adds post-release 1,000-draw task-cluster
intervals and exploratory paired transfer-kind comparisons. At K=10,
scaffold-transfer ROC-AUC is 0.068
lower than held-out-model transfer for combined logistic (95% paired interval
−0.092 to −0.044) and 0.070 lower for HGB (−0.094 to −0.044). Relative to
leave-one-domain-out transfer, it is 0.038 lower for combined logistic
(−0.060 to −0.017) and 0.049 lower for HGB (−0.069 to −0.029).

These supplemental intervals are pointwise and were not adjusted across models,
metrics, or reference kinds. The held-out-model versus held-out-scaffold contrast
is the cleaner comparison; leave-one-domain-out uses more source domains and
training data than held-out-scaffold.

The asymmetry matters. A monitor trained in one scaffold/domain should not be
assumed portable to another merely because its features are model-agnostic.
Target-domain calibration and validation remain necessary.

![Transfer matrix](../artifacts/protocol_completion/07_aggregate/figures/transfer_K10.svg)

### Calibration and subgroup performance are heterogeneous

Overall K=10 ECE is 0.028 for combined logistic and 0.018 for HGB. Calibration
slopes are 0.876 and 0.867, respectively, indicating some over-dispersion relative
to the ideal slope of one. Aggregate probability quality is reasonable, but it is
not uniform evidence for every subgroup.

Across eligible K=10 language groups, HGB ROC-AUC ranges from 0.501 to 0.664 and
Brier score from 0.219 to 0.262. Across the four model × scaffold domains, HGB
ROC-AUC ranges from 0.567 to 0.619. These ranges reinforce the transfer result:
aggregate calibration can coexist with weak or variable subgroup discrimination.

![K=10 calibration](../artifacts/protocol_completion/07_aggregate/figures/calibration_all_K10.svg)

### Controls and confirmatory checks support a bounded interpretation

The grouped-label permutation and arbitrary-hash controls behave as intended:
their ROC-AUC values are 0.513 and 0.495. A deliberately non-deployable oracle
using final length and reference-patch properties reaches ROC-AUC 0.704 and
failure PR-AUC 0.772. This diagnostic contrast shows that the evaluation detects
stronger signal when future information is deliberately introduced. The
future-mutation fixture also passed: mutating two post-prefix rows did not change
features in a deterministic repository fixture. Frozen real-data feature
extraction was not rerun for this control.

The release supplement includes a post-release exploratory summary of seven frozen
K=10 adjusted coefficients, with Holm correction across the seven displayed rows.
This is not the original 35-coefficient core multiplicity family and does not fully
recover the planned confirmatory analysis. Within this displayed summary, H1 is
contradicted at this checkpoint: more context actions before the first edit are associated with
lower resolution odds (OR 0.895, 95% CI 0.859–0.934; adjusted p < 0.00001), which
may reflect residual task difficulty or struggle rather than a harmful effect of
context gathering. H2 is inconclusive for test count and test-after-edit. H3 is
supported for repeated bigrams (OR 0.935, 0.902–0.969; adjusted p=0.0014) but not
for repeated-file edit churn. H4 is inconclusive for error rate. H5 matches the
expected direction for edit-before-read, but the estimated odds ratio of 0.996
(0.994–0.998; adjusted p=0.00014) is practically tiny. These are observational
associations, not interventions.

Of five pre-specified behavior × model/scaffold interactions, only repeated-bigram
rate × model family survives Holm correction (adjusted p=0.0078; interaction odds
ratio 1.10, 95% CI 1.04–1.17). This is evidence of association heterogeneity, not
causality. The optional confirmatory GEE completed successfully.

A post-hoc confounding demonstration attenuates the standardized association for
context actions before first edit as task/agent controls and then final trajectory
length are added. The final-length specification is explicitly retrospective and
non-deployable; it is diagnostic evidence about confounding, not an online model.

## Discussion

Five interpretations organize the evidence. First, telemetry adds little at
K=3–10: early actions provide too little behavioral history for a clear gain over
the four coarse static covariates. Second, pointwise incremental evidence appears
at K=20–30; the precise emergence checkpoint remains descriptive rather than
familywise-confirmed.
Third, HGB's advantage over combined logistic is modest, suggesting some
useful nonlinearity without a high predictive ceiling. Fourth, limited recall near
5% and 10% FPR constrains operational use even where aggregate ranking and
calibration look reasonable. Fifth, held-out-scaffold performance is the clearest
observed generalization weakness, so model-agnostic features should not be mistaken
for a scaffold-invariant monitor.

Together, the ablations, permutation importance, controls, confirmation checks,
and transfer tests support a narrow conclusion: structural telemetry contains
distributed predictive information, the evaluation is sensitive to both noise and
deliberate leakage, and the observed associations are neither causal nor universally
portable. Prospective use would require target-scaffold validation, calibration
monitoring, and an explicit intervention cost model.

## Limitations

1. The corpus contains benchmark-style coding-agent trajectories, not
   human-in-the-loop production sessions.
2. Only two model families and two scaffolds are represented; the transfer results
   already show that this scope matters.
3. Labels and parser outputs inherit the limitations of the source dataset and
   deterministic event taxonomy.
4. Failure PR-AUC is prevalence-sensitive, complicating raw comparisons across
   target domains.
5. Observational feature associations, ablations, and permutation importance are
   not interventions and should not be described as causal effects.
6. Low-FPR recall is too limited to justify autonomous early termination without
   further validation and a carefully specified cost model.
7. Retrospective lead time describes how much trajectory remained after an alert;
   it is not a deployable feature or prospective utility estimate.
8. Assistant-content characters were not retained by the frozen ETL, and
   unknown-label covariates were not persisted; the audit records both limitations
   rather than reconstructing them after the core was frozen.
9. The static baseline is limited to model family, scaffold, language, and issue
   category; it is not a comprehensive task-difficulty model.
10. The grouped split was deterministic but not stratified, and the historical
    public release did not retain a split-balance table.
11. Within-task centered analysis and isotonic-calibration sensitivity were planned
    but not executed.
12. Bootstrap intervals are conditional on one frozen sample and group split and
    do not quantify alternative-seed sensitivity.

## Reproducibility and data availability

The 20,000 trajectories, 99,593 prefix rows, 25 core fitted models, 74,605 frozen
predictions, and core evaluation were frozen at commit `2779fa2`. All seven
protocol-completion stages ran on Kaggle CPU with no GPU, paid API, LLM inference,
or neural training. Each stage wrote an immutable completion marker and
downloadable checkpoint. Local verification of the seven downloaded archives is
author-attested because the ZIPs are not public; restored committed outputs can be
independently checked against their manifests.

The [claim audit](18_claim_audit.md) maps the principal numerical results in this
report to committed aggregate evidence. The committed
[aggregate completion marker](../artifacts/protocol_completion/07_aggregate/completion.json)
records 19 release outputs: 10 compact tables, 7 SVG figures, the protocol audit,
and project status. The immutable audit was generated before the final archive was
downloaded and before the notebook/report/Git-finalization phase, so it correctly
records 34 complete requirements and four then-pending manual/reporting gates. The
later download confirmation and reporting commits are external completion evidence;
the historical marker is not rewritten.

[`RELEASE_STATUS.json`](../RELEASE_STATUS.json) records completion of the later
notebook, report, and Git-finalization gates. The separate
[release supplement](../artifacts/release_supplement/) publishes an exploratory
K=10 hypothesis summary and pointwise transfer uncertainty derived locally on CPU
from frozen stage outputs, without refitting models or modifying historical Stage
7 artifacts. The frozen core and Stages 1–7 ran on Kaggle CPU; total paid compute
remained $0.

Raw trajectories, prefix tables, predictions, fitted objects, per-fit runs, and ZIP
checkpoints remain ignored and are not part of the public release. Only compact
release tables, figures, audit metadata, documentation, and the output-free
presentation notebook are committed. The source dataset remains available from its
original provider at the frozen revision below, subject to its own access and
licensing terms.

### Results-only inspection

Reviewers can install `requirements-results.txt` and open
[`notebooks/01_results.ipynb`](../notebooks/01_results.ipynb). The notebook reads
only the committed aggregate release, frozen-evidence supplement, and current
release-status overlay; it does not run ETL, fitting, bootstrap, permutation, or
new analysis, and its figures render without execution. Reviewers can verify all
22 committed research outputs with:

```bash
python -m src.reporting.verify_release
```

### Computational replication

Researchers should use Kaggle CPU with the
[pinned Open-SWE-Traces revision](https://huggingface.co/datasets/nvidia/Open-SWE-Traces/tree/ad4805a5aa7de70d99cab0bb8f99b15304c76de0),
sample seed `20260813`, and split seed `131313`. The
[core runbook](12_kaggle_execution_runbook.md),
[frozen-boundary addendum](15_protocol_completion_addendum.md), and
[one-cell-per-stage completion runbook](16_protocol_completion_kaggle_runbook.md)
define the immutable markers, execution order, download gates, and checksum
verification. A clean clone does not contain the historical raw data, frozen
intermediates, predictions, fitted objects, or checkpoint ZIPs, so byte-identical
historical replay from committed files alone is not claimed. Full fitting is
intentionally not part of the portfolio quickstart.

## Conclusion

Under the frozen configuration, cheap structural telemetry contains repeatable
information about eventual coding-agent failure, but the signal emerges gradually
and transfers imperfectly.
The strongest defensible claim is that pointwise evidence for moderate predictive
value beyond model family, scaffold, language, and issue category appears at
K=20–30; the exact emergence checkpoint is descriptive. The
strongest caution is equally important: low-FPR sensitivity and cross-scaffold
transportability remain limiting, so this monitor is not a universal stopping
policy.
