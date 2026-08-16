# 08 — Visualization and Research Story

## 1. Narrative arc

The final project should answer, in order:

1. What does the dataset contain?
2. How were heterogeneous traces normalized without an LLM?
3. Which early behaviors differ between outcomes?
4. Which survive task/agent adjustment?
5. How much does telemetry add beyond the four coarse static covariates?
6. How early does the signal emerge?
7. Does the signal remain calibrated under model/scaffold shift?
8. What failures are structurally invisible?

## 2. Required figures

### Figure 1 — Study pipeline

`raw traces → canonical events → fixed prefixes → telemetry → grouped inference/models → calibrated/transfer evaluation`

### Figure 2 — Sample audit

Four-domain sample sizes plus sampled vs source outcome/language marginals.

This makes the resource-aware sampling scientifically transparent.

### Figure 3 — Behavioral effect forest plot

Adjusted odds ratios for pre-registered features at one main checkpoint (likely K=10), 95% CIs.

### Figure 4 — Signal emergence

X = K.  
Y = failure PR-AUC / Brier in separate figures.

Curves:

- coarse static covariates;
- telemetry only;
- combined logistic;
- HGB.

### Figure 5 — Incremental telemetry value

Δ failure PR-AUC and Δ Brier for M3 minus M1 with cluster-bootstrap CIs.

### Figure 6 — Calibration

Reliability diagrams at K=10 or K=20.

### Figure 7 — Low-FPR warning curve

Failure recall vs allowed FPR, highlighting 5% and 10%.

### Figure 8 — Transfer matrix

Train domain → test domain heatmap for Brier or failure PR-AUC degradation.

### Figure 9 — Ablation

Performance loss from removing each feature family.

### Figure 10 — Normalized trajectory timelines

One each:

- true positive;
- false positive;
- false negative;
- true negative.

Use action-family labels only; no hidden reasoning text is needed.

## 3. Tables

- Table 1 — source corpus and sample composition;
- Table 2 — feature families;
- Table 3 — confirmatory adjusted associations;
- Table 4 — primary model metrics by K;
- Table 5 — cross-domain transfer;
- Table 6 — ablations / robustness.

## 4. Plot standards

- matplotlib;
- vector export for final figures where feasible;
- uncertainty visible;
- consistent positive-class orientation;
- no misleading truncated axes;
- sample N/checkpoint in captions;
- effect sizes next to significance;
- no decorative chart types that obscure comparisons.

## 5. README restraint

The final public README should show only the strongest 2–4 findings, each traceable to saved artifacts.

Do not pre-write impressive numbers.
