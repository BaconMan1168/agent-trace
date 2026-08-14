# 00 — Compute and Cost Contract

## Purpose

This document is a hard project constraint, not a preference.

The final AgentTrace experiment must be executable for **$0** without training or running models on the user's local hardware.

## Core contract

### Required

- Primary execution environment: **Kaggle free CPU notebook**.
- Fallback: **Google Colab free CPU** if Kaggle is temporarily unavailable.
- Dataset access: public Hugging Face streaming / Parquet.
- Models: CPU-friendly statistical and tabular machine-learning models only.
- Local computer: editing, Git operations, browser access, and optionally tiny unit tests only.

### Forbidden

- paid API keys;
- OpenAI/Anthropic/Gemini or other inference charges;
- paid GPU/TPU instances;
- local LLM execution;
- local full-data ETL;
- local bootstrap/model fitting;
- neural-network training;
- generating fresh coding-agent trajectories;
- purchasing cloud storage or compute.

The research design must be simplified if a free hosted session cannot complete it.

## Why the study does not need a GPU

The core feature matrix is tabular and modest after trace normalization. The final models are:

- logistic regression;
- HistGradientBoostingClassifier;
- statistical GLMs.

These are ordinary CPU workloads. GPU access would not materially strengthen the research question.

## Resource-aware sample target

The source corpus contains 207,489 trajectories / 18.3 GB. Processing every trajectory is unnecessary for a strong empirical study.

### Primary target

- **20,000 labeled trajectories total**
- target 5,000 per model × scaffold domain
- preserve natural labeled success/failure prevalence
- do not outcome-balance the sample

### Minimum acceptable final cohort

- **12,000 labeled trajectories total**
- at least 2,500 per domain

Dropping below 20,000 is allowed only if a free hosted runtime materially prevents the target. The reason must be recorded before outcome-conditioned modeling.

### Development sample

- 200–500 trajectories total for parser/unit-test development.

## Compute budget safeguards

Default settings are chosen to avoid runaway compute:

- 3-fold grouped CV, not 5/10-fold;
- small hyperparameter grids;
- 1,000 cluster bootstrap replicates for final predictive metric CIs;
- 500 bootstrap replicates for selected inferential sensitivity estimates;
- no exhaustive feature search;
- no SHAP dependency;
- no neural models;
- no Optuna/Bayesian tuning;
- no full-corpus text embeddings.

## Hosted-runtime checkpointing

Every expensive stage must write a compact intermediate artifact:

1. sampled trajectory IDs / metadata;
2. normalized event rows;
3. prefix feature tables;
4. frozen grouped splits;
5. model predictions;
6. result tables.

A disconnected free notebook session should require rerunning only the interrupted stage.

## Cost audit

At final release, `artifacts/run_metadata/cost_audit.json` should record:

```json
{
  "paid_api_calls": 0,
  "paid_compute_usd": 0,
  "gpu_required": false,
  "local_full_data_compute_required": false,
  "llm_inference_required": false
}
```

If any field would contradict this contract, the core experiment is not complete.

## Important caveat

Free notebook quotas are controlled by the platform and can change. AgentTrace should claim **“designed to reproduce on free hosted CPU with no paid services”**, not promise that a third-party platform will forever provide identical quotas.
