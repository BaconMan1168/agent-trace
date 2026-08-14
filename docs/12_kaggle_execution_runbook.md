# 12 — Free Hosted Compute Runbook (Kaggle Primary)

## 1. Goal

A user should be able to execute the complete AgentTrace study from a browser without running full-data analysis on their laptop.

## 2. Primary environment

Use a **Kaggle Notebook with CPU**.

Do not enable GPU unless the platform does so automatically; the project must not rely on one.

Internet access must be enabled when fetching the public Hugging Face dataset.

## 3. Repository workflow

Recommended:

1. create the GitHub repository from this scaffold;
2. implement code via coding agent / Git workflow;
3. in Kaggle, clone or upload the repository;
4. install `requirements.txt`;
5. run development/smoke tests;
6. run each pipeline stage and persist compact outputs.

## 4. Staged execution

### Stage A — environment + schema audit

Expected to be small.

Outputs:

- package/version manifest;
- dataset revision/config manifest;
- 20-row schema preview with large text truncated;
- source domain/shard counts.

### Stage B — development parser sample

200–500 trajectories.

Outputs:

- parser fixtures;
- coverage report;
- unknown action examples.

### Stage C — final streamed sample + feature extraction

Process domain by domain.

For each sampled trajectory:

1. validate label;
2. normalize observable actions;
3. generate compact event/prefix features;
4. append to local/working Parquet artifact;
5. discard raw trace.

Checkpoint after each domain.

### Stage D — split + descriptive/inferential analysis

Operates only on compact feature tables.

### Stage E — sklearn models

CPU only.

### Stage F — robustness/plots

Operate from saved predictions/results rather than retraining unnecessarily.

## 5. Persistence strategy

Free notebook sessions can disconnect.

Persist after every major stage to one of:

- Kaggle working output for download;
- a compact artifact committed/uploaded manually if appropriate;
- a versioned notebook output dataset if the user chooses.

Never rely on a single long in-memory run.

## 6. Resource-adaptive rules

If memory pressure occurs:

1. reduce shuffle buffer from 1,024 → 512 → 256;
2. process one domain at a time;
3. write Parquet in chunks;
4. avoid retaining raw messages;
5. use categorical dtypes where sensible.

If runtime pressure occurs:

1. keep the 20k target if possible;
2. reduce bootstrap replicates for exploratory analyses first;
3. skip optional GEE;
4. reduce HGB tuning grid;
5. only then reduce final cohort, never below 12k without documenting the limitation.

Do not move to paid/local compute.

## 7. Approximate streaming shuffle caveat

Hugging Face streaming shuffling uses a finite buffer and shuffled shard order, not a perfect global permutation unless the entire dataset fits the buffer.

Therefore:

- use fixed seeds;
- audit sample marginals;
- report the method transparently;
- use shard-stratified fallback if needed.

## 8. Expected expensive step

Trace parsing/feature extraction is likely more expensive than fitting logistic regression or HGB once the compact feature table exists.

Optimize ETL before model tuning.

## 9. End-of-run download checklist

Download/save:

- sample manifest;
- feature table;
- split mapping;
- predictions;
- result CSVs;
- figures;
- run metadata;
- cost audit.

These are sufficient to reproduce reporting without rerunning raw ETL.
