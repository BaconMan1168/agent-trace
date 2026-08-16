# 12 — Free Hosted Compute Runbook (Kaggle Primary)

## 1. Goal

A user should be able to computationally replicate AgentTrace from the pinned
public dataset on hosted CPU without running full-data analysis on a laptop. This
is a fresh derivation, not a promise of byte-identical historical replay.

## 2. Primary environment

Use a **Kaggle Notebook with CPU**.

Do not enable GPU unless the platform does so automatically; the project must not rely on one.

Internet access must be enabled when fetching the public Hugging Face dataset.

## 3. Pin the frozen core

Download the tagged
[`notebooks/00_kaggle_run.ipynb`](https://raw.githubusercontent.com/BaconMan1168/agent-trace/v1.1.0/notebooks/00_kaggle_run.ipynb),
import that small file into Kaggle, select CPU, enable Internet, and run it in
order. Its first cell clones `v1.1.0` to `/kaggle/working/agent-trace`, creates a
detached frozen-core worktree at `/kaggle/working/agent-trace-core`, and asserts the
full core commit `2779fa22908bb82ab4f2319bfa874628da9bf2e9` before any study code
runs.

The frozen configuration pins the
[Open-SWE-Traces revision](https://huggingface.co/datasets/nvidia/Open-SWE-Traces/tree/ad4805a5aa7de70d99cab0bb8f99b15304c76de0),
sample seed `20260813`, and split seed `131313`.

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

After the frozen core completes, keep `/kaggle/working/agent-trace-core` unchanged
and continue from the `v1.1.0` release worktree with the
[protocol-completion runbook](16_protocol_completion_kaggle_runbook.md). Its
separate output root prevents the committed historical aggregate marker from
blocking a fresh replication.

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

## 10. Reproduction boundary and environment

- **Results inspection** uses only committed compact artifacts and does not rerun
  analysis.
- **Computational replication** uses the public dataset and the pinned code/seeds
  above, then writes a new set of outputs.
- **Byte-identical historical replay** is not guaranteed from a clean clone. The
  original raw/intermediate data, predictions, fitted models, and checkpoint ZIPs
  are not public.

`requirements.txt` is the supported replication environment. It is not an exact
lock of every historical stage: the Stage 7 completion marker records Python
3.12.13 and pandas 2.3.3, while the supported requirements pin pandas 2.2.2 and
use compatible ranges for other packages. Differences caused by current platform,
package-resolution, or upstream-data behavior must be reported rather than treated
as a byte-replay failure.
