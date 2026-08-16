# 14 — Setup and Execution Checklist

> **Historical execution checklist.** For the current public computational
> replication route and its limits, use
> [`12_kaggle_execution_runbook.md`](12_kaggle_execution_runbook.md) and
> [`21_study_scope_and_deviations.md`](21_study_scope_and_deviations.md).

## What is already prepared

- The dataset revision is pinned in `config/experiment.yaml`.
- The exact two configurations × two splits are recorded as four study domains.
- Raw data, generated artifacts, caches, environments, secrets, and private notes are ignored by Git.
- The parser, prefix builder, grouped split, statistical helpers, calibrated model runner, and report helpers are importable Python modules.
- `notebooks/00_kaggle_run.ipynb` orchestrates the hosted run; `01_results.ipynb` reads compact results.

No paid API key, Hugging Face token, GPU, or local full-data run is required.

## Local verification only

Use Python 3.12. Full ETL and analysis remain hosted.

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements.txt
.venv/bin/python -m pytest -q
.venv/bin/python -m src.features.build_prefix_features --dev-mode
.venv/bin/python -m src.models.tabular --smoke-test
```

The live metadata preflight requires Internet:

```bash
.venv/bin/python -m src.data.inspect_dataset \
  --sample 0 \
  --output artifacts/run_metadata/schema_audit.json
```

`--sample 0` verifies the pinned revision, configurations, splits, fields, and shard counts without reading trajectory rows. Row streaming should be run on Kaggle because opening the first large Parquet shard can be slow locally.

## User-owned Kaggle setup

1. Sign in to Kaggle and create a new notebook.
2. Select CPU; do not enable a GPU.
3. Enable Internet in notebook settings.
4. Put this repository in `/kaggle/working/agent-trace`:
   - if the GitHub repository is public, clone its HTTPS URL;
   - if it is private, upload/attach a repository snapshot rather than pasting a credential into a cell.
5. Upload/open `notebooks/00_kaggle_run.ipynb` and run cells in order.
6. Stop if the sampling audit reports `fail` for any domain.
7. Save a Kaggle notebook version after each major stage so working outputs persist.
8. Download `data/processed/final/` and `artifacts/` before ending the final session.

## Stage outputs

- Stage A: `artifacts/run_metadata/schema_audit.json`
- Stage B/C: `data/processed/{dev,final}/trajectory_index.parquet`, partitioned `events_long.parquet/`, sample audit CSVs, and run metadata
- Feature stage: `prefix_features.parquet`
- Analysis: `artifacts/analysis/`
- Models: frozen split mapping, CV results, calibrated estimators, thresholds, test predictions, and metrics in `artifacts/models/`
- Reporting: figures in `artifacts/final/figures/` and `artifacts/run_metadata/cost_audit.json`

## Hard gates

- Do not proceed to modeling if any sample prevalence deviation exceeds 5 percentage points without investigation.
- Do not change taxonomy, features, checkpoints, seeds, or primary metrics after outcome-conditioned inspection without logging the change as corrective/exploratory.
- Do not pass `--overwrite` to the model runner casually; the marker protects the one-time frozen test evaluation.
- Do not commit raw trajectories, compact event data, fitted models, or large notebook outputs.
