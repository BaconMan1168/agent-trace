# Notebooks

Notebooks should orchestrate and visualize the implemented pipeline; research logic belongs in `src/` modules.

Runnable notebooks:

- `00_kaggle_run.ipynb` — frozen-core computational-replication wrapper;
- `01_results.ipynb` — results-only walkthrough using committed compact evidence.

Do not commit giant notebook outputs or raw trajectories.

For a fresh public replication, import the `v1.1.0` version of
`00_kaggle_run.ipynb` into Kaggle. Its first cell creates and verifies the release
and frozen-core worktrees; later cells contain explicit stop gates before the final
sample and test-set evaluation. The current committed `01_results.ipynb` can be
opened directly from a clean clone; it performs no fitting or new analysis.
