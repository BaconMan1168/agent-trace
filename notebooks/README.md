# Notebooks

Notebooks should orchestrate and visualize the implemented pipeline; research logic belongs in `src/` modules.

Runnable notebooks:

- `00_kaggle_run.ipynb` — end-to-end free-hosted execution wrapper;
- `01_results.ipynb` — polished analysis/figure walkthrough using saved compact artifacts.

Do not commit giant notebook outputs or raw trajectories.

Start with `00_kaggle_run.ipynb`. It contains explicit stop gates before the final sample and test-set evaluation. Use `01_results.ipynb` only after downloading or restoring the compact output artifacts.
