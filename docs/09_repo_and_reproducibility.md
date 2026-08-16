# 09 — Repository and Reproducibility Specification

> **Historical design record.** For the executed study's public evidence and
> reproduction boundary, see
> [`21_study_scope_and_deviations.md`](21_study_scope_and_deviations.md) and the
> current [release status](../RELEASE_STATUS.json).

## 1. Final implementation structure

```text
AgentTrace/
├── README.md
├── CITATIONS.md
├── pyproject.toml
├── requirements.txt
├── config/
├── docs/
├── src/
│   ├── data/
│   │   ├── inspect_dataset.py
│   │   ├── sample_stream.py
│   │   ├── event_taxonomy.py
│   │   └── parse_trace.py
│   ├── features/
│   │   └── build_prefix_features.py
│   ├── analysis/
│   │   ├── descriptives.py
│   │   ├── inference.py
│   │   ├── bootstrap.py
│   │   └── permutation.py
│   ├── models/
│   │   ├── baselines.py
│   │   └── tabular.py
│   ├── evaluation/
│   │   ├── metrics.py
│   │   ├── calibration.py
│   │   └── transfer.py
│   └── reporting/
│       └── figures.py
├── tests/
├── notebooks/
├── data/              # ignored except placeholder
└── artifacts/         # generated outputs mostly ignored
```

## 2. Dependencies

Core:

- pandas
- numpy
- scipy
- statsmodels
- scikit-learn
- pyarrow
- datasets
- huggingface_hub
- matplotlib
- pyyaml
- pytest
- tqdm
- joblib

No torch/transformers/LLM SDK is required.

## 3. Config-driven execution

`config/experiment.yaml` controls:

- dataset/revision;
- domain sample target;
- shuffle buffer;
- seeds;
- checkpoints;
- grouped split;
- CV folds;
- bootstrap counts;
- model list;
- calibration/threshold policy;
- resource limits.

`config/features.yaml` controls the feature registry and forbidden patterns.

## 4. Run metadata

Every stage writes:

- git commit if available;
- dataset revision;
- config hash;
- package versions;
- Python version;
- sample seed;
- split seed;
- timestamp;
- hosted environment marker;
- elapsed wall-clock time.

## 5. Unit tests

### Event parser

Hand-verified fixtures from all four domains.

### Feature arithmetic

Toy traces with manually computed:

- entropy;
- repetition;
- slopes;
- first-edit timing;
- test-after-edit;
- error recovery.

### Leakage

Future-event mutation invariant.

### Splits

No `instance_id` across partitions.

### Determinism

Fixed config/seed produces identical sample IDs given the same dataset revision and streaming/shard behavior.

## 6. Sampling audit artifacts

Save:

- `sample_manifest.parquet`;
- `sample_marginals.csv`;
- `source_vs_sample.csv`;
- dataset revision;
- encountered unknown-label counts.

## 7. Notebook policy

Notebooks orchestrate and display results; production logic lives in importable modules.

This makes the repository look like research software rather than one giant notebook.

## 8. Data policy

Do not commit:

- raw trajectories;
- processed event Parquet files;
- Hugging Face cache;
- huge prediction files;
- notebook cache/output dumps.

Commit small final tables/figures where useful.

## 9. Private implementation scaffolding

`.private/` is ignored and may contain:

- coding-agent instructions;
- local prompts;
- scratch decisions;
- implementation checklists.

Public methods must remain inspectable from committed code/configuration. Results
inspection and fresh computational replication are public; byte-identical
historical replay is not claimed because core artifacts and checkpoints are not
committed.

## 10. Smoke tests

Before full hosted execution:

```bash
pytest -q
python -m src.data.inspect_dataset --sample 20
python -m src.data.sample_stream --dev-mode
python -m src.features.build_prefix_features --dev-mode
python -m src.models.tabular --smoke-test
```

Tiny smoke tests may run locally if desired, but the user is not required to do so; they can also run in Kaggle.
