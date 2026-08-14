# 02 — Dataset, Sampling, and Ingestion Plan

## 1. Primary source

Use NVIDIA `Open-SWE-Traces` on Hugging Face.

The dataset card reports:

- 207,489 trajectories;
- 18.3 GB total;
- OpenHands and SWE-agent scaffolds;
- MiniMax-M2.5 and Qwen3.5-122B model families;
- nine programming languages;
- trajectory histories with system/user/assistant/tool roles;
- `resolved` ∈ {1, 0, -1};
- task category and reference/model patch metadata.

The four model × scaffold domains are physically separated into dataset configurations/shards, which makes domain-aware sampling straightforward.

## 2. Why sample instead of processing the full corpus

The research target is statistical validity, not maximum bytes processed.

The source dataset is larger than necessary for:

- clustered logistic inference;
- calibrated tabular prediction;
- cross-domain analysis;
- feature ablation.

A 20k sample is already larger than several closely related coding-agent trajectory studies and dramatically reduces free-notebook runtime/network exposure.

## 3. Primary sampling protocol

### Target

Collect **5,000 labeled trajectories from each of four domains**:

1. OpenHands × MiniMax-M2.5
2. OpenHands × Qwen3.5-122B
3. SWE-agent × MiniMax-M2.5
4. SWE-agent × Qwen3.5-122B

Total target = 20,000 labeled trajectories.

### Preserve prevalence

Do not sample based on `resolved` value other than excluding unknown labels from the final supervised cohort.

That means:
- no 50/50 balancing;
- no oversampling failures;
- natural labeled prevalence is retained within each domain.

### Streaming method

Use Hugging Face `datasets` with `streaming=True`.

For each domain:

1. instantiate the iterable split;
2. call `.shuffle(seed=DOMAIN_SEED, buffer_size=BUFFER_SIZE)` **before** `.take()`/manual stopping;
3. iterate until 5,000 rows with `resolved ∈ {0,1}` have been collected;
4. simultaneously count encountered `resolved == -1` rows;
5. immediately normalize each retained trajectory and discard unnecessary raw text from memory.

Recommended initial `BUFFER_SIZE = 512`; increase to 1,024 if memory permits.

Hugging Face documents that iterable shuffling is approximate: it samples from a finite buffer and also shuffles shard order. Therefore this is a **reproducible approximate streaming sample**, not a mathematically perfect simple random sample.

## 4. Sampling-bias audit

Because finite-buffer streaming shuffle is approximate, the final report must test sample representativeness.

Compare sampled marginals with published full-corpus marginals for each domain where available:

- outcome prevalence among known labels;
- language distribution;
- category distribution where source totals are available;
- unknown-label encounter rate.

Compute absolute percentage-point deviation.

Suggested flags:

- green: < 2 pp deviation;
- review: 2–5 pp;
- fail/revise: > 5 pp on a major stratum without explanation.

If representativeness is poor:

1. increase shuffle buffer if feasible;
2. use a second seed and pool samples;
3. or switch to shard-stratified sampling.

Do not inspect predictive results before resolving major sample bias.

## 5. Shard-stratified fallback

If approximate shuffle produces poor marginals, sample a fixed number of rows from each source Parquet shard rather than reading all shards in full.

Because each domain contains many shards, selecting from every shard avoids over-representing early storage order.

Document exact shard counts and per-shard sample allocation in the manifest.

## 6. Development mode

For parser development:

- 50–125 trajectories per domain;
- 200–500 total;
- fixed different seed from final sample.

Never tune parser taxonomy using outcome labels.

## 7. Expected fields

Top-level source fields include:

- `instance_id`
- `repo`
- `license`
- `language`
- `trajectory_id`
- `trajectory`
- `tools`
- `resolved`
- `metadata.category`
- `metadata.reference_patch.*`
- `metadata.model_patch.*`

Always inspect the live schema because source datasets can be revised.

## 8. Canonical normalized tables

### `trajectory_index.parquet`

One row per sampled trajectory:

- trajectory_id
- instance_id
- repo
- language
- category
- model_family
- scaffold
- domain
- resolved
- parse_ok
- parse_confidence
- n_events_total — post-hoc descriptive only
- sample_seed
- dataset_revision

Reference-patch complexity fields may be included as clearly marked oracle controls.

### `events_long.parquet`

One row per observable normalized event:

- trajectory_id
- event_idx
- action_family
- raw_tool_family
- result_status
- output_chars
- args_chars
- file identifiers/hashes
- is_read/search/edit/test/build/lint/git/error
- parser_rule_id
- parser_warning

Do not persist full chain-of-thought text in the processed analytical store.

### `prefix_features.parquet`

One row per trajectory × checkpoint:

- trajectory/task/domain identifiers;
- checkpoint K;
- engineered telemetry;
- static covariates;
- outcome;
- active_at_K.

## 9. Missingness taxonomy

Distinguish:

1. structural missingness by scaffold;
2. missing content;
3. parser uncertainty;
4. unknown outcome (`-1`).

Do not silently coerce all missingness into zero.

## 10. Data-quality assertions

Required:

- `trajectory_id` unique;
- outcome values valid;
- event indices strictly increasing;
- no duplicate `(trajectory_id,event_idx)`;
- no prefix feature uses events after K;
- no model-patch field enters online feature matrix;
- parser coverage by domain reported;
- all rows sharing `instance_id` receive one split only;
- sample marginals audit produced.

## 11. Free-compute memory behavior

Process one trajectory at a time where possible.

Preferred pattern:

`stream row → normalize events → update prefix accumulators → write compact row(s) → release raw trajectory`

Avoid constructing a Pandas DataFrame of raw nested trajectories.

This is where the project can demonstrate serious data engineering rather than simply calling `pd.read_json` on a giant file.
