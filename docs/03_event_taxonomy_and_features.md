# 03 — Event Taxonomy and Feature Specification

## 1. Design principle

AgentTrace studies **structural process telemetry**, not hidden reasoning semantics.

Features should be:

- observable online;
- deterministic;
- cheap;
- interpretable;
- portable across OpenHands and SWE-agent;
- reproducible without an LLM classifier.

## 2. Canonical action families

Minimum taxonomy:

1. `SEARCH`
2. `READ_FILE`
3. `LIST_NAVIGATE`
4. `EDIT_FILE`
5. `CREATE_FILE`
6. `DELETE_FILE`
7. `RUN_TEST`
8. `RUN_BUILD`
9. `RUN_LINT_TYPECHECK`
10. `RUN_GENERIC_COMMAND`
11. `GIT_STATUS_DIFF`
12. `PACKAGE_DEPENDENCY`
13. `SUBMIT_FINISH`
14. `OTHER`

TraceProbe demonstrates that deterministic normalized action taxonomies are useful for comparing heterogeneous coding-agent traces; AgentTrace adopts that general principle but freezes its own mapping rules for this dataset.

## 3. Result-status taxonomy

Where tool observations permit deterministic classification:

- `SUCCESS`
- `FAILURE`
- `TIMEOUT`
- `NOT_FOUND`
- `PARSE_ERROR`
- `UNKNOWN`

Outcome `resolved` must never influence this classification.

## 4. Coarse workflow phases

Map action families into:

- `EXPLORE` — search/read/list;
- `IMPLEMENT` — edit/create/delete/package;
- `VERIFY` — test/build/lint/git diff/status;
- `OTHER`.

These phases support transition and workflow-order features.

## 5. Prefix checkpoints

Primary K values: 3, 5, 10, 20, 30.

For K:

- use only events `1...K`;
- include only runs that reach K in checkpoint-specific risk-set performance;
- report number remaining active.

## 6. Feature families

### A. Action diversity

- `n_actions`
- `n_unique_action_families`
- `action_entropy`
- `normalized_action_entropy`
- `dominant_action_share`
- `action_switch_rate`

Entropy:

`H = - Σ p_j log(p_j)`

### B. Repetition / loops

- `same_action_repeat_rate`
- `repeated_bigram_rate`
- `repeated_trigram_rate`
- `max_same_action_run`
- `repeat_read_same_file_rate`
- `repeat_edit_same_file_rate`
- `repeated_failed_command_count`
- `edit_read_edit_cycle_count`

### C. Exploration / evidence gathering

- `read_count`
- `search_count`
- `list_count`
- `unique_files_read`
- `context_actions_before_first_edit`
- `first_edit_step`
- `no_edit_by_k`
- `exploration_share`
- `read_to_edit_ratio`
- `search_to_edit_ratio`
- `edit_before_any_read`

### D. Editing / churn

- `edit_count`
- `unique_files_edited`
- `reedit_count`
- `reedit_share`
- `edits_per_file`
- `edit_burstiness`
- `read_after_edit_count`
- `diff_check_after_edit`

Do not use final `metadata.model_patch` size for early prediction.

### E. Verification

- `test_count`
- `build_count`
- `lint_typecheck_count`
- `verification_count`
- `verification_share`
- `tested_by_k`
- `test_before_first_edit`
- `test_after_edit`
- `steps_first_edit_to_first_test`
- `test_failure_count`
- `test_failure_rate`
- `verification_after_last_edit`

### F. Tool/command errors and recovery

- `error_count`
- `error_rate`
- `timeout_count`
- `not_found_count`
- `max_consecutive_errors`
- `recovery_after_error_rate`
- `same_command_after_failure_rate`

Define recovery mechanically; do not infer “good reasoning.”

### G. Output-volume telemetry

Unless exact tokenizer counts are available without model calls, call these **character/output-volume features**, not token counts.

- `assistant_chars_total`
- `tool_output_chars_total`
- `mean_tool_output_chars`
- `sd_tool_output_chars`
- `max_tool_output_chars`
- `output_volume_slope`
- `output_volume_acceleration`
- `last_first_output_ratio`

Slope is a vectorized OLS slope over event index and observed output characters.

### H. File breadth/concentration

- `unique_files_touched`
- `file_touch_entropy`
- `top_file_touch_share`
- `file_switch_rate`
- `read_edit_file_overlap`
- `extension_diversity`

### I. Workflow ordering

- `first_action_family`
- `first_phase`
- `edit_before_any_read`
- `test_before_any_edit`
- `search_read_edit_pattern`
- `read_edit_test_pattern`
- `edit_test_edit_pattern`
- `phase_transition_count`
- `verify_to_implement_transition_rate`

## 7. Coarse static covariates

Deployment-available static predictors:

- model family;
- scaffold;
- language;
- issue category;
- initial issue text length if available without future information.

Repository identity should be sensitivity-only because it can encourage memorization and weak external validity.

## 8. Oracle controls

Reference patch complexity may be used only for offline inferential sensitivity:

- reference modified files;
- reference modified lines.

These are not available to a real monitor before solving the task.

## 9. Forbidden predictors

Never use:

- `resolved` as input;
- model-generated final patch metadata;
- final trajectory length;
- remaining steps;
- any future event;
- final answer/termination content after K;
- any feature divided by eventual trajectory length;
- outcome-conditioned labels/taxonomy.

## 10. Feature transformations

For heavy-tailed counts:

- use `log1p` versions where justified;
- standardize for coefficient comparability;
- fit transformations on training folds only when they require learned statistics.

Ratios:

- include denominator-zero indicator;
- do not invent extreme sentinel values.

## 11. Machine-readable registry

Every feature in `config/features.yaml` must include:

- name;
- family;
- source fields;
- online-safe flag;
- deployable flag;
- confirmatory/exploratory status;
- missingness rule;
- transform.

Model scripts must select columns from the registry, not duplicated hard-coded lists.
