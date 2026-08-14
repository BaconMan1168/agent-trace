# Research and Technical References

This file is the source-of-truth bibliography for project framing and methodological claims. Before changing novelty language, re-check the current literature.

## Dataset

**[R1] Ahmad, W. U., Ludwig, N., Majumdar, S., & Ginsburg, B. (2026). _Open-SWE-Traces: Advancing Dual-Mode Multilingual Distillation for Software Engineering Agents_. arXiv:2606.16038.**  
Dataset: NVIDIA `Open-SWE-Traces` on Hugging Face. The dataset card reports 207,489 trajectories, 18.3 GB total, OpenHands/SWE-agent, MiniMax-M2.5/Qwen3.5-122B, nine languages, ordered trajectory histories, and `resolved` labels.

## Closest research

**[R2] Pham, D., Katevas, K., Shamsabadi, A. S., & Haddadi, H. (2026). _AgentStop: Terminating Local AI Agents Early to Save Energy in Consumer Devices_. arXiv:2605.15206.**  
Relevant because it predicts failure from low-cost execution signals, including token-level signals and step repetition, using a lightweight supervisor/boosted-tree approach.

**[R3] Wang, C., Lyu, Y., He, J., Yang, Z., Zhong, C., Harel, Y., & Lo, D. (2026). _Fail-Fast, Restart-Smart: Early Failure Prediction and Restart for SWE Agentic Tasks_. arXiv:2608.03222.**  
Relevant because it trains a 0.6B monitor on observable trajectory prefixes, evaluates low-FPR early stopping, and tests transfer across policies. AgentTrace must not claim to introduce early failure prediction itself.

**[R4] Mehtiyev, T., & Assunção, W. (2026). _Beyond Resolution Rates: Behavioral Drivers of Coding Agent Success and Failure_. arXiv:2604.02547.**  
Relevant because it analyzes 9,374 trajectories across 19 agents and shows that trajectory-length associations can reverse after controlling for task difficulty; context gathering and validation are more stable behavioral correlates.

**[R5] Shu, R., Chong, C. Y., Zhou, X., et al. (2026). _What Resolve Rate Hides: Trajectory Structure Diagnostics for Coding Agents_. arXiv:2607.06184.**  
Relevant because TraceProbe normalizes heterogeneous traces into a deterministic action taxonomy and studies search loops, verification skips, and other trajectory-level diagnostics.

**[R6] Xu, Y., Li, C., Wang, Z., Yang, J., & Chen, T.-H. (2026). _Preventing Premature Commitment in Coding Agents with an Evidence-Conditioned Execution Layer_. arXiv:2607.28815.**  
Relevant to the hypothesis that evidence/context gathering before modification can matter for coding-agent success.

## Official technical documentation

**[T1] Hugging Face Datasets — streaming / IterableDataset documentation.**  
`streaming=True` permits progressive iteration without first downloading the entire dataset. `IterableDataset.shuffle()` uses a shuffle buffer and also shuffles shard order for sharded datasets. This supports the resource-aware sampling design, with the caveat that finite-buffer shuffling is approximate rather than a perfect random permutation.

**[T2] scikit-learn — probability calibration documentation.**  
`CalibratedClassifierCV`, reliability diagrams, Brier score, log loss, and held-out calibration procedures motivate the project’s emphasis on probability quality rather than ROC-AUC alone.

**[T3] statsmodels — Generalized Estimating Equations documentation.**  
GEE is intended for grouped/repeated observations that may be correlated within cluster. In AgentTrace, the primary inferential method is a lighter cluster-robust binomial GLM, with GEE retained as an optional sensitivity analysis because repeated trajectories share tasks.

**[T4] Kaggle Notebooks documentation.**  
Kaggle provides hosted notebook compute, including CPU environments. Resource quotas and availability are platform-controlled and can change, so the protocol is written to avoid assuming a paid tier or GPU access.

## Methodological conventions used in AgentTrace

- **Task-grouped splitting:** motivated by repeated trajectories for the same `instance_id`; row-random splits would leak task identity/difficulty.
- **Cluster-level bootstrap:** resample `instance_id` clusters rather than individual rows because repeated trajectories are not independent.
- **Proper scoring rules:** Brier score/log loss evaluate predicted probabilities, which matters for thresholded early-warning decisions.
- **Pre-specified checkpoints:** fixed K values prevent future trajectory length from leaking into online predictors.
- **Low-FPR operating points:** aligns with early-stopping literature where false alarms terminate runs that might otherwise succeed.
