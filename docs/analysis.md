# Analysis utilities

The paper uses three complementary levels of evidence:

1. **Behavioral:** compare mixed-data and multi-stage training, then measure a single-task checkpoint on the other domains.
2. **Parameter geometry:** flatten task-specific updates, report L2 norms and pairwise cosine similarity. `analyze_lora` reconstructs each LoRA update as `scale * B @ A`; `analyze_full` computes full-parameter deltas against the same base model.
3. **Score-function mechanism:** save per-rollout score/gradient vectors with their prompt group IDs, then use `score_function_stats` to report `||S||`, residual `||δS||`, and cross-task cosine similarity.

The committed CSV/PNG files under `assets/` are lightweight paper artifacts, not a replacement for rerunning the analysis on new checkpoints. For SFT-versus-RL comparisons, pass both checkpoint families and label them explicitly (`math_sft`, `math_rl`, etc.).
