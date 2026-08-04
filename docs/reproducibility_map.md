# Reproducibility map

This table maps the paper's argument to the public release. The scripts are intentionally environment-driven; the dated scripts in the original archive were research notebooks with machine-specific paths and are not copied verbatim.

| Paper claim / section | Public entry point | Inputs | Status |
| --- | --- | --- | --- |
| Mixed-data vs. multi-stage SFT/RL (Section 2.2) | `scripts/train/run_strategy.sh` | task parquet files, base model | launcher template |
| Single-task transfer and interference (Section 2.3) | `scripts/train/run_strategy.sh single_task` + `scripts/eval/evaluate_task.sh` | one task checkpoint, all eval sets | launcher template |
| Parameter magnitude and cosine similarity (Section 3) | `python -m parallel_rl.analyze_lora`, `parallel_rl.analyze_full` | task adapters or HF checkpoints | runnable utilities |
| Score-function magnitude, residual variance, and cosine (Section 4) | `python -m parallel_rl.score_function_stats` | saved per-rollout score/gradient matrix | runnable utility |
| Parallel-RL sum/mean/TIES/SVD (Section 5) | `parallel_rl.merge_lora`, `parallel_rl.merge_full` | task-specific checkpoints | runnable utilities |
| Adapted Parallel-RL (Section 5.2) | `scripts/train/run_strategy.sh adapted` | merged checkpoint + 5% adaptation manifest | launcher template |
| Pass@k and benchmark evaluation (Appendix E) | `scripts/eval/evaluate_task.sh` | merged/task checkpoints, external evaluator | wrapper template |

“Launcher template” means that the command is complete but dataset/model/evaluator installation remains user-specific. No checkpoint or benchmark data is committed.
