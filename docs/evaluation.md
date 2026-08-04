# Evaluation examples

Evaluation is intentionally separated from training. The paper uses MATH500/AIME2025 for math, selected science MMLU subjects and GPQA-Diamond for science, LiveCodeBench for code, and Knights-and-Knaves for logic. Use the task-specific official evaluator and follow its license/normalization rules.

The wrapper requires an evaluator command so that local installations of `lighteval`, LiveCodeBench, and Logic-RL can coexist:

```bash
MODEL_PATH=/path/to/checkpoint \
EVAL_TASK=math500 \
EVAL_CMD='python -m lighteval' \
bash scripts/eval/evaluate_task.sh
```

For sampling comparisons, keep temperature `0.6`, top-p `0.95`, and the same maximum generation length used by the paper. Pass@k requires multiple independent generations; do not compare a pass@1 run to the paper's avg@16 result.
