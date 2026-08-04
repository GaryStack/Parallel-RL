# SFT Conflicts, RL Coexists

> A complete analysis-to-method study of multi-task learning paradigms for LLM reasoning.

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](#installation)
[![License](https://img.shields.io/badge/License-Apache--2.0-green.svg)](LICENSE)
[![Status](https://img.shields.io/badge/Status-under%20review-orange.svg)](#release-status)

This repository accompanies the submitted manuscript [**SFT Conflicts, RL Coexists**](paper/parallel_rl_preprint.pdf). The central contribution is the complete chain of evidence and explanation—not a model-merging algorithm alone: we discover a training-paradigm mismatch, establish different cross-task generalization behavior, identify the update geometry, explain it through gradient and score-function analysis, derive theoretical interference bounds, and only then introduce **Parallel-RL** as a final application.

## Contributions at a glance

The repository is organized around this reasoning chain rather than around the final method alone:

> **Preliminary release.** The entries below capture the intended end-to-end structure of the paper. Some environment-specific details, reward verifiers, and distributed execution paths still need refinement.

### 1. 🔀 Multi-task training paradigms behave differently

We compare **mixed-data** training (one dataset combining tasks) with **multi-stage** training (one task at a time). In the paper's four-domain setup—math, science, code, and logic—multi-stage SFT suffers a large performance collapse, while multi-stage RL remains stable and improves cumulatively.

**Code entry:** `scripts/train/run_mixed_data.sh` and `scripts/train/run_stage_sequence.sh`.

```bash
PARAMETERIZATION=lora TRAIN_FILE=$DATA_ROOT/mixed/train.parquet \
  VAL_FILE=$DATA_ROOT/mixed/validation.parquet REWARD_FILE=/path/to/reward.py \
  MODEL_PATH=$MODEL_PATH bash scripts/train/run_mixed_data.sh
```

The output is a task-paradigm checkpoint to compare on the common evaluation suites.

### 2. 🔄 Single-task training transfers differently

We train on one domain and evaluate on all domains. SFT improves its target task but often damages untrained capabilities (**SFT conflicts**). RL improves the target while largely preserving or improving the others (**RL coexists**). This is the behavioral pre-experiment that motivates the rest of the paper.

**Code entry:** `scripts/train/run_strategy.sh single_task` plus `scripts/eval/evaluate_task.sh`.

```bash
TASK=math bash scripts/train/run_strategy.sh single_task lora
MODEL_PATH=outputs/math EVAL_TASK=math500 EVAL_CMD='python -m lighteval' \
  bash scripts/eval/evaluate_task.sh
```

Repeat evaluation on the other three domains to obtain the cross-task transfer table.

### 3. 🧭 Parameter updates reveal the mechanism

For each task, we measure update magnitude and pairwise cosine similarity. SFT produces large, dense, overlapping updates; RL produces much smaller and sparser updates whose cross-task directions are close to orthogonal. The public utilities support both parameterizations:

- LoRA: reconstruct `scale * B @ A` from PEFT adapters with `parallel_rl.analyze_lora`.
- Full parameter: subtract the same base checkpoint from task checkpoints with `parallel_rl.analyze_full`.

**Code example:**

```bash
python -m parallel_rl.analyze_lora --adapters outputs/math_rl/lora_adapter outputs/code_rl/lora_adapter \
  --names math_rl code_rl --output analysis/rl_geometry.json
```

The JSON reports update norms and pairwise cosine similarities; pass SFT and RL checkpoints together to reproduce the contrast.

### 4. 📐 Gradient and score-function analysis explains the difference

SFT is off-policy and follows an external expert distribution. RL is on-policy and weights sampled responses with an advantage. The paper's theoretical decomposition argues that SFT interference is norm-limited, while RL interference is variance-limited by within-prompt rollout variation. `parallel_rl.score_function_stats` summarizes saved per-rollout score/gradient vectors through score norms, residual norms, and cross-group cosine similarity.

**Code example:** save an `.npz` with `gradients` and `group_ids`, then run:

```bash
python -m parallel_rl.score_function_stats --input analysis/score_functions.npz \
  --output analysis/score_stats.json
```

The result is a compact numerical check of the quantities used in the theoretical discussion.

### 5. 🚀 A final application: Parallel-RL

The preceding analysis suggests one practical use: if task-specific RL updates occupy nearly orthogonal subspaces, train tasks independently and merge their updates:

$$W_{\mathrm{final}} = W_{\mathrm{base}} + \mathcal{M}(\Delta W_1, \ldots, \Delta W_N).$$

The release supports sum/mean/TIES/SVD merging for both LoRA and full-parameter Hugging Face checkpoints. Adapted Parallel-RL is represented by a short post-merge training stage using approximately 5% of the original data.

**Code example:**

```bash
python -m parallel_rl.merge_lora --adapters outputs/math_rl/lora_adapter outputs/code_rl/lora_adapter \
  --output outputs/parallel_rl_adapter --method sum
```

For full-parameter checkpoints, use `parallel_rl.merge_full` with `--method sum`, `mean`, `ties`, or `svd`. Then run a short adaptation job on a 5% subset if evaluating Adapted Parallel-RL.

## Repository map

```text
paper/                         Submitted manuscript
data/README.md                 Four tasks, sources, schema, and data layout
configs/                       Shared defaults and experiment matrix
scripts/train/                 LoRA/full-parameter training entry points
scripts/eval/                  External evaluator wrapper
scripts/analysis/              Analysis examples and input conventions
docs/                          Reproducibility, analysis, and evaluation notes
src/parallel_rl/               Merge, geometry, and score-statistics utilities
results/                       Small paper summaries, not raw model outputs
assets/                        Lightweight figures and numeric artifacts
```

The original working archive contained a full VERL checkout, LLaMA-Factory checkout, dated experiments, datasets, checkpoints, W&B runs, and exploratory notebooks. Those are not copied wholesale: VERL and evaluators remain external dependencies, data/checkpoint licenses remain with their sources, and machine-specific scripts are replaced by clean entry points.

## Installation

```bash
git clone https://github.com/GaryStack/Parallel-RL.git
cd Parallel-RL
pip install -r requirements.txt
```

Install [VERL](https://github.com/volcengine/verl) separately using the CUDA/vLLM combination appropriate for your machine. The launchers target the VERL `main_ppo`/GRPO configuration API; exact framework versions should be recorded in your experiment manifest.

## Data and task setup

The paper uses DeepScaleR-Preview (math), AM-Thinking-v1-Distilled (science), DeepCoder-Preview (code), and a Knights-and-Knaves subset following Logic-RL (logic). Evaluations use MATH500/AIME2025, selected science MMLU subjects/GPQA-Diamond, LiveCodeBench, and Knights-and-Knaves. See [data/README.md](data/README.md) for the expected parquet layout. No training or evaluation data is redistributed.

```bash
export MODEL_PATH=/path/to/DeepSeek-R1-Distill-Qwen-1.5B
export DATA_ROOT=/path/to/parquet-data
export OUTPUT_ROOT=$PWD/outputs
```

## Training examples

The Appendix A defaults are GRPO, learning rate `3e-6`, temperature `0.6`, top-p `0.95`, 16 rollouts, maximum response length 8192, and (for LoRA) rank 64/alpha 32.

Single-task LoRA:

```bash
TASK=math bash scripts/train/run_strategy.sh single_task lora
```

Single-task full parameter:

```bash
N_GPUS=8 TASK=math bash scripts/train/run_strategy.sh single_task full
```

The conceptual comparisons are represented by the same entry point:

```bash
bash scripts/train/run_strategy.sh mixed_data lora
bash scripts/train/run_strategy.sh multi_stage lora
bash scripts/train/run_strategy.sh parallel lora
bash scripts/train/run_strategy.sh adapted lora
```

These last four commands print the exact experiment contract rather than guessing a dataset merge or cluster topology. Use [configs/experiment_matrix.yaml](configs/experiment_matrix.yaml) to instantiate them for your data and GPU allocation.

## Update analysis and merging

LoRA analysis and merging:

```bash
python -m parallel_rl.analyze_lora \
  --adapters outputs/math/lora_adapter outputs/code/lora_adapter \
  --names math_rl code_rl --output analysis/lora_geometry.json

python -m parallel_rl.merge_lora \
  --adapters outputs/math/lora_adapter outputs/code/lora_adapter \
  --output outputs/parallel_rl_adapter --method sum
```

Full-parameter analysis and merging:

```bash
python -m parallel_rl.analyze_full \
  --base "$MODEL_PATH" --models outputs/math_rl outputs/code_rl \
  --names math_rl code_rl --output analysis/full_geometry.json

python -m parallel_rl.merge_full \
  --base "$MODEL_PATH" --models outputs/math_rl outputs/code_rl \
  --output outputs/parallel_rl_full --method sum
```

For the theoretical analysis, save an `.npz` containing `gradients` (`[samples, dimensions]`) and `group_ids`, then run:

```bash
python -m parallel_rl.score_function_stats \
  --input analysis/score_functions.npz --output analysis/score_stats.json
```

## Evaluation examples

Evaluation is intentionally delegated to the official task tools. For example:

```bash
MODEL_PATH=outputs/parallel_rl_full \
EVAL_TASK=math500 \
EVAL_CMD='python -m lighteval' \
bash scripts/eval/evaluate_task.sh
```

Keep temperature `0.6`, top-p `0.95`, and generation length consistent across base, single-task, mixed-data, multi-stage, and Parallel-RL models. For pass@k, generate multiple independent samples; do not compare pass@1 with the paper's avg@16 metric. See [docs/evaluation.md](docs/evaluation.md).

## Results and release status

Selected values from the submitted tables are in [results/paper_summary.csv](results/paper_summary.csv), with provenance notes in [results/README.md](results/README.md). They are compact paper artifacts, not raw evaluator outputs.

The public release includes reusable merging, geometry, score-statistics, training-launcher, and evaluation-wrapper code. The following remain follow-up packaging work: a self-contained science verifier, exact data manifests, distributed/sharded full-parameter streaming, and trained checkpoints. This distinction is tracked in [docs/reproducibility_map.md](docs/reproducibility_map.md).

## Citation

Citation information will be added after the paper is publicly available.

## Acknowledgements

The training implementation builds on [VERL](https://github.com/volcengine/verl). Please cite VERL when using its framework.
