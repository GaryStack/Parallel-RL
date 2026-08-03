# Parallel-RL

> **SFT Conflicts, RL Coexists** — a study of why multi-stage SFT interferes across reasoning tasks while RL updates can coexist.

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](#installation)
[![License](https://img.shields.io/badge/License-Apache--2.0-green.svg)](LICENSE)
[![Status](https://img.shields.io/badge/Status-under%20review-orange.svg)](#release-status)

This repository contains the concise research code for **Parallel-RL**, a decoupled post-training paradigm for multi-task LLM reasoning. The accompanying manuscript is available [here](paper/parallel_rl_preprint.pdf).

## Idea in one minute

For math, science, code, and logic, we independently train one RL policy per task and obtain task updates $\Delta W_i$. Because the RL updates are sparse and approximately orthogonal, we merge them instead of sequentially optimizing one shared policy:

$$W_{\mathrm{parallel}} = W_{\mathrm{base}} + \mathcal{M}(\Delta W_1, \ldots, \Delta W_N).$$

In the paper, direct summation retains most single-task gains; TIES/SVD merging and a small post-merge adaptation set improve retention further. This repository provides the minimal training launchers, LoRA merging utility, and update-similarity analysis used for the study.

## Quick start

The experiments use [VERL](https://github.com/volcengine/verl) for GRPO training. Install a VERL version compatible with its `v0.4` configuration API, then install the small utilities in this repository:

```bash
git clone <YOUR-REPOSITORY-URL> Parallel-RL
cd Parallel-RL
pip install -r requirements.txt
# Install VERL separately following its official installation guide.
```

Prepare one VERL-format parquet dataset for each task and point the launchers to them:

```bash
export MODEL_PATH=/path/to/DeepSeek-R1-Distill-Qwen-1.5B
export DATA_ROOT=/path/to/parquet-data
export OUTPUT_ROOT=$PWD/outputs

# One job per task; assign non-overlapping GPUs in a cluster launcher.
CUDA_VISIBLE_DEVICES=0,1 bash scripts/train_task.sh math
CUDA_VISIBLE_DEVICES=2,3 bash scripts/train_task.sh code
CUDA_VISIBLE_DEVICES=4,5 bash scripts/train_task.sh logic
```

After each run, export its LoRA adapter from the VERL checkpoint (for example, `.../actor/hf/lora_adapter/`). Merge the adapters:

```bash
python -m parallel_rl.merge_lora \
  --adapters outputs/math/lora_adapter outputs/code/lora_adapter outputs/logic/lora_adapter \
  --output outputs/parallel_rl_adapter \
  --method sum
```

For a full experiment, launch all compatible tasks independently, merge their updates, and optionally adapt the merged policy on a small mixed subset. `scripts/train_task.sh` deliberately keeps every machine-specific path in environment variables rather than hard-coding local paths.

## What is included

```text
configs/                  Paper-aligned GRPO defaults and task data conventions
scripts/train_task.sh     Reproducible single-task GRPO launcher
src/parallel_rl/
  merge_lora.py           Sum, mean, TIES, and rank-truncated SVD LoRA merging
  analyze_lora.py         Cosine similarity / norm analysis of task updates
assets/                   Lightweight paper figures and numeric summaries
paper/                    Submitted manuscript
```

The original archive also contained a full VERL checkout, dataset copies, evaluation outputs, W&B artifacts, bytecode, and exploratory scripts. Those are intentionally excluded here: VERL is an external dependency; datasets and checkpoints should be obtained from their original sources; generated artifacts do not belong in a clean release.

## Training protocol

Unless stated otherwise, the paper uses DeepSeek-R1-Distill-Qwen-1.5B/7B, GRPO, learning rate $3\times10^{-6}$, temperature 0.6, top-p 0.95, 16 rollouts per prompt, LoRA rank 64 with alpha 32, and no KL penalty. The main tasks are:

| Task | Training source | Evaluation |
| --- | --- | --- |
| Math | DeepScaleR-Preview subset | MATH500, AIME2025 |
| Science | AM-Thinking-v1-Distilled science subset | MMLU science, GPQA-Diamond |
| Code | DeepCoder-Preview subset | LiveCodeBench |
| Logic | Knights-and-Knaves subset | Knights-and-Knaves |

Dataset licenses and terms apply. This repository intentionally does not redistribute any training or evaluation data.

## Analyze update geometry

The following command reproduces the central adapter-level diagnostic: it computes the LoRA updates `B @ A`, their norms, and pairwise cosine similarities.

```bash
python -m parallel_rl.analyze_lora \
  --adapters outputs/math/lora_adapter outputs/code/lora_adapter outputs/logic/lora_adapter \
  --names math code logic \
  --output analysis/task_updates.json
```

## Release status

The concise code for adapter merging and update analysis is available now. The following are being prepared and will be added without changing the public API:

- Science-task verifier packaging and data-preparation recipe
- End-to-end evaluation wrappers and trained checkpoints
- Full-parameter merge implementation and exact data manifests

## Citation

Citation information will be added after the paper is publicly available.

## Acknowledgements

Our training implementation builds on [VERL](https://github.com/volcengine/verl). Please cite VERL when using its training framework.
