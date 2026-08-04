"""Merge full-parameter Hugging Face checkpoints relative to one base model.

This deliberately uses Transformers' state-dict interface instead of VERL's
distributed checkpoint internals. For large models, run it on a machine with
enough CPU/GPU memory or adapt it to sharded tensor streaming.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch


def load_state(path: str) -> dict[str, torch.Tensor]:
    from transformers import AutoModelForCausalLM

    model = AutoModelForCausalLM.from_pretrained(path, torch_dtype=torch.float32, device_map="cpu")
    return {name: value.detach().cpu() for name, value in model.state_dict().items()}


def ties_merge(deltas: list[torch.Tensor], density: float) -> torch.Tensor:
    if not 0 < density <= 1:
        raise ValueError("ties density must be in (0, 1]")
    stacked = torch.stack([delta.flatten() for delta in deltas])
    keep = max(1, round(stacked.shape[1] * density))
    threshold = stacked.abs().kthvalue(stacked.shape[1] - keep + 1, dim=1).values[:, None]
    trimmed = torch.where(stacked.abs() >= threshold, stacked, torch.zeros_like(stacked))
    sign = torch.sign(trimmed.sum(0))
    agreed = torch.where(torch.sign(trimmed) == sign, trimmed, torch.zeros_like(trimmed))
    count = (agreed != 0).sum(0).clamp_min(1)
    return (agreed.sum(0) / count).reshape_as(deltas[0])


def svd_projection(delta: torch.Tensor, rank: int) -> torch.Tensor:
    if delta.ndim != 2 or min(delta.shape) == 0:
        return delta
    u, s, vh = torch.linalg.svd(delta, full_matrices=False)
    rank = min(rank, len(s))
    return (u[:, :rank] * s[:rank].unsqueeze(0)) @ vh[:rank, :]


def merge(base: str, models: list[str], output: str, method: str, svd_rank: int, ties_density: float) -> None:
    from transformers import AutoConfig, AutoModelForCausalLM

    base_state = load_state(base)
    task_states = [load_state(path) for path in models]
    keys = set(base_state)
    if any(set(state) != keys for state in task_states):
        raise ValueError("All full-parameter checkpoints must have identical state-dict keys")
    result = {}
    for key, base_value in base_state.items():
        deltas = [state[key].float() - base_value.float() for state in task_states]
        if method == "svd":
            deltas = [svd_projection(delta, svd_rank) for delta in deltas]
            delta = torch.stack(deltas).sum(0)
        elif method == "ties":
            delta = ties_merge(deltas, ties_density)
        elif method == "sum":
            delta = torch.stack(deltas).sum(0)
        elif method == "mean":
            delta = torch.stack(deltas).mean(0)
        else:
            raise ValueError(f"unknown full-parameter merge method: {method}")
        result[key] = (base_value.float() + delta).to(base_value.dtype)
    model = AutoModelForCausalLM.from_config(AutoConfig.from_pretrained(base), torch_dtype=torch.float32)
    model.load_state_dict(result, strict=True)
    Path(output).mkdir(parents=True, exist_ok=True)
    model.save_pretrained(output, safe_serialization=True)
    print(f"Saved full-parameter {method} merge to {output}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", required=True)
    parser.add_argument("--models", nargs="+", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--method", choices=("sum", "mean", "ties", "svd"), default="sum")
    parser.add_argument("--svd-rank", type=int, default=1)
    parser.add_argument("--ties-density", type=float, default=0.2)
    args = parser.parse_args()
    merge(args.base, args.models, args.output, args.method, args.svd_rank, args.ties_density)


if __name__ == "__main__":
    main()
