"""Merge task-specific PEFT LoRA adapters in delta-weight space.

Each adapter represents a module update as ``scale * B @ A``.  This utility
forms task updates in that space, merges them, and factorizes the result back
to a standard PEFT adapter.  It is intentionally limited to homogeneous LoRA
adapters (same target modules and base model).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Iterable

import torch
from safetensors.torch import load_file, save_file


def adapter_file(path: str | Path) -> Path:
    path = Path(path)
    if path.is_file():
        return path
    candidate = path / "adapter_model.safetensors"
    if not candidate.exists():
        raise FileNotFoundError(f"No adapter_model.safetensors under {path}")
    return candidate


def config_file(adapter: Path) -> Path:
    candidate = adapter.parent / "adapter_config.json"
    if not candidate.exists():
        raise FileNotFoundError(f"Missing adapter_config.json beside {adapter}")
    return candidate


def module_pairs(state: dict[str, torch.Tensor]) -> dict[str, tuple[str, str]]:
    """Return ``prefix -> (A key, B key)`` for the default PEFT naming scheme."""
    pairs: dict[str, dict[str, str]] = {}
    for key in state:
        if key.endswith("lora_A.weight"):
            pairs.setdefault(key.removesuffix("lora_A.weight"), {})["A"] = key
        elif key.endswith("lora_B.weight"):
            pairs.setdefault(key.removesuffix("lora_B.weight"), {})["B"] = key
    incomplete = [prefix for prefix, value in pairs.items() if set(value) != {"A", "B"}]
    if incomplete:
        raise ValueError(f"Incomplete LoRA A/B pairs: {incomplete[:3]}")
    if not pairs:
        raise ValueError("No keys ending in lora_A.weight/lora_B.weight were found")
    return {prefix: (value["A"], value["B"]) for prefix, value in pairs.items()}


def load_adapter(path: str | Path) -> tuple[Path, dict[str, torch.Tensor], dict, dict[str, tuple[str, str]]]:
    weights = adapter_file(path)
    config = json.loads(config_file(weights).read_text())
    state = {key: value.float().cpu() for key, value in load_file(str(weights)).items()}
    return weights, state, config, module_pairs(state)


def scaling(config: dict) -> float:
    rank = config.get("r")
    alpha = config.get("lora_alpha")
    if not isinstance(rank, int) or rank <= 0 or alpha is None:
        raise ValueError("adapter_config.json must contain positive 'r' and 'lora_alpha'")
    return float(alpha) / rank


def ties_merge(deltas: list[torch.Tensor], density: float) -> torch.Tensor:
    """A compact TIES-style merge: trim, elect a sign, then average agreement."""
    if not 0 < density <= 1:
        raise ValueError("ties density must be in (0, 1]")
    stacked = torch.stack(deltas)
    flat = stacked.flatten(1)
    keep = max(1, round(flat.shape[1] * density))
    threshold = flat.abs().kthvalue(flat.shape[1] - keep + 1, dim=1).values[:, None]
    trimmed = torch.where(flat.abs() >= threshold, flat, torch.zeros_like(flat))
    elected_sign = torch.sign(trimmed.sum(0))
    agreed = torch.where(torch.sign(trimmed) == elected_sign, trimmed, torch.zeros_like(trimmed))
    count = (agreed != 0).sum(0).clamp_min(1)
    return (agreed.sum(0) / count).reshape_as(deltas[0])


def factorize(delta: torch.Tensor, rank: int, output_scale: float) -> tuple[torch.Tensor, torch.Tensor]:
    """Find B/A such that ``output_scale * B @ A`` approximates ``delta``."""
    if rank <= 0:
        raise ValueError("rank must be positive")
    rank = min(rank, *delta.shape)
    u, s, vh = torch.linalg.svd(delta / output_scale, full_matrices=False)
    root = s[:rank].sqrt()
    b = u[:, :rank] * root.unsqueeze(0)
    a = root.unsqueeze(1) * vh[:rank, :]
    return a.contiguous(), b.contiguous()


def merge(
    paths: Iterable[str | Path], output: str | Path, method: str, rank: int | None, ties_density: float
) -> None:
    loaded = [load_adapter(path) for path in paths]
    if len(loaded) < 2:
        raise ValueError("Provide at least two task adapters")
    _, first_state, first_config, first_pairs = loaded[0]
    expected_modules = set(first_pairs)
    for path, _, config, pairs in loaded[1:]:
        if set(pairs) != expected_modules:
            raise ValueError(f"Task modules differ in {path}; adapters must target identical modules")
        if config.get("base_model_name_or_path") != first_config.get("base_model_name_or_path"):
            raise ValueError("Adapters were trained from different base models")

    output_rank = rank or int(first_config["r"])
    output_config = dict(first_config)
    output_config["r"] = output_rank
    output_scale = scaling(output_config)
    output_state: dict[str, torch.Tensor] = {}

    # Non-LoRA tensors (if any) cannot be sensibly composed. Retain only
    # metadata-equivalent tensors and fail loudly on a mismatch.
    lora_keys = {key for pair in first_pairs.values() for key in pair}
    for key, value in first_state.items():
        if key in lora_keys:
            continue
        if any(not torch.equal(value, state[key]) for _, state, _, _ in loaded[1:] if key in state):
            raise ValueError(f"Non-LoRA tensor differs across adapters: {key}")
        output_state[key] = value

    for prefix, (a_key, b_key) in first_pairs.items():
        deltas = []
        for _, state, config, pairs in loaded:
            task_a, task_b = pairs[prefix]
            deltas.append((state[task_b] @ state[task_a]) * scaling(config))
        if method == "sum":
            merged = torch.stack(deltas).sum(0)
        elif method == "mean":
            merged = torch.stack(deltas).mean(0)
        elif method == "ties":
            merged = ties_merge(deltas, ties_density)
        elif method == "svd":
            merged = torch.stack(deltas).sum(0)
        else:
            raise ValueError(f"Unknown method: {method}")
        a, b = factorize(merged, output_rank, output_scale)
        output_state[a_key] = a
        output_state[b_key] = b

    destination = Path(output)
    destination.mkdir(parents=True, exist_ok=True)
    save_file({key: value.contiguous() for key, value in output_state.items()}, str(destination / "adapter_model.safetensors"))
    (destination / "adapter_config.json").write_text(json.dumps(output_config, indent=2) + "\n")
    print(f"Saved {method} merge of {len(loaded)} adapters to {destination}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--adapters", nargs="+", required=True, help="Adapter directories or safetensors files")
    parser.add_argument("--output", required=True, help="Output adapter directory")
    parser.add_argument("--method", choices=("sum", "mean", "ties", "svd"), default="sum")
    parser.add_argument("--rank", type=int, help="Output LoRA rank; default is the input adapter rank")
    parser.add_argument("--ties-density", type=float, default=0.2, help="Fraction retained per task for TIES")
    args = parser.parse_args()
    merge(args.adapters, args.output, args.method, args.rank, args.ties_density)


if __name__ == "__main__":
    main()
