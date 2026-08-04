"""Compute norms and pairwise cosine similarities for full-model deltas."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from parallel_rl.merge_full import load_state


def vectorize(base: dict[str, torch.Tensor], model: dict[str, torch.Tensor]) -> torch.Tensor:
    return torch.cat([(model[key].float() - value.float()).flatten() for key, value in base.items()])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", required=True)
    parser.add_argument("--models", nargs="+", required=True)
    parser.add_argument("--names", nargs="+")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    names = args.names or [Path(item).name for item in args.models]
    if len(names) != len(args.models):
        raise ValueError("--names must have one value per model")
    base = load_state(args.base)
    updates = torch.stack([vectorize(base, load_state(path)) for path in args.models]).double()
    norms = updates.norm(dim=1)
    cosine = (updates @ updates.T) / torch.outer(norms, norms).clamp_min(torch.finfo(updates.dtype).eps)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps({"names": names, "l2_norm": norms.tolist(), "cosine_similarity": cosine.tolist()}, indent=2) + "\n")
    print(f"Saved full-model update geometry to {output}")


if __name__ == "__main__":
    main()
