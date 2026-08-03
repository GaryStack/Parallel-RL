"""Report norms and pairwise cosine similarity of PEFT LoRA task updates."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from parallel_rl.merge_lora import load_adapter, scaling


def vectorize(path: str) -> torch.Tensor:
    _, state, config, pairs = load_adapter(path)
    chunks = []
    for prefix in sorted(pairs):
        a_key, b_key = pairs[prefix]
        chunks.append(((state[b_key] @ state[a_key]) * scaling(config)).flatten())
    return torch.cat(chunks)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--adapters", nargs="+", required=True)
    parser.add_argument("--names", nargs="+", help="Optional task labels, in adapter order")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    names = args.names or [Path(item).name for item in args.adapters]
    if len(names) != len(args.adapters):
        raise ValueError("--names must have one value per adapter")
    updates = torch.stack([vectorize(item) for item in args.adapters]).double()
    norms = updates.norm(dim=1)
    similarity = (updates @ updates.T) / torch.outer(norms, norms).clamp_min(torch.finfo(updates.dtype).eps)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(
            {"names": names, "l2_norm": norms.tolist(), "cosine_similarity": similarity.tolist()}, indent=2
        )
        + "\n"
    )
    print(f"Saved update geometry for {len(names)} adapters to {output}")


if __name__ == "__main__":
    main()
