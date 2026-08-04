"""Summarize score-function/rollout gradient statistics used in Section 4."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np


def summarize(gradients: np.ndarray, group_ids: np.ndarray) -> dict:
    if gradients.ndim != 2 or len(gradients) != len(group_ids):
        raise ValueError("gradients must be [samples, dimensions] and match group_ids")
    groups: dict[int, list[np.ndarray]] = defaultdict(list)
    for vector, group in zip(gradients, group_ids):
        groups[int(group)].append(vector.astype(np.float64))
    means, residuals = [], []
    for vectors in groups.values():
        if len(vectors) >= 2:
            stack = np.stack(vectors)
            mean = stack.mean(axis=0)
            means.append(mean)
            residuals.extend(stack - mean)
    if not means or not residuals:
        raise ValueError("at least one group with two or more rollouts is required")
    means_array = np.stack(means)
    residual_array = np.stack(residuals)
    norms = np.linalg.norm(means_array, axis=1)
    residual_norms = np.linalg.norm(residual_array, axis=1)
    normalized = means_array / np.maximum(norms[:, None], 1e-12)
    cosine = normalized @ normalized.T
    off_diagonal = cosine[~np.eye(len(cosine), dtype=bool)]
    return {
        "num_groups": len(means_array),
        "score_norm_mean": float(norms.mean()),
        "residual_norm_mean": float(residual_norms.mean()),
        "cross_group_cosine_mean": float(off_diagonal.mean()) if len(off_diagonal) else 1.0,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, help="NPZ with gradients and group_ids arrays")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    data = np.load(args.input)
    result = summarize(data["gradients"], data["group_ids"])
    Path(args.output).write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
