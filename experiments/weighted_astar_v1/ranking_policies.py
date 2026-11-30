#!/usr/bin/env python3
"""Pure ranking policies shared by the DGTA route-search expanders."""

from __future__ import annotations

import math
from typing import Any

import torch


def generator_branch_balanced_probabilities(
    candidate_rows: list[dict[str, Any]],
    feature_rows: list[dict[str, float]],
    branch_mode: str,
) -> tuple[
    torch.Tensor,
    list[dict[str, float]],
    dict[str, float],
    list[dict[str, float]],
]:
    """Mix branch-local generator sequence-score distributions uniformly.

    The function has no learned parameters. Each active branch receives equal
    total probability mass. A precursor proposed by both branches receives the
    sum of its two branch contributions.
    """
    if len(candidate_rows) != len(feature_rows):
        raise ValueError("candidate_rows and feature_rows must be aligned")
    if not candidate_rows:
        raise ValueError("at least one candidate is required")
    configured_branches = {
        "dual": ("edit", "product"),
        "edit": ("edit",),
        "product": ("product",),
    }.get(branch_mode)
    if configured_branches is None:
        raise ValueError("branch_mode must be one of: dual, edit, product")

    active_branches = [
        branch
        for branch in configured_branches
        if any(branch in row["sources"] for row in candidate_rows)
    ]
    if not active_branches:
        raise RuntimeError("No active candidate branch is available")
    branch_weights = {
        branch: 1.0 / len(active_branches) for branch in active_branches
    }
    probabilities = torch.zeros(len(candidate_rows), dtype=torch.float32)
    contributions: list[dict[str, float]] = [dict() for _ in candidate_rows]
    raw_scores: list[dict[str, float]] = [dict() for _ in candidate_rows]

    for branch in active_branches:
        indices = [
            index
            for index, row in enumerate(candidate_rows)
            if branch in row["sources"]
        ]
        scores = torch.tensor(
            [float(feature_rows[index][f"{branch}_sequence_score"]) for index in indices],
            dtype=torch.float32,
        )
        if not bool(torch.isfinite(scores).all()):
            raise RuntimeError(f"Non-finite {branch} generator score")
        local = torch.softmax(scores, dim=0)
        weighted = local * branch_weights[branch]
        probabilities[indices] += weighted
        for index, score, contribution in zip(
            indices, scores.tolist(), weighted.tolist()
        ):
            raw_scores[index][branch] = float(score)
            contributions[index][branch] = float(contribution)

    total = float(probabilities.sum())
    if not math.isfinite(total) or abs(total - 1.0) > 1e-5:
        raise RuntimeError(f"Invalid generator probability sum: {total}")
    return probabilities, contributions, branch_weights, raw_scores
