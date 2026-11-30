#!/usr/bin/env python3
"""CPU-only checks for branch-balanced action probabilities."""

from __future__ import annotations

import math

import torch

from single_step_expander import policy_probabilities


def main() -> None:
    scores = torch.tensor([2.0, 1.0, 0.0], dtype=torch.float32)
    rows = [
        {"sources": ["edit"]},
        {"sources": ["product"]},
        {"sources": ["edit", "product"]},
    ]
    probabilities, components, weights = policy_probabilities(
        scores, rows, "branch_balanced", "dual"
    )
    assert math.isclose(float(probabilities.sum()), 1.0, abs_tol=1e-6)
    assert weights == {"edit": 0.5, "product": 0.5}
    assert set(components[0]) == {"edit"}
    assert set(components[1]) == {"product"}
    assert set(components[2]) == {"edit", "product"}
    assert math.isclose(
        sum(sum(value.values()) for value in components), 1.0, abs_tol=1e-6
    )
    assert all(value > 0.0 for value in probabilities.tolist())

    single, _, single_weights = policy_probabilities(
        scores[[0, 2]],
        [{"sources": ["edit"]}, {"sources": ["edit"]}],
        "branch_balanced",
        "edit",
    )
    assert math.isclose(float(single.sum()), 1.0, abs_tol=1e-6)
    assert single_weights == {"edit": 1.0}

    global_probabilities, _, global_weights = policy_probabilities(
        scores, rows, "global_softmax", "dual"
    )
    assert math.isclose(float(global_probabilities.sum()), 1.0, abs_tol=1e-6)
    assert global_weights == {"global": 1.0}
    assert not torch.allclose(probabilities, global_probabilities)

    conditional, conditional_components, conditional_weights = policy_probabilities(
        scores, rows, "branch_conditional_max", "dual"
    )
    assert conditional_weights == {"edit": 1.0, "product": 1.0}
    assert float(conditional.sum()) > 1.0
    assert math.isclose(
        float(conditional[2]),
        max(
            conditional_components[2]["edit"],
            conditional_components[2]["product"],
        ),
        abs_tol=1e-6,
    )
    assert torch.all(conditional >= probabilities)
    print(
        {
            "status": "PASS",
            "checks": [
                "branch_probability_sum",
                "uniform_dual_branch_prior",
                "cross_branch_probability_addition",
                "single_branch_normalization",
                "global_softmax_backward_compatibility",
                "branch_conditional_best_score",
            ],
        }
    )


if __name__ == "__main__":
    main()
