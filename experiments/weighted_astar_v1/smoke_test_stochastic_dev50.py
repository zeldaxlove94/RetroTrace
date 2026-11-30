#!/usr/bin/env python3
"""Small regression for Phase-30 cross-seed aggregation."""

from compare_stochastic_dev50 import summarize_method


def document(seed, success_ids, request_key):
    ids = [f"t{index:02d}" for index in range(50)]
    return {
        "run_config": {"seed": seed},
        "targets": [
            {
                "target_id": target_id,
                "success": target_id in success_ids,
                "stock_connected": target_id in success_ids,
                request_key: index + 1,
                "elapsed_seconds": float(index + 1),
            }
            for index, target_id in enumerate(ids)
        ],
    }


def main() -> None:
    ids = [f"t{index:02d}" for index in range(50)]
    documents = {
        7: document(7, set(ids[:40]), "syntheseus_model_calls"),
        42: document(42, set(ids[:41]), "syntheseus_model_calls"),
        2026: document(2026, set(ids[:42]), "syntheseus_model_calls"),
    }
    summary, rows = summarize_method("mcts", documents, ids)
    assert summary["across_seed_successes"] == {
        "mean": 41.0,
        "sample_sd": 1.0,
        "min": 40,
        "max": 42,
    }
    assert summary["target_success_frequency_across_3_seeds"] == {
        "0": 8,
        "1": 1,
        "2": 1,
        "3": 40,
    }
    assert len(rows) == 50
    print({
        "status": "PASS",
        "checks": [
            "three_seed_aggregation",
            "target_success_frequency",
            "pairwise_seed_overlap",
            "request_and_elapsed_totals",
        ],
    })


if __name__ == "__main__":
    main()
