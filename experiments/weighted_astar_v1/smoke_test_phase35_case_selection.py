#!/usr/bin/env python3
"""CPU-only regression checks for Phase-35 deterministic case selection."""

from __future__ import annotations

import csv
import tempfile
from pathlib import Path

from select_phase35_case_studies import (
    choose,
    quantile,
    selection_digest,
    source_profile,
    verify_stock_leaves_csv,
    verify_stock_leaves_text,
)


def main() -> None:
    checks = []

    assert quantile([1, 2, 3, 4], 0.25) == 1.75
    assert quantile([1, 2, 3, 4], 0.75) == 3.25
    checks.append("linear_interpolated_iqr")

    profile = source_profile(
        [
            {"sources": ["edit"]},
            {"sources": ["product"]},
            {"sources": ["edit", "product"]},
        ]
    )
    assert profile == {
        "edit_only_actions": 1,
        "product_only_actions": 1,
        "cross_branch_actions": 1,
        "unclassified_actions": 0,
        "mixed_source_eligible": True,
    }
    checks.append("mixed_branch_profile")

    candidates = [
        {"target_id": value, "selection_digest": selection_digest("A", value)}
        for value in ("case-3", "case-1", "case-2")
    ]
    selected, top = choose(candidates)
    assert selected == sorted(
        candidates, key=lambda row: (row["selection_digest"], row["target_id"])
    )[0]
    assert len(top) == 3
    checks.append("fixed_salt_selection")

    with tempfile.TemporaryDirectory() as temp_dir:
        root = Path(temp_dir)
        text_stock = root / "stock.txt"
        text_stock.write_text("A\nB\nC\n", encoding="utf-8")
        text_audit = verify_stock_leaves_text(text_stock, {"A", "C"})
        assert text_audit["missing"] == []
        assert text_audit["verified_leaves"] == 2

        csv_stock = root / "stock.csv"
        with csv_stock.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=["mol", "price"])
            writer.writeheader()
            writer.writerow({"mol": "X", "price": "1"})
            writer.writerow({"mol": "Y", "price": "2"})
        csv_audit = verify_stock_leaves_csv(csv_stock, {"Y"})
        assert csv_audit["missing"] == []
        assert csv_audit["verified_leaves"] == 1
    checks.append("streaming_stock_membership")

    print({"status": "PASS", "checks": checks})


if __name__ == "__main__":
    main()
