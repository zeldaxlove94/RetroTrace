#!/usr/bin/env python3
"""CPU regression checks for the Phase-36 candidate integrity filter."""

from __future__ import annotations

from integrity_expander import audit_precursor_set, filter_branch_candidates


def candidate(rank: int, canonical: str) -> dict:
    return {"rank": rank, "canonical": canonical, "valid": True}


def main() -> None:
    checks = []

    balanced = audit_precursor_set("CC(=O)NC", "CC(=O)Cl.CN")
    assert balanced["passes"]
    checks.append("balanced_amide_passes")

    missing_carbon = audit_precursor_set("CCC", "CC")
    assert not missing_carbon["passes"]
    assert missing_carbon["deficits"] == {"C": 1}
    checks.append("missing_carbon_rejected")

    missing_sulfur = audit_precursor_set("CSC", "CC")
    assert not missing_sulfur["passes"]
    assert missing_sulfur["deficits"] == {"S": 1}
    checks.append("missing_sulfur_rejected")

    leaving_group = audit_precursor_set("CC", "CCBr")
    assert leaving_group["passes"]
    checks.append("extra_precursor_atoms_allowed")

    accepted, rejected = filter_branch_candidates(
        "CCC",
        "product",
        [candidate(1, "CCCBr"), candidate(2, "CC"), candidate(3, "")],
    )
    assert [row["rank"] for row in accepted] == [1]
    assert [row["generation_rank"] for row in rejected] == [2, 3]
    checks.append("branch_filter_preserves_only_valid_candidates")

    print(
        {
            "status": "PASS",
            "filter": "heavy_element_conservation_v1",
            "checks": checks,
        }
    )


if __name__ == "__main__":
    main()
