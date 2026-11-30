#!/usr/bin/env python3
"""Regression checks for the Phase-35 heavy-element conservation audit."""

from audit_phase35_element_conservation import audit_action


def main() -> None:
    checks = []

    balanced = audit_action(
        {
            "step": 1,
            "product": "CC(=O)NC",
            "precursors": ["CC(=O)Cl", "CN"],
            "sources": ["edit"],
        }
    )
    assert balanced["passes_heavy_element_conservation"]
    assert balanced["deficits"] == {}
    checks.append("balanced_amide_passes")

    carbon_creation = audit_action(
        {
            "step": 1,
            "product": "CCC",
            "precursors": ["CC"],
            "sources": ["product"],
        }
    )
    assert not carbon_creation["passes_heavy_element_conservation"]
    assert carbon_creation["deficits"] == {"C": 1}
    checks.append("missing_carbon_fails")

    sulfur_creation = audit_action(
        {
            "step": 1,
            "product": "CSC",
            "precursors": ["CC"],
            "sources": ["edit", "product"],
        }
    )
    assert not sulfur_creation["passes_heavy_element_conservation"]
    assert sulfur_creation["deficits"] == {"S": 1}
    checks.append("missing_sulfur_fails")

    hydrogen_change = audit_action(
        {
            "step": 1,
            "product": "CC",
            "precursors": ["C=C"],
            "sources": ["product"],
        }
    )
    assert hydrogen_change["passes_heavy_element_conservation"]
    checks.append("implicit_hydrogen_ignored")

    print({"status": "PASS", "checks": checks})


if __name__ == "__main__":
    main()
