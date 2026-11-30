#!/usr/bin/env python3
"""Apply the Phase-36 integrity expander to frozen comparator runners.

The historical runner modules are imported without modification.  Their
SingleStepExpander binding and claim policy are replaced before main() runs,
then the final summary is annotated with the wrapper and integrity provenance.
"""

from __future__ import annotations

import hashlib
import importlib
import json
import os
import sys
from pathlib import Path
from typing import Any

from integrity_expander import (
    INTEGRITY_FILTER,
    IntegrityConstrainedSingleStepExpander,
)


METHODS = {
    "retrostar": {
        "module": "run_syntheseus_retrostar_pilot",
        "claim": "PHASE36_INTEGRITY_CORRECTED_RETROSTAR_CONFIRMATORY500",
        "runner_sha256": "1c6785edd3511edcb8e83cff5c0b9c204ed5d10a1db2317109810c2a3b29f27e",
    },
    "mcts": {
        "module": "run_syntheseus_mcts_pilot",
        "claim": "PHASE36_INTEGRITY_CORRECTED_MCTS_CONFIRMATORY500",
        "runner_sha256": "cb30d939902f9f689ce1496cff4f8e7953244e005ba8c977dd43341df4472940",
    },
    "meea": {
        "module": "run_meea_shared_heuristic_pilot",
        "claim": "PHASE36_INTEGRITY_CORRECTED_MEEA_CONFIRMATORY500",
        "runner_sha256": "c32fc4bebc50ff8297c97956f6d5bb18aac66664a886afc51612a2c76980082b",
    },
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def argument_value(name: str) -> str:
    try:
        index = sys.argv.index(name)
    except ValueError as exc:
        raise RuntimeError(f"Missing required wrapper argument: {name}") from exc
    if index + 1 >= len(sys.argv):
        raise RuntimeError(f"Missing value after {name}")
    return sys.argv[index + 1]


def main() -> None:
    if len(sys.argv) < 2 or sys.argv[1] not in METHODS:
        raise SystemExit("Usage: run_integrity_search_wrapper.py {retrostar|mcts|meea} ...")
    method = sys.argv.pop(1)
    specification = METHODS[method]
    legacy_cache_dir = os.environ.get("PHASE36_LEGACY_CACHE_DIR")
    if not legacy_cache_dir:
        raise RuntimeError("Set PHASE36_LEGACY_CACHE_DIR")

    module = importlib.import_module(str(specification["module"]))
    original_runner = Path(module.__file__).resolve()
    observed_runner_sha256 = sha256_file(original_runner)
    if observed_runner_sha256 != specification["runner_sha256"]:
        raise RuntimeError(
            "Historical runner hash mismatch; refusing an unfrozen comparator: "
            f"method={method}, expected={specification['runner_sha256']}, "
            f"observed={observed_runner_sha256}, path={original_runner}"
        )

    class BoundIntegrityExpander(IntegrityConstrainedSingleStepExpander):
        last_instance: "BoundIntegrityExpander | None" = None

        def __init__(self, *args: Any, **kwargs: Any) -> None:
            super().__init__(
                *args,
                legacy_cache_dir=Path(legacy_cache_dir),
                **kwargs,
            )
            type(self).last_instance = self

    original_parse_args = module.parse_args

    def integrity_parse_args():
        args = original_parse_args()
        args.claim_policy = specification["claim"]
        return args

    module.SingleStepExpander = BoundIntegrityExpander
    module.parse_args = integrity_parse_args
    module.main()

    output_dir = Path(argument_value("--output-dir"))
    summary_path = output_dir / "summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    instance = BoundIntegrityExpander.last_instance
    if instance is None:
        raise RuntimeError("Integrity expander was not constructed")
    wrapper_path = Path(__file__).resolve()
    summary["schema"] = f"dgta-phase36-integrity-{method}-summary-v1"
    summary["claim_policy"] = specification["claim"]
    summary["phase36_integrity"] = {
        "filter": INTEGRITY_FILTER,
        "route_success_definition": (
            "stock_connected_and_every_selected_action_passes_the_necessary_"
            "heavy_element_atom_source_condition"
        ),
        "cache_namespace": instance.namespace,
        "legacy_raw_cache": {
            "path": legacy_cache_dir,
            "namespace": instance.legacy_namespace,
            "reuse_scope": "raw_branch_candidates_only",
            "legacy_actions_reused": False,
        },
        "current_invocation_metrics": instance.integrity_metrics(),
        "software": {
            "wrapper": {"path": str(wrapper_path), "sha256": sha256_file(wrapper_path)},
            "original_runner": {
                "path": str(original_runner),
                "sha256": observed_runner_sha256,
                "expected_sha256": specification["runner_sha256"],
                "frozen_hash_match": True,
            },
            "integrity_expander": {
                "path": str(wrapper_path.with_name("integrity_expander.py")),
                "sha256": sha256_file(wrapper_path.with_name("integrity_expander.py")),
            },
            "single_step_expander": {
                "path": str(wrapper_path.with_name("single_step_expander.py")),
                "sha256": sha256_file(wrapper_path.with_name("single_step_expander.py")),
            },
        },
        "note": (
            "current_invocation_metrics are operational diagnostics and may exclude "
            "work completed before a resumed invocation; success/request results are "
            "fully reconstructed from per-target records."
        ),
    }
    module.atomic_json(summary_path, summary)
    print(
        json.dumps(
            {
                "phase36_wrapper": "PASS",
                "method": method,
                "summary": str(summary_path),
                "summary_sha256": sha256_file(summary_path),
                "cache_namespace": instance.namespace,
                "legacy_namespace": instance.legacy_namespace,
            },
            indent=2,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
