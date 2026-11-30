#!/usr/bin/env python3
"""Run the frozen Retro*-0 fallback with the Phase-36 integrity expander.

The historical Retro*-0 runner is imported without modification.  This wrapper
binds the integrity-constrained expander, freezes the Phase-37 claim, and adds
stage-specific provenance after the resumable runner has completed.
"""

from __future__ import annotations

import hashlib
import importlib
import json
import os
import sys
from pathlib import Path
from typing import Any

from integrity_expander import INTEGRITY_FILTER, IntegrityConstrainedSingleStepExpander


RUNNER_MODULE = "run_syntheseus_retrostar_pilot"
RUNNER_SHA256 = "1c6785edd3511edcb8e83cff5c0b9c204ed5d10a1db2317109810c2a3b29f27e"
CLAIM_POLICY = "PHASE37_INTEGRITY_CORRECTED_CONFIRMATORY500_FALLBACK"
STAGES = {"stage2": 2, "stage3": 3}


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
        raise RuntimeError(f"Missing required runner argument: {name}") from exc
    if index + 1 >= len(sys.argv):
        raise RuntimeError(f"Missing value after {name}")
    return sys.argv[index + 1]


def main() -> None:
    if len(sys.argv) < 2 or sys.argv[1] not in STAGES:
        raise SystemExit(
            "Usage: run_phase37_integrity_fallback_wrapper.py {stage2|stage3} ..."
        )
    stage_name = sys.argv.pop(1)
    stage = STAGES[stage_name]
    legacy_cache_dir = os.environ.get("PHASE37_LEGACY_CACHE_DIR")
    if not legacy_cache_dir:
        raise RuntimeError("Set PHASE37_LEGACY_CACHE_DIR")

    module = importlib.import_module(RUNNER_MODULE)
    original_runner = Path(module.__file__).resolve()
    observed_runner_sha256 = sha256_file(original_runner)
    if observed_runner_sha256 != RUNNER_SHA256:
        raise RuntimeError(
            "Historical Retro*-0 runner hash mismatch; refusing fallback run: "
            f"expected={RUNNER_SHA256}, observed={observed_runner_sha256}, "
            f"path={original_runner}"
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
        args.claim_policy = CLAIM_POLICY
        args.cache_policy = "phase37_integrity_per_stage_per_shard_cache"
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
    summary["schema"] = f"dgta-phase37-integrity-fallback-stage{stage}-summary-v1"
    summary["claim_policy"] = CLAIM_POLICY
    summary["phase37_integrity"] = {
        "stage": stage,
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
                "expected_sha256": RUNNER_SHA256,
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
            "Invocation metrics are operational diagnostics. Final route and request "
            "results are reconstructed from target-atomic records."
        ),
    }
    module.atomic_json(summary_path, summary)
    print(
        json.dumps(
            {
                "phase37_wrapper": "PASS",
                "stage": stage,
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
