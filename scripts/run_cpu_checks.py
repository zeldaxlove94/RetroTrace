"""Run production CPU regressions without neural weights, CUDA or network access."""
import argparse
import ast
import os
from pathlib import Path
import runpy
import subprocess
import sys
import types

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "experiments/weighted_astar_v1"


def and_core():
    # Bind the real chemistry function without importing neural model loaders.
    # The actual production WeightedAStar and original core smoke are unchanged.
    from rdkit import Chem
    stub = types.ModuleType("single_step_expander")
    stub.Chem = Chem
    tree = ast.parse((SOURCE / "single_step_expander.py").read_text(encoding="utf-8"))
    function = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "canonical_molecule")
    exec(compile(ast.Module(body=[function], type_ignores=[]), str(SOURCE / "single_step_expander.py"), "exec"), stub.__dict__)
    sys.modules["single_step_expander"] = stub
    sys.path.insert(0, str(SOURCE))
    runpy.run_path(str(SOURCE / "smoke_test_core.py"), run_name="__main__")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--and-core-only", action="store_true")
    args = p.parse_args()
    if args.and_core_only:
        and_core()
        return
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", PYTHONDONTWRITEBYTECODE="1")
    commands = [
        [sys.executable, str(ROOT / "scripts/verify_source_manifest.py")],
        [sys.executable, str(ROOT / "scripts/report_frozen_results.py")],
        [sys.executable, str(Path(__file__).resolve()), "--and-core-only"],
        [sys.executable, str(SOURCE / "smoke_test_phase35_element_conservation.py")],
        [sys.executable, str(SOURCE / "smoke_test_phase42_existing_routes.py")],
        [sys.executable, str(SOURCE / "smoke_test_phase42_review2_normalization.py")],
    ]
    for command in commands:
        subprocess.run(command, cwd=ROOT, env=env, check=True)
    print("PASS: CPU AND semantics, budget/cycle guards, element-source and route-witness regressions")


if __name__ == "__main__":
    main()
