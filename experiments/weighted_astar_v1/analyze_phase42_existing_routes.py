#!/usr/bin/env python3
"""CPU-only, post-hoc analysis of frozen integrity-corrected routes.

Never imports a model, search runner, torch, or syntheseus. Original results
are read-only. Cases illustrate recorded behaviour, not causal DGTA effects.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import random
import statistics
import sys
from collections import Counter
from functools import lru_cache
from pathlib import Path

from rdkit import Chem, rdBase
from phase42_route_tree_helpers import build_tree, tree_stats


SCHEMA = "dgta-phase42-existing-route-analysis-v1"
SALT = "dgta-bio-case-study-v1"
CONFIRM = "work/weighted_astar_paroutes_n5/simplified_confirm500_v1"
FULL = "work/weighted_astar_paroutes_n5/full_n5_final_v1"
CHEMBL = "work/weighted_astar_chembl1000_v1"
INPUTS = {
    "paired": (f"{CONFIRM}/phase41_branch_ablation_v1/paired_comparison.json", "47adb10ef85fe73a6759272c76e5b54b8a9506accf0ebe64d47c53f60bab3697"),
    "paired_rows": (f"{CONFIRM}/phase41_branch_ablation_v1/per_target.jsonl", "23a6a59014284548fe0f4e36742a0c6a14883f4c4070bdf5f4b24d4efa54b6e8"),
    "full_summary": (f"{FULL}/phase38_integrity_full_n5_v1/summary.json", "b322cb433f5d28dc1dc7e4ebe8ca42a4cda3815916aafa33936ed81517abf85b"),
    "full_rows": (f"{FULL}/phase38_integrity_full_n5_v1/per_target.jsonl", "1654de52988ebaa429d600774327a5ac5bfd674942257fe9e4bc708360016aaa"),
    "cascade_summary": (f"{FULL}/phase39_integrity_fallback_v1/summary.json", "33f973f56eae2a10836abc05ff52ba5c7bb8fb96a87b1b92647cc603c425b4ea"),
    "cascade_rows": (f"{FULL}/phase39_integrity_fallback_v1/per_target.jsonl", "a29e68150cafa129da7bc3a43aea871f3e19a15621286a5f7fd76b234421b580"),
    "chembl_summary": (f"{CHEMBL}/phase40_integrity_v1/summary.json", "03c23c5ccd0bce665fe7ed47ef921bd9b252d14ff62448117d54787dca4824b1"),
    "chembl_rows": (f"{CHEMBL}/phase40_integrity_v1/per_target.jsonl", "653143d39f0c066a25108d05f17ed78f003d64267c9579c29de0ced4dfe553a2"),
}
STOCK_HASHES = {"paroutes": "199ec2d9fad0638c3ae53f2ea091dcd6bf9207a938b12ae1aa9429c37dd097af",
                "chembl": "92b490c76e741212c82e177b22a89687aab0e53c4c78772aed333e540d0e38d8"}
BOUNDARIES = [
    "Exploratory post-hoc analysis; no training, model generation, search rerun or parameter selection.",
    "All frozen cohorts and outcomes are retained, including Product-only wins and failed targets.",
    "Edit source participation does not establish DGTA causality or necessity; candidate allocation and search also differ.",
    "Dual-5+5 296/500 versus Product-10 310/500 does not demonstrate Dual superiority (Holm p=0.15067520762630382).",
    "Route shape is not chemical feasibility. Atom-source passage is necessary only; routes are not experimentally validated.",
    "Cascade recovery uses additional stage budgets; it is not a same-budget comparison.",
    "Cached concurrent timings are not exclusive GPU compute or cold-start speed measurements.",
    "Only selected routes are available here; absence from a saved route is not absence from a generator or search frontier.",
]


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def require(label, actual, expected):
    if actual != expected:
        raise RuntimeError(f"{label}: actual={actual!r}, expected={expected!r}")


def receipt(path, expected=None):
    value = {"path": str(path), "sha256": sha(path)}
    if expected is not None:
        require(f"SHA256 {path}", value["sha256"], expected)
    return value


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def read_rows(path):
    with Path(path).open(encoding="utf-8") as stream:
        rows = [json.loads(line) for line in stream if line.strip()]
    ids = [r["target_id"] for r in rows]
    require(f"Unique IDs {path}", len(set(ids)), len(ids))
    return rows


def write_json(path, data):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


@lru_cache(maxsize=100000)
def molecule(smiles):
    mol = Chem.MolFromSmiles(str(smiles).strip())
    if mol is None or not mol.GetNumAtoms():
        raise ValueError(f"Invalid or empty SMILES: {smiles!r}")
    for atom in mol.GetAtoms():
        atom.SetAtomMapNum(0)
    canonical = Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True)
    counts = Counter(atom.GetAtomicNum() for atom in mol.GetAtoms() if atom.GetAtomicNum() != 1)
    return canonical, tuple(sorted(counts.items()))


def canonical(smiles):
    return molecule(smiles)[0]


def normalize_actions(result, kind):
    rows = result.get("route", []) if kind == "ordered" else (result.get("first_route") or {}).get("reactions", [])
    if not isinstance(rows, list):
        raise ValueError("Route must be an explicit list")
    actions = []
    for i, row in enumerate(rows, 1):
        metadata = row if kind == "ordered" else row.get("metadata", {})
        values = row["precursors"] if kind == "ordered" else row["reactants"]
        if not isinstance(values, list) or not values:
            raise ValueError(f"Step {i}: empty or non-list precursors")
        sources = metadata.get("sources", [])
        if not isinstance(sources, list):
            raise ValueError(f"Step {i}: sources must be a list")
        action = {"step": i, "product": canonical(row["product"]),
                  "precursors": [canonical(s) for s in values], "sources": sorted(set(sources)),
                  "candidate_rank": metadata.get("candidate_rank"),
                  "policy_probability": metadata.get("policy_probability", metadata.get("probability"))}
        if kind == "ordered":
            action["reported_stock_precursors"] = sorted(set(canonical(s) for s in row["precursors_in_stock"]))
        supplied = Counter()
        for smiles in action["precursors"]:
            supplied.update(dict(molecule(smiles)[1]))
        deficits = {str(z): n - supplied[z] for z, n in molecule(action["product"])[1] if n > supplied[z]}
        action["heavy_element_deficits_by_atomic_number"] = deficits
        actions.append(action)
    return actions


def profile(actions):
    counts = Counter()
    for action in actions:
        sources = set(action["sources"])
        label = ("edit_only" if sources == {"edit"} else "product_only" if sources == {"product"}
                 else "shared" if sources == {"edit", "product"} else "unclassified")
        counts[label] += 1
    value = {key + "_actions": counts[key] for key in ("edit_only", "product_only", "shared", "unclassified")}
    value["has_edit_only"] = counts["edit_only"] > 0
    value["has_any_edit_support"] = counts["edit_only"] + counts["shared"] > 0
    value["mixed_source"] = ((counts["edit_only"] > 0 and counts["product_only"] > 0)
                             or (counts["shared"] > 0 and counts["edit_only"] + counts["product_only"] > 0))
    return value


def stream_stock(path, queries, kind):
    """Match the original inventory policies without holding the 23M stock."""
    found = set()
    rows = invalid = 0
    with path.open(encoding="utf-8-sig", newline="") as stream:
        if kind == "chembl":
            reader = csv.DictReader(stream)
            if not reader.fieldnames or "mol" not in reader.fieldnames:
                raise ValueError("ChEMBL stock requires a mol column")
            values = ((r.get("mol") or "").strip() for r in reader)
        else:
            values = (line.strip() for line in stream)
        for value in values:
            rows += 1
            if kind == "paroutes":
                try:
                    value = canonical(value)
                except ValueError:
                    invalid += 1
                    continue
            if value in queries:
                found.add(value)
            if rows % 5000000 == 0:
                print(f"stock={kind} rows={rows} matched={len(found)}/{len(queries)}", flush=True)
    return found, {"rows_scanned": rows, "invalid_text_stock_rows": invalid,
                   "queried_molecules": len(queries), "matched_molecules": len(found),
                   "policy": "canonicalized_text" if kind == "paroutes" else "published_raw_mol_exact_membership"}


def ordered_tree(root, actions, stock):
    """Occurrence-aware AND-state replay, including saved partial routes."""
    tree = {"type": "mol", "smiles": root, "in_stock": root in stock}
    frontier = [] if root in stock else [(tree, (root,))]
    for action in actions:
        matching = [(n, lineage) for n, lineage in frontier if n["smiles"] == action["product"]]
        if not matching:
            raise ValueError(f"Disconnected or unused action {action['step']}: {action['product']}")
        frontier = [(n, line) for n, line in frontier if n["smiles"] != action["product"]]
        expected_stock = sorted(set(s for s in action["precursors"] if s in stock))
        require("Reported precursor stock membership", action["reported_stock_precursors"], expected_stock)
        for node, lineage in matching:
            if any(s in lineage for s in action["precursors"]):
                raise ValueError(f"Cycle at action {action['step']}")
            children = [{"type": "mol", "smiles": s, "in_stock": s in stock} for s in action["precursors"]]
            node["children"] = [{"type": "reaction", "smiles": action["product"] + ">>" + ".".join(action["precursors"]),
                                 "action_step": action["step"], "sources": action["sources"], "children": children}]
            frontier.extend((child, (*lineage, child["smiles"])) for child in children if not child["in_stock"])
    return tree, sorted({n["smiles"] for n, _ in frontier})


def audit_record(record, stock):
    actions = record["actions"]
    bad = [a["step"] for a in actions if a["heavy_element_deficits_by_atomic_number"]]
    if bad:
        raise ValueError(f"Necessary heavy-element condition fails at steps {bad}")
    if record["kind"] == "ordered":
        tree, unresolved = ordered_tree(record["root"], actions, stock)
        require("Saved unresolved frontier", unresolved, record["remaining_unsolved"])
        require("Success versus reconstructed frontier", record["success"], not unresolved)
        ignored = []
    else:
        # Historical Syntheseus exports can include exact identity self-loops.
        # Keep these in the action audit; exclude them explicitly from shape.
        ignored = [a["step"] for a in actions if a["precursors"] == [a["product"]]]
        retained = [a for a in actions if a["step"] not in ignored]
        tree = build_tree(record["root"], [{"product": a["product"], "reactants": a["precursors"]} for a in retained],
                          stock, replay_mode="unordered_reaction_edges")
        unresolved = []
    stats = tree_stats(tree)
    metrics = {"saved_action_count": len(actions), "tree_reaction_occurrences": stats["reaction_count"],
               "longest_linear_route": stats["lrr"], "unique_leaf_molecules": stats["nleaves"],
               "ignored_identity_steps": ignored, "unresolved_count": len(unresolved)}
    return tree, metrics


def load_record(path, row, cohort, kind="ordered", expected_raw_sha=None):
    provenance = receipt(path, expected_raw_sha)
    raw = read_json(path)
    require("Raw target identity", raw["target"]["target_id"], row["target_id"])
    result = raw["result"]
    success = result["success"] if kind == "ordered" else bool(result["success"] and (result.get("first_route") or {}).get("all_terminal_molecules_in_stock"))
    require("Raw success", success, row["success"])
    if kind == "ordered":
        requests = result["metrics"]["expansion_requests"]
        elapsed = result["metrics"]["elapsed_seconds"]
        require("Raw termination", result["termination"], row["termination"])
    else:
        requests, elapsed = result["syntheseus_model_calls"], result["elapsed_seconds"]
    require("Raw requests", requests, row.get("logical_requests", row.get("expansion_requests")))
    require("Raw elapsed", elapsed, row["elapsed_seconds"])
    actions = normalize_actions(result, kind)
    if success:
        require("Raw action count", len(actions), row["reaction_count"])
    root = canonical(raw["target"]["product_smiles"])
    if kind == "ordered":
        require("Raw result root", canonical(result["target"]), root)
        require("Raw route_reactions", result["route_reactions"], len(actions))
    return {"target_id": row["target_id"], "cohort": cohort, "kind": kind, "root": root,
            "success": success, "termination": row.get("termination"), "requests": requests,
            "elapsed_seconds": elapsed, "actions": actions, "source_profile": profile(actions),
            "remaining_unsolved": sorted(set(canonical(s) for s in result.get("remaining_unsolved", []))),
            "raw_result": provenance, "training_product_overlap": row.get("training_product_overlap")}


def quantile(values, q):
    values = sorted(values)
    if not values:
        return None
    p = (len(values) - 1) * q
    lo, hi = math.floor(p), math.ceil(p)
    return values[lo] * (hi - p) + values[hi] * (p - lo) if lo != hi else values[lo]


def distribution(values):
    return {"n": len(values), "mean": statistics.mean(values) if values else None,
            "median": quantile(values, .5), "q1": quantile(values, .25), "q3": quantile(values, .75)}


def aggregate(records):
    successes = [r for r in records if r["success"]]
    audited = [r for r in successes if r["audit"]["status"] == "PASS"]
    return {"records": len(records), "successes": len(successes), "route_audit_pass_successes": len(audited),
            "source_action_totals_on_all_saved_successes": dict(sum((Counter({k: v for k, v in r["source_profile"].items() if k.endswith("_actions")}) for r in successes), Counter())),
            "successes_with_edit_only_actions": sum(r["source_profile"]["has_edit_only"] for r in successes),
            "successes_with_any_edit_support": sum(r["source_profile"]["has_any_edit_support"] for r in successes),
            "mixed_source_successes": sum(r["source_profile"]["mixed_source"] for r in successes),
            "route_shape_on_audit_pass_successes": {key: distribution([r["route_metrics"][key] for r in audited])
                for key in ("saved_action_count", "tree_reaction_occurrences", "longest_linear_route", "unique_leaf_molecules")},
            "requests_all_targets": distribution([r["requests"] for r in records])}


def paired_quality(records, comparator, samples=2000):
    index = {(r["cohort"], r["target_id"]): r for r in records}
    common = [(r, index[(comparator, r["target_id"])]) for r in records
              if r["cohort"] == "dual" and r["success"] and index[(comparator, r["target_id"])]["success"]]
    passed = [(a, b) for a, b in common if a["audit"]["status"] == b["audit"]["status"] == "PASS"]
    edge_signature = lambda r: Counter((a["product"], tuple(sorted(a["precursors"]))) for a in r["actions"])
    output = {"common_success_targets": len(common), "quality_pairs_passing_both_audits": len(passed),
              "identical_saved_reaction_multiset_pairs": sum(edge_signature(a) == edge_signature(b) for a, b in common),
              "failed_audit_pairs_retained_in_denominator": len(common) - len(passed), "metrics": {}}
    for key in ("saved_action_count", "tree_reaction_occurrences", "longest_linear_route", "unique_leaf_molecules"):
        differences = [a["route_metrics"][key] - b["route_metrics"][key] for a, b in passed]
        rng = random.Random(42)
        boot = sorted(statistics.mean(rng.choices(differences, k=len(differences))) for _ in range(samples)) if differences else []
        output["metrics"][key] = {"dual_minus_comparator": distribution(differences),
                                  "exploratory_paired_bootstrap_95ci": [quantile(boot, .025), quantile(boot, .975)],
                                  "bootstrap_samples": samples, "seed": 42,
                                  "dual_smaller": sum(v < 0 for v in differences),
                                  "equal": sum(v == 0 for v in differences), "dual_larger": sum(v > 0 for v in differences)}
    return output


def pair_groups(rows, comparator="product"):
    groups = {k: [] for k in ("both_success", "dual_only", "comparator_only", "neither_success")}
    for r in rows:
        a, b = r["dual"]["success"], r[comparator]["success"]
        group = "both_success" if a and b else "dual_only" if a else "comparator_only" if b else "neither_success"
        groups[group].append(r["target_id"])
    return groups


def select_cases(records, groups, cascade):
    """Fixed post-hoc strata; never rank by visual appeal or chemical story."""
    by_cohort = {c: [r for r in records if r["cohort"] == c] for c in sorted({r["cohort"] for r in records})}
    pools = {}
    rules = {}
    for panel, cohort in (("A", "full_stage1"), ("B", "chembl")):
        successful = [r for r in by_cohort[cohort] if r["success"]]
        lo, hi = quantile([r["requests"] for r in successful], .25), quantile([r["requests"] for r in successful], .75)
        eligible = [r for r in successful if r["audit"]["status"] == "PASS" and 3 <= len(r["actions"]) <= 5 and lo <= r["requests"] <= hi
                    and (panel != "B" or r["training_product_overlap"] is False)]
        mixed = [r for r in eligible if r["source_profile"]["mixed_source"]]
        pools[panel] = mixed if panel == "A" or mixed else eligible
        rules[panel] = {"cohort": cohort, "reactions": [3, 5], "success_request_iqr": [lo, hi],
                        "mixed_required": panel == "A", "mixed_preferred": panel == "B",
                        "mixed_relaxed_because_empty": panel == "B" and not mixed, "training_non_overlap_required": panel == "B"}
    final_failures = {r["target_id"] for r in cascade if not r["success"]}
    failures = [r for r in by_cohort["full_stage1"] if r["target_id"] in final_failures and r["audit"]["status"] == "PASS"
                and r["actions"] and r["remaining_unsolved"]]
    timeouts = [r for r in failures if r["termination"] == "time_limit"]
    pools["C"] = timeouts or [r for r in failures if r["termination"] == "expansion_limit"]
    rules["C"] = {"final_cascade_failure": True, "partial_route_snapshot": "Stage 1, not the final fallback stage",
                  "primary_termination": "time_limit", "expansion_limit_fallback_used": not timeouts}
    for panel, cohort, ids, edit_only in (("D", "dual", set(groups["dual_only"]), True),
                                         ("E", "product", set(groups["comparator_only"]), False)):
        pools[panel] = [r for r in by_cohort[cohort] if r["target_id"] in ids and r["audit"]["status"] == "PASS"
                        and r["actions"] and (not edit_only or r["source_profile"]["has_edit_only"])]
        rules[panel] = {"cohort": cohort, "paired_stratum": "dual_only" if panel == "D" else "product_only",
                        "edit_exclusive_step_required": edit_only, "no_length_or_visual_ranking": True}
    for panel, cohort in (("F", "fallback_stage2"), ("G", "fallback_stage3")):
        pools[panel] = [r for r in by_cohort.get(cohort, []) if r["audit"]["status"] == "PASS" and r["actions"]]
        rules[panel] = {"cohort": cohort, "newly_recovered_target": True, "additional_stage_budget": True}
    cases = {}
    for panel, pool in pools.items():
        ranked = sorted(pool, key=lambda r: (hashlib.sha256(f"{SALT}|{panel}|{r['target_id']}".encode()).hexdigest(), r["target_id"]))
        cases[panel] = {"rules": rules[panel], "eligible_count": len(pool),
                        "selected": {"cohort": ranked[0]["cohort"], "target_id": ranked[0]["target_id"]} if ranked else None,
                        "status": "SELECTED" if ranked else "NO_ELIGIBLE_CASE_NO_SILENT_RELAXATION",
                        "top_five": [{"target_id": r["target_id"], "cohort": r["cohort"], "raw_result": r["raw_result"],
                                      "digest": hashlib.sha256(f"{SALT}|{panel}|{r['target_id']}".encode()).hexdigest()} for r in ranked[:5]]}
    return {"salt": SALT, "protocol": "Exploratory Phase-42 selection after cohort outcomes, before route rendering. A/B/C retain the corrected case-plan rules; D/E/F/G are new declared strata.",
            "replacement_policy": "No replacement based on drawing or desired story. Missing strata remain explicitly empty.", "panels": cases}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=Path, default=Path.cwd())
    parser.add_argument("--paroutes-stock", type=Path, default=Path("/home/lyq/deepseek/PaRoutes-main/data/n5-stock.txt"))
    parser.add_argument("--chembl-stock", type=Path)
    parser.add_argument("--output-dir", type=Path, default=Path("work/weighted_astar_route_analysis_v1/phase42_existing_routes_v1"))
    args = parser.parse_args()
    root = args.repo_root.resolve()
    resolve = lambda p: Path(p) if Path(p).is_absolute() else root / p
    output = resolve(args.output_dir)
    if output.exists() and any(output.iterdir()):
        raise RuntimeError(f"Refusing to overwrite an existing analysis: {output}. Choose a new --output-dir.")
    output.mkdir(parents=True, exist_ok=True)
    sources, documents = {}, {}
    for name, (relative, expected) in INPUTS.items():
        path = root / relative
        sources[name] = receipt(path, expected)
        documents[name] = read_rows(path) if name.endswith("rows") else read_json(path)
    paired, full, cascade, chembl = (documents[k] for k in ("paired_rows", "full_rows", "cascade_rows", "chembl_rows"))
    require("Confirmatory cohort", len(paired), 500)
    require("Full n5 cohort", len(full), 10000)
    require("ChEMBL cohort", len(chembl), 1000)
    require("Full/cascade target order", [r["target_id"] for r in full], [r["target_id"] for r in cascade])
    require("All full n5 IDs", [r["target_id"] for r in full], [f"paroutes-n5-{i:05d}" for i in range(10000)])
    require("All ChEMBL IDs", [r["target_id"] for r in chembl], [f"chembl-1000-{i:04d}" for i in range(1000)])
    groups = pair_groups(paired)
    require("All paired groups", {k: len(v) for k, v in groups.items()}, {"both_success": 262, "dual_only": 34, "comparator_only": 48, "neither_success": 156})
    for arm, expected in (("dual", 296), ("product", 310), ("edit", 172)):
        require(f"Frozen {arm} successes", sum(r[arm]["success"] for r in paired), expected)
    require("Cascade stage successes", dict(Counter(r["selected_stage"] for r in cascade if r["success"])), {1: 6851, 2: 375, 3: 260})
    require("ChEMBL successes", sum(r["success"] for r in chembl), 690)
    require("Full Stage-1 successes", sum(r["success"] for r in full), 6851)
    require("Full Stage-1 versus cascade membership", [r["success"] for r in full], [r["selected_stage"] == 1 for r in cascade])
    require("Training-overlap target IDs", [r["target_id"] for r in chembl if r["training_product_overlap"]], ["chembl-1000-0328"])
    require("ChEMBL non-overlap successes", sum(r["success"] for r in chembl if not r["training_product_overlap"]), 689)
    require("Full Stage-1 request sum", sum(r["logical_requests"] for r in full), 406194)
    require("ChEMBL request sum", sum(r["logical_requests"] for r in chembl), 29105)
    for arm, expected in (("dual", 25569), ("product", 25879), ("edit", 29303)):
        require(f"Frozen {arm} request sum", sum(r[arm]["expansion_requests"] for r in paired), expected)
    require("Cascade stage request sums", [sum(r["stage_requests"][f"stage_{s}"] for r in cascade) for s in (1, 2, 3)], [406194, 235021, 200939])
    stock_paths = {"paroutes": resolve(args.paroutes_stock), "chembl": resolve(args.chembl_stock or Path(f"{CHEMBL}/assets/origin_dict.csv"))}
    for benchmark, path in stock_paths.items():
        sources[f"{benchmark}_stock"] = receipt(path, STOCK_HASHES[benchmark])
    manifest_path = resolve(documents["paired"]["manifest"]["path"])
    sources["phase41_manifest"] = receipt(manifest_path, documents["paired"]["manifest"]["sha256"])
    # Commit the analysis rules and all frozen aggregate identities before reading raw routes.
    plan = {"schema": SCHEMA, "claim_policy": "EXPLORATORY_EXISTING_ROUTE_ANALYSIS_ONLY", "sources": sources,
            "boundaries": BOUNDARIES, "selection_salt": SALT, "bootstrap": {"samples": 2000, "seed": 42},
            "case_protocol": "A/B/C retain corrected original eligibility; D: Dual-only with Edit-exclusive step; E: Product-only counterexample; F/G: stage2/3 recovery. Hash ranking, first-five retained, no visual replacement.",
            "software": {name: receipt(Path(__file__).with_name(name)) for name in (Path(__file__).name, "phase42_route_tree_helpers.py", "PHASE42_EXISTING_ROUTE_ANALYSIS_README.md")},
            "rdkit_version": rdBase.rdkitVersion}
    write_json(output / "analysis_plan.json", plan)
    refs = {r["target_id"]: r for r in read_json(manifest_path)["reference"]["raw_records"]}
    records = []
    print("Reading existing Confirmatory-500 routes for all three arms", flush=True)
    for i, row in enumerate(paired):
        for arm in ("dual", "product", "edit"):
            path = resolve(refs[row["target_id"]]["path"]) if arm == "dual" else root / CONFIRM / "phase41_branch_ablation_v1" / arm / f"shard_{i % 6}_of_6/raw_runner/targets/{row['target_id']}.json"
            records.append(load_record(path, row[arm], arm, expected_raw_sha=refs[row["target_id"]]["sha256"] if arm == "dual" else None))
    for cohort, rows, phase in (("full_stage1", full, root / FULL / "phase38_integrity_full_n5_v1"), ("chembl", chembl, root / CHEMBL / "phase40_integrity_v1")):
        for i, row in enumerate(rows, 1):
            path = phase / "stage1" / f"shard_{row['shard']}_of_12/raw_runner/targets/{row['target_id']}.json"
            records.append(load_record(path, row, cohort))
            if i % 1000 == 0:
                print(f"read cohort={cohort} targets={i}/{len(rows)}", flush=True)
    # Source locked summaries determine fallback shard membership, not numeric target ID modulo.
    for stage, name in ((2, "retrostar_global"), (3, "retrostar_branch_conditional")):
        selected = {r["target_id"]: r for r in cascade if r["selected_stage"] == stage}
        seen = set()
        for source in documents["cascade_summary"]["sources"][f"stage{stage}"]:
            locked_path = resolve(source["path"])
            receipt(locked_path, source["sha256"])
            locked = read_json(locked_path)
            for item in locked.get("targets", []):
                target = item["target_id"]
                if target not in selected:
                    continue
                if target in seen:
                    raise RuntimeError(f"Duplicate fallback target {target}")
                seen.add(target)
                row = selected[target]
                row = {**row, "logical_requests": row["stage_requests"][f"stage_{stage}"], "elapsed_seconds": row["stage_elapsed_seconds"][f"stage_{stage}"]}
                records.append(load_record(locked_path.parent / "raw_runner/targets" / f"{target}.json", row, f"fallback_stage{stage}", "unordered"))
        require(f"Fallback stage {stage} selected route coverage", seen, set(selected))
        print(f"read fallback_stage{stage} newly recovered routes={len(seen)}", flush=True)
    # Same target identity across every saved arm/stage is checked independently of outcomes.
    roots = {}
    for record in records:
        key = record["target_id"]
        if key in roots:
            require("Cross-stage target molecule", record["root"], roots[key])
        roots[key] = record["root"]
    inventories, stock_info = {}, {}
    for benchmark in stock_paths:
        subset = [r for r in records if (r["cohort"] == "chembl") == (benchmark == "chembl")]
        queries = {r["root"] for r in subset}
        for r in subset:
            queries.update(r["remaining_unsolved"])
            for action in r["actions"]:
                queries.add(action["product"])
                queries.update(action["precursors"])
        print(f"Streaming {benchmark} inventory for {len(queries)} queried molecules", flush=True)
        inventories[benchmark], stock_info[benchmark] = stream_stock(stock_paths[benchmark], queries, benchmark)
    issues = []
    for i, record in enumerate(records, 1):
        try:
            tree, metrics = audit_record(record, inventories["chembl" if record["cohort"] == "chembl" else "paroutes"])
            record["route_metrics"] = metrics
            record["audit"] = {"status": "PASS"}
        except (ValueError, RuntimeError) as exc:
            record["audit"] = {"status": "NEEDS_REVIEW", "reason": str(exc)}
            issues.append({"cohort": record["cohort"], "target_id": record["target_id"], "raw_result": record["raw_result"], "reason": str(exc)})
        if i % 1000 == 0:
            print(f"audited routes={i}/{len(records)} issues={len(issues)}", flush=True)
    summaries = {cohort: aggregate([r for r in records if r["cohort"] == cohort]) for cohort in sorted({r["cohort"] for r in records})}
    chembl_strata = {label: aggregate([r for r in records if r["cohort"] == "chembl" and r["training_product_overlap"] == overlap])
                     for label, overlap in (("non_overlap", False), ("overlap", True))}
    stratum_profiles = {label: aggregate([r for r in records if r["cohort"] == "dual" and r["target_id"] in set(ids)]) for label, ids in groups.items()}
    selection = select_cases(records, groups, cascade)
    index = {(r["cohort"], r["target_id"]): r for r in records}
    cases = {}
    for panel, value in selection["panels"].items():
        if value["selected"] is None:
            continue
        key = value["selected"]
        record = index[(key["cohort"], key["target_id"])]
        tree, _ = audit_record(record, inventories["chembl" if record["cohort"] == "chembl" else "paroutes"])
        cases[panel] = {**record, "tree": tree}
        if panel in ("D", "E"):
            other = "product" if panel == "D" else "dual"
            cases[panel]["paired_counterpart"] = {k: v for k, v in index[(other, record["target_id"])].items() if k != "actions"}
        if panel in ("C", "F", "G"):
            cases[panel]["cascade_accounting"] = next(r for r in cascade if r["target_id"] == record["target_id"])
    summary = {"schema": SCHEMA, "status": "PASS" if not issues else "NEEDS_REVIEW", "sources": sources,
               "boundaries": BOUNDARIES, "stock_checks": stock_info, "cohorts": summaries, "chembl_training_overlap_strata": chembl_strata,
               "dual_vs_product_groups": groups, "dual_source_profiles_by_paired_stratum": stratum_profiles,
               "paired_route_quality": {f"dual_vs_{arm}": paired_quality(records, arm) for arm in ("product", "edit")},
               "cascade": {"stage1_successes": 6851, "stage2_additions": 375, "stage3_additions": 260,
                           "final_successes": 7486, "total_targets": 10000, "stage_requests": {f"stage_{s}": sum(r["stage_requests"][f"stage_{s}"] for r in cascade) for s in (1, 2, 3)}},
               "case_panels": {p: v["selected"] for p, v in selection["panels"].items()},
               "route_audit": {"records": len(records), "issues": issues, "excluded_from_shape_only": len(issues),
                               "effect_on_frozen_success_counts": "None; discrepancies require review, never silently redefine the endpoint."}}
    write_json(output / "case_selection.json", selection)
    write_json(output / "case_routes.json", {"schema": SCHEMA, "boundaries": BOUNDARIES, "cases": cases})
    with (output / "route_analysis.jsonl").open("w", encoding="utf-8", newline="\n") as stream:
        for record in records:
            compact = {k: v for k, v in record.items() if k != "actions"}
            stream.write(json.dumps(compact, ensure_ascii=False, allow_nan=False) + "\n")
    lines = ["# Existing-route analysis", "", f"Status: {summary['status']}", "", "## Cohort results", "",
             "| Cohort | Targets | Successes | Successful routes passing audit | With Edit-only steps | Mixed-source successes |",
             "|---|---:|---:|---:|---:|---:|"]
    for label, data in summaries.items():
        lines.append(f"| {label} | {data['records']} | {data['successes']} | {data['route_audit_pass_successes']} | {data['successes_with_edit_only_actions']} | {data['mixed_source_successes']} |")
    lines.extend(["", "## Dual versus Product: all paired groups", "",
                  *[f"- {name}: {len(ids)} targets" for name, ids in groups.items()], "",
                  "## Common-success route shape (exploratory)", "",
                  "| Comparison | Common successes | Both audits pass | Metric | Mean difference (Dual minus comparator) | Bootstrap 95% interval |",
                  "|---|---:|---:|---|---:|---|"])
    for comparison, value in summary["paired_route_quality"].items():
        for metric, stats in value["metrics"].items():
            lines.append(f"| {comparison} | {value['common_success_targets']} | {value['quality_pairs_passing_both_audits']} | {metric} | {stats['dual_minus_comparator']['mean']} | {stats['exploratory_paired_bootstrap_95ci']} |")
    lines.extend(["", "## Interpretation boundaries", "", *[f"- {b}" for b in BOUNDARIES], "",
                  "## Audit issues", "", f"{len(issues)} records require review. All are listed in summary.json; all original outcomes remain in the cohorts.", "",
                  "## Selected cases", "", "A/B/C: corrected original case-plan strata. D/E: paired positive and counterexample. F/G: additional-budget fallback recovery.", ""])
    for panel, entry in selection["panels"].items():
        lines.append(f"- {panel}: {entry['selected']}; eligible={entry['eligible_count']}; {entry['status']}")
    (output / "analysis_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    summary["outputs"] = {name: receipt(output / name) for name in ("analysis_plan.json", "case_selection.json", "case_routes.json", "route_analysis.jsonl", "analysis_report.md")}
    write_json(output / "summary.json", summary)
    print(json.dumps({"phase42": summary["status"], "output_dir": str(output), "route_records": len(records),
                      "audit_issues": len(issues), "case_panels": summary["case_panels"], "summary_sha256": sha(output / "summary.json")}, indent=2), flush=True)
    if issues:
        sys.exit(2)


if __name__ == "__main__":
    main()
