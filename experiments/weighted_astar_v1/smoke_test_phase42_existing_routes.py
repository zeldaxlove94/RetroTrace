#!/usr/bin/env python3
"""Real-RDKit CPU tests on synthetic route fixtures; no model/search execution."""
import contextlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import analyze_phase42_existing_routes as analysis

TEST_ROOT = (Path.cwd() / "tmp" / "phase42_cpu_tests").resolve()
TEST_ROOT.mkdir(parents=True, exist_ok=True)


def action(product, precursors, sources=("product",), stock=()):
    return {"product": product, "precursors": list(precursors), "sources": list(sources),
            "precursors_in_stock": list(stock)}


def record_for(result):
    return {"kind": "ordered", "root": "CCCC", "actions": analysis.normalize_actions(result, "ordered"),
            "remaining_unsolved": result.get("remaining_unsolved", []), "success": result["success"]}


class RouteTests(unittest.TestCase):
    def test_mixed_and_shared_sources_are_distinct(self):
        a = analysis.profile([{"sources": ["edit", "product"]}])
        self.assertFalse(a["has_edit_only"])
        self.assertFalse(a["mixed_source"])
        self.assertTrue(a["has_any_edit_support"])
        self.assertTrue(analysis.profile([{"sources": ["edit"]}, {"sources": ["product"]}])["mixed_source"])
        self.assertEqual(analysis.profile([{"sources": []}])["unclassified_actions"], 1)

    def test_element_deficit_is_rejected(self):
        result = {"success": True, "route": [action("CCCC", ["CCC"], stock=["CCC"])], "remaining_unsolved": []}
        with self.assertRaisesRegex(ValueError, "heavy-element"):
            analysis.audit_record(record_for(result), {"CCC"})

    def test_valid_route_and_partial_frontier(self):
        result = {"success": True, "route": [action("CCCC", ["CCCCO"]), action("CCCCO", ["CCCC=O"], stock=["CCCC=O"])], "remaining_unsolved": []}
        _, metrics = analysis.audit_record(record_for(result), {"CCCC=O"})
        self.assertEqual(metrics["longest_linear_route"], 2)
        partial = {"success": False, "route": result["route"][:1], "remaining_unsolved": ["CCCCO"]}
        _, metrics = analysis.audit_record(record_for(partial), {"CCCC=O"})
        self.assertEqual(metrics["unresolved_count"], 1)
        partial["remaining_unsolved"] = []
        with self.assertRaisesRegex(RuntimeError, "frontier"):
            analysis.audit_record(record_for(partial), {"CCCC=O"})

    def test_inventory_disagreement_is_rejected(self):
        result = {"success": True, "route": [action("CCCC", ["CCCCO"], stock=[])], "remaining_unsolved": []}
        with self.assertRaisesRegex(RuntimeError, "stock membership"):
            analysis.audit_record(record_for(result), {"CCCCO"})

    def test_cycles_and_disconnected_actions(self):
        cycle = {"success": True, "route": [action("CCCC", ["CCCC"])], "remaining_unsolved": []}
        with self.assertRaisesRegex(ValueError, "Cycle"):
            analysis.audit_record(record_for(cycle), set())
        extra = {"success": True, "route": [action("CCCO", ["CCCC=O"], stock=["CCCC=O"])], "remaining_unsolved": []}
        with self.assertRaisesRegex(ValueError, "Disconnected"):
            analysis.audit_record(record_for(extra), {"CCCC=O"})

    def test_reintroduced_molecule_preserves_occurrences(self):
        # CCO is solved, then reintroduced through a different branch and solved
        # with a different action. A global product->action map loses this history.
        result = {"success": True, "remaining_unsolved": [], "route": [
            action("CCCC", ["CCO", "CCC"]), action("CCO", ["CC=O"], stock=["CC=O"]),
            action("CCC", ["CCO", "C"], stock=["C"]), action("CCO", ["CC(=O)O"], stock=["CC(=O)O"])]}
        _, metrics = analysis.audit_record(record_for(result), {"CC=O", "C", "CC(=O)O"})
        self.assertEqual(metrics["tree_reaction_occurrences"], 4)
        self.assertEqual(metrics["longest_linear_route"], 3)

    def test_unordered_edges_and_explicit_identity_exclusion(self):
        result = {"first_route": {"reactions": [
            {"product": "CCCCO", "reactants": ["CCCC=O"], "metadata": {"sources": ["edit"]}},
            {"product": "CCCC", "reactants": ["CCCC"], "metadata": {}},
            {"product": "CCCC", "reactants": ["CCCCO"], "metadata": {"sources": ["product"]}}]}}
        record = {"kind": "unordered", "root": "CCCC", "success": True, "actions": analysis.normalize_actions(result, "unordered")}
        _, metrics = analysis.audit_record(record, {"CCCC=O"})
        self.assertEqual(metrics["saved_action_count"], 3)
        self.assertEqual(metrics["ignored_identity_steps"], [2])
        self.assertEqual(metrics["tree_reaction_occurrences"], 2)

    def test_stock_csv_preserves_published_raw_strings(self):
        with tempfile.TemporaryDirectory(prefix="phase42_stock_", dir=TEST_ROOT) as temp:
            assert Path(temp).resolve().parent == TEST_ROOT
            path = Path(temp) / "inventory.csv"
            path.write_text("mol\nOCC\nCCCC=O\n", encoding="utf-8")
            found, info = analysis.stream_stock(path, {"CCO", "OCC", "CCCC=O"}, "chembl")
            self.assertEqual(found, {"OCC", "CCCC=O"})
            self.assertEqual(info["rows_scanned"], 2)
            text = Path(temp) / "inventory.txt"
            text.write_text("OCC\nCCCC=O\n", encoding="utf-8")
            found, _ = analysis.stream_stock(text, {"CCO", "OCC"}, "paroutes")
            self.assertEqual(found, {"CCO"})

    def test_empty_smiles_rejected(self):
        with self.assertRaises(ValueError):
            analysis.canonical("")

    def test_all_outcome_groups_are_retained(self):
        rows = [{"target_id": str(i), "dual": {"success": a}, "product": {"success": b}}
                for i, (a, b) in enumerate(((True, True), (True, False), (False, True), (False, False)))]
        self.assertEqual({k: len(v) for k, v in analysis.pair_groups(rows).items()},
                         {"both_success": 1, "dual_only": 1, "comparator_only": 1, "neither_success": 1})

    def test_empty_case_strata_are_not_silently_relaxed(self):
        def item(cohort, target, success=True):
            return {"cohort": cohort, "target_id": target, "success": success,
                    "requests": 5, "audit": {"status": "PASS"}, "actions": [1, 2, 3],
                    "source_profile": analysis.profile([{"sources": ["product"]}] * 3),
                    "training_product_overlap": False, "raw_result": {"path": target},
                    "termination": "success" if success else "expansion_limit",
                    "remaining_unsolved": [] if success else ["CCCC"]}
        records = [item("full_stage1", "p1"), item("full_stage1", "p2", False),
                   item("chembl", "c1"), item("dual", "p3"), item("product", "p4")]
        selected = analysis.select_cases(records, {"dual_only": ["p3"], "comparator_only": ["p4"]},
                                         [{"target_id": "p2", "success": False}])
        panels = selected["panels"]
        self.assertIsNone(panels["A"]["selected"])
        self.assertIsNone(panels["D"]["selected"])
        self.assertTrue(panels["B"]["rules"]["mixed_relaxed_because_empty"])
        self.assertTrue(panels["C"]["rules"]["expansion_limit_fallback_used"])
        self.assertEqual(selected, analysis.select_cases(list(reversed(records)),
                         {"dual_only": ["p3"], "comparator_only": ["p4"]}, [{"target_id": "p2", "success": False}]))

    def test_failed_route_audit_keeps_frozen_success_count(self):
        record = {"success": True, "requests": 5, "audit": {"status": "NEEDS_REVIEW"},
                  "source_profile": analysis.profile([{"sources": ["product"]}])}
        summary = analysis.aggregate([record])
        self.assertEqual(summary["successes"], 1)
        self.assertEqual(summary["route_audit_pass_successes"], 0)
        self.assertEqual(summary["route_shape_on_audit_pass_successes"]["saved_action_count"]["n"], 0)

    def test_complete_frozen_size_pipeline_and_immutable_outputs(self):
        """13,135 saved records, full output generation, cases and negative result."""
        with tempfile.TemporaryDirectory(prefix="phase42_e2e_", dir=TEST_ROOT) as temp:
            root = Path(temp).resolve()
            assert root.parent == TEST_ROOT

            def save(relative, data, rows=False):
                path = root / relative
                path.parent.mkdir(parents=True, exist_ok=True)
                text = "".join(json.dumps(r) + "\n" for r in data) if rows else json.dumps(data)
                path.write_text(text, encoding="utf-8")
                return {"path": str(relative), "sha256": analysis.sha(path)}

            def outcome(target, success, shard=None, requests=3):
                value = {"target_id": target, "success": success, "termination": "success" if success else "time_limit",
                         "elapsed_seconds": 2., "expansion_requests": requests, "logical_requests": requests,
                         "reaction_count": 3 if success else None}
                if shard is not None:
                    value["shard"] = shard
                return value

            def detail(row, arm="dual", unordered=False):
                route = [action("CCCC", ["CCCCO"], ("product",)),
                         action("CCCCO", ["CCCC=O"], ("edit", "product")),
                         action("CCCC=O", ["CCCC(=O)O"], ("edit",), ("CCCC(=O)O",))]
                if arm != "dual":
                    for a in route:
                        a["sources"] = [arm]
                if not row["success"]:
                    route = route[:2]
                result = {"success": row["success"], "target": "CCCC", "route": route, "route_reactions": len(route),
                          "remaining_unsolved": [] if row["success"] else ["CCCC=O"], "termination": row["termination"],
                          "metrics": {"expansion_requests": row["expansion_requests"], "elapsed_seconds": 2.}}
                if unordered:
                    result = {"success": True, "syntheseus_model_calls": row["expansion_requests"], "elapsed_seconds": 2., "first_route": {
                        "all_terminal_molecules_in_stock": True, "reactions": [
                            {"product": a["product"], "reactants": a["precursors"], "metadata": {"sources": a["sources"]}} for a in reversed(route)]}}
                return {"target": {"target_id": row["target_id"], "product_smiles": "CCCC"}, "result": result}

            paired, raw_refs = [], []
            def requests_at(total, count, position):
                return total // count + int(position < total % count)
            for i in range(500):
                target = f"paroutes-n5-{1005 + i:05d}"
                row = {"target_id": target}
                for arm, success in (("dual", i < 296), ("product", i < 262 or 296 <= i < 344),
                                     ("edit", i < 161 or 344 <= i < 355)):
                    row[arm] = outcome(target, success, requests=requests_at({"dual": 25569, "product": 25879, "edit": 29303}[arm], 500, i))
                    location = f"{analysis.CONFIRM}/phase41_branch_ablation_v1/{arm}/shard_{i % 6}_of_6/raw_runner/targets/{target}.json"
                    ref = save(location, detail(row[arm], arm))
                    if arm == "dual":
                        raw_refs.append({"target_id": target, **ref})
                paired.append(row)
            manifest = save("fixture_manifest.json", {"reference": {"raw_records": raw_refs}})
            paired_doc = {"manifest": manifest}
            full, cascade = [], []
            locked_rows = {s: [[] for _ in range(12)] for s in (2, 3)}
            for i in range(10000):
                target = f"paroutes-n5-{i:05d}"
                row = outcome(target, i < 6851, i % 12, requests=requests_at(406194, 10000, i))
                full.append(row)
                save(f"{analysis.FULL}/phase38_integrity_full_n5_v1/stage1/shard_{i % 12}_of_12/raw_runner/targets/{target}.json", detail(row))
                stage = 1 if i < 6851 else 2 if i < 7226 else 3 if i < 7486 else None
                stage_requests = {"stage_1": row["logical_requests"],
                                  "stage_2": requests_at(235021, 3149, i - 6851) if i >= 6851 else 0,
                                  "stage_3": requests_at(200939, 2774, i - 7226) if i >= 7226 else 0}
                cascade.append({"target_id": target, "success": stage is not None, "selected_stage": stage,
                                "reaction_count": 3 if stage else None,
                                "stage_requests": stage_requests,
                                "stage_elapsed_seconds": {f"stage_{s}": 2. for s in (1, 2, 3)}})
                if stage in (2, 3):
                    name = "retrostar_global" if stage == 2 else "retrostar_branch_conditional"
                    base = f"{analysis.FULL}/phase39_integrity_fallback_v1/{name}/shard_{i % 12}_of_12"
                    locked_rows[stage][i % 12].append({"target_id": target})
                    save(base + f"/raw_runner/targets/{target}.json", detail(outcome(target, True, requests=stage_requests[f"stage_{stage}"]), unordered=True))
            cascade_doc = {"sources": {}}
            for stage in (2, 3):
                name = "retrostar_global" if stage == 2 else "retrostar_branch_conditional"
                cascade_doc["sources"][f"stage{stage}"] = [save(f"{analysis.FULL}/phase39_integrity_fallback_v1/{name}/shard_{shard}_of_12/locked_summary.json", {"targets": rows}) for shard, rows in enumerate(locked_rows[stage])]
            chembl = []
            for i in range(1000):
                target = f"chembl-1000-{i:04d}"
                row = {**outcome(target, i < 690, i % 12, requests=requests_at(29105, 1000, i)), "training_product_overlap": i == 328}
                chembl.append(row)
                save(f"{analysis.CHEMBL}/phase40_integrity_v1/stage1/shard_{i % 12}_of_12/raw_runner/targets/{target}.json", detail(row))
            data = {"paired": paired_doc, "paired_rows": paired, "full_summary": {}, "full_rows": full,
                    "cascade_summary": cascade_doc, "cascade_rows": cascade, "chembl_summary": {}, "chembl_rows": chembl}
            inputs = {}
            for name, obj in data.items():
                ref = save(f"inputs/{name}.jsonl" if name.endswith("rows") else f"inputs/{name}.json", obj, name.endswith("rows"))
                inputs[name] = (ref["path"], ref["sha256"])
            stocks = {}
            for kind, value in (("paroutes", "CCCC(=O)O\n"), ("chembl", "mol\nCCCC(=O)O\n")):
                path = root / f"{kind}.stock"
                path.write_text(value, encoding="utf-8")
                stocks[kind] = path
            argv = ["phase42", "--repo-root", str(root), "--paroutes-stock", str(stocks["paroutes"]),
                    "--chembl-stock", str(stocks["chembl"]), "--output-dir", "results"]
            with patch.object(analysis, "INPUTS", inputs), patch.object(analysis, "STOCK_HASHES", {k: analysis.sha(p) for k, p in stocks.items()}), patch.object(sys, "argv", argv), contextlib.redirect_stdout(io.StringIO()):
                analysis.main()
                result = analysis.read_json(root / "results/summary.json")
                self.assertEqual(result["status"], "PASS")
                self.assertEqual(result["route_audit"]["records"], 13135)
                self.assertEqual(result["paired_route_quality"]["dual_vs_product"]["common_success_targets"], 262)
                self.assertEqual(result["paired_route_quality"]["dual_vs_edit"]["common_success_targets"], 161)
                self.assertEqual(result["dual_source_profiles_by_paired_stratum"]["dual_only"]["successes_with_edit_only_actions"], 34)
                self.assertEqual(result["cohorts"]["product"]["successes"], 310)
                self.assertEqual(result["cohorts"]["fallback_stage3"]["successes"], 260)
                selected = analysis.read_json(root / "results/case_selection.json")
                self.assertEqual(set(selected["panels"]), set("ABCDEFG"))
                self.assertTrue(all(v["selected"] is not None for v in selected["panels"].values()))
                self.assertNotEqual(result["case_panels"]["B"]["target_id"], "chembl-1000-0328")
                cases = analysis.read_json(root / "results/case_routes.json")
                self.assertEqual(cases["cases"]["E"]["paired_counterpart"]["success"], False)
                self.assertEqual(cases["cases"]["C"]["success"], False)
                for ref in result["outputs"].values():
                    self.assertEqual(analysis.sha(ref["path"]), ref["sha256"])
                before = analysis.sha(root / "results/summary.json")
                with self.assertRaisesRegex(RuntimeError, "overwrite"):
                    analysis.main()
                self.assertEqual(analysis.sha(root / "results/summary.json"), before)


if __name__ == "__main__":
    unittest.main(verbosity=2)
