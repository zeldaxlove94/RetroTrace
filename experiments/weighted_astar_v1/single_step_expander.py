#!/usr/bin/env python
"""Label-free DGTA dual-branch single-step expansion for route search."""
from __future__ import annotations

import hashlib
import json
import math
import os
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RERANKER_ROOT = ROOT / "experiments" / "reranker_v1"
for import_path in (ROOT, RERANKER_ROOT):
    if str(import_path) not in sys.path:
        sys.path.insert(0, str(import_path))

import torch
from peft import PeftModel
from rdkit import Chem, RDLogger
from transformers import AutoTokenizer

from build_reranker_features import branch_features, finite, mol_features
from generate_completion_candidates import (
    load_model,
    minimally_parse_output,
    transition_scores,
)
from prepare_dgta_predicted_completion import (
    action_from_bond,
    confidence_features,
)
from prepare_dgta_retro_v2_sft import SYSTEM_PROMPT, edit_prompt, product_prompt
from ranking_policies import generator_branch_balanced_probabilities
from train_candidate_reranker import Reranker
from train_dgta_retro_v2_typed import (
    DGTARetroV2Typed,
    collate,
    reaction_graph,
    structured_bond_predictions,
)


def canonical_molecule(smiles: str) -> str:
    mol = Chem.MolFromSmiles(str(smiles).strip())
    if mol is None or mol.GetNumAtoms() == 0:
        return ""
    for atom in mol.GetAtoms():
        atom.SetAtomMapNum(0)
    return Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True)


def mapped_product(canonical: str) -> str:
    mol = Chem.MolFromSmiles(canonical)
    if mol is None:
        raise ValueError(f"Invalid canonical product: {canonical}")
    for index, atom in enumerate(mol.GetAtoms(), 1):
        atom.SetAtomMapNum(index)
    return Chem.MolToSmiles(mol, canonical=False, isomericSmiles=True)


def canonical_precursors(text: str) -> str:
    value = str(text).strip()
    if not value or ">>" in value:
        return ""
    components = []
    for part in value.split("."):
        canonical = canonical_molecule(part)
        if not canonical:
            return ""
        components.append(canonical)
    return ".".join(sorted(components))


def stable_hash(value: dict) -> str:
    payload = json.dumps(value, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode()).hexdigest()


def policy_probabilities(
    scores: torch.Tensor,
    candidate_rows: list[dict],
    probability_mode: str,
    branch_mode: str,
) -> tuple[torch.Tensor, list[dict[str, float]], dict[str, float]]:
    """Convert reranker scores to a normalized action distribution.

    branch_balanced first normalizes scores within each generator branch, then
    mixes the active branch distributions uniformly. branch_conditional_max
    uses the best within-branch probability as a search score, avoiding a
    repeated branch-prior penalty along long routes.
    """
    if scores.ndim != 1 or scores.numel() != len(candidate_rows):
        raise ValueError("scores and candidate_rows must be aligned 1-D values")
    if probability_mode == "global_softmax":
        probabilities = torch.softmax(scores, dim=0)
        components = [
            {"global": float(probabilities[index])}
            for index in range(len(candidate_rows))
        ]
        return probabilities, components, {"global": 1.0}
    if probability_mode not in {"branch_balanced", "branch_conditional_max"}:
        raise ValueError(
            "probability_mode must be one of: global_softmax, branch_balanced, "
            "branch_conditional_max"
        )

    configured_branches = {
        "dual": ("edit", "product"),
        "edit": ("edit",),
        "product": ("product",),
    }[branch_mode]
    active_branches = [
        branch
        for branch in configured_branches
        if any(branch in row["sources"] for row in candidate_rows)
    ]
    if not active_branches:
        raise RuntimeError("No active candidate branch is available for normalization")

    branch_weights = (
        {branch: 1.0 / len(active_branches) for branch in active_branches}
        if probability_mode == "branch_balanced"
        else {branch: 1.0 for branch in active_branches}
    )
    probabilities = torch.zeros_like(scores)
    components: list[dict[str, float]] = [dict() for _ in candidate_rows]
    for branch in active_branches:
        indices = [
            index
            for index, row in enumerate(candidate_rows)
            if branch in row["sources"]
        ]
        local = torch.softmax(scores[indices], dim=0)
        contributions = local * branch_weights[branch]
        if probability_mode == "branch_balanced":
            probabilities[indices] += contributions
        else:
            probabilities[indices] = torch.maximum(
                probabilities[indices], contributions
            )
        for index, contribution in zip(indices, contributions.tolist()):
            components[index][branch] = float(contribution)

    total = float(probabilities.sum())
    if not math.isfinite(total):
        raise RuntimeError(f"Invalid branch probability sum: {total}")
    if probability_mode == "branch_balanced" and abs(total - 1.0) > 1e-5:
        raise RuntimeError(f"Invalid branch-balanced probability sum: {total}")
    return probabilities, components, branch_weights


def atomic_json(path: Path, value: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=path.name + ".", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            json.dump(value, stream, indent=2)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


class ExpansionCache:
    def __init__(self, root: Path, namespace: str):
        self.root = Path(root) / namespace

    def path(self, canonical_product: str) -> Path:
        digest = hashlib.sha256(canonical_product.encode()).hexdigest()
        return self.root / digest[:2] / f"{digest}.json"

    def get(self, canonical_product: str) -> dict | None:
        path = self.path(canonical_product)
        if not path.exists():
            return None
        value = json.loads(path.read_text(encoding="utf-8"))
        if value.get("canonical_product") != canonical_product:
            raise RuntimeError(f"Cache key collision or corrupt cache: {path}")
        value["cache_hit"] = True
        return value

    def put(self, canonical_product: str, value: dict):
        atomic_json(self.path(canonical_product), value)


class SingleStepExpander:
    def __init__(
        self,
        manifest_path: Path,
        cache_dir: Path,
        device: str = "cuda:0",
        atom_threshold: float = 0.85,
        candidates_per_branch: int = 5,
        num_beams: int = 5,
        max_input_length: int = 1024,
        max_new_tokens: int = 256,
        branch_mode: str = "dual",
        probability_mode: str = "global_softmax",
        ranking_mode: str = "learned_reranker",
    ):
        if not torch.cuda.is_available() or not device.startswith("cuda"):
            raise RuntimeError("The DGTA completion expander requires CUDA")
        self.device = torch.device(device)
        self.atom_threshold = float(atom_threshold)
        self.candidates_per_branch = int(candidates_per_branch)
        self.num_beams = int(num_beams)
        self.max_input_length = int(max_input_length)
        self.max_new_tokens = int(max_new_tokens)
        self.branch_mode = str(branch_mode)
        self.probability_mode = str(probability_mode)
        self.ranking_mode = str(ranking_mode)
        if not 0 < self.atom_threshold < 1:
            raise ValueError("atom_threshold must be in (0, 1)")
        if self.num_beams < self.candidates_per_branch:
            raise ValueError("num_beams must be >= candidates_per_branch")
        if self.branch_mode not in {"dual", "product", "edit"}:
            raise ValueError("branch_mode must be one of: dual, product, edit")
        if self.probability_mode not in {
            "global_softmax",
            "branch_balanced",
            "branch_conditional_max",
        }:
            raise ValueError(
                "probability_mode must be one of: global_softmax, "
                "branch_balanced, branch_conditional_max"
            )
        if self.ranking_mode not in {"learned_reranker", "generator_score"}:
            raise ValueError(
                "ranking_mode must be one of: learned_reranker, generator_score"
            )
        if (
            self.ranking_mode == "generator_score"
            and self.probability_mode != "branch_balanced"
        ):
            raise ValueError(
                "generator_score ranking requires probability_mode=branch_balanced"
            )

        self.manifest_path = Path(manifest_path)
        self.manifest = json.loads(self.manifest_path.read_text(encoding="utf-8"))
        if self.manifest.get("schema") != "dgta-weighted-astar-model-manifest-v1":
            raise ValueError("Unsupported model manifest")
        self.asset_paths = {
            key: Path(value["path"])
            for key, value in self.manifest["assets"].items()
        }
        for name, path in self.asset_paths.items():
            if not path.exists():
                raise FileNotFoundError(f"Manifest asset missing ({name}): {path}")
        self.generation_config = {
            "atom_threshold": self.atom_threshold,
            "candidates_per_branch": self.candidates_per_branch,
            "num_beams": self.num_beams,
            "max_input_length": self.max_input_length,
            "max_new_tokens": self.max_new_tokens,
            "decoding": "deterministic_beam_search",
            "branch_mode": self.branch_mode,
            "probability_mode": self.probability_mode,
            "ranking_mode": self.ranking_mode,
            "branch_prior": (
                {"global": 1.0}
                if self.probability_mode == "global_softmax"
                else (
                    {"edit": 1.0, "product": 1.0}
                    if self.branch_mode == "dual"
                    and self.probability_mode == "branch_conditional_max"
                    else (
                        {"edit": 0.5, "product": 0.5}
                        if self.branch_mode == "dual"
                        else {self.branch_mode: 1.0}
                    )
                )
            ),
            "probability_interpretation": (
                "equal_branch_mixture_of_generator_sequence_score_softmaxes"
                if self.ranking_mode == "generator_score"
                else (
                    "best_within_branch_search_score_not_global_probability"
                    if self.probability_mode == "branch_conditional_max"
                    else "globally_normalized_probability"
                )
            ),
        }
        self.namespace = stable_hash(
            {
                "manifest_fingerprint": self.manifest["fingerprint"],
                "generation": self.generation_config,
            }
        )
        self.cache = ExpansionCache(cache_dir, self.namespace)
        self.cache_hits = 0
        self.model_calls = 0
        RDLogger.DisableLog("rdApp.error")
        self._load_models()

    def _load_models(self):
        dgta_checkpoint = torch.load(
            self.asset_paths["dgta_checkpoint"], map_location="cpu", weights_only=False
        )
        config = dgta_checkpoint["config"]
        self.dgta = DGTARetroV2Typed(
            dgta_checkpoint["in_dim"],
            dgta_checkpoint["edge_dim"],
            int(config["hidden_dim"]),
            int(config["layers"]),
            int(dgta_checkpoint["classes"]),
            float(config["dropout"]),
        ).to(self.device)
        self.dgta.load_state_dict(dgta_checkpoint["model"])
        self.dgta.eval()

        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        base_path = str(self.asset_paths["base_model"])
        self.tokenizer = AutoTokenizer.from_pretrained(base_path, use_fast=True)
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.tokenizer.padding_side = "left"
        self.tokenizer.truncation_side = "left"
        base_model = load_model(base_path, dtype)
        self.completion = PeftModel.from_pretrained(
            base_model,
            str(self.asset_paths["edit_adapter"]),
            adapter_name="edit",
        )
        self.completion.load_adapter(
            str(self.asset_paths["product_adapter"]), adapter_name="product"
        )
        self.completion.to(self.device)
        self.completion.eval()

        self.reranker = None
        self.feature_names = None
        self.reranker_mean = None
        self.reranker_std = None
        if self.ranking_mode == "learned_reranker":
            checkpoint = torch.load(
                self.asset_paths["reranker_checkpoint"],
                map_location="cpu",
                weights_only=False,
            )
            reranker_config = checkpoint["config"]
            self.feature_names = list(checkpoint["feature_names"])
            self.reranker_mean = checkpoint["mean"].float().cpu()
            self.reranker_std = checkpoint["std"].float().cpu()
            self.reranker = Reranker(
                len(self.feature_names),
                int(reranker_config["hidden_dim"]),
                float(reranker_config["dropout"]),
            )
            self.reranker.load_state_dict(checkpoint["model"])
            self.reranker.eval()

    @torch.inference_mode()
    def _dgta_prediction(self, canonical: str, mapped: str) -> dict:
        row = {"product_smiles": canonical, "mapped_product_smiles": mapped}
        graph = reaction_graph(row)
        if graph is None:
            raise RuntimeError(f"DGTA graph construction failed: {canonical}")
        batch = {
            key: value.to(self.device)
            for key, value in collate([(graph, 0)]).items()
        }
        output = self.dgta(batch)
        bond_prediction, count_prediction = structured_bond_predictions(
            output["bond"], output["count"], batch["bond_batch"]
        )
        mol = Chem.MolFromSmiles(mapped)
        if mol is None or mol.GetNumBonds() != bond_prediction.numel():
            raise RuntimeError(f"DGTA bond alignment failed: {canonical}")
        actions = []
        endpoints = set()
        for bond, class_index in zip(mol.GetBonds(), bond_prediction.cpu().tolist()):
            result = action_from_bond(row, bond, int(class_index))
            if result is not None:
                action, pair = result
                actions.append(action)
                endpoints.update(pair)
        atom_probabilities = output["atom"].sigmoid().detach().float().cpu()
        centers = set(endpoints)
        for atom, probability in zip(mol.GetAtoms(), atom_probabilities.tolist()):
            if probability >= self.atom_threshold:
                centers.add(int(atom.GetAtomMapNum()))
        features = confidence_features(
            {
                "atom": output["atom"],
                "bond": output["bond"],
                "count": output["count"],
                "template": output["template"],
            },
            torch.ones(output["atom"].shape[0], dtype=torch.bool, device=self.device),
            torch.ones(output["bond"].shape[0], dtype=torch.bool, device=self.device),
            int(count_prediction[0]),
            self.atom_threshold,
        )
        return {
            "predicted_actions": sorted(set(actions)),
            "predicted_center_atom_maps": sorted(centers),
            "predicted_edit_count": int(count_prediction[0]),
            "confidence_features": features,
        }

    def _prompt(self, canonical: str, mapped: str, dgta: dict, branch: str) -> str:
        row = {
            "product_smiles": canonical,
            "mapped_product_smiles": mapped,
            "reaction_center_atom_maps": dgta["predicted_center_atom_maps"],
        }
        user = (
            edit_prompt(row, dgta["predicted_actions"])
            if branch == "edit"
            else product_prompt(row)
        )
        return self.tokenizer.apply_chat_template(
            [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user},
            ],
            tokenize=False,
            add_generation_prompt=True,
        )

    @torch.inference_mode()
    def _generate_branch(
        self, canonical: str, mapped: str, dgta: dict, branch: str
    ) -> list[dict]:
        self.completion.set_adapter(branch)
        prompt = self._prompt(canonical, mapped, dgta, branch)
        encoded = self.tokenizer(
            [prompt],
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=self.max_input_length,
            add_special_tokens=False,
        ).to(self.device)
        generated = self.completion.generate(
            **encoded,
            do_sample=False,
            num_beams=self.num_beams,
            num_return_sequences=self.candidates_per_branch,
            return_dict_in_generate=True,
            output_scores=True,
            early_stopping=True,
            max_new_tokens=self.max_new_tokens,
            pad_token_id=self.tokenizer.pad_token_id,
            eos_token_id=self.tokenizer.eos_token_id,
        )
        prompt_length = encoded["input_ids"].shape[1]
        new_tokens = generated.sequences[:, prompt_length:]
        decoded = self.tokenizer.batch_decode(new_tokens, skip_special_tokens=True)
        token_scores = transition_scores(self.completion, generated).detach().float().cpu()
        sequence_scores = getattr(generated, "sequences_scores", None)
        if sequence_scores is not None:
            sequence_scores = sequence_scores.detach().float().cpu().tolist()
        candidates = []
        for index, prediction in enumerate(decoded):
            parsed = minimally_parse_output(prediction)
            canonical_output = canonical_precursors(parsed)
            ids = new_tokens[index].detach().cpu()
            valid_mask = ids != self.tokenizer.pad_token_id
            scores = token_scores[index]
            usable = min(scores.numel(), valid_mask.numel())
            selected = scores[:usable][valid_mask[:usable]]
            sum_logprob = float(selected.sum()) if selected.numel() else 0.0
            output_tokens = int(valid_mask.sum())
            candidates.append(
                {
                    "rank": index + 1,
                    "prediction": prediction,
                    "parsed_prediction": parsed,
                    "canonical": canonical_output,
                    "valid": bool(canonical_output),
                    "sequence_score": (
                        float(sequence_scores[index])
                        if sequence_scores is not None
                        else None
                    ),
                    "sum_logprob": sum_logprob,
                    "mean_logprob": sum_logprob / max(output_tokens, 1),
                    "output_tokens": output_tokens,
                }
            )
        return candidates

    @torch.inference_mode()
    def _rerank(
        self,
        product: str,
        dgta_features: dict,
        edit_candidates: list[dict],
        product_candidates: list[dict],
    ) -> list[dict]:
        canonicals = sorted(
            {
                item["canonical"]
                for item in [*edit_candidates, *product_candidates]
                if item.get("canonical")
            }
        )
        if not canonicals:
            return []
        product_chem = mol_features(product)
        dgta = {
            f"dgta_{key}": finite(value) for key, value in dgta_features.items()
        }
        candidate_rows = []
        feature_rows = []
        for canonical in canonicals:
            # A model completion can occasionally survive component-wise
            # canonicalization but fail when RDKit reparses the combined
            # precursor string (for example, an inconsistent fused-ring
            # aromatic representation).  Such a value cannot become a valid
            # search action, so reject that candidate instead of aborting the
            # entire target and shard.
            try:
                candidate_chem = mol_features(canonical)
            except ValueError:
                continue
            features = {}
            features.update(branch_features("edit", edit_candidates, canonical))
            features.update(branch_features("product", product_candidates, canonical))
            features["cross_branch_support"] = (
                features["edit_present"] * features["product_present"]
            )
            for key, value in candidate_chem.items():
                features[f"candidate_{key}"] = value
                features[f"candidate_minus_product_{key}"] = value - product_chem[key]
                features[f"absolute_candidate_minus_product_{key}"] = abs(
                    value - product_chem[key]
                )
            features.update(dgta)
            if self.feature_names is not None and sorted(features) != sorted(
                self.feature_names
            ):
                missing = sorted(set(self.feature_names) - set(features))
                extra = sorted(set(features) - set(self.feature_names))
                raise RuntimeError(
                    f"Reranker feature mismatch; missing={missing}, extra={extra}"
                )
            feature_rows.append(features)
            candidate_rows.append(
                {
                    "canonical_precursors": canonical,
                    "precursors": canonical.split("."),
                    "sources": [
                        branch
                        for branch in ("edit", "product")
                        if features[f"{branch}_present"]
                    ],
                    "branch_ranks": {
                        "edit": int(features["edit_rank"])
                        if features["edit_present"]
                        else None,
                        "product": int(features["product_rank"])
                        if features["product_present"]
                        else None,
                    },
                    "cross_branch_support": bool(features["cross_branch_support"]),
                    "self_reproducing": product in canonical.split("."),
                }
            )
        if not candidate_rows:
            return []
        generator_score_components: list[dict[str, float]] = [
            dict() for _ in candidate_rows
        ]
        if self.ranking_mode == "learned_reranker":
            if (
                self.reranker is None
                or self.reranker_mean is None
                or self.reranker_std is None
            ):
                raise RuntimeError("Learned reranker was not loaded")
            matrix = torch.tensor(
                [
                    [float(features[name]) for name in self.feature_names]
                    for features in feature_rows
                ],
                dtype=torch.float32,
            )
            scores = self.reranker(
                (matrix - self.reranker_mean) / self.reranker_std
            )
            probabilities, probability_components, branch_weights = (
                policy_probabilities(
                    scores,
                    candidate_rows,
                    self.probability_mode,
                    self.branch_mode,
                )
            )
        else:
            (
                probabilities,
                probability_components,
                branch_weights,
                generator_score_components,
            ) = generator_branch_balanced_probabilities(
                candidate_rows, feature_rows, self.branch_mode
            )
            scores = torch.log(probabilities.clamp_min(1e-12))
        order = sorted(
            range(len(candidate_rows)),
            key=lambda index: (
                -float(probabilities[index]),
                -float(scores[index]),
                candidate_rows[index]["canonical_precursors"],
            ),
        )
        ranked = []
        for rank, index in enumerate(order, 1):
            probability = float(probabilities[index])
            ranked.append(
                {
                    **candidate_rows[index],
                    "rank": rank,
                    "ranking_mode": self.ranking_mode,
                    "reranker_score": (
                        float(scores[index])
                        if self.ranking_mode == "learned_reranker"
                        else None
                    ),
                    "generator_policy_score": (
                        float(scores[index])
                        if self.ranking_mode == "generator_score"
                        else None
                    ),
                    "generator_score_components": generator_score_components[index],
                    "policy_probability": probability,
                    "policy_probability_components": probability_components[index],
                    "policy_probability_mode": self.probability_mode,
                    "active_branch_weights": branch_weights,
                    "search_cost": -math.log(max(probability, 1e-12)),
                }
            )
        return ranked

    def expand(self, product_smiles: str, force: bool = False) -> dict:
        canonical = canonical_molecule(product_smiles)
        if not canonical:
            raise ValueError(f"Invalid product SMILES: {product_smiles}")
        if not force:
            cached = self.cache.get(canonical)
            if cached is not None:
                self.cache_hits += 1
                return cached
        mapped = mapped_product(canonical)
        dgta = self._dgta_prediction(canonical, mapped)
        edit_candidates = (
            self._generate_branch(canonical, mapped, dgta, "edit")
            if self.branch_mode in {"dual", "edit"}
            else []
        )
        product_candidates = (
            self._generate_branch(canonical, mapped, dgta, "product")
            if self.branch_mode in {"dual", "product"}
            else []
        )
        self.model_calls += 1
        actions = self._rerank(
            canonical,
            dgta["confidence_features"],
            edit_candidates,
            product_candidates,
        )
        result = {
            "schema": "dgta-label-free-expansion-v1",
            "canonical_product": canonical,
            "mapped_product": mapped,
            "manifest_fingerprint": self.manifest["fingerprint"],
            "cache_namespace": self.namespace,
            "generation_config": self.generation_config,
            "dgta": dgta,
            "branch_candidates": {
                "edit": edit_candidates,
                "product": product_candidates,
            },
            "actions": actions,
            "cache_hit": False,
            "label_policy": (
                "No target precursor, template label, oracle edit, split cohort, "
                "or candidate correctness is read or emitted."
            ),
        }
        self.cache.put(canonical, result)
        return result
