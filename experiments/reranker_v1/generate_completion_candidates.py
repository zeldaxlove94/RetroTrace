#!/usr/bin/env python
"""Generate deterministic beam candidates with sequence log probabilities."""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from collections import Counter, defaultdict
from pathlib import Path

import torch
from peft import PeftModel
from rdkit import Chem, RDLogger
from transformers import AutoModelForCausalLM, AutoTokenizer


def rows(path: Path):
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


def source_metadata(path: Path | None) -> dict[str, dict]:
    if path is None:
        return {}
    result = {}
    for row in rows(path):
        reaction_id = str(row.get("reaction_id"))
        if reaction_id in result:
            raise RuntimeError(
                f"Duplicate reaction_id in metadata source: {reaction_id}"
            )
        result[reaction_id] = {
            "reranker_cohort": row.get("reranker_cohort"),
            "source_candidate_split": row.get("source_candidate_split"),
            "template_seen_in_train_vocab": bool(
                row.get("template_seen_in_train_vocab")
            ),
            "template_index": int(row.get("template_index", -1)),
            "full_train_template_frequency": int(
                row.get("full_train_template_frequency", 0)
            ),
        }
    return result


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def prompt_text(tokenizer, messages: list[dict]) -> str:
    if not messages or messages[-1].get("role") != "assistant":
        raise ValueError("Each record must end with an assistant target")
    return tokenizer.apply_chat_template(
        messages[:-1], tokenize=False, add_generation_prompt=True
    )


def minimally_parse_output(text: str) -> str:
    value = text.strip()
    if "</think>" in value:
        value = value.rsplit("</think>", 1)[1].strip()
    value = value.replace("```smiles", "").replace("```", "").strip()
    for prefix in ("Answer:", "Precursor SMILES:", "Precursors:"):
        if value.startswith(prefix):
            value = value[len(prefix) :].strip()
    lines = [line.strip() for line in value.splitlines() if line.strip()]
    return lines[0] if lines else ""


def canonical_precursors(text: str) -> str:
    value = text.strip()
    if not value or ">>" in value:
        return ""
    components = []
    for part in value.split("."):
        if not part:
            return ""
        mol = Chem.MolFromSmiles(part)
        if mol is None:
            return ""
        components.append(Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True))
    return ".".join(sorted(components))


def load_model(path: str, dtype: torch.dtype):
    kwargs = {"low_cpu_mem_usage": True, "attn_implementation": "sdpa"}
    try:
        return AutoModelForCausalLM.from_pretrained(path, dtype=dtype, **kwargs)
    except TypeError:
        return AutoModelForCausalLM.from_pretrained(
            path, torch_dtype=dtype, **kwargs
        )


def transition_scores(model, generated):
    kwargs = {
        "sequences": generated.sequences,
        "scores": generated.scores,
        "normalize_logits": True,
    }
    if getattr(generated, "beam_indices", None) is not None:
        kwargs["beam_indices"] = generated.beam_indices
    method = getattr(model, "compute_transition_scores", None)
    if method is None and hasattr(model, "base_model"):
        method = getattr(model.base_model, "compute_transition_scores", None)
    if method is None:
        raise RuntimeError("Loaded model does not expose compute_transition_scores")
    return method(**kwargs)


class GroupMetrics:
    def __init__(self):
        self.counts = Counter()
        self.unique_valid = 0

    def add(self, candidates: list[dict]):
        self.counts["records"] += 1
        self.counts["top1_exact"] += bool(candidates[0]["canonical_exact"])
        self.counts["oracle_topk_exact"] += any(
            item["canonical_exact"] for item in candidates
        )
        self.counts["records_with_valid_candidate"] += any(
            item["valid"] for item in candidates
        )
        self.unique_valid += len(
            {item["canonical"] for item in candidates if item["canonical"]}
        )

    def result(self):
        records = self.counts["records"]
        return {
            "counts": dict(self.counts),
            "rates": {
                name: self.counts[name] / records if records else None
                for name in (
                    "top1_exact",
                    "oracle_topk_exact",
                    "records_with_valid_candidate",
                )
            },
            "mean_unique_valid_candidates": (
                self.unique_valid / records if records else None
            ),
        }


def group_names(metadata: dict) -> list[str]:
    names = ["overall"]
    cohort = metadata.get("reranker_cohort")
    if cohort:
        names.append(f"cohort/{cohort}")
    seen = bool(metadata.get("template_seen_in_train_vocab"))
    names.append("template/seen" if seen else "template/unseen")
    if "predicted_edit_exact" in metadata:
        names.append(
            "edit/exact" if metadata["predicted_edit_exact"] else "edit/incorrect"
        )
    return names


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-model", required=True)
    parser.add_argument("--adapter", type=Path, required=True)
    parser.add_argument("--input-file", type=Path, required=True)
    parser.add_argument(
        "--source-metadata-file",
        type=Path,
        help="Original model JSONL used to restore cohort metadata by reaction_id.",
    )
    parser.add_argument("--branch", choices=("edit", "product"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--metrics", type=Path, required=True)
    parser.add_argument("--max-records", type=int)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--candidates-per-record", type=int, default=5)
    parser.add_argument("--num-beams", type=int, default=5)
    parser.add_argument("--max-input-length", type=int, default=1024)
    parser.add_argument("--max-new-tokens", type=int, default=256)
    args = parser.parse_args()

    if args.candidates_per_record <= 0:
        parser.error("--candidates-per-record must be positive")
    if args.num_beams < args.candidates_per_record:
        parser.error("--num-beams must be >= --candidates-per-record")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")

    RDLogger.DisableLog("rdApp.error")
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    tokenizer = AutoTokenizer.from_pretrained(args.base_model, use_fast=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"
    tokenizer.truncation_side = "left"

    model = load_model(args.base_model, dtype)
    model = PeftModel.from_pretrained(model, str(args.adapter))
    model.to("cuda")
    model.eval()

    source_rows = []
    seen_ids = set()
    for row in rows(args.input_file):
        if args.max_records is not None and len(source_rows) >= args.max_records:
            break
        reaction_id = str(row.get("reaction_id"))
        if reaction_id in seen_ids:
            raise RuntimeError(f"Duplicate reaction_id: {reaction_id}")
        seen_ids.add(reaction_id)
        source_rows.append(row)
    if not source_rows:
        raise RuntimeError(f"No records in {args.input_file}")
    extra_metadata = source_metadata(args.source_metadata_file)
    if extra_metadata:
        missing = sorted(
            str(row.get("reaction_id"))
            for row in source_rows
            if str(row.get("reaction_id")) not in extra_metadata
        )
        if missing:
            raise RuntimeError(
                f"Input records missing from --source-metadata-file: {missing[:10]}"
            )

    groups: dict[str, GroupMetrics] = defaultdict(GroupMetrics)
    details = []
    start = time.time()
    k = args.candidates_per_record
    for offset in range(0, len(source_rows), args.batch_size):
        batch = source_rows[offset : offset + args.batch_size]
        prompts = [prompt_text(tokenizer, row["messages"]) for row in batch]
        encoded = tokenizer(
            prompts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=args.max_input_length,
            add_special_tokens=False,
        ).to("cuda")
        generated = model.generate(
            **encoded,
            do_sample=False,
            num_beams=args.num_beams,
            num_return_sequences=k,
            return_dict_in_generate=True,
            output_scores=True,
            early_stopping=True,
            max_new_tokens=args.max_new_tokens,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )
        prompt_length = encoded["input_ids"].shape[1]
        new_tokens = generated.sequences[:, prompt_length:]
        decoded = tokenizer.batch_decode(new_tokens, skip_special_tokens=True)
        token_scores = transition_scores(model, generated).detach().float().cpu()
        sequence_scores = getattr(generated, "sequences_scores", None)
        if sequence_scores is not None:
            sequence_scores = sequence_scores.detach().float().cpu().tolist()

        for batch_index, row in enumerate(batch):
            target = row["messages"][-1]["content"].strip()
            target_canonical = canonical_precursors(target)
            if not target_canonical:
                raise RuntimeError(
                    f"Invalid target for reaction {row.get('reaction_id')}"
                )
            reaction_id = str(row.get("reaction_id"))
            metadata = {
                **extra_metadata.get(reaction_id, {}),
                **dict(row.get("metadata", {})),
            }
            candidates = []
            for candidate_index in range(k):
                flat_index = batch_index * k + candidate_index
                prediction = decoded[flat_index]
                parsed = minimally_parse_output(prediction)
                canonical = canonical_precursors(parsed)
                ids = new_tokens[flat_index].detach().cpu()
                valid_mask = ids != tokenizer.pad_token_id
                scores = token_scores[flat_index]
                usable = min(scores.numel(), valid_mask.numel())
                selected_scores = scores[:usable][valid_mask[:usable]]
                sum_logprob = float(selected_scores.sum()) if selected_scores.numel() else 0.0
                output_tokens = int(valid_mask.sum())
                candidates.append(
                    {
                        "rank": candidate_index + 1,
                        "prediction": prediction,
                        "parsed_prediction": parsed,
                        "canonical": canonical,
                        "valid": bool(canonical),
                        "canonical_exact": bool(canonical)
                        and canonical == target_canonical,
                        "sequence_score": (
                            float(sequence_scores[flat_index])
                            if sequence_scores is not None
                            else None
                        ),
                        "sum_logprob": sum_logprob,
                        "mean_logprob": sum_logprob / max(output_tokens, 1),
                        "output_tokens": output_tokens,
                    }
                )
            item = {
                "reaction_id": row.get("reaction_id"),
                "branch": args.branch,
                "target": target,
                "target_canonical": target_canonical,
                "metadata": metadata,
                "candidates": candidates,
            }
            details.append(item)
            for name in group_names(metadata):
                groups[name].add(candidates)
        print(f"generated={len(details)}/{len(source_rows)}", flush=True)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as stream:
        for item in details:
            stream.write(json.dumps(item) + "\n")

    elapsed = time.time() - start
    summary = {
        "branch": args.branch,
        "base_model": args.base_model,
        "adapter": str(args.adapter),
        "input_file": str(args.input_file),
        "input_sha256": sha256(args.input_file),
        "source_metadata_file": (
            str(args.source_metadata_file) if args.source_metadata_file else None
        ),
        "source_metadata_sha256": (
            sha256(args.source_metadata_file) if args.source_metadata_file else None
        ),
        "output": str(args.output),
        "records": len(details),
        "generation": {
            "decoding": "deterministic_beam_search",
            "batch_size": args.batch_size,
            "candidates_per_record": k,
            "num_beams": args.num_beams,
            "max_input_length": args.max_input_length,
            "max_new_tokens": args.max_new_tokens,
            "runtime_seconds": elapsed,
            "records_per_second": len(details) / elapsed,
        },
        "groups": {name: metric.result() for name, metric in groups.items()},
    }
    summary["output_sha256"] = sha256(args.output)
    args.metrics.parent.mkdir(parents=True, exist_ok=True)
    args.metrics.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
