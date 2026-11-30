#!/usr/bin/env python
"""LoRA fine-tuning for DGTA-Retro-v2 precursor completion.

The input is chat JSONL produced by ``prepare_dgta_retro_v2_sft.py``.
Only assistant answer tokens contribute to the causal-language-model loss.
This implementation intentionally does not require bitsandbytes; it loads the
base model in BF16 (preferred) or FP16 and trains LoRA adapters.
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import random
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import numpy as np
import torch
from datasets import load_dataset
from peft import LoraConfig, TaskType, get_peft_model
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    Trainer,
    TrainingArguments,
    set_seed,
)


def package_version(name: str):
    try:
        return version(name)
    except PackageNotFoundError:
        return None


def load_jsonl_dataset(path: Path, max_records: int | None):
    dataset = load_dataset("json", data_files=str(path), split="train")
    if max_records is not None:
        dataset = dataset.select(range(min(max_records, len(dataset))))
    if not len(dataset):
        raise RuntimeError(f"No records in {path}")
    return dataset


def rendered_segments(tokenizer, messages: list[dict]) -> tuple[str, str]:
    if not messages or messages[-1].get("role") != "assistant":
        raise ValueError("Each record must end with one assistant message")
    prompt_messages = messages[:-1]
    prompt = tokenizer.apply_chat_template(
        prompt_messages,
        tokenize=False,
        add_generation_prompt=True,
    )
    full = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=False,
    )
    if full.startswith(prompt):
        answer = full[len(prompt):]
    else:
        answer = messages[-1]["content"] + (tokenizer.eos_token or "")
    return prompt, answer


def make_tokenizer_fn(tokenizer, max_length: int):
    def tokenize(example):
        prompt, answer = rendered_segments(tokenizer, example["messages"])
        prompt_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
        answer_ids = tokenizer(answer, add_special_tokens=False)["input_ids"]
        if not answer_ids:
            raise ValueError(f"Empty assistant token sequence for {example.get('reaction_id')}")
        if len(answer_ids) >= max_length:
            answer_ids = answer_ids[: max_length - 1]
            if tokenizer.eos_token_id is not None:
                answer_ids.append(tokenizer.eos_token_id)
            prompt_ids = []
        else:
            prompt_budget = max_length - len(answer_ids)
            # Keep the prompt tail, which contains the product and edit list.
            prompt_ids = prompt_ids[-prompt_budget:]
        input_ids = prompt_ids + answer_ids
        return {
            "input_ids": input_ids,
            "attention_mask": [1] * len(input_ids),
            "labels": [-100] * len(prompt_ids) + answer_ids,
        }

    return tokenize


class CompletionCollator:
    def __init__(self, pad_token_id: int):
        self.pad_token_id = pad_token_id

    def __call__(self, features: list[dict]):
        max_length = max(len(item["input_ids"]) for item in features)
        input_ids, attention_mask, labels = [], [], []
        for item in features:
            padding = max_length - len(item["input_ids"])
            input_ids.append(item["input_ids"] + [self.pad_token_id] * padding)
            attention_mask.append(item["attention_mask"] + [0] * padding)
            labels.append(item["labels"] + [-100] * padding)
        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
        }


def load_model(model_name_or_path: str, dtype: torch.dtype, trust_remote_code: bool):
    kwargs = {
        "trust_remote_code": trust_remote_code,
        "low_cpu_mem_usage": True,
        "attn_implementation": "sdpa",
    }
    try:
        return AutoModelForCausalLM.from_pretrained(
            model_name_or_path,
            dtype=dtype,
            **kwargs,
        )
    except TypeError:
        # Compatibility with Transformers releases that still use torch_dtype.
        return AutoModelForCausalLM.from_pretrained(
            model_name_or_path,
            torch_dtype=dtype,
            **kwargs,
        )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-name-or-path", required=True)
    parser.add_argument("--train-file", type=Path, required=True)
    parser.add_argument("--validation-file", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--max-train-records", type=int)
    parser.add_argument("--max-validation-records", type=int)
    parser.add_argument("--max-length", type=int, default=1024)
    parser.add_argument("--epochs", type=float, default=1.0)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--eval-batch-size", type=int, default=1)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=16)
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--warmup-steps", type=int, default=0)
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=32)
    parser.add_argument("--lora-dropout", type=float, default=0.05)
    parser.add_argument(
        "--target-modules",
        default="q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj",
    )
    parser.add_argument("--logging-steps", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--preprocessing-num-workers", type=int, default=1)
    parser.add_argument("--report-to", choices=("none", "wandb"), default="none")
    parser.add_argument("--wandb-project", default="dgta-retro-v2")
    parser.add_argument("--wandb-entity")
    parser.add_argument("--wandb-mode", choices=("online", "offline"), default="online")
    parser.add_argument("--run-name")
    parser.add_argument("--trust-remote-code", action="store_true")
    parser.add_argument("--resume-from-checkpoint")
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for 7B LoRA training")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    set_seed(args.seed)
    random.seed(args.seed)
    np.random.seed(args.seed)

    use_bf16 = torch.cuda.is_bf16_supported()
    dtype = torch.bfloat16 if use_bf16 else torch.float16
    tokenizer = AutoTokenizer.from_pretrained(
        args.model_name_or_path,
        trust_remote_code=args.trust_remote_code,
        use_fast=True,
    )
    if tokenizer.chat_template is None:
        raise RuntimeError("The tokenizer has no chat_template")
    if tokenizer.pad_token_id is None:
        if tokenizer.eos_token_id is None:
            raise RuntimeError("Tokenizer has neither pad_token_id nor eos_token_id")
        tokenizer.pad_token = tokenizer.eos_token

    raw_train = load_jsonl_dataset(args.train_file, args.max_train_records)
    raw_validation = load_jsonl_dataset(args.validation_file, args.max_validation_records)
    tokenize = make_tokenizer_fn(tokenizer, args.max_length)
    train_dataset = raw_train.map(
        tokenize,
        remove_columns=raw_train.column_names,
        num_proc=args.preprocessing_num_workers,
        desc="Tokenizing train",
    )
    validation_dataset = raw_validation.map(
        tokenize,
        remove_columns=raw_validation.column_names,
        num_proc=args.preprocessing_num_workers,
        desc="Tokenizing validation",
    )

    model = load_model(args.model_name_or_path, dtype, args.trust_remote_code)
    model.config.use_cache = False
    if hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()
    target_modules = [value.strip() for value in args.target_modules.split(",") if value.strip()]
    lora_config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        target_modules=target_modules,
        bias="none",
    )
    model = get_peft_model(model, lora_config)
    trainable = sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
    total = sum(parameter.numel() for parameter in model.parameters())
    print(
        json.dumps(
            {
                "device": torch.cuda.get_device_name(0),
                "gpu_memory_gib": torch.cuda.get_device_properties(0).total_memory / 2**30,
                "dtype": str(dtype),
                "train_records": len(train_dataset),
                "validation_records": len(validation_dataset),
                "trainable_parameters": trainable,
                "total_parameters": total,
                "trainable_fraction": trainable / total,
                "target_modules": target_modules,
            },
            indent=2,
        ),
        flush=True,
    )

    if args.report_to == "wandb":
        try:
            import wandb  # noqa: F401
        except ImportError as exc:
            raise RuntimeError(
                "--report-to wandb was requested, but the wandb package is not installed"
            ) from exc
        os.environ["WANDB_PROJECT"] = args.wandb_project
        os.environ["WANDB_MODE"] = args.wandb_mode
        if args.wandb_entity:
            os.environ["WANDB_ENTITY"] = args.wandb_entity
        report_to = ["wandb"]
    else:
        report_to = []
    run_name = args.run_name or args.output_dir.name

    training_args = TrainingArguments(
        output_dir=str(args.output_dir),
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.eval_batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        warmup_steps=args.warmup_steps,
        lr_scheduler_type="cosine",
        optim="adamw_torch",
        bf16=use_bf16,
        fp16=not use_bf16,
        tf32=True,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        max_grad_norm=1.0,
        logging_strategy="steps",
        logging_steps=args.logging_steps,
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=2,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        report_to=report_to,
        run_name=run_name,
        remove_unused_columns=False,
        dataloader_num_workers=0,
        seed=args.seed,
        data_seed=args.seed,
    )
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=validation_dataset,
        data_collator=CompletionCollator(tokenizer.pad_token_id),
    )
    train_result = trainer.train(resume_from_checkpoint=args.resume_from_checkpoint)
    validation_metrics = trainer.evaluate()
    trainer.save_model(str(args.output_dir / "adapter"))
    tokenizer.save_pretrained(str(args.output_dir / "adapter"))

    result = {
        "model_name_or_path": args.model_name_or_path,
        "train_file": str(args.train_file),
        "validation_file": str(args.validation_file),
        "train_records": len(train_dataset),
        "validation_records": len(validation_dataset),
        "train_metrics": train_result.metrics,
        "validation_metrics": validation_metrics,
        "trainable_parameters": trainable,
        "total_parameters": total,
        "dtype": str(dtype),
        "gpu": torch.cuda.get_device_name(0),
        "config": vars(args),
        "versions": {
            name: package_version(name)
            for name in ("torch", "transformers", "peft", "datasets", "accelerate")
        },
        "python": platform.python_version(),
    }
    # Convert Paths in argparse config before serializing.
    result["config"] = {
        key: str(value) if isinstance(value, Path) else value
        for key, value in result["config"].items()
    }
    (args.output_dir / "metrics.json").write_text(
        json.dumps(result, indent=2, default=str), encoding="utf-8"
    )
    print(json.dumps(result, indent=2, default=str), flush=True)


if __name__ == "__main__":
    main()
