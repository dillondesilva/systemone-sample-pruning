from __future__ import annotations

import json
import os
from dataclasses import asdict
from pathlib import Path
from typing import Any

from .config import ExperimentConfig, TrainConfig
from .sft_recipe import (
    BASE_MODEL_7B,
    SHARED_SFT_HYPERPARAMETERS,
    wandb_run_config,
)


ALPACA_PROMPT = (
    "Below is an instruction that describes a task, paired with an optional input that "
    "provides further context. Write a response that appropriately completes the request.\n\n"
    "### Instruction:\n{instruction}\n\n### Input:\n{input}\n\n### Response:\n{output}"
)

ALPACA_PROMPT_INFER = (
    "Below is an instruction that describes a task, paired with an optional input that "
    "provides further context. Write a response that appropriately completes the request.\n\n"
    "### Instruction:\n{instruction}\n\n### Input:\n{input}\n\n### Response:\n"
)


def format_alpaca_example(row: dict[str, Any]) -> str:
    return ALPACA_PROMPT.format(
        instruction=row.get("instruction", ""),
        input=row.get("input", "") or "",
        output=row.get("output", ""),
    )


def format_alpaca_prompt(row: dict[str, Any]) -> str:
    return ALPACA_PROMPT_INFER.format(
        instruction=row.get("instruction", ""),
        input=row.get("input", "") or "",
    )


def build_training_plan(
    config: ExperimentConfig,
    *,
    data_path: Path,
    variant: str,
    smoke: bool = False,
    experiment_id: str | None = None,
    n_examples: int | None = None,
) -> dict[str, Any]:
    """Materialize an AlpaGasus-aligned SFT plan (shared 7B LoRA recipe)."""
    train = config.train
    model_name = train.smoke_model_name_or_path if smoke else (
        train.model_name_or_path or BASE_MODEL_7B
    )
    output_dir = Path(train.output_dir) / config.run_name / variant
    exp_id = experiment_id or f"sft-{variant}"
    hp = dict(SHARED_SFT_HYPERPARAMETERS)
    if smoke:
        hp.update(
            {
                "num_train_epochs": 1,
                "per_device_train_batch_size": 1,
                "gradient_accumulation_steps": 1,
                "max_seq_length": 128,
                "bf16": False,
                "save_steps": 50,
            }
        )
    # Allow TrainConfig overrides only when explicitly different AND not using shared recipe lock.
    # Experiments lock to SHARED_SFT_HYPERPARAMETERS for consistency.
    plan = {
        "variant": variant,
        "experiment_id": exp_id,
        "smoke": smoke,
        "data_path": str(data_path),
        "model_name_or_path": model_name,
        "output_dir": str(output_dir),
        "hyperparameters": hp,
        "wandb": wandb_run_config(
            experiment_id=exp_id,
            split_name=variant,
            n_examples=n_examples or 0,
            model_name=model_name,
        ),
        "notes": (
            "Shared LoRA SFT recipe (lr=3e-4, Llama-2-7B). Only the training split changes "
            "between experiments."
        ),
    }
    return plan


def write_training_plan(plan: dict[str, Any], path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as handle:
        json.dump(plan, handle, indent=2)
        handle.write("\n")
    return path


def run_sft(plan: dict[str, Any], *, dry_run: bool = False) -> dict[str, Any]:
    """Run TRL SFT when extras are installed; otherwise return a dry-run receipt."""
    if dry_run:
        return {"status": "dry_run", "plan": plan}

    if not _train_extras_available():
        return {
            "status": "missing_deps",
            "message": "Install optional train extras: uv sync --extra train",
            "plan": plan,
        }

    try:
        import torch
        import wandb
        from datasets import Dataset
        from peft import LoraConfig
        from transformers import AutoModelForCausalLM, AutoTokenizer
        from trl import SFTConfig, SFTTrainer
    except ImportError as exc:
        return {
            "status": "missing_deps",
            "message": "Install optional train extras: uv sync --extra train",
            "error": str(exc),
            "plan": plan,
        }

    data_path = Path(plan["data_path"])
    with data_path.open() as handle:
        rows = json.load(handle)
    texts = [{"text": format_alpaca_example(row)} for row in rows]
    dataset = Dataset.from_list(texts)

    model_name = plan["model_name_or_path"]
    hp = plan["hyperparameters"]
    wb = plan.get("wandb") or wandb_run_config(
        experiment_id=plan.get("experiment_id") or plan["variant"],
        split_name=plan["variant"],
        n_examples=len(rows),
        model_name=model_name,
    )

    # Make the two runs easy to spot in the W&B UI.
    os.environ.setdefault("WANDB_PROJECT", wb["project"])
    os.environ["WANDB_NAME"] = wb["name"]
    os.environ["WANDB_TAGS"] = ",".join(wb["tags"])
    wandb.init(
        project=wb["project"],
        name=wb["name"],
        tags=wb["tags"],
        config=wb["config"],
        reinit=True,
    )

    tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    torch_dtype = torch.bfloat16 if hp.get("bf16") else torch.float16
    # transformers>=5 prefers `dtype=`; keep torch_dtype as fallback for older stacks.
    try:
        model = AutoModelForCausalLM.from_pretrained(model_name, dtype=torch_dtype)
    except TypeError:
        model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=torch_dtype)
    if torch.cuda.is_available():
        model = model.cuda()
    model.config.use_cache = False

    peft_config = LoraConfig(
        r=int(hp["lora_r"]),
        lora_alpha=int(hp["lora_alpha"]),
        lora_dropout=float(hp["lora_dropout"]),
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=list(hp["lora_target_modules"]),
    )

    # transformers 5 / TRL 1.x dropped warmup_ratio — convert from the shared recipe.
    steps_per_epoch = max(
        1,
        len(dataset)
        // max(1, int(hp["per_device_train_batch_size"]) * int(hp["gradient_accumulation_steps"])),
    )
    total_steps = max(1, steps_per_epoch * int(hp["num_train_epochs"]))
    warmup_steps = max(1, int(float(hp.get("warmup_ratio", 0.03)) * total_steps))

    args = SFTConfig(
        output_dir=plan["output_dir"],
        num_train_epochs=hp["num_train_epochs"],
        per_device_train_batch_size=hp["per_device_train_batch_size"],
        gradient_accumulation_steps=hp["gradient_accumulation_steps"],
        learning_rate=hp["learning_rate"],
        weight_decay=hp["weight_decay"],
        warmup_steps=warmup_steps,
        logging_steps=hp["logging_steps"],
        save_steps=hp["save_steps"],
        bf16=bool(hp["bf16"]),
        report_to=["wandb"],
        run_name=wb["name"],
        remove_unused_columns=False,
        # transformers 5: activation_checkpointing replaces gradient_checkpointing
        activation_checkpointing=True,
        max_length=hp["max_seq_length"],
        dataset_text_field="text",
    )
    trainer = SFTTrainer(
        model=model,
        args=args,
        train_dataset=dataset,
        processing_class=tokenizer,
        peft_config=peft_config,
    )

    # Resume if a prior attempt already wrote checkpoint-* under output_dir.
    out_dir = Path(plan["output_dir"])
    resume_from = None
    ckpts = sorted(
        (p for p in out_dir.glob("checkpoint-*") if p.is_dir()),
        key=lambda p: int(p.name.split("-")[-1]),
    )
    if ckpts:
        resume_from = str(ckpts[-1])
        print(f"Resuming {wb['name']} from {resume_from}")

    train_result = trainer.train(resume_from_checkpoint=resume_from)
    trainer.save_model(plan["output_dir"])
    tokenizer.save_pretrained(plan["output_dir"])
    metrics = dict(train_result.metrics)
    metrics["warmup_steps"] = warmup_steps
    metrics["total_steps_est"] = total_steps
    wandb.log({f"final/{k}": v for k, v in metrics.items() if isinstance(v, (int, float))})
    wandb.finish()

    return {
        "status": "completed",
        "metrics": metrics,
        "output_dir": plan["output_dir"],
        "experiment_id": wb["name"],
        "wandb_project": wb["project"],
        "n_examples": len(rows),
        "plan": plan,
    }


def _train_extras_available() -> bool:
    try:
        import torch  # noqa: F401
        import transformers  # noqa: F401
        import trl  # noqa: F401
        import peft  # noqa: F401
    except ImportError:
        return False
    return True


def train_config_dict(config: TrainConfig) -> dict[str, Any]:
    return asdict(config)
