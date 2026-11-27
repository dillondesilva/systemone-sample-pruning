"""Shared SFT recipe so every experiment uses identical training hyperparameters."""

from __future__ import annotations

from typing import Any

# Llama-2-7B (ungated NousResearch mirror — meta-llama/Llama-2-7b-hf is gated).
BASE_MODEL_7B = "NousResearch/Llama-2-7b-hf"

# Identical across set2_keep10 and AlpaGasus-9k runs.
SHARED_SFT_HYPERPARAMETERS: dict[str, Any] = {
    "num_train_epochs": 3,
    "per_device_train_batch_size": 2,
    "gradient_accumulation_steps": 16,  # effective batch = 32
    "learning_rate": 3.0e-4,
    "weight_decay": 0.0,
    "warmup_ratio": 0.03,
    "max_seq_length": 512,
    "bf16": True,
    "logging_steps": 10,
    "save_steps": 500,
    "lora_r": 16,
    "lora_alpha": 32,
    "lora_dropout": 0.05,
    "lora_target_modules": ["q_proj", "k_proj", "v_proj", "o_proj"],
}

WANDB_PROJECT = "alpagasus-jev-sft"


def wandb_run_config(
    *,
    experiment_id: str,
    split_name: str,
    n_examples: int,
    model_name: str = BASE_MODEL_7B,
) -> dict[str, Any]:
    """Stable ids/tags so the two fine-tunes are easy to tell apart in W&B."""
    return {
        "project": WANDB_PROJECT,
        "name": experiment_id,
        "tags": [
            experiment_id,
            split_name,
            "llama2-7b",
            "lora",
            "lr3e-4",
            "alpagasus-jev",
        ],
        "config": {
            "experiment_id": experiment_id,
            "split_name": split_name,
            "n_examples": n_examples,
            "base_model": model_name,
            **SHARED_SFT_HYPERPARAMETERS,
        },
    }
