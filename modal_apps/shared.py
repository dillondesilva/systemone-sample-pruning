"""Shared Modal volumes, paths, and image helpers."""

from __future__ import annotations

from pathlib import Path

import modal

APP_NAME_CURATE = "alpagasus-jev-curate"
APP_NAME_SFT = "alpagasus-jev-sft"

# Dedicated experiment volume — curated splits + checkpoints land here.
DATA_VOLUME_NAME = "alpagasus-jev-data"
OLLAMA_VOLUME_NAME = "alpagasus-jev-ollama-models"

VOL_ROOT = Path("/vol/alpagasus-jev")
OLLAMA_MODELS = Path("/root/.ollama/models")

RUN_DIR_NAME = "alpaca52k-d1-stackrank"
DEFAULT_KEEP_SIZES = (8, 10, 16, 32)
DEFAULT_BATCH_SIZE = 64
DEFAULT_MODEL = "d1"
DEFAULT_SHARD_BATCHES = 20  # ~20 batches × 64 ≈ 1280 examples per worker


def data_volume() -> modal.Volume:
    return modal.Volume.from_name(DATA_VOLUME_NAME, create_if_missing=True)


def ollama_volume() -> modal.Volume:
    return modal.Volume.from_name(OLLAMA_VOLUME_NAME, create_if_missing=True)


def run_dir(root: Path | None = None) -> Path:
    return (root or VOL_ROOT) / RUN_DIR_NAME


def curate_image() -> modal.Image:
    """CPU/GPU image with Ollama + project code for d1 decision scoring."""
    return (
        modal.Image.debian_slim(python_version="3.12")
        .apt_install("curl", "ca-certificates", "zstd", "xz-utils")
        .run_commands("curl -fsSL https://ollama.com/install.sh | sh")
        .pip_install(
            "datasets>=3.0.0",
            "huggingface-hub>=0.26.0",
            "pyyaml>=6.0",
            "requests>=2.32.0",
            "tqdm>=4.66.0",
        )
        .env(
            {
                "OLLAMA_HOST": "127.0.0.1:11434",
                "OLLAMA_MODELS": str(OLLAMA_MODELS),
                "PYTHONPATH": "/root/pkg",
            }
        )
        .add_local_dir("src/alpagasus_jev", remote_path="/root/pkg/alpagasus_jev")
        .add_local_dir("modal_apps", remote_path="/root/pkg/modal_apps")
    )


def sft_image() -> modal.Image:
    """GPU image for Alpaca SFT + pairwise eval via TRL/PEFT/W&B."""
    return (
        modal.Image.debian_slim(python_version="3.12")
        .pip_install(
            "datasets>=3.0.0",
            "huggingface-hub>=0.26.0",
            "pyyaml>=6.0",
            "requests>=2.32.0",
            "tqdm>=4.66.0",
            "accelerate>=1.0.0",
            "peft>=0.13.0",
            "torch>=2.4.0",
            "transformers>=4.45.0",
            "trl>=0.12.0",
            "wandb>=0.18.0",
            "openai>=1.40.0",
        )
        .env({"PYTHONPATH": "/root/pkg"})
        .add_local_dir("src/alpagasus_jev", remote_path="/root/pkg/alpagasus_jev")
        .add_local_dir("modal_apps", remote_path="/root/pkg/modal_apps")
        .add_local_dir("data/eval_suites", remote_path="/root/pkg/data/eval_suites")
    )


def train_secrets() -> list[modal.Secret]:
    return [
        modal.Secret.from_name("wandb-api-key"),
    ]


def eval_secrets() -> list[modal.Secret]:
    return [
        modal.Secret.from_name("openai-api-key"),
        modal.Secret.from_name("wandb-api-key"),
    ]
