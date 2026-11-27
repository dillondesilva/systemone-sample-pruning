from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass
class JevConfig:
    # Backend: auto | openrouter | ollama | mock
    backend: str = "auto"
    model: str = "typesafe/jev-1.13"
    endpoint: str = "https://openrouter.ai/api/alpha/decisions"
    ollama_host: str = "http://127.0.0.1:11434"
    # Real Ollama decision model (Jev-style /v1/systemone). Not a generative LLM.
    # Defaults to Liquid AI d1-omni (600M). Use `d1` (3B) when hardware allows.
    ollama_model: str = "d1-omni"
    ollama_endpoint: str = "/v1/systemone"
    # Selection: stack_rank (preferred) or legacy threshold.
    selection_mode: str = "stack_rank"
    threshold: float = 0.5
    # Stack-rank batch pruning: see 64 → keep top 16, discard the rest of the batch.
    batch_size: int = 64
    keep_per_batch: int = 16
    max_state_chars: int = 24_000
    max_retries: int = 4
    timeout_s: float = 120.0
    concurrency: int = 8
    dimension: str = "accuracy"


@dataclass
class DataConfig:
    dataset: str = "tatsu-lab/alpaca"
    split: str = "train"
    limit: int | None = None
    seed: int = 42
    fixture_path: str | None = None


@dataclass
class TrainConfig:
    """Shared 7B LoRA SFT defaults (locked via sft_recipe.SHARED_SFT_HYPERPARAMETERS)."""

    model_name_or_path: str = "NousResearch/Llama-2-7b-hf"
    smoke_model_name_or_path: str = "sshleifer/tiny-gpt2"
    num_train_epochs: int = 3
    per_device_train_batch_size: int = 2
    gradient_accumulation_steps: int = 16
    learning_rate: float = 3.0e-4
    weight_decay: float = 0.0
    warmup_ratio: float = 0.03
    max_seq_length: int = 512
    bf16: bool = True
    logging_steps: int = 10
    save_steps: int = 500
    output_dir: str = "data/outputs/checkpoints"


@dataclass
class EvalConfig:
    """Pairwise LLM-as-judge on pinned AlpaGasus-style suites (OpenAI)."""

    judge_model: str = "gpt-4o"
    judge_backend: str = "openai"  # openai | openrouter | mock
    suites: list[str] = field(
        default_factory=lambda: ["vicuna", "koala", "self-instruct", "wizardlm"]
    )
    max_new_tokens: int = 512
    temperature: float = 0.0
    position_swap: bool = True


@dataclass
class ExperimentConfig:
    run_name: str = "jev-alpagasus-draft"
    output_dir: str = "data/outputs"
    jev: JevConfig = field(default_factory=JevConfig)
    data: DataConfig = field(default_factory=DataConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    eval: EvalConfig = field(default_factory=EvalConfig)
    create_random_control: bool = True

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> ExperimentConfig:
        return cls(
            run_name=raw.get("run_name", "jev-alpagasus-draft"),
            output_dir=raw.get("output_dir", "data/outputs"),
            create_random_control=raw.get("create_random_control", True),
            jev=JevConfig(**raw.get("jev", {})),
            data=DataConfig(**raw.get("data", {})),
            train=TrainConfig(**raw.get("train", {})),
            eval=EvalConfig(**raw.get("eval", {})),
        )


def load_config(path: str | Path | None = None) -> ExperimentConfig:
    if path is None:
        return ExperimentConfig()
    config_path = Path(path)
    with config_path.open() as handle:
        raw = yaml.safe_load(handle) or {}
    return ExperimentConfig.from_dict(raw)
