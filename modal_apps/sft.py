"""
Modal SFT job for a curated Alpaca split stored on the alpagasus-jev-data volume.

Reads a keep-set produced by `modal_apps/curate.py` (or uploaded locally) and
runs AlpaGasus-aligned TRL SFT on a GPU. Checkpoints land back on the same volume.

Usage
-----
  uv sync --extra modal
  # After curation has written set dirs onto the volume:
  modal run modal_apps/sft.py --split set2_keep10
  modal run modal_apps/sft.py --split set1_keep8 --smoke
  modal run modal_apps/sft.py --split set3_keep16 --model meta-llama/Llama-2-7b-hf

  # Dry-run plan only (no GPU train)
  modal run modal_apps/sft.py --split set2_keep10 --dry-run

Volume layout
-------------
  /vol/alpagasus-jev/alpaca52k-d1-stackrank/<split>/kept_high_quality.json
  /vol/alpagasus-jev/checkpoints/<split>/
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import modal

from modal_apps.shared import (
    APP_NAME_SFT,
    VOL_ROOT,
    data_volume,
    run_dir,
    sft_image,
)

app = modal.App(APP_NAME_SFT, image=sft_image())
data_vol = data_volume()


def _resolve_split_data(split: str) -> Path:
    """Accept either a set dir name or an absolute path under the volume."""
    root = run_dir()
    candidates = [
        Path(split),
        root / split / "kept_high_quality.json",
        root / split,
        VOL_ROOT / split / "kept_high_quality.json",
        VOL_ROOT / split,
    ]
    for path in candidates:
        if path.is_file() and path.suffix == ".json":
            return path
        if path.is_dir():
            kept = path / "kept_high_quality.json"
            if kept.exists():
                return kept
    raise FileNotFoundError(
        f"Could not find kept_high_quality.json for split={split!r}. "
        f"Looked under {root}. Run modal_apps/curate.py first."
    )


@app.function(
    volumes={str(VOL_ROOT): data_vol},
    gpu="A10G",
    timeout=60 * 60 * 12,
    memory=32768,
)
def run_sft_job(
    split: str,
    *,
    model: str = "meta-llama/Llama-2-7b-hf",
    smoke: bool = False,
    dry_run: bool = False,
    num_train_epochs: int | None = None,
) -> dict[str, Any]:
    """SFT on one curated Alpaca split; write checkpoints to the shared volume."""
    from alpagasus_jev.config import ExperimentConfig, TrainConfig
    from alpagasus_jev.train import build_training_plan, run_sft, write_training_plan

    data_vol.reload()
    data_path = _resolve_split_data(split)
    variant = Path(split).name if not split.endswith(".json") else Path(split).parent.name

    train_cfg = TrainConfig(
        model_name_or_path=model,
        output_dir=str(VOL_ROOT / "checkpoints"),
    )
    if num_train_epochs is not None:
        train_cfg.num_train_epochs = num_train_epochs

    config = ExperimentConfig(run_name="modal-sft", train=train_cfg)
    plan = build_training_plan(
        config,
        data_path=data_path,
        variant=variant,
        smoke=smoke,
    )
    # Always park checkpoints on the Modal volume under checkpoints/<split>.
    plan["output_dir"] = str(VOL_ROOT / "checkpoints" / variant)
    plan_path = VOL_ROOT / "checkpoints" / variant / "training_plan.json"
    write_training_plan(plan, plan_path)

    with data_path.open() as handle:
        n_rows = len(json.load(handle))
    print(f"SFT split={variant} n={n_rows} model={plan['model_name_or_path']} smoke={smoke}")

    if dry_run:
        receipt = {
            "status": "dry_run",
            "split": variant,
            "n_examples": n_rows,
            "data_path": str(data_path),
            "plan": plan,
        }
        data_vol.commit()
        return receipt

    result = run_sft(plan, dry_run=False)
    result["split"] = variant
    result["n_examples"] = n_rows
    result["data_path"] = str(data_path)
    with (VOL_ROOT / "checkpoints" / variant / "train_receipt.json").open("w") as handle:
        json.dump(result, handle, indent=2)
        handle.write("\n")
    data_vol.commit()
    return result


@app.local_entrypoint()
def main(
    split: str = "set2_keep10",
    model: str = "meta-llama/Llama-2-7b-hf",
    smoke: bool = False,
    dry_run: bool = False,
    num_train_epochs: int | None = None,
) -> None:
    """
    Launch SFT for a named curated split on the alpagasus-jev-data volume.

    Examples:
      modal run modal_apps/sft.py --split set2_keep10
      modal run modal_apps/sft.py --split set1_keep8 --smoke
      modal run modal_apps/sft.py --split set4_keep32 --dry-run
    """
    result = run_sft_job.remote(
        split,
        model=model,
        smoke=smoke,
        dry_run=dry_run,
        num_train_epochs=num_train_epochs,
    )
    print(json.dumps({k: v for k, v in result.items() if k != "plan"}, indent=2))
    if "plan" in result:
        print(f"plan.output_dir={result['plan'].get('output_dir')}")
