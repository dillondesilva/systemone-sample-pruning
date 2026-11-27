from __future__ import annotations

import json
from pathlib import Path

from .config import DataConfig
from .types import AlpacaExample


def load_alpaca(config: DataConfig) -> list[AlpacaExample]:
    """Load Alpaca-format examples from a fixture or the Hugging Face dataset."""
    if config.fixture_path:
        return _load_json_examples(Path(config.fixture_path), limit=config.limit)

    try:
        from datasets import load_dataset
    except ImportError as exc:  # pragma: no cover
        raise ImportError(
            "datasets is required to load tatsu-lab/alpaca. "
            "Install project deps or pass data.fixture_path."
        ) from exc

    dataset = load_dataset(config.dataset, split=config.split)
    examples: list[AlpacaExample] = []
    for idx, row in enumerate(dataset):
        if config.limit is not None and idx >= config.limit:
            break
        examples.append(
            AlpacaExample(
                instruction=str(row.get("instruction") or ""),
                input=str(row.get("input") or ""),
                output=str(row.get("output") or row.get("response") or ""),
                index=idx,
            )
        )
    return examples


def _load_json_examples(path: Path, *, limit: int | None) -> list[AlpacaExample]:
    with path.open() as handle:
        raw = json.load(handle)
    if not isinstance(raw, list):
        raise ValueError(f"Expected a JSON list in {path}")

    examples: list[AlpacaExample] = []
    for idx, row in enumerate(raw):
        if limit is not None and idx >= limit:
            break
        examples.append(
            AlpacaExample(
                instruction=str(row.get("instruction") or ""),
                input=str(row.get("input") or ""),
                output=str(row.get("output") or row.get("response") or ""),
                index=int(row.get("index", idx)),
            )
        )
    return examples


def write_alpaca_json(path: Path, examples: list[AlpacaExample]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = [
        {
            "instruction": ex.instruction,
            "input": ex.input,
            "output": ex.output,
        }
        for ex in examples
    ]
    with path.open("w") as handle:
        json.dump(payload, handle, indent=2, ensure_ascii=False)
        handle.write("\n")
