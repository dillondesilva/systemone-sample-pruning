from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class AlpacaExample:
    """One Alpaca instruction triplet."""

    instruction: str
    input: str
    output: str
    index: int
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "instruction": self.instruction,
            "input": self.input,
            "output": self.output,
            "index": self.index,
            **self.metadata,
        }


@dataclass
class ScoredExample:
    """An Alpaca example with a decision-model quality probability."""

    example: AlpacaExample
    probability: float
    model: str
    raw_answer: dict[str, Any] = field(default_factory=dict)
    cost_usd: float = 0.0
    batch_id: int | None = None
    rank_in_batch: int | None = None
    disposition: str | None = None  # kept | discarded

    def to_dict(self) -> dict[str, Any]:
        return {
            **self.example.to_dict(),
            "jev_probability": self.probability,
            "jev_model": self.model,
            "jev_cost_usd": self.cost_usd,
            "jev_raw_answer": self.raw_answer,
            "batch_id": self.batch_id,
            "rank_in_batch": self.rank_in_batch,
            "disposition": self.disposition,
        }
