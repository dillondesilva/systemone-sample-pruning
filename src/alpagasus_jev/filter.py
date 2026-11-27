from __future__ import annotations

import json
import random
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from tqdm import tqdm

from .config import ExperimentConfig
from .data import load_alpaca, write_alpaca_json
from .jev_client import JevClient
from .types import AlpacaExample, ScoredExample


@dataclass
class FilterResult:
    scored: list[ScoredExample]
    kept: list[ScoredExample]
    discarded: list[ScoredExample]
    random_control: list[AlpacaExample]
    summary: dict[str, Any]
    batch_logs: list[dict[str, Any]]

    # Back-compat alias used by older callers/docs.
    @property
    def rejected(self) -> list[ScoredExample]:
        return self.discarded


class DatasetFilter:
    """Score examples with a decision model and curate via stack-rank batch pruning."""

    def __init__(self, config: ExperimentConfig, client: JevClient | None = None):
        self.config = config
        self.client = client or JevClient(config.jev)

    def run(self, examples: list[AlpacaExample] | None = None) -> FilterResult:
        if examples is None:
            examples = load_alpaca(self.config.data)

        mode = self.config.jev.selection_mode
        if mode == "stack_rank":
            scored, kept, discarded, batch_logs = self._run_stack_rank(examples)
        elif mode == "threshold":
            scored, kept, discarded, batch_logs = self._run_threshold(examples)
        else:
            raise ValueError(f"Unknown selection_mode: {mode}")

        random_control: list[AlpacaExample] = []
        if self.config.create_random_control and kept:
            rng = random.Random(self.config.data.seed)
            pool = [item.example for item in scored]
            k = min(len(kept), len(pool))
            random_control = rng.sample(pool, k=k)

        summary = self._build_summary(scored, kept, discarded, random_control, batch_logs)
        return FilterResult(
            scored=scored,
            kept=kept,
            discarded=discarded,
            random_control=random_control,
            summary=summary,
            batch_logs=batch_logs,
        )

    def _run_threshold(
        self, examples: list[AlpacaExample]
    ) -> tuple[list[ScoredExample], list[ScoredExample], list[ScoredExample], list[dict[str, Any]]]:
        scored = self._score_all(examples, batch_id=0)
        threshold = self.config.jev.threshold
        kept: list[ScoredExample] = []
        discarded: list[ScoredExample] = []
        for item in scored:
            if item.probability >= threshold:
                item.disposition = "kept"
                kept.append(item)
            else:
                item.disposition = "discarded"
                discarded.append(item)
        return scored, kept, discarded, []

    def _run_stack_rank(
        self, examples: list[AlpacaExample]
    ) -> tuple[list[ScoredExample], list[ScoredExample], list[ScoredExample], list[dict[str, Any]]]:
        """
        Iterative stack-rank pruning:
          1. Sample a batch of `batch_size` from the remaining pool
          2. Score with the decision model
          3. Stack-rank by confidence (noul)
          4. Keep top `keep_per_batch`; put the rest of the batch in the discard pile
          5. Discarded items are never sampled again (for now)
        """
        batch_size = max(1, self.config.jev.batch_size)
        keep_per_batch = max(1, min(self.config.jev.keep_per_batch, batch_size))
        rng = random.Random(self.config.data.seed)

        remaining = list(examples)
        rng.shuffle(remaining)

        kept: list[ScoredExample] = []
        discarded: list[ScoredExample] = []
        scored: list[ScoredExample] = []
        batch_logs: list[dict[str, Any]] = []
        batch_id = 0

        while remaining:
            take = min(batch_size, len(remaining))
            batch = remaining[:take]
            remaining = remaining[take:]

            # Scale keep count for a short final batch.
            keep_n = keep_per_batch
            if take < batch_size:
                keep_n = max(1, round(take * keep_per_batch / batch_size))
                keep_n = min(keep_n, take)

            batch_scored = self._score_all(batch, batch_id=batch_id)
            ranked = sorted(
                batch_scored,
                key=lambda item: (item.probability, -item.example.index),
                reverse=True,
            )
            for rank, item in enumerate(ranked, start=1):
                item.rank_in_batch = rank
                item.batch_id = batch_id
                if rank <= keep_n:
                    item.disposition = "kept"
                    kept.append(item)
                else:
                    item.disposition = "discarded"
                    discarded.append(item)

            scored.extend(batch_scored)
            batch_logs.append(
                {
                    "batch_id": batch_id,
                    "batch_size": take,
                    "keep_n": keep_n,
                    "discard_n": take - keep_n,
                    "min_kept_probability": ranked[keep_n - 1].probability if ranked else None,
                    "max_discarded_probability": (
                        ranked[keep_n].probability if keep_n < len(ranked) else None
                    ),
                    "kept_indices": [item.example.index for item in ranked[:keep_n]],
                    "discarded_indices": [item.example.index for item in ranked[keep_n:]],
                }
            )
            batch_id += 1

        # Stable ordering by descending probability for artifacts.
        kept.sort(key=lambda item: item.probability, reverse=True)
        discarded.sort(key=lambda item: item.probability, reverse=True)
        return scored, kept, discarded, batch_logs

    def _score_all(self, examples: list[AlpacaExample], *, batch_id: int) -> list[ScoredExample]:
        concurrency = max(1, self.config.jev.concurrency)
        scored: list[ScoredExample | None] = [None] * len(examples)

        def _one(idx: int, example: AlpacaExample) -> tuple[int, ScoredExample]:
            decision = self.client.score_example(example)
            return idx, ScoredExample(
                example=example,
                probability=decision.probability,
                model=decision.model,
                raw_answer=decision.answer,
                cost_usd=decision.cost_usd,
                batch_id=batch_id,
            )

        desc = f"decision scoring (batch {batch_id})"
        with ThreadPoolExecutor(max_workers=concurrency) as pool:
            futures = [pool.submit(_one, idx, ex) for idx, ex in enumerate(examples)]
            for future in tqdm(as_completed(futures), total=len(futures), desc=desc):
                idx, item = future.result()
                scored[idx] = item

        assert all(item is not None for item in scored)
        return [item for item in scored if item is not None]

    def _build_summary(
        self,
        scored: list[ScoredExample],
        kept: list[ScoredExample],
        discarded: list[ScoredExample],
        random_control: list[AlpacaExample],
        batch_logs: list[dict[str, Any]],
    ) -> dict[str, Any]:
        probs = [item.probability for item in scored]
        kept_probs = [item.probability for item in kept]
        discarded_probs = [item.probability for item in discarded]
        buckets = Counter(f"{int(p * 10) / 10:.1f}" for p in probs)
        backend = getattr(self.client, "backend", self.config.jev.backend)
        scored_model = scored[0].model if scored else self.config.jev.ollama_model
        return {
            "run_name": self.config.run_name,
            "selection_mode": self.config.jev.selection_mode,
            "batch_size": self.config.jev.batch_size,
            "keep_per_batch": self.config.jev.keep_per_batch,
            "n_batches": len(batch_logs),
            "n_total": len(scored),
            "n_kept": len(kept),
            "n_discarded": len(discarded),
            "n_random_control": len(random_control),
            "threshold": self.config.jev.threshold,
            "dimension": self.config.jev.dimension,
            "backend": backend,
            "decision_model": scored_model,
            "mock_scoring": bool(scored and scored[0].model.startswith("mock/")),
            "mean_probability": (sum(probs) / len(probs)) if probs else 0.0,
            "mean_kept_probability": (sum(kept_probs) / len(kept_probs)) if kept_probs else None,
            "mean_discarded_probability": (
                (sum(discarded_probs) / len(discarded_probs)) if discarded_probs else None
            ),
            "min_probability": min(probs) if probs else None,
            "max_probability": max(probs) if probs else None,
            "total_cost_usd": sum(item.cost_usd for item in scored),
            "histogram_0.1": dict(sorted(buckets.items())),
            "kept_fraction": (len(kept) / len(scored)) if scored else 0.0,
            "batches": batch_logs,
        }


def persist_filter_result(result: FilterResult, output_dir: Path) -> dict[str, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = {
        "scored": output_dir / "scored.jsonl",
        "kept": output_dir / "kept_high_quality.json",
        "discarded": output_dir / "discarded.json",
        "rejected": output_dir / "rejected.json",  # alias for AlpaGasus naming
        "random_control": output_dir / "random_control.json",
        "summary": output_dir / "filter_summary.json",
        "batch_logs": output_dir / "batch_logs.json",
    }

    with paths["scored"].open("w") as handle:
        for item in result.scored:
            handle.write(json.dumps(item.to_dict(), ensure_ascii=False) + "\n")

    write_alpaca_json(paths["kept"], [item.example for item in result.kept])
    write_alpaca_json(paths["discarded"], [item.example for item in result.discarded])
    write_alpaca_json(paths["rejected"], [item.example for item in result.discarded])
    write_alpaca_json(paths["random_control"], result.random_control)

    with paths["summary"].open("w") as handle:
        json.dump(result.summary, handle, indent=2)
        handle.write("\n")
    with paths["batch_logs"].open("w") as handle:
        json.dump(result.batch_logs, handle, indent=2)
        handle.write("\n")

    return paths
