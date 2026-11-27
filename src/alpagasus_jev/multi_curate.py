from __future__ import annotations

import json
import random
import threading
from collections import defaultdict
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
class MultiCurateSpec:
    """One stack-rank keep size derived from a shared scoring pass."""

    name: str
    keep_per_batch: int


DEFAULT_SPECS: tuple[MultiCurateSpec, ...] = (
    MultiCurateSpec(name="set1_keep8", keep_per_batch=8),
    MultiCurateSpec(name="set2_keep10", keep_per_batch=10),
    MultiCurateSpec(name="set3_keep16", keep_per_batch=16),
    MultiCurateSpec(name="set4_keep32", keep_per_batch=32),
)

DEFAULT_KEEP_SIZES: tuple[int, ...] = (8, 10, 16, 32)


def specs_from_keep_sizes(keep_sizes: list[int]) -> list[MultiCurateSpec]:
    """Build set specs; use canonical names for the default 8/10/16/32 quartet."""
    if tuple(keep_sizes) == DEFAULT_KEEP_SIZES:
        return list(DEFAULT_SPECS)
    return [
        MultiCurateSpec(name=f"set{i}_keep{k}", keep_per_batch=k)
        for i, k in enumerate(keep_sizes, start=1)
    ]


class MultiKeepCurator:
    """
    Score Alpaca once with an Ollama decision model, then materialize several
    stack-rank subsets (e.g. top-8 / top-16 / top-32 per batch of 64).
    """

    def __init__(
        self,
        config: ExperimentConfig,
        *,
        specs: list[MultiCurateSpec] | None = None,
        client: JevClient | None = None,
    ):
        self.config = config
        self.specs = list(specs or DEFAULT_SPECS)
        self.client = client or JevClient(config.jev, backend="ollama")

    def run(self, output_root: Path, *, resume: bool = True) -> dict[str, Any]:
        output_root.mkdir(parents=True, exist_ok=True)
        examples = load_alpaca(self.config.data)
        batch_size = max(1, self.config.jev.batch_size)

        plan_path = output_root / "batch_plan.json"
        scored_path = output_root / "scored.jsonl"
        progress_path = output_root / "progress.json"

        order = self._load_or_create_order(examples, plan_path)
        scored_by_index = self._load_scored(scored_path) if resume else {}
        already = set(scored_by_index)

        batches = [
            order[i : i + batch_size] for i in range(0, len(order), batch_size)
        ]
        example_by_index = {ex.index: ex for ex in examples}

        concurrency = max(1, self.config.jev.concurrency)
        print(
            f"Curating {len(examples)} examples with {self.client.backend}/"
            f"{self.config.jev.ollama_model}; batch_size={batch_size}; "
            f"batches={len(batches)}; already_scored={len(already)}; "
            f"concurrency={concurrency}"
        )

        write_lock = threading.Lock()

        for batch_id, index_batch in enumerate(tqdm(batches, desc="batches")):
            to_score = [
                example_by_index[idx]
                for idx in index_batch
                if idx not in already
            ]
            if to_score:
                current_batch_id = batch_id

                def _score_one(
                    example: AlpacaExample,
                    *,
                    bid: int = current_batch_id,
                ) -> ScoredExample:
                    decision = self.client.score_example(example)
                    return ScoredExample(
                        example=example,
                        probability=decision.probability,
                        model=decision.model,
                        raw_answer=decision.answer,
                        cost_usd=decision.cost_usd,
                        batch_id=bid,
                    )

                with ThreadPoolExecutor(max_workers=concurrency) as pool:
                    futures = [pool.submit(_score_one, ex) for ex in to_score]
                    for future in tqdm(
                        as_completed(futures),
                        total=len(futures),
                        desc=f"score batch {batch_id}",
                        leave=False,
                    ):
                        item = future.result()
                        scored_by_index[item.example.index] = item
                        already.add(item.example.index)
                        line = json.dumps(item.to_dict(), ensure_ascii=False) + "\n"
                        with write_lock:
                            with scored_path.open("a") as handle:
                                handle.write(line)

            # Ensure batch_id is set even for resumed rows.
            for idx in index_batch:
                scored_by_index[idx].batch_id = batch_id

            with progress_path.open("w") as handle:
                json.dump(
                    {
                        "completed_batches": batch_id + 1,
                        "total_batches": len(batches),
                        "scored": len(scored_by_index),
                        "total": len(examples),
                        "concurrency": concurrency,
                    },
                    handle,
                    indent=2,
                )
                handle.write("\n")

        return self.materialize_from_scores(
            output_root=output_root,
            order_batches=batches,
            scored_by_index=scored_by_index,
            n_total=len(examples),
        )

    def materialize_from_disk(self, output_root: Path) -> dict[str, Any]:
        """Rebuild keep sets from an existing scored.jsonl + batch_plan.json."""
        plan_path = output_root / "batch_plan.json"
        scored_path = output_root / "scored.jsonl"
        if not plan_path.exists():
            raise FileNotFoundError(f"Missing batch plan: {plan_path}")
        if not scored_path.exists():
            raise FileNotFoundError(f"Missing scores: {scored_path}")

        with plan_path.open() as handle:
            plan = json.load(handle)
        order = list(plan["order"])
        batch_size = max(1, int(plan.get("batch_size") or self.config.jev.batch_size))
        self.config.jev.batch_size = batch_size
        batches = [order[i : i + batch_size] for i in range(0, len(order), batch_size)]
        scored_by_index = self._load_scored(scored_path)
        missing = [idx for batch in batches for idx in batch if idx not in scored_by_index]
        if missing:
            raise RuntimeError(
                f"Cannot materialize: {len(missing)} examples still unscored "
                f"(first missing index={missing[0]})"
            )
        return self.materialize_from_scores(
            output_root=output_root,
            order_batches=batches,
            scored_by_index=scored_by_index,
            n_total=len(order),
        )

    def materialize_from_scores(
        self,
        *,
        output_root: Path,
        order_batches: list[list[int]],
        scored_by_index: dict[int, ScoredExample],
        n_total: int,
    ) -> dict[str, Any]:
        """Write stack-rank keep sets from a complete scored index."""
        batch_size = max(1, self.config.jev.batch_size)
        manifests: dict[str, Any] = {
            "model": self.config.jev.ollama_model,
            "backend": self.client.backend,
            "dataset": self.config.data.dataset,
            "n_total": n_total,
            "batch_size": batch_size,
            "seed": self.config.data.seed,
            "keep_sizes": [spec.keep_per_batch for spec in self.specs],
            "sets": {},
        }
        for spec in self.specs:
            set_dir = output_root / spec.name
            summary = self._materialize_set(
                set_dir=set_dir,
                order_batches=order_batches,
                scored_by_index=scored_by_index,
                keep_per_batch=spec.keep_per_batch,
                set_name=spec.name,
            )
            manifests["sets"][spec.name] = summary

        manifest_path = output_root / "MANIFEST.json"
        with manifest_path.open("w") as handle:
            json.dump(manifests, handle, indent=2)
            handle.write("\n")
        print(f"Wrote manifest to {manifest_path}")
        return manifests

    def score_batch_ids(
        self,
        *,
        examples: list[AlpacaExample],
        order_batches: list[list[int]],
        batch_ids: list[int],
        shard_path: Path,
    ) -> dict[str, Any]:
        """
        Score a subset of batch ids and write a shard JSONL.
        Used by Modal workers so many containers can fan out over the 52k set.
        """
        example_by_index = {ex.index: ex for ex in examples}
        concurrency = max(1, self.config.jev.concurrency)
        shard_path.parent.mkdir(parents=True, exist_ok=True)
        write_lock = threading.Lock()
        n_scored = 0

        # Truncate shard so retries are idempotent for this worker.
        shard_path.write_text("")

        for batch_id in batch_ids:
            index_batch = order_batches[batch_id]
            to_score = [example_by_index[idx] for idx in index_batch]
            current_batch_id = batch_id

            def _score_one(
                example: AlpacaExample,
                *,
                bid: int = current_batch_id,
            ) -> ScoredExample:
                decision = self.client.score_example(example)
                return ScoredExample(
                    example=example,
                    probability=decision.probability,
                    model=decision.model,
                    raw_answer=decision.answer,
                    cost_usd=decision.cost_usd,
                    batch_id=bid,
                )

            with ThreadPoolExecutor(max_workers=concurrency) as pool:
                futures = [pool.submit(_score_one, ex) for ex in to_score]
                for future in as_completed(futures):
                    item = future.result()
                    line = json.dumps(item.to_dict(), ensure_ascii=False) + "\n"
                    with write_lock:
                        with shard_path.open("a") as handle:
                            handle.write(line)
                    n_scored += 1

        return {
            "shard_path": str(shard_path),
            "batch_ids": batch_ids,
            "n_scored": n_scored,
            "model": self.config.jev.ollama_model,
            "backend": self.client.backend,
        }

    @staticmethod
    def merge_shards(shard_paths: list[Path], scored_path: Path) -> int:
        """Concatenate shard JSONL files into a single scored.jsonl (dedupe by index)."""
        seen: set[int] = set()
        scored_path.parent.mkdir(parents=True, exist_ok=True)
        n_written = 0
        with scored_path.open("w") as out:
            for shard in shard_paths:
                if not shard.exists():
                    continue
                with shard.open() as handle:
                    for line in handle:
                        if not line.strip():
                            continue
                        row = json.loads(line)
                        idx = int(row["index"])
                        if idx in seen:
                            continue
                        seen.add(idx)
                        out.write(json.dumps(row, ensure_ascii=False) + "\n")
                        n_written += 1
        return n_written

    def _load_or_create_order(
        self, examples: list[AlpacaExample], plan_path: Path
    ) -> list[int]:
        if plan_path.exists():
            with plan_path.open() as handle:
                raw = json.load(handle)
            return list(raw["order"])

        rng = random.Random(self.config.data.seed)
        order = [ex.index for ex in examples]
        rng.shuffle(order)
        with plan_path.open("w") as handle:
            json.dump(
                {
                    "seed": self.config.data.seed,
                    "batch_size": self.config.jev.batch_size,
                    "n": len(order),
                    "order": order,
                },
                handle,
            )
            handle.write("\n")
        return order

    def _load_scored(self, path: Path) -> dict[int, ScoredExample]:
        if not path.exists():
            return {}
        out: dict[int, ScoredExample] = {}
        with path.open() as handle:
            for line in handle:
                if not line.strip():
                    continue
                row = json.loads(line)
                idx = int(row["index"])
                out[idx] = ScoredExample(
                    example=AlpacaExample(
                        instruction=row["instruction"],
                        input=row["input"],
                        output=row["output"],
                        index=idx,
                    ),
                    probability=float(row["jev_probability"]),
                    model=str(row.get("jev_model", "")),
                    raw_answer=row.get("jev_raw_answer") or {},
                    cost_usd=float(row.get("jev_cost_usd") or 0.0),
                    batch_id=row.get("batch_id"),
                    rank_in_batch=row.get("rank_in_batch"),
                    disposition=row.get("disposition"),
                )
        return out

    def _materialize_set(
        self,
        *,
        set_dir: Path,
        order_batches: list[list[int]],
        scored_by_index: dict[int, ScoredExample],
        keep_per_batch: int,
        set_name: str,
    ) -> dict[str, Any]:
        set_dir.mkdir(parents=True, exist_ok=True)
        kept: list[ScoredExample] = []
        discarded: list[ScoredExample] = []
        batch_logs: list[dict[str, Any]] = []
        batch_size = self.config.jev.batch_size

        for batch_id, index_batch in enumerate(order_batches):
            ranked = sorted(
                [scored_by_index[idx] for idx in index_batch],
                key=lambda item: (item.probability, -item.example.index),
                reverse=True,
            )
            take = len(ranked)
            keep_n = keep_per_batch
            if take < batch_size:
                keep_n = max(1, round(take * keep_per_batch / batch_size))
                keep_n = min(keep_n, take)

            batch_kept: list[ScoredExample] = []
            batch_discarded: list[ScoredExample] = []
            for rank, item in enumerate(ranked, start=1):
                # Fresh copy-ish fields for this set's disposition/rank.
                tagged = ScoredExample(
                    example=item.example,
                    probability=item.probability,
                    model=item.model,
                    raw_answer=item.raw_answer,
                    cost_usd=item.cost_usd,
                    batch_id=batch_id,
                    rank_in_batch=rank,
                    disposition="kept" if rank <= keep_n else "discarded",
                )
                if rank <= keep_n:
                    batch_kept.append(tagged)
                else:
                    batch_discarded.append(tagged)

            kept.extend(batch_kept)
            discarded.extend(batch_discarded)
            batch_logs.append(
                {
                    "batch_id": batch_id,
                    "batch_size": take,
                    "keep_n": keep_n,
                    "discard_n": take - keep_n,
                    "min_kept_probability": batch_kept[-1].probability if batch_kept else None,
                    "max_discarded_probability": (
                        batch_discarded[0].probability if batch_discarded else None
                    ),
                    "kept_indices": [x.example.index for x in batch_kept],
                    "discarded_indices": [x.example.index for x in batch_discarded],
                }
            )

        kept.sort(key=lambda item: item.probability, reverse=True)
        discarded.sort(key=lambda item: item.probability, reverse=True)

        write_alpaca_json(set_dir / "kept_high_quality.json", [x.example for x in kept])
        write_alpaca_json(set_dir / "discarded.json", [x.example for x in discarded])
        with (set_dir / "scored_with_disposition.jsonl").open("w") as handle:
            for item in kept + discarded:
                handle.write(json.dumps(item.to_dict(), ensure_ascii=False) + "\n")
        summary = {
            "set_name": set_name,
            "keep_per_batch": keep_per_batch,
            "batch_size": batch_size,
            "n_batches": len(order_batches),
            "n_kept": len(kept),
            "n_discarded": len(discarded),
            "kept_fraction": len(kept) / max(1, len(kept) + len(discarded)),
            "mean_kept_probability": (
                sum(x.probability for x in kept) / len(kept) if kept else None
            ),
            "mean_discarded_probability": (
                sum(x.probability for x in discarded) / len(discarded) if discarded else None
            ),
            "model": self.config.jev.ollama_model,
        }
        with (set_dir / "filter_summary.json").open("w") as handle:
            json.dump({**summary, "batches": batch_logs}, handle, indent=2)
            handle.write("\n")
        with (set_dir / "batch_logs.json").open("w") as handle:
            json.dump(batch_logs, handle, indent=2)
            handle.write("\n")

        # Size-matched random control from the full scored pool.
        if self.config.create_random_control and kept:
            rng = random.Random(self.config.data.seed + keep_per_batch)
            pool = [scored_by_index[idx].example for batch in order_batches for idx in batch]
            control = rng.sample(pool, k=min(len(kept), len(pool)))
            write_alpaca_json(set_dir / "random_control.json", control)

        print(
            f"{set_name}: kept={len(kept)} discarded={len(discarded)} "
            f"mean_kept_p={summary['mean_kept_probability']:.4f}"
        )
        return summary
