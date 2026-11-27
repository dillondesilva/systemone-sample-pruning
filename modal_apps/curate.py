"""
Modal orchestration for Alpaca-52k stack-rank curation with Ollama d1.

Parallelism model
-----------------
1. `prepare` writes a shuffled batch plan + cached Alpaca JSONL onto the
   dedicated Modal volume `alpagasus-jev-data`.
2. `score_shard` fans out across many GPU containers (`.map`). Each worker
   boots Ollama, loads `d1` from the Ollama model volume, scores ~20 batches
   (≈1280 examples), and writes `shards/shard_XXX.jsonl`.
3. `reduce` merges shards → `scored.jsonl`, then materializes keep sets:
   set1_keep8 / set2_keep10 / set3_keep16 / set4_keep32.

Usage
-----
  # Auth once: modal token new
  uv sync --extra modal
  modal run modal_apps/curate.py --help

  # Full 52k parallel curate (default keep sizes 8,10,16,32)
  modal run modal_apps/curate.py \\
    --model d1 --batch-size 64 --keep-sizes 8,10,16,32 \\
    --shard-batches 20 --max-containers 40

  # Cheap dry-run with mock scorer (no GPU / no Ollama)
  modal run modal_apps/curate.py --backend mock --limit 256 --shard-batches 2

Volume layout
-------------
  /vol/alpagasus-jev/alpaca52k-d1-stackrank/
    batch_plan.json
    alpaca_cache.jsonl
    shards/shard_000.jsonl …
    scored.jsonl
    MANIFEST.json
    set1_keep8/  set2_keep10/  set3_keep16/  set4_keep32/
"""

from __future__ import annotations

import json
import subprocess
import time
from pathlib import Path
from typing import Any

import modal

from modal_apps.shared import (
    APP_NAME_CURATE,
    DATA_VOLUME_NAME,
    DEFAULT_BATCH_SIZE,
    DEFAULT_KEEP_SIZES,
    DEFAULT_MODEL,
    DEFAULT_SHARD_BATCHES,
    OLLAMA_MODELS,
    VOL_ROOT,
    curate_image,
    data_volume,
    ollama_volume,
    run_dir,
)

app = modal.App(APP_NAME_CURATE, image=curate_image())
data_vol = data_volume()
ollama_vol = ollama_volume()


def _wait_for_ollama(host: str = "http://127.0.0.1:11434", timeout_s: float = 120.0) -> None:
    import urllib.error
    import urllib.request

    deadline = time.time() + timeout_s
    last_err: Exception | None = None
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(f"{host}/api/tags", timeout=3) as resp:
                if resp.status == 200:
                    return
        except (urllib.error.URLError, TimeoutError) as exc:
            last_err = exc
            time.sleep(0.5)
    raise RuntimeError(f"Ollama did not become ready: {last_err}")


def _ensure_ollama(model: str) -> None:
    OLLAMA_MODELS.mkdir(parents=True, exist_ok=True)
    # Serve in-background; model weights live on the Ollama volume.
    subprocess.Popen(
        ["ollama", "serve"],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    _wait_for_ollama()
    # Pull is a no-op when the blob is already on the volume.
    subprocess.run(["ollama", "pull", model], check=True)


def _parse_keep_sizes(raw: str) -> list[int]:
    sizes = [int(x.strip()) for x in raw.split(",") if x.strip()]
    if not sizes:
        raise ValueError("keep-sizes must contain at least one integer")
    return sizes


def _chunk_indices(n_batches: int, shard_batches: int) -> list[list[int]]:
    shard_batches = max(1, shard_batches)
    return [
        list(range(start, min(start + shard_batches, n_batches)))
        for start in range(0, n_batches, shard_batches)
    ]


@app.function(
    volumes={str(VOL_ROOT): data_vol},
    timeout=60 * 30,
    cpu=2,
    memory=8192,
)
def prepare(
    *,
    batch_size: int = DEFAULT_BATCH_SIZE,
    seed: int = 42,
    limit: int | None = None,
    dataset: str = "tatsu-lab/alpaca",
) -> dict[str, Any]:
    """Download Alpaca once, write shuffled batch plan + cache onto the volume."""
    from alpagasus_jev.config import DataConfig, ExperimentConfig, JevConfig
    from alpagasus_jev.data import load_alpaca
    from alpagasus_jev.multi_curate import MultiKeepCurator

    root = run_dir()
    root.mkdir(parents=True, exist_ok=True)
    (root / "shards").mkdir(exist_ok=True)

    config = ExperimentConfig(
        run_name="alpaca52k-d1-stackrank",
        jev=JevConfig(batch_size=batch_size),
        data=DataConfig(dataset=dataset, limit=limit, seed=seed, fixture_path=None),
    )
    curator = MultiKeepCurator(config)
    examples = load_alpaca(config.data)
    order = curator._load_or_create_order(examples, root / "batch_plan.json")
    batches = [order[i : i + batch_size] for i in range(0, len(order), batch_size)]

    cache_path = root / "alpaca_cache.jsonl"
    with cache_path.open("w") as handle:
        for ex in examples:
            handle.write(json.dumps(ex.to_dict(), ensure_ascii=False) + "\n")

    meta = {
        "n_examples": len(examples),
        "n_batches": len(batches),
        "batch_size": batch_size,
        "seed": seed,
        "cache_path": str(cache_path),
        "plan_path": str(root / "batch_plan.json"),
    }
    with (root / "prepare_meta.json").open("w") as handle:
        json.dump(meta, handle, indent=2)
        handle.write("\n")
    data_vol.commit()
    print(json.dumps(meta, indent=2))
    return meta


@app.function(
    volumes={
        str(VOL_ROOT): data_vol,
        str(OLLAMA_MODELS): ollama_vol,
    },
    gpu="T4",
    timeout=60 * 60 * 3,
    cpu=4,
    memory=16384,
    retries=2,
)
def score_shard(payload: dict[str, Any]) -> dict[str, Any]:
    """Score one shard of batch ids with d1 (or mock) and write shards/shard_XXX.jsonl."""
    from alpagasus_jev.config import DataConfig, ExperimentConfig, JevConfig
    from alpagasus_jev.jev_client import JevClient
    from alpagasus_jev.multi_curate import MultiKeepCurator
    from alpagasus_jev.types import AlpacaExample

    shard_id = int(payload["shard_id"])
    batch_ids = list(payload["batch_ids"])
    model = str(payload.get("model") or DEFAULT_MODEL)
    backend = str(payload.get("backend") or "ollama")
    concurrency = int(payload.get("concurrency") or 4)

    root = run_dir()
    data_vol.reload()

    with (root / "batch_plan.json").open() as handle:
        plan = json.load(handle)
    order = list(plan["order"])
    batch_size = int(plan["batch_size"])
    order_batches = [order[i : i + batch_size] for i in range(0, len(order), batch_size)]

    examples: list[AlpacaExample] = []
    with (root / "alpaca_cache.jsonl").open() as handle:
        for line in handle:
            row = json.loads(line)
            examples.append(
                AlpacaExample(
                    instruction=row["instruction"],
                    input=row["input"],
                    output=row["output"],
                    index=int(row["index"]),
                )
            )

    if backend == "ollama":
        _ensure_ollama(model)

    config = ExperimentConfig(
        jev=JevConfig(
            backend=backend,
            ollama_model=model,
            batch_size=batch_size,
            concurrency=concurrency,
            timeout_s=180.0,
        ),
        data=DataConfig(seed=int(plan.get("seed", 42))),
    )
    if backend == "mock":
        client = JevClient(config.jev, backend="mock", force_mock=True)
    else:
        client = JevClient(config.jev, backend=backend)  # type: ignore[arg-type]

    curator = MultiKeepCurator(config, client=client)
    shard_path = root / "shards" / f"shard_{shard_id:03d}.jsonl"
    result = curator.score_batch_ids(
        examples=examples,
        order_batches=order_batches,
        batch_ids=batch_ids,
        shard_path=shard_path,
    )
    result["shard_id"] = shard_id
    data_vol.commit()
    ollama_vol.commit()
    print(json.dumps(result, indent=2))
    return result


@app.function(
    volumes={str(VOL_ROOT): data_vol},
    timeout=60 * 30,
    cpu=2,
    memory=8192,
)
def reduce(
    *,
    model: str = DEFAULT_MODEL,
    keep_sizes: list[int] | None = None,
) -> dict[str, Any]:
    """Merge shard JSONLs and materialize stack-rank keep sets onto the volume."""
    from alpagasus_jev.config import DataConfig, ExperimentConfig, JevConfig
    from alpagasus_jev.jev_client import JevClient
    from alpagasus_jev.multi_curate import MultiKeepCurator, specs_from_keep_sizes

    root = run_dir()
    data_vol.reload()
    keep_sizes = list(keep_sizes or DEFAULT_KEEP_SIZES)

    shard_dir = root / "shards"
    shard_paths = sorted(shard_dir.glob("shard_*.jsonl"))
    if not shard_paths:
        raise FileNotFoundError(f"No shard files under {shard_dir}")

    scored_path = root / "scored.jsonl"
    n_scored = MultiKeepCurator.merge_shards(shard_paths, scored_path)
    print(f"Merged {len(shard_paths)} shards → {n_scored} scored rows")

    with (root / "batch_plan.json").open() as handle:
        plan = json.load(handle)
    batch_size = int(plan["batch_size"])

    config = ExperimentConfig(
        jev=JevConfig(backend="mock", ollama_model=model, batch_size=batch_size),
        data=DataConfig(seed=int(plan.get("seed", 42))),
    )
    curator = MultiKeepCurator(
        config,
        specs=specs_from_keep_sizes(keep_sizes),
        client=JevClient(config.jev, backend="mock", force_mock=True),
    )
    manifest = curator.materialize_from_disk(root)
    data_vol.commit()
    print(json.dumps(manifest, indent=2))
    return manifest


@app.function(
    volumes={str(VOL_ROOT): data_vol},
    timeout=60 * 60 * 14,
    cpu=2,
    memory=8192,
)
def orchestrate(
    *,
    model: str = DEFAULT_MODEL,
    backend: str = "ollama",
    batch_size: int = DEFAULT_BATCH_SIZE,
    keep_sizes: list[int] | None = None,
    shard_batches: int = DEFAULT_SHARD_BATCHES,
    max_containers: int = 40,
    concurrency: int = 4,
    limit: int | None = None,
    seed: int = 42,
) -> dict[str, Any]:
    """
    Full prepare → score_shard.map → reduce pipeline as one remote job.

    Runs entirely on Modal so `modal run --detach` keeps the whole curation
    alive after the local client disconnects.
    """
    sizes = list(keep_sizes or DEFAULT_KEEP_SIZES)
    meta = prepare.remote(
        batch_size=batch_size,
        seed=seed,
        limit=limit,
    )
    shards = _chunk_indices(meta["n_batches"], shard_batches)
    if len(shards) > max_containers > 0:
        oversized = shards[max_containers - 1 :]
        shards = shards[: max_containers - 1] + [
            [bid for group in oversized for bid in group]
        ]
    print(
        f"Scoring {meta['n_batches']} batches across {len(shards)} shards "
        f"(≤ {max_containers} containers); backend={backend} model={model}"
    )
    payloads = [
        {
            "shard_id": i,
            "batch_ids": batch_ids,
            "model": model,
            "backend": backend,
            "concurrency": concurrency,
        }
        for i, batch_ids in enumerate(shards)
    ]
    results = list(score_shard.map(payloads))
    total = sum(r["n_scored"] for r in results)
    print(f"Scored {total} examples across {len(results)} shards")
    manifest = reduce.remote(model=model, keep_sizes=sizes)
    manifest["prepare"] = meta
    manifest["n_shards"] = len(shards)
    manifest["n_scored_total"] = total
    return manifest


@app.local_entrypoint()
def main(
    model: str = DEFAULT_MODEL,
    backend: str = "ollama",
    batch_size: int = DEFAULT_BATCH_SIZE,
    keep_sizes: str = "8,10,16,32",
    shard_batches: int = DEFAULT_SHARD_BATCHES,
    max_containers: int = 40,
    concurrency: int = 4,
    limit: int | None = None,
    seed: int = 42,
    prepare_only: bool = False,
    reduce_only: bool = False,
) -> None:
    """
    Orchestrate prepare → parallel score_shard.map → reduce on Modal.

    Prefer `modal run --detach` so the remote orchestrate job outlives this
    local process. --backend mock skips Ollama (CPU-only wiring tests).
    """
    sizes = _parse_keep_sizes(keep_sizes)

    if reduce_only:
        manifest = reduce.remote(model=model, keep_sizes=sizes)
        print("Done (reduce-only). Sets on volume:")
        for name, summary in manifest.get("sets", {}).items():
            print(f"  {name}: kept={summary['n_kept']}")
        return

    if prepare_only:
        meta = prepare.remote(batch_size=batch_size, seed=seed, limit=limit)
        print("Prepare-only complete:", meta)
        return

    # Remote orchestrator: safe with `modal run --detach`.
    call = orchestrate.spawn(
        model=model,
        backend=backend,
        batch_size=batch_size,
        keep_sizes=sizes,
        shard_batches=shard_batches,
        max_containers=max_containers,
        concurrency=concurrency,
        limit=limit,
        seed=seed,
    )
    print(f"Spawned detached curation job: {call.object_id}")
    print(f"Sets 1–4 keep sizes: {sizes}")
    print(f"Volume: {DATA_VOLUME_NAME} → {run_dir()}")
    print("SFT is NOT started. Monitor with: modal app list / Modal dashboard")
