"""
Two-way SFT experiment on Modal, then OpenAI LLM-as-judge.

Experiments (identical SFT recipe, lr=3e-4, Llama-2-7B LoRA):
  1) sft-set2-keep10      — curated keep-10 split on volume
  2) sft-alpagasus-9k     — mlabonne/alpagasus (9,229)

After both trains finish, generate on pinned Vicuna + MT-bench suites and
run position-swapped GPT-4o pairwise judging. Report lands on the volume and
is printed by the local entrypoint.

Usage
-----
  modal run --detach modal_apps/experiments.py
  modal run modal_apps/experiments.py --eval-only
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import modal

from modal_apps.shared import (
    VOL_ROOT,
    data_volume,
    eval_secrets,
    run_dir,
    sft_image,
    train_secrets,
)

app = modal.App("alpagasus-jev-experiments", image=sft_image())
data_vol = data_volume()

EXPERIMENT_SPECS: list[dict[str, Any]] = [
    {
        "experiment_id": "sft-set2-keep10",
        "split_name": "set2_keep10",
        "source": "volume",
        "volume_split": "set2_keep10",
    },
    {
        "experiment_id": "sft-alpagasus-9k",
        "split_name": "alpagasus_9k",
        "source": "hf",
        "hf_dataset": "mlabonne/alpagasus",
        "hf_split": "train",
    },
]

# Additional baselines / ablations (same shared SFT recipe).
EXTRA_SFT_SPECS: list[dict[str, Any]] = [
    {
        "experiment_id": "sft-alpaca-full-52k",
        "split_name": "alpaca_full_52k",
        "source": "alpaca_cache",  # full unfiltered Alpaca from curation cache
    },
    {
        "experiment_id": "sft-set4-keep32",
        "split_name": "set4_keep32",
        "source": "volume",
        "volume_split": "set4_keep32",
    },
]


def _materialize_hf_split(hf_dataset: str, hf_split: str, out_path: Path) -> int:
    from datasets import load_dataset

    ds = load_dataset(hf_dataset, split=hf_split)
    rows = [
        {
            "instruction": str(row.get("instruction") or ""),
            "input": str(row.get("input") or ""),
            "output": str(row.get("output") or row.get("response") or ""),
        }
        for row in ds
    ]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w") as handle:
        json.dump(rows, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    return len(rows)


def _materialize_alpaca_cache(out_path: Path) -> int:
    """Build a full-52k Alpaca JSON train file from the curation cache on the volume."""
    cache_path = run_dir() / "alpaca_cache.jsonl"
    if not cache_path.exists():
        # Fallback: download from HF if cache is missing.
        return _materialize_hf_split("tatsu-lab/alpaca", "train", out_path)

    rows: list[dict[str, str]] = []
    with cache_path.open() as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            rows.append(
                {
                    "instruction": str(row.get("instruction") or ""),
                    "input": str(row.get("input") or ""),
                    "output": str(row.get("output") or ""),
                }
            )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w") as handle:
        json.dump(rows, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    return len(rows)


def _resolve_train_json(spec: dict[str, Any]) -> Path:
    root = run_dir()
    if spec["source"] == "volume":
        path = root / spec["volume_split"] / "kept_high_quality.json"
        if not path.exists():
            raise FileNotFoundError(f"Missing curated split: {path}")
        return path

    out = VOL_ROOT / "datasets" / f"{spec['split_name']}.json"
    if out.exists():
        return out

    if spec["source"] == "alpaca_cache":
        _materialize_alpaca_cache(out)
        data_vol.commit()
        return out

    _materialize_hf_split(spec["hf_dataset"], spec["hf_split"], out)
    data_vol.commit()
    return out


@app.function(
    volumes={str(VOL_ROOT): data_vol},
    gpu="A100-80GB",
    timeout=60 * 60 * 16,  # full-52k LoRA needs a long wall clock
    memory=65536,
    secrets=train_secrets(),
)
def train_one(spec: dict[str, Any]) -> dict[str, Any]:
    """Fine-tune Llama-2-7B LoRA on one split with wandb logging."""
    from alpagasus_jev.config import ExperimentConfig, TrainConfig
    from alpagasus_jev.sft_recipe import BASE_MODEL_7B
    from alpagasus_jev.train import build_training_plan, run_sft, write_training_plan

    data_vol.reload()
    data_path = _resolve_train_json(spec)
    with data_path.open() as handle:
        n_examples = len(json.load(handle))

    experiment_id = spec["experiment_id"]
    variant = spec["split_name"]
    train_cfg = TrainConfig(
        model_name_or_path=BASE_MODEL_7B,
        output_dir=str(VOL_ROOT / "checkpoints"),
    )
    config = ExperimentConfig(run_name="modal-sft", train=train_cfg)
    plan = build_training_plan(
        config,
        data_path=data_path,
        variant=variant,
        experiment_id=experiment_id,
        n_examples=n_examples,
    )
    plan["output_dir"] = str(VOL_ROOT / "checkpoints" / experiment_id)
    write_training_plan(plan, Path(plan["output_dir"]) / "training_plan.json")

    print(
        f"Starting {experiment_id}: n={n_examples} model={plan['model_name_or_path']} "
        f"lr={plan['hyperparameters']['learning_rate']}"
    )
    result = run_sft(plan, dry_run=False)
    result["spec"] = spec
    with (Path(plan["output_dir"]) / "train_receipt.json").open("w") as handle:
        json.dump(result, handle, indent=2)
        handle.write("\n")
    data_vol.commit()
    return {
        "status": result.get("status"),
        "experiment_id": experiment_id,
        "n_examples": n_examples,
        "output_dir": plan["output_dir"],
        "wandb_project": result.get("wandb_project"),
        "metrics": result.get("metrics"),
    }


# Primary head-to-head for the first experiment pair.
DEFAULT_PAIR = ("sft-set2-keep10", "sft-alpagasus-9k", "set2_keep10_vs_alpagasus9k")

# Extra baselines: generate once for these three, then run the pairwise matrix.
EXTRA_EVAL_MODELS = [
    "sft-set2-keep10",
    "sft-set4-keep32",
    "sft-alpaca-full-52k",
]
EXTRA_EVAL_PAIRS: list[list[str]] = [
    # Main new question: curated 32/64 vs full Alpaca.
    ["sft-set4-keep32", "sft-alpaca-full-52k", "set4_keep32_vs_alpaca_full_52k"],
    # Aggressive curation vs full data.
    ["sft-set2-keep10", "sft-alpaca-full-52k", "set2_keep10_vs_alpaca_full_52k"],
    # Aggressive vs mild curation.
    ["sft-set2-keep10", "sft-set4-keep32", "set2_keep10_vs_set4_keep32"],
]

# Full free-form suites from the AlpaGasus paper (Table 1), beyond our MT-bench slices.
# Vicuna-80 already matches the paper; these two restore Koala-180 and WizardLM-218.
PAPER_EXTRA_SUITES = ["koala_alpagasus", "wizardlm_alpagasus"]
PAPER_EVAL_PAIRS: list[list[str]] = [
    ["sft-set4-keep32", "sft-alpaca-full-52k", "paper_set4_keep32_vs_alpaca_full_52k"],
    ["sft-set2-keep10", "sft-alpaca-full-52k", "paper_set2_keep10_vs_alpaca_full_52k"],
    ["sft-set2-keep10", "sft-set4-keep32", "paper_set2_keep10_vs_set4_keep32"],
]


def _suite_root() -> Path:
    suite_root = Path("/root/pkg/data/eval_suites")
    if not suite_root.exists():
        suite_root = Path("data/eval_suites")
    return suite_root


def _load_receipt(experiment_id: str) -> dict[str, Any]:
    data_vol.reload()
    receipt_path = VOL_ROOT / "checkpoints" / experiment_id / "train_receipt.json"
    if not receipt_path.exists():
        raise FileNotFoundError(f"Missing train receipt: {receipt_path}")
    receipt = json.loads(receipt_path.read_text())
    receipt["experiment_id"] = experiment_id
    receipt["output_dir"] = str(VOL_ROOT / "checkpoints" / experiment_id)
    return receipt


def _build_pairwise_report(
    *,
    label_a: str,
    label_b: str,
    responses: dict[str, dict[str, str]],
    train_receipts: list[dict[str, Any]],
    suites: list[str],
    suite_root: Path,
    evaluator: Any,
    base_model: str,
) -> dict[str, Any]:
    from alpagasus_jev.eval_pairwise import winning_score

    suite_results = []
    for suite in suites:
        prompts = json.loads((suite_root / f"{suite}.json").read_text())
        map_a = {str(i): responses[label_a][f"{suite}:{i}"] for i in range(len(prompts))}
        map_b = {str(i): responses[label_b][f"{suite}:{i}"] for i in range(len(prompts))}
        Path("data/eval_suites").mkdir(parents=True, exist_ok=True)
        (Path("data/eval_suites") / f"{suite}.json").write_text(json.dumps(prompts, indent=2))
        suite_results.append(
            evaluator.run_suite(
                suite,
                map_a,
                map_b,
                label_a=label_a,
                label_b=label_b,
            )
        )

    total_a = sum(s["wins"][label_a] for s in suite_results)
    total_b = sum(s["wins"][label_b] for s in suite_results)
    total_tie = sum(s["wins"]["tie"] for s in suite_results)
    return {
        "experiments": [r for r in train_receipts if r["experiment_id"] in {label_a, label_b}],
        "label_a": label_a,
        "label_b": label_b,
        "suites": [
            {
                "suite": s["suite"],
                "wins": s["wins"],
                "winning_score": s["winning_score"],
                "n": s["n"],
            }
            for s in suite_results
        ],
        "aggregate": {
            "wins": {label_a: total_a, label_b: total_b, "tie": total_tie},
            "n": total_a + total_b + total_tie,
            "winning_score": {
                label_a: winning_score(total_a, total_b, total_tie),
                label_b: winning_score(total_b, total_a, total_tie),
            },
        },
        "config": {
            "judge_model": "gpt-4o",
            "judge_backend": "openai",
            "position_swap": True,
            "base_model": base_model,
            "eval_suites": {
                "vicuna": "FastChat Vicuna bench (80, pinned)",
                "koala/self-instruct/wizardlm": "MT-bench first turns partitioned (pinned)",
            },
        },
        "detail_suites": suite_results,
    }


def _write_pair_report(report: dict[str, Any], report_slug: str) -> dict[str, Any]:
    from alpagasus_jev.eval_pairwise import write_eval_report

    out_dir = VOL_ROOT / "reports" / report_slug
    out_dir.mkdir(parents=True, exist_ok=True)
    write_eval_report(report, out_dir / "pairwise_report.json")
    slim = {k: v for k, v in report.items() if k != "detail_suites"}
    write_eval_report(slim, out_dir / "summary.json")
    (out_dir / "SUMMARY.md").write_text(
        _markdown_summary(slim, title=report_slug.replace("_", " ")),
        encoding="utf-8",
    )
    print((out_dir / "SUMMARY.md").read_text())
    return slim


@app.function(
    volumes={str(VOL_ROOT): data_vol},
    gpu="A100-80GB",
    timeout=60 * 60 * 6,
    memory=65536,
    secrets=eval_secrets(),
)
def pairwise_judge(
    train_receipts: list[dict[str, Any]],
    label_a: str = "sft-set2-keep10",
    label_b: str = "sft-alpagasus-9k",
    report_slug: str = "set2_keep10_vs_alpagasus9k",
) -> dict[str, Any]:
    """Generate answers from two fine-tunes and judge with OpenAI GPT-4o."""
    from alpagasus_jev.config import EvalConfig, ExperimentConfig
    from alpagasus_jev.eval_pairwise import PairwiseEvaluator
    from alpagasus_jev.generate import generate_responses
    from alpagasus_jev.sft_recipe import BASE_MODEL_7B

    data_vol.reload()
    by_id = {r["experiment_id"]: r for r in train_receipts}
    for needed in (label_a, label_b):
        if needed not in by_id:
            raise KeyError(f"Missing receipt for {needed}")

    suite_root = _suite_root()
    suites = ["vicuna", "koala", "self-instruct", "wizardlm"]
    config = ExperimentConfig(
        eval=EvalConfig(
            judge_model="gpt-4o",
            judge_backend="openai",
            suites=suites,
            max_new_tokens=512,
            temperature=0.0,
            position_swap=True,
        )
    )
    evaluator = PairwiseEvaluator(config)
    assert evaluator.backend == "openai", "OPENAI_API_KEY missing in Modal secret"

    responses: dict[str, dict[str, str]] = {}
    for exp_id in (label_a, label_b):
        adapter_dir = by_id[exp_id]["output_dir"]
        model_responses: dict[str, str] = {}
        for suite in suites:
            prompts = json.loads((suite_root / f"{suite}.json").read_text())
            print(f"Generating {exp_id} / {suite} (n={len(prompts)})")
            gens = generate_responses(
                base_model=BASE_MODEL_7B,
                adapter_dir=adapter_dir,
                prompts=prompts,
                max_new_tokens=config.eval.max_new_tokens,
                temperature=config.eval.temperature,
            )
            for k, v in gens.items():
                model_responses[f"{suite}:{k}"] = v
        responses[exp_id] = model_responses

    report = _build_pairwise_report(
        label_a=label_a,
        label_b=label_b,
        responses=responses,
        train_receipts=train_receipts,
        suites=suites,
        suite_root=suite_root,
        evaluator=evaluator,
        base_model=BASE_MODEL_7B,
    )
    slim = _write_pair_report(report, report_slug)
    data_vol.commit()
    return slim


@app.function(
    volumes={str(VOL_ROOT): data_vol},
    gpu="A100-80GB",
    timeout=60 * 60 * 12,
    memory=65536,
    secrets=eval_secrets(),
)
def pairwise_judge_matrix(
    experiment_ids: list[str],
    pairs: list[list[str]],
    suites: list[str] | None = None,
    overview_slug: str = "extra_sft_pairwise_overview",
    generations_dir: str = "_generations",
) -> dict[str, Any]:
    """Generate once per model, then run multiple position-swapped pairwise judges."""
    from alpagasus_jev.config import EvalConfig, ExperimentConfig
    from alpagasus_jev.eval_pairwise import PairwiseEvaluator
    from alpagasus_jev.generate import generate_responses
    from alpagasus_jev.sft_recipe import BASE_MODEL_7B

    data_vol.reload()
    receipts = [_load_receipt(exp_id) for exp_id in experiment_ids]
    by_id = {r["experiment_id"]: r for r in receipts}

    suite_root = _suite_root()
    suites = suites or ["vicuna", "koala", "self-instruct", "wizardlm"]
    config = ExperimentConfig(
        eval=EvalConfig(
            judge_model="gpt-4o",
            judge_backend="openai",
            suites=suites,
            max_new_tokens=512,
            temperature=0.0,
            position_swap=True,
        )
    )
    evaluator = PairwiseEvaluator(config)
    assert evaluator.backend == "openai", "OPENAI_API_KEY missing in Modal secret"

    responses: dict[str, dict[str, str]] = {}
    for exp_id in experiment_ids:
        adapter_dir = by_id[exp_id]["output_dir"]
        model_responses: dict[str, str] = {}
        for suite in suites:
            prompts = json.loads((suite_root / f"{suite}.json").read_text())
            print(f"Generating {exp_id} / {suite} (n={len(prompts)})")
            gens = generate_responses(
                base_model=BASE_MODEL_7B,
                adapter_dir=adapter_dir,
                prompts=prompts,
                max_new_tokens=config.eval.max_new_tokens,
                temperature=config.eval.temperature,
            )
            for k, v in gens.items():
                model_responses[f"{suite}:{k}"] = v
        responses[exp_id] = model_responses
        # Persist generations so we can re-judge without regenerating.
        gen_dir = VOL_ROOT / "reports" / generations_dir / exp_id
        gen_dir.mkdir(parents=True, exist_ok=True)
        (gen_dir / "responses.json").write_text(json.dumps(model_responses, indent=2) + "\n")
        data_vol.commit()

    summaries: dict[str, Any] = {}
    for label_a, label_b, report_slug in pairs:
        print(f"Judging {label_a} vs {label_b} → {report_slug}")
        report = _build_pairwise_report(
            label_a=label_a,
            label_b=label_b,
            responses=responses,
            train_receipts=receipts,
            suites=suites,
            suite_root=suite_root,
            evaluator=evaluator,
            base_model=BASE_MODEL_7B,
        )
        report["config"]["eval_suites"] = {
            suite: f"pinned suite file {suite}.json"
            for suite in suites
        }
        summaries[report_slug] = _write_pair_report(report, report_slug)

    overview = {
        "models": experiment_ids,
        "suites": suites,
        "pairs": [
            {
                "slug": slug,
                "label_a": a,
                "label_b": b,
                "aggregate": summaries[slug]["aggregate"],
            }
            for a, b, slug in pairs
        ],
    }
    overview_dir = VOL_ROOT / "reports" / overview_slug
    overview_dir.mkdir(parents=True, exist_ok=True)
    (overview_dir / "overview.json").write_text(json.dumps(overview, indent=2) + "\n")
    md_lines = [
        f"# {overview_slug.replace('_', ' ')}",
        "",
        "Models: " + ", ".join(f"`{m}`" for m in experiment_ids),
        "Suites: " + ", ".join(f"`{s}`" for s in suites),
        "",
        "| Comparison | Wins A | Wins B | Ties | Score A | Score B |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for a, b, slug in pairs:
        agg = summaries[slug]["aggregate"]
        md_lines.append(
            f"| `{a}` vs `{b}` | {agg['wins'][a]} | {agg['wins'][b]} | {agg['wins']['tie']} | "
            f"{agg['winning_score'][a]:.3f} | {agg['winning_score'][b]:.3f} |"
        )
    md_lines.append("")
    (overview_dir / "SUMMARY.md").write_text("\n".join(md_lines), encoding="utf-8")
    data_vol.commit()
    print((overview_dir / "SUMMARY.md").read_text())
    return {"overview": overview, "summaries": summaries}


def _markdown_summary(report: dict[str, Any], *, title: str | None = None) -> str:
    a = report["label_a"]
    b = report["label_b"]
    agg = report["aggregate"]
    heading = title or f"{a} vs {b}"
    lines = [
        f"# {heading} — pairwise LLM judge",
        "",
        f"- Judge: `{report['config']['judge_model']}` (OpenAI, position-swapped)",
        f"- Base model: `{report['config']['base_model']}` + LoRA adapters",
        f"- Aggregate N={agg['n']}",
        f"- Wins: **{a}={agg['wins'][a]}**, **{b}={agg['wins'][b]}**, tie={agg['wins']['tie']}",
        f"- Winning score (AlpaGasus): **{a}={agg['winning_score'][a]:.4f}**, "
        f"**{b}={agg['winning_score'][b]:.4f}**",
        "",
        "## Per suite",
        "",
        "| Suite | Wins A | Wins B | Ties | Score A | Score B |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for s in report["suites"]:
        lines.append(
            f"| {s['suite']} | {s['wins'][a]} | {s['wins'][b]} | {s['wins']['tie']} | "
            f"{s['winning_score'][a]:.3f} | {s['winning_score'][b]:.3f} |"
        )
    lines.append("")
    return "\n".join(lines)


@app.function(
    volumes={str(VOL_ROOT): data_vol},
    timeout=60 * 60 * 14,
    cpu=2,
    memory=8192,
)
def orchestrate(*, eval_only: bool = False) -> dict[str, Any]:
    """Train both splits (parallel), then OpenAI pairwise judge."""
    if eval_only:
        receipts = [_load_receipt(spec["experiment_id"]) for spec in EXPERIMENT_SPECS]
    else:
        print("Launching two parallel SFT jobs with identical hyperparameters…")
        receipts = list(train_one.map(EXPERIMENT_SPECS))
        print("Training complete:", json.dumps(receipts, indent=2))

    label_a, label_b, report_slug = DEFAULT_PAIR
    print(f"Running OpenAI pairwise judge ({label_a} vs {label_b})…")
    summary = pairwise_judge.remote(receipts, label_a, label_b, report_slug)
    return {"train": receipts, "eval": summary}


@app.function(
    volumes={str(VOL_ROOT): data_vol},
    timeout=60 * 60 * 16,
    cpu=2,
    memory=8192,
)
def train_extra_only() -> list[dict[str, Any]]:
    """Train full-52k + set4_keep32 in parallel (no judge)."""
    print("Launching EXTRA SFT jobs (full-52k + set4_keep32)…")
    receipts = list(train_one.map(EXTRA_SFT_SPECS))
    print("Extra training complete:", json.dumps(receipts, indent=2))
    return receipts


@app.function(
    volumes={str(VOL_ROOT): data_vol},
    timeout=60 * 60 * 10,
    cpu=2,
    memory=8192,
)
def eval_extra_only() -> dict[str, Any]:
    """Judge set2 / set4 / full-52k with a generate-once pairwise matrix."""
    print("Running EXTRA pairwise judge matrix…")
    print("Models:", EXTRA_EVAL_MODELS)
    print("Pairs:", [pair[2] for pair in EXTRA_EVAL_PAIRS])
    return pairwise_judge_matrix.remote(EXTRA_EVAL_MODELS, EXTRA_EVAL_PAIRS)


@app.function(
    volumes={str(VOL_ROOT): data_vol},
    timeout=60 * 60 * 14,
    cpu=2,
    memory=8192,
)
def eval_paper_suites_only() -> dict[str, Any]:
    """
    Generate + judge on full AlpaGasus paper suites (Koala-180, WizardLM-218).

    These restore the original paper sizes; prior eval used MT-bench first-turn
    slices (~27 each) for koala/wizardlm.
    """
    print("Running PAPER-SUITE pairwise judge matrix…")
    print("Models:", EXTRA_EVAL_MODELS)
    print("Suites:", PAPER_EXTRA_SUITES)
    print("Pairs:", [pair[2] for pair in PAPER_EVAL_PAIRS])
    return pairwise_judge_matrix.remote(
        EXTRA_EVAL_MODELS,
        PAPER_EVAL_PAIRS,
        PAPER_EXTRA_SUITES,
        "paper_suites_pairwise_overview",
        "_generations_paper",
    )


@app.function(
    volumes={str(VOL_ROOT): data_vol},
    timeout=60 * 60 * 3,
    cpu=2,
    memory=8192,
    secrets=eval_secrets(),
)
def pairwise_rejudge_from_cache(
    run_id: int,
    experiment_ids: list[str],
    pairs: list[list[str]],
    judge_temperature: float = 0.7,
    suites: list[str] | None = None,
    generations_dir: str = "_generations",
    report_root: str = "rejudge_runs",
    write_top_level_reports: bool = False,
) -> dict[str, Any]:
    """
    Re-run gpt-4o pairwise judging on cached model generations (no GPU).

    Default writes under reports/rejudge_runs/run{N}/. For paper suites, pass
    generations_dir=_generations_paper and write_top_level_reports=True.
    """
    from alpagasus_jev.config import EvalConfig, ExperimentConfig
    from alpagasus_jev.eval_pairwise import PairwiseEvaluator, write_eval_report
    from alpagasus_jev.sft_recipe import BASE_MODEL_7B

    data_vol.reload()
    suite_root = _suite_root()
    suites = suites or ["vicuna", "koala", "self-instruct", "wizardlm"]
    receipts = [_load_receipt(exp_id) for exp_id in experiment_ids]

    responses: dict[str, dict[str, str]] = {}
    for exp_id in experiment_ids:
        path = VOL_ROOT / "reports" / generations_dir / exp_id / "responses.json"
        if not path.exists():
            raise FileNotFoundError(f"Missing cached generations for {exp_id}: {path}")
        responses[exp_id] = json.loads(path.read_text())

    config = ExperimentConfig(
        eval=EvalConfig(
            judge_model="gpt-4o",
            judge_backend="openai",
            suites=suites,
            max_new_tokens=512,
            temperature=judge_temperature,
            position_swap=True,
        )
    )
    evaluator = PairwiseEvaluator(config)
    assert evaluator.backend == "openai", "OPENAI_API_KEY missing in Modal secret"

    run_root = VOL_ROOT / "reports" / report_root / f"run{run_id}"
    run_root.mkdir(parents=True, exist_ok=True)
    summaries: dict[str, Any] = {}
    for label_a, label_b, report_slug in pairs:
        print(f"[run{run_id}] Judging {label_a} vs {label_b} (T={judge_temperature})")
        report = _build_pairwise_report(
            label_a=label_a,
            label_b=label_b,
            responses=responses,
            train_receipts=receipts,
            suites=suites,
            suite_root=suite_root,
            evaluator=evaluator,
            base_model=BASE_MODEL_7B,
        )
        report["config"]["judge_temperature"] = judge_temperature
        report["config"]["run_id"] = run_id
        report["config"]["source_generations"] = f"reports/{generations_dir}"
        report["config"]["eval_suites"] = {s: f"pinned {s}.json" for s in suites}

        if write_top_level_reports:
            summaries[report_slug] = _write_pair_report(report, report_slug)
        else:
            out_dir = run_root / report_slug
            out_dir.mkdir(parents=True, exist_ok=True)
            write_eval_report(report, out_dir / "pairwise_report.json")
            slim = {k: v for k, v in report.items() if k != "detail_suites"}
            write_eval_report(slim, out_dir / "summary.json")
            (out_dir / "SUMMARY.md").write_text(
                _markdown_summary(slim, title=f"run{run_id} {report_slug.replace('_', ' ')}"),
                encoding="utf-8",
            )
            summaries[report_slug] = slim
            print((out_dir / "SUMMARY.md").read_text())

    overview = {
        "run_id": run_id,
        "judge_temperature": judge_temperature,
        "models": experiment_ids,
        "suites": suites,
        "pairs": [
            {
                "slug": slug,
                "label_a": a,
                "label_b": b,
                "aggregate": summaries[slug]["aggregate"],
            }
            for a, b, slug in pairs
        ],
    }
    (run_root / "overview.json").write_text(json.dumps(overview, indent=2) + "\n")
    if write_top_level_reports:
        overview_dir = VOL_ROOT / "reports" / "paper_suites_pairwise_overview"
        overview_dir.mkdir(parents=True, exist_ok=True)
        (overview_dir / "overview.json").write_text(json.dumps(overview, indent=2) + "\n")
        md_lines = [
            "# Paper suites pairwise overview (Koala-180 + WizardLM-218)",
            "",
            "Models: " + ", ".join(f"`{m}`" for m in experiment_ids),
            "Suites: " + ", ".join(f"`{s}`" for s in suites),
            "",
            "| Comparison | Wins A | Wins B | Ties | Score A | Score B |",
            "|---|---:|---:|---:|---:|---:|",
        ]
        for a, b, slug in pairs:
            agg = summaries[slug]["aggregate"]
            md_lines.append(
                f"| `{a}` vs `{b}` | {agg['wins'][a]} | {agg['wins'][b]} | {agg['wins']['tie']} | "
                f"{agg['winning_score'][a]:.3f} | {agg['winning_score'][b]:.3f} |"
            )
        md_lines.append("")
        (overview_dir / "SUMMARY.md").write_text("\n".join(md_lines), encoding="utf-8")
        print((overview_dir / "SUMMARY.md").read_text())
    data_vol.commit()
    return overview


@app.function(
    volumes={str(VOL_ROOT): data_vol},
    timeout=60 * 60 * 4,
    cpu=2,
    memory=4096,
)
def rejudge_extra_parallel(
    run_ids: list[int],
    judge_temperature: float = 0.7,
) -> list[dict[str, Any]]:
    """Fan out several cache-based rejudge runs in parallel."""
    print(
        f"Launching {len(run_ids)} parallel rejudge runs "
        f"(T={judge_temperature}): {run_ids}"
    )
    args = [
        (run_id, EXTRA_EVAL_MODELS, EXTRA_EVAL_PAIRS, judge_temperature)
        for run_id in run_ids
    ]
    # starmap keeps CPU-only workers independent.
    results = list(pairwise_rejudge_from_cache.starmap(args))
    print("All rejudge runs complete.")
    return results


@app.function(
    volumes={str(VOL_ROOT): data_vol},
    timeout=60 * 60 * 4,
    cpu=2,
    memory=8192,
)
def paper_judge_from_cache(judge_temperature: float = 0.0) -> dict[str, Any]:
    """Judge paper suites using cached generations (CPU-only recovery path)."""
    print("Paper-suite judge-from-cache starting…")
    return pairwise_rejudge_from_cache.remote(
        1,
        EXTRA_EVAL_MODELS,
        PAPER_EVAL_PAIRS,
        judge_temperature,
        PAPER_EXTRA_SUITES,
        "_generations_paper",
        "paper_rejudge_runs",
        True,
    )


@app.local_entrypoint()
def main(
    eval_only: bool = False,
    extra_sft_only: bool = False,
    extra_eval_only: bool = False,
    paper_eval_only: bool = False,
    paper_judge_only: bool = False,
    rejudge_runs: str = "",
    judge_temperature: float = 0.7,
) -> None:
    """
    Kick off the two fine-tunes + judge pipeline.

    Prefer: modal run --detach modal_apps/experiments.py
    Extra baselines: modal run --detach modal_apps/experiments.py --extra-sft-only
    Extra judge:     modal run --detach modal_apps/experiments.py --extra-eval-only
    Paper suites:    modal run --detach modal_apps/experiments.py --paper-eval-only
    Rejudge k runs:  modal run --detach modal_apps/experiments.py --rejudge-runs 2,3,4
    """
    flags = [
        extra_sft_only,
        extra_eval_only,
        paper_eval_only,
        paper_judge_only,
        bool(rejudge_runs.strip()),
    ]
    if sum(1 for f in flags if f) > 1:
        raise SystemExit(
            "Pass only one of --extra-sft-only / --extra-eval-only / "
            "--paper-eval-only / --paper-judge-only / --rejudge-runs"
        )

    if extra_sft_only:
        call = train_extra_only.spawn()
        print(f"Spawned EXTRA SFT jobs: {call.object_id}")
        for spec in EXTRA_SFT_SPECS:
            print(f"  - {spec['experiment_id']} ({spec['source']})")
        print("W&B project: alpagasus-jev-sft")
        print("Run names: sft-alpaca-full-52k , sft-set4-keep32")
        print("No judge in this launch — train only.")
        return

    if extra_eval_only:
        call = eval_extra_only.spawn()
        print(f"Spawned EXTRA pairwise judge: {call.object_id}")
        print("Models:")
        for exp_id in EXTRA_EVAL_MODELS:
            print(f"  - {exp_id}")
        print("Comparisons:")
        for a, b, slug in EXTRA_EVAL_PAIRS:
            print(f"  - {a} vs {b} → reports/{slug}")
        print("Judge: OpenAI gpt-4o (position-swapped Vicuna + MT-bench)")
        return

    if paper_eval_only:
        call = eval_paper_suites_only.spawn()
        print(f"Spawned PAPER-SUITE pairwise judge: {call.object_id}")
        print("Models:")
        for exp_id in EXTRA_EVAL_MODELS:
            print(f"  - {exp_id}")
        print("Suites (AlpaGasus paper Table 1):")
        for suite in PAPER_EXTRA_SUITES:
            print(f"  - {suite}")
        print("Comparisons:")
        for a, b, slug in PAPER_EVAL_PAIRS:
            print(f"  - {a} vs {b} → reports/{slug}")
        print("Judge: OpenAI gpt-4o (position-swapped)")
        return

    if paper_judge_only:
        call = paper_judge_from_cache.spawn(judge_temperature)
        print(f"Spawned PAPER judge-from-cache: {call.object_id}")
        print(f"Generations: reports/_generations_paper/")
        print(f"Suites: {PAPER_EXTRA_SUITES}")
        print(f"Judge temperature: {judge_temperature}")
        return

    if rejudge_runs.strip():
        ids = [int(x.strip()) for x in rejudge_runs.split(",") if x.strip()]
        if not ids:
            raise SystemExit("--rejudge-runs needs a comma list like 2,3,4")
        call = rejudge_extra_parallel.spawn(ids, judge_temperature)
        print(f"Spawned parallel rejudge orchestrator: {call.object_id}")
        print(f"Run ids: {ids}")
        print(f"Judge temperature: {judge_temperature}")
        print("Uses cached generations under reports/_generations/")
        print("Outputs: reports/rejudge_runs/run{N}/…")
        return

    call = orchestrate.spawn(eval_only=eval_only)
    print(f"Spawned experiment orchestrator: {call.object_id}")
    print("Experiments:")
    for spec in EXPERIMENT_SPECS:
        print(f"  - {spec['experiment_id']} ({spec['source']})")
    print("W&B project: alpagasus-jev-sft")
    print("Run names: sft-set2-keep10 , sft-alpagasus-9k")
    print("Judge runs automatically after both SFTs finish (OpenAI gpt-4o).")
