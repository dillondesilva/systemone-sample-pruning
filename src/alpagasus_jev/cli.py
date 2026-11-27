from __future__ import annotations

import argparse
import json
from pathlib import Path

from .config import load_config
from .data import load_alpaca
from .eval_pairwise import (
    DEFAULT_PROMPTS,
    PairwiseEvaluator,
    placeholder_model_responses,
    write_eval_report,
)
from .filter import DatasetFilter, persist_filter_result
from .jev_client import JevClient
from .multi_curate import MultiKeepCurator, specs_from_keep_sizes
from .train import build_training_plan, run_sft, write_training_plan


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="alpagasus-jev",
        description="AlpaGasus-style Alpaca filtering with TypeSafe JEV",
    )
    parser.add_argument(
        "--config",
        default="configs/default.yaml",
        help="Path to experiment YAML config",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    filter_p = sub.add_parser("filter", help="Score with a decision model and curate subsets")
    filter_p.add_argument("--limit", type=int, default=None, help="Optional cap on examples")
    filter_p.add_argument("--threshold", type=float, default=None)
    filter_p.add_argument(
        "--selection-mode",
        choices=["stack_rank", "threshold"],
        default=None,
        help="stack_rank = top-k within each batch; threshold = absolute cutoff",
    )
    filter_p.add_argument("--batch-size", type=int, default=None, help="Batch size for stack_rank")
    filter_p.add_argument(
        "--keep-per-batch",
        type=int,
        default=None,
        help="How many top-ranked items to keep from each batch",
    )
    filter_p.add_argument("--fixture", type=str, default=None)
    filter_p.add_argument(
        "--backend",
        choices=["auto", "openrouter", "ollama", "mock"],
        default=None,
        help="Scoring backend (default: config / auto)",
    )
    filter_p.add_argument(
        "--ollama-model",
        type=str,
        default=None,
        help="Ollama decision model id (e.g. laya, tev1:0.8b, nimble)",
    )
    filter_p.add_argument("--force-mock", action="store_true")
    filter_p.add_argument("--output-dir", type=str, default=None)

    plan_p = sub.add_parser("plan-train", help="Write AlpaGasus-aligned SFT plans")
    plan_p.add_argument("--subset", choices=["kept", "full", "random"], default="kept")
    plan_p.add_argument("--smoke", action="store_true")
    plan_p.add_argument("--filter-dir", type=str, default=None)

    train_p = sub.add_parser("train", help="Execute an SFT plan (needs [train] extras + GPU)")
    train_p.add_argument("--plan", required=True, help="Path to a training plan JSON")
    train_p.add_argument("--dry-run", action="store_true")

    eval_p = sub.add_parser("eval", help="Run pairwise evaluation harness")
    eval_p.add_argument("--force-mock", action="store_true")
    eval_p.add_argument("--output", type=str, default=None)

    smoke_p = sub.add_parser("smoke", help="End-to-end draft smoke on the local fixture")
    smoke_p.add_argument("--limit", type=int, default=64)

    multi_p = sub.add_parser(
        "curate-multi",
        help="Score once with an Ollama decision model; write several stack-rank keep sizes",
    )
    multi_p.add_argument(
        "--output-dir",
        type=str,
        default="data/outputs/alpaca52k-d1-stackrank",
        help="Local root for scored.jsonl + set1_keep8 / set2_keep10 / …",
    )
    multi_p.add_argument("--ollama-model", type=str, default="d1")
    multi_p.add_argument("--batch-size", type=int, default=64)
    multi_p.add_argument(
        "--keep-sizes",
        type=str,
        default="8,10,16,32",
        help="Comma-separated keep_per_batch sizes (default: 8,10,16,32)",
    )
    multi_p.add_argument("--limit", type=int, default=None, help="Optional cap (default: full dataset)")
    multi_p.add_argument("--fixture", type=str, default=None)
    multi_p.add_argument("--no-resume", action="store_true", help="Ignore existing scored.jsonl")
    multi_p.add_argument("--concurrency", type=int, default=1)

    mat_p = sub.add_parser(
        "materialize-sets",
        help="Rebuild stack-rank keep sets from an existing scored.jsonl (no rescoring)",
    )
    mat_p.add_argument(
        "--output-dir",
        type=str,
        default="data/outputs/alpaca52k-d1-stackrank",
        help="Directory containing scored.jsonl + batch_plan.json",
    )
    mat_p.add_argument(
        "--keep-sizes",
        type=str,
        default="8,10,16,32",
        help="Comma-separated keep_per_batch sizes (default: 8,10,16,32)",
    )
    mat_p.add_argument("--ollama-model", type=str, default="d1")

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    config = load_config(args.config)

    if args.command == "filter":
        return cmd_filter(config, args)
    if args.command == "plan-train":
        return cmd_plan_train(config, args)
    if args.command == "train":
        return cmd_train(args)
    if args.command == "eval":
        return cmd_eval(config, args)
    if args.command == "smoke":
        return cmd_smoke(config, args)
    if args.command == "curate-multi":
        return cmd_curate_multi(config, args)
    if args.command == "materialize-sets":
        return cmd_materialize_sets(config, args)
    parser.error(f"Unknown command: {args.command}")
    return 2


def cmd_filter(config, args) -> int:
    if args.limit is not None:
        config.data.limit = args.limit
    if args.threshold is not None:
        config.jev.threshold = args.threshold
    if args.selection_mode is not None:
        config.jev.selection_mode = args.selection_mode
    if args.batch_size is not None:
        config.jev.batch_size = args.batch_size
    if args.keep_per_batch is not None:
        config.jev.keep_per_batch = args.keep_per_batch
    if args.fixture is not None:
        config.data.fixture_path = args.fixture
    if args.backend is not None:
        config.jev.backend = args.backend
    if args.ollama_model is not None:
        config.jev.ollama_model = args.ollama_model
    # Decision models on CPU prefer low fan-out.
    if config.jev.backend == "ollama" and config.jev.concurrency > 2:
        config.jev.concurrency = 2

    client = JevClient(config.jev, force_mock=args.force_mock, backend=args.backend)
    result = DatasetFilter(config, client=client).run()
    output_dir = Path(args.output_dir or Path(config.output_dir) / config.run_name / "filter")
    paths = persist_filter_result(result, output_dir)
    print(json.dumps(result.summary, indent=2))
    print(f"Wrote filtered artifacts to {output_dir}")
    for key, path in paths.items():
        print(f"  {key}: {path}")
    return 0


def cmd_plan_train(config, args) -> int:
    filter_dir = Path(args.filter_dir or Path(config.output_dir) / config.run_name / "filter")
    mapping = {
        "kept": filter_dir / "kept_high_quality.json",
        "random": filter_dir / "random_control.json",
        "full": Path(config.data.fixture_path or "data/fixtures/alpaca_sample.json"),
    }
    data_path = mapping[args.subset]
    if not data_path.exists() and args.subset != "full":
        raise SystemExit(f"Missing subset file: {data_path}. Run `filter` first.")

    plan = build_training_plan(
        config,
        data_path=data_path,
        variant=args.subset,
        smoke=args.smoke,
    )
    out = Path(config.output_dir) / config.run_name / "train" / f"plan_{args.subset}.json"
    write_training_plan(plan, out)
    print(json.dumps(plan, indent=2))
    print(f"Wrote training plan to {out}")
    return 0


def cmd_train(args) -> int:
    with Path(args.plan).open() as handle:
        plan = json.load(handle)
    result = run_sft(plan, dry_run=args.dry_run)
    print(json.dumps(result, indent=2))
    return 0 if result.get("status") in {"completed", "planned", "dry_run"} else 1


def cmd_eval(config, args) -> int:
    evaluator = PairwiseEvaluator(config, force_mock=args.force_mock)
    responses_a: dict[str, str] = {}
    responses_b: dict[str, str] = {}
    for suite in config.eval.suites:
        prompts = evaluator.load_suite_prompts(suite) or DEFAULT_PROMPTS.get(suite, [])
        responses_a.update(placeholder_model_responses(prompts, tag="jev_filtered"))
        responses_b.update(placeholder_model_responses(prompts, tag="full_alpaca"))

    report = evaluator.run_all_suites(responses_a, responses_b)
    out = Path(args.output or Path(config.output_dir) / config.run_name / "eval" / "pairwise_report.json")
    write_eval_report(report, out)
    summary = {
        suite["suite"]: suite["wins"]
        for suite in report["suites"]
    }
    print(json.dumps(summary, indent=2))
    print(f"Wrote eval report to {out}")
    return 0


def cmd_curate_multi(config, args) -> int:
    config.jev.backend = "ollama"
    config.jev.ollama_model = args.ollama_model
    config.jev.selection_mode = "stack_rank"
    config.jev.batch_size = args.batch_size
    config.jev.concurrency = max(1, args.concurrency)
    config.data.limit = args.limit
    if args.fixture is not None:
        config.data.fixture_path = args.fixture
    else:
        # Full Alpaca unless a fixture is explicitly requested.
        config.data.fixture_path = None

    keep_sizes = [int(x.strip()) for x in args.keep_sizes.split(",") if x.strip()]
    specs = specs_from_keep_sizes(keep_sizes)

    output_root = Path(args.output_dir)
    if args.no_resume and output_root.exists():
        scored = output_root / "scored.jsonl"
        if scored.exists():
            scored.unlink()
        progress = output_root / "progress.json"
        if progress.exists():
            progress.unlink()

    client = JevClient(config.jev, backend="ollama")
    curator = MultiKeepCurator(config, specs=specs, client=client)
    manifest = curator.run(output_root, resume=not args.no_resume)
    print(json.dumps(manifest, indent=2))
    return 0


def cmd_materialize_sets(config, args) -> int:
    """Rebuild keep-8/10/16/32 (or custom) sets from shared scores — no model calls."""
    config.jev.ollama_model = args.ollama_model
    keep_sizes = [int(x.strip()) for x in args.keep_sizes.split(",") if x.strip()]
    specs = specs_from_keep_sizes(keep_sizes)
    curator = MultiKeepCurator(config, specs=specs, client=JevClient(config.jev, backend="mock"))
    manifest = curator.materialize_from_disk(Path(args.output_dir))
    print(json.dumps(manifest, indent=2))
    return 0


def cmd_smoke(config, args) -> int:
    """Draft end-to-end path: fixture → stack-rank filter → train plans → mock pairwise eval."""
    config.run_name = "smoke"
    config.data.fixture_path = "data/fixtures/alpaca_sample.json"
    config.data.limit = args.limit
    config.jev.selection_mode = "stack_rank"
    config.jev.batch_size = min(64, args.limit)
    config.jev.keep_per_batch = max(1, min(16, args.limit // 4 or 1))
    config.jev.concurrency = 4

    print(f"Smoke: loading up to {args.limit} fixture examples...")
    examples = load_alpaca(config.data)
    print(f"Loaded {len(examples)} examples")

    client = JevClient(config.jev, force_mock=True, backend="mock")
    result = DatasetFilter(config, client=client).run(examples)
    filter_dir = Path(config.output_dir) / "smoke" / "filter"
    persist_filter_result(result, filter_dir)
    print(json.dumps(result.summary, indent=2))

    for variant, path_name in [
        ("kept", "kept_high_quality.json"),
        ("random", "random_control.json"),
    ]:
        plan = build_training_plan(
            config,
            data_path=filter_dir / path_name,
            variant=variant,
            smoke=True,
        )
        plan_path = Path(config.output_dir) / "smoke" / "train" / f"plan_{variant}.json"
        write_training_plan(plan, plan_path)
        receipt = run_sft(plan, dry_run=True)
        print(f"Train plan ({variant}): {plan_path} status={receipt['status']}")

    evaluator = PairwiseEvaluator(config, force_mock=True)
    responses_a: dict[str, str] = {}
    responses_b: dict[str, str] = {}
    for suite in config.eval.suites:
        prompts = evaluator.load_suite_prompts(suite)
        responses_a.update(placeholder_model_responses(prompts, tag="jev_filtered"))
        responses_b.update(placeholder_model_responses(prompts, tag="full_alpaca"))
    report = evaluator.run_all_suites(responses_a, responses_b)
    eval_path = Path(config.output_dir) / "smoke" / "eval" / "pairwise_report.json"
    write_eval_report(report, eval_path)
    print(f"Smoke eval written to {eval_path}")
    print("Smoke completed successfully.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
