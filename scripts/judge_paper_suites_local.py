#!/usr/bin/env python3
"""Local gpt-4o pairwise judge for paper suites using cached generations."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from alpagasus_jev.config import EvalConfig, ExperimentConfig
from alpagasus_jev.eval_pairwise import PairwiseEvaluator, winning_score, write_eval_report
from alpagasus_jev.sft_recipe import BASE_MODEL_7B

GEN_ROOT = Path("/tmp/paper_gens")
SUITE_ROOT = ROOT / "data" / "eval_suites"
OUT_ROOT = ROOT / "reports"
SUITES = ["koala_alpagasus", "wizardlm_alpagasus"]
PAIRS = [
    ("sft-set4-keep32", "sft-alpaca-full-52k", "paper_set4_keep32_vs_alpaca_full_52k"),
    ("sft-set2-keep10", "sft-alpaca-full-52k", "paper_set2_keep10_vs_alpaca_full_52k"),
    ("sft-set2-keep10", "sft-set4-keep32", "paper_set2_keep10_vs_set4_keep32"),
]
PROGRESS = Path("/tmp/paper_judge_progress.json")


def main() -> None:
    models = sorted({a for a, b, _ in PAIRS} | {b for a, b, _ in PAIRS})
    responses = {
        m: json.loads((GEN_ROOT / m / "responses.json").read_text()) for m in models
    }

    config = ExperimentConfig(
        eval=EvalConfig(
            judge_model="gpt-4o",
            judge_backend="openai",
            suites=SUITES,
            max_new_tokens=512,
            temperature=0.0,
            position_swap=True,
        )
    )
    evaluator = PairwiseEvaluator(config)
    assert evaluator.backend == "openai", "OPENAI_API_KEY required"

    # Ensure suite files visible to PairwiseEvaluator loader (cwd-relative).
    Path("data/eval_suites").mkdir(parents=True, exist_ok=True)
    for suite in SUITES:
        src = SUITE_ROOT / f"{suite}.json"
        Path("data/eval_suites", f"{suite}.json").write_text(src.read_text())

    summaries = {}
    progress = {"pairs_done": [], "current": None}
    PROGRESS.write_text(json.dumps(progress, indent=2))

    for label_a, label_b, slug in PAIRS:
        progress["current"] = slug
        PROGRESS.write_text(json.dumps(progress, indent=2))
        print(f"Judging {label_a} vs {label_b} → {slug}", flush=True)
        suite_results = []
        for suite in SUITES:
            prompts = json.loads((SUITE_ROOT / f"{suite}.json").read_text())
            map_a = {
                str(i): responses[label_a][f"{suite}:{i}"] for i in range(len(prompts))
            }
            map_b = {
                str(i): responses[label_b][f"{suite}:{i}"] for i in range(len(prompts))
            }
            suite_results.append(
                evaluator.run_suite(
                    suite,
                    map_a,
                    map_b,
                    label_a=label_a,
                    label_b=label_b,
                )
            )
            print(
                f"  {suite}: wins {suite_results[-1]['wins']}",
                flush=True,
            )

        total_a = sum(s["wins"][label_a] for s in suite_results)
        total_b = sum(s["wins"][label_b] for s in suite_results)
        total_tie = sum(s["wins"]["tie"] for s in suite_results)
        report = {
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
                "base_model": BASE_MODEL_7B,
                "judge_temperature": 0.0,
                "source_generations": "reports/_generations_paper",
                "eval_suites": {
                    "koala_alpagasus": "AlpaGasus paper Koala-180",
                    "wizardlm_alpagasus": "AlpaGasus paper WizardLM-218",
                },
            },
            "detail_suites": suite_results,
        }
        out_dir = OUT_ROOT / slug
        out_dir.mkdir(parents=True, exist_ok=True)
        write_eval_report(report, out_dir / "pairwise_report.json")
        slim = {k: v for k, v in report.items() if k != "detail_suites"}
        write_eval_report(slim, out_dir / "summary.json")
        a, b = label_a, label_b
        agg = slim["aggregate"]
        md = "\n".join(
            [
                f"# {slug.replace('_', ' ')} — pairwise LLM judge",
                "",
                f"- Judge: `gpt-4o` (OpenAI, position-swapped)",
                f"- Suites: Koala-180 + WizardLM-218 (AlpaGasus paper)",
                f"- Aggregate N={agg['n']}",
                f"- Wins: **{a}={agg['wins'][a]}**, **{b}={agg['wins'][b]}**, tie={agg['wins']['tie']}",
                f"- Winning score: **{a}={agg['winning_score'][a]:.4f}**, **{b}={agg['winning_score'][b]:.4f}**",
                "",
                "## Per suite",
                "",
                "| Suite | Wins A | Wins B | Ties | Score A | Score B |",
                "|---|---:|---:|---:|---:|---:|",
            ]
            + [
                f"| {s['suite']} | {s['wins'][a]} | {s['wins'][b]} | {s['wins']['tie']} | "
                f"{s['winning_score'][a]:.3f} | {s['winning_score'][b]:.3f} |"
                for s in slim["suites"]
            ]
            + [""]
        )
        (out_dir / "SUMMARY.md").write_text(md)
        summaries[slug] = slim
        progress["pairs_done"].append(slug)
        progress["current"] = None
        PROGRESS.write_text(json.dumps(progress, indent=2))
        print(md, flush=True)

    overview = {
        "models": sorted(responses),
        "suites": SUITES,
        "pairs": [
            {
                "slug": slug,
                "label_a": a,
                "label_b": b,
                "aggregate": summaries[slug]["aggregate"],
            }
            for a, b, slug in PAIRS
        ],
    }
    ov_dir = OUT_ROOT / "paper_suites_pairwise_overview"
    ov_dir.mkdir(parents=True, exist_ok=True)
    (ov_dir / "overview.json").write_text(json.dumps(overview, indent=2) + "\n")
    lines = [
        "# Paper suites pairwise overview (Koala-180 + WizardLM-218)",
        "",
        "Models: Keep-10 (8.1k), Keep-32 (26k), Full Alpaca (52k)",
        "Suites: `koala_alpagasus` (180), `wizardlm_alpagasus` (218)",
        "",
        "| Comparison | Wins A | Wins B | Ties | Score A | Score B |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for a, b, slug in PAIRS:
        agg = summaries[slug]["aggregate"]
        lines.append(
            f"| `{a}` vs `{b}` | {agg['wins'][a]} | {agg['wins'][b]} | {agg['wins']['tie']} | "
            f"{agg['winning_score'][a]:.3f} | {agg['winning_score'][b]:.3f} |"
        )
    lines.append("")
    (ov_dir / "SUMMARY.md").write_text("\n".join(lines))
    progress["done"] = True
    PROGRESS.write_text(json.dumps(progress, indent=2))
    print((ov_dir / "SUMMARY.md").read_text())
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
