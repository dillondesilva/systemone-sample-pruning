from __future__ import annotations

import json
import os
import urllib.request
from pathlib import Path
from typing import Any

from .config import ExperimentConfig


PAIRWISE_PROMPT = """You are comparing two AI assistants on the same user instruction.
Decide which response is better overall for helpfulness, accuracy, and instruction following.

Instruction:
{instruction}

Response A:
{response_a}

Response B:
{response_b}

Reply with exactly one line: A, B, or TIE.
"""


DEFAULT_PROMPTS: dict[str, list[dict[str, str]]] = {
    "vicuna": [
        {"instruction": "Explain the concept of machine learning to a 10-year-old."},
        {"instruction": "Write a short email declining a meeting politely."},
        {"instruction": "What are three ways to stay focused while studying?"},
    ],
    "koala": [
        {"instruction": "Summarize the pros and cons of remote work."},
        {"instruction": "Give a beginner recipe for scrambled eggs."},
    ],
    "self-instruct": [
        {"instruction": "Generate five creative product names for a reusable water bottle."},
        {"instruction": "Convert 72 Fahrenheit to Celsius and show the calculation."},
    ],
    "wizardlm": [
        {"instruction": "Design a weekend itinerary for a first visit to Sydney."},
        {"instruction": "Explain overfitting in one paragraph with an analogy."},
    ],
}


def winning_score(wins_a: int, wins_b: int, ties: int) -> float:
    """AlpaGasus pairwise winning score: (W - L) / N + 1."""
    n = wins_a + wins_b + ties
    if n <= 0:
        return 1.0
    return (wins_a - wins_b) / n + 1.0


class PairwiseEvaluator:
    """AlpaGasus-style pairwise judging (OpenAI GPT judge by default)."""

    def __init__(self, config: ExperimentConfig, *, force_mock: bool = False):
        self.config = config
        self.eval_config = config.eval
        self.openai_key = os.environ.get("OPENAI_API_KEY")
        self.openrouter_key = os.environ.get("OPENROUTER_API_KEY")
        backend = (self.eval_config.judge_backend or "openai").lower()
        if force_mock:
            self.backend = "mock"
        elif backend == "openai" and self.openai_key:
            self.backend = "openai"
        elif backend == "openrouter" and self.openrouter_key:
            self.backend = "openrouter"
        elif self.openai_key:
            self.backend = "openai"
        elif self.openrouter_key:
            self.backend = "openrouter"
        else:
            self.backend = "mock"
        self.force_mock = self.backend == "mock"

    def load_suite_prompts(self, suite: str) -> list[dict[str, str]]:
        suite_path = Path("data/eval_suites") / f"{suite}.json"
        if suite_path.exists():
            with suite_path.open() as handle:
                data = json.load(handle)
            return list(data)
        return list(DEFAULT_PROMPTS.get(suite, []))

    def judge_pair(
        self,
        instruction: str,
        response_a: str,
        response_b: str,
    ) -> dict[str, Any]:
        if self.force_mock:
            if len(response_a) == len(response_b):
                winner = "TIE"
            else:
                winner = "A" if len(response_a) > len(response_b) else "B"
            return {"winner": winner, "mock": True, "judge_model": "mock-pairwise"}

        prompt = PAIRWISE_PROMPT.format(
            instruction=instruction,
            response_a=response_a,
            response_b=response_b,
        )
        if self.backend == "openai":
            content = self._openai_chat(prompt)
            judge_model = self.eval_config.judge_model
        else:
            content = self._openrouter_chat(prompt)
            judge_model = self.eval_config.judge_model

        raw = content.strip().upper()
        if raw.startswith("A"):
            winner = "A"
        elif raw.startswith("B"):
            winner = "B"
        else:
            winner = "TIE"
        return {
            "winner": winner,
            "raw": raw,
            "mock": False,
            "judge_model": judge_model,
            "backend": self.backend,
        }

    def _openai_chat(self, prompt: str) -> str:
        payload = {
            "model": self.eval_config.judge_model.replace("openai/", ""),
            "messages": [{"role": "user", "content": prompt}],
            "temperature": self.eval_config.temperature,
            "max_tokens": 16,
        }
        body = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            "https://api.openai.com/v1/chat/completions",
            data=body,
            headers={
                "Authorization": f"Bearer {self.openai_key}",
                "Content-Type": "application/json",
            },
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=90) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        return data["choices"][0]["message"]["content"]

    def _openrouter_chat(self, prompt: str) -> str:
        model = self.eval_config.judge_model
        if not model.startswith("openai/") and "/" not in model:
            model = f"openai/{model}"
        payload = {
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": self.eval_config.temperature,
            "max_tokens": 16,
        }
        body = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            "https://openrouter.ai/api/v1/chat/completions",
            data=body,
            headers={
                "Authorization": f"Bearer {self.openrouter_key}",
                "Content-Type": "application/json",
            },
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=90) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        return data["choices"][0]["message"]["content"]

    def judge_pair_position_balanced(
        self,
        instruction: str,
        response_a: str,
        response_b: str,
    ) -> dict[str, Any]:
        """
        Judge twice with swapped positions to reduce order bias.
        Returns a vote from A's perspective: A / B / TIE.
        """
        first = self.judge_pair(instruction, response_a, response_b)
        if not self.eval_config.position_swap:
            return first

        second = self.judge_pair(instruction, response_b, response_a)
        # Map second judgment back to original A/B labels.
        second_mapped = {
            "A": "B" if second["winner"] == "A" else "A" if second["winner"] == "B" else "TIE",
            "raw_second": second.get("raw"),
            "winner_second_raw": second["winner"],
        }
        votes = [first["winner"], second_mapped["A"]]
        if votes[0] == votes[1]:
            winner = votes[0]
        elif "TIE" in votes:
            winner = votes[0] if votes[1] == "TIE" else votes[1]
        else:
            winner = "TIE"  # disagreement after swap
        return {
            "winner": winner,
            "mock": first.get("mock", False),
            "judge_model": first.get("judge_model"),
            "backend": first.get("backend", self.backend),
            "position_swap": True,
            "vote_ab": first["winner"],
            "vote_ba_mapped": second_mapped["A"],
        }

    def run_suite(
        self,
        suite: str,
        responses_a: dict[str, str],
        responses_b: dict[str, str],
        *,
        label_a: str = "model_a",
        label_b: str = "model_b",
    ) -> dict[str, Any]:
        prompts = self.load_suite_prompts(suite)
        rows: list[dict[str, Any]] = []
        wins = {label_a: 0, label_b: 0, "tie": 0}
        for idx, item in enumerate(prompts):
            instruction = item["instruction"]
            key = str(idx)
            resp_a = responses_a.get(key, responses_a.get(instruction, ""))
            resp_b = responses_b.get(key, responses_b.get(instruction, ""))
            judgment = self.judge_pair_position_balanced(instruction, resp_a, resp_b)
            if judgment["winner"] == "A":
                wins[label_a] += 1
            elif judgment["winner"] == "B":
                wins[label_b] += 1
            else:
                wins["tie"] += 1
            rows.append(
                {
                    "suite": suite,
                    "index": idx,
                    "instruction": instruction,
                    "response_a": resp_a,
                    "response_b": resp_b,
                    **judgment,
                }
            )
        score_a = winning_score(wins[label_a], wins[label_b], wins["tie"])
        score_b = winning_score(wins[label_b], wins[label_a], wins["tie"])
        return {
            "suite": suite,
            "label_a": label_a,
            "label_b": label_b,
            "wins": wins,
            "winning_score": {label_a: score_a, label_b: score_b},
            "n": len(rows),
            "rows": rows,
        }

    def run_all_suites(
        self,
        responses_a: dict[str, str],
        responses_b: dict[str, str],
        *,
        label_a: str = "model_a",
        label_b: str = "model_b",
    ) -> dict[str, Any]:
        suite_results = []
        for suite in self.eval_config.suites:
            suite_results.append(
                self.run_suite(
                    suite,
                    responses_a,
                    responses_b,
                    label_a=label_a,
                    label_b=label_b,
                )
            )
        # Micro-average winning score across all judged items.
        total_a = sum(s["wins"][label_a] for s in suite_results)
        total_b = sum(s["wins"][label_b] for s in suite_results)
        total_tie = sum(s["wins"]["tie"] for s in suite_results)
        return {
            "suites": suite_results,
            "aggregate": {
                "wins": {label_a: total_a, label_b: total_b, "tie": total_tie},
                "n": total_a + total_b + total_tie,
                "winning_score": {
                    label_a: winning_score(total_a, total_b, total_tie),
                    label_b: winning_score(total_b, total_a, total_tie),
                },
            },
            "config": {
                "judge_model": self.eval_config.judge_model,
                "judge_backend": self.backend,
                "position_swap": self.eval_config.position_swap,
                "mock": self.force_mock,
            },
        }


def write_eval_report(report: dict[str, Any], path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as handle:
        json.dump(report, handle, indent=2)
        handle.write("\n")
    return path


def placeholder_model_responses(prompts: list[dict[str, str]], *, tag: str) -> dict[str, str]:
    """Draft helper: fabricate responses until real model generations exist."""
    out: dict[str, str] = {}
    for idx, item in enumerate(prompts):
        instruction = item["instruction"]
        suffix = " " + ("improved answer." * (3 if tag == "jev_filtered" else 2))
        out[str(idx)] = f"[{tag}] {instruction[:80]}::{suffix}"
    return out
