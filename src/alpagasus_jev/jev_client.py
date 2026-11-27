from __future__ import annotations

import hashlib
import json
import os
import random
import time
from dataclasses import dataclass
from typing import Any, Literal
from urllib import error, request

from .config import JevConfig
from .types import AlpacaExample

BackendName = Literal["auto", "openrouter", "ollama", "mock"]

ACCURACY_CRITERIA = {
    "true": (
        "The response correctly and completely addresses the instruction and input. "
        "Facts are accurate, the answer is on-topic, and the quality would be useful "
        "for instruction fine-tuning."
    ),
    "false": (
        "The response is inaccurate, irrelevant, incomplete, contradictory, or otherwise "
        "low quality. It would harm instruction fine-tuning if kept."
    ),
}


@dataclass
class JevDecision:
    probability: float
    model: str
    answer: dict[str, Any]
    cost_usd: float
    mock: bool = False
    backend: str = "openrouter"


class JevClient:
    """Quality scorer via OpenRouter JEV, local Ollama decision models, or mock."""

    def __init__(
        self,
        config: JevConfig,
        *,
        api_key: str | None = None,
        force_mock: bool = False,
        backend: BackendName | None = None,
    ):
        self.config = config
        self.api_key = api_key if api_key is not None else os.environ.get("OPENROUTER_API_KEY")
        self.backend: BackendName = backend or config.backend  # type: ignore[assignment]
        if force_mock:
            self.backend = "mock"
        elif self.backend == "auto":
            self.backend = self._resolve_auto_backend()

    def _resolve_auto_backend(self) -> BackendName:
        if self.api_key:
            return "openrouter"
        if self._ollama_reachable():
            return "ollama"
        return "mock"

    def _ollama_reachable(self) -> bool:
        try:
            req = request.Request(f"{self.config.ollama_host.rstrip('/')}/api/tags", method="GET")
            with request.urlopen(req, timeout=2) as resp:
                return 200 <= resp.status < 300
        except Exception:
            return False

    def score_example(self, example: AlpacaExample, *, dimension: str | None = None) -> JevDecision:
        dimension = dimension or self.config.dimension
        if self.backend == "mock":
            return self._mock_score(example, dimension=dimension)
        if self.backend == "ollama":
            return self._ollama_decision_score(example, dimension=dimension)
        if self.backend == "openrouter":
            return self._remote_score(example, dimension=dimension)
        raise ValueError(f"Unknown backend: {self.backend}")

    def _quality_questions(self, dimension: str) -> dict[str, Any]:
        return {
            "is_high_quality": {
                "type": "noul",
                "instructions": (
                    f"Is this AI assistant response high-quality with respect to {dimension} "
                    "for the given instruction and input?"
                ),
                "criteria": ACCURACY_CRITERIA,
            }
        }

    def _state_payload(self, example: AlpacaExample) -> dict[str, str]:
        output = example.output.strip()
        if len(output) > self.config.max_state_chars:
            output = output[: self.config.max_state_chars]
        return {
            "instruction": example.instruction.strip(),
            "input": example.input.strip(),
            "response": output,
        }

    def _build_payload(self, example: AlpacaExample, dimension: str) -> dict[str, Any]:
        return {
            "model": self.config.model,
            "state": self._state_payload(example),
            "questions": self._quality_questions(dimension),
        }

    def _remote_score(self, example: AlpacaExample, *, dimension: str) -> JevDecision:
        if not self.api_key:
            raise RuntimeError("OPENROUTER_API_KEY is required for the openrouter backend")

        payload = self._build_payload(example, dimension)
        body = json.dumps(payload).encode("utf-8")
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
            "HTTP-Referer": "https://github.com/alpagasus-jev",
            "X-Title": "alpagasus-jev",
        }

        last_error: Exception | None = None
        for attempt in range(self.config.max_retries):
            req = request.Request(
                self.config.endpoint,
                data=body,
                headers=headers,
                method="POST",
            )
            try:
                with request.urlopen(req, timeout=self.config.timeout_s) as resp:
                    data = json.loads(resp.read().decode("utf-8"))
                return self._decision_from_answers(
                    data,
                    default_model=self.config.model,
                    backend="openrouter",
                )
            except error.HTTPError as exc:
                last_error = exc
                if exc.code in {413} and attempt + 1 < self.config.max_retries:
                    payload["state"]["response"] = str(payload["state"]["response"])[
                        : max(500, len(str(payload["state"]["response"])) // 2)
                    ]
                    body = json.dumps(payload).encode("utf-8")
                    continue
                if exc.code in {429, 500, 502, 503} and attempt + 1 < self.config.max_retries:
                    time.sleep(2**attempt)
                    continue
                raise
            except (error.URLError, TimeoutError, json.JSONDecodeError, KeyError, TypeError, ValueError) as exc:
                last_error = exc
                if attempt + 1 < self.config.max_retries:
                    time.sleep(2**attempt)
                    continue
                raise

        raise RuntimeError(f"JEV scoring failed after retries: {last_error}")

    def _ollama_decision_score(self, example: AlpacaExample, *, dimension: str) -> JevDecision:
        """Score with a real Ollama decision model via /v1/systemone (Jev-compatible)."""
        model = self.config.ollama_model
        payload = {
            "model": model,
            "state": self._state_payload(example),
            "questions": self._quality_questions(dimension),
        }
        body = json.dumps(payload).encode("utf-8")
        url = f"{self.config.ollama_host.rstrip('/')}{self.config.ollama_endpoint}"
        last_error: Exception | None = None

        for attempt in range(self.config.max_retries):
            req = request.Request(
                url,
                data=body,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            try:
                with request.urlopen(req, timeout=self.config.timeout_s) as resp:
                    data = json.loads(resp.read().decode("utf-8"))
                return self._decision_from_answers(
                    data,
                    default_model=f"ollama/{model}",
                    backend="ollama",
                )
            except error.HTTPError as exc:
                last_error = exc
                detail = ""
                try:
                    detail = exc.read().decode("utf-8", errors="replace")
                except Exception:
                    detail = str(exc)
                if exc.code == 404:
                    raise RuntimeError(
                        f"Ollama decision model '{model}' not found or endpoint missing. "
                        f"Pull with: ollama pull {model}. Detail: {detail}"
                    ) from exc
                if attempt + 1 < self.config.max_retries and exc.code in {429, 500, 502, 503}:
                    time.sleep(2**attempt)
                    continue
                raise RuntimeError(f"Ollama /v1/systemone failed ({exc.code}): {detail}") from exc
            except (error.URLError, TimeoutError, json.JSONDecodeError, KeyError, TypeError, ValueError) as exc:
                last_error = exc
                if attempt + 1 < self.config.max_retries:
                    time.sleep(2**attempt)
                    continue
                raise

        raise RuntimeError(f"Ollama decision scoring failed after retries: {last_error}")

    @staticmethod
    def _decision_from_answers(
        data: dict[str, Any],
        *,
        default_model: str,
        backend: str,
    ) -> JevDecision:
        answer = data["answers"]["is_high_quality"]
        probability = float(answer["noul"])
        usage = data.get("usage") or {}
        cost = float(usage.get("cost") or 0.0)
        return JevDecision(
            probability=probability,
            model=str(data.get("model", default_model)),
            answer=answer,
            cost_usd=cost,
            mock=False,
            backend=backend,
        )

    def _mock_score(self, example: AlpacaExample, *, dimension: str) -> JevDecision:
        """Deterministic heuristic used when no live backend is available."""
        del dimension
        digest = hashlib.sha256(
            f"{example.index}|{example.instruction}|{example.input}|{example.output}".encode()
        ).hexdigest()
        rng = random.Random(int(digest[:16], 16))

        output = example.output.strip()
        instruction = example.instruction.strip()
        score = 0.35
        if len(output) >= 40:
            score += 0.25
        if len(output) >= 120:
            score += 0.15
        if instruction and not output.lower().startswith("i don't know"):
            score += 0.1
        if example.input.strip() and example.input.strip().lower() in output.lower():
            score += 0.08
        score += rng.uniform(-0.08, 0.08)
        probability = min(0.98, max(0.02, score))
        return JevDecision(
            probability=probability,
            model=f"mock/{self.config.model}",
            answer={"type": "noul", "noul": probability},
            cost_usd=0.0,
            mock=True,
            backend="mock",
        )
