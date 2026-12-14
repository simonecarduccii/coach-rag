"""Minimal Ollama HTTP client (stdlib only, local server, no API keys)."""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from typing import Any

DEFAULT_URL = os.environ.get("OLLAMA_HOST", "http://localhost:11434")
EMBED_MODEL = "nomic-embed-text"
LLM_MODEL = os.environ.get("COACH_RAG_LLM", "qwen3:8b")
# Models that "think" by default (qwen3...): we always switch thinking off.
THINKING_PREFIXES = ("qwen3", "deepseek-r1", "gpt-oss")
# A fixed context size: Ollama reloads a model whenever a request asks for a different
# num_ctx, which is slow when several local tools share the same server.
NUM_CTX = int(os.environ.get("COACH_RAG_NUM_CTX", "8192"))


class OllamaError(RuntimeError):
    """Raised when the local Ollama server is unreachable or returns an error."""


def post_json(
    path: str, payload: dict[str, Any], base_url: str = DEFAULT_URL, timeout: float = 120.0
) -> dict[str, Any]:
    """POST a JSON payload to Ollama and decode the JSON response."""
    req = urllib.request.Request(
        base_url.rstrip("/") + path,
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            body = json.loads(resp.read())
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        raise OllamaError(
            f"Ollama request to {base_url}{path} failed: {exc}. "
            "Is `ollama serve` running? Set OLLAMA_HOST to point elsewhere."
        ) from exc
    except json.JSONDecodeError as exc:
        raise OllamaError(f"Ollama returned invalid JSON for {path}: {exc}") from exc
    if not isinstance(body, dict):
        raise OllamaError(f"Ollama returned {type(body).__name__} for {path}, expected an object")
    if "error" in body:
        raise OllamaError(f"Ollama error for {path}: {body['error']}")
    return body


def is_available(
    model: str | None = None, base_url: str = DEFAULT_URL, timeout: float = 2.0
) -> bool:
    """True if the server answers and (optionally) has ``model`` pulled."""
    try:
        with urllib.request.urlopen(base_url.rstrip("/") + "/api/tags", timeout=timeout) as resp:
            names = [m["name"] for m in json.loads(resp.read()).get("models", [])]
    except (OSError, json.JSONDecodeError, KeyError, TypeError, AttributeError):
        return False
    if model is None:
        return True
    return any(n == model or n.split(":")[0] == model for n in names)


def _supports_think(model: str) -> bool:
    return model.rsplit("/", maxsplit=1)[-1].startswith(THINKING_PREFIXES)


def generate(
    prompt: str,
    model: str = LLM_MODEL,
    max_tokens: int = 400,
    base_url: str = DEFAULT_URL,
    timeout: float = 120.0,
) -> str:
    """Single-shot, deterministic (temperature 0) completion, thinking off."""
    payload: dict[str, Any] = {
        "model": model,
        "prompt": prompt,
        "stream": False,
        "options": {"temperature": 0, "num_predict": max_tokens, "seed": 0, "num_ctx": NUM_CTX},
    }
    if _supports_think(model):
        payload["think"] = False
    return str(post_json("/api/generate", payload, base_url, timeout).get("response", ""))


def yes_no_logit(
    prompt: str, model: str = LLM_MODEL, base_url: str = DEFAULT_URL, timeout: float = 120.0
) -> float:
    """log P(yes) - log P(no) for the first answer token (a graded relevance/entailment score).

    Uses Ollama's ``logprobs``. If one side is missing from the top-20 alternatives, its
    log-probability is bounded by the least likely alternative returned.
    """
    payload: dict[str, Any] = {
        "model": model,
        "prompt": prompt,
        "stream": False,
        "logprobs": True,
        "top_logprobs": 20,
        "options": {"temperature": 0, "num_predict": 1, "seed": 0, "num_ctx": NUM_CTX},
    }
    if _supports_think(model):
        payload["think"] = False
    body = post_json("/api/generate", payload, base_url, timeout)
    try:
        top = body["logprobs"][0]["top_logprobs"]
        pairs = [(str(t["token"]).strip().lower(), float(t["logprob"])) for t in top]
    except (KeyError, IndexError, TypeError, ValueError) as exc:
        raise OllamaError(f"no logprobs in the response of {model!r} (Ollama >= 0.12?)") from exc
    if not pairs:
        raise OllamaError(f"empty logprobs from {model!r}")
    floor = min(lp for _, lp in pairs) - 1.0
    yes = max((lp for t, lp in pairs if t == "yes"), default=floor)
    no = max((lp for t, lp in pairs if t == "no"), default=floor)
    return yes - no
