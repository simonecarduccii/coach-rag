"""Minimal Ollama HTTP client (stdlib only, local server, no API keys)."""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from typing import Any

DEFAULT_URL = os.environ.get("OLLAMA_HOST", "http://localhost:11434")
EMBED_MODEL = "nomic-embed-text"
LLM_MODEL = os.environ.get("COACH_RAG_LLM", "qwen2.5-coder:7b")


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


def generate(
    prompt: str,
    model: str = LLM_MODEL,
    max_tokens: int = 400,
    base_url: str = DEFAULT_URL,
    timeout: float = 120.0,
) -> str:
    """Single-shot, deterministic (temperature 0) completion."""
    payload = {
        "model": model,
        "prompt": prompt,
        "stream": False,
        "options": {"temperature": 0, "num_predict": max_tokens, "seed": 0},
    }
    return str(post_json("/api/generate", payload, base_url, timeout).get("response", ""))
