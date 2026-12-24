"""Unified local Ollama multimodal client (deterministic, zero external API)."""

from __future__ import annotations

import base64
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import requests

OLLAMA_CHAT_URL = "http://localhost:11434/api/chat"


def _encode_image(path: str | Path) -> str:
    return base64.b64encode(Path(path).read_bytes()).decode("ascii")


def query_ollama_vlm(
    model: str,
    prompt: str,
    image_paths: Sequence[str | Path],
    system: Optional[str] = None,
    temperature: float = 0.0,
    timeout: int = 240,
    num_predict: int = 128,
) -> Dict:
    """Send a multimodal prompt + PNG images to local Ollama and return response + metrics."""
    messages = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append(
        {
            "role": "user",
            "content": prompt,
            "images": [_encode_image(p) for p in image_paths],
        }
    )

    payload = {
        "model": model,
        "messages": messages,
        "stream": False,
        "options": {
            "temperature": temperature,
            "num_predict": num_predict,
        },
    }

    t0 = time.perf_counter()
    resp = requests.post(OLLAMA_CHAT_URL, json=payload, timeout=timeout)
    elapsed = time.perf_counter() - t0
    resp.raise_for_status()
    data = resp.json()

    return {
        "model": model,
        "content": str(data.get("message", {}).get("content", "")).strip(),
        "elapsed_s": round(elapsed, 3),
        "prompt_eval_count": data.get("prompt_eval_count"),
        "eval_count": data.get("eval_count"),
        "total_duration_s": round((data.get("total_duration") or 0) / 1e9, 3),
    }
