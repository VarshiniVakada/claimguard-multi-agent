import json
import time
import urllib.error
import urllib.request
from typing import Tuple

from app.config import OLLAMA_BASE_URL, OLLAMA_MODEL


def generate_with_ollama(
    prompt: str,
    system_prompt: str = "",
    temperature: float = 0.2,
    timeout: int = 120,
) -> Tuple[str, int, bool, str]:
    """
    Call the local Ollama server (/api/generate).
    Returns (response_text, latency_ms, used_ollama, error_message).
    """
    url = f"{OLLAMA_BASE_URL.rstrip('/')}/api/generate"
    payload = {
        "model": OLLAMA_MODEL,
        "prompt": prompt,
        "stream": False,
        "options": {
            "temperature": temperature,
            "num_predict": 320,
        },
    }
    if system_prompt:
        payload["system"] = system_prompt

    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=data,
        method="POST",
        headers={"Content-Type": "application/json"},
    )

    start = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            body = json.loads(resp.read().decode("utf-8"))
            latency_ms = int((time.perf_counter() - start) * 1000)
            return str(body.get("response", "")).strip(), latency_ms, True, ""
    except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
        latency_ms = int((time.perf_counter() - start) * 1000)
        return "", latency_ms, False, f"Ollama unavailable ({OLLAMA_BASE_URL}, model={OLLAMA_MODEL}): {exc}"
