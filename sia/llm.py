"""Thin client for the local llama.cpp server (OpenAI-compatible HTTP API).

Structured output: we pass a JSON Schema as `response_format`; llama.cpp turns
it into a grammar and the sampler can only emit tokens that keep the output
valid against it. So malformed JSON cannot happen; wrong *content* still can,
which is what the verifier is for.
"""
import json
import time

import requests

from sia import config

_CFG = config.load()
# llm.api_key (in git-ignored config.local.yaml) is sent as a bearer token. The XR5610's servers
# listen on the network and refuse requests without it; the local server ignores it.
_HEADERS = {"Authorization": f"Bearer {_CFG['llm']['api_key']}"} if _CFG["llm"].get("api_key") else {}
RETRY_FOR_S = 180          # llama-server crashed once mid-run (access violation); serve.ps1 restarts it


def _post(url: str, body: dict, timeout: float) -> requests.Response:
    """POST, waiting out a server that is down or restarting (connection refused).
    Other errors (timeouts, HTTP 4xx/5xx) are raised at once: retrying would hide them."""
    deadline = time.time() + RETRY_FOR_S
    while True:
        try:
            r = requests.post(url, json=body, timeout=timeout, headers=_HEADERS)
            r.raise_for_status()
            return r
        except requests.ConnectionError:
            if time.time() > deadline:
                raise
            print(f"    (server at {url} not reachable, retrying in 5 s)", flush=True)
            time.sleep(5)


def chat_json(system: str, user: str, schema: dict, temperature: float, effort: str | None = None,
              max_tokens: int | None = None) -> dict:
    """One chat call constrained to `schema`. Returns {"data", "usage", "seconds"}.

    max_tokens caps everything the model generates, INCLUDING gpt-oss's hidden reasoning,
    which comes first. Too small a cap cuts the JSON off or leaves it empty; that is
    reported as a clear error rather than a JSON parse failure."""
    cfg = _CFG["llm"]
    body = {
        "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
        "temperature": temperature,
        "max_tokens": max_tokens or cfg["max_tokens"],
        "response_format": {"type": "json_schema", "json_schema": {"name": "out", "schema": schema, "strict": True}},
        "chat_template_kwargs": {"reasoning_effort": effort or cfg["reasoning_effort"]},
    }
    t0 = time.time()
    r = _post(f"{cfg['base_url']}/chat/completions", body, cfg["timeout_s"])
    out = r.json()
    choice = out["choices"][0]
    text = choice["message"].get("content") or ""
    if choice.get("finish_reason") == "length":
        used = out.get("usage", {}).get("completion_tokens")
        raise RuntimeError(f"output cut off at max_tokens ({used} tokens incl. reasoning; "
                           f"{len(text)} chars of answer written)")
    return {"data": json.loads(text), "usage": out.get("usage", {}), "seconds": round(time.time() - t0, 2),
            "timings": out.get("timings", {})}


def embed(texts: list[str]) -> list[list[float]]:
    cfg = _CFG["embed"]
    r = _post(f"{cfg['base_url']}/embeddings", {"input": texts, "model": cfg["model"]}, 60)
    return [d["embedding"] for d in r.json()["data"]]


def model_name() -> str:
    """Ask the server which model it actually has loaded (logged with every question)."""
    try:
        r = requests.get(f"{_CFG['llm']['base_url']}/models", timeout=5, headers=_HEADERS)
        return r.json()["data"][0]["id"]
    except Exception:  # noqa: BLE001  (informational only)
        return _CFG["llm"]["model"]
