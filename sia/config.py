"""Load config.yaml, then overlay config.local.yaml (private, git-ignored) on top.

SIA_LLM_URL, if set, replaces llm.base_url: eval.experiment uses it to send
each run to a different llama-server (a slot on this PC or a GPU on another box).
"""
import os
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent


def _merge(base: dict, over: dict) -> dict:
    for key, val in over.items():
        if isinstance(val, dict) and isinstance(base.get(key), dict):
            _merge(base[key], val)
        else:
            base[key] = val
    return base


def load() -> dict:
    cfg = yaml.safe_load((ROOT / "config.yaml").read_text())
    local = ROOT / "config.local.yaml"
    if local.exists():
        _merge(cfg, yaml.safe_load(local.read_text()) or {})
    if os.environ.get("SIA_LLM_URL"):
        cfg["llm"]["base_url"] = os.environ["SIA_LLM_URL"]
    return cfg
