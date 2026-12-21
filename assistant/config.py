from __future__ import annotations

import json
from pathlib import Path
from typing import Any

_ROOT = Path(__file__).resolve().parent.parent
_CFG_PATH = _ROOT / "assistant_config.json"
_DEFAULT: dict[str, Any] = {
    "enabled": True,
    "sllm": {
        "provider": "ollama",
        "base_url": "http://127.0.0.1:11434",
        "model": "qwen2.5:1.5b",
        "timeout_s": 45,
        "fallback": "rules",
    },
    "rag": {"knowledge_dir": "knowledge", "top_k": 3, "min_score": 0.02},
    "harness": {
        "max_steps": 4,
        "max_tokens_reply": 600,
        "rate_limit_per_min": 20,
        "allow_write_tools": False,
        "audit_log": "reports/assistant_audit.jsonl",
        "medical_disclaimer": True,
    },
}


def load_assistant_config() -> dict[str, Any]:
    cfg = json.loads(json.dumps(_DEFAULT))
    if _CFG_PATH.is_file():
        try:
            data = json.loads(_CFG_PATH.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                for section in ("sllm", "rag", "harness"):
                    if isinstance(data.get(section), dict):
                        cfg[section].update(data[section])
                if "enabled" in data:
                    cfg["enabled"] = bool(data["enabled"])
        except Exception:
            pass
    return cfg


def root_dir() -> Path:
    return _ROOT
