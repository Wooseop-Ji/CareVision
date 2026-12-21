"""Agent harness: rate limits, tool allowlist, step caps, audit log."""

from __future__ import annotations

import json
import threading
import time
from collections import deque
from pathlib import Path
from typing import Any, Callable, Optional

from .config import load_assistant_config, root_dir

READ_TOOLS = frozenset(
    {
        "get_fall_status",
        "get_medication_status",
        "get_recent_events",
        "get_schedule",
        "search_knowledge",
    }
)
WRITE_TOOLS = frozenset({"mark_taken", "set_force_watch"})

_lock = threading.Lock()
_hits: deque[float] = deque()
_audit_path: Optional[Path] = None


def _cfg() -> dict[str, Any]:
    return load_assistant_config().get("harness") or {}


def allowed_tools() -> set[str]:
    tools = set(READ_TOOLS)
    if bool(_cfg().get("allow_write_tools")):
        tools |= set(WRITE_TOOLS)
    return tools


def max_steps() -> int:
    return max(1, min(8, int(_cfg().get("max_steps") or 4)))


def check_rate_limit(client_id: str = "default") -> tuple[bool, str]:
    limit = int(_cfg().get("rate_limit_per_min") or 20)
    now = time.time()
    with _lock:
        while _hits and now - _hits[0] > 60:
            _hits.popleft()
        if len(_hits) >= limit:
            return False, f"분당 요청 한도({limit})를 초과했습니다. 잠시 후 다시 시도해 주세요."
        _hits.append(now)
    return True, ""


def ensure_tool_allowed(name: str) -> tuple[bool, str]:
    if name not in allowed_tools():
        return False, f"도구 '{name}'은(는) 하네스에서 허용되지 않습니다."
    return True, ""


def audit(event: dict[str, Any]) -> None:
    global _audit_path
    path_str = _cfg().get("audit_log") or "reports/assistant_audit.jsonl"
    path = root_dir() / path_str
    path.parent.mkdir(parents=True, exist_ok=True)
    row = dict(event)
    row.setdefault("ts", time.time())
    try:
        with path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    except Exception:
        pass


def with_disclaimer(text: str) -> str:
    if not bool(_cfg().get("medical_disclaimer", True)):
        return text
    note = (
        "\n\n---\n"
        "참고: CareVision 어시스턴트는 돌봄 모니터링 안내용이며, "
        "진단·처방·응급의료를 대체하지 않습니다. 위급 시 119에 연락하세요."
    )
    if note.strip() in text:
        return text
    return (text or "").rstrip() + note


def run_bounded(
    steps: list[Callable[[], Any]],
    *,
    max_n: Optional[int] = None,
) -> list[Any]:
    """Execute at most max_n callables (harness step budget helper)."""
    n = max_n if max_n is not None else max_steps()
    out: list[Any] = []
    for i, fn in enumerate(steps):
        if i >= n:
            break
        out.append(fn())
    return out
