"""Tool registry for the CareVision guardian agent."""

from __future__ import annotations

import json
from typing import Any, Callable, Optional

from . import harness
from .rag import search_knowledge

ToolFn = Callable[[dict[str, Any]], Any]

_CTX: dict[str, Any] = {}


def bind_context(**kwargs: Any) -> None:
    """Inject live CareVision callables/state from main.py."""
    _CTX.update(kwargs)


def _tool_get_fall_status(_args: dict[str, Any]) -> dict[str, Any]:
    get_live = _CTX.get("get_live_status")
    engine = _CTX.get("engine_state") or {}
    live = get_live() if callable(get_live) else {}
    metrics = (live or {}).get("metrics") or {}
    return {
        "running": bool(engine.get("running")),
        "fps": engine.get("fps"),
        "status": live.get("status"),
        "final": metrics.get("final") or live.get("status"),
        "pose": metrics.get("pose") or live.get("pose"),
        "person_count": live.get("person_count") or 0,
        "hip_pct": metrics.get("hip_pct"),
    }


def _tool_get_medication_status(_args: dict[str, Any]) -> dict[str, Any]:
    fn = _CTX.get("medication_public_status")
    gesture_fn = _CTX.get("get_medication_gesture_status")
    gesture = gesture_fn() if callable(gesture_fn) else None
    if callable(fn):
        return fn(gesture) if gesture is not None else fn()
    return {}


def _tool_get_recent_events(args: dict[str, Any]) -> list[dict[str, Any]]:
    events = _CTX.get("events")
    if callable(events):
        events = events()
    events = list(events or [])
    limit = int(args.get("limit") or 15)
    slim: list[dict[str, Any]] = []
    for e in events[-limit:]:
        if not isinstance(e, dict):
            continue
        slim.append(
            {
                "type": e.get("type"),
                "msg": e.get("msg"),
                "ts": e.get("ts"),
                "label": e.get("label"),
                "final": e.get("final"),
            }
        )
    return slim


def _tool_get_schedule(_args: dict[str, Any]) -> dict[str, Any]:
    fn = _CTX.get("load_schedule")
    return fn() if callable(fn) else {}


def _tool_search_knowledge(args: dict[str, Any]) -> list[dict[str, Any]]:
    q = str(args.get("query") or args.get("q") or "")
    return search_knowledge(q)


def _tool_mark_taken(args: dict[str, Any]) -> dict[str, Any]:
    fn = _CTX.get("mark_taken")
    if not callable(fn):
        return {"ok": False, "error": "mark_taken not bound"}
    slot_id = args.get("slot_id")
    return fn(slot_id=slot_id, source="assistant")


def _tool_set_force_watch(args: dict[str, Any]) -> dict[str, Any]:
    fn = _CTX.get("set_force_watch")
    if not callable(fn):
        return {"ok": False, "error": "set_force_watch not bound"}
    enabled = bool(args.get("enabled", True))
    return fn(enabled)


TOOLS: dict[str, ToolFn] = {
    "get_fall_status": _tool_get_fall_status,
    "get_medication_status": _tool_get_medication_status,
    "get_recent_events": _tool_get_recent_events,
    "get_schedule": _tool_get_schedule,
    "search_knowledge": _tool_search_knowledge,
    "mark_taken": _tool_mark_taken,
    "set_force_watch": _tool_set_force_watch,
}

TOOL_SPECS = [
    {
        "name": "get_fall_status",
        "description": "현재 낙상 모니터링·포즈 상태 조회",
        "args": {},
    },
    {
        "name": "get_medication_status",
        "description": "오늘 복약 슬롯·미복용 상태 조회",
        "args": {},
    },
    {
        "name": "get_recent_events",
        "description": "최근 SSE 이벤트(낙상/복약 알림) 조회",
        "args": {"limit": "int optional"},
    },
    {
        "name": "get_schedule",
        "description": "복약 스케줄 JSON 조회",
        "args": {},
    },
    {
        "name": "search_knowledge",
        "description": "운영/낙상/복약 매뉴얼 RAG 검색",
        "args": {"query": "string"},
    },
]


def call_tool(name: str, args: Optional[dict[str, Any]] = None) -> dict[str, Any]:
    ok, err = harness.ensure_tool_allowed(name)
    if not ok:
        return {"ok": False, "error": err}
    fn = TOOLS.get(name)
    if fn is None:
        return {"ok": False, "error": f"unknown tool: {name}"}
    try:
        result = fn(args or {})
        harness.audit({"kind": "tool", "name": name, "args": args or {}, "ok": True})
        return {"ok": True, "name": name, "result": result}
    except Exception as exc:
        harness.audit(
            {"kind": "tool", "name": name, "args": args or {}, "ok": False, "error": str(exc)}
        )
        return {"ok": False, "name": name, "error": str(exc)}


def tool_catalog_text() -> str:
    allowed = harness.allowed_tools()
    lines = []
    for spec in TOOL_SPECS:
        if spec["name"] in allowed:
            lines.append(f"- {spec['name']}: {spec['description']}")
    return "\n".join(lines) or "(허용된 도구 없음)"


def dump_json(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False, default=str)[:4000]
