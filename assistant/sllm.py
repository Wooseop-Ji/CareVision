"""sLLM client (Ollama) with rule-based fallback."""

from __future__ import annotations

import json
import urllib.error
import urllib.request
from typing import Any, Optional

from .config import load_assistant_config


def sllm_status() -> dict[str, Any]:
    cfg = load_assistant_config().get("sllm") or {}
    base = str(cfg.get("base_url") or "http://127.0.0.1:11434").rstrip("/")
    model = str(cfg.get("model") or "qwen2.5:1.5b")
    ok = False
    detail = ""
    try:
        req = urllib.request.Request(f"{base}/api/tags", method="GET")
        with urllib.request.urlopen(req, timeout=2.5) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            names = [m.get("name") for m in (data.get("models") or [])]
            ok = True
            detail = ", ".join(names[:8]) if names else "no models"
    except Exception as exc:
        detail = str(exc)
    return {
        "provider": cfg.get("provider") or "ollama",
        "base_url": base,
        "model": model,
        "reachable": ok,
        "detail": detail,
        "fallback": cfg.get("fallback") or "rules",
    }


def chat_ollama(
    messages: list[dict[str, str]],
    *,
    temperature: float = 0.2,
) -> Optional[str]:
    cfg = load_assistant_config().get("sllm") or {}
    base = str(cfg.get("base_url") or "http://127.0.0.1:11434").rstrip("/")
    model = str(cfg.get("model") or "qwen2.5:1.5b")
    timeout = float(cfg.get("timeout_s") or 45)
    payload = {
        "model": model,
        "messages": messages,
        "stream": False,
        "options": {"temperature": temperature},
    }
    body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        f"{base}/api/chat",
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        msg = (data.get("message") or {}).get("content")
        return str(msg).strip() if msg else None
    except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, OSError):
        return None


def rules_reply(
    question: str,
    *,
    tool_results: dict[str, Any],
    rag_hits: list[dict[str, Any]],
) -> str:
    """Deterministic Korean reply when sLLM is unavailable."""
    q = (question or "").lower()
    lines: list[str] = []
    lines.append("CareVision 어시스턴트 (규칙 폴백 · sLLM 미연결)")

    fall = tool_results.get("get_fall_status") or {}
    med = tool_results.get("get_medication_status") or {}
    events = tool_results.get("get_recent_events") or []

    want_fall = any(k in q for k in ("낙상", "쓰러", "응급", "위험", "fall"))
    want_med = any(k in q for k in ("복약", "약", "미복", "medication", "pill"))
    want_status = any(k in q for k in ("상태", "지금", "요약", "어때", "현황")) or (
        not want_fall and not want_med
    )

    if want_status or want_fall:
        running = fall.get("running")
        final = fall.get("final") or fall.get("status") or "알 수 없음"
        lines.append(
            f"· 모니터링: {'작동 중' if running else '중지'} · 판정/상태: {final}"
            f" · 사람 수: {fall.get('person_count', 0)} · FPS: {fall.get('fps', 0)}"
        )
        recent_fall = [e for e in events if e.get("type") == "fall"]
        if recent_fall:
            lines.append(f"· 최근 낙상 알림: {len(recent_fall)}건 (히스토리 기준)")
        else:
            lines.append("· 최근 히스토리에 낙상 알림은 없습니다.")

    if want_status or want_med:
        slots = med.get("slots") or []
        if slots:
            bits = []
            for s in slots:
                bits.append(f"{s.get('label') or s.get('id')}: {s.get('status') or '?'}")
            lines.append("· 오늘 복약: " + " / ".join(bits))
        else:
            lines.append("· 복약 슬롯 정보가 없습니다.")
        missed = [s for s in slots if s.get("status") == "missed"]
        if missed:
            lines.append(
                "· 미복용: "
                + ", ".join(s.get("label") or s.get("id") for s in missed)
                + " — 전화로 확인해 주세요."
            )

    if rag_hits:
        lines.append("· 관련 안내:")
        for h in rag_hits[:2]:
            snippet = (h.get("text") or "").split("\n")
            tip = next((x for x in snippet if x.strip() and not x.startswith("#")), "")
            if tip:
                lines.append(f"  - ({h.get('source')}) {tip.strip()[:120]}")

    lines.append("· Ollama를 켜면 더 자연스러운 답변이 가능합니다 (assistant_config.json).")
    return "\n".join(lines)
