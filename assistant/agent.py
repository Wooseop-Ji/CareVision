"""Guardian agent loop: RAG → tools → sLLM (or rules) under harness limits."""

from __future__ import annotations

import re
from typing import Any, Optional

from . import harness
from .config import load_assistant_config
from .rag import format_context, search_knowledge
from .sllm import chat_ollama, rules_reply, sllm_status
from .tools import call_tool, dump_json, tool_catalog_text

_SYS = """당신은 CareVision 돌봄 모니터링 어시스턴트입니다.
낙상·복약 상태와 제공된 지식(RAG)만 근거로 한국어로 짧고 명확히 답하세요.
의료 진단·처방은 하지 마세요. 위급하면 119 연락을 권하세요.
도구 결과가 JSON으로 주어지면 사실만 요약하세요."""


def _pick_tools(question: str) -> list[tuple[str, dict[str, Any]]]:
    q = (question or "").lower()
    plan: list[tuple[str, dict[str, Any]]] = []
    plan.append(("search_knowledge", {"query": question}))
    plan.append(("get_fall_status", {}))
    plan.append(("get_medication_status", {}))
    if any(k in q for k in ("알림", "이벤트", "최근", "히스토리", "history")):
        plan.append(("get_recent_events", {"limit": 12}))
    if any(k in q for k in ("스케줄", "일정", "몇 시", "schedule")):
        plan.append(("get_schedule", {}))
    # Deduplicate by name, preserve order
    seen: set[str] = set()
    out: list[tuple[str, dict[str, Any]]] = []
    for name, args in plan:
        if name in seen:
            continue
        seen.add(name)
        out.append((name, args))
    return out


def run_assistant(
    question: str,
    *,
    client_id: str = "default",
    history: Optional[list[dict[str, str]]] = None,
) -> dict[str, Any]:
    cfg = load_assistant_config()
    if not cfg.get("enabled", True):
        return {"ok": False, "error": "assistant disabled", "answer": "어시스턴트가 꺼져 있습니다."}

    ok, err = harness.check_rate_limit(client_id)
    if not ok:
        harness.audit({"kind": "rate_limit", "client": client_id})
        return {"ok": False, "error": err, "answer": err}

    q = (question or "").strip()
    if not q:
        return {"ok": False, "error": "empty question", "answer": "질문을 입력해 주세요."}

    harness.audit({"kind": "query", "client": client_id, "question": q[:500]})

    # --- Agent steps (bounded by harness) ---
    tool_results: dict[str, Any] = {}
    tool_trace: list[dict[str, Any]] = []
    steps = 0
    budget = harness.max_steps()

    for name, args in _pick_tools(q):
        if steps >= budget:
            break
        if name not in harness.allowed_tools():
            continue
        # search_knowledge also feeds RAG block
        res = call_tool(name, args)
        steps += 1
        tool_trace.append({"tool": name, "ok": res.get("ok"), "preview": str(res)[:240]})
        if res.get("ok"):
            tool_results[name] = res.get("result")

    rag_hits = tool_results.get("search_knowledge")
    if not isinstance(rag_hits, list):
        rag_hits = search_knowledge(q)
        tool_results["search_knowledge"] = rag_hits

    rag_ctx = format_context(rag_hits if isinstance(rag_hits, list) else [])
    status = sllm_status()
    backend = "rules"

    messages: list[dict[str, str]] = [
        {"role": "system", "content": _SYS},
        {
            "role": "user",
            "content": (
                f"질문: {q}\n\n"
                f"허용 도구:\n{tool_catalog_text()}\n\n"
                f"도구 결과 JSON:\n{dump_json(tool_results)}\n\n"
                f"RAG 근거:\n{rag_ctx}\n\n"
                "위 사실만으로 보호자에게 답하세요."
            ),
        },
    ]
    if history:
        # Keep last 2 turns only (token budget)
        for turn in history[-4:]:
            if turn.get("role") in ("user", "assistant") and turn.get("content"):
                messages.insert(-1, {"role": turn["role"], "content": str(turn["content"])[:800]})

    answer: Optional[str] = None
    if status.get("reachable"):
        answer = chat_ollama(messages)
        if answer:
            backend = "ollama"

    if not answer:
        answer = rules_reply(q, tool_results=tool_results, rag_hits=rag_hits or [])
        backend = "rules"

    # Soft trim
    max_chars = int((cfg.get("harness") or {}).get("max_tokens_reply") or 600) * 4
    if len(answer) > max_chars:
        answer = answer[: max_chars - 20].rstrip() + "…"

    answer = harness.with_disclaimer(answer)
    # Strip accidental tool-call markup if model emits it
    answer = re.sub(r"<tool_call>[\s\S]*?</tool_call>", "", answer).strip()

    out = {
        "ok": True,
        "answer": answer,
        "backend": backend,
        "sllm": status,
        "steps_used": steps,
        "max_steps": budget,
        "rag": [{"source": h.get("source"), "title": h.get("title"), "score": h.get("score")} for h in (rag_hits or [])],
        "tools": tool_trace,
        "harness": {
            "allow_write_tools": bool((cfg.get("harness") or {}).get("allow_write_tools")),
            "rate_limit_per_min": (cfg.get("harness") or {}).get("rate_limit_per_min"),
        },
    }
    harness.audit({"kind": "answer", "backend": backend, "steps": steps, "rag_n": len(rag_hits or [])})
    return out
