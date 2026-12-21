"""Lightweight keyword RAG over knowledge/*.md (no extra ML deps)."""

from __future__ import annotations

import math
import re
from pathlib import Path
from typing import Any, Optional

from .config import load_assistant_config, root_dir

_TOKEN = re.compile(r"[A-Za-z0-9_]+|[가-힣]{2,}")
_DOCS: list[dict[str, Any]] = []
_LOADED = False


def _tokenize(text: str) -> list[str]:
    return [t.lower() for t in _TOKEN.findall(text or "")]


def _chunk_markdown(text: str, source: str) -> list[dict[str, Any]]:
    parts = re.split(r"\n(?=#{1,3}\s)", text.strip())
    chunks: list[dict[str, Any]] = []
    for i, part in enumerate(parts):
        part = part.strip()
        if len(part) < 40:
            continue
        title = part.split("\n", 1)[0].lstrip("# ").strip()
        chunks.append(
            {
                "id": f"{source}#{i}",
                "source": source,
                "title": title,
                "text": part,
                "tokens": _tokenize(part),
            }
        )
    if not chunks and text.strip():
        chunks.append(
            {
                "id": f"{source}#0",
                "source": source,
                "title": source,
                "text": text.strip(),
                "tokens": _tokenize(text),
            }
        )
    return chunks


def reload_index() -> int:
    global _DOCS, _LOADED
    cfg = load_assistant_config().get("rag") or {}
    kdir = root_dir() / str(cfg.get("knowledge_dir") or "knowledge")
    docs: list[dict[str, Any]] = []
    if kdir.is_dir():
        for path in sorted(kdir.glob("*.md")):
            try:
                docs.extend(_chunk_markdown(path.read_text(encoding="utf-8"), path.name))
            except Exception:
                continue
    _DOCS = docs
    _LOADED = True
    return len(_DOCS)


def _ensure() -> None:
    if not _LOADED:
        reload_index()


def _score(query_tokens: list[str], doc_tokens: list[str]) -> float:
    if not query_tokens or not doc_tokens:
        return 0.0
    qset = set(query_tokens)
    dset = set(doc_tokens)
    overlap = qset & dset
    if not overlap:
        return 0.0
    # TF-ish: count overlap / sqrt lengths
    tf = sum(doc_tokens.count(t) for t in overlap)
    return tf / (math.sqrt(len(query_tokens)) * math.sqrt(len(doc_tokens)) + 1e-6)


def search_knowledge(query: str, top_k: Optional[int] = None) -> list[dict[str, Any]]:
    _ensure()
    cfg = load_assistant_config().get("rag") or {}
    k = int(top_k or cfg.get("top_k") or 3)
    min_score = float(cfg.get("min_score") or 0.02)
    qtok = _tokenize(query)
    scored: list[tuple[float, dict[str, Any]]] = []
    for doc in _DOCS:
        s = _score(qtok, doc["tokens"])
        if s >= min_score:
            scored.append((s, doc))
    scored.sort(key=lambda x: x[0], reverse=True)
    out: list[dict[str, Any]] = []
    for s, doc in scored[:k]:
        out.append(
            {
                "id": doc["id"],
                "source": doc["source"],
                "title": doc["title"],
                "score": round(s, 4),
                "text": doc["text"][:900],
            }
        )
    return out


def format_context(hits: list[dict[str, Any]]) -> str:
    if not hits:
        return "(관련 지식 문서 없음)"
    blocks = []
    for h in hits:
        blocks.append(f"[{h['source']} / {h['title']}]\n{h['text']}")
    return "\n\n---\n\n".join(blocks)
