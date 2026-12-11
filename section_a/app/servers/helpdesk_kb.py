"""MCP server `helpdesk_kb`: BM25 search over help articles KB-*.md in $DOCS_DIR (English + Hinglish)."""
from __future__ import annotations

import math
import re
from collections import Counter
from pathlib import Path

from mcp.server import MCPServer

from app.db import docs_dir

mcp = MCPServer("helpdesk_kb", instructions="Search and read Saathi Mart help articles.", log_level="WARNING")

STOP = set("a an the is are was to of in on for and or my me i it this that with at be by we you your our from "
           "hai ka ki ke ko mein me se aur ya to bhi nahi kya".split())


def _tok(s: str) -> list[str]:
    return [t for t in re.findall(r"[a-z0-9]+", s.lower()) if t not in STOP]


def _load() -> dict[str, dict]:
    arts = {}
    for p in sorted(Path(docs_dir()).glob("KB-*.md")):
        text = p.read_text(encoding="utf-8")
        first = text.strip().splitlines()[0] if text.strip() else p.stem
        arts[p.stem] = {"id": p.stem, "title": first.lstrip("# ").strip(), "text": text}
    return arts


def _search(query: str, top_k: int) -> list[dict]:
    arts = _load()
    if not arts:
        return []
    docs = {k: _tok(a["title"] + " " + a["title"] + " " + a["text"]) for k, a in arts.items()}
    n, avg = len(docs), sum(len(d) for d in docs.values()) / len(docs)
    df = Counter(t for d in docs.values() for t in set(d))
    q = _tok(query)
    scored = []
    for k, d in docs.items():
        tf, score = Counter(d), 0.0
        for t in q:
            if t in tf:
                idf = math.log(1 + (n - df[t] + 0.5) / (df[t] + 0.5))
                score += idf * tf[t] * 2.2 / (tf[t] + 1.2 * (0.25 + 0.75 * len(d) / avg))
        if score > 0:
            scored.append((score, k))
    scored.sort(reverse=True)
    out = []
    for score, k in scored[:top_k]:
        body = " ".join(arts[k]["text"].split()[: 40])
        out.append({"id": k, "title": arts[k]["title"], "score": round(score, 3), "snippet": body})
    return out


@mcp.tool()
def kb_search(query: str, top_k: int = 5) -> dict:
    """Search help articles by keywords (English or Hinglish). Returns article ids (KB-xxx), titles,
    relevance scores and a short snippet. An empty list means no article matches."""
    return {"query": query, "results": _search(query, max(1, min(int(top_k), 10)))}


@mcp.tool()
def kb_get_article(article_id: str) -> dict:
    """Get the full text of one help article by id, e.g. KB-007."""
    aid = article_id.strip().upper()
    art = _load().get(aid)
    if not art:
        return {"found": False, "id": aid}
    return {"found": True, **art}


if __name__ == "__main__":
    mcp.run()
