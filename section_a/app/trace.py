"""Per-case JSONL trace: one line per step (step, agent, event, tool, args, status, latency_ms, ...)."""
from __future__ import annotations

import json
import time
from pathlib import Path

EVENTS = {"plan", "delegate", "tool_call", "tool_result", "final", "error"}


class Tracer:
    def __init__(self, path: Path | None):
        self.path = path
        self.step = 0
        self.records: list[dict] = []
        if path:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("")

    def log(self, agent: str, event: str, tool: str | None = None, args=None, status: str = "ok",
            latency_ms: float = 0.0, **extra) -> dict:
        assert event in EVENTS, event
        self.step += 1
        rec = {"step": self.step, "agent": agent, "event": event, "tool": tool, "args": args,
               "status": status, "latency_ms": round(latency_ms, 1), "ts": time.time(), **extra}
        self.records.append(rec)
        if self.path:
            with self.path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False, default=str) + "\n")
        return rec
