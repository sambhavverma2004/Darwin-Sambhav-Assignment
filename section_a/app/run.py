"""Entry point: python -m app.run --input cases.jsonl --output out/"""
from __future__ import annotations

import argparse
import os
import asyncio
import json
import sys
import time
from datetime import datetime
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

from app.agents import Case  # noqa: E402
from app.db import IST, parse_ts  # noqa: E402
from app.llm import LLM  # noqa: E402
from app.mcp_hub import MCPHub  # noqa: E402
from app.orchestrator import _abstain, handle  # noqa: E402
from app.trace import Tracer  # noqa: E402


def _safe_name(s: str) -> str:
    return "".join(c if c.isalnum() or c in "-_." else "_" for c in s) or "case"


def _as_of(raw) -> str:
    try:
        t = parse_ts(raw)
    except (ValueError, TypeError):
        t = None
    return (t or datetime.now(IST)).isoformat()


async def run_case(hub: MCPHub, line: dict, out: Path, idx: int) -> dict:
    cid = str(line.get("case_id") or f"case_{idx}")
    inp = line.get("input") or {}
    tracer = Tracer(out / "traces" / f"{_safe_name(cid)}.jsonl")
    case = Case(cid, str(inp.get("text") or ""), _as_of(inp.get("as_of")), hub, LLM(tracer), tracer)
    t0 = time.perf_counter()
    try:
        return await asyncio.wait_for(handle(case), timeout=float(os.environ.get("CASE_TIMEOUT_S", "240")))
    except Exception as e:  # noqa: BLE001 - one bad case never stops the run
        tracer.log("orchestrator", "error", None, None, "error", (time.perf_counter() - t0) * 1000, error=repr(e))
        return _abstain(case, f"internal error: {type(e).__name__}", t0)


async def main_async(inp: Path, out: Path, resume: bool = False) -> None:
    out.mkdir(parents=True, exist_ok=True)
    (out / "traces").mkdir(exist_ok=True)
    lines = []
    for n, raw in enumerate(inp.read_text(encoding="utf-8").splitlines(), 1):
        if raw.strip():
            try:
                lines.append(json.loads(raw))
            except json.JSONDecodeError:
                lines.append({"case_id": f"line_{n}", "input": {"text": ""}})
    results_path = out / "results.jsonl"
    done = set()
    if resume and results_path.exists():  # keep finished cases, run only the rest
        done = {json.loads(x)["case_id"] for x in results_path.read_text().splitlines() if x.strip()}
    else:
        results_path.write_text("")
    async with MCPHub() as hub:
        for i, line in enumerate(lines, 1):
            if str(line.get("case_id")) in done:
                continue
            res = await run_case(hub, line, out, i)
            with results_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(res, ensure_ascii=False) + "\n")
            print(f"[{i}/{len(lines)}] {res['case_id']}: {res['status']} {res['final_answer']['category']} "
                  f"{res['final_answer']['priority']} refund={res['final_answer']['refund_amount_inr']}",
                  file=sys.stderr)


def main():
    ap = argparse.ArgumentParser(description="Saathi Mart multi-agent support system")
    ap.add_argument("--input", required=True, type=Path)
    ap.add_argument("--output", required=True, type=Path)
    ap.add_argument("--resume", action="store_true", help="skip cases already in <output>/results.jsonl")
    a = ap.parse_args()
    asyncio.run(main_async(a.input, a.output, a.resume))


if __name__ == "__main__":
    main()
