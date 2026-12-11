"""Starts the three MCP servers over stdio and exposes their tools to the agents (with retry)."""
from __future__ import annotations

import asyncio
import json
import os
import sys
import time
from contextlib import AsyncExitStack
from typing import Any

from mcp import Client
from mcp.client.stdio import StdioServerParameters

from app.db import ROOT, db_path, docs_dir

SERVERS = {
    "helpdesk_kb": "app.servers.helpdesk_kb",
    "crm_db": "app.servers.crm_db",
    "refund_policy": "app.servers.refund_policy",
}
CALL_TIMEOUT_S = float(os.environ.get("TOOL_TIMEOUT_S", "20"))
RETRIES = 1  # one retry after the first failure


class ToolError(Exception):
    pass


class MCPHub:
    def __init__(self):
        self._stack = AsyncExitStack()
        self.clients: dict[str, Client] = {}
        self.tools: dict[str, dict] = {}  # tool name -> {server, description, input_schema}

    async def __aenter__(self):
        env = {"DATA_DB": db_path(), "DOCS_DIR": docs_dir(), "PYTHONPATH": str(ROOT)}
        for name, module in SERVERS.items():
            params = StdioServerParameters(command=sys.executable, args=["-m", module], env=env, cwd=str(ROOT))
            client = await self._stack.enter_async_context(Client(params, read_timeout_seconds=CALL_TIMEOUT_S))
            self.clients[name] = client
            for t in (await client.list_tools()).tools:
                self.tools[t.name] = {"server": name, "description": t.description or "",
                                      "input_schema": t.input_schema if hasattr(t, "input_schema") else t.inputSchema}
        return self

    async def __aexit__(self, *exc):
        await self._stack.aclose()

    def catalog(self, servers: list[str]) -> list[dict]:
        """Tool descriptions for the given servers, compact enough for a prompt."""
        out = []
        for name, t in self.tools.items():
            if t["server"] in servers:
                props = (t["input_schema"] or {}).get("properties", {})
                out.append({"tool": name, "server": t["server"], "description": t["description"].strip(),
                            "args": {k: v.get("description") or v.get("type") or _short(v) for k, v in props.items()},
                            "required": (t["input_schema"] or {}).get("required", [])})
        return out

    async def _once(self, tool: str, args: dict) -> Any:
        info = self.tools.get(tool)
        if info is None:
            raise ToolError(f"unknown tool {tool}")
        res = await asyncio.wait_for(self.clients[info["server"]].call_tool(tool, args), CALL_TIMEOUT_S)
        text = "".join(getattr(c, "text", "") for c in (res.content or []))
        if res.is_error if hasattr(res, "is_error") else res.isError:
            raise ToolError(text or "tool returned an error")
        sc = getattr(res, "structured_content", None) or getattr(res, "structuredContent", None)
        if sc is not None:
            return sc.get("result", sc) if set(sc) == {"result"} else sc
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            return {"text": text}

    async def call(self, tool: str, args: dict, tracer, agent: str) -> tuple[bool, Any]:
        """Call a tool with one retry. Never raises; returns (ok, result_or_error)."""
        last = None
        for attempt in range(RETRIES + 1):
            tracer.log(agent, "tool_call", tool, args, status="retry" if attempt else "ok", attempt=attempt + 1)
            t0 = time.perf_counter()
            try:
                result = await self._once(tool, args)
                tracer.log(agent, "tool_result", tool, args, "ok", (time.perf_counter() - t0) * 1000,
                           result=result)
                return True, result
            except Exception as e:  # noqa: BLE001 - any tool failure is recorded, then retried
                last = f"{type(e).__name__}: {e}"
                tracer.log(agent, "error", tool, args, "error", (time.perf_counter() - t0) * 1000, error=last)
                await asyncio.sleep(0.3)
        return False, last


def _short(schema: dict) -> str:
    if "anyOf" in schema:
        return " | ".join(s.get("type", "object") for s in schema["anyOf"])
    return schema.get("type", "any")
