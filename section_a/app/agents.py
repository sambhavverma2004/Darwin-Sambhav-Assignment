"""Sub-agents. Each one gets a JSON work message {from, to, goal, inputs}, sees the shared case notes and the
tool catalogue of its MCP server(s), and lets the LLM choose which tools to call (several per turn allowed).
Structured facts (amounts, eligibility, ids) are always taken from tool results, never from LLM text."""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any

from app.llm import LLM, BudgetExceeded, LLMError
from app.mcp_hub import MCPHub
from app.trace import Tracer

CATEGORIES = ["late_delivery", "damaged_item", "missing_item", "wrong_item", "refund_status", "other"]
CLAIM_CATEGORIES = {"damaged_item", "missing_item", "wrong_item"}

PROTOCOL = """
You work inside a multi-agent support system. Answer with ONE JSON object only:
{"thought": "<one short sentence>",
 "actions": [{"action": "<function name from available_functions>", "args": {...}}],
 "result": <your result object, or null while you still need tool results>}
Rules:
- You have NO knowledge of orders, customers, refunds or articles except through tools. On turn 1 you MUST call
  at least one function and set "result" to null. Choose functions yourself from available_functions. Put independent calls in
  the SAME turn to save turns.
- When results are enough, return "actions": [] and fill "result". Do not use native tool calling; write
  actions inside the JSON only.
- On your last turn you MUST fill "result".
- Use only facts from the message and tool results. Never invent ids, amounts or articles.
- Item arguments use this shape: [{"item": "<sku or exact product name from the order>", "qty": <int or null>}].
"""


@dataclass
class Case:
    case_id: str
    text: str
    as_of: str
    hub: MCPHub
    llm: LLM
    tracer: Tracer
    notes: dict[str, Any] = field(default_factory=dict)


def _clip(obj: Any, n: int = 2500) -> Any:
    s = json.dumps(obj, ensure_ascii=False, default=str)
    return obj if len(s) <= n else s[:n] + "...(truncated)"


class ToolAgent:
    name = "agent"
    servers: list[str] = []
    max_turns = 2
    system = ""

    async def run(self, msg: dict, case: Case) -> dict:
        catalog = case.hub.catalog(self.servers)
        allowed = {t["tool"] for t in catalog}
        history: list[dict] = []
        result: dict = {}
        problem = None
        for turn in range(1, self.max_turns + 1):
            prompt = json.dumps({
                "message": msg, "shared_notes": case.notes, "available_functions": catalog,
                "results_so_far": [{**h, "result": _clip(h.get("result"))} for h in history],
                "turn": turn, "max_turns": self.max_turns,
                "is_last_turn": turn == self.max_turns,
            }, ensure_ascii=False, default=str)
            try:
                out = await case.llm.json(self.name, self.system + PROTOCOL, prompt, purpose=f"turn {turn}")
            except (BudgetExceeded, LLMError) as e:
                problem = str(e)
                break
            calls = out.get("actions") or out.get("tool_calls") or []
            if not isinstance(calls, list):
                calls = []
            if not calls and not history and turn < self.max_turns:
                # a result with no tool evidence is not accepted: ask again, this time with tools
                case.tracer.log(self.name, "error", None, None, "rejected",
                                error="agent answered without calling any tool; asked to use tools")
                msg = {**msg, "note": "Your previous answer was rejected because you did not call any tool. "
                                      "You MUST call tools from the catalogue now; result must be null."}
                continue
            if isinstance(out.get("result"), dict):
                result = out["result"]
            if not calls:
                break
            for c in calls[:6]:
                if not isinstance(c, dict):
                    continue
                tool = c.get("action") or c.get("tool") or c.get("name")
                args = c.get("args") or c.get("arguments") or {}
                if tool not in allowed:
                    history.append({"tool": tool, "args": args, "ok": False, "result": "tool not available to you"})
                    continue
                ok, res = await case.hub.call(tool, args, case.tracer, self.name)
                history.append({"tool": tool, "args": args, "ok": ok, "result": res})
        out = self.summarize(result, history, msg, case)
        out["tools_used"] = [h["tool"] for h in history]
        out["tool_failures"] = [h for h in history if not h["ok"]]
        if problem:
            out["llm_problem"] = problem
        case.notes[self.name] = {k: v for k, v in out.items() if k not in ("tool_failures",)}
        return out

    def summarize(self, result: dict, history: list[dict], msg: dict, case: Case) -> dict:
        return {"result": result}


def _ok_results(history: list[dict], tool: str) -> list[dict]:
    return [h["result"] for h in history if h["tool"] == tool and h["ok"] and isinstance(h["result"], dict)]


class TriageAgent(ToolAgent):
    name = "triage_agent"
    servers = ["helpdesk_kb"]
    max_turns = 2
    system = f"""You are triage_agent for Saathi Mart, a grocery delivery company in Pune.
Customers write in English or Hinglish. Your job:
1. category: one of {CATEGORIES}.
   late_delivery = order late / not arrived yet; damaged_item = broken, leaking, spoiled, rotten;
   missing_item = item not in the bag; wrong_item = got a different product; refund_status = asks about a refund
   already requested or made, or a cancelled order's money; other = anything else (questions, account, payment...).
2. priority guess: P1 = must be escalated (very high value, angry repeat refunds, safety), P2 = refund or replacement
   due, P3 = information only.
3. Find the help articles that answer the customer: search the knowledge base (try English keywords even for
   Hinglish messages), and read an article if the snippet is not enough.
Result format: {{"category": "...", "priority": "P1|P2|P3", "kb_article_ids": ["KB-..."],
 "kb_answerable": true/false (do the articles actually answer the question?), "language": "english|hinglish"}}
Pick at most 3 articles, best first, and only ids that appeared in tool results."""

    def summarize(self, result, history, msg, case):
        seen = []
        for r in _ok_results(history, "kb_search"):
            seen += [x["id"] for x in r.get("results", [])]
        seen += [r["id"] for r in _ok_results(history, "kb_get_article") if r.get("found")]
        ids = [i for i in (result.get("kb_article_ids") or []) if i in seen][:3]
        if not ids and not result and seen:
            ids = seen[:2]
        cat = result.get("category")
        if cat not in CATEGORIES:
            cat = (case.notes.get("orchestrator") or {}).get("intent_guess")
            cat = cat if cat in CATEGORIES else "other"
        return {"category": cat, "priority": result.get("priority") if result.get("priority") in ("P1", "P2", "P3")
                else "P3", "kb_article_ids": ids, "kb_answerable": bool(result.get("kb_answerable", bool(ids))),
                "language": result.get("language", "english"), "kb_seen": list(dict.fromkeys(seen))}


class AccountAgent(ToolAgent):
    name = "account_agent"
    servers = ["crm_db"]
    max_turns = 3
    system = """You are account_agent for Saathi Mart. Look up the customer, the order(s) the customer is talking
about, and refunds already made, using the CRM tools. Start from the ids in the message (order ids, customer ids,
names). After you find the order, also look up its customer (tier, tier_valid_until) and the customer's refunds.
If an id does not exist, say so - do not guess another one.
Result format: {"order_id": "<relevant order id or null>", "customer_id": "<id or null>",
 "order_found": true/false, "summary": "<one sentence>"}"""

    def summarize(self, result, history, msg, case):
        orders = {r["order"]["order_id"]: r["order"] for r in _ok_results(history, "order_get") if r.get("found")}
        missing = [r.get("order_id") for r in _ok_results(history, "order_get") if r.get("found") is False]
        customers = {}
        for r in _ok_results(history, "customer_get"):
            for c in r.get("customers", []):
                customers[c["customer_id"]] = c
        refunds = {}
        for r in _ok_results(history, "refunds_list"):
            for x in r.get("refunds", []):
                refunds[x["refund_id"]] = x
        listed = []
        for r in _ok_results(history, "orders_list"):
            listed += r.get("orders", [])
        want = (result.get("order_id") or "").upper()
        order = orders.get(want) or (next(iter(orders.values())) if len(orders) == 1 else None)
        cust = None
        if order:
            cust = customers.get(order["customer_id"])
        elif len(customers) == 1:
            cust = next(iter(customers.values()))
        return {"order": order, "customer": cust, "refunds": list(refunds.values()), "orders_listed": listed,
                "orders_not_found": [m for m in missing if m and m not in orders],
                "summary": result.get("summary")}


class PolicyAgent(ToolAgent):
    name = "policy_agent"
    servers = ["refund_policy"]
    max_turns = 2
    system = """You are policy_agent for Saathi Mart. Using the refund policy tools, decide if the customer's claim
can be refunded, how much, and if it must be escalated to a human. Pass the as_of time from the message to every tool.
Name the affected items using the sku or exact product name from the order (translate Hinglish words like doodh=milk,
ande=eggs, dahi=curd, sabzi=vegetables). Use whole_order=true only if the customer says the entire order is affected.
Result format: {"refund_eligible": true/false, "refund_amount_inr": <number or null>, "escalate": true/false,
 "refund_method": "...", "explanation": "<one sentence>"}"""

    def summarize(self, result, history, msg, case):
        elig = (_ok_results(history, "check_refund_eligibility") or [None])[-1]
        amt = (_ok_results(history, "compute_refund_amount") or [None])[-1]
        esc = (_ok_results(history, "escalation_check") or [None])[-1]
        amount = amt.get("refund_amount_inr") if amt and amt.get("found", True) else None
        if amt:
            eligible = bool(amount)
        elif elig:
            eligible = bool(elig.get("eligible"))
        else:
            eligible = None
        method = (amt or elig or {}).get("refund_method")
        escalate = bool(esc.get("escalate")) if esc else (amount or 0) > 5000
        return {"refund_eligible": eligible, "refund_amount_inr": amount if eligible else None,
                "escalate": escalate and bool(eligible), "escalation": esc, "refund_method": method,
                "eligibility": elig, "amount": amt, "decided": amt is not None or elig is not None,
                "explanation": result.get("explanation")}
