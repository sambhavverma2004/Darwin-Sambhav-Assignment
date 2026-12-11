"""Orchestrator: plan -> delegate (triage || account) -> policy -> combine -> reply.

LLM budget per case (hard cap LLM_MAX_CALLS=10): plan 1 + triage <=2 + account <=3 + policy <=2 + reply 1 = 9.
"""
from __future__ import annotations

import asyncio
import json
import re
import time

from app.agents import CATEGORIES, CLAIM_CATEGORIES, AccountAgent, Case, PolicyAgent, TriageAgent
from app.llm import BudgetExceeded, LLMError

AGENTS = {"triage_agent": TriageAgent(), "account_agent": AccountAgent(), "policy_agent": PolicyAgent()}

PLAN_SYSTEM = f"""You are the orchestrator of Saathi Mart's customer-support system (grocery delivery, Pune).
Messages are in English or Hinglish. Read the message and make a plan. Your sub-agents:
- triage_agent: category + priority + finds help articles (knowledge base).
- account_agent: looks up customer, orders and past refunds in the CRM (needs an order id, customer id or name).
- policy_agent: checks refund eligibility, refund amount and escalation (needs a known order + the affected items).
Return ONE JSON object:
{{"intent_guess": one of {CATEGORIES},
 "order_ids": [ids exactly as written in the message],
 "customer_id": "<as written or null>", "customer_name": "<or null>",
 "claimed_items": [{{"item": "<product as the customer wrote it, translated to English>", "qty": <int or null>}}],
 "whole_order": true/false (customer says the whole order / everything is affected),
 "clear": true/false (false if we cannot tell what the problem is, or which order/item it is about when that is
   needed for a refund or refund-status question),
 "clarification_question": "<short question to the customer if not clear, else null>",
 "agents": [sub-agents needed, in order],
 "steps": ["<short plan steps>"]}}
Do not invent ids. A general question (how do I..., do you..., can I...) is clear even without an order id and
needs only triage_agent. Only mark clear=false when we cannot tell what the problem is, or when a refund / refund
status needs an order and the customer gave no order id, customer id or name."""

REPLY_SYSTEM = """You write the reply to a Saathi Mart customer. Use ONLY the facts given. Be warm and short
(max 80 words). Reply in Hinglish if the customer wrote Hinglish, else English. Mention the refund amount in Rs and
how it will be paid when there is a refund; say a specialist will review it when escalated; never promise anything
not in the facts; do not mention internal ids except the order id. Return JSON: {"reply": "..."}"""


def _ids_in_text(ids, text: str) -> list[str]:
    flat = re.sub(r"[^a-z0-9]", "", text.lower())
    out = []
    for i in ids or []:
        if isinstance(i, str) and i.strip() and re.sub(r"[^a-z0-9]", "", i.lower()) in flat:
            out.append(i.strip().upper())
    return list(dict.fromkeys(out))


def _words(s: str, n: int = 100) -> str:
    w = (s or "").split()
    return " ".join(w[:n])


def _msg(to: str, goal: str, inputs: dict) -> dict:
    return {"from": "orchestrator", "to": to, "goal": goal, "inputs": inputs}


async def _delegate(case: Case, msg: dict) -> dict:
    agent = AGENTS[msg["to"]]
    case.tracer.log("orchestrator", "delegate", None, msg)
    t0 = time.perf_counter()
    try:
        res = await agent.run(msg, case)
    except Exception as e:  # noqa: BLE001 - one agent failing must not crash the case
        case.tracer.log(msg["to"], "error", None, None, "error", (time.perf_counter() - t0) * 1000, error=repr(e))
        return {"crashed": repr(e), "tool_failures": [{"error": repr(e)}], "tools_used": []}
    case.tracer.log(msg["to"], "final", None, None, "ok", (time.perf_counter() - t0) * 1000,
                    output={k: v for k, v in res.items() if k not in ("eligibility", "amount")})
    return res


async def handle(case: Case) -> dict:
    t0 = time.perf_counter()
    # ---- 1. plan ----
    try:
        plan = await case.llm.json("orchestrator", PLAN_SYSTEM,
                                   json.dumps({"message": case.text, "as_of": case.as_of}, ensure_ascii=False),
                                   purpose="plan")
    except (BudgetExceeded, LLMError) as e:
        return _abstain(case, f"could not plan the case: {e}", t0)
    order_ids = _ids_in_text(plan.get("order_ids"), case.text)
    cust_ids = _ids_in_text([plan.get("customer_id")] if plan.get("customer_id") else [], case.text)
    cust_name = plan.get("customer_name") if isinstance(plan.get("customer_name"), str) else None
    claimed = [c for c in plan.get("claimed_items") or [] if isinstance(c, dict) and c.get("item")]
    whole = bool(plan.get("whole_order"))
    wanted = [a for a in plan.get("agents") or [] if a in AGENTS]
    case.notes["orchestrator"] = {"intent_guess": plan.get("intent_guess"), "order_ids": order_ids,
                                  "customer_ids": cust_ids, "claimed_items": claimed, "whole_order": whole,
                                  "steps": plan.get("steps"), "as_of": case.as_of}

    # ---- 2. triage (always) and account (when there is something to look up), in parallel ----
    has_ids = bool(order_ids or cust_ids or cust_name)
    jobs = {"triage_agent": _msg("triage_agent", "Classify the message (category, priority) and find the help "
                                 "articles that answer it.", {"text": case.text, "as_of": case.as_of})}
    if has_ids and ("account_agent" in wanted or plan.get("intent_guess") in CLAIM_CATEGORIES | {"refund_status"}):
        jobs["account_agent"] = _msg("account_agent", "Find the order, its customer and past refunds.",
                                     {"order_ids": order_ids, "customer_id": cust_ids[0] if cust_ids else None,
                                      "customer_name": cust_name, "as_of": case.as_of})
    results = dict(zip(jobs, await asyncio.gather(*(_delegate(case, m) for m in jobs.values()))))
    tri = results["triage_agent"]
    acc = results.get("account_agent")
    category = tri.get("category") or "other"
    kb_ids = tri.get("kb_article_ids") or []

    # ---- 3. decide what is still needed ----
    needs_account = category in CLAIM_CATEGORIES | {"refund_status"}
    if not plan.get("clear", True) or (needs_account and not has_ids):
        q = plan.get("clarification_question") or ("Could you please share your order ID and tell us what went "
                                                   "wrong, so we can help you?")
        return _finish(case, "needs_clarification", category, "P3", False, None, kb_ids, q, [], t0,
                       reason="message unclear or order id missing")
    if acc is not None and acc.get("tool_failures") and not acc.get("order"):
        return _abstain(case, "CRM lookup failed after retry: " + str(acc["tool_failures"][0].get("result")), t0,
                        category)
    if acc is not None and acc.get("orders_not_found") and not acc.get("order"):
        return _abstain(case, f"order {', '.join(acc['orders_not_found'])} was not found in our records", t0, category)
    if acc is not None and acc.get("llm_problem") and not acc.get("order"):
        return _abstain(case, f"language model unavailable: {acc['llm_problem'][:120]}", t0, category)
    if needs_account and (acc is None or not acc.get("order")):
        return _abstain(case, "could not identify the order", t0, category)

    order = (acc or {}).get("order")
    citations = list(kb_ids)
    if order:
        citations.append(f"orders:{order['order_id']}")
    eligible, amount, escalate, pol = False, None, False, None

    if category in CLAIM_CATEGORIES:
        if not claimed and not whole:
            return _finish(case, "needs_clarification", category, "P3", False, None, kb_ids,
                           "Which item(s) from your order were affected, and how many?", citations, t0,
                           reason="affected items not stated")
        pol = await _delegate(case, _msg("policy_agent", "Decide refund eligibility, amount and escalation.", {
            "order_id": order["order_id"], "customer_id": order["customer_id"], "as_of": case.as_of,
            "category": category, "claimed_items": claimed, "whole_order": whole,
            "order_items": [{"sku": i["sku"], "name": i["name"], "qty": i["qty"]} for i in order.get("items", [])]}))
        if not pol.get("decided"):
            why = (pol.get("tool_failures") or [{}])[0].get("result") or pol.get("llm_problem") or "no decision"
            return _abstain(case, f"refund policy check failed: {why}", t0, category)
        eligible, amount, escalate = bool(pol["refund_eligible"]), pol["refund_amount_inr"], pol["escalate"]
        esc = pol.get("escalation") or {}
        if escalate and any("refund #" in r for r in esc.get("reasons", [])):  # cite the refunds that were counted
            citations += [f"refunds:{r}" for r in esc.get("refunds_last_30_days", [])]
    elif category == "refund_status":
        mine = [r for r in acc.get("refunds", []) if r["order_id"] == order["order_id"]]
        citations += [f"refunds:{r['refund_id']}" for r in mine]
        eligible = bool(mine)
        amount = round(sum(float(r["amount_inr"]) for r in mine), 2) if mine else None
    elif category == "other" and not (kb_ids and tri.get("kb_answerable", True)):
        return _abstain(case, "no help article or record answers this question", t0, category)
    elif category == "late_delivery" and not kb_ids:
        return _abstain(case, "no help article found for this question", t0, category)

    priority = "P1" if escalate else ("P2" if eligible and category in CLAIM_CATEGORIES and amount else "P3")

    # ---- 4. reply ----
    facts = {"customer_message": case.text, "category": category, "order": order and {
        "order_id": order["order_id"], "status": order["status"], "delivered_at": order["delivered_at"]},
        "refund_eligible": eligible, "refund_amount_inr": amount, "escalated_to_specialist": escalate,
        "refund_method": (pol or {}).get("refund_method"),
        "policy_explanation": (pol or {}).get("explanation"),
        "item_decisions": [{k: b[k] for k in ("name", "qty", "refund_inr", "reason")}
                           for b in ((pol or {}).get("amount") or {}).get("items", [])],
        "existing_refunds": [{"amount_inr": r["amount_inr"], "created_at": r["created_at"]}
                             for r in (acc or {}).get("refunds", []) if order and r["order_id"] == order["order_id"]],
        "help_articles": [{"id": k} for k in kb_ids], "language": tri.get("language")}
    reply = None
    try:
        out = await case.llm.json("orchestrator", REPLY_SYSTEM, json.dumps(facts, ensure_ascii=False, default=str),
                                  purpose="reply", attempts=1)
        reply = out.get("reply") if isinstance(out.get("reply"), str) else None
    except (BudgetExceeded, LLMError):
        pass
    reply = reply or _template(facts)
    return _finish(case, "answered", category, priority, eligible, amount, kb_ids, reply, citations, t0)


def _template(f: dict) -> str:
    oid = f["order"]["order_id"] if f.get("order") else "your order"
    if f["refund_eligible"] and f["refund_amount_inr"]:
        how = "to your Saathi wallet instantly" if f.get("refund_method") == "instant_wallet" else \
            "to your original payment method in 5-7 working days"
        s = f"Sorry for the trouble with {oid}. A refund of Rs {f['refund_amount_inr']} is due {how}."
        if f.get("escalated_to_specialist"):
            s += " A specialist will review it first, usually within 24 hours."
        return s
    if f["category"] in CLAIM_CATEGORIES:
        return f"Sorry for the trouble with {oid}. As per our policy this item is outside the refund window, so we cannot refund it."
    return f"Thanks for writing to Saathi Mart about {oid}. Please see the linked help article for details."


def _finish(case, status, category, priority, eligible, amount, kb_ids, reply, citations, t0, reason=None) -> dict:
    final = {"category": category if category in CATEGORIES else "other", "priority": priority,
             "refund_eligible": bool(eligible), "refund_amount_inr": amount if eligible else None,
             "kb_article_ids": kb_ids, "reply_draft": _words(reply)}
    res = {"case_id": case.case_id, "status": status, "final_answer": final,
           "citations": list(dict.fromkeys(citations))}
    if reason:
        res["reason"] = reason
    case.tracer.log("orchestrator", "final", None, None, "ok", (time.perf_counter() - t0) * 1000, output=res,
                    llm_calls=case.llm.calls, notes=case.notes)
    return res


def _abstain(case, reason, t0, category="other") -> dict:
    # the technical reason goes to the "reason" field + trace; the customer only sees a safe version
    shown = f" ({reason})" if reason.startswith(("order ", "no help article")) else ""
    reply = ("Sorry, we could not find the information needed to answer this reliably"
             f"{shown}. A support specialist will look into it and get back to you.")
    return _finish(case, "abstained", category, "P3", False, None, [], reply, [], t0, reason=reason)
