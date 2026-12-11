"""Saathi Mart refund rules as pure functions (no I/O) so they are easy to unit-test.

Rules:
  * perishable items: refundable within 48 h of delivered_at (inclusive), other items within 7 days;
    both measured from delivered_at to as_of.
  * a coupon is split across all order lines in proportion to line price (qty * unit price).
  * delivery fee is refunded only when the whole order is refunded.
  * gold tier with tier_valid_until >= as_of -> instant refund to wallet.
  * escalate when claim > Rs 5,000 or the claim would be the customer's 4th refund in the
    30 days before as_of (i.e. 3+ refunds already in that window).
"""
from __future__ import annotations

import re
from datetime import datetime, timedelta

PERISHABLE_WINDOW = timedelta(hours=48)
OTHER_WINDOW = timedelta(days=7)
ESCALATE_AMOUNT = 5000.0
REFUND_LOOKBACK = timedelta(days=30)
MAX_REFUNDS_BEFORE_ESCALATION = 3


def _tokens(s: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]+", s.lower()))


def match_item(query: str, items: list[dict]) -> dict | None:
    """Match a claimed item (sku or name, any case) to an order line."""
    q = query.strip().lower()
    for it in items:
        if it["sku"].lower() == q or it["name"].lower() == q:
            return it
    qt = _tokens(q)
    best, best_score = None, 0.0
    for it in items:
        nt = _tokens(it["name"]) | _tokens(it["sku"])
        if not qt or not nt:
            continue
        score = len(qt & nt) / len(qt)
        if score > best_score:
            best, best_score = it, score
    return best if best_score >= 0.5 else None


def resolve_claim(items: list[dict], claim: list[dict] | None, whole_order: bool):
    """Return (lines, unmatched) where each line is (order_item, qty_claimed)."""
    if whole_order or not claim:
        return ([(it, it["qty"]) for it in items], []) if whole_order else ([], [])
    lines, unmatched, seen = [], [], set()
    for c in claim:
        name = str(c.get("item") or c.get("sku") or c.get("name") or "")
        it = match_item(name, items)
        if it is None:
            unmatched.append(name)
            continue
        if it["sku"] in seen:
            continue
        seen.add(it["sku"])
        qty = c.get("qty")
        qty = it["qty"] if qty in (None, "", 0) else max(1, min(int(qty), it["qty"]))
        lines.append((it, qty))
    return lines, unmatched


def item_window(it: dict, delivered_at: datetime | None, as_of: datetime) -> dict:
    window = PERISHABLE_WINDOW if int(it["perishable"]) else OTHER_WINDOW
    if delivered_at is None:
        return {"sku": it["sku"], "name": it["name"], "perishable": bool(int(it["perishable"])),
                "eligible": False, "hours_since_delivery": None,
                "window_hours": window.total_seconds() / 3600, "reason": "order not delivered"}
    elapsed = as_of - delivered_at
    ok = timedelta(0) <= elapsed <= window
    return {"sku": it["sku"], "name": it["name"], "perishable": bool(int(it["perishable"])),
            "eligible": ok, "hours_since_delivery": round(elapsed.total_seconds() / 3600, 2),
            "window_hours": window.total_seconds() / 3600,
            "reason": "within refund window" if ok else "outside refund window"}


def is_gold_active(customer: dict | None, as_of: datetime, parse) -> bool:
    if not customer or customer.get("tier") != "gold":
        return False
    until = parse(customer.get("tier_valid_until"))
    return until is not None and until.date() >= as_of.date()


def eligibility(order: dict, items: list[dict], claim, whole_order: bool, as_of: datetime,
                delivered_at: datetime | None) -> dict:
    lines, unmatched = resolve_claim(items, claim, whole_order)
    checks = []
    for it, qty in lines:
        w = item_window(it, delivered_at, as_of)
        w["qty_claimed"] = qty
        checks.append(w)
    if order.get("status") != "delivered":
        for c in checks:
            c["eligible"], c["reason"] = False, f"order status is {order.get('status')}"
    eligible = any(c["eligible"] for c in checks)
    return {"order_id": order["order_id"], "eligible": eligible, "items": checks,
            "unmatched_items": unmatched,
            "note": None if checks else "no claimed items matched this order"}


def amount(order: dict, items: list[dict], claim, whole_order: bool, as_of: datetime,
           delivered_at: datetime | None) -> dict:
    elig = eligibility(order, items, claim, whole_order, as_of, delivered_at)
    subtotal = sum(float(i["unit_price_inr"]) * int(i["qty"]) for i in items)
    coupon = float(order.get("coupon_inr") or 0)
    breakdown, total = [], 0.0
    for c in elig["items"]:
        it = next(i for i in items if i["sku"] == c["sku"])
        gross = float(it["unit_price_inr"]) * c["qty_claimed"]
        share = coupon * gross / subtotal if subtotal else 0.0
        net = round(gross - share, 2) if c["eligible"] else 0.0
        breakdown.append({"sku": c["sku"], "name": c["name"], "qty": c["qty_claimed"], "gross_inr": round(gross, 2),
                          "coupon_share_inr": round(share, 2), "refund_inr": net, "eligible": c["eligible"],
                          "reason": c["reason"]})
        total += net
    # whole order = every unit of every line claimed and eligible
    all_lines = {i["sku"]: int(i["qty"]) for i in items}
    whole = bool(breakdown) and all(b["eligible"] for b in breakdown) and \
        {b["sku"]: b["qty"] for b in breakdown} == all_lines
    fee = float(order.get("delivery_fee_inr") or 0) if whole else 0.0
    total = round(total + fee, 2)
    return {"order_id": order["order_id"], "refund_amount_inr": total if total > 0 else None,
            "items": breakdown, "delivery_fee_refunded_inr": fee, "whole_order_refunded": whole,
            "coupon_inr": coupon, "order_subtotal_inr": round(subtotal, 2),
            "unmatched_items": elig["unmatched_items"]}


def escalation(claim_amount: float | None, customer_refunds: list[dict], as_of: datetime, parse) -> dict:
    start = as_of - REFUND_LOOKBACK
    recent = [r for r in customer_refunds if (t := parse(r["created_at"])) and start <= t <= as_of]
    reasons = []
    if claim_amount is not None and claim_amount > ESCALATE_AMOUNT:
        reasons.append(f"claim of Rs {claim_amount:.2f} is above Rs {ESCALATE_AMOUNT:,.0f}")
    if claim_amount and len(recent) >= MAX_REFUNDS_BEFORE_ESCALATION:
        reasons.append(f"this would be refund #{len(recent) + 1} for the customer in the 30 days before as_of")
    return {"escalate": bool(reasons), "reasons": reasons, "claim_amount_inr": claim_amount,
            "refunds_last_30_days": [r["refund_id"] for r in recent]}
