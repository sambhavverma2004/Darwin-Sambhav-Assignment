"""MCP server `refund_policy`: applies Saathi Mart refund rules (see app/policy_rules.py) to orders in $DATA_DB."""
from __future__ import annotations

from mcp.server import MCPServer
from pydantic import BaseModel, Field

from app import policy_rules as R
from app.db import as_of_or_now, norm_id, parse_ts, rows

mcp = MCPServer("refund_policy", log_level="WARNING",
                instructions="Decide refund eligibility, refund amount and escalation for Saathi Mart claims.")


class ClaimItem(BaseModel):
    item: str = Field(description="SKU or product name exactly as in the order")
    qty: int | None = Field(default=None, description="units affected; omit for all units of that line")


def _load(order_id: str):
    oid = norm_id(order_id)
    found = rows("SELECT * FROM orders WHERE upper(order_id)=?", (oid,))
    if not found:
        return None, None, None
    order = found[0]
    items = rows("SELECT * FROM order_items WHERE upper(order_id)=?", (oid,))
    cust = rows("SELECT * FROM customers WHERE customer_id=?", (order["customer_id"],))
    return order, items, (cust[0] if cust else None)


def _method(cust, as_of) -> str:
    return "instant_wallet" if R.is_gold_active(cust, as_of, parse_ts) else "original_payment_5_7_days"


@mcp.tool()
def check_refund_eligibility(order_id: str, as_of: str | None = None, items: list[ClaimItem] | None = None,
                             whole_order: bool = False) -> dict:
    """Check whether claimed items of an order can be refunded at time as_of (ISO 8601, IST).
    Perishables: 48 h after delivery, other items: 7 days. Pass the affected items, or whole_order=true.
    Also returns refund_method (instant_wallet for active gold members)."""
    order, its, cust = _load(order_id)
    if order is None:
        return {"found": False, "order_id": norm_id(order_id)}
    t = as_of_or_now(as_of)
    claim = [i.model_dump() for i in items or []]
    out = R.eligibility(order, its, claim, whole_order, t, parse_ts(order["delivered_at"]))
    out.update(found=True, as_of=t.isoformat(), refund_method=_method(cust, t), customer_id=order["customer_id"])
    return out


@mcp.tool()
def compute_refund_amount(order_id: str, as_of: str | None = None, items: list[ClaimItem] | None = None,
                          whole_order: bool = False) -> dict:
    """Compute the refund in INR for the claimed items: item price minus its proportional coupon share,
    only for items inside the refund window; delivery fee only if the whole order is refunded."""
    order, its, cust = _load(order_id)
    if order is None:
        return {"found": False, "order_id": norm_id(order_id)}
    t = as_of_or_now(as_of)
    claim = [i.model_dump() for i in items or []]
    out = R.amount(order, its, claim, whole_order, t, parse_ts(order["delivered_at"]))
    out.update(found=True, as_of=t.isoformat(), refund_method=_method(cust, t))
    return out


@mcp.tool()
def escalation_check(customer_id: str | None = None, as_of: str | None = None, claim_amount_inr: float | None = None,
                     order_id: str | None = None, items: list[ClaimItem] | None = None,
                     whole_order: bool = False) -> dict:
    """Check if a claim must be escalated to a human: claim above Rs 5,000, or the customer's 4th refund in the
    30 days before as_of. Give claim_amount_inr, or give order_id + items/whole_order and it is computed."""
    t = as_of_or_now(as_of)
    cid = norm_id(customer_id)
    if order_id:
        order, its, _ = _load(order_id)
        if order is None:
            return {"found": False, "order_id": norm_id(order_id)}
        cid = cid or order["customer_id"]
        if claim_amount_inr is None:
            claim = [i.model_dump() for i in items or []]
            claim_amount_inr = R.amount(order, its, claim, whole_order, t,
                                        parse_ts(order["delivered_at"]))["refund_amount_inr"]
    if not cid:
        return {"error": "give customer_id or order_id"}
    refunds = rows("SELECT r.* FROM refunds r JOIN orders o ON o.order_id=r.order_id WHERE upper(o.customer_id)=?",
                   (cid,))
    out = R.escalation(claim_amount_inr, refunds, t, parse_ts)
    out.update(customer_id=cid, as_of=t.isoformat())
    return out


if __name__ == "__main__":
    mcp.run()
