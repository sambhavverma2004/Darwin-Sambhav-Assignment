"""Offline tests (no LLM needed): refund rules + the three MCP servers over real stdio."""
import asyncio
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app import policy_rules as R  # noqa: E402
from app.db import parse_ts  # noqa: E402
from app.mcp_hub import MCPHub  # noqa: E402
from app.trace import Tracer  # noqa: E402

AS_OF = parse_ts("2026-12-01T10:00:00+05:30")
ORDER = {"order_id": "O1", "status": "delivered", "coupon_inr": 100, "delivery_fee_inr": 30}
ITEMS = [{"sku": "MLK", "name": "Milk 1L", "perishable": 1, "qty": 2, "unit_price_inr": 68},
         {"sku": "RIC", "name": "Rice 5kg", "perishable": 0, "qty": 1, "unit_price_inr": 620},
         {"sku": "EGG", "name": "Eggs 12", "perishable": 1, "qty": 1, "unit_price_inr": 96}]


def amt(hours_ago, claim=None, whole=False):
    from datetime import timedelta
    return R.amount(ORDER, ITEMS, claim, whole, AS_OF, AS_OF - timedelta(hours=hours_ago))


def test_perishable_window_inclusive_48h():
    assert amt(48, [{"item": "milk"}])["refund_amount_inr"] == pytest.approx(120.04)
    assert amt(48.01, [{"item": "milk"}])["refund_amount_inr"] is None


def test_non_perishable_7_days():
    assert amt(24 * 7, [{"item": "RIC"}])["refund_amount_inr"] == pytest.approx(620 - 100 * 620 / 852, abs=0.01)
    assert amt(24 * 7 + 1, [{"item": "RIC"}])["refund_amount_inr"] is None


def test_coupon_split_and_partial_qty():
    r = amt(1, [{"item": "Milk 1L", "qty": 1}])
    assert r["refund_amount_inr"] == pytest.approx(68 - 100 * 68 / 852, abs=0.01)
    assert r["delivery_fee_refunded_inr"] == 0


def test_delivery_fee_only_on_whole_order():
    r = amt(1, whole=True)
    assert r["whole_order_refunded"] and r["refund_amount_inr"] == pytest.approx(852 - 100 + 30)
    # whole order claimed but milk out of window -> not whole, no fee
    r = amt(50, whole=True)
    assert not r["whole_order_refunded"] and r["delivery_fee_refunded_inr"] == 0


def test_escalation_rules():
    refs = [{"refund_id": f"R{i}", "created_at": f"2026-11-{10 + i}T10:00:00+05:30"} for i in range(3)]
    assert R.escalation(100, refs, AS_OF, parse_ts)["escalate"]          # 4th refund in 30 days
    assert not R.escalation(100, refs[:2], AS_OF, parse_ts)["escalate"]
    assert R.escalation(5000.01, [], AS_OF, parse_ts)["escalate"]       # above Rs 5,000
    assert not R.escalation(5000, [], AS_OF, parse_ts)["escalate"]
    old = [{"refund_id": "R9", "created_at": "2026-10-01T10:00:00+05:30"}] * 5
    assert not R.escalation(100, old, AS_OF, parse_ts)["escalate"]


def test_gold_validity():
    assert R.is_gold_active({"tier": "gold", "tier_valid_until": "2026-12-01"}, AS_OF, parse_ts)
    assert not R.is_gold_active({"tier": "gold", "tier_valid_until": "2026-11-30"}, AS_OF, parse_ts)
    assert not R.is_gold_active({"tier": "silver", "tier_valid_until": "2027-01-01"}, AS_OF, parse_ts)


def test_servers_end_to_end():
    async def go():
        async with MCPHub() as hub:
            assert {"kb_search", "kb_get_article", "customer_get", "orders_list", "order_get", "refunds_list",
                    "check_refund_eligibility", "compute_refund_amount", "escalation_check"} <= set(hub.tools)
            t = Tracer(None)
            ok, r = await hub.call("compute_refund_amount", {"order_id": "O2006", "as_of": "2026-12-01T10:00:00+05:30",
                                                             "whole_order": True}, t, "test")
            assert ok and r["refund_amount_inr"] == 170.0
            ok, r = await hub.call("order_get", {}, t, "test")  # bad args -> retried once, then reported
            assert not ok and sum(1 for x in t.records if x["event"] == "tool_call") == 3
            ok, r = await hub.call("kb_search", {"query": "late delivery"}, t, "test")
            assert ok and r["results"][0]["id"] in ("KB-007", "KB-022")
    asyncio.run(go())
