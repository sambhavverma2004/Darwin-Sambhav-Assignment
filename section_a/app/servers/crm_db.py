"""MCP server `crm_db`: read-only access to customers, orders, order items and refunds (SQLite at $DATA_DB)."""
from __future__ import annotations

from mcp.server import MCPServer

from app.db import norm_id, rows

mcp = MCPServer("crm_db", instructions="Look up Saathi Mart customers, orders, order items and refunds.",
                log_level="WARNING")


@mcp.tool()
def customer_get(customer_id: str | None = None, name: str | None = None) -> dict:
    """Get a customer by customer_id (e.g. C012), or search by (part of) their name.
    Returns tier (gold/silver/standard) and tier_valid_until."""
    if customer_id:
        found = rows("SELECT * FROM customers WHERE upper(customer_id)=?", (norm_id(customer_id),))
    elif name:
        found = rows("SELECT * FROM customers WHERE lower(name) LIKE ? LIMIT 5", (f"%{name.strip().lower()}%",))
    else:
        return {"found": False, "error": "give customer_id or name"}
    return {"found": bool(found), "customers": found}


@mcp.tool()
def orders_list(customer_id: str, limit: int = 10) -> dict:
    """List a customer's most recent orders (newest first) with status, delivered_at, coupon and delivery fee."""
    found = rows("SELECT * FROM orders WHERE upper(customer_id)=? ORDER BY coalesce(delivered_at,'9999') DESC LIMIT ?",
                 (norm_id(customer_id), max(1, min(int(limit), 50))))
    return {"customer_id": norm_id(customer_id), "count": len(found), "orders": found}


@mcp.tool()
def order_get(order_id: str) -> dict:
    """Get one order by order_id (e.g. O1023) including its line items (sku, name, perishable, qty, unit_price_inr)
    and the owning customer_id."""
    oid = norm_id(order_id)
    found = rows("SELECT * FROM orders WHERE upper(order_id)=?", (oid,))
    if not found:
        return {"found": False, "order_id": oid}
    items = rows("SELECT sku, name, perishable, qty, unit_price_inr FROM order_items WHERE upper(order_id)=?", (oid,))
    order = found[0]
    order["items"] = items
    order["subtotal_inr"] = round(sum(i["qty"] * i["unit_price_inr"] for i in items), 2)
    return {"found": True, "order": order}


@mcp.tool()
def refunds_list(order_id: str | None = None, customer_id: str | None = None) -> dict:
    """List refunds already made, for one order_id or for all orders of a customer_id (newest first)."""
    if order_id:
        found = rows("SELECT * FROM refunds WHERE upper(order_id)=? ORDER BY created_at DESC", (norm_id(order_id),))
    elif customer_id:
        found = rows("SELECT r.* FROM refunds r JOIN orders o ON o.order_id=r.order_id "
                     "WHERE upper(o.customer_id)=? ORDER BY r.created_at DESC", (norm_id(customer_id),))
    else:
        return {"error": "give order_id or customer_id", "refunds": []}
    return {"count": len(found), "refunds": found}


if __name__ == "__main__":
    mcp.run()
