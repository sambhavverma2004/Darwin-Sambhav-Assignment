"""Write data/eval_cases.jsonl: 20 test cases with hand-worked expected answers (see README for the maths)."""
import json
from pathlib import Path

AS = "2026-12-01T10:00:00+05:30"
T, A, P = "triage_agent", "account_agent", "policy_agent"
CASES = [
 # id, text, status, category, priority, eligible, amount, kb_any_of, must_cite, agents, tools
 ("c01", "Hi, my order O2001 came yesterday and both the Amul milk packets were leaking. Please refund.",
  "answered", "damaged_item", "P2", True, 120.04, ["KB-004", "KB-002", "KB-001", "KB-021"], ["orders:O2001"], [T, A, P], ["kb_search", "order_get", "compute_refund_amount"]),
 ("c02", "Bhai mera order O2002 aaya par paneer nahi aaya packet mein. Refund chahiye jaldi.",
  "answered", "missing_item", "P2", True, 90.0, ["KB-005", "KB-023", "KB-020"], ["orders:O2002"], [T, A, P], ["kb_search", "order_get", "compute_refund_amount"]),
 ("c03", "Order O2003 ka dahi kharab nikla, smell aa rahi thi. Refund do please.",
  "answered", "damaged_item", "P3", False, None, ["KB-002", "KB-021", "KB-004", "KB-020"], ["orders:O2003"], [T, A, P], ["kb_search", "order_get"]),
 ("c04", "I ordered Surf Excel 1kg in order O2004 but received Ariel instead. I want a refund for it.",
  "answered", "wrong_item", "P2", True, 207.0, ["KB-006", "KB-031"], ["orders:O2004"], [T, A, P], ["kb_search", "order_get", "compute_refund_amount"]),
 ("c05", "The Nescafe jar in order O2005 was broken when it arrived. Can I get my money back?",
  "answered", "damaged_item", "P3", False, None, ["KB-003", "KB-004", "KB-001"], ["orders:O2005"], [T, A, P], ["kb_search", "order_get"]),
 ("c06", "Pura order O2006 kharab tha - tamatar, pyaaz aur bread sab sad gaye the. Poora refund chahiye.",
  "answered", "damaged_item", "P2", True, 170.0, ["KB-021", "KB-011", "KB-020", "KB-004", "KB-025"], ["orders:O2006"], [T, A, P], ["kb_search", "order_get", "compute_refund_amount"]),
 ("c07", "Order O2007: both olive oil cans and the dry fruits box arrived completely crushed. I want a full refund for the entire order.",
  "answered", "damaged_item", "P1", True, 5700.0, ["KB-012", "KB-004", "KB-001", "KB-003"], ["orders:O2007"], [T, A, P], ["kb_search", "order_get", "escalation_check"]),
 ("c08", "The bananas in my order O2011 were totally black and rotten. Please refund.",
  "answered", "damaged_item", "P1", True, 60.0, ["KB-002", "KB-004", "KB-025", "KB-032", "KB-012"], ["orders:O2011"], [T, A, P], ["kb_search", "order_get", "escalation_check"]),
 ("c09", "Where is my refund for order O2012? It's been a few days.",
  "answered", "refund_status", "P3", True, 155.0, ["KB-008"], ["orders:O2012", "refunds:R0504"], [T, A], ["kb_search", "order_get", "refunds_list"]),
 ("c10", "Order O2013 aaj subah 2 ghante late aaya. Ye kya service hai?",
  "answered", "late_delivery", "P3", False, None, ["KB-007", "KB-022"], [], [T], ["kb_search"]),
 ("c11", "Mera order kharab hai, kya karun?",
  "needs_clarification", None, None, None, None, [], [], [T], []),
 ("c12", "Hi, there is a problem with my order.",
  "needs_clarification", None, None, None, None, [], [], [T], []),
 ("c13", "My order O9999 had a broken egg tray, please refund.",
  "abstained", None, None, None, None, [], [], [T, A], ["order_get"]),
 ("c14", "Are you hiring delivery partners in Nashik? How much salary do riders get per month?",
  "abstained", None, None, None, None, [], [], [T], ["kb_search"]),
 ("c15", "How do I change my delivery address for an order I just placed?",
  "answered", "other", "P3", False, None, ["KB-013"], [], [T], ["kb_search"]),
 ("c16", "Order O2014 mein 2 Amul butter the, ek hi aaya. Ek butter missing hai.",
  "answered", "missing_item", "P2", True, 56.0, ["KB-005", "KB-023"], ["orders:O2014"], [T, A, P], ["kb_search", "order_get", "compute_refund_amount"]),
 ("c17", "I cancelled order O2015 two days ago. When will I get my money back?",
  "answered", "refund_status", "P3", True, 375.0, ["KB-014", "KB-008"], ["orders:O2015", "refunds:R0505"], [T, A], ["kb_search", "order_get", "refunds_list"]),
 ("c18", "My order O2016 still hasn't arrived, it's already an hour past the slot. Where is it?",
  "answered", "late_delivery", "P3", False, None, ["KB-007", "KB-017"], [], [T], ["kb_search"]),
 ("c19", "Order O2017: the milk packet and the Borosil glass jar both came damaged. Please refund both.",
  "answered", "damaged_item", "P2", True, 269.84, ["KB-004", "KB-002", "KB-003", "KB-001"], ["orders:O2017"], [T, A, P], ["kb_search", "order_get", "compute_refund_amount"]),
 ("c20", "Can you tell me the refund status of order O2001?",
  "answered", "refund_status", "P3", False, None, ["KB-008"], ["orders:O2001"], [T, A], ["kb_search", "order_get", "refunds_list"]),
]

out = Path(__file__).resolve().parent.parent / "data" / "eval_cases.jsonl"
with out.open("w", encoding="utf-8") as f:
    for cid, text, st, cat, pr, el, amt, kb, cite, agents, tools in CASES:
        f.write(json.dumps({"case_id": cid, "input": {"text": text, "as_of": AS}, "expected": {
            "status": st, "category": cat, "priority": pr, "refund_eligible": el, "refund_amount_inr": amt,
            "kb_any_of": kb, "must_cite": cite, "agents": agents, "tools": tools}}, ensure_ascii=False) + "\n")
print(f"wrote {len(CASES)} cases to {out}")
