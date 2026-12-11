"""Score a run against data/eval_cases.jsonl and write eval/results.json.

Metrics (each a share of cases, 0..1):
  answer_accuracy      status matches, and for expected 'answered' cases also category, priority,
                       refund_eligible and refund_amount_inr (+/- Rs 1) match
  abstained            recall = expected-abstained cases that abstained; precision = abstains that were expected
  sub_agent_accuracy   every expected sub-agent was delegated to (from the trace)
  tool_choice_accuracy every expected tool was called successfully (from the trace)
  citation_accuracy    (answered cases) all must-cite ids present and at least one acceptable KB article cited
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def load_jsonl(p: Path) -> list[dict]:
    return [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines() if x.strip()]


def amount_ok(exp, got) -> bool:
    if exp is None or got is None:
        return exp is None and got is None
    return abs(float(exp) - float(got)) <= 1.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", default="data/eval_cases.jsonl", type=Path)
    ap.add_argument("--out", default="eval/out", type=Path)
    ap.add_argument("--report", default="eval/results.json", type=Path)
    a = ap.parse_args()

    cases = load_jsonl(a.cases)
    preds = {r["case_id"]: r for r in load_jsonl(a.out / "results.jsonl")}
    rows, n = [], len(cases)
    for c in cases:
        e, cid = c["expected"], c["case_id"]
        p = preds.get(cid, {"status": "missing", "final_answer": {}, "citations": []})
        fa = p.get("final_answer") or {}
        trace_path = a.out / "traces" / f"{cid}.jsonl"
        trace = load_jsonl(trace_path) if trace_path.exists() else []
        agents = {t["args"]["to"] for t in trace if t["event"] == "delegate" and isinstance(t.get("args"), dict)}
        tools = {t["tool"] for t in trace if t["event"] == "tool_result" and t["status"] == "ok"}
        llm_calls = max([t.get("llm_call", 0) for t in trace] + [0])

        status_ok = p["status"] == e["status"]
        fields = {}
        if e["status"] == "answered":
            fields = {"category": fa.get("category") == e["category"], "priority": fa.get("priority") == e["priority"],
                      "refund_eligible": fa.get("refund_eligible") == e["refund_eligible"],
                      "refund_amount_inr": amount_ok(e["refund_amount_inr"], fa.get("refund_amount_inr"))}
        answer_ok = status_ok and all(fields.values())
        cites = set(p.get("citations") or [])
        cite_ok = None
        if e["status"] == "answered":
            cite_ok = set(e["must_cite"]) <= cites and (not e["kb_any_of"] or bool(cites & set(e["kb_any_of"])))
        rows.append({"case_id": cid, "expected_status": e["status"], "status": p["status"], "answer_ok": answer_ok,
                     "fields": fields, "sub_agents_ok": set(e["agents"]) <= agents,
                     "tools_ok": set(e["tools"]) <= tools, "citations_ok": cite_ok, "llm_calls": llm_calls,
                     "agents_called": sorted(agents), "tools_called": sorted(tools),
                     "citations": sorted(cites), "got": fa})

    exp_abs = [r for r in rows if r["expected_status"] == "abstained"]
    got_abs = [r for r in rows if r["status"] == "abstained"]
    answered = [r for r in rows if r["expected_status"] == "answered"]

    def share(xs):
        xs = list(xs)
        return round(sum(bool(x) for x in xs) / len(xs), 3) if xs else None

    report = {
        "n_cases": n,
        "answer_accuracy": share(r["answer_ok"] for r in rows),
        "status_accuracy": share(r["status"] == r["expected_status"] for r in rows),
        "correct_abstained": {"recall": share(r["status"] == "abstained" for r in exp_abs),
                              "precision": share(r["expected_status"] == "abstained" for r in got_abs),
                              "expected": len(exp_abs), "predicted": len(got_abs)},
        "correct_needs_clarification": share(r["status"] == "needs_clarification" for r in rows
                                             if r["expected_status"] == "needs_clarification"),
        "sub_agent_accuracy": share(r["sub_agents_ok"] for r in rows),
        "tool_choice_accuracy": share(r["tools_ok"] for r in rows),
        "citation_accuracy": share(r["citations_ok"] for r in answered),
        "field_accuracy_on_answered": {k: share(r["fields"].get(k) for r in answered)
                                       for k in ("category", "priority", "refund_eligible", "refund_amount_inr")},
        "max_llm_calls_per_case": max(r["llm_calls"] for r in rows) if rows else 0,
        "cases": rows,
    }
    a.report.parent.mkdir(parents=True, exist_ok=True)
    a.report.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "cases"}, indent=2))
    for r in rows:
        if not (r["answer_ok"] and r["sub_agents_ok"] and r["tools_ok"] and r["citations_ok"] in (None, True)):
            print(f"  MISS {r['case_id']}: status {r['status']} (exp {r['expected_status']}) fields={r['fields']} "
                  f"agents_ok={r['sub_agents_ok']} tools_ok={r['tools_ok']} cites_ok={r['citations_ok']}")


if __name__ == "__main__":
    main()
