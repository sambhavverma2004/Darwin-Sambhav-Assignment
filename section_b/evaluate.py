"""Score predictions against gold labels.

python evaluate.py --gold data/test.jsonl --pred preds.jsonl [--name base] [--errors 5]

Metrics
  valid_json   share of rows whose raw generation parsed as a JSON object with all 6 keys
               (read from <pred>.raw.jsonl; if missing, rows with any non-null field count as valid)
  field_f1     micro F1 over the 6 fields. For each field: a correct non-null prediction is a TP,
               a wrong non-null prediction is an FP (and an FN if gold is non-null), a null
               prediction for a non-null gold is an FN. Correct nulls are ignored.
  field_acc    per-field accuracy (nulls included)
  exact_match  share of rows where all 6 fields match
"""
import argparse
import json
import os
import re

from common import FIELDS


def norm(field, v):
    if v is None:
        return None
    if field == "amount_inr":
        try:
            f = float(v)
            return int(f) if f.is_integer() else round(f, 2)
        except (TypeError, ValueError):
            return str(v)
    s = re.sub(r"\s+", " ", str(v).strip().lower())
    return s.lstrip("#") if field == "order_id" else s


def score(gold_rows, pred_rows, raw_rows=None):
    pred = {r["id"]: r.get("output") or {} for r in pred_rows}
    tp = fp = fn = em = 0
    acc = {f: 0 for f in FIELDS}
    for g in gold_rows:
        p = pred.get(g["id"], {})
        all_ok = True
        for f in FIELDS:
            gv, pv = norm(f, g["output"].get(f)), norm(f, p.get(f))
            if gv == pv:
                acc[f] += 1
                if gv is not None:
                    tp += 1
            else:
                all_ok = False
                if pv is not None:
                    fp += 1
                if gv is not None:
                    fn += 1
        em += all_ok
    n = len(gold_rows)
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    if raw_rows is not None:
        valid = sum(r["valid_json"] for r in raw_rows) / max(len(raw_rows), 1)
    else:
        valid = sum(any(v is not None for v in (pred.get(g["id"]) or {}).values()) for g in gold_rows) / n
    return {"n": n, "valid_json": round(valid, 4),
            "field_f1": round(2 * prec * rec / (prec + rec) if prec + rec else 0.0, 4),
            "field_precision": round(prec, 4), "field_recall": round(rec, 4),
            "exact_match": round(em / n, 4),
            "field_acc": {f: round(acc[f] / n, 4) for f in FIELDS}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gold", required=True)
    ap.add_argument("--pred", required=True)
    ap.add_argument("--name", default="model")
    ap.add_argument("--errors", type=int, default=0, help="print this many wrong rows")
    ap.add_argument("--save", default=None, help="write metrics JSON here")
    a = ap.parse_args()
    gold = [json.loads(l) for l in open(a.gold, encoding="utf-8") if l.strip()]
    preds = [json.loads(l) for l in open(a.pred, encoding="utf-8") if l.strip()]
    raw_path = a.pred + ".raw.jsonl"
    raw = [json.loads(l) for l in open(raw_path, encoding="utf-8")] if os.path.exists(raw_path) else None
    m = score(gold, preds, raw)
    m["name"] = a.name
    print(json.dumps(m, indent=2))
    if a.save:
        with open(a.save, "w") as f:
            json.dump(m, f, indent=2)
    if a.errors:
        pm = {r["id"]: r["output"] for r in preds}
        shown = 0
        for g in gold:
            p = pm.get(g["id"], {})
            diff = {f: (g["output"].get(f), p.get(f)) for f in FIELDS
                    if norm(f, g["output"].get(f)) != norm(f, p.get(f))}
            if diff:
                print(f"\n[{g['id']}] {g['input']}\n  gold vs pred: {diff}")
                shown += 1
                if shown >= a.errors:
                    break


if __name__ == "__main__":
    main()
