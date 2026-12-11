"""Prompt format, JSON parsing and output normalisation shared by train/predict/evaluate."""
import json
import re

FIELDS = ["intent", "sentiment", "order_id", "product_name", "city", "amount_inr"]
INTENTS = ["late_delivery", "missing_item", "damaged_item", "wrong_item",
           "refund_status", "payment_issue", "cancel_order", "other"]
SENTIMENTS = ["positive", "neutral", "negative"]

SYSTEM = (
    "You extract structured data from customer messages about grocery orders. "
    "Messages can be in English or Hinglish. Reply with one JSON object only, no other text, with keys: "
    "intent (one of " + ", ".join(INTENTS) + "), "
    "sentiment (positive, neutral or negative), "
    "order_id (string as written, without a leading #), product_name (string as written), "
    "city (string), amount_inr (number). Use null for any field not stated in the message."
)


def build_messages(text):
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": text}]


def prompt_text(tokenizer, text):
    kwargs = dict(tokenize=False, add_generation_prompt=True)
    try:  # Qwen3 family: switch off the thinking block
        return tokenizer.apply_chat_template(build_messages(text), enable_thinking=False, **kwargs)
    except TypeError:
        return tokenizer.apply_chat_template(build_messages(text), **kwargs)


def target_text(output):
    return json.dumps({k: output.get(k) for k in FIELDS}, ensure_ascii=False)


def parse_json(raw):
    """Return (dict or None). Accepts a JSON object anywhere in the text."""
    raw = re.sub(r"<think>.*?</think>", "", raw, flags=re.S).strip()
    raw = re.sub(r"^```(?:json)?|```$", "", raw.strip(), flags=re.M).strip()
    try:
        obj = json.loads(raw)
        return obj if isinstance(obj, dict) else None
    except Exception:
        pass
    m = re.search(r"\{.*\}", raw, flags=re.S)
    if m:
        try:
            obj = json.loads(m.group(0))
            return obj if isinstance(obj, dict) else None
        except Exception:
            return None
    return None


def _num(x):
    if x is None or isinstance(x, bool):
        return None
    if isinstance(x, (int, float)):
        return int(x) if float(x).is_integer() else float(x)
    s = re.sub(r"[^\d.]", "", str(x))
    try:
        f = float(s)
        return int(f) if f.is_integer() else f
    except ValueError:
        return None


def _str(x):
    if x is None:
        return None
    s = str(x).strip()
    return None if s == "" or s.lower() in {"null", "none", "n/a"} else s


def normalise(obj):
    """Coerce a parsed dict into the exact output schema."""
    obj = obj or {}
    out = {k: None for k in FIELDS}
    it = _str(obj.get("intent"))
    out["intent"] = it.lower() if it and it.lower() in INTENTS else ("other" if it else None)
    se = _str(obj.get("sentiment"))
    out["sentiment"] = se.lower() if se and se.lower() in SENTIMENTS else None
    oid = _str(obj.get("order_id"))
    out["order_id"] = oid.lstrip("#") if oid else None
    out["product_name"] = _str(obj.get("product_name"))
    out["city"] = _str(obj.get("city"))
    out["amount_inr"] = _num(obj.get("amount_inr"))
    return out
