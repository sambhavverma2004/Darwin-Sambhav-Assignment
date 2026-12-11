"""Run a base model, a merged fine-tuned model or a LoRA adapter on a JSONL file.

python predict.py --model-dir <folder or HF repo> --input test.jsonl --output preds.jsonl

Writes one {"id", "output"} line per input row, in the same order. A sidecar file
<output>.raw.jsonl keeps the raw generation and whether it was valid JSON.
"""
import argparse
import json
import os

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from common import FIELDS, normalise, parse_json, prompt_text


def is_adapter(model_dir):
    if os.path.isdir(model_dir):
        return os.path.exists(os.path.join(model_dir, "adapter_config.json"))
    try:
        from huggingface_hub import file_exists
        return file_exists(model_dir, "adapter_config.json")
    except Exception:
        return False


def load(model_dir, dtype):
    if is_adapter(model_dir):
        from peft import PeftConfig, PeftModel
        base_id = PeftConfig.from_pretrained(model_dir).base_model_name_or_path
        tok_src = model_dir
        try:
            tok = AutoTokenizer.from_pretrained(tok_src)
        except Exception:
            tok = AutoTokenizer.from_pretrained(base_id)
        model = AutoModelForCausalLM.from_pretrained(base_id, dtype=dtype)
        model = PeftModel.from_pretrained(model, model_dir).merge_and_unload()
    else:
        tok = AutoTokenizer.from_pretrained(model_dir)
        model = AutoModelForCausalLM.from_pretrained(model_dir, dtype=dtype)
    return tok, model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--max-new-tokens", type=int, default=128)
    a = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32
    tok, model = load(a.model_dir, dtype)
    model.to(device).eval()
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    rows = [json.loads(l) for l in open(a.input, encoding="utf-8") if l.strip()]
    os.makedirs(os.path.dirname(os.path.abspath(a.output)), exist_ok=True)
    with open(a.output, "w", encoding="utf-8") as fo, open(a.output + ".raw.jsonl", "w", encoding="utf-8") as fr:
        for i in range(0, len(rows), a.batch_size):
            batch = rows[i:i + a.batch_size]
            prompts = [prompt_text(tok, r["input"]) for r in batch]
            enc = tok(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to(device)
            with torch.no_grad():
                gen = model.generate(**enc, max_new_tokens=a.max_new_tokens, do_sample=False,
                                     pad_token_id=tok.pad_token_id)
            texts = tok.batch_decode(gen[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
            for r, t in zip(batch, texts):
                obj = parse_json(t)
                valid = obj is not None and all(k in obj for k in FIELDS)
                fo.write(json.dumps({"id": r["id"], "output": normalise(obj)}, ensure_ascii=False) + "\n")
                fr.write(json.dumps({"id": r["id"], "raw": t, "valid_json": valid}, ensure_ascii=False) + "\n")
            print(f"{min(i + a.batch_size, len(rows))}/{len(rows)}", flush=True)


if __name__ == "__main__":
    main()
