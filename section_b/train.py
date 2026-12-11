"""LoRA fine-tuning for Hinglish order-complaint extraction (fp16, fits a free T4).

python train.py --model Qwen/Qwen3-1.7B --train data/train.jsonl --val data/val.jsonl --out lora-out
Optional: --push-to <hf-user>/<repo> (reads HF_TOKEN from the environment).
"""
import argparse
import json
import os

import torch
from peft import LoraConfig, get_peft_model
from transformers import (AutoModelForCausalLM, AutoTokenizer, Trainer, TrainingArguments,
                          set_seed)

from common import prompt_text, target_text


class JsonlSFT(torch.utils.data.Dataset):
    """Tokenised prompt + target; loss only on the target tokens."""

    def __init__(self, path, tok, max_len):
        self.items = []
        for line in open(path, encoding="utf-8"):
            r = json.loads(line)
            p = tok(prompt_text(tok, r["input"]), add_special_tokens=False)["input_ids"]
            t = tok(target_text(r["output"]) + tok.eos_token, add_special_tokens=False)["input_ids"]
            ids = (p + t)[:max_len]
            labels = ([-100] * len(p) + t)[:max_len]
            self.items.append({"input_ids": ids, "labels": labels})

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        return self.items[i]


def collate(pad_id):
    def fn(batch):
        L = max(len(b["input_ids"]) for b in batch)
        ids = torch.full((len(batch), L), pad_id, dtype=torch.long)
        lab = torch.full((len(batch), L), -100, dtype=torch.long)
        att = torch.zeros((len(batch), L), dtype=torch.long)
        for i, b in enumerate(batch):
            n = len(b["input_ids"])
            ids[i, :n] = torch.tensor(b["input_ids"])
            lab[i, :n] = torch.tensor(b["labels"])
            att[i, :n] = 1
        return {"input_ids": ids, "labels": lab, "attention_mask": att}
    return fn


def plot_loss(history, out_dir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    tr = [(h["step"], h["loss"]) for h in history if "loss" in h]
    ev = [(h["step"], h["eval_loss"]) for h in history if "eval_loss" in h]
    plt.figure(figsize=(6, 4))
    if tr:
        plt.plot(*zip(*tr), label="train loss")
    if ev:
        plt.plot(*zip(*ev), marker="o", label="val loss")
    plt.xlabel("step"); plt.ylabel("loss"); plt.title("LoRA fine-tuning loss"); plt.legend(); plt.grid(alpha=.3)
    plt.tight_layout(); plt.savefig(os.path.join(out_dir, "loss_curve.png"), dpi=150)
    with open(os.path.join(out_dir, "loss_history.json"), "w") as f:
        json.dump(history, f, indent=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-1.7B")
    ap.add_argument("--train", default="data/train.jsonl")
    ap.add_argument("--val", default="data/val.jsonl")
    ap.add_argument("--out", default="lora-out")
    ap.add_argument("--epochs", type=float, default=2)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--max-len", type=int, default=384)
    ap.add_argument("--r", type=int, default=16)
    ap.add_argument("--alpha", type=int, default=32)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--push-to", default=None)
    a = ap.parse_args()
    set_seed(a.seed)

    cuda = torch.cuda.is_available()
    tok = AutoTokenizer.from_pretrained(a.model)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    # T4 has no bf16: base weights in fp16, LoRA weights stay fp32, AMP fp16 for compute.
    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.float16 if cuda else torch.float32)
    model.config.use_cache = False
    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()
    lcfg = LoraConfig(r=a.r, lora_alpha=a.alpha, lora_dropout=0.05, bias="none", task_type="CAUSAL_LM",
                      target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])
    model = get_peft_model(model, lcfg)
    for p in model.parameters():  # keep trainable LoRA weights in fp32 so the fp16 grad scaler works
        if p.requires_grad:
            p.data = p.data.float()
    model.print_trainable_parameters()

    tr, va = JsonlSFT(a.train, tok, a.max_len), JsonlSFT(a.val, tok, a.max_len)
    args = TrainingArguments(
        output_dir=a.out, num_train_epochs=a.epochs, learning_rate=a.lr,
        per_device_train_batch_size=a.batch_size, per_device_eval_batch_size=a.batch_size,
        gradient_accumulation_steps=a.grad_accum, warmup_steps=10, lr_scheduler_type="cosine",
        logging_steps=5, eval_strategy="steps", eval_steps=25, save_strategy="no",
        fp16=cuda, bf16=False, report_to="none", seed=a.seed, remove_unused_columns=False,
        gradient_checkpointing=True, dataloader_num_workers=0)
    trainer = Trainer(model=model, args=args, train_dataset=tr, eval_dataset=va,
                      data_collator=collate(tok.pad_token_id))
    trainer.train()
    os.makedirs(a.out, exist_ok=True)
    model.save_pretrained(a.out)
    tok.save_pretrained(a.out)
    plot_loss(trainer.state.log_history, a.out)
    print("saved adapter to", a.out)
    if a.push_to:
        model.push_to_hub(a.push_to, token=os.environ.get("HF_TOKEN"))
        tok.push_to_hub(a.push_to, token=os.environ.get("HF_TOKEN"))
        print("pushed to https://huggingface.co/" + a.push_to)


if __name__ == "__main__":
    main()
