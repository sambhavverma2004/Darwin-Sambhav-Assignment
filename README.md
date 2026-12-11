# Digital Darwin – Home Assignment (Sambhav Verma)

| folder | what it is |
|---|---|
| [`section_a/`](section_a/) | **Multi-agent system with MCP**: Saathi Mart support assistant. An orchestrator and three sub-agents (triage, account, policy) use three MCP servers over stdio (`helpdesk_kb`, `crm_db`, `refund_policy`). Includes the data, 20 eval cases and `eval/results.json`. See [`section_a/README.md`](section_a/README.md). |
| [`section_b/`](section_b/) | **Fine-tuned small language model**: Hinglish order-complaint extraction with a LoRA adapter on Qwen3-1.7B. Includes the dataset, training notebook, `predict.py`, `scratch.py` (SDPA from scratch) and `answers.md`. See [`section_b/README.md`](section_b/README.md). |

**Hugging Face model (Section B):** https://huggingface.co/samhustler/qwen3-1.7b-hinglish-order-extract-lora

**Section C** (system design) is sent separately by email as `Sambhav_Verma_section_c.docx`.

## Quick start

```bash
# Section A
cd section_a
python3.11 -m venv .venv && .venv/bin/pip install -r requirements.txt
cp .env.example .env            # set LLM_BASE_URL, LLM_API_KEY, LLM_MODEL
python -m app.run --input cases.jsonl --output out/
make eval                       # -> eval/results.json

# Section B
cd section_b
pip install -r requirements.txt
python predict.py --model-dir samhustler/qwen3-1.7b-hinglish-order-extract-lora --input data/test.jsonl --output preds.jsonl
```

Model weights live on Hugging Face, not in this repository.
