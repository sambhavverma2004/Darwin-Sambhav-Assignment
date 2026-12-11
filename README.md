# Digital Darwin Home Assignment – Section A

Multi-agent customer-support system for **Saathi Mart** (made-up grocery delivery company, Pune) built with an
orchestrator, three sub-agents and three MCP servers (`mcp==2.3.0`, stdio).

Everything is in [`section_a/`](section_a/) – see [`section_a/README.md`](section_a/README.md) for install, run,
test, architecture and results.

```bash
cd section_a
python3.11 -m venv .venv && .venv/bin/pip install -r requirements.txt
cp .env.example .env          # set LLM_BASE_URL, LLM_API_KEY, LLM_MODEL
python -m app.run --input cases.jsonl --output out/
make eval                     # -> eval/results.json
```
