PY ?= $(shell [ -x .venv/bin/python ] && echo .venv/bin/python || echo python)

.PHONY: install data test run eval clean

install:
	python3.11 -m venv .venv && .venv/bin/pip install -r requirements.txt

data:            ## regenerate data/saathi.db, data/kb/*.md and data/eval_cases.jsonl
	$(PY) scripts/make_data.py
	$(PY) scripts/make_cases.py

test:            ## offline tests: refund rules + MCP servers (no LLM needed)
	$(PY) -m pytest -q tests

run:             ## run the system on cases.jsonl -> out/
	$(PY) -m app.run --input cases.jsonl --output out/

eval:            ## run the 20 eval cases and score them -> eval/results.json
	$(PY) -m app.run --input data/eval_cases.jsonl --output eval/out
	$(PY) eval/evaluate.py --cases data/eval_cases.jsonl --out eval/out --report eval/results.json

clean:
	rm -rf out eval/out
