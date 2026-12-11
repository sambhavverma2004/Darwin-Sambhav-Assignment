# Section A – Saathi Mart multi-agent support system (MCP)

An orchestrator agent plus three sub-agents answer Saathi Mart support messages (English and Hinglish). They use three MCP servers that run over stdio. The system reads the customer's orders, applies the refund rules, finds help articles and drafts a reply. It asks a question when the message is unclear and abstains when the answer is not available.

## Install

```bash
python3.11 -m venv .venv
.venv/bin/pip install -r requirements.txt        # or: make install
cp .env.example .env                              # then fill in the LLM settings
```

`.env` / environment variables:

| variable | meaning | default |
|---|---|---|
| `LLM_BASE_URL` | any OpenAI-compatible endpoint, e.g. `https://api.groq.com/openai/v1`, `http://localhost:11434/v1` (Ollama) | OpenAI |
| `LLM_API_KEY` | key (any value for Ollama) | – |
| `LLM_MODEL` | model name | `llama3.1` |
| `DATA_DB` | SQLite database | `data/saathi.db` |
| `DOCS_DIR` | folder with `KB-*.md` | `data/kb` |
| `LLM_MAX_CALLS` | LLM calls allowed per case | `10` |
| `LLM_JSON_MODE` | `0` turns off `response_format=json_object` for providers or models that handle it badly. JSON mode is also switched off automatically when the provider rejects it | `1` |
| `LLM_EXTRA_BODY` | optional JSON merged into each request, e.g. `{"reasoning_effort":"low"}` | – |

Rate limits: a `429` response is waited out using the provider's "try again in" hint and then re-sent. These rejected requests do no model work, so they do not count toward the 10-call budget. Every request that reaches the model does count, including retries after bad output.

Tested with Groq `qwen/qwen3.8-27b` (`LLM_BASE_URL=https://api.groq.com/openai/v1`). Groq's `openai/gpt-oss-120b` also works with `LLM_JSON_MODE=0`, but on Groq it often returned empty outputs.

## Run

```bash
python -m app.run --input cases.jsonl --output out/
```

* `out/results.jsonl` has one line per case: `case_id`, `status` (`answered` | `abstained` | `needs_clarification`), `final_answer` and `citations`, plus a `reason` for non-answers.
* `out/traces/<case_id>.jsonl` has one line per step, with the fields `step, agent, event, tool, args, status, latency_ms`. Events are `plan, delegate, tool_call, tool_result, final, error`. Some lines carry extra fields: `result`, `error`, `llm_call` and `output`. The orchestrator's `final` line also holds the shared case notes.

`as_of` is used for every time window. The current IST time is used only if `as_of` is missing.

## Test

```bash
make test    # offline: refund rules + all three MCP servers over real stdio (no LLM needed)
make eval    # runs data/eval_cases.jsonl through the system and writes eval/results.json
make data    # regenerates the database, KB articles and eval cases (deterministic, seed 7)
```

## Architecture

```
cases.jsonl ─► app.run ─► orchestrator ──plan (LLM)──► JSON work messages {from,to,goal,inputs}
                              │
                 ┌────────────┼──────────────────────────┐
                 ▼ (parallel) ▼                          ▼ (after account)
           triage_agent   account_agent             policy_agent
                 │             │                          │
           helpdesk_kb      crm_db                  refund_policy        ◄─ MCP servers (stdio, mcp 2.3)
       kb_search          customer_get            check_refund_eligibility
       kb_get_article     orders_list             compute_refund_amount
                          order_get               escalation_check
                          refunds_list
                 └──────────── shared case notes ─────────┘
                              │
                 orchestrator combines → status, final_answer, citations, reply (LLM) → results.jsonl + trace
```

* **Orchestrator** (`app/orchestrator.py`) makes one LLM call for the plan. The plan holds the intent guess, the ids mentioned, the claimed items, whether the message is clear, and which agents are needed. The orchestrator then delegates to `triage_agent` and `account_agent` in parallel. When the case is a refund claim on a known order, it also calls `policy_agent`. It then decides the status, sets the priority and makes one LLM call to write the reply.
* **Sub-agents** (`app/agents.py`) all run the same loop. Each one gets the work message, the shared notes and the tool catalogue of its MCP server, which is listed live with `list_tools`. The LLM chooses which tools to call and can call several in one turn. Nothing maps a case to a tool. Structured facts are taken from tool results, never from LLM text: amounts, eligibility, ids and KB ids. KB ids that did not appear in a search result are dropped.
* **MCP servers** (`app/servers/`) are built with `mcp.server.MCPServer` and started by `app/mcp_hub.py` over stdio. The refund rules are pure functions in `app/policy_rules.py`, so they are unit-tested.
* **Collaboration.** Agents exchange `{from, to, goal, inputs}` JSON messages, which appear as `delegate` trace events. Each agent writes its result into `case.notes`, the shared notes that later agents see.
* **Errors.** Every tool call is retried once. If it still fails, the error is traced and the orchestrator answers `abstained` with a reason. Every case runs in its own try/except and timeout, so one failure never stops the run. LLM calls are capped at 10 per case, a budget that counts every retry. The normal path uses at most 9 calls: plan 1, triage ≤2, account ≤3, policy ≤2 and reply 1. If the budget runs out, a template reply is used.

### Decision rules (deterministic, after the agents)

| situation | status |
|---|---|
| plan says unclear, or a claim / refund-status message has no order id, customer id or name | `needs_clarification` (asks a question) |
| claim with no affected item stated | `needs_clarification` |
| the order id is not in the DB, or a CRM / policy tool still fails after retry | `abstained` |
| an `other` question that no help article answers | `abstained` |
| otherwise | `answered` |

Priority: **P1** when `escalation_check` says to escalate. **P2** when a refund is due for a damaged, missing or wrong item. Otherwise **P3**.

### Refund rules (`refund_policy` server)

* Windows are measured from `delivered_at` to `as_of`: perishables ≤ 48 h (inclusive) and other items ≤ 7 days. Orders that are not delivered (cancelled or out for delivery) are not eligible.
* The coupon is split across all lines in proportion to line price. Refund = `qty × unit_price − coupon × line/subtotal`, rounded to paise.
* The delivery fee is added only when every unit of every line is claimed and eligible.
* `refund_method = instant_wallet` when the tier is gold and the `tier_valid_until` date is on or after the `as_of` date. Otherwise it is the original payment method.
* Escalate when the computed claim is above ₹5,000. Also escalate when the customer already has ≥3 refunds created in `[as_of − 30 days, as_of]`, because the new one would be the 4th.

### Interpretation choices

* `refund_status`: `refund_eligible = true` and `refund_amount_inr` = the total already refunded on that order when a refund record exists. Otherwise `false` / `null`. The refund ids are cited.
* `late_delivery` alone gives no refund (KB-007), so it is P3.
* `citations` holds the KB ids used and `orders:<id>`. It also holds `refunds:<id>` for refund-status answers and for the refunds counted in a 4th-refund escalation.
* `reply_draft` is cut to 100 words. The reply prompt asks for ≤80 words in the customer's language.

## Data (`data/`)

* `saathi.db` has exactly the required schema and 1,384 rows: 159 customers, 317 orders, 813 order_items and 95 refunds. Dates are ISO 8601 with `+05:30`. Most rows are random, from seed 7. The fixture rows `C201–C209`, `O2001–O2017` and `R0501–R0505` were made by hand so the expected answers can be worked out.
* `kb/KB-001.md … KB-032.md` are 32 help articles. KB-020 to KB-024 and KB-031 are in Hinglish.
* `eval_cases.jsonl` holds the 20 test cases with expected answers: 14 answered, 2 unclear and 2 unanswerable. `cases.jsonl` is the same file, and the `expected` key is ignored by the runner.

Worked examples (as_of 2026-12-01 10:00 IST):

* **c01, O2001.** 2× milk at ₹68 = 136. Subtotal 852, coupon 100, so the share is 15.96 and the refund is **₹120.04**. Delivered 15 h ago, so it is inside the 48 h window. P2.
* **c03, O2003.** The curd was delivered 74 h ago, which is past 48 h, so it is not eligible. P3.
* **c06, O2006.** Whole order: 155 − 20 coupon + 35 delivery fee = **₹170**.
* **c07, O2007.** Whole order: 6,000 − 300 = **₹5,700**, which is above ₹5,000, so it is escalated (P1). The gold tier expired on 2026-11-15, so the refund is not instant.
* **c08, O2011.** Bananas ₹60. C206 already had refunds R0501–R0503 in the last 30 days, so this is the 4th refund: escalate, P1.
* **c19, O2017.** The milk is at 49 h, so it is out of the window. The jar costs 300 − 37×300/368 = **₹269.84**. P2.

## Results

From `make eval` with Groq `qwen/qwen3.8-27b`, temperature 0. The full per-case details are in `eval/results.json`, and the traces are in `eval/out/traces/`.

| metric | score |
|---|---|
| answer accuracy (status + category, priority, refund_eligible, amount ±₹1) | **0.95** (19/20) |
| field accuracy on answered cases: category / priority / refund_eligible / amount | 1.00 / 1.00 / 1.00 / 1.00 |
| correct `abstained`: recall / precision | 1.00 / 0.67 |
| correct `needs_clarification` | 1.00 |
| sub-agent accuracy | 1.00 |
| tool-choice accuracy | 0.95 |
| citation accuracy (answered cases) | 0.94 |
| max LLM calls in one case | 10 (limit 10) |

The only miss was **c20**, and it was not a logic error. Groq's free tier allows 200k tokens per day, and the run used that up during the last case. The LLM calls were rejected even after waiting, so the system **abstained with a reason** instead of crashing or guessing. This is the error handling the assignment asks for. Re-running that case once the quota resets answers it normally: `python -m app.run --input data/eval_cases.jsonl --output eval/out --resume`.

Each case takes about 60–90 s on Groq's free tier, because the system waits out the 8k tokens-per-minute limit. A paid or local endpoint is much faster.
