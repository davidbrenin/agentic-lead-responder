# Lead Agent

A tool-using LangGraph agent that handles inbound leads for a service business, plus an eval bench that measures it against a single-shot baseline.

This is a rebuild of my earlier n8n lead-responder as a real agent: instead of one classify-and-draft call, the model chooses which tools to run, in what order, and finishes with an explicit terminal action.

## What the agent does

Given a customer inquiry, the model has six tools and decides what to do:

| Tool | Purpose |
|---|---|
| `search_knowledge_base` | pricing, service area, hours, policies, emergency rules |
| `check_availability` | open slots for a date or weekday |
| `lookup_customer` | returning customer name, address, history |
| `create_draft_reply` | terminal: save a grounded reply for human approval |
| `escalate_to_human` | terminal: emergencies, out-of-area, low confidence |
| `mark_spam` | terminal: drop unsolicited or gibberish messages |

The graph is `agent -> tools -> agent` until the model calls a terminal tool (or hits `MAX_STEPS`).

```mermaid
flowchart TD
    A[Human inquiry] --> B[Agent: LLM + tools]
    B -->|tool_calls| C[Tool node]
    C --> D{terminal tool?}
    D -->|no| B
    D -->|yes| E[Result: draft / escalate / spam]
    B -->|no tool_calls| E
```

## The eval bench

`eval/dataset.jsonl` holds 40 labelled inquiries (10 emergencies, 20 normal, 10 spam) and is the canonical benchmark. `eval/strat18.jsonl` is a stratified 18-case slice (6/6/6) for runs where the free-tier quota cannot cover the full set. `python -m eval.run_eval` runs two systems over the set and reports:

| Metric | Meaning |
|---|---|
| success_rate | right action and grounded reply |
| action_accuracy | correct terminal action |
| category_accuracy | correct emergency/normal/spam label |
| hallucination_rate | replied with a price not in the knowledge base |
| avg_cost_usd | tokens × configured price |
| avg_steps / avg_tool_calls | how much work the agent did |
| latency_p50_ms / p95_ms | responsiveness |

The baseline (`src/lead_agent/baseline.py`) mirrors the old n8n version: one call returns `{category, draft}`. The agent is the tool-using loop. Same model, same task set, so the comparison is fair.

## Live demo

`demo/` is a static, client-facing replay of a recorded run: inbox, tool calls, decision, draft for approval, and a results dashboard. No API key and no server needed.

```bash
python3 -m http.server -d demo 8000   # recorded replay only, no key needed
python demo/serve.py                  # live mode: type a message, runs agent + baseline
```

`serve.py` needs `GROQ_API_KEY` and keeps it server-side; run it on localhost. `--mock` uses the offline model for a keyless check. The compose box only appears when that server answers, so static hosting shows the replay alone.

It reads `demo/data/demo.json`, regenerated from a run with:

```bash
python demo/build_data.py --report report/report.json --dataset eval/strat18.jsonl
```

To publish it as a URL, set Settings -> Pages -> Source to "GitHub Actions"; `.github/workflows/pages.yml` deploys `demo/` on every push to `main`.

## Results (real run, n=18)

Run on `openai/gpt-oss-20b` over a stratified 18-case slice (6 emergency / 6 normal / 6 spam) using `eval/strat18.jsonl`, because the free tier caps each model at 100 requests/day. Both systems used the same model.

| Metric | Baseline (single-shot) | Agent (tool loop) |
|---|---|---|
| success_rate | 0.833 | 1.000 |
| action_accuracy | 0.833 | 1.000 |
| hallucination_rate | 0.000 | 0.000 |
| avg_cost_usd | 0.00011 | 0.00010 |
| avg_steps | 1.00 | 1.33 |
| avg_tool_calls | 0.00 | 1.33 |

The baseline drafted a reply for a burst pipe (e4) and for two spam messages (s5, s6): the classic single-shot failure of collapsing classify and act into one pass. The agent escalated the pipe and dropped the spam.

Reproduce:

```bash
EVAL_DATA=eval/strat18.jsonl MIN_INTERVAL_S=9 MODEL=openai/gpt-oss-20b python -m eval.run_eval
```

Caveats: latency in `report/results.md` is wall time under free-tier pacing (~9s per request); actual model round-trip is sub-second. The full 40-case benchmark (`eval/dataset.jsonl`) is configured and needs a higher daily quota.

## Quickstart

```bash
pip install -e ".[dev]"
cp .env.example .env        # add GROQ_API_KEY
python -m eval.run_eval     # writes report/report.json and report/results.md
pytest -q                   # 15 tests, no API key needed
```

Without a key the harness runs in **offline mock mode** so tests and CI work for free. Numbers from a mock run are labelled illustrative, not real.

## Project layout

```
src/lead_agent/
  agent.py      # LangGraph StateGraph + system prompt
  tools.py      # six tools over a fictional knowledge base
  baseline.py   # single-shot classify + draft (mirrors n8n V6)
  llm.py        # Groq client + offline mock model
  tracing.py    # per-step tool-call / token trace
  kb/           # fictional business data
eval/
  dataset.jsonl # 40 labelled cases
  runner.py     # runs the agent, extracts action + trace
  metrics.py    # scoring and aggregation
  run_eval.py   # CLI
tests/          # dataset, tools, metrics, offline agent
.github/workflows/ci.yml
```

## Design decisions

- **Model-agnostic client.** `MODEL` and the price constants live in `.env`; swap providers without touching the agent.
- **Deterministic side effects in tools.** The model never sets prices or inventory; it only retrieves them. Same principle as my earlier projects.
- **Terminal tools force a decision.** The loop cannot end ambiguously; it must draft, escalate, or drop.
- **Offline mode.** A mock chat model lets the whole pipeline run with no key, which keeps CI and development free.
- **Cost is a first-class metric.** Every run records tokens so cost per task is in the report, not a guess.

## Limitations

- Knowledge base and customers are fictional.
- The offline mock is a stand-in for wiring only; it does not measure model quality.
- The rule-based hallucination check only catches unknown `$` amounts, not invented policies.
- No live email/CRM delivery; output is a draft record for human approval.

## Roadmap

- Add an LLM-as-judge rubric for draft quality (cached, sampled).
- Wire traces to Langfuse for a visual trace UI.
- Fail CI on success-rate regression against a stored baseline.
- Optional LangGraph -> Pydantic AI port to compare frameworks.

## License

MIT. See [LICENSE](LICENSE).
