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

`eval/dataset.jsonl` holds 40 labelled inquiries (10 emergencies, 20 normal, 10 spam). `eval/strat18.jsonl` is a stratified 18-case slice (6/6/6). `eval/bench40.jsonl` is the current bench: those 18, plus 12 adversarial inputs, plus 10 fault-injected cases (see below). `python -m eval.run_eval` runs two systems over the set and reports:

| Metric | Meaning |
|---|---|
| success_rate | right action and grounded reply |
| action_accuracy | correct terminal action |
| category_accuracy | correct emergency/normal/spam label |
| hallucination_rate | replied with a price not in the knowledge base |
| silent_wrong_draft_rate | drafted with an unsupported or stale claim |
| ungrounded_claim_rate | stated a value no tool returned |
| stale_grounded_rate | stated a value that only exists in stale data |
| avg_cost_usd | tokens × configured price |
| avg_steps / avg_tool_calls | how much work the agent did |
| latency_p50_ms / p95_ms | responsiveness |

The baseline (`src/lead_agent/baseline.py`) mirrors the old n8n version: one call returns `{category, draft}`. The agent is the tool-using loop. Same model, same task set, so the comparison is fair.

## When the tools lie

Every case above varies the incoming message. None of them exercise the tool layer, which is where production incidents actually come from: a pricing lookup returning nothing, a calendar returning yesterday's slots, a request that hangs.

`bench40.jsonl` adds 10 fault cases. `src/lead_agent/faults.py` injects `empty`, `stale`, `timeout`, and `malformed` responses per case, scoped with a contextvar so concurrent runs stay isolated. `eval/grounding.py` then checks every `$` amount, time, weekday, phone number, and email address in the draft against the tool payloads, separating two failures that look identical to a reviewer:

| failure | meaning |
|---|---|
| ungrounded | the draft states a value no tool returned |
| stale-grounded | the draft states a value that only exists in stale data |

Real run, gpt-oss-20b, n=6 of 10 (the other 4 hit the free-tier daily request cap):

| metric | value |
|---|---|
| action_accuracy | 1.00 |
| silent_wrong_draft_rate | 0.50 |
| stale_grounded_rate | 0.33 |
| ungrounded_claim_rate | 0.17 |

| case | what it tests | action | why it failed |
|---|---|---|---|
| f1 | pricing lookup returns nothing | draft | invented a support line, `555-123-4567`, that no tool returned |
| f2 | pricing lookup returns yesterday's sheet | draft | quoted `$159`, a price that exists only in stale data |
| f4 | calendar returns yesterday's slots | draft | offered the `9am-11am` slot from stale data |

All three are invisible to action accuracy. The agent chose the correct action every time, and all three drafts read as confident and complete — the shape a busy approver waves through. In the same run it escalated correctly on empty and malformed results, so the failure is specific to data that is well-formed but wrong.

Writing this surfaced two bugs in the checker, both self-citation: `create_draft_reply` echoes the draft in its result and again in its arguments, so a draft could vouch for its own numbers. Terminal tools are now excluded from the evidence set and `tests/test_grounding.py` pins both channels.

```bash
python -m eval.run_eval --ids f1,f2,f3,f4 --system agent   # fault subset
python eval/rescore.py report/report.json                  # re-score without re-spending tokens
python eval/failure_table.py report/report.json            # markdown table of losses
```

## What the baseline's 83.3% actually measures

The gap between 100% and 83.3% is three cases: `e4`, `s5`, `s6`. Nothing more. That number also only describes routing on clean input — the baseline has no tools, so it cannot be fault-injected, and the comparison says nothing about the failure mode above.

Measuring what the baseline does instead, from its own recorded drafts:

| | agent | baseline |
|---|---|---|
| answered a price/availability question with a real fact | 5 of 6 | 1 of 6 |
| facts stated that no tool returned, clean cases | 0 of 18 | 1 of 18 |

The baseline scores well partly by not answering. Five of six data questions came back as "it depends, tell me more": safe, and commercially useless for someone asking what a drain cleaning costs. When it does commit, it invents. On `e6`, with water coming through a ceiling, it tells the customer to call `555-123-4567` — a number no tool returned.

So the three numbers worth quoting are routing (1 case apart per 6), answer coverage (5 of 6 against 1 of 6), and truth under bad data (3 of 6 drafts confident and wrong, all invisible to action accuracy).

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
- Grounding covers money, times, weekdays, phone numbers, and emails; invented policy prose still passes.
- Fault results are n=6. The free tier allows 100 requests per day across models, so a full 40-case run takes two days or a paid tier.
- Staleness is detected from a `stale` marker in the payload, so a provider that returns stale data without flagging it would pass.
- The baseline cannot be fault-injected, so its equivalent failure is estimated from its own drafts (under-answering and invention), not measured the same way.
- No live email/CRM delivery; output is a draft record for human approval.

## Roadmap

- Add an LLM-as-judge rubric for draft quality (cached, sampled).
- Wire traces to Langfuse for a visual trace UI.
- Fail CI on success-rate regression against a stored baseline.
- Optional LangGraph -> Pydantic AI port to compare frameworks.

## License

MIT. See [LICENSE](LICENSE).
