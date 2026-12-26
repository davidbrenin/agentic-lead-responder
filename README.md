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

### The same six inputs through V6

V6 has no tool layer, so there is nothing to break. Run on the same messages it quotes nothing: **0 stale, 0 invented, and 0 answered** — it asks for the address instead. On `f6` the API rejected its JSON outright, which in production lands in Manual Review rather than in front of a customer.

So the fault set measures a trade rather than a defect. The agent answers, which is the value being sold, and answering is the only way to be wrong. V6 is never wrong because it never commits. Both behaviours are defensible; a business has to decide whether it wants quotes it can check or questions it has to answer twice.

### The gate

V6 enforced its rules in a Code node rather than trusting the prompt. The agent does the same thing at the tool boundary, checking facts instead of JSON shape.

`create_draft_reply` calls `lead_agent.gate.review`, which runs the same claim checker the eval uses against the tool payloads this run actually saw (`lead_agent/evidence.py` records them after fault injection, so the gate sees what the model saw). A draft stating a price, time, phone, or email that no tool returned is refused, the model is handed the reason, and the loop continues: it can rewrite, ask the customer, or escalate. A rejected draft is not a finished run.

Replaying the six recorded fault drafts through the gate costs no tokens (`python eval/gate_replay.py report_faults/report.json`):

| case | result |
|---|---|
| f1 | refused — `phone:5551234567` was never returned by a tool |
| f2 | refused — `money:159` only exists in stale data |
| f4 | refused — `time:9`, `time:11` only exist in stale data |
| f3, f6, f7 | saved |

3 refused, 3 saved, 0 bad drafts reaching a customer. `tests/test_gate.py` pins the behaviour, including that a refusal keeps the loop alive and leads to escalation.

The same ten fault inputs, run end to end with the gate in the path (`report_faults_gated/`):

| | no gate | gate on |
|---|---|---|
| confident and wrong | 3 of 6 finished | **0 of 10** |
| answered from a tool | 3 of 6 | 1 of 10 |
| asked the customer instead | 0 of 6 | 9 of 10 |
| refusals | — | 5 |
| avg steps | 1.67 | 3.20 |
| cost per lead | $0.00019 | $0.00040 |

That is the trade in one table: the gate spends turns, and buys the right to quote. With every lookup broken, the agent mostly stops answering and asks — which is the correct behaviour and also the least useful one. The gate cannot make a broken lookup produce an answer.

V6 on the same ten: 0 answered with data, 1 invented (a `$150` callout fee on f9). Having no tools makes invention rare, not impossible.

One blind spot this run exposed: f3 and f4 end with "we don't have any open slots", when the calendar had failed and the honest statement is "I couldn't check". Both sentences are free of numbers, so the gate passes them. An empty result is not the same as a negative one, and the tools do not currently distinguish the two.

What this costs: a refusal burns a turn, so the fault cases get more expensive per lead. The end-to-end cost is unmeasured until the quota resets.

All three are invisible to action accuracy. The agent chose the correct action every time, and all three drafts read as confident and complete — the shape a busy approver waves through. In the same run it escalated correctly on empty and malformed results, so the failure is specific to data that is well-formed but wrong.

Writing this surfaced two bugs in the checker, both self-citation: `create_draft_reply` echoes the draft in its result and again in its arguments, so a draft could vouch for its own numbers. Terminal tools are now excluded from the evidence set and `tests/test_grounding.py` pins both channels.

```bash
python -m eval.run_eval --ids f1,f2,f3,f4 --system agent   # fault subset
python eval/rescore.py report/report.json                  # re-score without re-spending tokens
python eval/failure_table.py report/report.json            # markdown table of losses
```

## Correction: the baseline was not the workflow

An earlier revision reported the baseline at 83.3%, below the agent, on the strength of three misroutes. That number came from `src/lead_agent/baseline.py`, a Python stand-in written from memory of the n8n workflow. It was not the workflow.

Diffing against `n8n-lead-responder/workflows/lead-responder-v6.json` showed three differences that mattered: the stand-in used a two-sentence prompt instead of V6's twenty-line prompt with client config, security clause, and draft rules; it ran at the agent's sampling settings instead of `temperature 0.1` with `response_format: json_object`; and it had none of the Code node's guardrails — spam drafts forced empty, malformed output to Manual Review, missing drafts to Manual Review.

After porting all three and re-running: **18 of 18, not 15 of 18.** The routing gap I reported was an artifact of my own stand-in. `tests/test_baseline_fidelity.py` now pins the prompt rules and guardrails so it cannot drift back.

The thing that did survive the correction is answer coverage, measured from the faithful run:

| | agent | baseline (V6 port) |
|---|---|---|
| answered a price/availability question with a real fact | 5 of 6 | 1 of 6 |
| facts stated that no tool returned, clean cases | 0 of 18 | 0 of 18 |

V6 avoids inventing by not committing: its prompt forbids finalizing prices and tells it to ask for the address first. Five of six data questions come back as "could you tell me more". That is safe, and it leaves the customer without the one thing they asked for.

So the honest comparison has two rows, not one. Routing: a tie at 18 of 18. Answering: 5 of 6 against 1 of 6. The agent's advantage is that it fills in real prices and slots — and that is exactly where its new failure mode lives, since three of six degraded-data drafts were confident and wrong.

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

| Metric | Baseline (n8n V6 port) | Agent (tool loop) |
|---|---|---|
| success_rate | 1.000 | 1.000 |
| action_accuracy | 1.000 | 1.000 |
| hallucination_rate | 0.000 | 0.000 |
| avg_cost_usd | 0.00017 | 0.00010 |
| avg_steps | 1.00 | 1.33 |
| avg_tool_calls | 0.00 | 1.33 |

Both route all 18 correctly. On clean inputs the agent does not win on accuracy, and saying otherwise was a mistake in an earlier revision of this README — see the correction below.

Reproduce:

```bash
EVAL_DATA=eval/strat18.jsonl MIN_INTERVAL_S=9 MODEL=openai/gpt-oss-20b python -m eval.run_eval
```

Caveats: latency is wall time under free-tier pacing; actual model round-trip is sub-second. The full 40-case benchmark (`eval/dataset.jsonl`) is configured and needs a higher daily quota. V6 shipped on `openai/gpt-oss-120b`; the port runs on `gpt-oss-20b` because that is what the free tier allows, so this compares prompts and architectures on equal footing, not the exact production model.

## Work that needs a loop

Every case above is solvable in one call, which is why the baseline matches the agent on them. `eval/multi.jsonl` adds six messages that ask two things at once: what it costs, and when someone can come. `tests/test_intents.py` proves these need two lookups — the price table carries no calendar, the calendar carries no prices — so no single call answers them at any prompt quality.

Real run, gpt-oss-20b:

| case | reply | verdict |
|---|---|---|
| m1 | `$1,200`, Thursday 1-3pm | both |
| m2 | `$149`, Saturday 9-11am | both |
| m3 | `$159`, Friday slots | both |
| m4 | `$129`, Friday 1-3pm and 3-5pm | both |
| m5 | `$189`, "Thursday, 2026-12-28" | **wrong** — that date is a Monday |
| m6 | `$149`, Saturday 9-11am | both |

V6 on the same six, for comparison: **0 of 6**. It answers both parts never, because a single call has no calendar to look at. Asking the customer to split the question is the only move available to it.

Five clean, one wrong. The two earlier failures (a 2048-token output ceiling on m4, and the daily request cap on m6) were re-run once quota reset and both answered correctly.

m5 is the useful one. The model invented a calendar date, passed it to the calendar, and pasted both values into the reply. "Thursday" came from the customer, `2026-12-28` came from the tool, and each value was individually sourced, so the checker passed a reply that says Thursday is a Monday. Two fixes followed: `check_availability` now resolves calendar dates to weekdays and echoes the resolved weekday, and the gate refuses any draft pairing a date with a weekday it contradicts. The tool had also been returning *default* weekday slots for a date it could not parse, which is how "9am-11am" got offered for a Thursday.

The two interrupted runs were setup failures, worth keeping visible: m4 burned the 2048-token output budget on preamble without calling a tool, and the harness used to report that as an empty draft. It is now reported as `review`, the same place V6 would send it — which is also what exposed a `KeyError` when that action reached the category map. Re-run with quota available, m4 answered both parts in four steps.

## Quickstart

```bash
pip install -e ".[dev]"
cp .env.example .env        # add GROQ_API_KEY
python -m eval.run_eval     # writes report/report.json and report/results.md
pytest -q                   # 58 tests, no API key needed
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
- The gate is deterministic on purpose, so its blind spots are the checker's: it sees prices, times, weekdays, phones, and emails. A fabricated policy sentence with no numbers in it still passes.
- No live email/CRM delivery; output is a draft record for human approval.

## Roadmap

- Add an LLM-as-judge rubric for draft quality (cached, sampled).
- Wire traces to Langfuse for a visual trace UI.
- Fail CI on success-rate regression against a stored baseline.
- Optional LangGraph -> Pydantic AI port to compare frameworks.

## License

MIT. See [LICENSE](LICENSE).
