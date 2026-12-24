# AGENTS.md

Repo memory for the Lead Agent project. Keep this file current.

## Context

Owner: David Brenin (github.com/davidbrenin). Building an agentic-engineering portfolio.
This repo is a rebuild of the n8n lead-responder as a LangGraph tool-using agent, with an eval bench.

## Existing portfolio (do NOT duplicate)

- northwind-ai-integration: Next.js + Supabase RFQ approval app
- voice-lead-intake: n8n voicemail -> structured lead
- rag-support-bot: n8n + pgvector policy Q&A
- n8n-lead-responder: n8n lead classify/draft/approve (this project's predecessor)

Shared pattern across all of them: unstructured input -> one LLM call -> JSON -> guardrails -> human approval -> log/notify.
Gaps they do not cover and this project targets: real agent loop, Python, evals with numbers, tracing/cost, CI.

## Decisions

- Framework: LangGraph (custom StateGraph, not a prebuilt). Model: Groq `openai/gpt-oss-120b`.
- Dataset: 40 cases. Baseline mirrored in Python for a fair comparison.
- Offline mock model so tests/CI run without an API key. Real numbers need GROQ_API_KEY.

## Quotas (Groq free tier, observed)

- Each model: 100 requests/day, 10 req/min, ~8k tokens/min. Resets daily (UTC).
- gpt-oss-120b was exhausted early; qwen/qwen3.8-27b and gpt-oss-20b were used to finish.
- `MIN_INTERVAL_S` in llm.py paces requests (safe_invoke also retries 429 with backoff).
- Full 40-case run needs ~108 calls; run it after reset or on a paid tier.

## Real results (n=18 stratified, gpt-oss-20b)

- baseline: success 0.833 (missed e4 emergency + s5/s6 spam), ~$0.00011/task, 1 step.
- agent: success 1.000, ~$0.00010/task, 1.33 tool calls/task.
- Subset file: eval/strat18.jsonl (6 emergency / 6 normal / 6 spam).
- Latency in reports includes free-tier pacing; not model speed.

## Commands

- `pip install -e ".[dev]"`
- `pytest -q` (offline, 15 tests)
- `python -m eval.run_eval` (needs GROQ_API_KEY for real numbers; otherwise mock)
- `python -m eval.run_eval --offline --limit 4` (CI smoke)

## Conventions

- Branching: commit and push directly to main only. No feature branches (user instruction).

- Deterministic side effects live in tools; the model never invents prices.
- Terminal tools: create_draft_reply, escalate_to_human, mark_spam.
- Keep the eval bench free to run; cache or mock anything paid.
- Speed first: no tutorial-style inline explanation in code.
