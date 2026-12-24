import argparse
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

from eval.metrics import aggregate
from eval.runner import run_agent
from lead_agent.baseline import run_baseline
from lead_agent.config import has_api_key
from lead_agent.schemas import EvalCase
from lead_agent.tools import all_prices

DATA = Path(os.getenv("EVAL_DATA", str(ROOT / "eval" / "dataset.jsonl")))
OUT = Path(os.getenv("EVAL_OUT", str(ROOT / "report")))
KEYS = [
    "success_rate", "action_accuracy", "category_accuracy", "hallucination_rate",
    "silent_wrong_draft_rate", "ungrounded_claim_rate", "stale_grounded_rate",
    "avg_cost_usd", "avg_steps", "avg_tool_calls", "latency_p50_ms", "latency_p95_ms",
]


def load_cases(limit=None):
    cases = []
    for line in DATA.read_text().splitlines():
        line = line.strip()
        if line:
            cases.append(EvalCase(**json.loads(line)))
    return cases[:limit] if limit else cases


def run_system(system, cases, mock, concurrency=6):
    graph = None
    if system == "agent":
        from lead_agent.agent import build_graph
        graph = build_graph(mock=mock)

    def work(c):
        try:
            r = run_agent(c.message, graph=graph, mock=mock, faults=c.faults) if system == "agent" else run_baseline(c.message, mock=mock)
        except Exception as err:
            r = {"category": "error", "action": "error", "draft": "", "tool_calls": [], "steps": 0,
                 "tokens_in": 0, "tokens_out": 0, "latency_ms": 0.0, "trace": [{"type": "error", "error": str(err)[:300]}],
                 "grounding": {"claims": [], "ungrounded": [], "stale_grounded": [], "ok": False}, "faults": c.faults}
        r["id"] = c.id
        r["system"] = system
        print(f"  {system} {c.id} -> {r['action']}", flush=True)
        return r

    with ThreadPoolExecutor(max_workers=concurrency) as ex:
        return list(ex.map(work, cases))


def write_md(metrics, mock):
    lines = ["# Eval Results", ""]
    if mock:
        lines += ["> Offline mock run - illustrative only, NOT real model output.", ""]
    lines.append("| Metric | " + " | ".join(metrics.keys()) + " |")
    lines.append("|---|" + "---|" * len(metrics))
    for k in KEYS:
        lines.append(f"| {k} | " + " | ".join(str(metrics[s][k]) for s in metrics) + " |")
    (OUT / "results.md").write_text("\n".join(lines) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--system", choices=["agent", "baseline", "both"], default="both")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--concurrency", type=int, default=6)
    ap.add_argument("--offline", action="store_true")
    ap.add_argument("--ids", default=None, help="comma-separated case ids to run")
    args = ap.parse_args()

    mock = args.offline or not has_api_key()
    if mock:
        print("WARNING: offline mock mode - numbers are NOT real.")
    cases = load_cases(args.limit)
    if args.ids:
        wanted = {x.strip() for x in args.ids.split(",") if x.strip()}
        cases = [c for c in cases if c.id in wanted]
    prices = all_prices()
    systems = ["baseline", "agent"] if args.system == "both" else [args.system]

    metrics, all_results = {}, {}
    for s in systems:
        all_results[s] = run_system(s, cases, mock, concurrency=args.concurrency)
        metrics[s] = aggregate(all_results[s], cases, prices)
        print(s, json.dumps(metrics[s]), flush=True)

    OUT.mkdir(exist_ok=True)
    (OUT / "report.json").write_text(json.dumps({"metrics": metrics, "results": all_results}, indent=2))
    write_md(metrics, mock)
    print("wrote", OUT / "report.json", "and", OUT / "results.md")


if __name__ == "__main__":
    main()
