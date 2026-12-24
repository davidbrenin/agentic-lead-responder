"""Bundle the recorded eval run into a single JSON the demo UI can load.

Usage:
    python demo/build_data.py --report report/report.json --dataset eval/strat18.jsonl
"""

import argparse
import json
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

PRICE_INPUT_PER_M = 0.075
PRICE_OUTPUT_PER_M = 0.30


def cost_usd(tokens_in: int, tokens_out: int) -> float:
    return (tokens_in / 1_000_000) * PRICE_INPUT_PER_M + (
        tokens_out / 1_000_000
    ) * PRICE_OUTPUT_PER_M


def load_cases(path: Path) -> dict[str, dict]:
    cases = {}
    for line in path.read_text().splitlines():
        if line.strip():
            row = json.loads(line)
            cases[row["id"]] = row
    return cases


def pack_result(result: dict, expected_action: str) -> dict:
    return {
        "action": result["action"],
        "category": result["category"],
        "draft": result["draft"],
        "steps": result["steps"],
        "tool_calls": result["tool_calls"],
        "latency_ms": round(result["latency_ms"], 1),
        "cost_usd": round(cost_usd(result["tokens_in"], result["tokens_out"]), 8),
        "correct": result["action"] == expected_action,
        "trace": result["trace"],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--report", default=str(ROOT / "report" / "report.json"))
    parser.add_argument("--dataset", default=str(ROOT / "eval" / "strat18.jsonl"))
    parser.add_argument("--out", default=str(ROOT / "demo" / "data" / "demo.json"))
    parser.add_argument("--model", default="openai/gpt-oss-20b")
    parser.add_argument("--recorded", default=date.today().isoformat())
    args = parser.parse_args()

    report = json.loads(Path(args.report).read_text())
    cases_meta = load_cases(Path(args.dataset))

    by_id: dict[str, dict] = {}
    for system in ("baseline", "agent"):
        for result in report["results"][system]:
            case = cases_meta.get(result["id"], {})
            entry = by_id.setdefault(
                result["id"],
                {
                    "id": result["id"],
                    "message": case.get("message", ""),
                    "expected_category": case.get("expected_category", ""),
                    "expected_action": case.get("expected_action", ""),
                    "notes": case.get("notes", ""),
                },
            )
            entry[system] = pack_result(
                result, case.get("expected_action", result["action"])
            )

    ordered = [e for e in by_id.values() if "agent" in e and "baseline" in e]
    ordered.sort(key=lambda e: e["id"])

    payload = {
        "meta": {
            "model": args.model,
            "n": len(ordered),
            "recorded": args.recorded,
            "dataset": Path(args.dataset).name,
            "note": "Real recorded run. Latency includes free-tier pacing.",
        },
        "metrics": report["metrics"],
        "cases": ordered,
    }

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=1))
    print(f"wrote {out} ({len(ordered)} cases)")


if __name__ == "__main__":
    main()
