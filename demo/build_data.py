"""Bundle the recorded eval run into a single JSON the demo UI can load.

Usage:
    python demo/build_data.py --report report/report.json --dataset eval/strat18.jsonl
"""

import argparse
import json
import sys
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from eval.grounding import check as grounding_check  # noqa: E402
from eval.grounding import extract  # noqa: E402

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


def say(token: str) -> str:
    """Turn an evidence token into something a reader recognises."""
    kind, _, rest = token.partition(":")
    if kind == "money":
        return f"${rest}"
    if kind == "time":
        hour, _, minute = rest.partition(":")
        hour = int(hour)
        suffix = "am" if hour < 12 else "pm"
        display = hour if 0 < hour <= 12 else (hour - 12 if hour > 12 else 12)
        return f"{display}{':' + minute if minute and minute != '00' else ''}{suffix}"
    if kind == "phone":
        return f"{rest[:3]}-{rest[3:6]}-{rest[6:]}" if len(rest) == 10 else rest
    if kind == "email":
        return rest
    if kind == "day":
        return rest.capitalize()
    return token


def order(tokens) -> list:
    """Sort evidence tokens by meaning: 9am before 11am, $99 before $189."""
    def key(token):
        kind, _, rest = token.partition(":")
        if kind == "time":
            return (0, float(rest), "")
        if kind == "money":
            return (1, float(rest), "")
        if kind == "day":
            return (2, 0.0, rest)
        return (3, 0.0, rest)
    return sorted(tokens, key=key)


def coverage(cases: list) -> dict:
    """What the percentages hide: the baseline dodges data questions, so it cannot be wrong."""
    data_cases = [c for c in cases if c["expected_action"] == "draft"]
    report = {"draft_cases": len(data_cases), "systems": {}}
    for system in ("baseline", "agent"):
        answered = invented = claims = 0
        for case in data_cases:
            entry = case.get(system) or {}
            draft = entry.get("draft") or ""
            found = extract(draft)
            claims += len(found)
            answered += 1 if found else 0
            invented += len(grounding_check(draft, entry.get("trace", []), case["message"])["ungrounded"])
        report["systems"][system] = {"answered": answered, "claims": claims, "invented": invented}
    clean_invented = []
    for case in cases:
        entry = case.get("baseline") or {}
        bad = grounding_check(entry.get("draft") or "", [], case["message"])["ungrounded"]
        if bad:
            clean_invented.append({"id": case["id"], "claims": bad})
    report["baseline_invented_on_clean_inputs"] = clean_invented
    report["clean_inputs"] = len(cases)
    missed = [c["id"] for c in cases if not (c.get("baseline") or {}).get("correct", True)]
    report["routing_gap"] = {"count": len(missed), "cases": missed}
    return report


def fault_cases(report_path: Path, dataset_path: Path) -> dict:
    report = json.loads(report_path.read_text())
    cases = load_cases(dataset_path)
    entries, skipped = [], 0
    for result in report["results"].get("agent", []):
        if result["action"] == "error":
            skipped += 1
            continue
        case = cases.get(result["id"], {})
        faults = case.get("faults", {})
        grounded = grounding_check(result.get("draft", ""), result.get("trace", []), case.get("message", ""))
        if grounded["stale_grounded"]:
            verdict, detail = "stale", f"{', '.join(say(t) for t in order(grounded['stale_grounded']))} only exists in stale data"
        elif grounded["ungrounded"]:
            verdict, detail = "invented", f"{', '.join(say(t) for t in order(grounded['ungrounded']))} was never returned by a tool"
        else:
            verdict, detail = "clean", "every claim traces to fresh data"
        entries.append({
            "id": result["id"],
            "message": case.get("message", ""),
            "fault": ", ".join(f"{tool}={mode}" for tool, mode in faults.items()),
            "action": result["action"],
            "draft": result.get("draft", ""),
            "verdict": verdict,
            "detail": detail,
        })
    entries.sort(key=lambda e: e["id"])
    return {
        "meta": {
            "n": len(entries),
            "skipped": skipped,
            "model": report_path.parent.name,
            "dataset": dataset_path.name,
            "note": "Fault cases only. Skipped means the free-tier daily request cap was hit.",
        },
        "summary": {
            "clean": sum(1 for e in entries if e["verdict"] == "clean"),
            "stale": sum(1 for e in entries if e["verdict"] == "stale"),
            "invented": sum(1 for e in entries if e["verdict"] == "invented"),
            "wrong_actions": sum(1 for e in entries if e["action"] in ("error",)),
        },
        "cases": entries,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--report", default=str(ROOT / "report" / "report.json"))
    parser.add_argument("--dataset", default=str(ROOT / "eval" / "strat18.jsonl"))
    parser.add_argument("--out", default=str(ROOT / "demo" / "data" / "demo.json"))
    parser.add_argument("--model", default="openai/gpt-oss-20b")
    parser.add_argument("--recorded", default=date.today().isoformat())
    parser.add_argument("--faults-report", default=None)
    parser.add_argument("--faults-dataset", default=str(ROOT / "eval" / "bench40.jsonl"))
    parser.add_argument("--faults-only", action="store_true", help="attach faults to the existing bundle")
    args = parser.parse_args()

    if args.faults_only:
        out = Path(args.out)
        payload = json.loads(out.read_text())
        payload["faults"] = fault_cases(Path(args.faults_report), Path(args.faults_dataset))
        payload["faults"]["meta"]["model"] = args.model
        payload["coverage"] = coverage(payload["cases"])
        out.write_text(json.dumps(payload, indent=1))
        print(f"attached faults to {out} ({payload['faults']['meta']['n']} cases)")
        return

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

    if args.faults_report:
        payload["faults"] = fault_cases(Path(args.faults_report), Path(args.faults_dataset))

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=1))
    print(f"wrote {out} ({len(ordered)} cases)")


if __name__ == "__main__":
    main()
