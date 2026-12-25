"""Replay saved drafts through the gate. Zero tokens: the evidence is already in the report."""

import json
import sys
from pathlib import Path

from lead_agent import evidence
from lead_agent.gate import review


def replay(result, message):
    evidence.reset()
    evidence.set_message(message)
    for step in result.get("trace") or []:
        if step.get("type") == "tool_call":
            evidence.record_call(step.get("name"), step.get("args"))
        elif step.get("type") == "tool_result":
            evidence.record_result(step.get("name"), step.get("result"))
    return review(result.get("draft") or "")


def load_messages(dataset):
    return {json.loads(line)["id"]: json.loads(line)["message"] for line in Path(dataset).read_text().splitlines() if line.strip()}


def main(path, dataset="eval/bench40.jsonl"):
    report = json.loads(Path(path).read_text())
    messages = load_messages(dataset)
    blocked = passed = 0
    for result in report["results"]["agent"]:
        if not result.get("draft"):
            continue
        ok, problems = replay(result, messages.get(result["id"], ""))
        if ok:
            passed += 1
            print(f"{result['id']:>3}  saved      {result['draft'][:60]}")
        else:
            blocked += 1
            print(f"{result['id']:>3}  BLOCKED    {'; '.join(problems)}")
    print(f"\nblocked {blocked}, saved {passed}")


if __name__ == "__main__":
    main(
        sys.argv[1] if len(sys.argv) > 1 else "report_faults/report.json",
        sys.argv[2] if len(sys.argv) > 2 else "eval/bench40.jsonl",
    )
