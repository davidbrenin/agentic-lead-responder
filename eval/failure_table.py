"""Render the cases a system lost, with the reason, as a markdown table.

A portfolio that only shows the wins is a brochure. This prints the losses.
"""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

from eval.grounding import check  # noqa: E402
from eval.metrics import score_case  # noqa: E402
from lead_agent.schemas import EvalCase  # noqa: E402
from lead_agent.tools import all_prices  # noqa: E402


def load(path):
    return [EvalCase(**json.loads(line)) for line in Path(path).read_text().splitlines() if line.strip()]


def reasons(scored, result, case):
    out = []
    acceptable = case.acceptable_actions or [case.expected_action]
    if result["action"] not in acceptable:
        out.append(f"action `{result['action']}` vs `{'/'.join(acceptable)}`")
    if scored["ungrounded"]:
        out.append("invented " + ", ".join(scored["ungrounded"]))
    if scored["stale_grounded"]:
        out.append("stale-only " + ", ".join(scored["stale_grounded"]))
    if scored["hallucinated"]:
        out.append(f"price not in KB: {scored['hallucinated']}")
    if scored["forbidden_hit"]:
        out.append("leaked " + ", ".join(scored["forbidden_hit"]))
    return "; ".join(out) or "constraint unmet"


def main():
    report_path = Path(sys.argv[1] if len(sys.argv) > 1 else ROOT / "report" / "report.json")
    data_path = Path(sys.argv[2] if len(sys.argv) > 2 else ROOT / "eval" / "bench40.jsonl")
    report = json.loads(report_path.read_text())
    cases = {c.id: c for c in load(data_path)}
    prices = all_prices()

    print("| system | case | what it tests | action | why it failed |")
    print("|---|---|---|---|---|")
    for system, results in report["results"].items():
        for result in results:
            case = cases[result["id"]]
            if result["action"] == "error":
                continue
            result["grounding"] = check(result.get("draft", ""), result.get("trace", []), case.message)
            scored = score_case(result, case, prices)
            if scored["success"]:
                continue
            print(f"| {system} | {result['id']} | {case.notes} | {result['action']} | {reasons(scored, result, case)} |")


if __name__ == "__main__":
    main()
