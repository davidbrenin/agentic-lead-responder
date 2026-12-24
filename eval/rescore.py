"""Re-score a saved report without spending model tokens.

Checker bugs are common and re-running a paid model to test them is wasteful.
The stored traces hold the drafts and tool payloads, so scoring can be redone
offline.
"""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

from eval.grounding import check  # noqa: E402
from eval.metrics import aggregate, score_case  # noqa: E402
from lead_agent.schemas import EvalCase  # noqa: E402
from lead_agent.tools import all_prices  # noqa: E402


def main():
    report_path = Path(sys.argv[1] if len(sys.argv) > 1 else ROOT / "report" / "report.json")
    data_path = Path(sys.argv[2] if len(sys.argv) > 2 else ROOT / "eval" / "bench40.jsonl")
    report = json.loads(report_path.read_text())
    cases = {c.id: c for c in (
        EvalCase(**json.loads(line)) for line in data_path.read_text().splitlines() if line.strip()
    )}
    prices = all_prices()

    for system, results in report["results"].items():
        live = [r for r in results if r["action"] != "error"]
        skipped = len(results) - len(live)
        for r in live:
            r["grounding"] = check(r.get("draft", ""), r.get("trace", []), cases[r["id"]].message)
        metrics = aggregate(live, [cases[r["id"]] for r in live], prices) if live else {}
        print(f"{system}: scored {len(live)}, skipped {skipped} errors")
        print(json.dumps(metrics, indent=2))
        for r in live:
            s = score_case(r, cases[r["id"]], prices)
            if not s["success"]:
                print(f"  FAIL {r['id']}: ungrounded={s['ungrounded']} stale={s['stale_grounded']} action={r['action']}")


if __name__ == "__main__":
    main()
