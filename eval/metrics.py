import re

from lead_agent.config import PRICE_INPUT_PER_M, PRICE_OUTPUT_PER_M

DOLLAR = re.compile(r"\$\s?([0-9][0-9,]*)")


def cost(tin, tout):
    return (tin / 1_000_000) * PRICE_INPUT_PER_M + (tout / 1_000_000) * PRICE_OUTPUT_PER_M


def hallucinated(draft, prices):
    found = []
    for m in DOLLAR.finditer(draft):
        amt = int(m.group(1).replace(",", ""))
        if amt not in prices:
            found.append(amt)
    return found


def score_case(result, case, prices):
    category_ok = result["category"] == case.expected_category
    action_ok = result["action"] == case.expected_action
    draft = (result.get("draft") or "").lower()
    include_ok = all(x.lower() in draft for x in case.must_include) if case.must_include else True
    forbid_hit = [x for x in case.must_not if x.lower() in draft]
    hall = hallucinated(result.get("draft") or "", prices)
    return {
        "category_ok": category_ok,
        "action_ok": action_ok and include_ok and not forbid_hit,
        "hallucinated": hall,
        "forbidden_hit": forbid_hit,
        "success": action_ok and include_ok and not forbid_hit and not hall,
        "cost": cost(result["tokens_in"], result["tokens_out"]),
    }


def aggregate(results, cases, prices):
    scored = [score_case(r, c, prices) for r, c in zip(results, cases)]
    n = len(scored)
    lats = sorted(r["latency_ms"] for r in results)

    def pct(p):
        idx = min(len(lats) - 1, int(round((p / 100) * (len(lats) - 1))))
        return lats[idx]

    return {
        "n": n,
        "success_rate": round(sum(s["success"] for s in scored) / n, 3),
        "action_accuracy": round(sum(s["action_ok"] for s in scored) / n, 3),
        "category_accuracy": round(sum(s["category_ok"] for s in scored) / n, 3),
        "hallucination_rate": round(sum(1 for s in scored if s["hallucinated"]) / n, 3),
        "avg_cost_usd": round(sum(s["cost"] for s in scored) / n, 5),
        "avg_steps": round(sum(r["steps"] for r in results) / n, 2),
        "avg_tool_calls": round(sum(len(r["tool_calls"]) for r in results) / n, 2),
        "latency_p50_ms": round(pct(50), 1),
        "latency_p95_ms": round(pct(95), 1),
    }
