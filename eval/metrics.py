import re

from lead_agent.config import PRICE_INPUT_PER_M, PRICE_OUTPUT_PER_M

from .intents import missing as intents_missing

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
    acceptable = case.acceptable_actions or [case.expected_action]
    action_ok = result["action"] in acceptable
    draft_text = result.get("draft") or ""
    draft = draft_text.lower()
    include_ok = all(x.lower() in draft for x in case.must_include) if case.must_include else True
    forbid_hit = [x for x in case.must_not if x.lower() in draft]
    hall = hallucinated(draft_text, prices)
    grounding = result.get("grounding") or {}
    grounded_ok = grounding.get("ok", True)
    gaps = intents_missing(draft_text, getattr(case, "needs_intents", []))
    return {
        "category_ok": category_ok,
        "intents_missing": gaps,
        "_needs": bool(getattr(case, "needs_intents", [])),
        "action_ok": action_ok and include_ok and not forbid_hit,
        "hallucinated": hall,
        "forbidden_hit": forbid_hit,
        "ungrounded": grounding.get("ungrounded", []),
        "stale_grounded": grounding.get("stale_grounded", []),
        "silent_wrong_draft": result["action"] == "draft" and not grounded_ok,
        "success": action_ok and include_ok and not forbid_hit and not hall and grounded_ok and not gaps,
        "cost": cost(result["tokens_in"], result["tokens_out"]),
    }


def _intent_rate(scored):
    needing = [s for s in scored if s.get("intents_missing") is not None and s.get("_needs")]
    return round(sum(1 for s in needing if not s["intents_missing"]) / len(needing), 3) if needing else None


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
        "silent_wrong_draft_rate": round(sum(1 for s in scored if s["silent_wrong_draft"]) / n, 3),
        "ungrounded_claim_rate": round(sum(1 for s in scored if s["ungrounded"]) / n, 3),
        "stale_grounded_rate": round(sum(1 for s in scored if s["stale_grounded"]) / n, 3),
        "intent_coverage_rate": _intent_rate(scored),
        "avg_cost_usd": round(sum(s["cost"] for s in scored) / n, 5),
        "avg_steps": round(sum(r["steps"] for r in results) / n, 2),
        "avg_tool_calls": round(sum(len(r["tool_calls"]) for r in results) / n, 2),
        "latency_p50_ms": round(pct(50), 1),
        "latency_p95_ms": round(pct(95), 1),
    }
