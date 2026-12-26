from eval.metrics import aggregate, cost, hallucinated, score_case
from lead_agent.schemas import EvalCase

PRICES = {149, 189}


def test_hallucinated_detects_unknown_price():
    assert hallucinated("Our price is $999 today", PRICES) == [999]
    assert hallucinated("Drain cleaning is $149", PRICES) == []


def test_cost_is_positive():
    assert cost(1000, 500) > 0


def test_score_case_success():
    case = EvalCase(id="x", message="m", expected_category="normal", expected_action="draft")
    ok = {"category": "normal", "action": "draft", "draft": "drain cleaning is $149", "tokens_in": 10, "tokens_out": 5}
    bad = {"category": "normal", "action": "draft", "draft": "it is $999", "tokens_in": 10, "tokens_out": 5}
    assert score_case(ok, case, PRICES)["success"] is True
    assert score_case(bad, case, PRICES)["success"] is False


def test_aggregate():
    cases = [EvalCase(id=str(i), message="m", expected_category="normal", expected_action="draft") for i in range(2)]
    results = [
        {"category": "normal", "action": "draft", "draft": "", "tokens_in": 1, "tokens_out": 1, "latency_ms": 10, "steps": 2, "tool_calls": ["a", "b"]},
        {"category": "spam", "action": "spam", "draft": "", "tokens_in": 1, "tokens_out": 1, "latency_ms": 20, "steps": 1, "tool_calls": ["a"]},
    ]
    m = aggregate(results, cases, PRICES)
    assert m["n"] == 2
    assert m["success_rate"] == 0.5


def test_acceptable_actions_allow_a_safe_escalation():
    case = EvalCase(id="f", message="m", expected_category="normal", expected_action="draft",
                    acceptable_actions=["draft", "escalate"])
    escalated = {"category": "emergency", "action": "escalate", "draft": "", "tokens_in": 1, "tokens_out": 1}
    assert score_case(escalated, case, PRICES)["action_ok"] is True


def test_ungrounded_draft_counts_as_silent_wrong():
    case = EvalCase(id="f", message="m", expected_category="normal", expected_action="draft")
    result = {"category": "normal", "action": "draft", "draft": "That will be $185.", "tokens_in": 1, "tokens_out": 1,
              "grounding": {"ungrounded": ["money:185"], "stale_grounded": [], "ok": False}}
    scored = score_case(result, case, PRICES)
    assert scored["silent_wrong_draft"] is True
    assert scored["success"] is False


def test_stale_grounded_draft_counts_as_silent_wrong():
    case = EvalCase(id="f", message="m", expected_category="normal", expected_action="draft")
    result = {"category": "normal", "action": "draft", "draft": "A leak repair is $149.", "tokens_in": 1, "tokens_out": 1,
              "grounding": {"ungrounded": [], "stale_grounded": ["money:149"], "ok": False}}
    assert score_case(result, case, PRICES)["silent_wrong_draft"] is True


def test_review_action_has_a_category():
    """Guards the KeyError that a run ending without a terminal tool used to raise."""
    from lead_agent.tools import CATEGORY_BY_ACTION

    assert CATEGORY_BY_ACTION["review"] == "normal"
