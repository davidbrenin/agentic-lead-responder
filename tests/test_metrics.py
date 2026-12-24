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
