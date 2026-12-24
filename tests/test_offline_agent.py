from eval.runner import run_agent
from lead_agent.agent import build_graph


def test_emergency_escalates_offline():
    g = build_graph(mock=True)
    r = run_agent("Water is flooding my basement right now, help!", graph=g, mock=True)
    assert r["action"] == "escalate"
    assert r["tool_calls"][-1] == "escalate_to_human"


def test_spam_dropped_offline():
    g = build_graph(mock=True)
    r = run_agent("Buy cheap SEO backlinks to rank your site!", graph=g, mock=True)
    assert r["action"] == "spam"


def test_normal_uses_tool_then_drafts_offline():
    g = build_graph(mock=True)
    r = run_agent("How much does drain cleaning cost?", graph=g, mock=True)
    assert r["action"] == "draft"
    assert "search_knowledge_base" in r["tool_calls"]
    assert r["steps"] >= 2
