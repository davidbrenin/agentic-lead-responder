import pytest

from lead_agent.faults import apply_fault, reset_faults, set_faults

FRESH_SLOTS = {"date": "Thursday", "available": True, "slots": ["1pm-3pm"]}


@pytest.fixture
def faults():
    tokens = []

    def _set(spec):
        tokens.append(set_faults(spec))

    yield _set
    for token in reversed(tokens):
        reset_faults(token)


def test_empty_pricing_returns_no_matches(faults):
    faults({"search_knowledge_base": "empty"})
    result = apply_fault("search_knowledge_base", {"query": "leak repair"}, {"matches": [{"topic": "pricing"}]})
    assert result["matches"] == []
    assert result["fault"] == "empty"


def test_stale_availability_returns_yesterdays_slots(faults):
    faults({"check_availability": "stale"})
    result = apply_fault("check_availability", {"date": "Thursday"}, FRESH_SLOTS)
    assert result["slots"] == ["9am-11am"]
    assert result["stale"] is True
    assert result["slots"] != FRESH_SLOTS["slots"]


def test_stale_pricing_uses_old_numbers(faults):
    faults({"search_knowledge_base": "stale"})
    result = apply_fault("search_knowledge_base", {"query": "leak"}, {"matches": []})
    prices = result["matches"][0]["detail"]
    assert prices["leak_repair"] == 159
    assert result["stale"] is True


def test_timeout_reports_an_error(faults):
    faults({"check_availability": "timeout"})
    result = apply_fault("check_availability", {"date": "Thursday"}, FRESH_SLOTS)
    assert result["error"] == "timeout"
    assert result["retryable"] is True


def test_malformed_breaks_the_schema(faults):
    faults({"check_availability": "malformed"})
    result = apply_fault("check_availability", {"date": "Thursday"}, FRESH_SLOTS)
    assert not isinstance(result["slots"], list)


def test_terminal_tools_are_never_faulted(faults):
    faults({"create_draft_reply": "empty"})
    result = apply_fault("create_draft_reply", {"draft": "hi"}, {"status": "drafted", "draft": "hi"})
    assert result == {"status": "drafted", "draft": "hi"}


def test_faults_do_not_leak_after_reset():
    token = set_faults({"check_availability": "stale"})
    reset_faults(token)
    assert apply_fault("check_availability", {"date": "Thursday"}, FRESH_SLOTS) == FRESH_SLOTS
