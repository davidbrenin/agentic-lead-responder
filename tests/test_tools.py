from lead_agent.tools import (
    TOOL_MAP, all_prices, check_availability, create_draft_reply,
    escalate_to_human, lookup_customer, mark_spam, search_knowledge_base,
)


def test_prices_present():
    assert 149 in all_prices()


def test_search_returns_pricing():
    out = search_knowledge_base.invoke({"query": "price for drain cleaning"})
    topics = [m["topic"] for m in out["matches"]]
    assert "pricing" in topics


def test_availability_sunday_closed():
    out = check_availability.invoke({"date": "this Sunday"})
    assert out["available"] is False


def test_lookup_customer():
    assert lookup_customer.invoke({"email": "jane@example.com"})["found"] is True
    assert lookup_customer.invoke({"email": "nobody@example.com"})["found"] is False


def test_terminal_tools():
    assert create_draft_reply.invoke({"draft": "hi"})["status"] == "drafted"
    assert escalate_to_human.invoke({"reason": "gas"})["status"] == "escalated"
    assert mark_spam.invoke({"reason": "junk"})["status"] == "spam"


def test_tool_map_complete():
    assert set(TOOL_MAP) == {
        "search_knowledge_base", "check_availability", "lookup_customer",
        "create_draft_reply", "escalate_to_human", "mark_spam",
    }


def test_calendar_date_resolves_to_a_weekday():
    out = check_availability.invoke({"date": "2026-12-24"})
    assert out["weekday"] == "thursday"
    assert out["slots"] == ["1pm-3pm"]


def test_the_weekday_is_echoed_so_a_reply_can_be_checked_against_it():
    out = check_availability.invoke({"date": "2026-12-26"})
    assert out["weekday"] == "saturday"
    assert out["slots"] == ["9am-11am"]
