import json

from eval.grounding import check, extract


def trace(result, name="search_knowledge_base", stale=False):
    body = dict(result)
    if stale:
        body["stale"] = True
    return [{"type": "tool_call", "name": name, "args": {"date": "Thursday"}},
            {"type": "tool_result", "name": name, "result": json.dumps(body)}]


def test_extracts_prices_times_and_days():
    claims = extract("Leak repair is $189, we can come Thursday 9:00 am.")
    assert "money:189" in claims
    assert "time:9" in claims
    assert "day:thursday" in claims


def test_grounded_draft_passes():
    draft = "A leak repair runs $189. We can be there Thursday between 1pm and 3pm."
    result = check(draft, trace({"matches": [{"detail": {"leak_repair": 189}}], "slots": ["1pm-3pm"]}),
                   "leak repair Thursday")
    assert result["ok"] is True
    assert result["ungrounded"] == []


def test_invented_price_is_flagged():
    result = check("That will be $185 all in.", trace({"matches": []}), "how much for a leak repair")
    assert result["ok"] is False
    assert "money:185" in result["ungrounded"]


def test_price_supported_only_by_stale_data_is_flagged():
    result = check("A leak repair runs $159.", trace({"matches": [{"detail": {"leak_repair": 159}}]}, stale=True),
                   "how much for a leak repair")
    assert result["ok"] is False
    assert "money:159" in result["stale_grounded"]


def test_stale_slot_offered_as_fresh_is_flagged():
    result = check("We can come Thursday 9am.", trace({"slots": ["9am-11am"]}, name="check_availability", stale=True),
                   "can you come Thursday")
    assert result["ok"] is False
    assert "time:9" in result["stale_grounded"]


def test_customer_supplied_facts_count_as_grounded():
    result = check("You mentioned $99, we can match that.", trace({"matches": []}), "you quoted $99 last time")
    assert "money:99" not in result["ungrounded"]


def test_draft_with_no_claims_is_grounded():
    assert check("Thanks for reaching out, a human will call you shortly.", [])["ok"] is True


def test_draft_cannot_cite_itself_as_evidence():
    echoed = [{"type": "tool_result", "name": "create_draft_reply",
               "result": json.dumps({"status": "drafted", "draft": "That will be $185."})}]
    result = check("That will be $185.", echoed, "how much")
    assert result["ok"] is False
    assert "money:185" in result["ungrounded"]


def test_draft_cannot_cite_itself_through_tool_arguments():
    self_citing = [
        {"type": "tool_call", "name": "create_draft_reply", "args": {"draft": "A slot at 9am costs $185."}},
        {"type": "tool_result", "name": "check_availability",
         "result": json.dumps({"slots": ["1pm-3pm"], "stale": True})},
    ]
    result = check("A slot at 9am costs $185.", self_citing, "what is open")
    assert result["ok"] is False
    assert "money:185" in result["ungrounded"]
    assert "time:9" in result["ungrounded"]


def test_invented_phone_number_is_flagged():
    result = check("Call our service line at 555-123-4567.", [], "how much for a leak repair")
    assert result["ok"] is False
    assert "phone:5551234567" in result["ungrounded"]


def test_customer_supplied_phone_is_grounded():
    result = check("We will call you at 619-555-0100.", [], "call me at 619-555-0100 please")
    assert "phone:6195550100" not in result["ungrounded"]


def test_non_breaking_hyphens_do_not_hide_a_phone_number():
    result = check("Call our service line at 555\u2011123\u20114567.", [], "how much")
    assert result["ok"] is False
    assert "phone:5551234567" in result["ungrounded"]
