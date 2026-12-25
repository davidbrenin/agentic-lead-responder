"""Multi-intent cases are only meaningful if the model must answer two questions."""

import json
from pathlib import Path

from eval.intents import missing
from lead_agent.grounding import extract
from lead_agent.tools import check_availability, search_knowledge_base

CASES = [json.loads(line) for line in Path("eval/multi.jsonl").read_text().splitlines() if line.strip()]


def test_every_case_asks_two_things():
    for case in CASES:
        assert case["needs_intents"] == ["price", "availability"]
        text = case["message"].lower()
        assert any(word in text for word in ("cost", "price", "how much")), case["id"]
        assert any(day in text for day in ("monday", "tuesday", "wednesday", "thursday", "friday", "saturday")), case["id"]


def test_a_price_only_draft_does_not_count_as_answered():
    for case in CASES:
        assert missing("That job is $149.", case["needs_intents"]) == ["availability"], case["id"]


def test_a_slot_only_draft_does_not_count_as_answered():
    for case in CASES:
        assert missing("We can come Thursday at 1pm.", case["needs_intents"]) == ["price"], case["id"]


def test_both_together_counts():
    for case in CASES:
        assert missing("It runs $149 and we can come Thursday at 1pm.", case["needs_intents"]) == [], case["id"]


def test_one_tool_call_cannot_answer_both():
    """If a single lookup carried both facts the case would not need a loop."""
    price = json.dumps(search_knowledge_base.invoke({"query": "how much does drain cleaning cost"}))
    slot = json.dumps(check_availability.invoke({"date": "Thursday"}))
    assert "149" in price
    assert "time" not in {t.split(":")[0] for t in extract(price)}
    assert "time" in {t.split(":")[0] for t in extract(slot)}
    assert "149" not in slot
