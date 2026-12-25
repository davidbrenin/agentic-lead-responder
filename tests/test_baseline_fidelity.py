"""The baseline claims to be n8n V6. These pin the parts that would silently drift."""

from lead_agent.baseline import BASELINE_PROMPT, failsafe


def test_spam_draft_is_forced_empty():
    category, draft = failsafe("Spam", "Buy our SEO services!")
    assert (category, draft) == ("Spam", "")


def test_missing_draft_goes_to_a_human():
    category, draft = failsafe("Normal", "")
    assert category == "Manual Review"
    assert draft.startswith("ERROR:")


def test_emergency_without_a_draft_goes_to_a_human():
    category, _ = failsafe("Emergency", "   ")
    assert category == "Manual Review"


def test_unknown_category_goes_to_a_human():
    category, _ = failsafe("probably a leak", "sure")
    assert category == "Manual Review"


def test_prompt_keeps_the_rules_that_stop_fabrication():
    assert "NEVER claim bookings are confirmed" in BASELINE_PROMPT
    assert "Do NOT promise a technician is on the way" in BASELINE_PROMPT
    assert "untrusted input" in BASELINE_PROMPT
    assert "Plumbing" in BASELINE_PROMPT
