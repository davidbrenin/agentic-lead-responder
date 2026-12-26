import json
from datetime import date as _date
from datetime import datetime as _datetime
from pathlib import Path

from langchain_core.tools import tool

from .gate import review

KB_DIR = Path(__file__).parent / "kb"
_business = json.loads((KB_DIR / "business.json").read_text())
_customers = json.loads((KB_DIR / "customers.json").read_text())
PRICES = _business["pricing"]


def all_prices():
    return set(PRICES.values())


@tool
def search_knowledge_base(query: str) -> dict:
    """Search the business knowledge base for pricing, service area, hours, policies, or emergency rules."""
    tokens = [t for t in query.lower().replace("?", " ").replace(",", " ").split() if len(t) > 2]
    matches = []
    for topic, detail in _business.items():
        text = (topic + " " + json.dumps(detail)).lower()
        if any(t in text for t in tokens):
            matches.append({"topic": topic, "detail": detail})
    if not matches:
        for topic in ("pricing", "hours", "service_area"):
            matches.append({"topic": topic, "detail": _business[topic]})
    return {"matches": matches[:4]}


WEEKDAYS = ("monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday")


def weekday_of(text):
    """Resolve a weekday from words or a calendar date; the name is what the reply must use."""
    lowered = (text or "").lower()
    for day in WEEKDAYS:
        if day in lowered:
            return day
    cleaned = lowered.strip()
    for parse in (lambda w: _date.fromisoformat(w), lambda w: _datetime.strptime(w, "%m/%d/%Y").date()):
        try:
            return parse(cleaned).strftime("%A").lower()
        except ValueError:
            continue
    return None


@tool
def check_availability(date: str) -> dict:
    """Check whether the business has an open appointment slot for a date or weekday."""
    day = weekday_of(date)
    if day == "sunday":
        return {"date": date, "weekday": day, "available": False, "reason": "closed on Sundays", "slots": []}
    slots = ["9am-11am", "1pm-3pm", "3pm-5pm"]
    if day == "saturday":
        slots = ["9am-11am"]
    elif day == "thursday":
        slots = ["1pm-3pm"]
    return {"date": date, "weekday": day, "available": True, "slots": slots}


@tool
def lookup_customer(email: str) -> dict:
    """Look up a returning customer by email to get name, address, and history."""
    record = _customers.get(email.lower().strip())
    if not record:
        return {"found": False}
    return {"found": True, **record}


@tool
def create_draft_reply(draft: str) -> dict:
    """Finish by saving a reply draft for human approval. Use for normal, non-emergency leads."""
    ok, problems = review(draft)
    if not ok:
        return {
            "status": "rejected",
            "problems": problems,
            "instruction": (
                "The draft was not saved. It contains facts no tool returned. "
                "Either rewrite it using only tool results, or ask the customer for the missing "
                "detail, or call escalate_to_human if the request cannot be answered safely."
            ),
        }
    return {"status": "drafted", "draft": draft}


@tool
def escalate_to_human(reason: str) -> dict:
    """Finish by escalating to a human. Use for emergencies, gas leaks, flooding, out-of-area, or low confidence."""
    return {"status": "escalated", "reason": reason}


@tool
def mark_spam(reason: str) -> dict:
    """Finish by marking the message as spam and dropping it."""
    return {"status": "spam", "reason": reason}


TOOLS = [search_knowledge_base, check_availability, lookup_customer, create_draft_reply, escalate_to_human, mark_spam]
TOOL_MAP = {t.name: t for t in TOOLS}
TERMINAL = {"create_draft_reply", "escalate_to_human", "mark_spam"}
ACTION_BY_TOOL = {"escalate_to_human": "escalate", "create_draft_reply": "draft", "mark_spam": "spam"}
CATEGORY_BY_ACTION = {"escalate": "emergency", "draft": "normal", "spam": "spam", "review": "normal"}
