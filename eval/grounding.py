"""Check whether a draft's factual claims trace to fresh tool data.

Action accuracy says "the agent drafted instead of escalating". It says nothing
about whether the draft is true. A draft quoting a price no tool ever returned
still scores as a correct action, which is exactly the failure a busy reviewer
rubber-stamps.
"""

import re

MONEY = re.compile(r"\$\s?([0-9][0-9,]*)")
BARE = re.compile(r"(?<![\w$])([0-9][0-9,]{1,6})(?![\w])")
TIME = re.compile(r"\b(\d{1,2})(?::(\d{2}))?\s?(am|pm)\b", re.IGNORECASE)
DAY = re.compile(r"\b(monday|tuesday|wednesday|thursday|friday|saturday|sunday)\b", re.IGNORECASE)
PHONE = re.compile(r"\b(?:\+?1[\s.-]?)?\(?\d{3}\)?[\s.-]?\d{3}[\s.-]?\d{4}\b")
EMAIL = re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+")

TERMINAL = {"create_draft_reply", "escalate_to_human", "mark_spam"}


UNICODE_PUNCT = str.maketrans({"\u2010": "-", "\u2011": "-", "\u2012": "-", "\u2013": "-", "\u2014": "-", "\u00a0": " "})


def _clean(text):
    """Models emit non-breaking hyphens and dashes; treat them as ASCII before matching."""
    return (text or "").translate(UNICODE_PUNCT)


def _int(raw):
    return int(raw.replace(",", ""))


def _time_token(hour, minute, meridiem):
    hour = int(hour) % 12
    if meridiem.lower() == "pm":
        hour += 12
    minute = int(minute or 0)
    return f"time:{hour}:{minute:02d}" if minute else f"time:{hour}"


def _money(text):
    return {"money:" + str(_int(m.group(1))) for m in MONEY.finditer(text or "")}


def _bare(text):
    return {"money:" + str(_int(m.group(1))) for m in BARE.finditer(text or "")}


def _times(text):
    return {_time_token(m.group(1), m.group(2), m.group(3)) for m in TIME.finditer(text or "")}


def _days(text):
    return {"day:" + m.group(1).lower() for m in DAY.finditer(text or "")}


def _phones(text):
    return {"phone:" + re.sub(r"\D", "", m.group(0)) for m in PHONE.finditer(text or "")}


def _emails(text):
    return {"email:" + m.group(0).lower() for m in EMAIL.finditer(text or "")}


def extract(text):
    """Claims a draft is making: money, times, weekdays, phone numbers, emails."""
    text = _clean(text)
    return _money(text) | _times(text) | _days(text) | _phones(text) | _emails(text)


def _support(text):
    """What the evidence can back up. Tool payloads carry bare numbers, not $ amounts."""
    text = _clean(text)
    return _money(text) | _bare(text) | _times(text) | _days(text) | _phones(text) | _emails(text)


def _result_text(trace, stale):
    parts = []
    for step in trace or []:
        if step.get("type") != "tool_result":
            continue
        if step.get("name") in TERMINAL:
            continue
        body = step.get("result") or ""
        if ('"stale": true' in body) != stale:
            continue
        parts.append(body)
        parts.append(str(step.get("name", "")))
    return " ".join(parts)


def _call_text(trace):
    return " ".join(
        str(s.get("args", ""))
        for s in (trace or [])
        if s.get("type") == "tool_call" and s.get("name") not in TERMINAL
    )


def check(draft, trace, message=""):
    """Compare draft claims against fresh tool results and the customer's own words."""
    claims = extract(draft)
    fresh = _support(_result_text(trace, stale=False) + " " + _call_text(trace) + " " + (message or ""))
    stale = _support(_result_text(trace, stale=True))
    ungrounded = sorted(claims - fresh - stale)
    stale_only = sorted((claims & stale) - fresh)
    return {
        "claims": sorted(claims),
        "ungrounded": ungrounded,
        "stale_grounded": stale_only,
        "ok": not ungrounded and not stale_only,
    }
