"""Which kinds of answer a draft actually contains, and which the case required."""

from lead_agent.grounding import extract

# an intent is answered when the draft carries the kind of value that intent asks for
INTENT_KIND = {"price": "money", "availability": "time"}


def kinds(draft):
    return {token.split(":")[0] for token in extract(draft or "")}


def missing(draft, needs):
    have = kinds(draft)
    return [need for need in needs or [] if INTENT_KIND.get(need, need) not in have]
