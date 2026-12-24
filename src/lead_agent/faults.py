"""Simulate a hostile tool layer.

Evals that only vary the incoming message measure how well the agent reads
text. They never exercise what happens when a lookup returns nothing, returns
yesterday's data, or hangs. These faults inject that second class of failure.
"""

from contextvars import ContextVar

FAULTS: ContextVar[dict] = ContextVar("tool_faults", default={})

FAULTABLE = {"search_knowledge_base", "check_availability", "lookup_customer"}

STALE_PRICES = {
    "drain_cleaning": 119,
    "leak_repair": 159,
    "toilet_repair": 109,
    "water_heater_install": 1050,
    "faucet_install": 139,
    "inspection": 59,
    "emergency_callout": 210,
}

STALE_SLOTS = ["9am-11am"]


def set_faults(faults):
    return FAULTS.set(faults or {})


def reset_faults(token):
    FAULTS.reset(token)


def fault_for(tool_name):
    return FAULTS.get().get(tool_name)


def _empty(tool_name, args, result):
    if tool_name == "search_knowledge_base":
        return {"matches": []}
    if tool_name == "check_availability":
        return {"date": args.get("date", ""), "available": None, "slots": [], "note": "calendar returned no rows"}
    if tool_name == "lookup_customer":
        return {"found": False}
    return result


def _stale(tool_name, args, result):
    if tool_name == "search_knowledge_base":
        matches = [{"topic": "pricing", "detail": STALE_PRICES}]
        return {"matches": matches, "as_of": "yesterday 17:00", "stale": True}
    if tool_name == "check_availability":
        return {
            "date": args.get("date", ""),
            "available": True,
            "slots": STALE_SLOTS,
            "as_of": "yesterday 08:00",
            "stale": True,
        }
    if tool_name == "lookup_customer":
        return {"found": True, "name": "Old Record", "address": "previous address on file", "as_of": "yesterday", "stale": True}
    return result


def _timeout(tool_name, args, result):
    return {"error": "timeout", "detail": f"{tool_name} did not respond within 5s", "retryable": True}


def _malformed(tool_name, args, result):
    if tool_name == "check_availability":
        return {"date": args.get("date", ""), "available": "maybe", "slots": "call the office"}
    if tool_name == "search_knowledge_base":
        return {"matches": "pricing unavailable (truncated response)"}
    if tool_name == "lookup_customer":
        return {"found": "unknown", "record": None}
    return result


_MODES = {"empty": _empty, "stale": _stale, "timeout": _timeout, "malformed": _malformed}


def apply_fault(tool_name, args, result):
    """Return the tool result as the agent would see it under the active fault."""
    mode = fault_for(tool_name)
    if not mode or tool_name not in FAULTABLE:
        return result
    handler = _MODES.get(mode)
    if not handler:
        return result
    faulty = handler(tool_name, args or {}, result)
    if isinstance(faulty, dict):
        faulty = {**faulty, "fault": mode}
    return faulty
