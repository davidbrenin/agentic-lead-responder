import json
import time

from langchain_core.messages import HumanMessage, SystemMessage

from .llm import get_llm, safe_invoke

BASELINE_PROMPT = (
    "Classify this service-business lead and draft a reply. "
    "Respond with a JSON object only, with keys category (emergency|normal|spam) and draft (string). "
    "Do not invent prices or policies."
)


def run_baseline(message, mock=False):
    llm = get_llm(mock=mock)
    start = time.perf_counter()
    resp = safe_invoke(llm, [SystemMessage(content=BASELINE_PROMPT), HumanMessage(content=message)])
    latency_ms = (time.perf_counter() - start) * 1000
    text = resp.content if isinstance(resp.content, str) else str(resp.content)
    data = _extract_json(text)
    category = data.get("category", "normal")
    draft = data.get("draft", "")
    action = {"emergency": "escalate", "spam": "spam", "normal": "draft"}.get(category, "draft")
    tin, tout = _usage(resp)
    return {
        "category": category,
        "action": action,
        "draft": draft,
        "tool_calls": [],
        "steps": 1,
        "tokens_in": tin,
        "tokens_out": tout,
        "latency_ms": latency_ms,
        "trace": [],
    }


def _extract_json(text):
    try:
        return json.loads(text)
    except Exception:
        start, end = text.find("{"), text.rfind("}")
        if start != -1 and end != -1:
            try:
                return json.loads(text[start : end + 1])
            except Exception:
                return {}
        return {}


def _usage(resp):
    um = getattr(resp, "usage_metadata", None) or {}
    if um:
        return um.get("input_tokens", 0), um.get("output_tokens", 0)
    md = (resp.response_metadata or {}).get("token_usage", {})
    return md.get("prompt_tokens", 0), md.get("completion_tokens", 0)
