import json
import time

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from lead_agent.agent import build_graph
from lead_agent.faults import reset_faults, set_faults
from lead_agent.tools import ACTION_BY_TOOL, CATEGORY_BY_ACTION
from lead_agent.tracing import summarize

from .grounding import check as grounding_check


def _evidence(messages):
    """Full tool payloads for grounding; the display trace truncates at 400 chars."""
    out = []
    for m in messages:
        if isinstance(m, AIMessage):
            for tc in (m.tool_calls or []):
                out.append({"type": "tool_call", "name": tc["name"], "args": tc["args"]})
        elif isinstance(m, ToolMessage):
            out.append({"type": "tool_result", "name": m.name, "result": m.content})
    return out


def run_agent(message, graph=None, mock=False, faults=None):
    graph = graph or build_graph(mock=mock)
    token = set_faults(faults)
    start = time.perf_counter()
    try:
        state = graph.invoke({"messages": [HumanMessage(content=message)]}, config={"recursion_limit": 25})
    except Exception as err:
        reset_faults(token)
        return {
            "category": "error",
            "action": "error",
            "draft": "",
            "tool_calls": [],
            "steps": 0,
            "tokens_in": 0,
            "tokens_out": 0,
            "latency_ms": (time.perf_counter() - start) * 1000,
            "trace": [{"type": "error", "error": str(err)[:300]}],
            "grounding": {"claims": [], "ungrounded": [], "stale_grounded": [], "ok": False},
            "faults": faults or {},
        }
    reset_faults(token)
    latency = (time.perf_counter() - start) * 1000
    s = summarize(state["messages"])
    action = "review"
    for name in s["tool_calls"]:
        if name in ACTION_BY_TOOL:
            action = ACTION_BY_TOOL[name]
    draft = ""
    for m in state["messages"]:
        if isinstance(m, ToolMessage) and m.name == "create_draft_reply":
            try:
                draft = json.loads(m.content).get("draft", "")
            except Exception:
                draft = m.content
    steps = sum(1 for m in state["messages"] if isinstance(m, AIMessage) and m.tool_calls)
    return {
        "category": CATEGORY_BY_ACTION[action],
        "action": action,
        "draft": draft,
        "tool_calls": s["tool_calls"],
        "steps": steps,
        "tokens_in": s["tokens_in"],
        "tokens_out": s["tokens_out"],
        "latency_ms": latency,
        "trace": s["trace"],
        "grounding": grounding_check(draft, _evidence(state["messages"]), message),
        "faults": faults or {},
    }
