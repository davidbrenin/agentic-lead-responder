import json
from typing import Annotated, TypedDict

from langchain_core.messages import AIMessage, AnyMessage, HumanMessage, SystemMessage, ToolMessage
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages

from . import evidence
from .config import MAX_STEPS
from .faults import apply_fault
from .llm import get_llm, safe_invoke
from .tools import TERMINAL, TOOL_MAP, TOOLS

SYSTEM_PROMPT = (
    "You are a dispatch assistant for a plumbing service business. "
    "Read the customer inquiry and take the right actions using the tools. "
    "Rules: never invent prices, policies, or schedules - only use tool results. "
    "Gas leaks, flooding, sewage backup, and no heat are emergencies: call escalate_to_human. "
    "Obvious marketing or gibberish is spam: call mark_spam. "
    "For normal requests that need pricing or timing, call search_knowledge_base and/or check_availability first, then call create_draft_reply with a short, grounded reply. "
    "Always finish by calling exactly one terminal tool: create_draft_reply, escalate_to_human, or mark_spam."
)


class AgentState(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]


def _rejected(message):
    if message.name != "create_draft_reply":
        return False
    try:
        return json.loads(message.content).get("status") == "rejected"
    except Exception:
        return False


def build_graph(model=None, mock=False):
    llm = model or get_llm(tools=TOOLS, mock=mock)

    def agent_node(state):
        if not any(isinstance(m, ToolMessage) for m in state["messages"]):
            evidence.reset()
            for m in state["messages"]:
                if isinstance(m, HumanMessage):
                    evidence.set_message(m.content)
                    break
        messages = [SystemMessage(content=SYSTEM_PROMPT)] + state["messages"]
        return {"messages": [safe_invoke(llm, messages)]}

    def tools_node(state):
        last = state["messages"][-1]
        # lookups first, so a draft sent in the same turn is gated against fresh evidence
        calls = sorted(last.tool_calls, key=lambda tc: tc["name"] in TERMINAL)
        out = []
        for tc in calls:
            try:
                result = TOOL_MAP[tc["name"]].invoke(tc["args"])
            except Exception as err:
                result = {"error": "tool_error", "detail": str(err)[:200]}
            result = apply_fault(tc["name"], tc["args"], result)
            if tc["name"] not in TERMINAL:
                evidence.record_call(tc["name"], tc["args"])
                evidence.record_result(tc["name"], json.dumps(result))
            out.append(ToolMessage(content=json.dumps(result), tool_call_id=tc["id"], name=tc["name"]))
        return {"messages": out}

    def after_agent(state):
        last = state["messages"][-1]
        if isinstance(last, AIMessage) and last.tool_calls:
            if sum(1 for m in state["messages"] if isinstance(m, AIMessage)) >= MAX_STEPS:
                return END
            return "tools"
        return END

    def after_tools(state):
        tail = []
        for m in reversed(state["messages"]):
            if isinstance(m, ToolMessage):
                tail.append(m)
            else:
                break
        terminal = [m for m in tail if m.name in TERMINAL]
        if not terminal:
            return "agent"
        # a rejected draft is not a finished run: the model gets to fix it
        return "agent" if any(_rejected(m) for m in terminal) else END

    graph = StateGraph(AgentState)
    graph.add_node("agent", agent_node)
    graph.add_node("tools", tools_node)
    graph.add_edge(START, "agent")
    graph.add_conditional_edges("agent", after_agent, {"tools": "tools", END: END})
    graph.add_conditional_edges("tools", after_tools, {"agent": "agent", END: END})
    return graph.compile()
