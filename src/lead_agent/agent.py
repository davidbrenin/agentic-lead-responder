import json
from typing import Annotated, TypedDict

from langchain_core.messages import AIMessage, AnyMessage, SystemMessage, ToolMessage
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages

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


def build_graph(model=None, mock=False):
    llm = model or get_llm(tools=TOOLS, mock=mock)

    def agent_node(state):
        messages = [SystemMessage(content=SYSTEM_PROMPT)] + state["messages"]
        return {"messages": [safe_invoke(llm, messages)]}

    def tools_node(state):
        last = state["messages"][-1]
        out = []
        for tc in last.tool_calls:
            try:
                result = TOOL_MAP[tc["name"]].invoke(tc["args"])
            except Exception as err:
                result = {"error": "tool_error", "detail": str(err)[:200]}
            result = apply_fault(tc["name"], tc["args"], result)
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
        names = []
        for m in reversed(state["messages"]):
            if isinstance(m, ToolMessage):
                names.append(m.name)
            else:
                break
        return END if any(n in TERMINAL for n in names) else "agent"

    graph = StateGraph(AgentState)
    graph.add_node("agent", agent_node)
    graph.add_node("tools", tools_node)
    graph.add_edge(START, "agent")
    graph.add_conditional_edges("agent", after_agent, {"tools": "tools", END: END})
    graph.add_conditional_edges("tools", after_tools, {"agent": "agent", END: END})
    return graph.compile()
