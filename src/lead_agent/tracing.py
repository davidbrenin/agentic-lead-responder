from langchain_core.messages import AIMessage, ToolMessage


def summarize(messages):
    trace, tool_calls = [], []
    tin = tout = 0
    for m in messages:
        if isinstance(m, AIMessage):
            um = getattr(m, "usage_metadata", None) or {}
            tin += um.get("input_tokens", 0)
            tout += um.get("output_tokens", 0)
            if not um:
                md = (m.response_metadata or {}).get("token_usage", {})
                tin += md.get("prompt_tokens", 0)
                tout += md.get("completion_tokens", 0)
            for tc in (m.tool_calls or []):
                tool_calls.append(tc["name"])
                trace.append({"type": "tool_call", "name": tc["name"], "args": tc["args"]})
        elif isinstance(m, ToolMessage):
            trace.append({"type": "tool_result", "name": m.name, "result": m.content[:400]})
    return {"tool_calls": tool_calls, "tokens_in": tin, "tokens_out": tout, "trace": trace}
