"""What the model has actually been shown this run, in the shape grounding expects.

Rebuilt from the message list on every tool batch. LangGraph runs each node in its own
context, so anything set in one node is invisible to the next; the conversation is the
only thing both nodes agree on.
"""

import contextvars

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

_TRACE = contextvars.ContextVar("evidence_trace", default=None)
_MESSAGE = contextvars.ContextVar("evidence_message", default="")


def reset():
    _TRACE.set([])
    _MESSAGE.set("")


def set_message(text):
    _MESSAGE.set(text or "")


def message():
    return _MESSAGE.get()


def load(messages, terminal):
    reset()
    for message in messages:
        if isinstance(message, HumanMessage) and not _MESSAGE.get():
            set_message(message.content)
        elif isinstance(message, AIMessage):
            for call in message.tool_calls or []:
                if call["name"] not in terminal:
                    record_call(call["name"], call["args"])
        elif isinstance(message, ToolMessage) and message.name not in terminal:
            record_result(message.name, message.content)


def record_call(name, args):
    _trace().append({"type": "tool_call", "name": name, "args": args})


def record_result(name, result):
    _trace().append({"type": "tool_result", "name": name, "result": result})


def trace():
    return list(_trace())


def _trace():
    current = _TRACE.get()
    if current is None:
        current = []
        _TRACE.set(current)
    return current
