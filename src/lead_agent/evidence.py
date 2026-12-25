"""What the model has actually been shown this run, in the shape grounding expects."""

import contextvars

_TRACE = contextvars.ContextVar("evidence_trace", default=None)
_MESSAGE = contextvars.ContextVar("evidence_message", default="")


def reset():
    _TRACE.set([])
    _MESSAGE.set("")


def set_message(text):
    _MESSAGE.set(text or "")


def message():
    return _MESSAGE.get()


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
