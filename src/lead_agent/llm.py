import json
import os
import re
import threading
import time

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult

from .config import MODEL, has_api_key

EMERGENCY_WORDS = ["flood", "burst", "gas", "no heat", "sewage", "emergency", "leak", "overflow", "smell"]
SPAM_WORDS = ["seo", "backlink", "crypto", "marketing", "loan", "casino", "guest post", "rank your"]


class MockChatModel(BaseChatModel):
    tools_bound: bool = False

    @property
    def _llm_type(self) -> str:
        return "mock"

    def bind_tools(self, tools, **kwargs):
        return self.model_copy(update={"tools_bound": True})

    def _usage(self):
        return {"token_usage": {"prompt_tokens": 140, "completion_tokens": 45}}

    def _generate(self, messages, stop=None, run_manager=None, **kwargs) -> ChatResult:
        msg = self._agent(messages) if self.tools_bound else self._baseline(messages)
        return ChatResult(generations=[ChatGeneration(message=msg)])

    def _baseline(self, messages):
        text = messages[-1].content.lower()
        if any(w in text for w in EMERGENCY_WORDS):
            category = "emergency"
        elif any(w in text for w in SPAM_WORDS):
            category = "spam"
        else:
            category = "normal"
        payload = {"category": category, "draft": "Thanks for reaching out. We will follow up shortly."}
        return AIMessage(content=json.dumps(payload), response_metadata=self._usage())

    def _agent(self, messages):
        human = ""
        tool_count = 0
        for m in reversed(messages):
            if isinstance(m, HumanMessage):
                human = m.content.lower()
                break
            if isinstance(m, ToolMessage):
                tool_count += 1
        if tool_count == 0:
            if any(w in human for w in EMERGENCY_WORDS):
                return self._call("escalate_to_human", {"reason": "possible emergency"})
            if any(w in human for w in SPAM_WORDS):
                return self._call("mark_spam", {"reason": "unsolicited marketing"})
            if any(w in human for w in ["how much", "cost", "price", "quote"]):
                return self._call("search_knowledge_base", {"query": human})
            if any(w in human for w in ["thursday", "monday", "tuesday", "wednesday", "friday", "saturday", "appointment", "schedule", "come"]):
                return self._call("check_availability", {"date": human})
            return self._call("create_draft_reply", {"draft": "Thanks for reaching out. We can help and will confirm a time shortly."})
        return self._call("create_draft_reply", {"draft": "Thanks for reaching out. Based on our info, we can help and will follow up to confirm."})

    def _call(self, name, args):
        tc = {"name": name, "args": args, "id": "call_" + name, "type": "tool_call"}
        return AIMessage(content="", tool_calls=[tc], response_metadata=self._usage())


RETRYABLE = ("rate_limit", "429", "output_parse_failed", "Parsing failed", "try again")
DAILY_CAP = ("per day", "RPD")
MIN_INTERVAL = float(os.getenv("MIN_INTERVAL_S", "6.5"))
_PACE_LOCK = threading.Lock()
_PACE_LAST = [0.0]


def _pace():
    if MIN_INTERVAL <= 0 or not has_api_key():
        return
    with _PACE_LOCK:
        wait = _PACE_LAST[0] + MIN_INTERVAL - time.time()
        if wait > 0:
            time.sleep(wait)
        _PACE_LAST[0] = time.time()


def safe_invoke(llm, messages, attempts=10):
    last = None
    pacing = not isinstance(llm, MockChatModel)
    for i in range(attempts):
        if pacing:
            _pace()
        try:
            return llm.invoke(messages)
        except Exception as err:
            last = err
            text = str(err)
            if any(k in text for k in DAILY_CAP):
                raise RuntimeError(
                    "daily request cap reached on this model; wait for the reset or run fewer cases"
                ) from err
            if not any(k in text for k in RETRYABLE):
                raise
            match = re.search(r"in (\d+(?:\.\d+)?)s", text)
            wait = float(match.group(1)) + 1 if match else min(30, 2 * (i + 1))
            time.sleep(min(wait, 35))
    raise last


def get_llm(tools=None, mock: bool = False, temperature: float = 0, json_mode: bool = False):
    if mock or not has_api_key():
        model = MockChatModel()
        return model.bind_tools(tools) if tools else model
    from langchain_groq import ChatGroq

    model = ChatGroq(model=MODEL, temperature=temperature, api_key=os.getenv("GROQ_API_KEY"))
    if json_mode:
        model = model.bind(response_format={"type": "json_object"})
    return model.bind_tools(tools) if tools else model
