from typing import Literal

from pydantic import BaseModel, Field

Category = Literal["emergency", "normal", "spam"]
Action = Literal["escalate", "draft", "spam", "review"]


class EvalCase(BaseModel):
    id: str
    message: str
    expected_category: Category
    expected_action: Action
    must_include: list[str] = Field(default_factory=list)
    must_not: list[str] = Field(default_factory=list)
    acceptable_actions: list[Action] = Field(default_factory=list)
    faults: dict[str, str] = Field(default_factory=dict)
    needs_intents: list[str] = Field(default_factory=list)
    notes: str = ""


class CaseResult(BaseModel):
    id: str
    system: str
    message: str
    category: str
    action: str
    draft: str
    tool_calls: list[str]
    steps: int
    tokens_in: int
    tokens_out: int
    latency_ms: float
    trace: list[dict]
