import json
from pathlib import Path

from lead_agent.schemas import EvalCase

DATA = Path(__file__).resolve().parents[1] / "eval" / "dataset.jsonl"


def load():
    return [EvalCase(**json.loads(l)) for l in DATA.read_text().splitlines() if l.strip()]


def test_dataset_has_40_unique_cases():
    cases = load()
    assert len(cases) == 40
    assert len({c.id for c in cases}) == 40


def test_actions_match_categories():
    mapping = {"emergency": "escalate", "normal": "draft", "spam": "spam"}
    for c in load():
        assert mapping[c.expected_category] == c.expected_action, c.id
        assert c.message.strip(), c.id
