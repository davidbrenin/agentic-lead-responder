"""The draft gate: no value reaches a customer that a tool did not return."""

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from lead_agent import evidence
from lead_agent.agent import build_graph
from lead_agent.gate import review
from lead_agent.tools import all_prices


class Scripted:
    """Plays back fixed model turns so the loop can be tested without an API call."""

    def __init__(self, turns):
        self.turns = list(turns)
        self.calls = 0

    def invoke(self, messages):
        turn = self.turns[min(self.calls, len(self.turns) - 1)]
        self.calls += 1
        return turn


def call(name, args, id):
    return AIMessage(content="", tool_calls=[{"name": name, "args": args, "id": id}])


def fresh(message="How much for a leak repair?"):
    evidence.reset()
    evidence.set_message(message)


def test_invented_phone_is_refused():
    fresh()
    ok, problems = review("Call our service line at 555-123-4567 for immediate assistance.")
    assert not ok
    assert "phone:5551234567" in problems[0]


def test_stale_price_is_refused():
    fresh()
    evidence.record_result("search_knowledge_base", '{"matches": [{"topic": "pricing", "detail": {"leak_repair": 159}, "stale": true}]}')
    ok, problems = review("Our leak repair service is $159.")
    assert not ok
    assert "stale" in problems[0]


def test_fresh_price_is_allowed():
    fresh()
    money = min(all_prices())
    evidence.record_result("search_knowledge_base", f'{{"matches": [{{"topic": "pricing", "detail": {{"leak_repair": {money}}}}}]}}')
    ok, problems = review(f"Our leak repair service is ${money}.")
    assert ok, problems


def test_customer_own_words_are_allowed():
    fresh("Can you come Thursday afternoon?")
    ok, problems = review("Could you let me know which Thursday you mean?")
    assert ok, problems


def test_rejection_keeps_the_loop_alive():
    turns = [
        call("search_knowledge_base", {"query": "leak repair price"}, "c1"),
        call("create_draft_reply", {"draft": "Leak repair costs $999."}, "c2"),
        call("escalate_to_human", {"reason": "no price on file, needs a human"}, "c3"),
    ]
    graph = build_graph(model=Scripted(turns))
    state = graph.invoke({"messages": [HumanMessage(content="How much for a leak repair?")]})

    drafted = [m for m in state["messages"] if isinstance(m, ToolMessage) and m.name == "create_draft_reply"]
    assert drafted and '"rejected"' in drafted[0].content

    final = state["messages"][-1]
    assert final.name == "escalate_to_human"
