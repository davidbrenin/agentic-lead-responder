"""Deterministic guard on the draft tool: nothing reaches a customer that the tools did not say."""

from . import evidence
from .grounding import check


def review(draft):
    """Return (ok, problems). Mirrors V6's Code node, but checks the facts instead of the shape."""
    verdict = check(draft or "", evidence.trace(), evidence.message())
    problems = [f"{value} was never returned by a tool" for value in verdict["ungrounded"]]
    problems += [f"{value} only exists in stale data" for value in verdict["stale_grounded"]]
    return not problems, problems
