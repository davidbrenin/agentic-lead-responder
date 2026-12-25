"""Deterministic guard on the draft tool: nothing reaches a customer that the tools did not say."""

import re
from datetime import date as _date

from . import evidence
from .grounding import DAY, check

DATE = re.compile(r"\b(\d{4}-\d{2}-\d{2})\b")


def _contradictions(draft):
    """Each value can be sourced and the pair still be wrong: "Thursday, 2026-12-28"."""
    named = {m.group(1).lower() for m in DAY.finditer(draft or "")}
    problems = []
    for match in DATE.finditer(draft or ""):
        try:
            actual = _date.fromisoformat(match.group(1)).strftime("%A").lower()
        except ValueError:
            continue
        if named and actual not in named:
            problems.append(f"{match.group(1)} is a {actual}, not a {', '.join(sorted(named))}")
    return problems


def review(draft):
    """Return (ok, problems). Mirrors V6's Code node, but checks the facts instead of the shape."""
    verdict = check(draft or "", evidence.trace(), evidence.message())
    problems = [f"{value} was never returned by a tool" for value in verdict["ungrounded"]]
    problems += [f"{value} only exists in stale data" for value in verdict["stale_grounded"]]
    problems += _contradictions(draft)
    return not problems, problems
