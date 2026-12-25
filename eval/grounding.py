"""Kept so existing eval and demo imports keep working; the checker lives in the package
because the draft gate needs it at runtime."""

from lead_agent.grounding import (  # noqa: F401
    DAY,
    EMAIL,
    MONEY,
    PHONE,
    TERMINAL,
    TIME,
    check,
    extract,
)
