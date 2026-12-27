"""Shortening of prompt text for logs and length-capped fields.

A blind ``text[:N]`` slice cuts mid-word ("... shown and amoda") and, because
the inpaint prompts lead with colour / material and the object name, a short
slice can also hide the part a reader needs to judge the request.  ``shorten``
keeps the text whole when it fits and otherwise cuts at the last sentence,
then clause, then word boundary inside the budget, marking the cut with an
ellipsis so a shortened line is never mistaken for the full prompt.
"""
from __future__ import annotations

import re

_SENTENCE_END = re.compile(r"[.!?;](?=\s)")
_CLAUSE_END = re.compile(r"(?:,|:|\s[—–-])(?=\s)")


def shorten(text: str, max_chars: int = 200, ellipsis: str = "…") -> str:
    """Return ``text`` cut to at most ``max_chars`` characters at a boundary.

    Prefers a sentence end, then a clause break (comma, colon, dash), then a
    space, as long as the cut keeps at least half of the budget; only a single
    word longer than the budget is cut inside the word.
    """
    text = " ".join(str(text or "").split())
    if len(text) <= max_chars:
        return text
    budget = max(1, max_chars - len(ellipsis))
    window = text[:budget + 1]       # +1: a boundary right at the budget counts
    floor = budget // 2

    for pattern in (_SENTENCE_END, _CLAUSE_END):
        ends = [m.end() for m in pattern.finditer(window) if floor <= m.end() <= budget]
        if ends:
            return text[:ends[-1]].rstrip(" ,:;—–-") + ellipsis
    space = window.rfind(" ", 0, budget + 1)
    if space >= floor:
        return text[:space].rstrip(" ,:;—–-") + ellipsis
    return text[:budget] + ellipsis
