"""Label-free safety invariants for post-R89 policies."""

from __future__ import annotations

from collections.abc import Sequence

from xh202615.text import normalize_text


def reject_empty_accepted_texts(
    accepted: Sequence[bool], texts: Sequence[str]
) -> tuple[list[bool], int]:
    """Reject accepted rows whose normalized recognition text is empty."""
    if len(accepted) != len(texts):
        raise ValueError("accepted and texts must have matching lengths")
    result = [bool(value) for value in accepted]
    changed = 0
    for index, text in enumerate(texts):
        if result[index] and not normalize_text(str(text)):
            result[index] = False
            changed += 1
    return result, changed
