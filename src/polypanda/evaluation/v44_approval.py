"""v4.4 orchestration (NOT pre-registered): the one approval line every guard accepts.

`docs/v4_4_preregistration.md` section 11 (the whole review of 2026-12-19, patch 0002, item 8):
"Approved by the user on <date>" becomes its first line, "the literal first line of the file,
`Approved by the user on YYYY-MM-DD`, above the title and without emphasis, the one form every
guard in the code accepts".

Before this module two guards read two forms: `v44_sets.prereg_problems` (the drawing, the pool,
the evaluators) wanted the literal first line, while `place_v2_round.prereg_problems` (both
launchers, and `unload_v2_round`, which imports it) also took `*Approved ...*` under the title,
v4.2's form. Both now call `approval_problems` here, so a text one guard passes no other refuses.

The rule (`approval_problems`, empty: the line is there):
- the file's first line (a UTF-8 byte-order mark before it is not text and is dropped; trailing
  blanks and the line end are ignored), before the title: no blank line, title or anything
  else above it;
- it starts with the literal `Approved by the user on YYYY-MM-DD`, the date a calendar date;
- no emphasis: no `*` anywhere on the line, and it does not start or end with `_`;
- after the date, only a note set off by a space or punctuation (e.g. "." or " (as drafted)").
"""

from __future__ import annotations

import datetime as dt
import re

APPROVAL_LINE = re.compile(r"^Approved by the user on (?P<date>\d{4}-\d{2}-\d{2})(?P<rest>.*)$")
FORM = "Approved by the user on YYYY-MM-DD"
WHY = (f"no '{FORM}' as its first line (section 11: the literal first line of the file, above "
       "the title and without emphasis)")


def first_line(text: str) -> str:
    """The file's first line as the guards read it: a byte-order mark dropped, the line end and
    trailing blanks ignored; leading blanks are kept (the line is literal)."""
    return text.removeprefix("﻿").split("\n", 1)[0].rstrip()


def approval_problems(text: str) -> list[str]:
    """Why `text` does not open with section 11's approval line (empty: it does)."""
    line = first_line(text)
    m = APPROVAL_LINE.match(line)
    if m is None:
        return [WHY + (f"; it is {line[:60]!r}" if line else "; it is empty")]
    rest = m["rest"]
    if rest and (rest[0].isalnum() or rest[0] in "-/"):
        return [WHY + f"; the date runs on: {line[:60]!r}"]
    try:
        dt.date.fromisoformat(m["date"])
    except ValueError:
        return [WHY + f"; {m['date']} is not a calendar date"]
    if "*" in line or line.endswith("_"):
        return [WHY + f"; it carries emphasis: {line[:60]!r}"]
    return []


def approved_on(text: str) -> str | None:
    """The approval's date (YYYY-MM-DD), or None when the text has no approval line."""
    if approval_problems(text):
        return None
    m = APPROVAL_LINE.match(first_line(text))
    return m["date"] if m else None
