"""v4.4 tools11: the one approval line (docs/v4_4_preregistration.md section 11, the whole review
of 2026-12-19, patch 0002, item 8): "the literal first line of the file, `Approved by the user on
YYYY-MM-DD`, above the title and without emphasis, the one form every guard in the code
accepts". Every guard is asked the same texts and must agree: the set drawing, the pool and the
evaluators (v44_sets.prereg_problems), the place launcher's and the unload launcher's text check
(place_v2_round / unload_v2_round `prereg`, which scripts/launch_*_v2.sh run). Stand-in texts
only; the launchers themselves are rehearsed on the italic form in tests/test_*_v2_launch.py."""

from __future__ import annotations

import pytest

from polypanda.evaluation import v44_approval as va
from polypanda.evaluation import v44_sets as vs
from polypanda.training import place_v2_round as pv
from polypanda.training import unload_v2_round as uv

TITLE = "# v4.4 pre-registration: place v2, unload v2 and the chain\n"
BODY = "\n## 0. Rules\n\nBinding.\n"

ACCEPTED = {
    "the literal line": f"Approved by the user on 2026-12-20\n\n{TITLE}{BODY}",
    "with a full stop": f"Approved by the user on 2026-12-20.\n\n{TITLE}{BODY}",
    "with a note": f"Approved by the user on 2026-12-20 (as drafted).\n{TITLE}{BODY}",
    "with a comma note": f"Approved by the user on 2026-12-20, as drafted.\n{TITLE}{BODY}",
    "a byte-order mark": f"﻿Approved by the user on 2026-12-20\n{TITLE}{BODY}",
    "CRLF line ends": f"Approved by the user on 2026-12-20\n{TITLE}{BODY}".replace("\n", "\r\n"),
}
REFUSED = {
    "italic under the title (v4.2's form)":
        f"{TITLE}\n*Approved by the user on 2026-12-20, as drafted.*\n{BODY}",
    "italic first line": f"*Approved by the user on 2026-12-20*\n{TITLE}{BODY}",
    "underscore italic first line": f"_Approved by the user on 2026-12-20_\n{TITLE}{BODY}",
    "bold first line": f"**Approved by the user on 2026-12-20**\n{TITLE}{BODY}",
    "italic tail": f"Approved by the user on 2026-12-20 *as drafted*\n{TITLE}{BODY}",
    "literal, but under the title": f"{TITLE}\nApproved by the user on 2026-12-20\n{BODY}",
    "a blank line above it": f"\nApproved by the user on 2026-12-20\n{TITLE}{BODY}",
    "indented": f"  Approved by the user on 2026-12-20\n{TITLE}{BODY}",
    "a quote": f"> Approved by the user on 2026-12-20\n{TITLE}{BODY}",
    "no date": f"Approved by the user on <date>\n{TITLE}{BODY}",
    "a date in words": f"Approved by the user on 20 December 2026\n{TITLE}{BODY}",
    "not a calendar date": f"Approved by the user on 2026-13-40\n{TITLE}{BODY}",
    "the date runs on": f"Approved by the user on 2026-12-200\n{TITLE}{BODY}",
    "lower case": f"approved by the user on 2026-12-20\n{TITLE}{BODY}",
    "no line at all": f"{TITLE}{BODY}",
    "empty": "",
}


def guards(text: str) -> dict[str, bool]:
    """Whether each guard finds the approval line missing in `text` (the rest of each guard's
    checks set aside: the stand-ins carry no banner and no marker)."""
    def no_line(bad):
        return any("Approved by the user" in b for b in bad)
    return {"v44_approval": bool(va.approval_problems(text)),
            "v44_sets (the drawing, the pool, the evaluators)": no_line(vs.prereg_problems(text)),
            "place_v2_round (launch_place_v2.sh)": no_line(pv.prereg_problems(text)),
            "unload_v2_round (launch_unload_v2.sh)": no_line(uv.prereg_problems(text))}


def test_the_launchers_and_the_drawing_read_one_function():
    assert uv.prereg_problems is pv.prereg_problems          # the unload launcher's check


@pytest.mark.parametrize("name", sorted(ACCEPTED))
def test_every_guard_accepts_the_one_form(name):
    text = ACCEPTED[name]
    assert guards(text) == dict.fromkeys(guards(text), False), name
    assert vs.prereg_problems(text) == [] and pv.prereg_problems(text) == []
    assert va.approved_on(text) == "2026-12-20"


@pytest.mark.parametrize("name", sorted(REFUSED))
def test_every_guard_refuses_every_other_form_alike(name):
    text = REFUSED[name]
    assert guards(text) == dict.fromkeys(guards(text), True), name
    assert va.approved_on(text) is None


def test_the_italic_variant_was_the_launchers_alone():
    """The review's item 8: before tools11 the launchers took v4.2's italic line under the title
    and the set drawing did not. Now the reasons match word for word."""
    text = REFUSED["italic under the title (v4.2's form)"]
    want = va.approval_problems(text)
    assert len(want) == 1 and want[0].startswith("no 'Approved by the user on YYYY-MM-DD' as its "
                                                 "first line")
    assert [b for b in vs.prereg_problems(text) if "Approved" in b] == want
    assert [b for b in pv.prereg_problems(text) if "Approved" in b] == want


def test_the_launchers_cli_refuses_the_italic_variant(tmp_path, capsys):
    """scripts/launch_place_v2.sh and launch_unload_v2.sh pipe the text at HEAD into
    `python -m polypanda.training.{place,unload}_v2_round prereg -`; the same refusal there."""
    p = tmp_path / "prereg.md"
    for mod in (pv, uv):
        p.write_text(REFUSED["italic under the title (v4.2's form)"])
        assert mod.main(["prereg", str(p)]) == 1
        assert "REFUSE: no 'Approved by the user on YYYY-MM-DD'" in capsys.readouterr().out
        p.write_text(ACCEPTED["the literal line"])
        assert mod.main(["prereg", str(p)]) == 0
        assert "ok: the pre-registration's text" in capsys.readouterr().out
