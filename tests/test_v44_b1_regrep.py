"""§17 B1 (pending the user's approval), the shift seeds in section 11's regrep, option (i):
the final shifts 4001-4006 grepped at the drawing commit (`--include-shifts`, on in the run
order's command; the tool's own default stays off, as B1 names the command), and the development
shifts 200-219 not grepped (the limit stated) but checked against the earlier releases' shift and
development seeds as section 6 lists them. No repository is grepped here: tests/test_v44_tools7.py
and tests/test_v44_tools8.py test the grep itself."""

from __future__ import annotations

import importlib.util
import inspect
import re
from pathlib import Path

import pytest

from polypanda.evaluation import v44_seeds as vss

ROOT = Path(__file__).resolve().parents[1]
RUN_ORDER = ROOT / "docs" / "v4_4_RUN_ORDER.md"


@pytest.fixture(scope="module")
def rg():
    spec = importlib.util.spec_from_file_location("v44_seed_regrep_b1",
                                                  ROOT / "scripts" / "v44_seed_regrep.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_b1_the_run_orders_regrep_command_greps_the_final_shifts():
    cmds = re.findall(r"`(python scripts/v44_seed_regrep\.py [^`]*)`", RUN_ORDER.read_text())
    assert cmds, "the run order names the regrep command"
    for cmd in cmds:
        if "--record" not in cmd:
            assert "--drawing <commit>" in cmd and "--include-shifts" in cmd.split(), cmd


def test_b1_the_tools_default_is_kept(rg):
    """B1 names the runbook command; the flag stays off unless given (tools8 checks the output's
    `include_shifts`)."""
    assert inspect.signature(rg.ranges).parameters["include_shifts"].default is False
    assert inspect.signature(rg.regrep).parameters["include_shifts"].default is False
    off = {(lo, hi) for lo, hi, _ in rg.ranges()}
    on = {(lo, hi) for lo, hi, _ in rg.ranges(include_shifts=True)}
    assert (4001, 4006) not in off and on - off == {(4001, 4006)}


def test_b1_the_development_shifts_are_never_grepped_and_the_limit_is_stated(rg):
    for include in (False, True):
        assert not any(lo <= s <= hi for lo, hi, _ in rg.ranges(include) for s in range(200, 220))
    assert "200-219" in rg.NOT_GREPPED
    assert any("200-219" in ln for ln in rg.limits())


EARLIER = {  # section 6's earlier releases' shift and development seeds, as v44_seeds names them
    (1, 3): "v4.2 development shifts (the svf check's)",
    (4, 99): "v4.2 development shifts",
    (100, 119): "v4.3 development shifts",
    (1001, 1006): "v4.1 final shifts",
    (2001, 2006): "v4.2 final shifts",
    (3001, 3006): "v4.3 final shifts",
}


def test_b1_the_development_shifts_checked_against_the_earlier_releases():
    """200-219 (and 4001-4006) disjoint from every earlier release's shift and development seeds,
    which the reserved table names as section 6 lists them."""
    table = {(lo, hi): what for lo, hi, what in vss.RESERVED}
    for rng, what in EARLIER.items():
        assert table.get(rng) == what, rng
    assert table[(200, 219)] == "v4.4 development shifts"
    assert table[(4001, 4006)] == "v4.4 final shifts"
    earlier = [(lo, hi) for lo, hi, what in vss.RESERVED
               if re.match(r"v4\.[0-3]\b", what) and "shifts" in what]
    assert sorted(earlier) == sorted(EARLIER)
    for lo, hi in ((200, 219), (4001, 4006)):
        for a, b in earlier:
            assert hi < a or b < lo, ((lo, hi), (a, b))
    for s in (200, 219, 4001, 4006):
        assert vss.reserved_by(s).startswith("v4.4"), s
