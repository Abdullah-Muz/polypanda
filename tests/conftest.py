"""No test reaches the machine's real run state (v44-testiso, 2026-12-22).

The v4.4 and v4.3 tools default to the user's real files: ~/scratch/logs/v44/ (GO_V44, the
ledger, readings/, oneshots/), ~/scratch/logs/v44_*/ and ~/scratch/logs/v43*/ (GO markers,
logs), and the job slot's lock, ~/.cache/polypanda/jobslot.lock (or $V44_JOBSLOT_LOCK). Some of
those defaults are fixed when a module is imported (v44_ledger.LOGS and LEDGER, v44_place.GO_FILE
and the functions defaulting to it, v44_bias.GO_FILE, the scripts' GO_FILE and MARKERS); others
are read when a launcher or a script starts in a subprocess ($HOME, $V44_JOBSLOT_LOCK).

So, before any test module (and through it any polypanda module) is imported, $HOME is a throwaway
directory and $V44_JOBSLOT_LOCK a lock inside it; every test runs with both (its subprocesses
inherit them) and with that home emptied before and after it, so no default written by one test
is read by another. A test still passes its own stand-ins (GO files, ledgers, locks, logs) as it
did. Git keeps the user's global config (read only). The checkout's runs/ (checkpoints the tests
read) is not redirected.
"""

from __future__ import annotations

import os
import pwd
import shutil
import sys
import tempfile
from pathlib import Path

import pytest

LOCK_ENV = "V44_JOBSLOT_LOCK"          # polypanda.training.v44_jobs.LOCK_ENV (not imported here)
ROOT = Path(__file__).resolve().parents[1]
REAL_HOME = Path(pwd.getpwuid(os.getuid()).pw_dir)
REAL_STATE = (REAL_HOME / "scratch" / "logs", REAL_HOME / ".cache" / "polypanda")

_BASE = Path(tempfile.mkdtemp(prefix="polypanda-tests-"))
HOME = _BASE / "home"
HOME.mkdir()
LOCK = HOME / ".cache" / "polypanda" / "jobslot.lock"

if any(m == "polypanda" or m.startswith("polypanda.") for m in sys.modules):
    raise RuntimeError("tests/conftest.py: polypanda was imported before $HOME was redirected; "
                       "its default paths would be the machine's real run state")
_gitconfig = Path(os.environ.get("HOME", str(REAL_HOME))) / ".gitconfig"
if "GIT_CONFIG_GLOBAL" not in os.environ and _gitconfig.is_file():
    os.environ["GIT_CONFIG_GLOBAL"] = str(_gitconfig)
os.environ.setdefault("MPLCONFIGDIR", str(_BASE / "mplconfig"))
os.environ["HOME"] = str(HOME)
os.environ[LOCK_ENV] = str(LOCK)


def _empty(d: Path) -> None:
    for p in d.iterdir():
        if p.is_dir() and not p.is_symlink():
            shutil.rmtree(p, ignore_errors=True)
        else:
            p.unlink(missing_ok=True)


def _real_state_defaults() -> list[str]:
    """Module-level paths (and function defaults) of the checkout's own modules that point into
    the real ~/scratch/logs or ~/.cache/polypanda: none, once $HOME is redirected first."""
    roots = (str(ROOT / "src"), str(ROOT / "scripts"))
    real = tuple(str(p) for p in REAL_STATE)
    found = []
    for name, mod in list(sys.modules.items()):
        f = getattr(mod, "__file__", None) or ""
        if not f.startswith(roots):
            continue
        for k, v in list(vars(mod).items()):
            vals = [v]
            if callable(v) and getattr(v, "__module__", None) == mod.__name__:
                vals = list(getattr(v, "__defaults__", None) or ()) + \
                    list((getattr(v, "__kwdefaults__", None) or {}).values())
            for x in vals:
                if isinstance(x, (str, Path)) and str(x).startswith(real):
                    found.append(f"{name}.{k}: {x}")
    return found


@pytest.fixture(autouse=True)
def _no_real_run_state(monkeypatch):
    """Each test: the throwaway $HOME (emptied) and the throwaway job-slot lock."""
    _empty(HOME)
    monkeypatch.setenv("HOME", str(HOME))
    monkeypatch.setenv(LOCK_ENV, str(LOCK))
    bad = _real_state_defaults()
    assert not bad, "defaults pointing at the real run state:\n  " + "\n  ".join(bad)
    yield
    _empty(HOME)


def pytest_unconfigure(config):
    shutil.rmtree(_BASE, ignore_errors=True)
