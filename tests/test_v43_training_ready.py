"""v4.3 training readiness (docs/v4_3_training_readiness.md): the two config settings the user
decided on 2026-12-11 (the training mix `loo_weight` 0.75; the costly baselines' subsets, look32
25 per length), the training preflight
(scripts/v43_train_preflight.py) against fixture cell locks, and the throughput probe's
refusals (probes/v43_throughput.py).

Every Timing here is a copy of the PLACEHOLDER fixtures (tests/data/), relabelled as a test's own
cell-lock fit in a temporary directory; no real cell lock exists yet. No held-out set is opened:
the preflight checks them through git only.

The same under either outcome of the v4.2 unload's round 3 (2026-12-11): A, the unload learned
(16 training cells, loo_unload_seed0-2 among them); B, the unload scripted (loo_unload removed
from configs/v42_cells.yaml and, in an explicit commit, from both training configs: 13 cells).
The fixture cell locks build each case from the tree's own definitions, whichever outcome the
tree is in, so the preflight's tests check the same numbers on both trees; the tests of the
repository's own state read the outcome from the tree (`tree_outcome`) and check that outcome's
cells and shares."""

import copy
import hashlib
import importlib.util
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pytest
import yaml

from polypanda.environments.cell_scheduler import (
    EPISODE_STREAM,
    CellSchedulerConfig,
    CellSchedulerEnv,
    cell_probabilities,
    cell_shares,
)
from polypanda.scheduling import v43_eval as ev
from polypanda.scheduling.cell_timings import read_timing

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "tests" / "data"
PH = ["tests/data/placeholder_timing_a.json", "tests/data/placeholder_timing_b.json"]
EVAL = list(ev.EVAL_CELLS)
LOO = [f"loo_{k}_seed{s}" for k in ("pick", "unload", "place") for s in (0, 1, 2)]
PENDING = "PENDING USER DECISION"
DECIDED = "decided by the user 2026-12-11"
LOO_UNLOAD = [f"loo_unload_seed{s}" for s in (0, 1, 2)]
REPO_DEFS = yaml.safe_load((ROOT / "configs" / "v42_cells.yaml").read_text())
REPO_LOCKS = yaml.safe_load((ROOT / "configs" / "cell_locks.yaml").read_text()) or {}


def tree_outcome() -> str:
    """The unload's outcome as this tree has it: "A" if the v4.2 cell learns the unload
    (configs/v42_cells.yaml), else "B". `test_the_tree_is_one_outcome_in_every_file` checks that
    the lock table and both training configs agree."""
    return "A" if "unload" in REPO_DEFS["cells"]["v42"]["learned"] else "B"


OUTCOME = tree_outcome()
TREE_CASE = {"A": "learned", "B": "scripted"}[OUTCOME]     # make_lock's case for this tree
# each outcome's training cells and training mix at loo_weight 0.75 (readiness section 3 (a))
OUTCOME_CELLS = {"A": EVAL + LOO, "B": [c for c in EVAL + LOO if c not in LOO_UNLOAD]}
OUTCOME_SHARES = {"A": {"evaluation": round(7 / 13.75, 4), "loo": round(6.75 / 13.75, 4)},
                  "B": {"evaluation": round(7 / 11.5, 4), "loo": round(4.5 / 11.5, 4)}}


def load_script(path: Path):
    spec = importlib.util.spec_from_file_location(path.stem, path)
    mod = importlib.util.module_from_spec(spec)
    sys.path.insert(0, str(path.parent))
    spec.loader.exec_module(mod)
    return mod


# --- (a) the training mix: loo_weight -------------------------------------------------------------
@pytest.mark.parametrize("name", ["cell_scheduler_v1.yaml", "cell_scheduler_raw_v1.yaml"])
def test_the_training_mix_is_the_users_decision(name):
    """loo_weight 0.75, decided by the user on 2026-12-11 (readiness section 3 (a)), on its own
    line and said so; no pending marker left. The dataclass default stays the plan's 1.0."""
    text = (ROOT / "configs" / name).read_text()
    assert yaml.safe_load(text)["loo_weight"] == 0.75
    assert CellSchedulerConfig.from_yaml(ROOT / "configs" / name).loo_weight == 0.75
    line = next(x for x in text.splitlines() if x.startswith("loo_weight:"))
    assert DECIDED in line and PENDING not in text
    assert CellSchedulerConfig().loo_weight == 1.0


def test_the_mix_shares():
    names = EVAL + LOO
    assert cell_probabilities(names, 1.0) is None              # the plan's draw, unchanged
    assert cell_shares(names, 1.0) == {"evaluation": 0.4375, "loo": 0.5625}
    assert cell_shares(names, 0.5) == {"evaluation": round(7 / 11.5, 4),
                                       "loo": round(4.5 / 11.5, 4)}
    assert cell_shares(names, 0.75) == {"evaluation": round(7 / 13.75, 4),     # the decision
                                        "loo": round(6.75 / 13.75, 4)}
    assert cell_shares(names, 0.0) == {"evaluation": 1.0, "loo": 0.0}
    without_unload = [n for n in names if not n.startswith("loo_unload")]
    assert cell_shares(without_unload, 1.0)["evaluation"] == round(7 / 13, 4)
    assert cell_shares(without_unload, 0.75)["evaluation"] == round(7 / 11.5, 4)
    assert cell_probabilities(EVAL, 0.3) is None                # no loo cell: uniform
    for bad in (-0.1, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="loo_weight"):
            cell_probabilities(names, bad)
    with pytest.raises(ValueError, match="no cell to draw"):
        cell_probabilities(LOO, 0.0)


def _env(names, loo_weight):
    tm = read_timing(DATA / "placeholder_timing_a.json", allow_placeholder=True)
    cfg = CellSchedulerConfig(timing_files=tuple(PH), allow_placeholder=True,
                              loo_weight=loo_weight)
    return CellSchedulerEnv(cfg, timings=[(n, tm) for n in names])


def test_the_default_draw_is_the_plans_draw_bit_for_bit():
    env = _env(EVAL + LOO, 1.0)
    for seed in range(1_000_000, 1_000_200):
        want = int(np.random.default_rng([seed, EPISODE_STREAM]).integers(len(EVAL + LOO)))
        assert env.draw_episode(seed)["cell"] == want


def test_a_weighted_draw_follows_its_shares():
    names = EVAL + LOO
    for w in (0.75, 0.5, 0.0, 2.0):
        env = _env(names, w)
        cells = [names[env.draw_episode(s)["cell"]] for s in range(1_000_000, 1_004_000)]
        ev_share = np.mean([not c.startswith("loo_") for c in cells])
        assert abs(ev_share - cell_shares(names, w)["evaluation"]) < 0.03, (w, ev_share)
        if w == 0.0:
            assert all(not c.startswith("loo_") for c in cells)
        assert len({c for c in cells if not c.startswith("loo_")}) == 7   # each eval cell drawn
        assert env.config.for_evaluation().loo_weight == w
        assert env.draw_episode(1_000_123) == env.draw_episode(1_000_123)   # a seed's function


# --- (b) the costly baselines' subsets -----------------------------------------------------------
def test_the_search_subsets_are_the_users_decision():
    """look32 25 per length, offline and look8 the plan's 100: decided by the user on 2026-12-11
    (readiness section 3 (b)), each line said so; no pending marker left."""
    assert ev.search_subsets() == {"look8": ev.SEARCH_SUBSET, "look32": 25,
                                   "offline": ev.SEARCH_SUBSET}
    text = ev.SEARCH_CONFIG.read_text()
    for p in ("look32", "offline"):
        line = next(x for x in text.splitlines() if x.strip().startswith(f"{p}:"))
        assert DECIDED in line
    assert PENDING not in text


def test_the_search_subsets_are_checked(tmp_path):
    f = tmp_path / "s.yaml"
    for bad, msg in (({"look8": 100, "look32": 50}, "names"),
                     ({"look8": 100, "look32": 0, "offline": 10}, "whole numbers"),
                     ({"look8": 100, "look32": 2.5, "offline": 10}, "whole numbers")):
        f.write_text(yaml.safe_dump({"search_subset": bad}))
        with pytest.raises(ValueError, match=msg):
            ev.search_subsets(f)
    f.write_text(yaml.safe_dump({"search_subset": {"look8": 100, "look32": 25, "offline": 50}}))
    assert ev.search_subsets(f) == {"look8": 100, "look32": 25, "offline": 50}
    shifts = ev.load_set("dev")["shifts"]
    idx = ev.search_index(shifts, ev.search_subsets(f))
    assert [len(idx[p]) for p in ev.SEARCHES] == [200, 50, 100]
    assert idx["look32"] == ev.subset(shifts, 25)


def test_each_search_plays_its_own_subset():
    """ev.run with one index per search: each search's summary on its own shifts (2 dev shifts,
    one PLACEHOLDER cell, S-45 only; a smoke, not a baseline)."""
    cells = ev.resolve_cells([], PH[:1], smoke=True)
    shifts = ev.load_set("dev")["shifts"]
    sh = [shifts[i] for i in ev.subset(shifts, 1)]              # one of each length
    res = ev.run(["svf-imm", "look8", "offline"], cells, ["s45"], sh,
                 search_index={"look8": [0], "offline": [0, 1]})
    got = res["s45"][cells[0].name]
    assert got["svf-imm"]["index"] == "all"
    assert got["look8"]["index"] == [0]
    assert got["offline"]["index"] == "all"                    # (every shift given: "all")
    assert len(got["offline"]["per_shift"]["jph"]) == 2


def test_the_baselines_read_the_subsets(tmp_path, capsys):
    bl = load_script(ROOT / "scripts" / "v43_baselines.py")
    f = tmp_path / "s.yaml"
    f.write_text(yaml.safe_dump({"search_subset": {"look8": 3, "look32": 1, "offline": 2}}))
    base = ["--smoke", "--timing-files", *PH, "--dry-run", "--out", str(tmp_path / "x.json")]
    bl.main([*base, "--search-config", str(f)])
    assert "{'look8': 3, 'look32': 1, 'offline': 2} shifts per length" in capsys.readouterr().out
    bl.main([*base, "--search-subset", "4"])
    assert "{'look8': 4, 'look32': 4, 'offline': 4} shifts per length" in capsys.readouterr().out
    f.write_text(yaml.safe_dump({"search_subset": {"look8": 3}}))
    with pytest.raises(SystemExit):
        bl.main([*base, "--search-config", str(f)])
    assert "search_subset names" in capsys.readouterr().err


# --- the preflight, against fixture cell locks ---------------------------------------------------
PF = None


def preflight_mod():
    global PF
    PF = PF or load_script(ROOT / "scripts" / "v43_train_preflight.py")
    return PF


def _fit(root: Path, cell: str, placeholder: bool = False, binding: bool = True) -> dict:
    d = json.loads((DATA / "placeholder_timing_a.json").read_text())
    d["name"] = f"fit of cell {cell} (test fixture)"
    d["observed"] = {"source": {"cell": cell, "binding": binding}}
    if placeholder:
        d["observed"]["placeholder"] = True
    f = root / "results" / "v42_cell" / f"visit_times_{cell}.json"
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps(d))
    return {"file": str(f.relative_to(root)),
            "sha256": hashlib.sha256(f.read_bytes()).hexdigest()[:16]}


def case_definitions(unload: str, base: dict | None = None) -> dict:
    """The tree's v4.2 cell definitions (or `base`) turned into one case of the unload, from
    either outcome's tree: "learned" (outcome A: the v4.2 cell, loo_pick and loo_place learn the
    unload; loo_unload is the v4.2 cell with it scripted); "scripted" (outcome B: no cell learns
    the unload, no loo_unload); "scripted_kept" (scripted, loo_unload still defined: the v4.2
    cell again). loo_unload sits between loo_pick and loo_place, the training configs' order."""
    defs = copy.deepcopy(REPO_DEFS if base is None else base)
    cells = defs["cells"]
    for k, c in cells.items():
        if unload == "learned" and k in ("v42", "loo_pick", "loo_place"):
            c["learned"] = [s for s in ("pick", "insertion", "door", "unload", "place")
                            if s in c["learned"] or s == "unload"]
        elif unload != "learned":
            c["learned"] = [s for s in c["learned"] if s != "unload"]
    rest = [k for k in cells if k != "loo_unload"]
    at = rest.index("loo_pick") + 1
    defs["cells"] = {k: cells[k] for k in rest[:at]}
    if unload in ("learned", "scripted_kept"):
        defs["cells"]["loo_unload"] = {
            "learned": [s for s in cells["v42"]["learned"] if s != "unload"],
            "about": "leave one out: the v4.2 cell with the unload scripted (C5)"}
    defs["cells"].update({k: cells[k] for k in rest[at:]})
    return defs


def make_lock(root: Path, unload: str = "learned", configs_name_loo_unload=None) -> dict:
    """A test's own v4.2 cell lock under `root`, the same from either outcome's tree: the
    definitions of the case (`case_definitions`), every cell's fit, the lock table (the
    unload's entry only if it is learned), and copies of the training configs naming
    loo_unload_seed0-2 if `configs_name_loo_unload` (default: if the case defines loo_unload;
    True with "scripted" is the state before the explicit edit)."""
    preflight_mod()
    defs = case_definitions(unload)
    locks = copy.deepcopy(REPO_LOCKS)
    locks.pop("unload", None)
    if unload == "learned":
        locks["unload"] = {"run": "runs/cell_unload_test_seed{seed}@final", "doc": "test",
                           "seeds": {s: ["0123456789abcdef", "fedcba9876543210"]
                                     for s in (0, 1, 2)}}
    cells = PF.expected_training_cells(defs)
    defs["cell_lock"] = {"visit_times": {c: _fit(root, c) for c in cells}}
    (root / "configs").mkdir(exist_ok=True)
    for f in (*PF.ENV_CONFIGS, "configs/v43_baselines.yaml"):
        shutil.copy(ROOT / f, root / f)
    if configs_name_loo_unload is None:
        configs_name_loo_unload = "loo_unload" in defs["cells"]
    set_loo_unload(root, configs_name_loo_unload)
    write_lock(root, defs, locks)
    return {"defs": defs, "locks": locks}


def set_loo_unload(root: Path, named: bool) -> None:
    """Both training configs under `root` with or without loo_unload_seed0-2, edited as text
    (comments and markers kept) the way the explicit edit is made: its one line, after the
    loo_pick line. Checked: the cell list is the config's own with exactly that change."""
    for f in preflight_mod().ENV_CONFIGS:
        p = root / f
        text = p.read_text()
        before = yaml.safe_load(text)["timing_cells"]
        others = [c for c in before if c not in LOO_UNLOAD]
        if named:
            at = others.index("loo_pick_seed2") + 1
            want = [*others[:at], *LOO_UNLOAD, *others[at:]]
        else:
            want = others
        if before == want:
            continue
        lines = [x for x in text.splitlines(keepends=True)
                 if x.lstrip().startswith("#") or "loo_unload_seed" not in x]
        if named:
            at = next(i for i, x in enumerate(lines) if "loo_pick_seed2," in x) + 1
            lines.insert(at, " " * 15 + ", ".join(LOO_UNLOAD) + ",\n")
        p.write_text("".join(lines))
        assert yaml.safe_load(p.read_text())["timing_cells"] == want, f


def write_lock(root: Path, defs: dict, locks: dict) -> None:
    (root / "configs" / "v42_cells.yaml").write_text(yaml.safe_dump(defs, sort_keys=False))
    (root / "configs" / "cell_locks.yaml").write_text(yaml.safe_dump(locks, sort_keys=False))


def run_pf(root: Path, capsys=None, **kw):
    pf = preflight_mod()
    rep = pf.preflight(root / "configs" / "v42_cells.yaml", root / "configs" / "cell_locks.yaml",
                       root, root / "runs", **kw)
    return rep


def drop_loo_unload(root: Path) -> None:
    """The explicit edit amendment 2 asks for: loo_unload's names out of both configs."""
    set_loo_unload(root, False)


@pytest.mark.parametrize("unload", ["learned", "scripted", "scripted_kept"])
def test_the_fixture_cases_are_the_same_from_either_tree(unload):
    """A case's definitions do not depend on the tree's outcome: each skill set as written
    here, and the case built again from the other outcome's definitions (this tree's turned
    into the other case) is identical."""
    want = {"learned": {"v42": ["pick", "insertion", "door", "unload", "place"],
                        "loo_pick": ["insertion", "door", "unload", "place"],
                        "loo_unload": ["pick", "insertion", "door", "place"],
                        "loo_place": ["pick", "insertion", "door", "unload"]},
            "scripted": {"v42": ["pick", "insertion", "door", "place"],
                         "loo_pick": ["insertion", "door", "place"],
                         "loo_place": ["pick", "insertion", "door"]}}
    s = want["scripted"]
    want["scripted_kept"] = {"v42": s["v42"], "loo_pick": s["loo_pick"],
                             "loo_unload": s["v42"], "loo_place": s["loo_place"]}
    defs = case_definitions(unload)
    got = {k: c["learned"] for k, c in defs["cells"].items()
           if k == "v42" or k.startswith("loo_")}
    assert got == want[unload] and list(got) == list(want[unload])
    assert defs["cells"]["fair"]["learned"] == [] and defs["cells"]["v41style"] == \
        REPO_DEFS["cells"]["v41style"]
    other = case_definitions("scripted" if OUTCOME == "A" else "learned")
    assert case_definitions(unload, base=other) == defs


def test_the_preflight_passes_a_complete_cell_lock(tmp_path, capsys):
    preflight_mod()
    make_lock(tmp_path)
    rep = run_pf(tmp_path)
    assert rep.problems == [], rep.problems
    notes = "\n".join(rep.notes)
    assert "visit times: 16 of 16 cells good" in notes
    assert "the env builds on 16 cells" in notes
    assert "evaluation cells 50.9 %, loo cells 49.1 %" in notes    # loo_weight 0.75
    assert "the dev set: digest 2d2b43967615" in notes
    warn = "\n".join(rep.warnings)
    assert "locked run directories not found" in warn     # physics only: a warning
    assert not any(PENDING in w for w in rep.warnings)     # all decided (2026-12-11)
    # through main: exit 0, and the JSON report
    out = tmp_path / "report.json"
    assert PF.main(["--cells-file", str(tmp_path / "configs" / "v42_cells.yaml"),
                    "--locks-file", str(tmp_path / "configs" / "cell_locks.yaml"),
                    "--root", str(tmp_path), "--json", str(out)]) == 0
    assert "READY for training" in capsys.readouterr().out
    assert json.loads(out.read_text())["ready"] is True


def test_the_preflight_names_every_missing_or_wrong_file(tmp_path):
    preflight_mod()
    lk = make_lock(tmp_path)
    vt = lk["defs"]["cell_lock"]["visit_times"]
    del vt["loo_place_seed1"]                                   # a loo cell's entry missing
    (tmp_path / vt["loo_pick_seed2"]["file"]).unlink()          # a file missing
    vt["v42_seed1"]["sha256"] = "0" * 16                        # not the cell lock's
    vt["fair"] = _fit(tmp_path, "fair", binding=False)          # non-binding shifts
    vt["v41style_seed0"] = _fit(tmp_path, "v41style_seed1")     # another cell's fit
    vt["v41style_seed0"]["file"] = vt["v41style_seed1"]["file"]
    vt["loo_unload_seed0"] = _fit(tmp_path, "loo_unload_seed0", placeholder=True)
    vt["extra_cell"] = {"file": "nowhere.json", "sha256": "0" * 16}
    write_lock(tmp_path, lk["defs"], lk["locks"])
    rep = run_pf(tmp_path)
    p = "\n".join(rep.problems)
    assert "loo_place_seed1: no visit times" in p
    assert "loo_pick_seed2: the cell lock's visit times" in p and "are missing" in p
    assert "v42_seed1:" in p and "is not the cell lock's" in p
    assert "fair:" in p and "non-binding" in p
    assert "v41style_seed0:" in p and "was fitted for 'v41style_seed1'" in p
    assert "loo_unload_seed0:" in p and "PLACEHOLDER" in p
    assert not any("the env builds" in n for n in rep.notes)    # not built on a bad lock
    assert any("extra_cell" in w for w in rep.warnings)


def test_the_preflight_with_the_unload_scripted_never_drops_it_silently(tmp_path):
    """Amendment 2: the v4.2 cell lock drops loo_unload. While the training configs still name
    loo_unload_seed0-2, the preflight refuses and says which explicit edit is due; after that
    edit it passes, at a different (printed) training mix."""
    preflight_mod()
    make_lock(tmp_path, unload="scripted", configs_name_loo_unload=True)   # before the edit
    rep = run_pf(tmp_path)
    p = "\n".join(rep.problems)
    assert "defines no loo_unload" in p and "explicit, committed edit" in p
    assert "configs/cell_scheduler_v1.yaml" in p and "configs/cell_scheduler_raw_v1.yaml" in p
    assert "missing [], not defined ['loo_unload_seed0', 'loo_unload_seed1'" in p
    assert any("SCRIPTED" in n for n in rep.notes)
    assert not any("unload is not locked" in x for x in rep.problems)   # scripted: no lock
    drop_loo_unload(tmp_path)
    rep = run_pf(tmp_path)
    assert rep.problems == [], rep.problems
    notes = "\n".join(rep.notes)
    assert "removed explicitly: consistent" in notes
    assert "the env builds on 13 cells" in notes
    assert "evaluation cells 60.9 %, loo cells 39.1 %" in notes    # 7 + 6 at loo_weight 0.75


def test_the_preflight_warns_when_a_loo_cell_is_the_v42_cell_again(tmp_path):
    preflight_mod()
    make_lock(tmp_path, unload="scripted_kept")
    rep = run_pf(tmp_path)
    assert rep.problems == [], rep.problems
    assert any("loo_unload learns exactly what the v4.2 cell learns" in w for w in rep.warnings)


def test_the_preflight_checks_the_skill_locks(tmp_path):
    preflight_mod()
    lk = make_lock(tmp_path)
    locks = copy.deepcopy(lk["locks"])
    del locks["unload"]
    del locks["door"]["seeds"][2]
    locks["pick"]["seeds"][1] = ["xyz", "0123456789abcdef"]
    locks["place"]["run"] = "runs/cell_place_r2_seed0@final"
    write_lock(tmp_path, lk["defs"], locks)
    p = "\n".join(run_pf(tmp_path).problems)
    assert "the unload is not locked" in p
    assert "the door's lock has no training seed [2]" in p
    assert "the pick's lock, seed 1" in p
    assert "the place's lock run" in p and "has no {seed}" in p


def test_the_preflight_checks_the_configs(tmp_path):
    preflight_mod()
    make_lock(tmp_path)
    p = tmp_path / "configs" / "cell_scheduler_v1.yaml"
    d = yaml.safe_load(p.read_text())
    d.update(timing_cells=d["timing_cells"][:7] + d["timing_cells"][10:], loo_weight=-1,
             timing_files=PH, allow_placeholder=True)
    p.write_text(yaml.safe_dump(d))
    probs = "\n".join(run_pf(tmp_path).problems)
    assert "missing ['loo_pick_seed0', 'loo_pick_seed1', 'loo_pick_seed2']" in probs
    assert "Timing files by path" in probs and "allow_placeholder" in probs
    assert "loo_weight -1" in probs


def test_a_training_config_that_cannot_be_read_is_a_problem_never_consistent(tmp_path):
    """With the unload scripted and loo_unload dropped: a training config that cannot be read
    must not let the preflight call loo_unload consistent, nor print a mix for that config."""
    preflight_mod()
    make_lock(tmp_path, unload="scripted", configs_name_loo_unload=True)
    drop_loo_unload(tmp_path)
    raw = tmp_path / "configs" / "cell_scheduler_raw_v1.yaml"
    raw.unlink()
    rep = run_pf(tmp_path)
    p, notes = "\n".join(rep.problems), "\n".join(rep.notes)
    assert "configs/cell_scheduler_raw_v1.yaml: the training config could not be read" in p
    assert "loo_unload: not defined, and ['configs/cell_scheduler_raw_v1.yaml'] could not" in p
    assert "NOT checked" in p
    assert "consistent" not in notes
    assert "cell_scheduler_raw_v1.yaml: training mix" not in notes
    assert "cell_scheduler_v1.yaml: training mix" in notes          # the one that was read
    raw.write_text("- not\n- a mapping\n")                            # read, but not a config
    rep = run_pf(tmp_path)
    assert any("raw_v1.yaml: the training config could not be read (not a mapping"
               in x for x in rep.problems)
    assert not any("consistent" in n for n in rep.notes)
    for f in PF.ENV_CONFIGS:                                         # none read: no mix at all
        (tmp_path / f).unlink(missing_ok=True)
    rep = run_pf(tmp_path)
    assert not any("training mix" in n or "consistent" in n for n in rep.notes)
    assert sum("the training config could not be read" in x for x in rep.problems) == 2
    assert any("NOT checked" in x for x in rep.problems)


def test_the_default_training_configs_come_from_this_repository_for_a_v42_tree(tmp_path,
                                                                                 capsys):
    """--root a v4.2 tree (the cell lock and the lock table, no v4.3 configs): the default
    training configs and pending decisions are this repository's, and a note says so; explicit
    --env-configs are read as given. The fixture lock is the tree's own outcome's case, since
    the training configs read are this repository's."""
    preflight_mod()
    make_lock(tmp_path, unload=TREE_CASE)                   # the tree's outcome: ready
    for f in (*PF.ENV_CONFIGS, "configs/v43_baselines.yaml"):
        (tmp_path / f).unlink()
    out = tmp_path / "report.json"
    args = ["--cells-file", str(tmp_path / "configs" / "v42_cells.yaml"),
            "--locks-file", str(tmp_path / "configs" / "cell_locks.yaml"),
            "--root", str(tmp_path), "--json", str(out)]
    assert PF.main(args) == 0, capsys.readouterr().out
    rep = json.loads(out.read_text())
    assert "read from this script's repository" in rep["notes"][0]
    assert any("cell_scheduler_v1.yaml: training mix loo_weight" in n for n in rep["notes"])
    assert not any(PENDING in w for w in rep["warnings"])   # this repository's: all decided
    # explicit --env-configs, absolute, elsewhere: read as given (here a bad mix)
    other = tmp_path / "elsewhere"
    other.mkdir()
    mine = []
    for f in PF.ENV_CONFIGS:
        d = yaml.safe_load((ROOT / f).read_text())
        d["loo_weight"] = -1
        (other / Path(f).name).write_text(yaml.safe_dump(d, sort_keys=False))
        mine.append(str(other / Path(f).name))
    capsys.readouterr()
    assert PF.main([*args, "--env-configs", *mine]) == 1
    o = capsys.readouterr().out
    assert "loo_weight -1" in o and "read from this script's repository" not in o
    # one default config present under --root: --root is read, the missing one a problem
    shutil.copy(ROOT / PF.ENV_CONFIGS[0], tmp_path / PF.ENV_CONFIGS[0])
    assert PF.main(args) == 1
    o = capsys.readouterr().out
    assert f"{PF.ENV_CONFIGS[1]}: the training config could not be read" in o


@pytest.mark.parametrize("outcome", ["A", "B"])
def test_the_tree_is_one_outcome_in_every_file(outcome):
    """The repository is in one outcome in every file it reads: A, the unload learned in the
    v4.2 cell, loo_unload defined and both training configs naming the 16 cells; B, no cell
    learning the unload, no unload in the lock table, no loo_unload defined, both configs naming
    the 13 cells (the explicit edit made). Each config's mix is that outcome's (loo_weight 0.75).
    The case of the other outcome is skipped, by name; a tree half way fails here."""
    if outcome != OUTCOME:
        pytest.skip(f"the tree is outcome {OUTCOME} (configs/v42_cells.yaml)")
    pf = preflight_mod()
    cells = REPO_DEFS["cells"]
    learns_unload = [k for k, c in cells.items() if "unload" in c["learned"]]
    if outcome == "A":
        assert learns_unload == ["v42", "loo_pick", "loo_place"]
        assert cells["loo_unload"]["learned"] == [s for s in cells["v42"]["learned"]
                                                  if s != "unload"]
    else:
        assert learns_unload == [] and "loo_unload" not in cells and "unload" not in REPO_LOCKS
    assert pf.expected_training_cells(REPO_DEFS) == OUTCOME_CELLS[outcome]
    for f in pf.ENV_CONFIGS:
        cfg = yaml.safe_load((ROOT / f).read_text())
        assert cfg["timing_cells"] == OUTCOME_CELLS[outcome], f
        assert cell_shares(cfg["timing_cells"], cfg["loo_weight"]) == OUTCOME_SHARES[outcome], f


def test_the_preflight_on_the_repository_today_says_what_is_missing(capsys):
    """The repository's own cell lock and configs, in the tree's outcome: every cell the
    training configs name (the definitions' cells) is named if the cell lock lacks it, and the
    unload's case is the tree's. Today (no cell lock, either outcome): NOT READY, exit 1."""
    pf = preflight_mod()
    rc = pf.main([])
    out = capsys.readouterr().out
    entries = (REPO_DEFS.get("cell_lock") or {}).get("visit_times") or {}
    named = []
    for f in pf.ENV_CONFIGS:
        named += [c for c in yaml.safe_load((ROOT / f).read_text())["timing_cells"]
                  if c not in named]
    assert named == pf.expected_training_cells(REPO_DEFS) == OUTCOME_CELLS[OUTCOME]
    for c in named:
        assert (f"{c}: no visit times" in out) == (c not in entries), c
    assert ("the v4.2 cell lock lists no visit times yet" in out) == (not entries)
    if not entries:
        assert rc == 1 and "NOT READY" in out
    assert {"A": "the unload is learned in the v4.2 cell",
            "B": "the unload is SCRIPTED in the v4.2 cell"}[OUTCOME] in out
    assert ("the unload is not locked" in out) == (OUTCOME == "A" and "unload" not in REPO_LOCKS)
    pct = OUTCOME_SHARES[OUTCOME]
    assert (f"evaluation cells {100 * pct['evaluation']:.1f} %, loo cells "
            f"{100 * pct['loo']:.1f} % of the shifts ({len(named)} cells)") in out


def test_the_preflight_checks_the_sets_without_opening_the_held_out_ones(tmp_path, monkeypatch):
    pf = preflight_mod()
    rep = pf.Report()
    pf.check_sets(ROOT, rep)
    assert rep.problems == [], rep.problems
    # a tampered dev set and no git: refused (the held-out files are not copied, never read)
    (tmp_path / "eval_sets").mkdir()
    dev = json.loads((ROOT / "eval_sets" / "scheduler_dev_v1.json").read_text())
    dev["shifts"][0]["n_modules"] = 31
    (tmp_path / "eval_sets" / "scheduler_dev_v1.json").write_text(json.dumps(dev))
    opened = []
    real = Path.read_text

    def spy(self, *a, **k):
        opened.append(self.name)
        return real(self, *a, **k)

    monkeypatch.setattr(Path, "read_text", spy)
    rep = pf.Report()
    pf.check_sets(tmp_path, rep)
    monkeypatch.undo()
    p = "\n".join(rep.problems)
    assert "the dev set" in p and "digest mismatch" in p
    assert "the final set" in p and "the stretch set" in p and "not tracked" in p
    assert not any("final" in n or "stretch" in n for n in opened)


# --- the throughput probe's refusals -------------------------------------------------------------
def test_the_throughput_probe_refuses(tmp_path, capsys):
    probe = load_script(ROOT / "probes" / "v43_throughput.py")
    for argv, msg in ((["--ppo-steps", "50001"], "at most 50,000"),
                      (["--runs-dir", str(ROOT / "runs")], "inside the repository's runs/"),
                      (["--runs-dir", str(ROOT / "runs" / "x")], "inside the repository's"),
                      (["--name", "cell_scheduler_r1_seed0"], "a round's name")):
        with pytest.raises(SystemExit):
            probe.main(["--runs-dir", str(tmp_path), *argv])
        assert msg in capsys.readouterr().err
    cfg = probe.probe_env_config()
    assert cfg.allow_placeholder and not cfg.timing_cells and cfg.timing_files == tuple(PH)
    base = CellSchedulerConfig.from_yaml(ROOT / "configs" / "cell_scheduler_v1.yaml")
    assert not base.allow_placeholder                       # the production config is untouched
    for k in ("scenarios", "modules", "false_fail", "timing_spread", "block_share", "loo_weight",
              "visit_features", "reward_scale", "skip_penalty", "invalid_penalty"):
        assert getattr(cfg, k) == getattr(base, k)
