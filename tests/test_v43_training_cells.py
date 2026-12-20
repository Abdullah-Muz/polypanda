"""v4.3: the training cells (docs/v4_3_plan.md section 13, five build choices of 2026-12-10, 3):
the leave-one-out cells' fits join the training cells, for training only. The training configs
list the seven evaluation cells and every leave-one-out cell the v4.2 cell defines, per training
seed; building the env needs each one's cell-lock entry. A leave-one-out cell the v4.2 cell does
not define (the unload's, if it stays scripted) must be removed from the configs explicitly:
these tests fail on any mismatch, so nothing is dropped or added silently."""

import hashlib
import json
from pathlib import Path

import pytest
import yaml

from polypanda.environments.cell_scheduler import CellSchedulerConfig, CellSchedulerEnv
from polypanda.evaluation import v42_cell as vc
from polypanda.scheduling.cell_timings import CellLockMissing, cell_lock_files

ROOT = Path(__file__).resolve().parents[1]
# the planned evaluation cells (decision 8): training also sees the leave-one-out cells
EVAL_CELLS = ("fair", "v42_seed0", "v42_seed1", "v42_seed2", "v41style_seed0", "v41style_seed1",
              "v41style_seed2")
DATA = ROOT / "tests" / "data"


def loo_cells() -> list[str]:
    d = vc.DEFINITIONS
    return [f"{k}_seed{s}" for k in d["cells"] if k.startswith("loo_") for s in d["policy_seeds"]]


@pytest.mark.parametrize("name", ["cell_scheduler_v1.yaml", "cell_scheduler_raw_v1.yaml"])
def test_the_training_cells_are_the_evaluation_cells_and_every_defined_loo_cell(name):
    cells = yaml.safe_load((ROOT / "configs" / name).read_text())["timing_cells"]
    assert cells[:7] == list(EVAL_CELLS)
    assert sorted(cells[7:]) == sorted(loo_cells())
    assert len(set(cells)) == len(cells)


def _entry(tmp: Path, cell: str) -> dict:
    d = json.loads((DATA / "placeholder_timing_a.json").read_text())
    d["name"] = f"fit of cell {cell} (test)"
    d["observed"] = {"source": {"cell": cell, "binding": True}}
    f = tmp / "results" / f"{cell}.json"
    f.parent.mkdir(exist_ok=True)
    f.write_text(json.dumps(d))
    return {"file": f"results/{cell}.json",
            "sha256": hashlib.sha256(f.read_bytes()).hexdigest()[:16]}


def test_building_needs_every_loo_cells_entry_too(tmp_path, monkeypatch):
    """A cell lock (a test's own) with only the seven evaluation cells refuses the training
    cells, naming the missing leave-one-out cells; with every cell it resolves them all. The
    repository's own cell lock: from the cell lock commit on, it has every training cell and the
    env builds on them; the state before it is checked with the cell lock emptied."""
    cfg = CellSchedulerConfig.from_yaml(ROOT / "configs" / "cell_scheduler_v1.yaml")
    defs = {"cell_lock": {"visit_times": {c: _entry(tmp_path, c) for c in EVAL_CELLS}}}
    with pytest.raises(CellLockMissing, match="loo_pick_seed0: no visit times"):
        cell_lock_files(cfg.timing_cells, defs, tmp_path)
    for c in loo_cells():
        defs["cell_lock"]["visit_times"][c] = _entry(tmp_path, c)
    got = cell_lock_files(cfg.timing_cells, defs, tmp_path)
    assert list(got) == list(cfg.timing_cells)
    if vc.visit_times_lock("fair") is not None:          # (the cell lock commit and after)
        assert list(cell_lock_files(cfg.timing_cells)) == list(cfg.timing_cells)
        assert CellSchedulerEnv(cfg).cell_names == list(cfg.timing_cells)
    monkeypatch.setattr(vc, "DEFINITIONS", vc.DEFINITIONS | {"cell_lock": {"visit_times": {}}})
    with pytest.raises(CellLockMissing):
        CellSchedulerEnv(cfg)          # (the repository's own cell lock listing nothing)
