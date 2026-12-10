"""v4.3: the full-process video's recorder (visualization/cell_video.py), scaffolding only: its
captions say what is learned and what is scripted (amendment 1: the presentation is scripted),
and a tiny smoke clip of the start of a shift, recorded without changing the shift."""

import os
from types import SimpleNamespace

import numpy as np
import pytest

from polypanda.control.test_cell import TestCellController
from polypanda.simulation.test_cell import TestCell, cell_config, draw_truths, planned_testers
from polypanda.visualization.cell_video import CellRecorder, caption_of, captioned

EXACT = pytest.mark.skipif(os.environ.get("CI") == "true" or os.environ.get("MUJOCO_GL") != "egl",
                           reason="exact floating point of the project's WSL machine, MUJOCO_GL "
                                  "egl (off-screen rendering)")


def _stub(**actors):
    names = {"pick": "script", "unload": "compliant", "present": "script", "place": "script",
             "insertion": "search", "door": "feel_v2"} | actors
    kinds = {"TA": "lid", "TB": "drawer", "TC": "pneumatic"}
    return SimpleNamespace(
        slot_actor=lambda s: SimpleNamespace(name=names[s]),
        cell=SimpleNamespace(spots={k: SimpleNamespace(kind=v) for k, v in kinds.items()}))


def test_captions_say_learned_or_scripted_and_the_presentation_is_scripted():
    ctl = _stub(pick="run:runs/cell_pick_r3_seed0@final", insertion="run:runs/ins@final",
                door="run:runs/door@final", unload="run:runs/u@final",
                place="run:runs/cell_place_r2_seed0@final")
    assert caption_of(ctl, "fetch", "TA") == "LEARNED (PPO): pick off the conveyor (TA)"
    assert caption_of(ctl, "insert", "TB").startswith("LEARNED (PPO): insertion")
    assert caption_of(ctl, "open", "TA") == "LEARNED (PPO): door (TA)"
    assert caption_of(ctl, "open", "TC") == "cell signal: pneumatic lid open (TC)"
    assert caption_of(ctl, "sort", None) == "LEARNED (PPO): place (sort)"
    assert caption_of(ctl, "vision", "TA") == ("SCRIPTED: presentation to the vision camera "
                                               "(the learned one was stopped, v4.2) (TA)")
    assert caption_of(ctl, "drive", "TB") == "SCRIPTED: rail drive to TB"
    assert caption_of(_stub(), "fetch", "TA") == "SCRIPTED: pick off the conveyor (TA)"
    img = captioned(np.zeros((90, 160, 3), np.uint8), ["SCRIPTED: x"])
    assert img.shape == (90, 160, 3) and img.any()


def _shift(record: bool):
    cell = TestCell.build(cell_config(dressing=False, testers=planned_testers()))
    try:
        ctl = TestCellController(cell, seed=4)
        rec = CellRecorder(ctl, every=10, width=160, height=90)
        truths = draw_truths(1, 4, 0.05, 0.03, 0.04)
        if record:
            with rec.attached():
                ctl.run_shift(truths, seed=4, max_time=12.0)
        else:
            ctl.run_shift(truths, seed=4, max_time=12.0)
        return ctl, rec, [r.as_dict() for r in ctl.records]
    finally:
        cell.close()


@EXACT
def test_a_smoke_clip_is_recorded_without_changing_the_shift():
    """12 s of a 1-module shift (a few dozen 160 x 90 frames): captioned frames, and the shift's
    logs exactly as without the recorder."""
    plain, _, recs0 = _shift(False)
    ctl, rec, recs1 = _shift(True)
    assert recs1 == recs0
    assert ctl.activities == plain.activities and ctl.timeline == plain.timeline
    assert float(ctl.d.time) == float(plain.d.time)
    np.testing.assert_array_equal(ctl.d.qpos, plain.d.qpos)
    assert len(rec.frames) >= 20 and rec.frames[0].shape == (90, 160, 3)
    assert len({f.tobytes() for f in rec.frames}) > 1                      # (it moves)
    assert any(lb.startswith("SCRIPTED: rail drive") for lb in rec.labels)
    assert any("pick off the conveyor" in lb or "door" in lb for lb in rec.labels)
    assert "doing" not in ctl.__dict__ and "_tick" not in ctl.__dict__     # (detached)
