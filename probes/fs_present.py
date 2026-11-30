"""v4.2 speed-matched scripts: the presentation to the vision camera under the shared speed
limits, at each speed setting (docs/v4_2_fair_baselines.md).

The fair baselines' presentation (probes/bl_present.py, docs/v4_2_baselines.md section 5): a
real unload's hand-over (fs_chain.py run with `--state`: the module's pose in the hand and the
cell's belief of it, from the compliant camera-aimed unload with the stiffer grasp), put in the
dressed test cell's hand at its tester's stop; then TestCellController.present with realistic
sensing, **under the proposed speed limits** (its profiles, the governor, and the capture limit:
the image waits until the hand is slower than 0.02 m/s, `capture_wait`), at each setting
(`--settings`; the controller's `fast_scripts`); then the cell's `look("vision")` with its imaging
noise, and a clean image. Time: from the tester's stop to the image (the drive to the vision stop,
the swing and wrist turn, the stop, the capture wait). Each setting from the same hand-over
(paired); `--state-of`: which setting's unload hand-over to use (default each setting its own,
when the chain ran it, else "today"'s).
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
from bl_present import StiffPresenter
from fs_common import LIMIT, dump, setting

from polypanda.control.cell_actors import hand_speed
from polypanda.control.sensing import InHand
from polypanda.control.test_cell import TestCellController


class LimitedPresenter(StiffPresenter):
    def __init__(self, torquescale: float, names: list[str]) -> None:
        super().__init__(torquescale)
        self.ctls = {n: TestCellController(self.cell, door="line_camera", seed=0,
                                           sensing="realistic", speed_limit=LIMIT,
                                           fast_scripts=setting(n) or False)
                     for n in names}

    def setup_state(self, tester: str, s: dict) -> None:
        gov, self.ctl.governor = self.ctl.governor, None    # (the set-up is not governed)
        try:
            super().setup_state(tester, s)
        finally:
            self.ctl.governor = gov
        gov.reset(self.ctl.q_cmd)
        gov.engaged = 0

    def present_timed(self, name: str, tester: str, s: dict) -> dict:
        """The presentation and its capture wait, timed; then StiffPresenter's images."""
        self.ctl = self.ctls[name]
        self.setup_state(tester, s)
        ctl = self.ctl
        ctl.in_hand[self.part.body] = InHand(np.asarray(s["belief_offset"]), s["belief_rib"])
        d = self.cell.data
        t0 = float(d.time)
        turn, held = ctl.present(self.part)
        t_present = float(d.time) - t0
        waited = ctl.capture_wait()
        t1 = float(d.time)
        v_tcp = hand_speed(ctl)
        v_label, _ = self.label_speed()
        noisy = ctl.look("vision")
        from polypanda.perception.inspection import ImagingNoise, inspect
        clean = inspect(ImagingNoise.none().apply(self.cell.camera_image("vision"), None))
        return {"label_seen": bool(noisy.label and not held), "white": round(noisy.white, 4),
                "label_seen_clean": bool(clean.label), "front_held": bool(held),
                "wrist_turn_deg": round(float(np.degrees(turn)), 2),
                "time_s": round(t1 - t0, 2), "time_present_s": round(t_present, 2),
                "capture_wait_s": waited, "v_tcp_capture_mm_s": round(v_tcp * 1000, 2),
                "v_label_capture_mm_s": round(v_label * 1000, 3),
                "governed_steps": ctl.governor.engaged,
                "still_held": bool(self.cell.attached(self.part))}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--chain", nargs="+", required=True)
    ap.add_argument("--n", type=int, default=40)
    ap.add_argument("--settings", nargs="+", default=["today", "A", "B", "C"])
    ap.add_argument("--state-of", help="the setting whose unload hand-over every setting uses")
    ap.add_argument("--torquescale", type=float, default=5.0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    rows_in = [r for p in a.chain for r in json.loads(Path(p).read_text())["rows"]]
    pr = LimitedPresenter(a.torquescale, a.settings)
    rows, t0 = [], time.time()
    for r in rows_in:
        if len(rows) >= a.n:
            break
        row = {"i": r["i"], "tester": r["tester"], "by": {}}
        for name in a.settings:
            src = a.state_of or (name if name in r["by"] else "today")
            st = r["by"].get(src, {}).get("state")
            if st is None or st["belief_offset"] is None or not r["by"][src]["unload"]["cleared"]:
                continue
            row["by"][name] = {"state_of": src, **pr.present_timed(name, r["tester"], st)}
        if not row["by"]:
            continue
        rows.append(row)
        print(r["i"], r["tester"], " | ".join(
            f"{k}: {v['label_seen']} {v['time_s']}s w{v['capture_wait_s']} "
            f"{v['v_tcp_capture_mm_s']}mm/s" for k, v in row["by"].items()),
            f"{time.time() - t0:.0f}s", flush=True)
    pr.cell.close()
    dump(a.out, {"torquescale": a.torquescale,
                 "settings": {k: (None if setting(k) is None else setting(k).__dict__)
                              for k in a.settings}, "rows": rows})


if __name__ == "__main__":
    main()
