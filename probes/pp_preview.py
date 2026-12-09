"""v4.2 presentation env: the speed-matched scripted presentation (the actor V1/V2 pair with) on
set-like streams drawn exactly as the proposed sets would be (scripts/make_cell_present_sets.py
--preview: seed 20261278, not a set's; the training pool's hand-offs 300-399, the k-th episode on
the k-th; each episode its own imaging-noise seed), judged as evaluated (the rendered rule and
the premise). docs/v4_2_present_env.md section 9. Never an evaluation set.

Variants (the same 100 hand-offs and noise seeds in each):
  dev             the cell's distribution (dev and final as proposed)
  stretch         the proposed stretch: shifted up to 4 mm along the pads and in height, tilted up
                  to 2 deg about the closing axis, the cell's belief moving with it
  stretch_half    the same draws halved (2 mm, 1 deg)
  stretch_unseen  the proposed stretch's draws, the cell's belief NOT moving with them
  full_limits     dev, the script's moves at the full shared limits (FastScripts present 1.0
                  instead of 0.95): how much of the 0.5 s bar faster moves alone could give

  MUJOCO_GL=egl uv run python probes/pp_preview.py --variant dev --out <json>
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from make_cell_present_sets import STRETCH, preview  # noqa: E402

from polypanda.environments.cell_present import (  # noqa: E402
    DEFAULT_POOL,
    CellPresentConfig,
    CellPresentEnv,
    ScriptedPresentPolicy,
)
from polypanda.evaluation.cell_present import run_actor, summary  # noqa: E402

SEED, START = 20261278, 300
VARIANTS = ("dev", "stretch", "stretch_half", "stretch_unseen", "full_limits")


class FullLimitsScript(ScriptedPresentPolicy):
    """The speed-matched script with its presentation moves at the full shared limits."""

    def __init__(self, env) -> None:
        super().__init__(env)
        self.fast = replace(self.fast, present=1.0)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", choices=VARIANTS, required=True)
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    stretch = a.variant.startswith("stretch")
    eps = preview(SEED, a.n, stretch, DEFAULT_POOL, START)["episodes"]
    if a.variant == "stretch_half":
        for ep in eps:
            ep["shift"] = [x / 2 for x in ep["shift"]]
            ep["tilt"] = ep["tilt"] / 2
    cfg = CellPresentConfig(fast_scripts=True).for_evaluation()
    if stretch:
        v = replace(cfg.variation, **STRETCH)
        if a.variant == "stretch_unseen":
            v = replace(v, belief_follows=False)
        cfg = replace(cfg, variation=v)
    env = CellPresentEnv(cfg)
    pol = (FullLimitsScript if a.variant == "full_limits" else ScriptedPresentPolicy)(env)
    rows, t0 = [], time.time()
    for k, ep in enumerate(eps):
        out = run_actor(env, pol, ep, ep["noise_seed"])
        rows.append({"k": k, "tester": ep["handoff"]["tester"],
                     "shift_mm": [round(1000 * x, 3) for x in ep["shift"]],
                     "tilt": round(ep["tilt"], 3),
                     **{key: out.get(key) for key in (
                         "success", "failure", "time_s", "drive_s", "premise", "label_proxy",
                         "label_render", "white", "capture_speed", "capture_wait_s",
                         "front_held")},
                     "view": out.get("view")})
        if k % 25 == 0:
            print(a.variant, k, f"{time.time() - t0:.0f}s", flush=True)
    env.line.close()
    s = summary(rows)
    views = [r["view"] for r in rows if r["view"]]
    uv = np.array([v["label_uv"] for v in views])
    s["front_min"] = min(v["front"] for v in views)
    s["label_uv_abs_max"] = [round(float(x), 3) for x in np.abs(uv).max(0)]
    s["face_deg_max"] = round(max(v["face_deg"] for v in views), 2)
    s["testers"] = {t: sum(r["tester"] == t for r in rows) for t in ("TA", "TB", "TC")}
    s["wall_s"] = round(time.time() - t0, 1)
    res = {"variant": a.variant, "seed": SEED, "pool": DEFAULT_POOL, "pool_start": START,
           "stretch": STRETCH if stretch else None, "summary": s, "rows": rows}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=1))
    print(json.dumps(s), flush=True)


if __name__ == "__main__":
    main()
