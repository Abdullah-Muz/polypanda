"""v4.2 presentation env: the speed-matched scripted presentation under candidate stretch
widenings of the module's place in the hand (docs/v4_2_present_env.md section 7), on the
training pool's first hand-offs in order (a training stream, not an evaluation set), judged by
the rendered rule as evaluated.

  MUJOCO_GL=egl uv run python probes/pp_stretch.py --n 100 --out <json>
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from evaluate_cell_present import SEED, make_env  # noqa: E402

from polypanda.environments.cell_present import ScriptedPresentPolicy  # noqa: E402
from polypanda.evaluation.cell_present import run_actor, summary  # noqa: E402

VARIANTS = {
    "none": {},
    "shift2_tilt1": {"hand_shift": 0.002, "hand_tilt": 1.0, "belief_follows": True},
    "shift4_tilt2": {"hand_shift": 0.004, "hand_tilt": 2.0, "belief_follows": True},
    "shift4_tilt2_unseen": {"hand_shift": 0.004, "hand_tilt": 2.0, "belief_follows": False},
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--variants", nargs="+", default=list(VARIANTS))
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    res = {}
    for name in a.variants:
        env = make_env(None, True, **VARIANTS[name])
        pol = ScriptedPresentPolicy(env)
        rng = np.random.default_rng([SEED, 2])
        rows, t0 = [], time.time()
        for k in range(a.n):
            ep = env.draw_episode(rng)
            ep["handoff"] = env.pool[k]
            out = run_actor(env, pol, ep, int(rng.integers(2**31)))
            rows.append({"k": k, "shift_mm": [1000 * x for x in ep["shift"]], "tilt": ep["tilt"],
                         **{key: out.get(key) for key in (
                             "success", "failure", "time_s", "premise", "label_proxy",
                             "label_render", "white", "capture_speed")},
                         "view": out.get("view")})
        env.line.close()
        s = summary(rows)
        s["failures"] = dict(Counter(r["failure"] for r in rows if r["failure"]))
        res[name] = {"variant": VARIANTS[name], "summary": s, "rows": rows}
        print(name, json.dumps(s), f"{time.time() - t0:.0f}s", flush=True)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
