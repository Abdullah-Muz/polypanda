"""v4.2 probe 1 diagnostic: the drawer (TB) module's tilt in the hand after the unload, re-measured after 1 s of settling."""
import sys

import numpy as np

sys.path.insert(0, "/home/fwdev/projects/polypanda_probes/probes")
import pr_extract as P
from pr_common import tilt_deg

from polypanda.environments.insertion import InsertionConfig, InsertionEnv

env = InsertionEnv(InsertionConfig(pick_pool=P.POOL))
d = env.data; hand = env.model.body("hand").id
n = 0
for i in range(40):
    ep = env.draw_episode(np.random.default_rng([P.SEED, i, 0]))
    if ep["tester"] != "TB": continue
    for pull in ("compliant", "script"):
        P.seated_start(env, ep, np.random.default_rng([P.SEED, i, 1]))
        w = P.Watch(env); env.ctl.physics_hook, env.ctl.control_hook = w.physics, w.control
        un = P.unload(env, ep, "camera", pull, np.random.default_rng([P.SEED, i, 2]), w)
        env.ctl.physics_hook = env.ctl.control_hook = None
        t_end = tilt_deg(d, env.part.body)
        Rh = d.xmat[hand].reshape(3, 3)
        hand_tilt = float(np.degrees(np.arccos(np.clip(-Rh[2, 2], -1, 1))))
        env.ctl.step(20)
        Rh = d.xmat[hand].reshape(3, 3); Rm = d.xmat[env.part.body].reshape(3, 3)
        rel = Rh.T @ Rm
        # module z vs hand -z (hand points down)
        in_hand = float(np.degrees(np.arccos(np.clip(abs(Rm[:, 2] @ -Rh[:, 2]), -1, 1))))
        print(i, pull, "tilt end", round(t_end, 2), "hand tilt end", round(hand_tilt, 2),
              "| after 1 s: module", round(tilt_deg(d, env.part.body), 2), "in hand", round(in_hand, 2))
    n += 1
    if n >= 5: break
