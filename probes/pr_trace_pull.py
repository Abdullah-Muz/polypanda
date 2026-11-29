"""v4.2 probe 1 diagnostic: the scripted pull traced control step by step (episodes 0 and 1, truth aim)."""
import sys

import numpy as np

sys.path.insert(0, "/home/fwdev/projects/polypanda_probes/probes")
import pr_extract as P
from pr_common import tilt_deg

from polypanda.environments.insertion import InsertionConfig, InsertionEnv

env = InsertionEnv(InsertionConfig(pick_pool=P.POOL))
for i in (0, 1):
    ep = env.draw_episode(np.random.default_rng([P.SEED, i, 0]))
    P.seated_start(env, ep, np.random.default_rng([P.SEED, i, 1]))
    w = P.Watch(env)
    d = env.data; hand = env.model.body("hand").id
    rows = []
    def ctlhook():
        w.control()
        if w.phase in ("grip", "pull", "carry") and env.line.attached(env.part):
            pred = d.xpos[hand] + d.xmat[hand].reshape(3,3) @ w.rel if w.rel is not None else d.xpos[env.part.body]
            tcp = d.site_xpos[env.arm.tcp_site]
            rows.append((w.phase, round(float(d.time),2), round(tcp[0]*1000,2), round(tcp[1]*1000,2), round(tcp[2]*1000,1),
                         round(env.part_height_over_rim()*1000,2), round(tilt_deg(d, env.part.body),2),
                         round(w._last,1), round(float(np.linalg.norm(d.xpos[env.part.body]-pred))*1000,2),
                         np.round(env.external_force()[0],1).tolist()))
    env.ctl.physics_hook, env.ctl.control_hook = w.physics, ctlhook
    un = P.unload(env, ep, "truth", "script", np.random.default_rng([P.SEED, i, 2]), w)
    print(ep["tester"], un["peak"], un["max_tilt"])
    print("phase t tcpx tcpy tcpz h_over_rim tilt nestF stretch Fext")
    for r in rows[:60]:
        print(*r)
