"""v4.4 unload v2 plumbing (NOT pre-registered; the revision-2 proposal's option (a), PENDING the
user's decision): the new hand-off terms (reward.handoff_z_*, reward.twist) are inert at their
defaults, against the code before them.

The same fixed-seed rollouts under the base commit's code (v44-orch-work a67c056, before the
terms) and under this tree's, compared bit for bit: observations (float32 bytes), every reward and
reward term, the end flags, the info's keys, success and failure, and the whole outcome. Rollouts
(reset seeds 556001-556013, throwaway, outside v44_seeds' reserved ranges):
- B2's training env (configs/cell_unload_r3b2.yaml, the curriculum and the stretch camera on),
  random actions (556001-556002), and one held curriculum start (start_height -10 mm, 556003);
- B2 as evaluated, the speed-matched script on TA/TB/TC (556011-556013), random actions (556004);
- B2's training reward (the centring cost on) without the curriculum, the script on TA/TB/TC
  (556011-556013): the hand-off step's code path.
With this tree only, each term switched ON on the last three, against the base's same rollouts:
the observations and every step's reward identical but the hand-off's, which differs by exactly
the term (twist, with no free band so the script's small twists cost; z linear and z step with
the bound at -100 mm, always crossed), or the episode ends at the hand-off as "z_high" (terminate);
a bound never crossed adds only a 0.0 term.

Usage (the configs are read from this worktree's configs/, the same at both commits):
  git archive a67c056 | tar -x -C BASE && ln -s <repo>/external BASE/external
  PYTHONPATH=BASE/src   python probes/uv2_terms_inert.py record base.pkl
  PYTHONPATH=<tree>/src python probes/uv2_terms_inert.py record new.pkl
  python probes/uv2_terms_inert.py compare base.pkl new.pkl
"""
import pickle
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np

W = Path(__file__).resolve().parents[1]
SCRIPTED = ((556011, "TA"), (556012, "TB"), (556013, "TC"))


def rollout(env_cls, cfg, seed, actor, tester=None, start_height=None):
    env = env_cls(cfg)
    try:
        opts = {}
        if tester:
            opts["tester"] = tester
        if start_height is not None:
            opts["start_height"] = start_height
        obs, info0 = env.reset(seed=seed, options=opts or None)
        rng = np.random.default_rng(seed)
        act = actor(cfg) if actor else None
        if act is not None:
            act.reset()
        Obs, Rw, T, D, Inf = [obs.tobytes()], [], [], [], []
        while True:
            a = act(obs) if act is not None else rng.uniform(-1, 1, env.action_space.shape)
            obs, r, term, trunc, info = env.step(a)
            Obs.append(obs.tobytes())
            Rw.append(r)
            T.append(list(info["reward_terms"].items()))
            D.append((term, trunc))
            Inf.append((sorted(info), info["is_success"], info["failure"]))
            if term or trunc:
                break
        h = info.get("handoff")
        return {"obs": Obs, "rew": Rw, "terms": T, "done": D, "info": Inf,
                "reset_info": repr(sorted(info0)), "outcome": repr(info.get("outcome")),
                "handoff": h}
    finally:
        env.close()


def record(out):
    import polypanda
    from polypanda.environments.cell_unload import (
        CellUnloadConfig,
        CellUnloadEnv,
        ScriptedUnloadPolicy,
    )
    print("polypanda from", polypanda.__file__)
    B2 = CellUnloadConfig.from_yaml(W / "configs" / "cell_unload_r3b2.yaml")
    assert B2.reward.centre == 1.5 and B2.curriculum.enabled
    ev = B2.for_evaluation()
    trained_reward = replace(ev, reward=B2.reward)          # the centring cost on, no curriculum
    plans = [("train_rand", B2, s, None, None, None) for s in (556001, 556002)]
    plans += [("train_held", B2, 556003, None, None, -0.01)]
    plans += [("eval_script", ev, s, ScriptedUnloadPolicy, t, None) for s, t in SCRIPTED]
    plans += [("eval_rand", ev, 556004, None, None, None)]
    plans += [("reward_script", trained_reward, s, ScriptedUnloadPolicy, t, None)
              for s, t in SCRIPTED]
    new = hasattr(CellUnloadConfig().reward, "handoff_z_mode")
    if new:
        r = trained_reward.reward
        # (no free band, so the script's small twists still cost something to check)
        on = {"twist": dict(twist=1.5, twist_free_deg=0.0, twist_cap=3.0),
              "z_linear": dict(handoff_z_mode="linear", handoff_z=1.5, handoff_z_max_mm=-100.0,
                               handoff_z_cap=None),
              "z_step": dict(handoff_z_mode="step", handoff_z_penalty=2.0,
                             handoff_z_max_mm=-100.0),
              "z_terminate": dict(handoff_z_mode="terminate", handoff_z_penalty=2.0,
                                  handoff_z_max_mm=-100.0),
              "z_never": dict(handoff_z_mode="terminate", handoff_z_penalty=2.0,
                              handoff_z_max_mm=100.0)}
        for name, kw in on.items():
            cfg = replace(trained_reward, reward=replace(r, **kw))
            plans += [(f"on_{name}", cfg, s, ScriptedUnloadPolicy, t, None) for s, t in SCRIPTED]
        # the defaults, written out: the same config as B2's
        assert replace(B2, reward=replace(B2.reward, handoff_z_mode="off", twist=0.0)) == B2
        assert B2.for_evaluation() == replace(B2.for_evaluation(), reward=replace(
            B2.for_evaluation().reward, **on["twist"], **on["z_step"])).for_evaluation()
    res = {}
    for name, cfg, seed, actor, tester, h in plans:
        rr = rollout(CellUnloadEnv, cfg, seed, actor, tester, h)
        res[(name, seed)] = rr
        print(f"{name} seed {seed}: {len(rr['rew'])} steps, return {sum(rr['rew']):.6f}, "
              f"last terms {rr['terms'][-1]}, end {rr['info'][-1][1:]}, handoff {rr['handoff']}",
              flush=True)
    with open(out, "wb") as f:
        pickle.dump(res, f)


def same(a, b):
    return (a["obs"] == b["obs"] and a["rew"] == b["rew"] and a["terms"] == b["terms"]
            and a["done"] == b["done"] and a["info"] == b["info"] and a["outcome"] == b["outcome"]
            and a["reset_info"] == b["reset_info"])


def compare(base_p, new_p):
    with open(base_p, "rb") as f:
        base = pickle.load(f)
    with open(new_p, "rb") as f:
        new = pickle.load(f)
    ok = True

    def check(label, cond):
        nonlocal ok
        ok &= bool(cond)
        print(("PASS " if cond else "FAIL ") + label)

    for (name, seed), b in sorted(base.items()):
        check(f"base {name} {seed} == this tree's, bit for bit ({len(b['rew'])} steps, "
              f"end {b['info'][-1][1:]})", same(b, new[(name, seed)]))
    for (name, seed), n in sorted(new.items()):
        if not name.startswith("on_"):
            continue
        b = base[("reward_script", seed)]
        h = n["handoff"]
        last, blast = dict(n["terms"][-1]), dict(b["terms"][-1])
        head = (n["obs"][:-1] == b["obs"][:-1] and n["rew"][:-1] == b["rew"][:-1]
                and n["terms"][:-1] == b["terms"][:-1] and n["done"][:-1] == b["done"][:-1]
                and n["info"][:-1] == b["info"][:-1] and len(n["rew"]) == len(b["rew"]))
        if name == "on_twist":
            want = -min(3.0, 1.5 * max(0.0, abs(h["twist_deg"]) - 0.0))
            check(f"twist on, script {seed}: all but the hand-off identical; the hand-off's obs, "
                  f"outcome and end identical, its reward lower by exactly the twist term "
                  f"{want:.6f} (twist {h['twist_deg']:.4f} deg)",
                  head and n["obs"][-1] == b["obs"][-1] and n["outcome"] == b["outcome"]
                  and n["done"][-1] == b["done"][-1] and last.pop("twist") == want
                  and last == blast and n["rew"][-1] == sum([*blast.values(), want]))
        elif name in ("on_z_linear", "on_z_step"):
            want = (-1.5 * (h["z_mm"] + 100.0) if name == "on_z_linear" else -2.0)
            check(f"{name[3:]} on, script {seed}: all but the hand-off identical; its obs and "
                  f"outcome identical, its reward lower by exactly {want:.4f} (z {h['z_mm']:.3f} "
                  "mm)",
                  head and n["obs"][-1] == b["obs"][-1] and n["outcome"] == b["outcome"]
                  and last.pop("handoff_z") == want and last == blast
                  and n["rew"][-1] == sum([*blast.values(), want]))
        elif name == "on_z_terminate":
            ends = n["info"][-1]
            check(f"terminate on (always over), script {seed}: identical up to the hand-off, "
                  f"which ends there a failure 'z_high' without the finish move "
                  f"(end {ends[1:]}, base {b['info'][-1][1:]})",
                  head and n["done"][-1] == (True, False) and ends[1:] == (False, "z_high")
                  and "'failure': 'z_high'" in n["outcome"] and "success" not in last
                  and last.get("failure") == -5.0 and last.get("handoff_z") == -2.0
                  and n["obs"][-1] != b["obs"][-1])
        elif name == "on_z_never":
            check(f"terminate on (never over), script {seed}: identical but a 0.0 hand-off term "
                  "and the info's reading",
                  head and n["obs"][-1] == b["obs"][-1] and n["outcome"] == b["outcome"]
                  and last.pop("handoff_z") == 0.0 and last == blast
                  and n["rew"][-1] == b["rew"][-1] and n["done"][-1] == b["done"][-1])
    print("ALL PASS" if ok else "SOME FAIL")
    return ok


if __name__ == "__main__":
    if sys.argv[1] == "record":
        record(sys.argv[2])
    else:
        sys.exit(0 if compare(sys.argv[2], sys.argv[3]) else 1)
