"""v4.2 unload round 3 (docs/v4_2_unload_r3.md section 6): the centring cost is inert when off.

The same fixed-seed rollouts under 0713235's code (round 3's rule commit, src identical to round
2's 468545b) and under this tree's, compared bit for bit (observations, every reward and reward
term, the end flags and the outcome):
- round 2's training env (curriculum on), random actions, reset seeds 11-13;
- round 2's evaluated env, the speed-matched script on TA/TB/TC (reset seeds 21-23), and random
  actions (41-42);
- with this tree only: B's training env with the cost switched off, B's evaluated env, and B as
  trained (the cost on), which must differ from round 2's only by a "centre" term on the step
  the finish move runs.
The amendment of 2026-12-10 (section 7) added `grip_belief_mm` to the outcome (a read at the
grip); the outcome is compared with that key set aside, and every other key bit for bit.

Usage (the configs are read from this worktree's configs/, the same at both commits):
  git archive 0713235 | tar -x -C BASE && ln -s <repo>/external BASE/external
  PYTHONPATH=BASE/src  python probes/ur3_centre_inert.py record base.pkl
  PYTHONPATH=<tree>/src python probes/ur3_centre_inert.py record new.pkl
  python probes/ur3_centre_inert.py compare base.pkl new.pkl
"""
import pickle
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np

W = Path(__file__).resolve().parents[1]


def rollout(env_cls, cfg, seed, actor, tester=None):
    env = env_cls(cfg)
    try:
        obs, _ = env.reset(seed=seed, options={"tester": tester} if tester else None)
        rng = np.random.default_rng(seed)
        act = actor(cfg) if actor else None
        if act is not None:
            act.reset()
        O, Rw, T, D = [obs.copy()], [], [], []
        while True:
            a = act(obs) if act is not None else rng.uniform(-1, 1, env.action_space.shape)
            obs, r, term, trunc, info = env.step(a)
            O.append(obs.copy())
            Rw.append(r)
            T.append(sorted(info["reward_terms"].items()))
            D.append((term, trunc))
            if term or trunc:
                break
        cost = None
        if hasattr(env, "centre_cost") and info.get("outcome") and info["outcome"].get("held"):
            cost = env.centre_cost()
        out = dict(info.get("outcome") or {})
        belief = out.pop("grip_belief_mm", None)
        return {"obs": np.asarray(O), "rew": Rw, "terms": T, "done": D,
                "outcome": repr(out), "belief": belief, "cost": cost}
    finally:
        env.close()


def record(out):
    import polypanda
    from polypanda.environments.cell_unload import (CellUnloadConfig, CellUnloadEnv,
                                                    ScriptedUnloadPolicy)
    print("polypanda from", polypanda.__file__)
    P2 = CellUnloadConfig.from_yaml(W / "configs" / "cell_unload_r2p2.yaml")
    scripted = ((21, "TA"), (22, "TB"), (23, "TC"))
    plans = [("train_rand", P2, s, None, None) for s in (11, 12, 13)]
    plans += [("eval_script", P2.for_evaluation(), s, ScriptedUnloadPolicy, t) for s, t in scripted]
    plans += [("eval_rand", P2.for_evaluation(), s, None, None) for s in (41, 42)]
    if hasattr(CellUnloadConfig().reward, "centre"):
        B = CellUnloadConfig.from_yaml(W / "configs" / "cell_unload_r3b.yaml")
        assert B.reward.centre == 1.0
        off = {"centre": 0.0}
        if hasattr(B.reward, "centre_x"):       # (the amendment's fields)
            off.update(centre_x=None, centre_free_x_mm=None, centre_x_belief=False)
        Boff = replace(B, reward=replace(B.reward, **off))
        assert Boff == P2
        Bon_script = replace(B.for_evaluation(), reward=B.reward)   # the cost on, no curriculum
        assert Bon_script.reward.centre == 1.0 and not Bon_script.curriculum.enabled
        plans += [("B_off_train_rand", Boff, s, None, None) for s in (11, 12, 13)]
        plans += [("B_eval_script", B.for_evaluation(), s, ScriptedUnloadPolicy, t)
                  for s, t in scripted]
        plans += [("B_eval_rand", B.for_evaluation(), s, None, None) for s in (41, 42)]
        plans += [("B_on_train_rand", B, s, None, None) for s in (11, 12, 13)]
        plans += [("B_on_script", Bon_script, s, ScriptedUnloadPolicy, t) for s, t in scripted]
    res = {}
    for name, cfg, seed, actor, tester in plans:
        r = rollout(CellUnloadEnv, cfg, seed, actor, tester)
        res[(name, seed)] = r
        print(f"{name} seed {seed}: {len(r['rew'])} steps, return {sum(r['rew']):.6f}, "
              f"last terms {r['terms'][-1]}, cost {r['cost']}, grip belief {r['belief']}",
              flush=True)
    with open(out, "wb") as f:
        pickle.dump(res, f)


def same(a, b):
    return (np.array_equal(a["obs"], b["obs"]) and a["rew"] == b["rew"] and a["terms"] == b["terms"]
            and a["done"] == b["done"] and a["outcome"] == b["outcome"])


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

    alias = {"train_rand": "B_off_train_rand", "eval_script": "B_eval_script",
             "eval_rand": "B_eval_rand"}
    for (name, seed), b in sorted(base.items()):
        check(f"0713235 {name} {seed} == this tree's same rollout ({len(b['rew'])} steps)",
              same(b, new[(name, seed)]))
        check(f"0713235 {name} {seed} == this tree's {alias[name]} {seed}",
              same(b, new[(alias[name], seed)]))
    for (name, seed), n in sorted(new.items()):
        if name == "B_on_train_rand":
            b = base[("train_rand", seed)]
            reached = any("centre" in dict(t) for t in n["terms"])
            check(f"B as trained, random {seed}: obs and outcome identical to 0713235's, rewards "
                  f"identical but a centre term at a hand-off (hand-off reached: {reached})",
                  np.array_equal(n["obs"], b["obs"]) and n["outcome"] == b["outcome"]
                  and all(rn == rb or "centre" in dict(tn)
                          for rn, rb, tn in zip(n["rew"], b["rew"], n["terms"], strict=True)))
        if name == "B_on_script":
            b = base[("eval_script", seed)]
            last = dict(n["terms"][-1])
            check(f"B's cost on, script {seed}: obs and outcome identical, rewards identical but "
                  f"the last, lower by exactly the cost {n['cost']:.4f} (centre {last.get('centre')})",
                  np.array_equal(n["obs"], b["obs"]) and n["outcome"] == b["outcome"]
                  and n["rew"][:-1] == b["rew"][:-1]
                  and abs(n["rew"][-1] - (b["rew"][-1] - n["cost"])) < 1e-12
                  and all("centre" not in dict(t) for t in n["terms"][:-1]))
    print("ALL PASS" if ok else "SOME FAIL")
    return ok


if __name__ == "__main__":
    if sys.argv[1] == "record":
        record(sys.argv[2])
    else:
        sys.exit(0 if compare(sys.argv[2], sys.argv[3]) else 1)
