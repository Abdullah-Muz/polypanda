"""v4.2 unload round 3 (docs/v4_2_unload_r3.md section 2): round 2's training curves, read for
round 3's run length. Training stream only (validation every 100k on the 60 fixed episodes, the
curriculum's log, PPO's TensorBoard scalars); no dev number is read. Seed 2 is not read.

  python probes/ur3_step_count.py [RUNS_DIR]
"""
import glob
import json
import sys

import numpy as np

R = sys.argv[1] if len(sys.argv) > 1 else "/home/fwdev/projects/polypanda/runs"


def area(t, T):
    """The learning rate x steps by step t (M), in units of 1e-4 x 1M steps, under a linear decay
    from 1e-4 to 0 over T (M) steps."""
    return t - t * t / (2 * T)


for s in (0, 1):
    run = f"{R}/cell_unload_r2_seed{s}"
    d = np.load(f"{run}/eval/evaluations.npz")
    cells = [json.loads(line) for line in open(f"{run}/eval/cells.jsonl")]
    print(f"== round 2 seed {s}: validation (60 training-stream episodes)")
    for c, t, sc in zip(cells, d["timesteps"], d["successes"], strict=True):
        if t >= 600_000:
            print(f"  {t / 1e6:.1f}M {int(sc.sum()):2d}/60  drawer {c['cells']['TB (drawer)']:>5}"
                  f"  over 50 N {c['damage_episodes']}  failures {c['failures']}")
    print(f"== round 2 seed {s}: curriculum (hover starts' rate, carry starts' rate), every ~100k")
    last = -1
    for c in (json.loads(line) for line in open(f"{run}/curriculum.jsonl")):
        b = int(c["timesteps"] // 100_000)
        if b != last and c["timesteps"] >= 700_000:
            last = b
            print(f"  {c['timesteps'] / 1e6:.2f}M high {c['high_m']:.3f} m  hover {c['success_rate']:.2f}"
                  f"  carry {c['carry_success_rate']:.2f}")
    try:
        from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
    except ImportError:
        continue
    for f in sorted(glob.glob(f"{run}/tb/**/events*", recursive=True)):
        ea = EventAccumulator(f, size_guidance={"scalars": 0})
        ea.Reload()
        if "train/approx_kl" not in ea.Tags()["scalars"]:
            continue
        st = np.array([e.step for e in ea.Scalars("train/approx_kl")])
        kl = np.array([e.value for e in ea.Scalars("train/approx_kl")])
        cf = np.array([e.value for e in ea.Scalars("train/clip_fraction")])
        print(f"== round 2 seed {s}: PPO per update (target_kl 0.02: an update stops at a batch KL "
              f"over 0.03)")
        for lo, hi in ((0, 0.5e6), (0.5e6, 1e6), (1e6, 1.5e6), (1.5e6, 2.01e6)):
            m = (st >= lo) & (st < hi)
            print(f"  {lo / 1e6:.1f}-{min(hi, 2e6) / 1e6:.1f}M: approx_kl median {np.median(kl[m]):.4f}"
                  f" p90 {np.percentile(kl[m], 90):.4f} max {kl[m].max():.4f};"
                  f" clip_fraction median {np.median(cf[m]):.3f}")

for T in (3.0, 4.0):
    print(f"== a linear decay from 1e-4 to 0 over {T:g}M: lr x steps {area(T, T):.2f} (round 2's 2M: 2.00)")
    for a in (0.8, 1.2, 1.5, 1.9, 2.0):
        disc = T * T - 2 * T * a
        when = f"{T - np.sqrt(disc):.2f}M" if disc >= 0 else "never"
        print(f"   round 2's lr x steps at {a}M is reached at {when}")
