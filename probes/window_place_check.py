"""The next version's week-1 check B (its DRAFT pre-registration, sections 3 and 8; nothing here is
pre-registered yet): can v4.2's locked learned place stand on the hand-offs the new grip rule allows?

Each of the three locked place seeds runs the same episodes, as the v4.2 cell runs it (its belief
clipped along the pads to its training range, nothing clamped along the fingers):
- **main**, 300 episodes, the 13 targets in turn: the place is TOLD a height spread evenly over
  -2.2 to 0 mm and a pad offset of -1, -0.5, +0.5 or +1 mm (75 each). The rule: at most 5 failures,
  every seed (the approved plan, section 4);
- **flipped_bin**, 24 episodes, reported, not judged: the FAIL bin with the module half a turn round,
  told heights spread over the same window (seed 0 failed such holds in v4.4's low test).

The module's TRUE place is the told place plus an error (true minus believed, x along the pads and z
along the fingers) drawn from --errors, a file of measured errors. `errors` makes one from
- `--pool`: the scripted unloads of the place's TRAINING pool, the starts the chain test also uses; or
- `--cells`: finished cell shifts' records (`handoff_error_mm`), only the hand-offs that follow an
  unload of a module whose last insertion was seated. (A cell also takes modules straight from the
  pick to the bin, or after a failed insertion: errors of 4 to 12 mm no unload made. `--all-handoffs`
  keeps them.)
The file says which, and the summary repeats it. Twist is not covered: the replay tool cannot turn
the module.

Episodes are drawn from the place's TRAINING pool (configs of the runs) on seeds given on the
command line, inside 810000-829999. No drawn set is read. Search all branches for the seeds first.

Reused: probes/place_gap_replay.moved_handoff ("weld" correction), v44_place.run_episode /
v42_lock_problems, v44_seeds.check_seeds, v44_jobs.count_now.

One process, one seed after another. Each episode is appended to <out>/seed<s>.part.jsonl;
--resume skips finished episodes and refuses a part made with other settings. seed<s>.json,
summary.json and table.md are written once; the last
two when all three seeds are done, so seeds may be run in separate calls (--seeds 0).

A real run needs --commit, the full hash HEAD must be at, with nothing changed or untracked under
CODE_PATHS. A rehearsal runs from any tree, and its header says so and lists the changed files.

A crash: an episode that raises is noted in <out>/seed<s>.crashes.jsonl and the run stops (exit 3);
--resume tries it once more, and a second raise records it as failed ("crashed"). A killed process
notes nothing, so an outside stop never counts against the place.

  P=~/projects/polypanda_v44code/.venv/bin/python; cd <this checkout>
  PYTHONPATH=src $P probes/window_place_check.py errors --pool --out errors.json
  PYTHONPATH=src $P probes/window_place_check.py run --errors errors.json --seed0 811000 \\
      --commit <full hash> --runs ~/projects/polypanda/runs --out-dir <dir> [--dry-run] [--resume]
  (a rehearsal: add --rehearsal --n 5 --n-bin 1 --seed0 995000; its seeds must lie in
  990000-999999, never in the reserved block, and it gives no verdict)
"""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "probes"))

LOW_MM, HIGH_MM = -2.2, 0.0                # the told height: the rule's hold limits
PADS_MM = (-1.0, -0.5, 0.5, 1.0)
N, N_BIN, LIMIT = 300, 24, 5
SEEDS = (0, 1, 2)
BLOCK = (810000, 829999)                   # the draft's proposed block
REHEARSAL_BLOCK = (990000, 999999)         # throwaway: a rehearsal must not spend BLOCK's seeds
DESIGN_TAG = 731                           # keeps this check's streams off a bare default_rng(seed)
RUN = "cell_place_r2_seed{s}"
MAX_JOBS, MIN_FREE_MB = 2, 6500            # v4.4's: 3.5 GB a job and 3 GB free
MIN_ERRORS, MAX_ERROR_MM = 100, 20.0
BANDS_MM = ((-2.2, -1.65), (-1.65, -1.1), (-1.1, -0.55), (-0.55, 0.0))
TRAINING_POOL = "data/handoff/cell_place_handoffs_train_v2.json"      # the locked places' (r2)
CODE_PATHS = ("src", "scripts", "probes", "configs", TRAINING_POOL)
CRASHES = 2                                # an episode that raises this often is a failure
LOCK = Path.home() / ".cache" / "polypanda" / "window_place_check.lock"


# --- no simulation (tests/test_window_place_check.py) -------------------------------------------
def binom_cdf(k: int, n: int, p: float) -> float:
    if k < 0:
        return 0.0
    if k >= n or p <= 0.0:
        return 1.0
    if p >= 1.0:
        return 0.0
    c = math.lgamma(n + 1)
    return min(1.0, math.fsum(math.exp(c - math.lgamma(i + 1) - math.lgamma(n - i + 1)
                                       + i * math.log(p) + (n - i) * math.log1p(-p))
                              for i in range(k + 1)))


def exact_interval(k: int, n: int, conf: float = 0.95) -> tuple[float, float]:
    """The Clopper-Pearson interval for k failures of n."""
    if not 0 <= k <= n or n < 1:
        raise ValueError(f"{k} of {n}")
    a = (1.0 - conf) / 2.0

    def solve(j: int, target: float) -> float:       # the p at which P(X <= j) = target
        lo, hi = 0.0, 1.0
        for _ in range(80):
            mid = (lo + hi) / 2.0
            lo, hi = (mid, hi) if binom_cdf(j, n, mid) > target else (lo, mid)
        return (lo + hi) / 2.0
    return (0.0 if k == 0 else solve(k - 1, 1.0 - a), 1.0 if k == n else solve(k, a))


def design(seed0: int, n: int, n_bin: int, errors_mm: list) -> list[dict]:
    """The episodes' told places and errors, the same for every place seed. Heights: the middles of n
    equal steps of the window, shuffled; pads: PADS_MM in equal numbers, shuffled; errors: drawn from
    the file with replacement. Reset seeds: seed0 on, main first, then flipped_bin."""
    rng = np.random.default_rng([DESIGN_TAG, int(seed0)])
    rows, first = [], int(seed0)
    for group, m in (("main", n), ("flipped_bin", n_bin)):
        z = LOW_MM + (HIGH_MM - LOW_MM) * (rng.permutation(m) + 0.5) / max(m, 1)
        x = np.asarray(PADS_MM)[rng.permutation(m) % len(PADS_MM)]
        e = rng.integers(len(errors_mm), size=m)
        for k in range(m):
            rows.append({"i": len(rows), "group": group, "k": k, "reset_seed": first + len(rows),
                         "told_mm": [round(float(x[k]), 4), round(float(z[k]), 4)],
                         "error_mm": [float(v) for v in errors_mm[int(e[k])]]})
    return rows


def told_handoff(h: dict, told_mm, error_mm) -> dict:
    """The pool hand-off `h` with the module truly at told + error (x, z; TCP frame) and the cell
    believing it at told (y 0). The rib, tilt and twist stay the hand-off's."""
    import place_gap_replay as pgr
    b = [1000.0 * float(v) for v in h["belief_offset"]]
    u = [told_mm[0] + error_mm[0] - b[0], 0.0, told_mm[1] + error_mm[1] - b[2]]
    out = pgr.moved_handoff(h, u, "I", pgr.WELD)
    out["belief_offset"] = [told_mm[0] / 1000.0, 0.0, told_mm[1] / 1000.0]
    return out


def errors_problems(errors) -> list[str]:
    if not isinstance(errors, list) or len(errors) < MIN_ERRORS:
        return [f"--errors: a list `errors_mm` of at least {MIN_ERRORS} [x, z] pairs"]
    for e in errors:
        if len(e) != 2 or not all(math.isfinite(float(v)) and abs(float(v)) <= MAX_ERROR_MM
                                  for v in e):
            return [f"--errors: {e!r} is not an [x, z] pair within {MAX_ERROR_MM:g} mm"]
    return []


def after_unload(m: dict) -> bool:
    """The module came to the place through an unload, its last insertion seated."""
    return bool(m.get("unloads")) and bool(m.get("inserts")) and bool(m["inserts"][-1].get("seated"))


def errors_from_cells(records: list[dict], every: bool = False) -> list[list[float]]:
    """[x, z] mm, true minus believed, of the cell shifts' place hand-offs: those after an unload of a
    seated module, or `every` one."""
    return [[float(p["handoff_error_mm"][0]), float(p["handoff_error_mm"][2])]
            for r in records for s in r["shifts"] for m in s["modules"] for p in m["places"]
            if p.get("handoff_error_mm") and (every or after_unload(m))]


def errors_from_pool(handoffs: list[dict]) -> list[list[float]]:
    """[x, z] mm, true minus believed, of a pool's hand-offs. Along the pads the place's settle brings
    the module to its weld, so x is the weld's (as moved_handoff's "weld" correction); z is direct."""
    from polypanda.simulation.panda import TCP_OFFSET
    return [[round(1000.0 * (float(h["weld"][3]) - float(h["belief_offset"][0])), 4),
             round(1000.0 * (float(h["rel_pos"][2]) - TCP_OFFSET - float(h["belief_offset"][2])), 4)]
            for h in handoffs]


def code_problems(commit: str | None, state: dict, rehearsal: bool) -> list[str]:
    """Why the code is not `commit`'s, byte for byte (a rehearsal may run from any tree)."""
    if rehearsal:
        return []
    if not commit:
        return ["--commit: a real run names the full hash of the commit it runs"]
    out = []
    if len(commit) != 40 or state["commit"] != commit:
        out.append(f"HEAD is {state['commit']}, not --commit {commit} (the full hash)")
    if state["changed_code"] is None:
        out.append("git could not say whether the code differs from HEAD")
    elif state["changed_code"]:
        out.append("changed or untracked against HEAD: " + ", ".join(state["changed_code"][:8]))
    return out


def crash_count(path: Path, i: int) -> int:
    """How often episode i has raised, by the seed's crash notes."""
    if not path.exists():
        return 0
    return sum(json.loads(x)["i"] == i for x in path.read_text(encoding="utf-8").splitlines())


def seed_problems(seed0: int, count: int, rehearsal: bool = False) -> list[str]:
    from polypanda.evaluation import v44_seeds
    lo, hi = int(seed0), int(seed0) + int(count) - 1
    first, last = REHEARSAL_BLOCK if rehearsal else BLOCK
    if count < 1 or lo < first or hi > last:
        return [f"reset seeds {lo}-{hi}: all must lie in {first}-{last}"
                + (" (a rehearsal)" if rehearsal else "")]
    try:
        v44_seeds.check_seeds(range(lo, hi + 1))
    except ValueError as e:
        return [str(e)]
    return []


def size_problems(n: int, n_bin: int, seeds, rehearsal: bool) -> list[str]:
    if not seeds or set(seeds) - set(SEEDS) or len(set(seeds)) != len(seeds):
        return [f"--seeds {list(seeds)}: the locked place's seeds {list(SEEDS)}, each once"]
    if not rehearsal and (n, n_bin) != (N, N_BIN):
        return [f"the check is {N} and {N_BIN} episodes; other sizes need --rehearsal"]
    if n < 1 or n_bin < 0 or n > N or n_bin > N_BIN:
        return [f"--n 1-{N}, --n-bin 0-{N_BIN}"]
    return []


def read_part(path: Path, header: dict) -> list[dict]:
    """The finished rows of a part file, in order. ValueError if its header is not `header` or its rows
    are not episodes 0, 1, 2, ... A last line cut off by a crash is dropped from the file."""
    text = path.read_text(encoding="utf-8")
    whole = text[: text.rfind("\n") + 1]
    lines = whole.splitlines()
    if not lines or json.loads(lines[0]) != header:
        raise ValueError(f"{path}: made with other settings, or cut off in its first line")
    rows = [json.loads(x) for x in lines[1:]]
    if [r["i"] for r in rows] != list(range(len(rows))):
        raise ValueError(f"{path}: its rows are not episodes 0 to {len(rows) - 1}")
    if whole != text:
        tmp = path.with_name(path.name + ".tmp")
        tmp.write_text(whole, encoding="utf-8")
        os.replace(tmp, path)
    return rows


def finished_seeds(out_dir: Path, header: dict) -> dict[int, list[dict]]:
    """The rows of every place seed finished in `out_dir`, by this or an earlier call."""
    out = {}
    for s in SEEDS:
        p = out_dir / f"seed{s}.json"
        if p.exists():
            d = json.loads(p.read_text(encoding="utf-8"))
            if d["header"] != {**header, "place_seed": s}:
                raise ValueError(f"{p}: made with other settings")
            out[s] = d["rows"]
    return out


def count_row(rows: list[dict]) -> dict:
    bad, n = sum(not r["success"] for r in rows), len(rows)
    if not n:
        return {"failures": 0, "n": 0, "rate_95": None}
    return {"failures": bad, "n": n, "rate_95": [round(v, 5) for v in exact_interval(bad, n)]}


def _band(z: float) -> int:
    return next((k for k, (_, hi) in enumerate(BANDS_MM) if z < hi), len(BANDS_MM) - 1)


def seed_table(rows: list[dict]) -> dict:
    """One place seed's counts: the main group whole and split, and the flipped bin."""
    main = [r for r in rows if r["group"] == "main"]
    flip = [r for r in rows if r["group"] == "flipped_bin"]
    kinds: dict = {}
    for r in main:
        if not r["success"]:
            kinds[str(r["failure"])] = kinds.get(str(r["failure"]), 0) + 1

    def bands(rs):
        return {f"{lo:g} to {hi:g} mm": count_row([r for r in rs if _band(r["told_mm"][1]) == k])
                for k, (lo, hi) in enumerate(BANDS_MM)}
    return {"main": count_row(main), "failure_kinds": dict(sorted(kinds.items())),
            "by_told_height": bands(main),
            "by_told_pad": {f"{p:+g} mm": count_row([r for r in main if r["told_mm"][0] == p])
                            for p in PADS_MM},
            "by_target": {w: count_row([r for r in main if r["where"] == w])
                          for w in ("pass_tray", "rework_tray", "fail_bin")},
            "by_pad_error": {"up to 1 mm": count_row([r for r in main
                                                      if abs(r["error_mm"][0]) <= 1]),
                             "1 to 2 mm": count_row([r for r in main
                                                     if 1 < abs(r["error_mm"][0]) <= 2]),
                             "over 2 mm": count_row([r for r in main if abs(r["error_mm"][0]) > 2])},
            "flipped_bin": count_row(flip), "flipped_bin_by_told_height": bands(flip)}


def placed_error(rows: list[dict]) -> dict:
    """Did the replay put the module where it was meant to? Realized minus (told + error), mm."""
    d = np.asarray([[r["realized_mm"][a] - r["told_mm"][b] - r["error_mm"][b]
                     for a, b in ((0, 0), (2, 1))] for r in rows if r.get("realized_mm")],
                   dtype=float).reshape(-1, 2)
    if not len(d):
        return {ax: {"median": math.inf, "p10": math.inf, "p90": math.inf} for ax in ("x", "z")}
    return {ax: {"median": round(float(np.median(d[:, k])), 3),
                 "p10": round(float(np.percentile(d[:, k], 10)), 3),
                 "p90": round(float(np.percentile(d[:, k], 90)), 3)}
            for k, ax in enumerate(("x", "z"))}


def placed_problems(rows: list[dict]) -> list[str]:
    """v4.4's bias check's tolerances: median within 0.3 mm, p10 and p90 within 0.75 mm."""
    return [f"{ax}: the module was not where it was meant to be ({v})"
            for ax, v in placed_error(rows).items()
            if abs(v["median"]) > 0.3 or max(abs(v["p10"]), abs(v["p90"])) > 0.75]


def verdict(by_seed: dict[int, list[dict]], rehearsal: bool) -> dict:
    """STANDS (every seed at most LIMIT failures of N), DOES NOT STAND, or no verdict."""
    if rehearsal:
        return {"verdict": None, "why": ["a rehearsal"]}
    why = [f"seed {s}: not run" for s in SEEDS if s not in by_seed]
    ids: dict = {}                                    # (a crashed episode has no digest of its own)
    for rows in by_seed.values():
        for r in rows:
            if r["episode_sha"]:
                ids.setdefault(r["i"], set()).add((r["reset_seed"], r["episode_sha"]))
    if any(len(v) > 1 for v in ids.values()):
        why.append("the seeds did not run the same episodes")
    for s, rows in by_seed.items():
        if [sum(r["group"] == g for r in rows) for g in ("main", "flipped_bin")] != [N, N_BIN]:
            why.append(f"seed {s}: not {N} and {N_BIN} episodes")
        else:
            why += [f"seed {s}: {p}" for p in placed_problems(rows)]
    if why:
        return {"verdict": "INCOMPLETE", "why": why}
    over = [s for s, rows in by_seed.items()
            if sum(not r["success"] for r in rows if r["group"] == "main") > LIMIT]
    return {"verdict": "DOES NOT STAND" if over else "STANDS",
            "why": [f"seed {s}: more than {LIMIT} failures of {N}" for s in sorted(over)]}


def markdown(tables: dict[int, dict], v: dict) -> str:
    def cell(c):
        if not c["n"]:
            return "none"
        lo, hi = c["rate_95"]
        return f"{c['failures']} of {c['n']} ({100 * lo:.1f} to {100 * hi:.1f} %)"
    ss = sorted(tables)
    out = ["Failures, with the exact 95 % range of the failure rate.", "",
           "| Told place | " + " | ".join(f"Seed {s}" for s in ss) + " |",
           "|---" * (len(ss) + 1) + "|"]

    def line(name, get):
        out.append(f"| {name} | " + " | ".join(cell(get(tables[s])) for s in ss) + " |")
    line(f"**All (at most {LIMIT} of {N})**", lambda t: t["main"])
    for key, what in (("by_told_height", "Height"), ("by_told_pad", "Pad offset"),
                      ("by_target", "Target"), ("by_pad_error", "True pad error")):
        for k in tables[ss[0]][key]:
            line(f"{what} {k}", lambda t, key=key, k=k: t[key][k])
    line("Half-turned bin (not judged)", lambda t: t["flipped_bin"])
    for k in tables[ss[0]]["flipped_bin_by_told_height"]:
        line(f"Half-turned bin, height {k}", lambda t, k=k: t["flipped_bin_by_told_height"][k])
    out += ["", f"**Verdict:** {v['verdict'] or 'none'}" + (f" ({'; '.join(v['why'])})"
                                                           if v["why"] else "")]
    return "\n".join(out) + "\n"


def write_once(path: Path, text: str) -> None:
    with open(path, "x", encoding="utf-8") as f:
        f.write(text)


def sha16(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()[:16]


# --- the run ----------------------------------------------------------------------------------------
def spec(runs: Path, s: int) -> str:
    return f"run:{runs / RUN.format(s=s)}@final"


def machine_problems() -> list[str]:
    from polypanda.training import v44_jobs
    n, mb = v44_jobs.count_now(), v44_jobs.mem_available_mb()
    bad = []
    if n is None or n >= MAX_JOBS:
        bad.append(f"{n} other jobs running (at most {MAX_JOBS - 1})")
    if mb is None or mb < MIN_FREE_MB:
        bad.append(f"{mb} MB free (at least {MIN_FREE_MB})")
    return bad


def place_env(sp: str):
    """(env, act, actor, record) of a locked place, as the v4.2 cell hands over to it: the belief's x
    clipped to its training range (v44_place.make_env's "v42" case, which only takes a run given as
    runs/...; the bytes are checked against the lock before this)."""
    from polypanda.control.cell_actors import PlaceClamp, PolicyPlace, place_clamp_range
    from polypanda.environments.cell_place import CellPlaceEnv
    from polypanda.evaluation import v44_place as vp
    actor = PolicyPlace(sp, clamp=PlaceClamp.parse(vp.V42_CLAMP))
    env = CellPlaceEnv(actor.env_config())
    actor.input_clamp(env)
    pool = actor.training_pool()
    return env, actor.load_policy(), actor, {"place": sp, "pool": pool, "clamp": vp.V42_CLAMP,
                                             "clamp_x_m": list(place_clamp_range(pool, 0))}


def one_episode(env, act, actor, d: dict) -> dict:
    from polypanda.evaluation import v44_place as vp
    from polypanda.evaluation import v44_sets as vs
    flipped = d["group"] == "flipped_bin"
    where, pocket = ("fail_bin", None) if flipped else vs.PLACE_TARGETS[
        d["k"] % len(vs.PLACE_TARGETS)]
    ep = env.draw_episode(np.random.default_rng([DESIGN_TAG, d["reset_seed"]]), where, pocket,
                          True if flipped else None)
    ep["handoff"] = told_handoff(ep["handoff"], d["told_mm"], d["error_mm"])
    ep["noise_seed"] = d["reset_seed"]
    sha = sha16(json.dumps(ep, sort_keys=True).encode())
    return {**d, **vp.row_head(d["i"], ep), "episode_sha": sha, **vp.run_episode(env, act, actor, ep)}


class EpisodeCrash(RuntimeError):
    """An episode raised; it is noted, and --resume tries it again."""


def try_episode(env, act, actor, d: dict, notes: Path) -> dict:
    """one_episode; if it raises, a note and EpisodeCrash, and at the CRASHES-th raise a failed row."""
    try:
        return one_episode(env, act, actor, d)
    except Exception as e:
        with open(notes, "a", encoding="utf-8") as f:
            f.write(json.dumps({"i": d["i"], "error": f"{type(e).__name__}: {e}"}) + "\n")
            f.flush()
            os.fsync(f.fileno())
        if crash_count(notes, d["i"]) < CRASHES:
            raise EpisodeCrash(f"episode {d['i']}: {type(e).__name__}: {e}") from e
        flipped = d["group"] == "flipped_bin"
        from polypanda.evaluation import v44_sets as vs
        where = "fail_bin" if flipped else vs.PLACE_TARGETS[d["k"] % len(vs.PLACE_TARGETS)][0]
        return {**d, "where": where, "episode_sha": None, "success": False, "failure": "crashed",
                "realized_mm": None}


def run_seed(s: int, a, plan: list[dict], header: dict) -> list[dict]:
    """Place seed s's episodes, continuing its part file if there is one."""
    part = a.out_dir / f"seed{s}.part.jsonl"
    if part.exists():
        rows = read_part(part, header)
    else:
        rows = []
        write_once(part, json.dumps(header) + "\n")
    if len(rows) == len(plan):
        return rows
    env, act, actor, rec = place_env(spec(a.runs, s))
    print(f"seed {s}: {json.dumps(rec)}", flush=True)
    t0 = time.time()
    try:
        with open(part, "a", encoding="utf-8") as f:
            for d in plan[len(rows):]:
                r = try_episode(env, act, actor, d, a.out_dir / f"seed{s}.crashes.jsonl")
                f.write(json.dumps(r) + "\n")
                f.flush()
                os.fsync(f.fileno())
                rows.append(json.loads(json.dumps(r)))
                if r["failure"] == "crashed":              # a fresh env for the episodes after it
                    env.close()
                    env, act, actor, _ = place_env(spec(a.runs, s))
                print(s, r["i"], r["where"], r["told_mm"], "ok" if r["success"] else r["failure"],
                      f"{time.time() - t0:.0f}s", flush=True)
    finally:
        env.close()
    return rows


def git_head() -> dict:
    def git(*c):
        r = subprocess.run(["git", "--no-optional-locks", "-C", str(ROOT), *c], capture_output=True,
                           text=True)
        return r.stdout.strip() if r.returncode == 0 else None
    tracked = git("diff", "--name-only", "HEAD", "--", *CODE_PATHS)
    new = git("ls-files", "--others", "--exclude-standard", "--", *CODE_PATHS)
    return {"commit": git("rev-parse", "HEAD"),
            "changed_code": None if tracked is None or new is None
            else sorted({*tracked.splitlines(), *new.splitlines()})}


def cmd_run(a) -> int:
    from polypanda.evaluation import v44_place as vp
    a.out_dir, a.runs = a.out_dir.expanduser().resolve(), a.runs.expanduser().resolve()
    raw = a.errors.expanduser().read_bytes()
    given = json.loads(raw)
    errors, state = given.get("errors_mm"), git_head()
    bad = size_problems(a.n, a.n_bin, a.seeds, a.rehearsal) \
        or seed_problems(a.seed0, a.n + a.n_bin, a.rehearsal)
    bad += errors_problems(errors) + code_problems(a.commit, state, a.rehearsal)
    for s in a.seeds:
        bad += vp.v42_lock_problems(spec(a.runs, s), seed=s)
        if (a.out_dir / f"seed{s}.part.jsonl").exists() and not a.resume:
            bad.append(f"{a.out_dir} holds a part of seed {s}: --resume continues it")
    bad += [f"{a.out_dir / f} exists: written once" for f in ("summary.json", "table.md")
            if (a.out_dir / f).exists()]
    now = machine_problems()
    if not bad:
        plan = design(a.seed0, a.n, a.n_bin, errors)
        header = {"what": ("REHEARSAL, not a reading: " if a.rehearsal else "")
                  + "the next version's week-1 check B (window_place_check)",
                  "seed0": a.seed0, "n": a.n, "n_bin": a.n_bin, "rehearsal": a.rehearsal,
                  "errors_sha256": sha16(raw), "errors_from": given.get("from"),
                  "plan_sha256": sha16(json.dumps(plan).encode()),
                  "script_sha256": sha16(Path(__file__).read_bytes()), "git": state["commit"],
                  "changed_code": state["changed_code"]}
        print(json.dumps(header, indent=1))
        for d in (*plan[:3], *plan[a.n:a.n + 2]):
            print("episode", json.dumps(d))
        print(f"seeds {a.seeds}, {len(plan)} episodes each, one after another -> {a.out_dir}")
    if a.dry_run:
        print(*(f"now: {x}" for x in now), sep="\n")
        print("REFUSE:\n  " + "\n  ".join(bad) if bad else "DRY RUN: the inputs are fine; nothing run")
        return 2 if bad else 0
    if bad or now:
        print("REFUSE:\n  " + "\n  ".join(bad + now))
        return 2
    LOCK.parent.mkdir(parents=True, exist_ok=True)
    with open(LOCK, "w") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            print("REFUSE: another window_place_check is running")
            return 2
        import torch
        torch.set_num_threads(1)
        a.out_dir.mkdir(parents=True, exist_ok=True)
        for s in a.seeds:
            try:
                rows = run_seed(s, a, plan, {**header, "place_seed": s})
            except ValueError as e:                    # (the part file's: see read_part)
                print(f"REFUSE: {e}")
                return 2
            except EpisodeCrash as e:
                print(f"CRASHED: seed {s}, {e}\nNothing is lost; --resume tries that episode again")
                return 3
            done = a.out_dir / f"seed{s}.json"
            if not done.exists():
                write_once(done, json.dumps({"header": {**header, "place_seed": s},
                                             "rows": rows}, indent=1))
        try:
            by_seed = finished_seeds(a.out_dir, header)
        except ValueError as e:
            print(f"REFUSE: {e}")
            return 2
        left = [s for s in SEEDS if s not in by_seed]
        if left and not a.rehearsal:
            print(f"seeds {left} are still to run into {a.out_dir}: no summary yet")
            return 0
        tables = {s: seed_table(rows) for s, rows in by_seed.items()}
        v = verdict(by_seed, a.rehearsal)
        write_once(a.out_dir / "summary.json", json.dumps(
            {**header, "errors_file": str(a.errors), "limit": LIMIT, **v,
             "placed_error_mm": {s: placed_error(rows) for s, rows in by_seed.items()},
             "tables": tables}, indent=1))
        text = ("**REHEARSAL, not a reading.**\n\n" if a.rehearsal else "") + markdown(tables, v)
        write_once(a.out_dir / "table.md", text)
        print(text)
    return 0


def cmd_errors(a) -> int:
    if a.pool:
        paths, src = [ROOT / TRAINING_POOL], "the place's training pool: scripted unloads"
        e = errors_from_pool(json.loads(paths[0].read_text(encoding="utf-8"))["handoffs"])
    else:
        paths, src = a.cells, "cell shifts: " + (
            "every hand-off" if a.all_handoffs else "hand-offs after an unload of a seated module")
        e = errors_from_cells([json.loads(p.read_text(encoding="utf-8")) for p in a.cells],
                              a.all_handoffs)
    bad = errors_problems(e)
    if bad:
        print("REFUSE: " + bad[0])
        return 2
    write_once(a.out, json.dumps({"what": "true minus believed place of the held module at the place's "
                                          "hand-off, [x along the pads, z along the fingers], mm",
                                  "from": src,
                                 "files": {p.name: sha16(p.read_bytes()) for p in paths},
                                  "errors_mm": e}))
    x = np.abs([v[0] for v in e])
    print(f"{len(e)} errors -> {a.out}; along the pads over 1 mm: {int((x > 1).sum())}, "
          f"over 2 mm: {int((x > 2).sum())}")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("errors", help="make the errors file from the training pool or cell shifts")
    g = e.add_mutually_exclusive_group(required=True)
    g.add_argument("--pool", action="store_true")
    g.add_argument("--cells", type=Path, nargs="+")
    e.add_argument("--all-handoffs", action="store_true")
    e.add_argument("--out", type=Path, required=True)
    r = sub.add_parser("run", help="run the check")
    r.add_argument("--errors", type=Path, required=True)
    r.add_argument("--seed0", type=int, required=True)
    r.add_argument("--commit", help="the full hash HEAD must be at (a real run)")
    r.add_argument("--runs", type=Path, default=ROOT / "runs")
    r.add_argument("--out-dir", type=Path, required=True)
    r.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS))
    r.add_argument("--n", type=int, default=N)
    r.add_argument("--n-bin", type=int, default=N_BIN)
    for f in ("--rehearsal", "--dry-run", "--resume"):
        r.add_argument(f, action="store_true")
    a = ap.parse_args(argv)
    return cmd_errors(a) if a.cmd == "errors" else cmd_run(a)


if __name__ == "__main__":
    sys.exit(main())
