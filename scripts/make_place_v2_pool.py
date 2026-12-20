"""v4.4 plumbing (docs/v4_4_code_notes.md; NOT pre-registered): a place training pool that mixes
off-centre hand-offs (a learned unload's, rolled out into the place env's hand-off format) with
scripted ones (a v4.2 pool, scripts/make_cell_place_handoffs.py) at a configured share.

Every input is a hand-off file in the place env's format ({"handoffs": [...]},
environments/cell_place.load_handoffs). The off-centre inputs are pooled and sampled together.
`--n` hand-offs in all, floor(share * n + 0.5) off-centre (halves rounded up, not Python's
round-half-to-even: 0.5 x 601 gives 301) and the rest scripted, each drawn without
replacement by default_rng(--seed), then shuffled by the same stream. Each hand-off keeps its
fields and gains its provenance (`pool_source` "scripted"/"offcentre", `pool_input` the input's
index, `pool_input_i` its index there); `i` is renumbered 0..n-1.

The file records every input's path, kind and sha256 (of its bytes), the share, the seed, and
the hand-offs' digest (sha256 of their sorted-key JSON, first 12 hex: as
make_cell_place_handoffs.digest_of). It refuses v4.2's pool file names as output (v4.2's place
pools stay what they are: docs/v4_4_preregistration_DRAFT.md 3), an existing output, an output
that is one of its inputs, the same input twice (by path or by content), an input whose
hand-offs lack a field the place env reads, and a seed in any range the v4.4 draft reserves but
its pool streams, 790000-799999 (polypanda.evaluation.v44_seeds).

The numbers (share, n, seed, inputs) are the caller's; there are no defaults for them.

v4.4 tooling (the pre-registration's section 3; NOT pre-registered itself): **the real pool**,
`data/handoff/cell_place_v2_handoffs_train_v1.json` (any output named so, or under data/handoff/),
is built only from the APPROVED pre-registration at HEAD (v44_sets.prereg_problems: refused while
it carries a DRAFT or CANDIDATE banner, lacks its approval line or keeps a marker), with the
user's GO line "draw <40-hex commit>" in ~/scratch/logs/v44/GO_V44, and only with section 3's
numbers (`real_pool_problems`): v4.2's 600 training hand-offs as the scripted input, the
off-centre inputs exactly the 450 roll-outs and the 150 top-ups of
scripts/make_place_v2_offcentre.py (neither a rehearsal), share 0.5, n 1,200, seed 790000.
`--rehearsal` builds the same way at any banner, into a file named REHEARSAL_* outside
data/handoff/, marked "rehearsal": true. A rehearsal input is refused outside a rehearsal.

  uv run python scripts/make_place_v2_pool.py \\
      --scripted data/handoff/cell_place_handoffs_train_v2.json \\
      --offcentre <rollouts>.json [...] --share 0.5 --n 600 --seed <s> \\
      --out data/handoff/<new name>.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import subprocess
from pathlib import Path

import numpy as np

from polypanda.evaluation.v44_seeds import POOL_STREAMS, check_seeds

ROOT = Path(__file__).resolve().parents[1]
# v4.2's place hand-off pools (data/handoff/): never overwritten, never this script's output
V42_POOL_NAMES = frozenset({
    "cell_place_handoffs_train_v1.json", "cell_place_handoffs_train_v2.json",
    "cell_place_handoffs_dev_v1.json", "cell_place_handoffs_final_v1.json",
    "cell_place_handoffs_stretch_v1.json"})
# what environments/cell_place.CellPlaceEnv reads of a hand-off (setup, _episode_belief) and the
# draw (tester)
REQUIRED = ("tester", "arm_q", "q_cmd", "fingers", "rel_pos", "rel_quat", "weld",
            "belief_offset", "belief_rib")


def sha256_file(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def digest_of(handoffs: list[dict]) -> str:
    """As scripts/make_cell_place_handoffs.digest_of."""
    return hashlib.sha256(json.dumps(handoffs, sort_keys=True).encode()).hexdigest()[:12]


def check_out(out: Path, inputs: list[Path]) -> None:
    if out.name in V42_POOL_NAMES:
        raise ValueError(f"{out.name} is a v4.2 place pool's name: choose a new one")
    if out.exists():
        raise ValueError(f"{out} exists")
    if any(out.resolve() == Path(p).resolve() for p in inputs):
        raise ValueError(f"{out} is one of the inputs")


def n_offcentre(share: float, n: int) -> int:
    """The off-centre count: share x n rounded half up (floor(x + 0.5))."""
    return int(math.floor(share * n + 0.5))


def check_inputs(paths: list[Path]) -> None:
    """The same input twice (the same file, or the same bytes) is refused."""
    seen: dict = {}
    for p in paths:
        for key in (("path", Path(p).resolve()), ("sha256", sha256_file(p))):
            if key in seen:
                raise ValueError(f"{p}: the same input as {seen[key]} ({key[0]})")
            seen[key] = p


def read_input(path: Path) -> list[dict]:
    hs = json.loads(path.read_text())["handoffs"]
    if not isinstance(hs, list) or not hs:
        raise ValueError(f"{path}: no hand-offs")
    for j, h in enumerate(hs):
        missing = [k for k in REQUIRED if k not in h]
        if missing:
            raise ValueError(f"{path}: hand-off {j} lacks {missing}")
    return hs


def build(scripted: Path, offcentre: list[Path], share: float, n: int, seed: int) -> dict:
    """The pool (a dict, as written) from the inputs; nothing is written."""
    if not 0.0 <= share <= 1.0:
        raise ValueError(f"share {share}: between 0 and 1")
    if n < 1:
        raise ValueError(f"n {n}: at least 1")
    if not offcentre and share > 0.0:
        raise ValueError("an off-centre share without off-centre inputs")
    check_seeds([seed], own=POOL_STREAMS)
    n_off = n_offcentre(share, n)
    n_scr = n - n_off
    paths = [scripted, *offcentre]
    check_inputs(paths)
    data = [read_input(p) for p in paths]
    off = [(1 + k, j, h) for k, hs in enumerate(data[1:]) for j, h in enumerate(hs)]
    scr = [(0, j, h) for j, h in enumerate(data[0])]
    if n_scr > len(scr):
        raise ValueError(f"{n_scr} scripted hand-offs asked, {len(scr)} in {scripted}")
    if n_off > len(off):
        raise ValueError(f"{n_off} off-centre hand-offs asked, {len(off)} in the inputs")
    rng = np.random.default_rng(seed)
    take = [("scripted", scr[int(j)]) for j in rng.choice(len(scr), n_scr, replace=False)]
    take += [("offcentre", off[int(j)]) for j in rng.choice(len(off), n_off, replace=False)]
    order = rng.permutation(len(take))
    handoffs = []
    for new_i, t in enumerate(order):
        kind, (k, j, h) = take[int(t)]
        handoffs.append({**h, "i": new_i, "pool_source": kind, "pool_input": k,
                         "pool_input_i": int(h.get("i", j))})
    inputs = [{"kind": "scripted" if k == 0 else "offcentre", "path": str(p),
               "sha256": sha256_file(p), "n_available": len(hs)}
              for k, (p, hs) in enumerate(zip(paths, data, strict=True))]
    return {"what": "v4.4 plumbing: a place pool of off-centre and scripted hand-offs "
                    "(scripts/make_place_v2_pool.py; not pre-registered)",
            "share_offcentre": share, "n": n, "n_offcentre": n_off, "n_scripted": n_scr,
            "seed": seed, "inputs": inputs, "digest": digest_of(handoffs),
            "handoffs": handoffs}


# v4.4 tooling: the real pool (the pre-registration's section 3)
REAL_POOL = "cell_place_v2_handoffs_train_v1.json"
REAL = {"share": 0.5, "n": 1200, "seed": 790000, "rollouts": 450, "topups": 150,
        "scripted": "data/handoff/cell_place_handoffs_train_v2.json"}
REHEARSAL = "REHEARSAL_"
GO_FILE = Path("~/scratch/logs/v44/GO_V44").expanduser()


def is_real_pool(out: Path) -> bool:
    hd = (ROOT / "data" / "handoff").resolve()
    return out.name == REAL_POOL or hd in out.resolve().parents


def real_pool_problems(scripted: Path, offcentre: list[Path], share: float, n: int,
                       seed: int) -> list[str]:
    """Why these inputs and numbers are not section 3's pool (empty: they are)."""
    bad = []
    if (share, n, seed) != (REAL["share"], REAL["n"], REAL["seed"]):
        bad.append(f"share {share}, n {n}, seed {seed}: section 3's are {REAL['share']}, "
                   f"{REAL['n']}, {REAL['seed']}")
    if Path(scripted).resolve() != (ROOT / REAL["scripted"]).resolve():
        bad.append(f"the scripted input {scripted}, not {REAL['scripted']}")
    parts = {}
    for p in offcentre:
        d = json.loads(Path(p).read_text())
        parts.setdefault(d.get("part"), []).append((p, d))
    if sorted(parts) != ["rollouts", "topups"] or any(len(v) != 1 for v in parts.values()):
        bad.append("the off-centre inputs are not one roll-outs file and one top-ups file "
                   "(scripts/make_place_v2_offcentre.py)")
        return bad
    for kind in ("rollouts", "topups"):
        p, d = parts[kind][0]
        if d.get("rehearsal"):
            bad.append(f"{p}: a rehearsal")
        if d.get("seed") != REAL["seed"]:
            bad.append(f"{p}: seed {d.get('seed')}, not {REAL['seed']}")
        if len(d["handoffs"]) != REAL[kind]:
            bad.append(f"{p}: {len(d['handoffs'])} hand-offs, not {REAL[kind]}")
        if digest_of(d["handoffs"]) != d.get("digest"):
            bad.append(f"{p}: the digest does not match its hand-offs")
    return bad


def approval_problems(go: Path) -> list[str]:
    from polypanda.evaluation import v44_sets as vs
    r = subprocess.run(["git", "-C", str(ROOT), "show", f"HEAD:{vs.PREREG}"],
                       capture_output=True, text=True)
    bad = vs.prereg_problems(r.stdout) if r.returncode == 0 else [f"no {vs.PREREG} at HEAD"]
    return bad + vs.go_problems(go, "draw", ROOT)


def rehearsal_problems(out: Path, rehearsal: bool, inputs: list[Path]) -> list[str]:
    bad = []
    marked = [str(p) for p in inputs if json.loads(Path(p).read_text()).get("rehearsal")]
    if rehearsal:
        if not out.name.startswith(REHEARSAL):
            bad.append(f"a rehearsal's file is named {REHEARSAL}*, not {out.name}")
        if is_real_pool(out):
            bad.append("a rehearsal is never the real pool nor written under data/handoff/")
    else:
        if marked:
            bad.append(f"rehearsal inputs outside a rehearsal: {marked}")
        if out.name.startswith(REHEARSAL):
            bad.append(f"{out.name}: a rehearsal's name outside a rehearsal")
    return bad


def git_head() -> str | None:
    try:
        return subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], check=True,
                              capture_output=True, text=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--scripted", type=Path, required=True)
    p.add_argument("--offcentre", type=Path, nargs="*", default=[])
    p.add_argument("--share", type=float, required=True, help="the off-centre share, 0-1")
    p.add_argument("--n", type=int, required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--rehearsal", action="store_true",
                   help="v4.4: a rehearsal (REHEARSAL_* outside data/handoff/), at any banner")
    p.add_argument("--go", type=Path, default=GO_FILE)
    a = p.parse_args(argv)
    try:
        check_out(a.out, [a.scripted, *a.offcentre])
        bad = rehearsal_problems(a.out, a.rehearsal, [a.scripted, *a.offcentre])
        if not a.rehearsal and is_real_pool(a.out):
            bad += approval_problems(a.go)
            bad += real_pool_problems(a.scripted, a.offcentre, a.share, a.n, a.seed)
            from polypanda.training import v44_v42rule as vr  # under the slot (S5)
            bad += vr.under_slot_problems(what="the real pool's build")
        if bad:
            raise ValueError("REFUSE: " + "; ".join(bad))
        pool = build(a.scripted, a.offcentre, a.share, a.n, a.seed)
    except ValueError as exc:
        p.error(str(exc))
    pool = {**pool, "git": git_head()}
    if a.rehearsal:
        pool |= {"rehearsal": True, "not_the_pool": "a REHEARSAL: never place v2's pool"}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(pool, indent=1))
    print(f"{pool['n']} hand-offs ({pool['n_offcentre']} off-centre, {pool['n_scripted']} "
          f"scripted), digest {pool['digest']}: {a.out}")


if __name__ == "__main__":
    main()
