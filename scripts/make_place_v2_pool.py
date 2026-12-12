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
    a = p.parse_args(argv)
    try:
        check_out(a.out, [a.scripted, *a.offcentre])
        pool = build(a.scripted, a.offcentre, a.share, a.n, a.seed)
    except ValueError as exc:
        p.error(str(exc))
    pool = {**pool, "git": git_head()}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(pool, indent=1))
    print(f"{pool['n']} hand-offs ({pool['n_offcentre']} off-centre, {pool['n_scripted']} "
          f"scripted), digest {pool['digest']}: {a.out}")


if __name__ == "__main__":
    main()
