"""Draw the next version's evaluation sets (polypanda.evaluation.nv_sets), or search for uses
of their seeds.

  python scripts/draw_nv_sets.py search                       # just before the draw
  python scripts/draw_nv_sets.py draw unload r1               # the real set, once
  python scripts/draw_nv_sets.py draw place_corners v42 --rehearsal --seed 990100 --n 8 \\
      --out-dir ~/scratch/rehearsal

**A real draw** writes eval_sets/nv_<kind>_<copy>.json and adds its sha256 to
configs/nv_sets_lock.yaml. It is refused unless the approved pre-registration is at HEAD
(nv_sets.text_problems: no DRAFT, the approval line first, the same sizes and seeds), the code is
HEAD's, no run of the new skills exists, and the set was never drawn.

**A rehearsal** takes a throwaway seed (990000-999999) and writes outside the repository only.

A place set first makes its own scripted hand-offs, about 2 s each, in parts of 50 under --work;
the same command continues them after an interruption."""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "probes"))

import window_place_check as wp  # noqa: E402

from polypanda.evaluation import nv_seeds, nv_sets  # noqa: E402

PART = 50
MAX_PARTS = 40
RUNS = re.compile(r"^nv_(unload|place)_r[12]_seed[012]$")
# section 8's seeds that nothing has used yet, and their presentation seeds, as whole numbers
SEEDS = (r"(^|[^0-9.a-zA-Z_])((8|13)12[0-7][0-9]{2}|(8|13)13[0-8][0-9]{2}|(8|13)2[0-9]{4}"
         r"|2026130[0-8])([^0-9.a-zA-Z]|$)")
SEARCHED = ("*.py", "*.md", "*.yaml", "*.yml", "*.sh", "*.toml", "*.txt")


def git(*c: str, root: Path = ROOT) -> str:
    return subprocess.run(["git", "--no-optional-locks", "-C", str(root), *c], check=True,
                          capture_output=True, text=True).stdout


def search(root: Path = ROOT) -> dict[str, list[str]]:
    """{"file:line text": the refs it is in} for every use of section 8's seeds in the text files
    of all branch refs, but this version's own files (nv_*, next_version_*)."""
    refs = git("for-each-ref", "--format=%(refname)", "refs/heads", "refs/remotes",
               root=root).split()
    r = subprocess.run(["git", "-C", str(root), "grep", "-IE", SEEDS, *refs, "--", *SEARCHED],
                       capture_output=True, text=True)
    if r.returncode > 1:
        raise RuntimeError(r.stderr.strip())
    out: dict[str, list[str]] = {}
    for line in r.stdout.splitlines():
        ref, rest = line.split(":", 1)
        if not re.search(r"(^|/)(draw_|make_|test_)?(nv_|next_version_)", rest.split(":", 1)[0]):
            out.setdefault(rest[:200], []).append(ref)
    return out


def real_problems(kind: str, copy: str, root: Path = ROOT, state: dict | None = None) -> list[str]:
    """Why the real set may not be drawn now (empty: it may)."""
    text = nv_sets.text_at_head(root)
    bad = nv_sets.text_problems(text) if text else [f"no {nv_sets.PREREG} at HEAD"]
    state = wp.git_head() if state is None else state
    changed = state["changed_code"]
    if changed is None or [f for f in changed if f != nv_sets.LOCK]:   # (earlier draws' lines)
        bad.append(f"the code is not HEAD's: {changed}")
    runs = root / "runs"
    trained = sorted(p.name for p in runs.iterdir() if RUNS.match(p.name)) if runs.is_dir() else []
    if trained:
        bad.append(f"the sets are drawn before any training, and there is {', '.join(trained)}")
    name, lock = nv_sets.set_name(kind, copy), root / nv_sets.LOCK
    if nv_sets.set_path(kind, copy, root).exists() or (lock.exists() and name in (
            yaml.safe_load(lock.read_text(encoding="utf-8")) or {})):
        bad.append(f"{name} was drawn already: a set is drawn once")
    return bad + nv_sets.collisions()


def rehearsal_problems(seed: int | None, n: int | None, kind: str, out_dir: Path | None
                       ) -> list[str]:
    lo, hi = nv_seeds.REHEARSAL
    if seed is None or n is None or out_dir is None:
        return ["a rehearsal names --seed, --n and --out-dir"]
    bad = [] if lo <= seed <= hi else [f"--seed {seed}: a rehearsal's is {lo}-{hi}"]
    if not 2 <= n <= nv_sets.SIZES[kind]:
        bad.append(f"--n {n}: 2 to {nv_sets.SIZES[kind]}")
    out = out_dir.expanduser().resolve()
    if out == ROOT or ROOT in out.parents:
        bad.append("--out-dir lies inside the repository")
    return bad


def scripted_handoffs(kind: str, copy: str, seed: int, n: int, work: Path) -> list[dict]:
    """The set's own scripted hand-offs, until there are enough; finished parts are kept."""
    from make_cell_place_handoffs import digest_of
    s, size, out = nv_sets.handoff_seed(kind, copy, seed), min(PART, max(4, n)), []
    for k in range(MAX_PARTS):
        path = work / f"{s}_{size}_{k:03d}.json"
        if not path.exists():
            work.mkdir(parents=True, exist_ok=True)
            tmp = path.with_suffix(".tmp")
            subprocess.run([sys.executable, str(ROOT / "scripts" / "make_cell_place_handoffs.py"),
                            "--fast", "--seed", str(s), "--start", str(k * size), "--n", str(size),
                            "--out", str(tmp)], check=True, stdout=subprocess.DEVNULL)
            tmp.replace(path)
        part = json.loads(path.read_text(encoding="utf-8"))
        if (part["seed"], part["start"], part["n"], part.get("fast")) != (s, k * size, size, True) \
                or digest_of(part["handoffs"]) != part["digest"]:
            raise ValueError(f"{path}: not this set's part {k}")
        out += part["handoffs"]
        print(f"{len(out)} scripted hand-offs", flush=True)
        if nv_sets.enough_handoffs(kind, n, out):
            return out
    raise RuntimeError(f"{MAX_PARTS} parts of {size} did not give enough hand-offs")


def add_to_lock(lock: Path, name: str, sha: str) -> None:
    have = (yaml.safe_load(lock.read_text(encoding="utf-8")) or {}) if lock.exists() else {}
    if name in have:
        raise ValueError(f"{lock} has {name} already")
    lock.write_text("# The next version's evaluation sets, sha256 of each file, written at the "
                    "draw\n# by scripts/draw_nv_sets.py. A test runner refuses any other file.\n"
                    + yaml.safe_dump(have | {name: sha}), encoding="utf-8")


def draw(a) -> int:
    kind, copy = a.kind, a.copy
    state = wp.git_head()
    if a.rehearsal:
        bad = rehearsal_problems(a.seed, a.n, kind, a.out_dir)
    elif (a.seed, a.n, a.out_dir) != (None, None, None):
        bad = ["--seed, --n and --out-dir are a rehearsal's only"]
    else:
        bad = real_problems(kind, copy, state=state)
    if bad:
        print("REFUSE:\n  " + "\n  ".join(bad))
        return 2
    seed = a.seed if a.rehearsal else nv_sets.set_seed(kind, copy)
    n = a.n if a.rehearsal else nv_sets.SIZES[kind]
    name = nv_sets.set_name(kind, copy)
    path = (a.out_dir.expanduser().resolve() / f"{name}.json" if a.rehearsal
            else nv_sets.set_path(kind, copy))
    if path.exists():
        print(f"REFUSE: {path} exists")
        return 2
    handoffs = None
    if kind.startswith("place"):
        work = a.work or (path.parent / "handoff_parts" if a.rehearsal else
                          Path.home() / "scratch" / "nv_sets" / f"{name}_{state['commit'][:12]}")
        handoffs = scripted_handoffs(kind, copy, seed, n, work.expanduser().resolve())
    data = nv_sets.make_set(
        kind, copy, nv_sets.draw_episodes(kind, copy, seed, n, handoffs), seed, a.rehearsal,
        state["commit"], nv_sets.sha256_file(__file__))
    path.parent.mkdir(parents=True, exist_ok=True)
    wp.write_once(path, json.dumps(data, sort_keys=True) + "\n")
    nv_sets.load_set(path, kind, copy, rehearsal=a.rehearsal)
    sha = nv_sets.sha256_file(path)
    if not a.rehearsal:
        add_to_lock(ROOT / nv_sets.LOCK, name, sha)
    print(f"{path}: {n} episodes, sha256 {sha}"
          + (" (REHEARSAL)" if a.rehearsal else f", added to {nv_sets.LOCK}; commit both"))
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("search", help="uses of section 8's seeds on any branch")
    d = sub.add_parser("draw", help="draw one set")
    d.add_argument("kind", choices=list(nv_sets.COPIES))
    d.add_argument("copy", choices=("v42", "r1", "r2"))
    d.add_argument("--rehearsal", action="store_true")
    d.add_argument("--seed", type=int)
    d.add_argument("--n", type=int)
    d.add_argument("--out-dir", type=Path)
    d.add_argument("--work", type=Path, help="where a place set's hand-off parts are kept")
    a = ap.parse_args(argv)
    if a.cmd == "search":
        hits = search()
        for k, refs in sorted(hits.items()):
            print(f"{k}\n    in {len(refs)} refs, e.g. {refs[0]}")
        print(f"{len(hits)} lines")
        return 0
    if a.copy not in nv_sets.COPIES[a.kind]:
        ap.error(f"{a.kind} has the copies {', '.join(nv_sets.COPIES[a.kind])}")
    return draw(a)


if __name__ == "__main__":
    sys.exit(main())
