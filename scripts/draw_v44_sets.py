"""v4.4 tooling (NOT pre-registered): draw one v4.4 evaluation set of the pre-registration's
section 6 (polypanda.evaluation.v44_sets: named spawn keys under the set seed, deterministic).

The real draw (writes eval_sets/<name>.json, once):
- only from the APPROVED pre-registration at HEAD (`git show HEAD:docs/v4_4_preregistration.md`):
  refused while it carries a DRAFT or CANDIDATE banner, lacks its approval line, or keeps a
  marker for the user;
- only with the user's GO line "draw <40-hex commit>" (HEAD or an ancestor) in
  ~/scratch/logs/v44/GO_V44 (runbook G2; read here, never written);
- only if section 6 gives the set the code's size and seed, and no noise seed of it is one of a
  set already in eval_sets/;
- a place set (`place_{dev,final,stretch}_v2`) with its own hand-off pool (--handoffs: made by
  scripts/make_cell_place_handoffs.py --fast --seed <the set's derived seed: --handoff-seed>,
  which on that seed refuses without the approved text and this GO line; the real draw takes
  only a pool that records its `v44_set`, v44-tools10);
- an off-centre set (`place_offcentre_{dev,final}_v1`) with its roll-outs (--rollouts:
  scripts/make_place_v2_offcentre.py set-rollouts --set <name>) and its grid's base hand-offs
  (--handoffs: make_cell_place_handoffs.py --fast --seed <--handoff-seed: "<set>/grid">), and the
  bias check PASS in the ledger (--ledger; the grid uses moved_handoff).
Every place set's header and the printout state the number of episodes whose belief x lies
outside the v4.2 comparator's clip range (section 3).

A rehearsal (--rehearsal; allowed at any banner): the set's code path on a THROWAWAY set seed
(--seed, refused if v44_seeds reserves it or it is any section 6 seed), optionally fewer episodes
(--n), named "REHEARSAL_<name>", marked "rehearsal": true, written under --out-dir (default
~/scratch/claude/v44orch/rehearsal_sets; refused inside eval_sets/).

  python scripts/draw_v44_sets.py chain_final_v1                      # after G2 only
  python scripts/draw_v44_sets.py chain_final_v1 --rehearsal --seed 551000 --n 5 \\
      --prereg <the candidate text>
  python scripts/draw_v44_sets.py place_dev_v2 --handoff-seed       # print the pool's seed
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from polypanda.evaluation import v44_sets as vs  # noqa: E402
from polypanda.training import v44_v42rule as vr  # noqa: E402

GO_FILE = Path("~/scratch/logs/v44/GO_V44").expanduser()
REHEARSAL_DIR = Path("~/scratch/claude/v44orch/rehearsal_sets").expanduser()


def prereg_text(path: str | None) -> str:
    """The rehearsal's text (a file), or the real draw's: the document at HEAD."""
    if path is not None:
        return Path(path).read_text()
    r = subprocess.run(["git", "-C", str(ROOT), "show", f"HEAD:{vs.PREREG}"],
                       capture_output=True, text=True)
    if r.returncode != 0:
        raise SystemExit(f"REFUSE: no {vs.PREREG} at HEAD")
    return r.stdout


def bias_passed(ledger: Path | None) -> bool:
    from polypanda.evaluation import v44_ledger
    try:
        return v44_ledger.replay(v44_ledger.read_ledger(ledger or v44_ledger.LEDGER))["bias"] \
            == "PASS"
    except (ValueError, OSError):
        return False


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("name", choices=sorted(vs.SETS))
    ap.add_argument("--rehearsal", action="store_true")
    ap.add_argument("--seed", type=int, help="the rehearsal's throwaway set seed")
    ap.add_argument("--n", type=int, help="a rehearsal's episode count (default the set's)")
    ap.add_argument("--prereg", help="the pre-registration's text file (rehearsal only; the "
                                     "real draw reads it at HEAD)")
    ap.add_argument("--handoffs", help="a place set's own hand-off pool (JSON); an off-centre "
                                       "set's: its grid's base hand-offs")
    ap.add_argument("--rollouts", help="an off-centre set's roll-outs (scripts/"
                                       "make_place_v2_offcentre.py set-rollouts)")
    ap.add_argument("--ledger", type=Path, default=None,
                    help="the v4.4 ledger (an off-centre set's grid needs the bias check PASS)")
    ap.add_argument("--handoff-seed", action="store_true",
                    help="print the place set's derived hand-off pool seed and stop")
    ap.add_argument("--go", type=Path, default=GO_FILE)
    ap.add_argument("--out-dir", type=Path)
    a = ap.parse_args(argv)
    spec = vs.SETS[a.name]
    if a.handoff_seed:
        if spec.kind not in ("place", "offcentre"):
            raise SystemExit(f"REFUSE: {a.name} has no hand-off pool")
        seed = a.seed if a.rehearsal else spec.seed
        if a.rehearsal and (seed is None or vs.rehearsal_problems(seed)):
            raise SystemExit("REFUSE: a rehearsal's throwaway --seed is needed and must be free")
        # (an off-centre set's grid base: its own scripted stream "<set>/grid", section 6)
        stream = "grid" if spec.kind == "offcentre" else "handoffs"
        print(vs.derived_seed(seed, f"{a.name}/{stream}"))
        return 0
    if not a.rehearsal and (a.seed is not None or a.n is not None or a.prereg is not None):
        raise SystemExit("REFUSE: --seed, --n and --prereg are a rehearsal's only")
    text = prereg_text(a.prereg)
    bad = vs.spec_problems(text, a.name)
    if not a.rehearsal:
        bad += vs.prereg_problems(text) + vs.go_problems(a.go, "draw", ROOT)
        if spec.kind == "offcentre" and not bias_passed(a.ledger):
            bad.append("no bias check PASS in the ledger (section 2: the grid uses "
                       "moved_handoff, which nothing may use before it)")
        bad += vr.under_slot_problems(what=f"the draw of {a.name}")   # under the slot (S5)
    if bad:
        print("REFUSE:\n  " + "\n  ".join(bad))
        return 2
    out_dir = a.out_dir or (REHEARSAL_DIR if a.rehearsal else ROOT / "eval_sets")
    if a.rehearsal and (ROOT / "eval_sets").resolve() in [out_dir.resolve(),
                                                         *out_dir.resolve().parents]:
        raise SystemExit("REFUSE: a rehearsal is never written into eval_sets/")
    name = (vs.REHEARSAL + a.name) if a.rehearsal else a.name
    path = out_dir / f"{name}.json"
    if path.exists():
        raise SystemExit(f"REFUSE: {path} exists: a set is drawn once")
    pool = json.loads(Path(a.handoffs).read_text()) if a.handoffs else None
    rollouts = json.loads(Path(a.rollouts).read_text()) if a.rollouts else None
    try:
        data = vs.draw(a.name, rehearsal=a.rehearsal, seed=a.seed, n=a.n, pool=pool,
                       pool_path=a.handoffs, rollouts=rollouts)
    except (ValueError, NotImplementedError) as e:
        print(f"REFUSE: {e}")
        return 2
    drawn = [json.loads(p.read_text()) for p in sorted(out_dir.glob("*.json"))
             if p.name != path.name] if out_dir.exists() else []
    drawn = [d for d in drawn if isinstance(d, dict) and "episodes" in d]
    clash = vs.noise_collisions(data, drawn)
    if clash:
        print("REFUSE:\n  " + "\n  ".join(clash))
        return 2
    out_dir.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=1, sort_keys=True))
    print(f"{path}: {data['n']} episodes, digest {data['digest']}"
          + (" (REHEARSAL: not the set)" if a.rehearsal else ""))
    c = data.get("comparator_belief_x_outside")
    if c is not None:                   # section 3: stated at the drawing commit
        print(f"the v4.2 comparator's clip range {c['range_mm']} mm: {c['outside']} of {c['n']} "
              f"episodes' belief x outside it (episodes {c['episodes'][:20]})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
