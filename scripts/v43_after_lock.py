"""v4.3 after the v4.2 cell lock: the checks, the baselines' parts and their merge, and the
targets table, for scripts/v43_after_lock.sh (its steps; nothing here trains, commits or plays).

The baselines (scripts/v43_baselines.py) run as SIX PARTS, one invocation each to its own --out
(docs/v4_3_tooling.md section 2: "a narrower --players per invocation (each to its own --out)"),
so a killed run resumes at the part it was in. Each player's results do not depend on the other
players run beside it (every player is built fresh per shift and seeded by it: tooling section
1), so the merge is the one run's output: the same `results`, `bar` (scheduling/v43_eval.
choose_bar) and `summary` (scripts/v43_baselines.summary), every part checked to have run on
the same commit, set, Timing files, variants and search subsets.

Every function reads the repository given (--repo): its code (src/ first on sys.path, its own
scripts/) and its files, so the tool may live outside it.

  python scripts/v43_after_lock.py python-check --repo R
  git show LOCK:configs/v42_cells.yaml | python scripts/v43_after_lock.py lock-yaml \
      --repo R
  python scripts/v43_after_lock.py parts-check --repo R --parts "svf=svf-imm,svf-bat;..."
  python scripts/v43_after_lock.py drives --repo R --out F
  python scripts/v43_after_lock.py part-ok --repo R --file P --players p1 p2 --head SHA
  python scripts/v43_after_lock.py merge --repo R --parts-dir D --names svf lw ... --head SHA \
      --out F
  python scripts/v43_after_lock.py validate --repo R --file F
  python scripts/v43_after_lock.py table --repo R --file F --drives F2 --out MD
  python scripts/v43_after_lock.py r1-check --repo R
Exit 0: fine; 1: the problems printed.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import re
import subprocess
import sys
from pathlib import Path

# the parts, in the order they run (cheap first); scripts/v43_after_lock.sh holds the same table
# and `parts-check` refuses a difference. The rules part is every rule but svf's and lw's.
SVF_PART = ("svf-imm", "svf-bat")
LW_PART = ("lw-imm", "lw-bat")
HEX16 = re.compile(r"^[0-9a-f]{16}$")
MERGED_BY = ("scripts/v43_after_lock.py merge: one scripts/v43_baselines.py run per part (the "
             "same commit, set, Timing files, variants and search subsets), each player's "
             "results as its part wrote them; the bar and summary recomputed over all")
# what every part must share (a dotted key: a nested one)
COMMON = ("what", "tool", "smoke", "set", "set_name", "set_digest", "set_index", "n_shifts",
          "cells", "variants", "judged", "search.variants", "search.per_length", "search.index",
          "bar_candidates", "git")


def setup(repo: Path):
    """The repository's own code first on the path; its v43_eval."""
    sys.path.insert(0, str(repo / "src"))
    from polypanda.scheduling import v43_eval as ev
    return ev


def script(repo: Path, name: str):
    """One of the repository's scripts/ as a module (its main() not run)."""
    if str(repo / "scripts") not in sys.path:
        sys.path.insert(1, str(repo / "scripts"))      # as when it runs: its siblings importable
    spec =importlib.util.spec_from_file_location(f"_v43al_{name}", repo / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def git(repo: Path, *args: str) -> str:
    return subprocess.run(["git", "-C", str(repo), *args], capture_output=True,
                          text=True).stdout.strip()


def dig(d: dict, key: str):
    for k in key.split("."):
        d = (d or {}).get(k) if isinstance(d, dict) else None
    return d


def fail(problems: list[str], what: str) -> int:
    if problems:
        print(f"REFUSED, {what}:\n  - " + "\n  - ".join(problems))
        return 1
    return 0


# --- checks before anything runs -----------------------------------------------------------------
def python_check(repo: Path) -> list[str]:
    ev = setup(repo)
    src = (repo / "src").resolve()
    got = Path(ev.__file__).resolve()
    if not got.is_relative_to(src):
        return [f"python imports polypanda from {got}, not {src} (a shared .venv's editable "
                "install points elsewhere: run with this repository's own .venv)"]
    print(f"polypanda from {got.parent}")
    return []


def training_loo_cells(repo: Path) -> list[str]:
    import yaml
    cfg = yaml.safe_load((repo / "configs" / "cell_scheduler_v1.yaml").read_text()) or {}
    return [c for c in cfg.get("timing_cells") or [] if c.startswith("loo_")]


def lock_yaml_problems(repo: Path, text: str) -> list[str]:
    """The lock commit's configs/v42_cells.yaml: a visit-times entry {file, sha256} for every
    evaluation cell and every leave-one-out cell the training config names."""
    import yaml
    ev = setup(repo)
    d = yaml.safe_load(text) or {}
    vt = (d.get("cell_lock") or {}).get("visit_times") or {}
    want = [*ev.EVAL_CELLS, *training_loo_cells(repo)]
    out = [f"{c}: no visit times in the lock's cell_lock.visit_times" for c in want if c not in vt]
    for c, e in vt.items():
        if not isinstance(e, dict) or not e.get("file") or not HEX16.match(str(e.get("sha256"))):
            out.append(f"{c}: entry {e!r} is not {{file, sha256 (16 hex)}}")
    extra = sorted(set(vt) - set(want))
    if not out:
        print(f"the lock lists visit times for {len(vt)} cells: the {len(ev.EVAL_CELLS)} "
              f"evaluation cells and {len(want) - len(ev.EVAL_CELLS)} training (loo) cells"
              + (f"; also {extra} (no config names them)" if extra else ""))
    return out


def parts_spec(text: str) -> dict[str, list[str]]:
    out = {}
    for item in filter(None, (x.strip() for x in text.split(";"))):
        name, _, players = item.partition("=")
        out[name.strip()] = [p for p in players.replace(",", " ").split() if p]
    return out


def parts_problems(repo: Path, parts: dict[str, list[str]]) -> list[str]:
    """The shell's part table against the code's players: every rule and search exactly once."""
    ev = setup(repo)
    want = [*ev.RULE_NAMES, *ev.SEARCHES]
    got = [p for ps in parts.values() for p in ps]
    out = []
    dup = sorted({p for p in got if got.count(p) > 1})
    if dup:
        out.append(f"players in two parts: {dup}")
    if sorted(set(got)) != sorted(want):
        out.append(f"the parts run {sorted(set(got))}, the baselines' players are {sorted(want)}"
                   f" (missing {sorted(set(want) - set(got))}, unknown "
                   f"{sorted(set(got) - set(want))})")
    expect = {"svf": list(SVF_PART), "lw": list(LW_PART),
              "rules": [r for r in ev.RULE_NAMES if r not in SVF_PART + LW_PART],
              **{s: [s] for s in ev.SEARCHES}}
    if {k: sorted(v) for k, v in parts.items()} != {k: sorted(v) for k, v in expect.items()}:
        out.append(f"the part table {parts} is not {expect}")
    return out


def drives(repo: Path) -> dict[str, list[str]]:
    """Per cell of the cell lock: its fit's estimated tray drives (runbook step 2: model inputs
    in every end-of-shift drain decision, so the targets name them)."""
    import yaml
    d = yaml.safe_load((repo / "configs" / "v42_cells.yaml").read_text()) or {}
    vt = (d.get("cell_lock") or {}).get("visit_times") or {}
    out = {}
    for c, e in vt.items():
        est = json.loads((repo / e["file"]).read_text()).get("estimated") or []
        out[c] = [x for x in est if "tray->" in x]
    return out


# --- one part ------------------------------------------------------------------------------------
def part_problems(repo: Path, b: dict, players: list[str], head: str | None,
                  smoke: bool = False, cells_now: dict | None = None) -> list[str]:
    """One part's output: what it ran, where, and every block of its players present."""
    ev = setup(repo)
    out = []
    if bool(b.get("smoke")) != smoke:
        out.append("a smoke part" if b.get("smoke") else "not a smoke part")
    if b.get("set") != "dev":
        out.append(f"set {b.get('set')!r}, not dev")
    if not smoke and b.get("set_digest") != ev.DIGESTS["dev"]:
        out.append(f"set digest {b.get('set_digest')}, the dev set's is {ev.DIGESTS['dev']}")
    if sorted(b.get("players") or []) != sorted(players):
        out.append(f"players {b.get('players')}, the part's are {players}")
    g = b.get("git") or {}
    if g.get("dirty"):
        out.append("ran from a dirty tree")
    if head is not None and g.get("commit") != head:
        out.append(f"ran at {g.get('commit')}, HEAD is {head}")
    if not smoke:
        if sorted(b.get("cells") or {}) != sorted(ev.EVAL_CELLS):
            out.append(f"cells {sorted(b.get('cells') or {})}, not {sorted(ev.EVAL_CELLS)}")
        if b.get("variants") != list(ev.VARIANTS):
            out.append(f"variants {b.get('variants')}, not {list(ev.VARIANTS)}")
        if dig(b, "search.variants") != list(ev.JUDGED):
            out.append(f"search variants {dig(b, 'search.variants')}, not {list(ev.JUDGED)}")
        want = ev.search_subsets(repo / "configs" / "v43_baselines.yaml")
        if dig(b, "search.per_length") != want:
            out.append(f"search subsets {dig(b, 'search.per_length')}, the config's {want}")
        if cells_now is not None:
            then = {c: v.get("sha256") for c, v in (b.get("cells") or {}).items()}
            if then != cells_now:
                out.append(f"Timing sha256 {then}, the cell lock's now {cells_now}")
    res = b.get("results") or {}
    for p in players:
        vs = (dig(b, "search.variants") or []) if p in ev.SEARCHES else (b.get("variants") or [])
        for v in vs:
            for c in b.get("cells") or {}:
                s = res.get(v, {}).get(c, {}).get(p)
                if s is None:
                    out.append(f"no {p} under {v} in cell {c}")
                    continue
                n = len((s.get("per_shift") or {}).get("jph") or [])
                if not n or s.get("n") != n:
                    out.append(f"{p}/{v}/{c}: {s.get('n')} shifts, {n} per-shift values")
    return out


def cells_now(repo: Path) -> dict[str, str]:
    ev = setup(repo)
    return {c.name: c.sha256 for c in ev.resolve_cells(list(ev.EVAL_CELLS), root=repo)}


# --- the merge -----------------------------------------------------------------------------------
def merge(repo: Path, parts: list[tuple[str, Path]], smoke: bool = False) -> dict:
    """The parts' outputs as one scripts/v43_baselines.py output. ValueError on any mismatch."""
    ev = setup(repo)
    vb = script(repo, "v43_baselines")
    data = [(n, p, json.loads(p.read_text())) for n, p in parts]
    if not data:
        raise ValueError("no parts")
    first = data[0][2]
    bad = []
    for n, _, b in data:
        if bool(b.get("smoke")) != smoke:
            bad.append(f"{n}: smoke {b.get('smoke')}")
        if not smoke and (not b.get("git", {}).get("commit") or b["git"].get("dirty")):
            bad.append(f"{n}: git {b.get('git')} (a binding part runs from a clean commit)")
        for k in COMMON:
            if dig(b, k) != dig(first, k):
                bad.append(f"{n}: {k} {dig(b, k)!r} differs from {data[0][0]}'s {dig(first, k)!r}")
    seen: dict[str, str] = {}
    for n, _, b in data:
        for p in b.get("players") or []:
            if p in seen:
                bad.append(f"{p} in parts {seen[p]} and {n}")
            seen[p] = n
    order = [*ev.RULE_NAMES, *ev.SEARCHES]
    if not smoke and sorted(seen) != sorted(order):
        bad.append(f"the parts ran {sorted(seen)}, not every player {sorted(order)}")
    unknown = sorted(set(seen) - set(order))
    if unknown:
        bad.append(f"unknown players {unknown}")
    if bad:
        raise ValueError("; ".join(bad))
    players = [p for p in order if p in seen]
    by = {n: b for n, _, b in data}
    results: dict = {}
    for v in first["variants"]:
        for c in first["cells"]:
            for p in players:
                s = by[seen[p]].get("results", {}).get(v, {}).get(c, {}).get(p)
                if s is None:
                    if p in ev.SEARCHES and v not in first["search"]["variants"]:
                        continue
                    raise ValueError(f"part {seen[p]}: no {p} under {v} in cell {c}")
                results.setdefault(v, {}).setdefault(c, {})[p] = s
    complete = all(x in players for x in ev.BAR_CANDIDATES)
    bar = ev.choose_bar(results) if complete else {}
    search = dict(first["search"])
    search["players"] = [s for s in ev.SEARCHES if s in players]
    return {
        "what": first["what"], "tool": first["tool"], "smoke": first["smoke"], "set": "dev",
        "set_name": first["set_name"], "set_digest": first["set_digest"],
        "set_index": first["set_index"], "n_shifts": first["n_shifts"], "cells": first["cells"],
        "variants": first["variants"], "judged": first["judged"], "players": players,
        "search": search, "bar_candidates": first["bar_candidates"], "complete": complete,
        "bar": bar, "git": first["git"], "args": {n: b.get("args") for n, _, b in data},
        "wall_s": round(sum(float(b.get("wall_s") or 0) for _, _, b in data), 1),
        "merged_by": MERGED_BY,
        "parts": {n: {"file": p.name, "sha256": sha256(p)[:16], "players": b["players"],
                      "wall_s": b.get("wall_s")} for n, p, b in data},
        "summary": vb.summary(results, bar), "results": results}


def write_new(path: Path, data: dict, dump) -> str:
    """Write `data` as scripts/v43_baselines.py writes (v43_eval.dump), atomically; an existing
    file only if it is byte for byte the same (a resumed merge)."""
    tmp = path.with_name(path.name + f".tmp{os.getpid()}")
    dump(tmp, data)
    if path.exists():
        same = tmp.read_bytes() == path.read_bytes()
        tmp.unlink()
        if not same:
            raise ValueError(f"{path} exists and differs from this merge: not overwritten (the "
                             "baselines are fixed before training)")
        return "unchanged (already merged)"
    os.replace(tmp, path)
    return "written"


# --- the merged file against its readers ---------------------------------------------------------
def validate_problems(repo: Path, b: dict) -> list[str]:
    """dev.json as its readers check it: the dev evaluator, figure 5.1, the round check, and
    every block's size."""
    ev = setup(repo)
    out = list(script(repo, "evaluate_scheduler_dev").baselines_problems(b, False))
    out += [x for x in script(repo, "plot_v43_model").fig51_problems(b, False) if x not in out]
    rc = script(repo, "scheduler_round_check")
    if b.get("smoke") or not b.get("complete") or not b.get("bar"):
        out.append("not a complete binding run with a bar (the round check)")
    if sorted(b.get("cells") or {}) != sorted(rc.CELLS):
        out.append(f"cells {sorted(b.get('cells') or {})}, the round check's {sorted(rc.CELLS)}")
    else:
        then = {c: v["sha256"] for c, v in b["cells"].items()}
        now = cells_now(repo)
        if then != now:
            out.append(f"Timing sha256 {then}, the cell lock's now {now} (the round check)")
    for v in ev.JUDGED:
        for c in ev.EVAL_CELLS:
            if (b.get("bar") or {}).get(v, {}).get(c) not in ev.BAR_CANDIDATES:
                out.append(f"no bar for {v}/{c}")
    every = b.get("n_shifts")
    for v, cells in (b.get("results") or {}).items():
        for c, ps in cells.items():
            for p, s in ps.items():
                n = every if s.get("index") == "all" else len(s.get("index") or [])
                if s.get("n") != n or len(s["per_shift"]["jph"]) != n:
                    out.append(f"{v}/{c}/{p}: {s.get('n')} shifts, expected {n}")
    return out


# --- the targets table ---------------------------------------------------------------------------
def fmt_vs(r: dict | None) -> str:
    if not r or "vs_svf_%" not in r:
        return "-"
    m, lo, hi = r["vs_svf_%"]
    n = f", n {r['n']}" if r.get("n") else ""
    return f"{m:+.2f} % [{lo:+.2f}, {hi:+.2f}]{n}"


def table(repo: Path, path: Path, b: dict, est: dict | None) -> str:
    """The numbers docs/v4_3_targets.md's TBDs need, from dev.json (nothing decided here)."""
    ev = setup(repo)
    cells = [c for c in ev.EVAL_CELLS if c in b["cells"]]
    names = {"s45": "S-45 (judged)", "v43": "S-v43 at 5 % (judged)",
             "v43_ff02": "S-v43 at 2 % (reported)", "v43_ff10": "S-v43 at 10 % (reported)"}
    h = sha256(path)
    L = ["# v4.3 baselines on dev: the numbers for docs/v4_3_targets.md (a reading, not a "
         "decision)", "",
         f"- `{path.relative_to(repo) if path.is_relative_to(repo) else path}`: sha256 `{h}` "
         f"(16: `{h[:16]}`)",
         f"- ran at {b['git']['commit'][:12]} ({b['git'].get('branch')}), set {b['set_name']} "
         f"digest {b['set_digest']}, {b['n_shifts']} shifts; searches per length "
         f"{b['search']['per_length']} under {b['search']['variants']}; "
         f"{b.get('wall_s')} s wall in all" + (f"; parts {list(b['parts'])}" if b.get("parts")
                                                else ""),
         "", "## 2. The cells' Timing files (cell lock)", "", "| Cell | Timing file | sha256 |",
         "|---|---|---|"]
    L += [f"| {c} | `{b['cells'][c]['file']}` | `{b['cells'][c]['sha256']}` |" for c in cells]
    L += ["", "## 4. The bar (decision 4): per cell, judged/h", "",
          "| Cell | S-45 bar | S-v43 bar (5 %) |", "|---|---|---|"]
    for c in cells:
        row = []
        for v in ev.JUDGED:
            p = b["bar"][v][c]
            row.append(f"{p} ({b['summary'][v][c]['players'][p]['judged_per_hour']:.3f}/h)")
        L.append(f"| {c} | " + " | ".join(row) + " |")
    order = [ev.SVF, *[p for p in (*ev.BAR_CANDIDATES, *ev.RULE_NAMES, *ev.SEARCHES)
                      if p != ev.SVF]]
    order = [p for p in dict.fromkeys(order) if p in b["players"]]
    for v in b["variants"]:
        sm = b["summary"][v]
        L += ["", f"## 3. {names.get(v, v)}: svf judged/h, every other player paired against "
              "svf (mean % [95 % CI], n shifts for the searches' subsets)", "",
              "| Player | " + " | ".join(cells) + " |", "|---|" + "---|" * len(cells)]
        for p in order:
            if not all(p in sm[c]["players"] for c in cells):
                continue
            if p == ev.SVF:
                vals = [f"{sm[c]['players'][p]['judged_per_hour']:.3f}/h, skipped "
                        f"{sm[c]['players'][p]['skipped_per_shift']:.3f}" for c in cells]
            else:
                vals = [fmt_vs(sm[c]["players"][p]) if p in ev.SEARCHES
                        else fmt_vs({**sm[c]["players"][p], "n": None}) for c in cells]
            L.append(f"| {p} | " + " | ".join(vals) + " |")
        if v in ev.JUDGED:
            L.append("| **bar** | " + " | ".join(sm[c]["bar"] for c in cells) + " |")
    if est is not None:
        L += ["", "## Estimated tray drives per cell (runbook step 2: model inputs in the drain)",
              ""]
        L += [f"- {c}: {', '.join(x) if x else 'none'}" for c, x in est.items()]
    t = repo / "docs" / "v4_3_targets.md"
    if t.exists():
        text = t.read_text()
        ok = re.search(r"^[*]Approved by the user on ", text, re.M)
        L += ["", f"docs/v4_3_targets.md: {text.count('TBD')} TBD left; approval line "
              f"{'present' if ok else 'absent'}."]
    return "\n".join(L) + "\n"


# --- round 1's settings --------------------------------------------------------------------------
def r1_problems(repo: Path) -> list[str]:
    """Round 1's config at the user's recorded settings (docs/v4_3_*.md): 5 M steps, the
    validation paired with svf on 10 shifts per length, the env's loo_weight 0.75, the binding
    unit every cell (pooled reported), three seeds (the launcher's)."""
    import yaml
    ev = setup(repo)
    p = repo / "configs" / "cell_scheduler_ppo_r1.yaml"
    if not p.exists():
        return [f"{p.relative_to(repo)} does not exist"]
    cfg = yaml.safe_load(p.read_text()) or {}
    out = []
    for k, want in (("total_timesteps", 5000000), ("eval_paired_svf", 10), ("algorithm", "ppo"),
                    ("task", "cell_scheduler")):
        if cfg.get(k) != want:
            out.append(f"{p.name}: {k} {cfg.get(k)!r}, the recorded {want!r}")
    env = repo / str(cfg.get("env_config", ""))
    if env.is_file():
        e = yaml.safe_load(env.read_text()) or {}
        if e.get("loo_weight") != 0.75:
            out.append(f"{cfg.get('env_config')}: loo_weight {e.get('loo_weight')!r}, the "
                       "recorded 0.75")
    else:
        out.append(f"{p.name}: env_config {cfg.get('env_config')!r} is not a file")
    if ev.JUDGED_UNIT != "every_cell":
        out.append(f"v43_eval.JUDGED_UNIT {ev.JUDGED_UNIT!r}, the recorded every_cell")
    sh = (repo / "scripts" / "train_scheduler_v43.sh").read_text()
    if not re.search(r'^SEEDS="0 1 2"', sh, re.M):
        out.append("scripts/train_scheduler_v43.sh does not train seeds 0 1 2")
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("python-check", "lock-yaml", "parts-check", "drives", "part-ok", "merge",
                 "validate", "table", "r1-check"):
        s = sub.add_parser(name)
        s.add_argument("--repo", type=Path, required=True)
        if name == "parts-check":
            s.add_argument("--parts", required=True)
        if name in ("drives", "table", "merge"):
            s.add_argument("--out", type=Path, required=name != "table")
        if name in ("part-ok", "validate", "table"):
            s.add_argument("--file", type=Path, required=True)
        if name == "part-ok":
            s.add_argument("--players", nargs="+", required=True)
        if name in ("part-ok", "merge"):
            s.add_argument("--head", default=None)
            s.add_argument("--smoke", action="store_true")
        if name == "merge":
            s.add_argument("--parts-dir", type=Path, required=True)
            s.add_argument("--names", nargs="+", required=True)
        if name == "table":
            s.add_argument("--drives", type=Path, default=None)
    a = ap.parse_args(argv)
    repo = a.repo.resolve()
    if a.cmd == "python-check":
        return fail(python_check(repo), "the python")
    if a.cmd == "lock-yaml":
        return fail(lock_yaml_problems(repo, sys.stdin.read()), "the lock's cell lock")
    if a.cmd == "parts-check":
        return fail(parts_problems(repo, parts_spec(a.parts)), "the part table")
    if a.cmd == "drives":
        d = drives(repo)
        a.out.write_text(json.dumps(d, indent=1) + "\n")
        for c, x in d.items():
            print(f"  {c}: {x if x else 'none'}")
        return 0
    if a.cmd == "part-ok":
        b = json.loads(a.file.read_text())
        now = None if a.smoke else cells_now(repo)
        bad = part_problems(repo, b, a.players, a.head, a.smoke, now)
        if not bad:
            print(f"part {a.file.name}: {sorted(a.players)} complete")
        return fail(bad, f"part {a.file}")
    if a.cmd == "merge":
        ev = setup(repo)
        out = a.out.resolve()
        if not a.smoke and out != (repo / "results/v4/v43_baselines/dev.json").resolve():
            return fail([f"a binding merge writes results/v4/v43_baselines/dev.json, not {out}"],
                        "the merge")
        if a.smoke and out == (repo / "results/v4/v43_baselines/dev.json").resolve():
            return fail(["a smoke merge never writes the baselines' path"], "the merge")
        parts = [(n, a.parts_dir / f"{n}.json") for n in a.names]
        bad = [f"{p} missing" for _, p in parts if not p.exists()]
        if not bad and a.head is not None:
            bad = [f"{n}: ran at {json.loads(p.read_text()).get('git', {}).get('commit')}, "
                   f"HEAD is {a.head}" for n, p in parts
                   if json.loads(p.read_text()).get("git", {}).get("commit") != a.head]
        if not bad and not a.smoke:
            now = cells_now(repo)
            for n, p in parts:
                b = json.loads(p.read_text())
                players = b.get("players") or []
                bad += [f"{n}: {x}" for x in part_problems(repo, b, players, a.head, False, now)]
        if bad:
            return fail(bad, "the merge")
        try:
            data = merge(repo, parts, a.smoke)
            out.parent.mkdir(parents=True, exist_ok=True)
            how = write_new(out, data, ev.dump)
        except ValueError as exc:
            return fail([str(exc)], "the merge")
        print(f"merged {len(parts)} parts, {len(data['players'])} players -> {out} ({how}); "
              f"complete {data['complete']}; bar {data['bar']}")
        return 0
    if a.cmd == "validate":
        b = json.loads(a.file.read_text())
        bad = validate_problems(repo, b)
        if not bad:
            print(f"{a.file}: every reader's check passed (the dev evaluator, figure 5.1, the "
                  "round check's baselines, every block's size)")
        return fail(bad, f"{a.file}")
    if a.cmd == "table":
        b = json.loads(a.file.read_text())
        est = json.loads(a.drives.read_text()) if a.drives and a.drives.exists() else None
        text = table(repo, a.file.resolve(), b, est)
        if a.out:
            a.out.write_text(text)
        print(text)
        return 0
    if a.cmd == "r1-check":
        bad = r1_problems(repo)
        if not bad:
            print("round 1's config: 5,000,000 steps, eval_paired_svf 10, loo_weight 0.75, "
                  "every_cell binding (pooled reported), seeds 0-2")
        return fail(bad, "round 1's settings")
    return 2


if __name__ == "__main__":
    sys.exit(main())
