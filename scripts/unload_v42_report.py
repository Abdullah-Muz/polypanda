"""v4.2 the unload skill: each locked seed against the speed-matched script on the same one-shot
set's episodes, by the pre-registered targets (docs/v4_2_targets.md sections 3 and 4.3), from
scripts/evaluate_unload_v42.py's outputs. As scripts/pick_v42_report.py for the pick.

- U1 reliable: at least 297/300 out and held, no jam, not cocked over 2 deg in the hand, nest force
  never over 50 N (the env's success; at most 1 % failures on a set of another size), and not
  significantly worse than the script (exact McNemar on the discordant episodes: more failures and
  p < 0.05 misses). The success's 95 % Wilson interval; jams, cocked and over-50 N counted apart.
- U2 faster: the paired median of (policy - script) time over the episodes both succeed on, at
  most -0.5 s, its 95 % bootstrap interval wholly below 0.
- U3 gentler: the nest force's p90 (2 ms, the whole unload) at least 20 % under the script's, the
  paired bootstrap interval of the difference excluding 0 (below it).
- The verdict per seed: win (U1, and U2 or U3), tie (U1, no win), miss (U1 fails).
Bootstrap: 10,000 resamples of the paired episodes, numpy default_rng(20261204), the development
read's (scripts/evaluate_unload_policy_dev.compare, which computes U1-U3 here too).
Beside it, no bar: the module's place in the hand at the hand-off against the cell's belief
(centred at the TCP), for the policy and the script (evaluate_unload_policy_dev.in_hand_summary),
and the episodes over 3 mm only for one of them. On the stretch set every number is reported, with
no bar.

  python scripts/unload_v42_report.py --script <json> --policy seed0=<json> ... --out <json>
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from evaluate_unload_policy_dev import (  # noqa: E402
    IN_HAND_BELIEF,
    IN_HAND_OVER_MM,
    _over,
    compare,
    in_hand_summary,
)
from place_v42_report import wilson  # noqa: E402

FINAL = "unload_final_v1"


def seed_report(pol: dict, scr: dict) -> dict:
    """One locked seed's run against the script's on the same episodes."""
    P, S = pol["rows"], scr["rows"]
    if (pol["summary"]["set_digest"] != scr["summary"]["set_digest"]
            or pol["summary"]["set"] != scr["summary"]["set"] or len(P) != len(S)):
        raise SystemExit("the policy's and the script's runs are not on the same episodes")
    c = compare(P, S)
    n = len(P)
    ok = sum(bool(p["success"]) for p in P)
    c["U1"]["success"] = f"{ok}/{n}"
    c["U1"]["success_wilson_95"] = [round(x, 4) for x in wilson(ok, n)]
    c["U1"]["script_success_wilson_95"] = [
        round(x, 4) for x in wilson(sum(bool(s["success"]) for s in S), n)]
    over = f"pads_or_fingers_over_{IN_HAND_OVER_MM:g}mm"
    c["verdict"] = c.pop("dev_read")
    return {**c,
            "policy": pol["summary"]["actor"],
            "in_hand_at_handoff": {
                "belief": IN_HAND_BELIEF, "policy": in_hand_summary(P),
                "script": in_hand_summary(S),
                over + "_only_policy_only_script": [
                    sum(_over(p) and not _over(s) for p, s in zip(P, S, strict=True)),
                    sum(_over(s) and not _over(p) for p, s in zip(P, S, strict=True))]}}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--script", required=True)
    ap.add_argument("--policy", nargs="+", required=True, help="name=json")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    scr = json.loads(Path(a.script).read_text())
    out = {"set": scr["summary"]["set"], "set_digest": scr["summary"]["set_digest"],
           "bars_apply": scr["summary"]["set"] == FINAL,
           "script": {"git": scr["git"], "actor": scr["actor"],
                      "summary": scr["summary"]["actor"]},
           "seeds": {}}
    for item in a.policy:
        name, path = item.split("=", 1)
        pol = json.loads(Path(path).read_text())
        out["seeds"][name] = {"git": pol["git"], "actor": pol["actor"], **seed_report(pol, scr)}
    print(json.dumps(out, indent=1))
    Path(a.out).write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
