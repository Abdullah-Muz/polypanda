# v4.2 trays: real pockets, and the scripted place fixed

*Built and measured 2026-11-29 on branch `v42-trays` (from main `94df9e8`). Follows [v4_2_probes.md](v4_2_probes.md), section 3. Raw results: `results/v4/v42_trays/*.json`. No training and no evaluation sets were used. Rates are given with Wilson 95 % intervals.*

## 0. The short version

- **Spec, from real trays:** a thermoformed ESD kitting tray holds formed features to ±0.5–0.76 mm and has 3°+ of draft and rim radii of about the sheet's thickness. So a 40 mm module's pocket is about **1 mm per side with a lead-in of about 1.5 mm**. No source I found states a per-side clearance outright; the 1 mm is derived from the tolerances (section 1).
- **Built:** physical pockets for the PASS and REWORK trays (`TestCellConfig.tray_walls`, with clearance, chamfer, wall height, thickness and friction as fields), a physical "in a pocket" rule, and the place's yaw fix (`TestCellController.square_place`). **All off by default; v4.1 reproduces bit for bit** (checked against main).
- **Measured** (the fixed scripted place, camera sensing, the compliant unload upstream, 150 places each):

| Clearance per side | 1 mm | 1.5 mm | 2 mm | 3 mm |
|---|---|---|---|---|
| Seated | **87.3 %** (81.1–91.7) | 95.3 % (90.7–97.7) | 97.3 % (93.3–99.0) | 100 % (97.5–100) |
| Missed (all: leaning on a wall) | **12.7 %** (8.3–18.9) | 4.7 % (2.3–9.3) | 2.7 % (1.0–6.7) | 0 % (0–2.5) |

None tipped over or reached a neighbour, and a full tray changes nothing. The place takes 6.9 s. Without the yaw fix, 28 % miss at 2 mm instead of 2.7 %.
- **Recommendation: 1 mm per side, 1.5 mm lead-in.** It is the realistic spec, and it leaves the scripted place about 13 points short. That is smaller than the probes' flat-bench estimate (59 %), so plan the comparison for a gap of about 10 points, and try a stronger scripted place (force-guarded, or check-and-retry) before crediting a learned one.

## 1. What real trays use

I looked for published numbers on how much room a tray pocket leaves around a part of about this size (40 × 40 × 60 mm, keyed with a rib), how its walls are shaped, how tall they are, and how far apart the pockets are. Sources I opened:

1. **Kiva Container, "When to thermoform and how to design for it"** ([link](https://www.kivacontainer.com/when-to-thermoform-and-how-to-design-for-it/)). Minimum draft on a female (cavity) tool 3° (textured 5–7°); a cavity no deeper than half its narrowest opening; **formed features ±0.030 in (±0.76 mm) by default, ±0.020 in (±0.51 mm) on light gauge; trimmed or CNC-machined features ±0.010 in (±0.25 mm)**.
2. **Bayer (now Covestro) thermoforming design guide** ([PDF, plasticsmfg.net](https://plasticsmfg.net/wp-content/uploads/2022/03/Thermoform-Design-Guide.pdf)), mould design: drafts of at least 3–4°; every radius at least the sheet's thickness; undercuts under 0.5 mm.
3. **TopLine's table of JEDEC matrix trays** ([PDF](https://topline.tv/drawings/pdf/trays/Tray_JEDEC_Matrix_IC_Tray_ALL.pdf), JEDEC CO-029 / CS-004 outlines). For a **40 × 40 mm BGA body the JEDEC tray (CO-029AT) has 3 × 7 pockets on a 42.3 mm pitch** both ways; a 45 mm body 51.0 × 75.9 mm; a 40 mm QFP (CS-004AF, leads around the body) 50.6 × 77.5 mm.
4. **Intel Packaging Databook, chapter 10 (2004)** ([PDF](https://www.intel.com/content/dam/www/public/us/en/documents/packaging-databooks/packaging-chapter-10-databook.pdf)), drawings of injection-moulded JEDEC trays: draft called out at 7° per side on the tray's walls and 2–3° on other features; outer size 12.7 × 5.35 in.

Also opened, qualitative only: ECP Plastic Trays' tray design guide and automation-tray page (cavities "sized to fit part" or contacting it only in places; locate a robot on formed features, not the trimmed edge; clearance sections for the gripper) and Malaster's thermoformed-packaging handbook (ESD tray sheet 0.015–0.050 in, 0.4–1.3 mm; "tighter is not automatically better"). **None of them states a clearance per side for a part this size.** So the clearance below is derived, not quoted:

- A pocket must still take the part when the tray is at the bad end of its tolerance. A thermoformed tray holds ±0.5–0.76 mm on formed features, so **about 1 mm per side nominal** is the tightest a formed kitting tray can be made reliably (0.25–0.5 mm left in the worst case, about 1.75 mm in the best). A machined tray (±0.25 mm) could go to about 0.5 mm.
- JEDEC trays are much tighter: on a 42.3 mm pitch for a 40 mm body, the wall and both clearances share 2.3 mm, so the clearance is a few tenths of a millimetre per side. They are made for vacuum nozzles with vision alignment, not a two-finger gripper.
- The walls' top: a formed tray has a rim radius of at least the sheet's thickness (about 1 mm) and 3° of draft (0.4 mm over an 8 mm wall). Together they act as a **lead-in of about 1.5 mm**, modelled here as a 45° chamfer.
- Pitch: the JEDEC pitch leaves no room for open fingers. The cell's two-finger grasp needs room beside the module in the direction the fingers close, so the cell's 100 × 75 mm pitch is kept.

**Proposed spec:** clearance **1.0 mm per side** (a thermoformed ESD kitting tray; 0.5 mm machined), a **1.5 mm 45° lead-in** at the top of the walls, walls **8 mm** tall (as the drawn dividers, under the open fingers, which stay 19 mm and more above the bench), 4 mm thick, the **cell's pitch kept** (100 mm radially, 75 mm across), a relief for the rib in each wall, and a tray friction of 0.4 (a polymer tray on a polymer housing; an assumption, not from a source). 2 and 3 mm per side are looser than any tray I found; they are measured below as a sensitivity check.

## 2. What was built

![The PASS tray with physical pockets](figures/v4_2_tray_pockets.png)

**Physical pockets** (`simulation/test_cell.py`, new `TestCellConfig` fields; **all off by default**):

| Field | Default | What it is |
|---|---|---|
| `tray_walls` | `False` | Physical pockets in both trays (PASS 2 × 4, REWORK 2 × 2). Off: v4.1's drawn trays, unchanged. |
| `tray_clearance` | 1.0 mm | Per side, between the module's body and a wall, at the wall's foot. At least 0.25 mm (what the stiff contacts resolve). |
| `tray_chamfer` | 1.5 mm | The 45° lead-in at the walls' top (0: square-edged walls). |
| `tray_wall_height` | 8 mm | Over the bench, as the drawn dividers. |
| `tray_wall` | 4 mm | Each wall's thickness. |
| `tray_friction` | 0.4 | Module on the pocket's walls and floor. The walls' geoms have priority, so MuJoCo uses this value instead of the larger default 1.0, at which a 45° lead-in would hold a module rather than guide it. |

With `tray_walls` on:
- Every pocket gets four walls, built like the testers' nests: a straight part, a sloped slab for the lead-in and a block behind it. Each wall has a gap in its middle for the rib (the rib's half width plus the clearance, the chamfer and 0.5 mm on each side), so a keyed module fits any of the four ways round. The walls are drawn in the dividers' colour inside the drawn cells; the drawn dividers, lip and sign stay as they are. The tray's 0.5 mm floor collides. All contacts are "stiff", as the module's.
- **"In a pocket" is physical** (`pocket_holding`, `TestCell.in_pocket`; `pocket_of` uses it). The module must rest on the pocket's floor (bottom within 1 mm), stand upright within 3°, and have its centre within the clearance + 0.5 mm of the pocket's centre along both tray axes. v4.1's rule (within 12 mm of the centre, on the bench, within 8° of upright) stays for drawn trays.
- `free_pocket` counts a pocket as taken by any module on or near it, so one stuck on its walls counts too.
- `sort` sets the module down onto the floor, waits `settle_steps`, then checks it with the physical rule. A module that is not in its pocket is a failed sort, and an operator takes it away (as for a module that fell over in v4.1).

**The place's yaw fix** (`control/test_cell.py`):
- `TestCellController(..., square_place=None)`. None means on exactly when the trays have walls. With the defaults it is **off, so v4.1's place is unchanged**.
- When on, `place_at(part, xy, square_to=tray angle)` turns the hand by the smallest angle that brings the module's sides square to the tray's axes (`squared_yaw`). It does this instead of keeping the carry posture's direction to the pocket, which turned every module by the pocket's bearing from the robot's base.
- `ScriptedCell.place` takes an optional `yaw` and `floor`. Their defaults reproduce its old behaviour exactly.

**Defaults are bit for bit v4.1.** I checked this two ways:
- `tests/test_tray_pockets.py`: with the walls off, the trays add only collision-free drawn geoms (the same count as before), and the model's arrays do not depend on any pocket field.
- Main vs this branch, the same script (kept out of the repo), run once on main's source and once on this branch's: the default cell's model arrays (sizes, poses, contact, friction and priority parameters), and a 10-module shift (the line's door, the straight-down insertion, 2 s tests) that sorts every module into the PASS tray and swaps the tray once. The model arrays, the records, the events, the activities, the final `qpos` and the simulated time were all identical.

## 3. The fixed scripted place, measured under camera sensing

**Set-up** (`probes/pr_tray_place.py`). The chain is the probes' (`pr_extract.py`): the same 150 episodes, seeds, seated start and tester mix (51 A, 53 B, 46 C).
- **The unload** is aimed at the camera's estimate of the module in the nest and uses the compliant pull (v4.2's extraction baseline). Every one of the 150 came out held in every run.
- **The tray.** InsertionEnv's own bare scene gets the PASS tray added, with walls. Each module goes to pocket `i mod 8` (about 19 per pocket).
- **Sensing, as a real cell would have it:**
  - the pocket's centre comes from the camera (σ 0.8 mm per axis, clipped at 3 mm), and its yaw from the insertion's yaw belief (σ 0.5°, clipped at 2°);
  - the module's place in the hand is what the cell believed at the grasp, not where the pull left it (median 0.7 mm off, p90 1.6 mm, max 2.6 mm in the probe).
- **The fixed place.** The hand is turned so that the module's sides (believed square in the hand) line up with the believed pocket. Then come ScriptedCell.place's moves: over the believed pocket, straight down with the hand in closed loop on its believed target, release 4 mm over the floor, and rise.
- **Outcome**, after the hand has risen and 1 s of settling, by the cell's physical rule. Seated means in its own pocket. Jammed means near the pocket but not in it: leaning on a wall or held up on its top or lead-in. Tipped means fallen over (> 30°). Neighbour means in another pocket or resting on a module there.
- The module–tray force is watched every 2 ms. The place time runs from arriving at the tray's stop to the hand back at the carry height.

| 150 places each, fixed yaw, empty tray | **1 mm per side** | 1.5 mm | 2 mm | 3 mm |
|---|---|---|---|---|
| **Seated** | **87.3 %** (81.1–91.7) | 95.3 % (90.7–97.7) | 97.3 % (93.3–99.0) | 100 % (97.5–100) |
| **Jammed on a wall or chamfer** | **12.7 %** (8.3–18.9) | 4.7 % (2.3–9.3) | 2.7 % (1.0–6.7) | 0 % (0–2.5) |
| Tipped (fallen over) | 0 % (0–2.5) | 0 % (0–2.5) | 0 % (0–2.5) | 0 % (0–2.5) |
| Landed in or on a neighbour | 0 % (0–2.5) | 0 % (0–2.5) | 0 % (0–2.5) | 0 % (0–2.5) |
| Module stopped on a wall during the descent (> 1 mm short of the release height) | 30.7 % (23.8–38.5) | 12.0 % (7.7–18.2) | 4.0 % (1.8–8.5) | 0.7 % (0.1–3.7) |
| Contact force in the place, median / p90 / max (N) | 24.7 / 32.2 / 44.0 | 22.3 / 29.3 / 41.5 | 21.1 / 28.3 / 45.1 | 19.8 / 24.1 / 31.7 |
| Place time, median / p90 (s); with the drive from the tester | 6.9 / 7.0; 13.3 | 6.9 / 7.0; 13.3 | 6.9 / 7.0; 13.3 | 6.9 / 7.0; 13.3 |
| Seated modules: tilt / yaw to the tray, median (max) | 0.0° (0.0°) / 0.3° (2.1°) | 0.0° / 0.8° (3.9°) | 0.0° / 1.0° (5.1°) | 0.0° / 1.4° (5.1°) |
| Seated by tester (A / B / C) | 42/51, 46/53, 43/46 | 48/51, 50/53, 45/46 | 49/51, 51/53, 46/46 | 51/51, 53/53, 46/46 |
| Seated by pocket: the outer columns (0, 3, 4, 7; bearing 11–14°) / the middle ones | 63/75 / 68/75 (worst: pocket 7, 12/18) | 69/75 / 74/75 (worst: pocket 3, 15/19) | 71/75 / 75/75 | 75/75 / 75/75 |

What the numbers mean:
- **Every miss is the same kind**: one bottom edge of the module landed on a wall's top, the other dropped into the pocket, and the module leans about 11° (asin(8 mm / 40 mm): a wall's height across the module's width). None fell over and none reached a neighbour (the pockets are 75 and 100 mm apart). The cell's physical check catches every one of them: the module is neither on the floor nor upright.
- **The lead-in matters a lot.** At 1 mm, 31 % of modules stopped on a wall while going down, but most of them slid in on the 45° lead-in when released. The probes' flat-bench estimate (no walls or chamfer: 59 % missed at 1 mm, 22 % at 2 mm, 2.7 % at 3 mm) overstated the misses about 5–8 times.
- **Most misses are in the outer columns** (pockets 0, 3, 4, 7: 12 of the 19 misses at 1 mm, 6 of 7 at 1.5 mm). These are the farthest reaches with the largest wrist turns (11–14°), and the module's yaw is least accurate there.
- The contact force (median 20–25 N, at 3 mm as at 1 mm) is mostly the module touching the floor during the descent. The cell's vertical move dips below its 4 mm release height before it settles (the module ends a median 0.7 mm and up to 2.3 mm low), as in v4.1's place on the bench. No place went above 45 N.
- The place takes 6.9 s, and the time hardly varies (it is the scripted moves' own time).

**Into a tray that already holds parts** (`--filled`). The other seven pockets each hold a module, seated, its rib pointing out. The episodes are the same 150.

| 150 places each | 1 mm, empty | 1 mm, filled | 2 mm, empty | 2 mm, filled |
|---|---|---|---|---|
| Seated | 87.3 % (81.1–91.7) | 87.3 % (81.1–91.7) | 97.3 % (93.3–99.0) | 98.0 % (94.3–99.3) |
| Landed in or on a neighbour | 0 % | 0 % (0–2.5) | 0 % | 0 % (0–2.5) |
| A neighbour moved more than 0.5 mm | – | 0 % (0–2.5); largest 0.0 mm | – | 0 % (0–2.5); largest 0.0 mm |

The neighbours change nothing. At 1 mm every outcome is the same as with the tray empty; at 2 mm one place of 150 differs (a jam became seated, the simulation's sensitivity). Neither the module nor the open fingers ever touched a neighbour. With pockets 75 and 100 mm apart, a 40 mm module and fingers that open 80 mm along the radius, there is 35 mm of room or more. A tray on JEDEC's 42 mm pitch would be a different matter, but the cell's two-finger grasp cannot use one.

**Without the yaw fix** (v4.1's place, turned by the pocket's bearing). The same chain, the first 75 episodes, at 2 mm:

| 2 mm, the same 75 episodes | Yaw fixed | v4.1's place |
|---|---|---|
| Seated | **97.3 %** (90.8–99.3) | **72.0 %** (61.0–80.9) |
| Lost / gained against the fix (paired) | | 21 lost, 2 gained |
| Jammed | 2.7 % | 28.0 % (19.1–39.0), 5 of them level on a wall's top |
| Largest place force | 37.8 N | 52.6 N (1 place above 50 N) |
| Seated modules' yaw to the tray, median / max | 1.0° / 5.1° | 2.8° / 5.8° (the walls turned them part of the way) |

Pockets 0, 3 and 7 (bearing 11–14°) seated only 5/10, 2/9 and 3/9. The middle columns (bearing 4–5°) mostly went in, turned by the lead-in. The probes predicted 75 % misses at 2 mm on the flat bench; the lead-in rescues part of them, and the fix rescues nearly all.

## 4. Recommendation

**Use 1 mm per side with a 1.5 mm lead-in for v4.2.**
- **It is the realistic spec.** It is about the tightest clearance a thermoformed ESD kitting tray holds reliably (its formed features are ±0.5–0.76 mm). Looser pockets are possible, but they would be a choice made for the robot's sake, not what a tray supplier would quote for a 40 mm part.
- **It leaves room to win.** The fair scripted baseline (yaw fixed, camera sensing, the compliant unload upstream) misses **12.7 % (8.3–18.9)** at 1 mm, against 4.7 % (2.3–9.3) at 1.5 mm, 2.7 % (1.0–6.7) at 2 mm and 0 % at 3 mm. At 2 mm a learned place could gain at most about 3 points, which needs well over 150 episodes per arm to show. 1.5 mm (a generous formed tray) leaves about 5 points: possible, but thin. At 1 mm the gap is about 13 points, and every miss is a physical, detectable failure: a module leaning on a wall, which an operator must clear.
- The failure is the same physics as v4.1's insertion: a part coming straight down onto a lead-in, with millimetres of error the script cannot see. That is where force feedback helped before.

## What this means for the v4.2 plan

1. **The scripted place's fix is in, behind a flag** (on with real pockets). Any learned place must be compared with the fixed script, never with v4.1's: the bug alone costs 25 points at 2 mm.
2. **The headroom is smaller than the probes suggested.** The probes' flat-bench estimate said 59 % missed at 1 mm and 22 % at 2 mm; with walls, a realistic lead-in and plastic friction it is 12.7 % and 2.7 %. Plan the learned-place evaluation for a gap of about 10 points (at 1 mm), not 40–50. Telling 87 % from 97 % at 80 % power takes about 120 places per arm (fewer if they are paired episode for episode).
3. **A stronger scripted baseline may exist, and should be tried before a learned place is claimed to win.** Every miss is a module leaning about 11° on one wall, after the descent stopped on the wall (31 % of descents at 1 mm stop short; most slide in on release). Two scripted improvements were not tried here: a force-guarded descent that backs off and re-centres when it meets the wall early (as the compliant pull does for extraction), and a check-and-retry that lifts a leaning module and sets it down again. If either closes most of the 13 points, the learned place's headroom is time, not success, as for extraction.
4. **Time is the other axis.** The place takes 6.9 s (13.3 s with the drive from the tester), and almost all of it is the scripted moves' own speed (a 0.1 m/s vertical move down 0.28 m and back up).
5. **Neighbours do not matter at the cell's pitch.** A full tray changes nothing, so "placing into a tray that already holds parts" is not a separate difficulty here. It would be one with a denser tray, but the cell's two-finger, radial grasp needs this pitch.
6. **The outer columns are the hardest** (12 of the 19 misses at 1 mm). An evaluation set should cover all pockets evenly.

## 5. Caveats

- **The friction is an assumption** (0.4: a polymer tray on a polymer housing, from the usual 0.3–0.5 range; no source was opened for it). It matters, because a lower friction lets a module slide off the lead-in more easily. MuJoCo's default 1.0 would hold a module on the 45° lead-in instead of guiding it.
- **The lead-in is a 45° chamfer** standing in for a formed tray's rim radius plus draft. The walls themselves are vertical (3° of draft would add 0.4 mm at the top of an 8 mm wall).
- **The rib relief is generous** (an 18 mm gap in each wall at 1 mm clearance, so the module fits any of four ways round). A tray keyed to the rib, one way round, would be tighter and need the rib's direction known at the place.
- **The module's place in the hand is the grasp-time belief.** The cell does not look again before placing (the probes found that a second σ 0.8 mm look would add error). Its yaw in the hand is believed square, because the fingers square it.
- **The place in the cell itself (`sort`) still tracks the module's true position** (closed loop, as in v4.1). The camera-sensing numbers here come from the probe's place, which aims at the believed pocket and grasp. The cell code supplies the geometry, the physical check and the yaw fix.
- With walls on, the walls of the REWORK tray (under the vision station) may appear in the vision camera's background. That was not checked, and the default (walls off) is unaffected.
- Sample sizes: 150 places per clearance (75 without the fix), from one stream of 150 episodes. The filled-tray runs reuse the same episodes.

## Files

- Code: `src/polypanda/simulation/test_cell.py` (the pocket fields, `pocket_holding`, `tray_frame`, `pocket_relief`, `_add_pocket_walls`, `TestCell.in_pocket`, `pocket_of` and `free_pocket` with walls), `src/polypanda/control/test_cell.py` (`square_place`, `place_at(..., square_to, floor)`, `squared_yaw`, `sort`), `src/polypanda/control/scripted_cell.py` (`place(..., yaw, floor)`).
- Tests: `tests/test_tray_pockets.py`.
- Probe: `probes/pr_tray_place.py` (the place chain), `probes/pr_tray_analyze.py` (the tables above).
- Results: `results/v4/v42_trays/c1.json`, `c2.json`, `c3.json` (empty tray), `c1_filled.json`, `c2_filled.json`, `c2_noalign.json` (v4.1's place), `c1p5.json`.
- Re-run: `uv run python probes/pr_tray_place.py --clearance 1 --out <json>` (`--filled`, `--align off`, `--chamfer`, `--pull script`), then `uv run python probes/pr_tray_analyze.py <json> ...`.
