# PolyPanda

**A robot arm that learns to run an electronics test cell, in simulation.** A Franka Panda on a rail serves three testers: it picks sensor modules off a belt, seats each one in a tight nest, closes the tester, and sorts the tested part. I trained four of its skills with reinforcement learning (PPO) and compared each with a script written for the same job, on the same held-out episodes.

![The learned pick and place beside the scripted ones, in real time](docs/figures/v4_2_learned_vs_scripted.gif)

*Learned (left) against scripted (right), in real time. Pick: 4.85 s against 6.95 s. Place: 4.50 s against 6.10 s. [Full video](https://github.com/Abdullah-Muz/polypanda/releases/tag/v4.2)*

**With the learned skills, the cell tests 16–21 % more modules per hour than the fully scripted cell,** for all three training seeds.

[Results](#results) · [How it works](#how-it-works) · [Lessons](#what-i-learned) · [Limitations](#limitations) · [Quickstart](#quickstart) · [Roadmap](#roadmap)

## Results

Each row is one run on held-out tests, after the policies were locked. Values are per training seed.

| Skill | Learned | Script | Verdict |
|---|---|---|---|
| **Insert** a module into a tight nest | 596 / 600 / 598 of 600 | 80.5 % | Far more reliable and 28 % faster; missed its 40 % time target and its force target |
| **Open and close** a tester's lid or drawer | 389 / 397 / 394 of 400 | 98.5 % | As reliable, 2.5× faster; met every target |
| **Pick** a module for insertion | 300 / 300 / 300 of 300 | 300 | 2.0–2.35 s faster. Two seeds win; seed 0 misses, because the insertion fails from 10 of its grasps (script: 2) |
| **Place** it in a tray pocket with 1 mm clearance | 620 / 619 / 623 of 624 | 624 | About 1.5 s faster; every seed wins |
| **The whole cell,** modules per hour | 63.7 / 66.2 / 66.2 | 54.7 | Every seed is faster, over six shifts |

**What didn't work:**

- **The learned pick and place press 1.7–1.9× harder than their scripts.** Both missed their force targets.
- **I can't show that the two newest skills help the whole cell.** With only the learned insertion and door, it already reaches 56.4 / 67.7 / 62.9 modules per hour. Adding the learned pick and place changes that by +7.3 / −1.5 / +3.3, which is within the noise. Seed 1's pick costs the cell 4.9 modules per hour. A [planning flaw I found later](docs/readme_v4_2_full.md#limitations) makes these comparisons less certain for seeds 0 and 1.
- **Seed 1 left 14 modules untested,** against 4 for the scripted cell.
- **Two skills failed to learn:** unloading a tester and showing a module to the camera. They stay scripted, and the results above use a scripted scheduler.

**How I keep it honest:** I commit every target before the training it judges. Final tests run once, after the policies are locked, and misses are reported next to wins. [All results](docs/results.md) · [Targets and rules](docs/v4_2_targets.md)

![One tight insertion three ways: pushed straight down, by a force-guided search, and by the learned policy](docs/figures/v41_short.gif)

*The same insertion three ways. Pushing straight down damages the nest. A force-guided search takes 8.4 s. The learned policy takes 6.3 s, trained with no demonstrations.*

## How it works

Blue steps are learned; grey steps are scripted.

```mermaid
flowchart LR
    S[choose<br/>a tester] --> O[open it]
    O --> U[unload the<br/>tested module]
    U --> V[inspect]
    V --> P[place in tray<br/>or FAIL bin]
    P --> K[pick the<br/>next module]
    K --> I[insert it]
    I --> C[close; the<br/>test runs]
    C --> S
    classDef learned fill:#2563eb,stroke:#1e40af,color:#ffffff
    classDef scripted fill:#e5e7eb,stroke:#6b7280,color:#111827
    class O,P,K,I,C learned
    class S,U,V scripted
```

- **Policies:** PPO networks running at 20 Hz. They sense the arm, contact forces and an estimated position of the target, not images.
- **Training:** the insertion, pick and place use reinforcement learning alone. The door starts from a cloned teacher.
- **Safety layer:** under the learned insertion, a compliant controller limits contact force.
- **Baselines:** the pick and place scripts are tuned to move as fast as the shared speed limits allow, so a time win can't come from a slow script.

## What I learned

1. **Judge a skill by the next skill.** Seed 0's pick held every module, but some grasps made the insertion fail.
2. **Test the whole system.** Running the full cell exposed 8 controller bugs that no single-skill test could see. Reading the code around them found 6 more.
3. **A policy exploits whatever you leave unpriced.** I rewarded speed and only punished damage, so the policies paid for speed with force.
4. **If every clumsy try scores worse than doing nothing, PPO learns to do nothing.** The first insertion policies hovered above the nest. Starting near the goal, softening contact and rewarding progress fixed it.
5. **Measure what a skill adds, not the system it joins.** Without the leave-one-out tests, the newest skills would have taken credit for older ones.

[More lessons, from every release](docs/readme_v4_2_full.md#what-i-learned)

## Limitations

- **Simulation only.** Nothing here has run on a real robot.
- **No policy sees images.** In the test cell, positions come from a simulated estimate with added error.
- **Simplified grasping.** Once a grip is verified, the part is fixed to the hand while it's carried.
- **My own baselines.** I wrote the scripts for this project; they aren't industrial controllers.
- **A small whole-cell test.** Six shifts of 30 modules show the gain over scripts, not the effect of each skill.

[Every limitation and disclosure](docs/readme_v4_2_full.md#limitations)

## Quickstart

Needs Linux or WSL2, git and [uv](https://docs.astral.sh/uv/). No GPU.

```bash
git clone https://github.com/Abdullah-Muz/polypanda.git && cd polypanda
scripts/fetch_assets.sh                  # the Panda model
uv sync                                  # Python and packages
uv run python scripts/verify_install.py  # quick check
scripts/fetch_models.sh                  # trained policies (370 MB)
```

Watch the scripted cell with the learned door (needs a display):

```bash
uv run python scripts/view_test_cell.py --door run:runs/door_v3_ppo_r3_seed0@final --speed 2
```

Check the headline result yourself. This rescores the committed cell shifts in about 10 seconds and needs no models:

```bash
uv run python scripts/v42_cell_report.py results/v4/v42_cell/final --json /tmp/report.json
```

Run the learned pick against the script on 10 episodes, in under 2 minutes:

```bash
MUJOCO_GL=egl uv run python scripts/evaluate_pick_policy_dev.py runs/cell_pick_r3_seed1 \
    --n 10 --out /tmp/pick.json
```

[Every other command](docs/readme_v4_2_full.md#quickstart), including the tests, the full cell and the videos.

## Roadmap

| Release | What it added | Status |
|---|---|---|
| v1–v3 | Cube pick-and-place, towers built to order, rebuilding after knocks | [Done](docs/recovery.md) |
| v4.0 | A door policy for machines it has never seen: 99.6 % success, 3.6× faster than the script | [Done](docs/results.md#v40-a-learned-door-for-machines-it-has-not-seen) |
| v4.1 | The test cell, with learned insertion and door | [Done](docs/v4_1_targets.md) |
| v4.2 | Learned pick and place | [Done](docs/v4_2_targets.md) |
| v4.3 | A learned scheduler, judged in a model of the cell. **It missed its target** of matching the best of seven hand-written rules: all three seeds miss with 45 s tests, and one of three with longer tests and retests. On average it is 0.1–0.5 % behind. In the simulated robot cell, two seeds were 9.4 % and 4.6 % slower than a simple rule, and two left modules untested | [Done](docs/v4_3_summary.md) |
| v4.4 | A second try at the learned unload. **It missed its target,** a learned unload and place working as one chain. The new place failed its pilot check twice, so I stopped after two of three allowed rounds and never trained the unload. No model is released | [Stopped](docs/v4_4_summary.md) |

## More

- **[Full project page](docs/readme_v4_2_full.md):** every table, figure and disclosure up to v4.2
- **[Model cards](docs/model_cards.md)** for each published policy
- **Code:** environments, controllers and training in [`src/polypanda`](src/polypanda), settings in [`configs`](configs), raw results in [`results`](results)

Built with [MuJoCo](https://mujoco.org), the [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie) Panda model, [Stable-Baselines3](https://github.com/DLR-RM/stable-baselines3) and [Gymnasium](https://gymnasium.farama.org). [References](docs/readme_v4_2_full.md#acknowledgements-and-references)

MIT license, see [LICENSE](LICENSE).
