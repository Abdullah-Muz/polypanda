# PolyPanda

**Reinforcement learning for a robot arm that runs an electronics test cell, in simulation.**

> **Status: closed, December 2026.** The project is finished and no further work is planned. [v4.3](https://github.com/Abdullah-Muz/polypanda/releases/tag/v4.3) is the final release of code and models.

A Franka Panda on a rail serves three testers: it picks sensor modules from a belt, inserts each into a tight test nest, works the testers' lids and drawers, and sorts the tested modules. Four of these skills are learned with PPO and compared with scripts written for the same jobs, on the same held-out episodes.

![The same 30-module shift run by the learned cell and by the scripted cell, side by side](docs/figures/cell_learned_vs_scripted.gif)

*The first 10 minutes of the same shift at 48× speed: four learned skills (left), all scripted (right). This is one development shift; the results below come from six held-out shifts. [Full 98-second film](https://github.com/Abdullah-Muz/polypanda/releases/tag/showcase-film) · [Pick and place in real time](docs/figures/v4_2_learned_vs_scripted.gif)*

**With the four learned skills, the cell tests 16–21 % more modules per hour than the fully scripted cell, for all three training seeds.** The learned insertion seats 99.7 % of modules, against 80.5 % for its script. Three of the four skills missed their force targets; the learned pick and place press 1.7–1.9× harder than their scripts.

## Results

Median times, learned against script.

| Skill | Learned, seeds 0 / 1 / 2 | Script | Speed | Targets missed |
|---|---|---|---|---|
| **Insert** into a tight nest ([clip](docs/figures/v41_short.gif)) | 596 / 600 / 598 of 600 | 483 of 600 | 6.3 s against 8.7 s | Time (target 40 % less), force |
| **Open and close** a lid or drawer | 389 / 397 / 394 of 400 | 394 of 400 | 2.5× faster | None |
| **Pick** for insertion | 300 / 300 / 300 of 300 | 300 of 300 | 4.65–5.05 s against 6.95 s | Force, centring; seed 0: insertion from its grasps |
| **Place** in a tray, 1 mm clearance | 620 / 619 / 623 of 624 | 624 of 624 | 4.50–4.55 s against 6.10 s | Force |
| **Whole cell**, modules per hour | 63.7 / 66.2 / 66.2 | 54.7 | 16 / 21 / 21 % more | Seed 1: untested modules |

Targets were committed before the training they judge, and each final test was run once, after the policies were locked. The pick and place scripts are tuned to move as fast as the shared speed limits allow. [All results](docs/results.md) · [Targets and rules](docs/v4_2_targets.md)

### Misses and caveats

- **The gain may not come from the pick and place.** With only the insertion and door learned, the cell reaches 56.4 / 67.7 / 62.9 modules per hour. Adding the other two changes that by +7.3 / −1.5 / +3.3, within the noise of six shifts. A [planning flaw found later](docs/readme_v4_2_full.md#limitations) makes this less certain for seeds 0 and 1.
- **The learned cells are less reliable.** They needed an operator 15 / 2 / 11 times and slammed a door 39 / 1 / 12 times; the scripted cell did neither. Seed 1 left 14 modules untested, against 4 for the scripted cell.
- **One pick policy hurts the insertion.** Seed 0 held every module, but the insertion failed from 10 of its 300 grasps, against 2 of the script's.
- **Unloading and the camera check are still scripted.** Both failed to learn at first. A later unload [passed its test](docs/nv_results.md), but only with a scripted rule that decides when it may grip, and the new place it needs failed in two of three seeds. Neither is used.
- **Scheduling is still scripted.** The learned scheduler [missed its target](docs/v4_3_summary.md) of matching the best of seven hand-written rules. In the simulated cell, two of three seeds were 9.4 % and 4.6 % slower than a simple rule.

## How it works

Blue steps are learned, grey steps scripted.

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

PPO networks run at 20 Hz on arm state, contact forces and an estimated target position. The insertion, pick and place train without demonstrations; the door starts from a cloned teacher. A compliant controller limits contact force during the learned insertion.

![The learned place at four points in training: two failures, then two successes](docs/figures/place_training.gif)

*The place at four points in training, on the same episode.*

## What I learned

1. **Judge a skill by the one that follows it.** A pick can hold every module and still make the insertion fail.
2. **PPO exploits what the reward leaves unpriced.** The pick and place rewards priced time and damage but not the force in between, so the policies traded force for speed.
3. **Test the whole system, and what each skill adds to it.** The full cell exposed 8 controller bugs that no single-skill test could see. Leaving skills out kept the newest from taking credit for older ones.
4. **PPO learns to do nothing if every clumsy attempt scores worse.** The first insertion policies hovered above the nest. Starting near the goal, softening contact and rewarding progress fixed it.

[More lessons](docs/readme_v4_2_full.md#what-i-learned)

## Limitations

- **Simulation only:** nothing here has run on a real robot.
- **No vision:** target positions are simulated estimates with added error.
- **Simplified grasping:** once a grip is verified, the part is fixed to the hand while carried.
- **My own baselines:** I wrote the scripts; they are not industrial controllers.
- **Small cell test:** six shifts of 30 modules per cell.

[Every limitation and disclosure](docs/readme_v4_2_full.md#limitations)

## Quickstart

Requires Linux or WSL2, git and [uv](https://docs.astral.sh/uv/); no GPU.

```bash
git clone https://github.com/Abdullah-Muz/polypanda.git && cd polypanda
scripts/fetch_assets.sh                  # the Panda model
uv sync                                  # Python and packages
uv run python scripts/verify_install.py  # quick check
scripts/fetch_models.sh                  # trained policies (370 MB)
```

Rescore the committed whole-cell results (about 10 seconds, no models):

```bash
uv run python scripts/v42_cell_report.py results/v4/v42_cell/final --json /tmp/report.json
```

Run the learned pick against the script on 10 episodes (under 2 minutes):

```bash
MUJOCO_GL=egl uv run python scripts/evaluate_pick_policy_dev.py runs/cell_pick_r3_seed1 \
    --n 10 --out /tmp/pick.json
```

[All other commands](docs/readme_v4_2_full.md#quickstart), including the viewer, tests and videos.

## Releases

| Release | Added | Outcome |
|---|---|---|
| v1–v3 | Cube pick-and-place, towers, recovery from knocks | [Scripts still ahead or level](docs/readme_v4_2_full.md) |
| v4.0 | Door policy for unseen machines | [99.6 % success, 3.6× faster; force target missed](docs/results.md#v40-a-learned-door-for-machines-it-has-not-seen) |
| v4.1 | Test cell, learned insertion and door | [Insertion time and force targets missed](docs/v4_1_targets.md) |
| v4.2 | Learned pick and place | [Results above](docs/v4_2_targets.md) |
| v4.3 | Learned scheduler | [Target missed](docs/v4_3_summary.md) |
| v4.4 | Second attempt at the unload | [Target missed; the new place failed its pilot checks, so the unload was never trained](docs/v4_4_summary.md) |
| After v4.4 | Third attempt: an unload and a new place | [Target missed: the unload passed, the place did not](docs/nv_results.md); no release |

## More

[Full project page, up to v4.2](docs/readme_v4_2_full.md) · [Model cards](docs/model_cards.md) · [Code](src/polypanda) · [Raw results](results) · [References](docs/readme_v4_2_full.md#acknowledgements-and-references)

Built with [MuJoCo](https://mujoco.org), the [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie) Panda model, [Stable-Baselines3](https://github.com/DLR-RM/stable-baselines3) and [Gymnasium](https://gymnasium.farama.org). MIT license, see [LICENSE](LICENSE).
