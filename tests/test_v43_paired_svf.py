"""v4.3: the scheduler's validation paired with svf during training (training/scheduler_eval.py,
`TrainConfig.eval_paired_svf`) and the write-up's Figure 6.1 from it (scripts/plot_v43_model.py
--runs).

FIXTURES ONLY, nothing here is a result: two 512-step PPO runs through scripts/train.py on the
PLACEHOLDER timing fixtures (tests/data/placeholder_timing_{a,b}.json), one with the paired
reading and one without, to show the reading is logging only (the two trainings bit for bit
equal) and that what it logs is what the policy and svf do on those shifts. Validation-stream
shifts only; no set is opened; the policies mean nothing."""

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import yaml

from polypanda.scheduling import v43_eval as ev
from polypanda.scheduling.cell_timings import read_timing
from polypanda.training.scheduler_eval import validation_shifts

ROOT = Path(__file__).resolve().parents[1]
PH = ["tests/data/placeholder_timing_a.json", "tests/data/placeholder_timing_b.json"]


def script(name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.path.insert(0, str(ROOT / "scripts"))
    spec.loader.exec_module(mod)
    return mod


def _train(tmp: Path, name: str, paired: int) -> Path:
    env = yaml.safe_load((ROOT / "configs" / "cell_scheduler_v1.yaml").read_text())
    env.update(timing_cells=[], timing_files=PH, allow_placeholder=True)
    (tmp / "env.yaml").write_text(yaml.safe_dump(env))
    cfg = yaml.safe_load((ROOT / "configs" / "cell_scheduler_ppo.yaml").read_text())
    cfg.update(env_config=str(tmp / "env.yaml"), total_timesteps=512, eval_freq=256,
               eval_episodes=1, checkpoint_freq=256, eval_paired_svf=paired)
    cfg["ppo"].update(n_steps=256, batch_size=128, n_epochs=1)
    (tmp / f"{name}.yaml").write_text(yaml.safe_dump(cfg))
    out = subprocess.run([sys.executable, str(ROOT / "scripts" / "train.py"), "--config",
                          str(tmp / f"{name}.yaml"), "--name", name, "--runs-dir",
                          str(tmp / "runs")], cwd=ROOT, capture_output=True, text=True,
                         timeout=600)
    assert out.returncode == 0, out.stderr[-3000:]
    return tmp / "runs" / name


@pytest.fixture(scope="module")
def runs(tmp_path_factory):
    d = tmp_path_factory.mktemp("paired_svf")
    return {"on": _train(d, "on", 1), "off": _train(d, "off", 0)}


def _params(path: Path) -> dict:
    from stable_baselines3 import PPO
    return {k: v.numpy() for k, v in PPO.load(path, device="cpu").policy.state_dict().items()}


def test_the_paired_reading_leaves_training_unchanged(runs):
    """Same steps, same updates, same checkpoints and validation returns, with and without it."""
    on, off = runs["on"], runs["off"]
    for f in ("final_model.zip", "best_model.zip", "checkpoints/model_256_steps.zip",
              "checkpoints/model_512_steps.zip"):
        a, b = _params(on / f), _params(off / f)
        assert a.keys() == b.keys()
        assert all(np.array_equal(a[k], b[k]) for k in a), f
    ea, eb = np.load(on / "eval" / "evaluations.npz"), np.load(off / "eval" / "evaluations.npz")
    for k in ("timesteps", "results", "ep_lengths"):
        assert np.array_equal(ea[k], eb[k]), k
    ma, mb = (yaml.safe_load((r / "metadata.yaml").read_text()) for r in (on, off))
    assert ma["total_timesteps"] == mb["total_timesteps"] == 512
    assert not (off / "eval" / "paired_svf.jsonl").exists()


def test_what_the_paired_reading_logs(runs):
    """svf's per-shift judged/h and, at a validation, the policy's are those the cell model gives
    on those shifts (the policy: the checkpoint taken at the same step)."""
    from stable_baselines3 import PPO

    from polypanda.environments.cell_scheduler import ModelPolicyScheduler
    run = runs["on"]
    head = json.loads((run / "eval" / "paired_svf.json").read_text())
    rows = [json.loads(x) for x in (run / "eval" / "paired_svf.jsonl").read_text().splitlines()]
    assert [r["timesteps"] for r in rows] == [256, 512]
    assert head["shifts"] == validation_shifts(1)
    assert [s["n_modules"] for s in head["shifts"]] == [30, 40]
    assert all(2_000_000 <= s["shift_seed"] < 2_100_000 for s in head["shifts"])
    tms = {(t := read_timing(ROOT / f, allow_placeholder=True)).name: t for f in PH}
    assert set(head["cells"]) == set(tms) and all(c["placeholder"] for c in head["cells"].values())
    model = PPO.load(run / "checkpoints" / "model_512_steps.zip", device="cpu")

    def predict(obs, mask):
        return int(model.predict(obs, deterministic=True)[0])
    for v in ev.JUDGED:
        assert set(rows[-1]["variants"][v]["cells"]) == set(tms)
        pol_all, svf_all = [], []
        for name, tm in tms.items():
            svf = [round(ev.play_one(ev.SVF, v, tm, s)["judged_per_hour"], 4)
                   for s in head["shifts"]]
            assert head["svf_jph"][v][name] == svf
            p = ModelPolicyScheduler(predict, tm, True, "policy:check")
            got = [round(ev.play_one("policy:check", v, tm, s, policy=p)["judged_per_hour"], 4)
                   for s in head["shifts"]]
            assert rows[-1]["variants"][v]["policy_jph"][name] == got
            pol_all += got
            svf_all += svf
        assert rows[-1]["variants"][v]["pooled"] == ev.paired(pol_all, svf_all)


def test_the_paired_reading_is_for_the_scheduler_only(tmp_path):
    from polypanda.environments.tasks import task_spec
    from polypanda.training.config import TrainConfig
    from polypanda.training.runner import train
    cfg = TrainConfig(task="reach", eval_paired_svf=2)
    env_cfg = task_spec("reach").config_cls()
    with pytest.raises(ValueError, match="eval_paired_svf"):
        train(cfg, env_cfg, tmp_path / "never")
    assert not (tmp_path / "never").exists()
    with pytest.raises(ValueError, match="shifts per length"):
        validation_shifts(0)
    for name in ("cell_scheduler_ppo.yaml", "cell_scheduler_raw_ppo.yaml"):
        assert TrainConfig.from_yaml(ROOT / "configs" / name).eval_paired_svf == 10
    assert TrainConfig().eval_paired_svf == 0


def test_figure_6_1(runs, tmp_path, capsys):
    f = script("plot_v43_model")
    out = tmp_path / "figs"
    # a run trained without the paired reading: refused, and why
    assert f.main(["--runs", str(runs["off"]), "--smoke", "--out-dir", str(out)]) == 1
    assert "trained without eval_paired_svf" in capsys.readouterr().out
    # PLACEHOLDER timing: only with --smoke, never under docs/
    assert f.main(["--runs", str(runs["on"]), "--out-dir", str(out)]) == 1
    assert "PLACEHOLDER" in capsys.readouterr().out
    assert f.main(["--runs", str(runs["on"]), "--smoke", "--out-dir",
                   str(ROOT / "docs" / "figures")]) == 1
    assert "never committed" in capsys.readouterr().out
    assert not out.exists()
    assert f.main(["--runs", str(runs["on"]), "--smoke", "--out-dir", str(out)]) == 0
    assert (out / "v43_fig6_1.png").stat().st_size > 10_000
    d = json.loads((out / "v43_fig6_1.json").read_text())
    rows = [json.loads(x) for x in
            (runs["on"] / "eval" / "paired_svf.jsonl").read_text().splitlines()]
    for v in ev.JUDGED:
        pts = d["scenarios"][v]["on"]["points"]
        assert [p["timesteps"] for p in pts] == [256, 512]
        assert [p["mean_%"] for p in pts] == [r["variants"][v]["pooled"]["mean_%"] for r in rows]
        cells = rows[-1]["variants"][v]["cells"]
        assert pts[-1]["worst_cell_mean_%"] == min(c["mean_%"] for c in cells.values())
