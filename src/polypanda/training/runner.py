"""Train an SB3 policy on a registered task and write a self-describing run directory.

Run directory layout:
  config.yaml, env_config.yaml        resolved configuration snapshots
  metadata.yaml                       policy registry entry (schemas, revisions, artifacts)
  best_model.zip, best_vecnormalize.pkl    best on the validation stream (not the test set)
  final_model.zip, final_vecnormalize.pkl
  checkpoints/, eval/evaluations.npz, tb/  (TensorBoard)
  stall_stop.json                     the early stop's decision (TrainConfig.stall_stop_at only);
                                      a run it stopped has stopped_* in place of final_* files
"""

import dataclasses
import hashlib
import pickle
import subprocess
import time
from datetime import UTC, datetime
from functools import partial
from pathlib import Path

import numpy as np
import torch
import yaml
from stable_baselines3 import PPO, SAC
from stable_baselines3.common.callbacks import CallbackList, CheckpointCallback, EvalCallback
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.running_mean_std import RunningMeanStd
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecNormalize

from polypanda.control.action_adapter import action_schema
from polypanda.environments.tasks import task_spec
from polypanda.simulation.assets import MENAGERIE_COMMIT
from polypanda.training import fixed_scale
from polypanda.training.callbacks import (
    GripWindowCallback,
    LogStdCeilingCallback,
    ReverseCurriculumCallback,
    RewardTermsCallback,
    SaveVecNormalizeCallback,
    StallStopCallback,
    StartCurriculumCallback,
)
from polypanda.training.config import TrainConfig
from polypanda.training.fixed_eval import FixedEpisodes, FixedEpisodesEvalCallback

REPO_ROOT = Path(__file__).resolve().parents[3]


def plain(obj):
    """Dataclass/tuple structure -> YAML-safe dicts and lists."""
    if dataclasses.is_dataclass(obj):
        obj = dataclasses.asdict(obj)
    if isinstance(obj, dict):
        return {k: plain(v) for k, v in obj.items()}
    if isinstance(obj, list | tuple):
        return [plain(v) for v in obj]
    return obj


def _git_state() -> dict:
    def run(*cmd):
        return subprocess.run(cmd, capture_output=True, text=True, cwd=REPO_ROOT,
                              check=False).stdout.strip()
    return {"commit": run("git", "rev-parse", "HEAD"),
            "dirty": bool(run("git", "status", "--porcelain", "--untracked-files=no"))}


def _lock_hash() -> str | None:
    lock = REPO_ROOT / "uv.lock"
    return hashlib.sha256(lock.read_bytes()).hexdigest()[:16] if lock.exists() else None


def _vec_env(env_cls: type, env_config, n_envs: int, seed: int, kind: str):
    cls = SubprocVecEnv if kind == "subproc" and n_envs > 1 else DummyVecEnv
    return make_vec_env(env_cls, n_envs=n_envs, seed=seed, vec_env_cls=cls,
                        env_kwargs={"config": env_config})


def linear_schedule(start: float, end: float, progress_remaining: float) -> float:
    """SB3 learning-rate schedule: `start` at the beginning of the run, `end` at its end."""
    return end + (start - end) * progress_remaining


def build_model(cfg: TrainConfig, env, tensorboard_log: str | None):
    params = dataclasses.asdict(cfg.algo_params)
    arch = list(params.pop("net_arch"))
    common = {"seed": cfg.seed, "device": "cpu", "verbose": 0,
              "tensorboard_log": tensorboard_log}
    if cfg.algorithm == "ppo":
        log_std = params.pop("log_std_init")
        per_action = isinstance(log_std, tuple | list)      # (v4.1: one value per action)
        # the noise ceiling is a callback (train: noise_ceiling), not a PPO argument
        if params.pop("log_std_final") is not None and not per_action:
            raise ValueError("log_std_final needs log_std_init per action")
        params.pop("log_std_anneal_steps")
        params.pop("log_std_anneal_start")
        policy_kwargs = {"net_arch": {"pi": arch, "vf": arch},
                         "log_std_init": 0.0 if per_action else log_std}
        final = params.pop("learning_rate_final")
        if final is not None:
            params["learning_rate"] = partial(linear_schedule, params["learning_rate"], final)
        model = PPO("MlpPolicy", env, policy_kwargs=policy_kwargs, **common, **params)
        if per_action:
            if len(log_std) != model.action_space.shape[0]:
                raise ValueError(f"log_std_init has {len(log_std)} values for "
                                 f"{model.action_space.shape[0]} actions")
            with torch.no_grad():
                model.policy.log_std.copy_(torch.as_tensor(log_std, dtype=torch.float32))
        return model
    return SAC("MlpPolicy", env, policy_kwargs={"net_arch": {"pi": arch, "qf": arch}},
               **common, **params)


def noise_ceiling(cfg: TrainConfig) -> LogStdCeilingCallback | None:
    """PPOParams.log_std_final as its callback (None without one)."""
    p = cfg.algo_params
    if cfg.algorithm != "ppo" or p.log_std_final is None:
        return None
    if not isinstance(p.log_std_init, tuple | list):
        raise ValueError("log_std_final needs log_std_init per action")
    return LogStdCeilingCallback(p.log_std_init, p.log_std_final, p.log_std_anneal_steps,
                                 p.log_std_anneal_start)


def renormalize_inputs(policy, old_rms, new_rms, epsilon: float) -> None:
    """Make a policy expect observations normalized with `new_rms` instead of `old_rms`, without
    changing the function it computes (for inputs inside the clipping range): with
    x_old = (x - mu_old) / s_old and x = s_new * x_new + mu_new, each first layer W x_old + b
    becomes W diag(s_new / s_old) x_new + b + W (mu_new - mu_old) / s_old. Applied to the policy
    and value networks' first layers (separate MLPs on a flatten extractor)."""
    s_old = np.sqrt(old_rms.var + epsilon)
    scale = torch.as_tensor(np.sqrt(new_rms.var + epsilon) / s_old, dtype=torch.float32)
    shift = torch.as_tensor((new_rms.mean - old_rms.mean) / s_old, dtype=torch.float32)
    with torch.no_grad():
        for net in (policy.mlp_extractor.policy_net, policy.mlp_extractor.value_net):
            layer = net[0]
            layer.bias += layer.weight @ shift
            layer.weight *= scale


def pad_inputs(state: dict, policy, pad: int) -> dict:
    """A source policy's weights for a policy with `pad` more inputs, appended at the end: the
    first layers of the policy and value networks get zero weights for the new inputs, so the
    padded policy computes exactly what the source did. Every other tensor must match."""
    target, out = policy.state_dict(), {}
    for key, value in state.items():
        want = target[key].shape
        if value.shape == want:
            out[key] = value
        elif (value.dim() == 2 and key.endswith("0.weight") and value.shape[0] == want[0]
              and value.shape[1] + pad == want[1]):
            out[key] = torch.cat([value, value.new_zeros(value.shape[0], pad)], dim=1)
        else:
            raise ValueError(f"{key}: {tuple(value.shape)} cannot be padded to {tuple(want)}")
    return out


def pad_rms(rms: RunningMeanStd, pad: int) -> RunningMeanStd:
    """Observation statistics with `pad` new inputs appended, normalized as they are (mean 0,
    variance 1) and as settled as the source's statistics."""
    new = RunningMeanStd(shape=(rms.mean.shape[0] + pad,))
    new.mean = np.concatenate([rms.mean, np.zeros(pad)])
    new.var = np.concatenate([rms.var, np.ones(pad)])
    new.count = rms.count
    return new


def _observe(cfg: TrainConfig, env_cls: type, env_config, model, rms, clip: float,
             epsilon: float, steps: int) -> RunningMeanStd:
    """Observation statistics of the new task as the warm-started policy (with its training
    noise) meets it: `steps` transitions over cfg.n_envs envs (training starts included)."""
    venv = _vec_env(env_cls, env_config, cfg.n_envs, cfg.seed + 7919, "dummy")
    stats = RunningMeanStd(shape=rms.mean.shape)
    obs = venv.reset()
    for _ in range(max(1, steps // cfg.n_envs)):
        stats.update(obs)
        normalized = np.clip((obs - rms.mean) / np.sqrt(rms.var + epsilon), -clip, clip)
        action, _ = model.predict(normalized, deterministic=False)
        obs, _, _, _ = venv.step(action)
    venv.close()
    return stats


def _warm_start(cfg: TrainConfig, model, env: VecNormalize, env_cls: type, env_config) -> dict:
    """Start from another run: its network weights and its observation and return
    normalization (the weights expect inputs scaled as in their own training). The source must
    have the same observation and action sizes. With cfg.init_renormalize_steps the observation
    normalization is first re-measured on the new task and the network adjusted to match
    (renormalize_inputs): inputs the source never saw vary (a lying cube's tilt read 10.9
    sigma, clipped, for the upright-only grasp), and statistics drifting during training would
    otherwise change what the network sees for every input."""
    source = Path(cfg.init_from.format(seed=cfg.seed))
    which = cfg.init_checkpoint
    loaded = type(model).load(source / f"{which}_model.zip", device="cpu")
    pad = cfg.init_pad_obs
    if (loaded.observation_space.shape[0] + pad != model.observation_space.shape[0]
            or loaded.action_space.shape != model.action_space.shape):
        raise ValueError(f"{source}: observation/action sizes differ from this task's"
                         + (f" (with {pad} padded inputs)" if pad else ""))
    state = loaded.policy.state_dict()
    model.policy.load_state_dict(pad_inputs(state, model.policy, pad) if pad else state)
    if cfg.init_log_std is not None:  # explore again: the source's action noise has shrunk
        model.policy.log_std.data.fill_(cfg.init_log_std)
    with open(source / f"{which}_vecnormalize.pkl", "rb") as f:
        stats = pickle.load(f)
    if "obs_rms" not in vars(stats):
        # A source that normalized no observations (normalize_obs false, as the v4.3 scheduler's
        # runs) saved no obs_rms: its weights read raw observations, so this run must not
        # normalize them either (v4.3 round 2, 2026-12-22: reading it raised a RecursionError).
        if pad or cfg.init_renormalize_steps or env.norm_obs:
            raise ValueError(f"{source}: its run normalized no observations; this one would "
                             "(normalize_obs, init_pad_obs or init_renormalize_steps)")
        env.ret_rms = stats.ret_rms
    else:
        if pad:
            stats.obs_rms = pad_rms(stats.obs_rms, pad)
        env.obs_rms, env.ret_rms = stats.obs_rms, stats.ret_rms
    meta = yaml.safe_load((source / "metadata.yaml").read_text())
    info = {"run": str(source), "checkpoint": which, "policy_id": meta["policy_id"],
            "git": meta.get("git", {}).get("commit"), "log_std": cfg.init_log_std}
    if pad:
        info["padded_obs"] = pad
    if cfg.init_renormalize_steps:
        new = _observe(cfg, env_cls, env_config, model, stats.obs_rms, env.clip_obs,
                       env.epsilon, cfg.init_renormalize_steps)
        renormalize_inputs(model.policy, stats.obs_rms, new, env.epsilon)
        new.count = stats.obs_rms.count  # as settled as the source's: little further drift
        env.obs_rms = new
        info["renormalized_on_steps"] = cfg.init_renormalize_steps
    return info


def train(cfg: TrainConfig, env_config, run_dir: Path) -> Path:
    gamma = cfg.algo_params.gamma  # also rejects unsupported algorithms before any setup
    task = task_spec(cfg.task)
    if cfg.eval_paired_svf:
        from polypanda.training.scheduler_eval import TASKS
        if cfg.task not in TASKS or cfg.eval_paired_svf < 0:
            raise ValueError(f"eval_paired_svf {cfg.eval_paired_svf} on task {cfg.task!r}: "
                             f"shifts per length (>= 1) for {TASKS} only")
    if not isinstance(env_config, task.config_cls):
        raise TypeError(f"task {cfg.task!r} needs {task.config_cls.__name__}, "
                        f"got {type(env_config).__name__}")
    if cfg.torch_threads is not None:
        torch.set_num_threads(cfg.torch_threads)
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=False)
    (run_dir / "config.yaml").write_text(yaml.safe_dump(plain(cfg), sort_keys=False))
    (run_dir / "env_config.yaml").write_text(yaml.safe_dump(plain(env_config), sort_keys=False))

    env = VecNormalize(_vec_env(task.env_cls, env_config, cfg.n_envs, cfg.seed, cfg.vec_env),
                       norm_obs=cfg.normalize_obs, norm_reward=cfg.normalize_reward,
                       gamma=gamma)
    if cfg.fixed_obs_scale_m is not None:
        if cfg.init_from:
            raise ValueError("fixed_obs_scale_m with init_from: a warm start brings its own scale")
        fixed_scale.apply(env, task.env_cls, cfg.fixed_obs_scale_m, cfg.fixed_obs_scale_inputs)
    # Validation always measures the task as evaluated (e.g. no training curriculum starts).
    if cfg.eval_cell_like:
        eval_config = env_config.for_evaluation(keep_cell_like=True)
    elif hasattr(env_config, "for_evaluation"):
        eval_config = env_config.for_evaluation()
    else:
        eval_config = env_config
    if cfg.eval_fixed_episodes:
        eval_vec = make_vec_env(task.env_cls, n_envs=1, seed=cfg.eval_seed,
                                vec_env_cls=DummyVecEnv, env_kwargs={"config": eval_config},
                                wrapper_class=FixedEpisodes,
                                wrapper_kwargs={"n": cfg.eval_episodes, "seed": cfg.eval_seed})
        eval_cls = FixedEpisodesEvalCallback
    else:
        eval_vec = _vec_env(task.env_cls, eval_config, 1, cfg.eval_seed, "dummy")
        eval_cls = EvalCallback
    eval_env = VecNormalize(eval_vec, norm_obs=cfg.normalize_obs, norm_reward=False,
                            training=False)
    model = build_model(cfg, env, str(run_dir / "tb"))
    init = _warm_start(cfg, model, env, task.env_cls, env_config) if cfg.init_from else None
    git = _git_state()  # recorded before training, so later edits cannot mislabel the run

    per_env = lambda steps: max(1, steps // cfg.n_envs)  # noqa: E731  callbacks count env.step calls
    extra = []
    curriculum = getattr(env_config, "curriculum", None)
    if getattr(curriculum, "enabled", False):    # (v4.1 insertion round 2: training starts)
        cb = (ReverseCurriculumCallback if getattr(curriculum, "mode", "") == "reverse"
              else StartCurriculumCallback)
        extra.append(cb(curriculum, log_path=run_dir / "curriculum.jsonl"))
    if (ceiling := noise_ceiling(cfg)) is not None:  # (v4.2 place round 1)
        extra.append(ceiling)
    if (window := getattr(env_config, "train_window", None)) is not None:
        extra.append(GripWindowCallback(window.steps))      # (the next version's unload round 2)
    paired = []                 # (v4.3 scheduler, Figure 6.1: logging only, after the others)
    if cfg.eval_paired_svf:
        from polypanda.training.scheduler_eval import PairedSvfCallback
        paired.append(PairedSvfCallback(env_config, cfg.eval_paired_svf,
                                        per_env(cfg.eval_freq), run_dir / "eval"))
    evaluation = eval_cls(eval_env, n_eval_episodes=cfg.eval_episodes,
                          eval_freq=per_env(cfg.eval_freq), deterministic=True,
                          best_model_save_path=str(run_dir), log_path=str(run_dir / "eval"),
                          callback_on_new_best=SaveVecNormalizeCallback(
                              run_dir / "best_vecnormalize.pkl"))
    stall = None if cfg.stall_stop_at is None else StallStopCallback(
        evaluation, cfg.stall_stop_at, cfg.stall_stop_below, cfg.eval_episodes,
        run_dir / "stall_stop.json")
    callbacks = CallbackList([
        *extra,
        RewardTermsCallback(),
        evaluation,
        CheckpointCallback(save_freq=per_env(cfg.checkpoint_freq),
                           save_path=str(run_dir / "checkpoints"), name_prefix="model",
                           save_vecnormalize=True),
        *paired,
        *([] if stall is None else [stall]),
    ])

    start = time.perf_counter()
    model.learn(total_timesteps=cfg.total_timesteps, callback=callbacks,
                tb_log_name=cfg.algorithm)
    wall = time.perf_counter() - start
    # a run the early stop ended has no final checkpoint, so nothing can evaluate one by mistake
    last = "stopped" if stall is not None and stall.reason is not None else "final"
    model.save(run_dir / f"{last}_model.zip")
    env.save(str(run_dir / f"{last}_vecnormalize.pkl"))
    env.close()
    eval_env.close()

    metadata = {
        "policy_id": run_dir.name,
        "skill": cfg.task,
        "algorithm": cfg.algorithm.upper(),
        "seed": cfg.seed,
        "observation_schema": task.obs_schema,
        # (an env whose actions go beyond its ActionConfig, e.g. the door's gripper, names them)
        "action_schema": getattr(task.env_cls, "ACTION_SCHEMA", None)
        or action_schema(env_config.action),
        "robot_model_revision": MENAGERIE_COMMIT,
        "training_config": "config.yaml",
        "env_config": "env_config.yaml",
        "checkpoints": {"best": "best_model.zip", last: f"{last}_model.zip"},
        "normalization": {"best": "best_vecnormalize.pkl", last: f"{last}_vecnormalize.pkl"},
        "validation_metrics": "eval/evaluations.npz",
        "total_timesteps": int(model.num_timesteps),
        "wall_clock_s": round(wall, 1),
        "steps_per_s": round(model.num_timesteps / wall, 1),
        "torch_threads": torch.get_num_threads(),
        "package_lock_hash": _lock_hash(),
        "git": git,
        "created_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        **({"init_from": init} if init else {}),
        **({"stopped": stall.reason} if last == "stopped" else {}),
    }
    (run_dir / "metadata.yaml").write_text(yaml.safe_dump(metadata, sort_keys=False))
    return run_dir
