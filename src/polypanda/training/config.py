"""Training run configuration (configs/reach_*.yaml)."""

from dataclasses import dataclass, field
from pathlib import Path

from polypanda.config import load_yaml


@dataclass(frozen=True)
class PPOParams:
    learning_rate: float = 3e-4
    n_steps: int = 512           # per env per rollout; rollout = n_steps * n_envs transitions
    batch_size: int = 256
    n_epochs: int = 10
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_range: float = 0.2
    ent_coef: float = 0.0
    vf_coef: float = 0.5
    max_grad_norm: float = 0.5
    net_arch: tuple[int, ...] = (128, 128)
    # initial log of the action noise std (0 -> std 1, SB3 default); v4.1: or one per action
    log_std_init: float | tuple[float, ...] = 0.0
    # v4.2 place round 1 (user, 2026-12-01): a ceiling on chosen actions' log std, falling
    # linearly from log_std_init to this value over log_std_anneal_steps transitions, then held
    # (training/callbacks.LogStdCeilingCallback). One value per action (log_std_init per action
    # too); None for an action leaves its noise learned freely, as before. PPO still learns the
    # noise below the ceiling. None: no ceiling (every earlier run). log_std_anneal_start (after
    # pilot 3, user 2026-12-01): no ceiling before this many transitions; the fall starts there.
    log_std_final: tuple[float | None, ...] | None = None
    log_std_anneal_steps: int = 0
    log_std_anneal_start: int = 0
    # Generalized state-dependent exploration (gSDE, Raffin et al. 2022): the action noise is a
    # function of the state, redrawn every sde_sample_freq steps (-1: once per rollout), so a
    # whole alternative motion gets tried instead of per-step noise that averages out. With it,
    # log_std_init sets the std per latent feature (the action noise sums over the 128).
    use_sde: bool = False
    sde_sample_freq: int = -1
    # Linear learning-rate decay to this value over the run (None: constant learning_rate).
    # Late in d2 rounds 6-7 the constant rate let validation drift down after early peaks.
    learning_rate_final: float | None = None
    # v4.1 insertion round 2: stop an update's epochs early once the approximate KL to the
    # rollout's policy exceeds 1.5 x this (SB3's target_kl; None: never)
    target_kl: float | None = None


@dataclass(frozen=True)
class SACParams:
    learning_rate: float = 3e-4
    buffer_size: int = 1_000_000
    learning_starts: int = 10_000    # random-action transitions before the first update
    batch_size: int = 256
    tau: float = 0.005               # target-network Polyak averaging rate
    gamma: float = 0.99
    train_freq: int = 1              # env.step calls between update phases
    gradient_steps: int = -1         # -1: one gradient step per collected transition (UTD 1)
    ent_coef: str | float = "auto"   # entropy temperature, tuned automatically
    net_arch: tuple[int, ...] = (128, 128)


@dataclass(frozen=True)
class TrainConfig:
    algorithm: str = "ppo"
    task: str = "reach"              # key of polypanda.environments.tasks.TASKS
    env_config: str = "configs/reach.yaml"
    seed: int = 0
    n_envs: int = 8
    vec_env: str = "subproc"         # "subproc" or "dummy"
    total_timesteps: int = 1_000_000
    normalize_obs: bool = True
    normalize_reward: bool = True
    # A DRAFT for the next version (training/fixed_scale.py): the x and y of these inputs (names in
    # the env's OBS_SLICES) divided by this fixed scale (m), not their running spread. None: off.
    fixed_obs_scale_m: float | None = None
    fixed_obs_scale_inputs: tuple[str, ...] = ("tcp", "target", "module")
    eval_freq: int = 20_000          # env transitions between validation evaluations
    eval_episodes: int = 50
    eval_seed: int = 100_000         # validation target stream; never the held-out test set
    checkpoint_freq: int = 100_000   # env transitions between checkpoints
    # The next version's early stop (training/callbacks.StallStopCallback): the run stops if its
    # validations at ALL of these steps pass fewer than `stall_stop_below` episodes. A validation
    # that is missing, or not of eval_episodes episodes, never stops it. None: off.
    stall_stop_at: tuple[int, ...] | None = None
    stall_stop_below: int = 0
    # v3.2 round 3: validation keeps the training's cell-like starts (grasp: near-base upright
    # and belt cubes), so the best checkpoint is chosen on whole-table and cell-like cases.
    eval_cell_like: bool = False
    # Validation replays the same eval_episodes episodes every time (drawn once from eval_seed
    # with the env's draw_episode; training/fixed_eval.py) and logs them per cell. Envs with
    # draw_episode only (the door).
    eval_fixed_episodes: bool = False
    # v4.3 scheduler (the write-up's Figure 6.1): at every validation, also play the policy and
    # svf on this many fixed validation-stream shifts per judged length, every evaluation cell,
    # the judged scenarios, paired (training/scheduler_eval.py: eval/paired_svf.json[l]).
    # Logging only: the training is the same bit for bit. 0: off. cell_scheduler(_raw) only.
    eval_paired_svf: int = 0
    torch_threads: int | None = None  # trainer's PyTorch threads; None = PyTorch default
    # Warm start (v3): begin from another run's network weights and observation/return
    # normalization ("{seed}" is replaced by this run's seed), e.g. runs/grasp_cart_seed{seed}.
    init_from: str | None = None
    init_checkpoint: str = "best"    # "best" or "final"
    # Warm start: reset the policy's action noise (log std, every action) to this value. A
    # trained policy's noise is small (std 0.1-0.5), too small to explore a new behaviour.
    init_log_std: float | None = None
    # Warm start: re-measure the observation normalization on the new task over this many
    # transitions and adjust the network to match, preserving its function (0: keep the
    # source's normalization; runner.renormalize_inputs).
    init_renormalize_steps: int = 0
    # Warm start (v4.0 door round 4): this task observes this many more inputs than the source,
    # appended at the end; they start with zero weights (runner.pad_inputs), so the warm-started
    # policy acts as the source did until it learns to use them.
    init_pad_obs: int = 0
    ppo: PPOParams = field(default_factory=PPOParams)
    sac: SACParams = field(default_factory=SACParams)

    @property
    def algo_params(self) -> PPOParams | SACParams:
        try:
            return {"ppo": self.ppo, "sac": self.sac}[self.algorithm]
        except KeyError:
            raise ValueError(f"unsupported algorithm {self.algorithm!r}") from None

    @classmethod
    def from_yaml(cls, path: str | Path) -> "TrainConfig":
        return load_yaml(cls, path)
