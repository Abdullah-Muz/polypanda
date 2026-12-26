"""A fixed scale for named position inputs (a DRAFT for the next version, off by default).

VecNormalize divides every input by its running spread, so a policy that wanders widens the scale
and a 5 mm error looks smaller (v4.4's likeliest reason for the slow trays, not proven). With
`TrainConfig.fixed_obs_scale_m` set, the x and y of the inputs in `fixed_obs_scale_inputs` (names of
the env's OBS_SLICES, positions in the target's frame, so 0 is the target) keep mean 0 and that
spread for the whole run. Every other input is scaled as before, bit for bit.

Only the running statistics are pinned, so everything that reads a saved normalization (the loader,
the evaluators, a cell) reads the pinned values with no change. VecNormalize still clips at
`clip_obs` (10): at a 15 mm scale, positions further than 150 mm look alike."""

from __future__ import annotations

import sys

import numpy as np
from stable_baselines3.common.running_mean_std import RunningMeanStd

AXES = 2                                   # x and y; the height keeps its running scale


class PinnedMeanStd(RunningMeanStd):
    """RunningMeanStd whose entries `index` stay at mean 0 and variance `var`."""

    def __init__(self, shape: tuple[int, ...], index, var: float, epsilon: float = 1e-4) -> None:
        super().__init__(epsilon=epsilon, shape=shape)
        self.index, self.pinned_var = np.asarray(index, dtype=int), float(var)
        self._pin()

    def _pin(self) -> None:
        self.mean[self.index], self.var[self.index] = 0.0, self.pinned_var

    def update_from_moments(self, batch_mean, batch_var, batch_count) -> None:
        super().update_from_moments(batch_mean, batch_var, batch_count)
        self._pin()


def pinned_index(env_cls: type, names) -> list[int]:
    """The x and y positions of the inputs `names` in env_cls's observation."""
    slices = getattr(sys.modules[env_cls.__module__], "OBS_SLICES", None)
    if slices is None or not names:
        raise ValueError(f"fixed_obs_scale_inputs {list(names)}: {env_cls.__name__}'s module names "
                         "no inputs (OBS_SLICES), or none were given")
    out = []
    for n in names:
        s = slices.get(n)
        if s is None or s.stop - s.start != 3:
            raise ValueError(f"fixed_obs_scale_inputs: {n!r} is not a 3-D position of "
                             f"{env_cls.__name__}")
        out += range(s.start, s.start + AXES)
    return out


def apply(env, env_cls: type, scale_m: float | None, names) -> None:
    """Pin a fresh VecNormalize's statistics; with scale_m None, touch nothing."""
    if scale_m is None:
        return
    if not scale_m > 0 or not env.norm_obs:
        raise ValueError(f"fixed_obs_scale_m {scale_m}: over 0, with normalize_obs on")
    env.obs_rms = PinnedMeanStd(env.observation_space.shape, pinned_index(env_cls, names),
                                scale_m ** 2)
