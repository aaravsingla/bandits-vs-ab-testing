"""Vectorised simulator: runs R independent copies of one policy on one environment.

Design choices
* Common random numbers: each step draws u ~ U(0,1)^(R x K) from an environment RNG
  whose seed does not depend on the algorithm, and arm k converts iff u[r, k] < p_k(t).
  Every algorithm therefore faces the same "would this visitor have converted on
  banner k" coin flips, which removes a lot of noise from comparisons.
* Regret is pseudo-regret: sum_t (p*(t) - p_{a_t}(t)), i.e. expected conversions lost
  versus always showing the (currently) best banner. It is >= 0 by construction.
* Delayed feedback: each impression's outcome reaches the policy after an
  Exponential(mean = delay_mean) number of visitors (truncated at 8x the mean).
  Alternatively `batch_period = P` delivers all feedback in batches: everything from
  visitors [kP, (k+1)P) reaches the policy at once after visitor (k+1)P - 1, as when
  conversions are loaded by a nightly job.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .envs import Environment


@dataclass
class SimResult:
    name: str
    checkpoints: np.ndarray   # (C,) visitor counts t at which state was recorded
    regret: np.ndarray        # (C, R) cumulative pseudo-regret
    best_pick: np.ndarray     # (C, R) bool: most-shown banner == current best banner
    final_pulls: np.ndarray   # (R, K) impressions per arm at the end

    def mean_ci(self, z: float = 1.96):
        m = self.regret.mean(axis=1)
        half = z * self.regret.std(axis=1, ddof=1) / np.sqrt(self.regret.shape[1])
        return m, m - half, m + half

    def at(self, t: int) -> np.ndarray:
        """Cumulative regret of every run after t visitors (t must be a checkpoint)."""
        idx = np.searchsorted(self.checkpoints, t)
        assert self.checkpoints[idx] == t, f"{t} is not a checkpoint"
        return self.regret[idx]


def make_checkpoints(T: int, extra=()) -> np.ndarray:
    """~600 points, dense on both a log and a linear scale."""
    pts = np.concatenate([
        np.unique(np.logspace(0, np.log10(T), 400).astype(int)),
        np.linspace(1, T, 200).astype(int),
        np.asarray(list(extra), dtype=int),
    ])
    return np.unique(pts[(pts >= 1) & (pts <= T)])


def simulate(env: Environment, policy, T: int, *, env_seed: int, delay_seed: int = 0,
             delay_mean: float = 0.0, batch_period: int = 0, checkpoints=None,
             record_every_step: bool = False):
    R, K = policy.R, env.K
    rows = np.arange(R)
    env_rng = np.random.default_rng(env_seed)
    delay_rng = np.random.default_rng(delay_seed)
    cps = make_checkpoints(T) if checkpoints is None else np.asarray(checkpoints)

    cum_regret = np.zeros(R)
    pulls = np.zeros((R, K), dtype=np.int64)
    out_regret = np.empty((len(cps), R), dtype=np.float64)
    out_best = np.empty((len(cps), R), dtype=bool)
    step_actions = np.empty((T, R), dtype=np.int16) if record_every_step else None
    step_regret = np.empty((T, R)) if record_every_step else None

    delayed = delay_mean > 0 or batch_period > 0
    if delayed:
        L = int(np.ceil(8 * delay_mean)) + 1 if batch_period == 0 else int(batch_period) + 1
        # random delays spread arrivals (~1 per slot, uint8 is plenty); a batch piles a whole
        # period into one slot, so it needs wide counters
        dt = np.int32 if batch_period else np.uint8
        buf_n = np.zeros((L, R, K), dtype=dt)
        buf_s = np.zeros((L, R, K), dtype=dt)

    ci = 0
    for t in range(T):
        p = env.rates(t)
        p_star = p.max()
        a = policy.select(t)
        u = env_rng.random((R, K))
        r = u[rows, a] < p[a]

        inst = p_star - p[a]
        cum_regret += inst
        pulls[rows, a] += 1
        if record_every_step:
            step_actions[t] = a
            step_regret[t] = inst

        if delayed:
            if batch_period:
                d = np.full(R, batch_period - 1 - t % batch_period, dtype=np.int64)
            else:
                d = np.minimum(np.floor(delay_rng.exponential(delay_mean, R)).astype(np.int64), L - 1)
            slot = (t + d) % L
            buf_n[slot, rows, a] += 1          # (slot, row, arm) triples are unique per step
            buf_s[slot, rows, a] += r.astype(dt)
            k = t % L
            policy.update(buf_n[k].astype(float), buf_s[k].astype(float))
            buf_n[k] = 0
            buf_s[k] = 0
        else:
            dn = np.zeros((R, K))
            ds = np.zeros((R, K))
            dn[rows, a] = 1.0
            ds[rows, a] = r
            policy.update(dn, ds)

        while ci < len(cps) and cps[ci] == t + 1:
            out_regret[ci] = cum_regret
            out_best[ci] = pulls.argmax(axis=1) == np.argmax(p)
            ci += 1

    res = SimResult(policy.name, cps, out_regret, out_best, pulls)
    if record_every_step:
        res.step_actions, res.step_regret = step_actions, step_regret
    return res
