"""Stretch goal: contextual bandit (LinUCB) with a simulated device-type feature.

Each visitor arrives on a device c ∈ {mobile, desktop, tablet}. Banner k converts with
probability p[c, k], so the best banner can differ by device. The policy sees the
device before choosing, through the feature vector x = [1, is_mobile, is_tablet]
(desktop is the baseline category).

Regret is measured against the *contextual* oracle, which shows the best banner for
each device. A context-blind policy can at best find the single banner that is best
on average, so its regret grows linearly no matter how well it learns.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .policies import random_argmax
from .simulate import make_checkpoints


# ------------------------------------------------------------------ environment
class DeviceEnvironment:
    def __init__(self, devices, device_probs, rates):
        self.devices = list(devices)
        self.probs = np.asarray(device_probs, dtype=float)
        self.p = np.asarray(rates, dtype=float)          # (C, K)
        self.C, self.K = self.p.shape
        assert len(self.devices) == self.C and np.isclose(self.probs.sum(), 1.0)

    def features(self, c: np.ndarray) -> np.ndarray:
        """x = [1, one-hot of every device except the first-listed baseline...]."""
        x = np.zeros((len(c), self.C))
        x[:, 0] = 1.0
        for j in range(1, self.C):
            x[:, j] = c == j
        return x

    @property
    def d(self) -> int:
        return self.C

    def best_blind_rate(self) -> float:
        return float((self.probs @ self.p).max())

    def oracle_rate(self) -> float:
        return float(self.probs @ self.p.max(axis=1))


# ------------------------------------------------------------------ policies
class ContextualPolicy:
    """select(c, x) -> (R,) arms; update(a, c, x, r). c: (R,) device ids, x: (R, d)."""

    name = "policy"

    def __init__(self, env: DeviceEnvironment, R: int, rng: np.random.Generator):
        self.env, self.R, self.rng = env, R, rng
        self.K, self.C, self.d = env.K, env.C, env.d
        self.rows = np.arange(R)

    def select(self, c, x):  # pragma: no cover - abstract
        raise NotImplementedError

    def update(self, a, c, x, r):
        pass


class ContextualOracle(ContextualPolicy):
    name = "Oracle (best banner per device)"

    def select(self, c, x):
        return np.argmax(self.env.p[c], axis=1)


class UniformCtx(ContextualPolicy):
    name = "Uniform A/B/n split"

    def select(self, c, x):
        return self.rng.integers(self.K, size=self.R)


class BlindTS(ContextualPolicy):
    """Ordinary Beta-Bernoulli TS that ignores the device."""

    name = "Thompson Sampling (ignores device)"

    def __init__(self, env, R, rng):
        super().__init__(env, R, rng)
        self.a = np.ones((R, self.K))
        self.b = np.ones((R, self.K))

    def select(self, c, x):
        return np.argmax(self.rng.beta(self.a, self.b), axis=1)

    def update(self, a, c, x, r):
        self.a[self.rows, a] += r
        self.b[self.rows, a] += 1 - r


class PerDeviceTS(ContextualPolicy):
    """One independent Beta-Bernoulli TS per device: the natural Bayesian answer
    when the context is a single categorical feature."""

    name = "Thompson Sampling per device"

    def __init__(self, env, R, rng):
        super().__init__(env, R, rng)
        self.a = np.ones((R, self.C, self.K))
        self.b = np.ones((R, self.C, self.K))

    def select(self, c, x):
        return np.argmax(self.rng.beta(self.a[self.rows, c], self.b[self.rows, c]), axis=1)

    def update(self, a, c, x, r):
        self.a[self.rows, c, a] += r
        self.b[self.rows, c, a] += 1 - r


class LinUCB(ContextualPolicy):
    """Disjoint LinUCB (Li, Chu, Langford & Schapire, 2010).

    Each banner k has its own ridge regression of reward on x:
        A_k = λI + Σ x xᵀ,   b_k = Σ r x,   θ_k = A_k⁻¹ b_k.
    Score = θ_kᵀ x + α · sqrt(xᵀ A_k⁻¹ x). The second term is the width of the
    confidence ellipsoid in direction x, the linear analogue of UCB1's bonus.
    A_k⁻¹ is kept up to date with the Sherman–Morrison rank-one formula, so no
    matrix is ever inverted inside the loop.
    """

    name = "LinUCB"

    def __init__(self, env, R, rng, alpha: float, ridge: float = 1.0):
        super().__init__(env, R, rng)
        self.alpha = float(alpha)
        eye = np.eye(self.d) / ridge
        self.A_inv = np.broadcast_to(eye, (R, self.K, self.d, self.d)).copy()
        self.b = np.zeros((R, self.K, self.d))
        self.name = f"LinUCB (α = {alpha:g})"

    def scores(self, x):
        theta = np.einsum("rkij,rkj->rki", self.A_inv, self.b)
        mean = np.einsum("rki,ri->rk", theta, x)
        var = np.einsum("ri,rkij,rj->rk", x, self.A_inv, x)
        return mean + self.alpha * np.sqrt(np.maximum(var, 0.0))

    def select(self, c, x):
        return random_argmax(self.scores(x), self.rng)

    def update(self, a, c, x, r):
        Ainv = self.A_inv[self.rows, a]                       # (R, d, d)
        u = np.einsum("rij,rj->ri", Ainv, x)                  # A⁻¹x (A is symmetric)
        denom = 1.0 + np.einsum("ri,ri->r", x, u)
        self.A_inv[self.rows, a] = Ainv - np.einsum("ri,rj->rij", u, u) / denom[:, None, None]
        self.b[self.rows, a] += r[:, None] * x


# ------------------------------------------------------------------ simulator
@dataclass
class ContextualResult:
    name: str
    checkpoints: np.ndarray   # (C,)
    regret: np.ndarray        # (C, R) cumulative regret vs the per-device oracle
    all_right: np.ndarray     # (C, R) most-shown banner is the right one on *every* device
    final_pulls: np.ndarray   # (R, devices, K)

    def mean_ci(self, z: float = 1.96):
        m = self.regret.mean(axis=1)
        half = z * self.regret.std(axis=1, ddof=1) / np.sqrt(self.regret.shape[1])
        return m, m - half, m + half


def simulate_contextual(env: DeviceEnvironment, policy: ContextualPolicy, T: int, *,
                        env_seed: int, checkpoints=None, record_every_step: bool = False):
    """Device draws and conversion coin flips come from env_seed only, so every
    policy sees the same visitors (common random numbers)."""
    R, K = policy.R, env.K
    rows = np.arange(R)
    rng = np.random.default_rng(env_seed)
    cps = make_checkpoints(T) if checkpoints is None else np.asarray(checkpoints)
    best = env.p.argmax(axis=1)                 # best banner per device
    p_star = env.p.max(axis=1)

    cum = np.zeros(R)
    pulls = np.zeros((R, env.C, K), dtype=np.int64)
    out_regret = np.empty((len(cps), R))
    out_right = np.empty((len(cps), R), dtype=bool)
    step_regret = np.empty((T, R)) if record_every_step else None
    ci = 0
    for t in range(T):
        c = rng.choice(env.C, size=R, p=env.probs)
        u = rng.random((R, K))
        x = env.features(c)
        a = policy.select(c, x)
        p_a = env.p[c, a]
        r = (u[rows, a] < p_a).astype(float)
        inst = p_star[c] - p_a
        cum += inst
        pulls[rows, c, a] += 1
        if record_every_step:
            step_regret[t] = inst
        policy.update(a, c, x, r)
        while ci < len(cps) and cps[ci] == t + 1:
            out_regret[ci] = cum
            out_right[ci] = (pulls.argmax(axis=2) == best[None, :]).all(axis=1)
            ci += 1
    res = ContextualResult(policy.name, cps, out_regret, out_right, pulls)
    if record_every_step:
        res.step_regret = step_regret
    return res
