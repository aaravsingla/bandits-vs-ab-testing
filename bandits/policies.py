"""Bandit policies, vectorised over R independent runs.

Each policy holds state of shape (R, K) and exposes two methods:

    select(t)          -> (R,) int array: arm shown to visitor t in every run
    update(dn, ds)     -> dn[r, k] new impressions and ds[r, k] new conversions
                          that just *arrived* for run r, arm k

Feedback arrives as count arrays rather than (arm, reward) pairs so that the same
code handles immediate feedback (a one-hot per step) and delayed feedback (zero,
one or several observations per step).
"""
from __future__ import annotations

import numpy as np


def random_argmax(values: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Row-wise argmax with uniformly random tie-breaking.

    Ties are common here: with 3% conversion rates many arms sit at 0/n early on,
    and np.argmax would always favour the lowest index.
    """
    is_max = values == values.max(axis=1, keepdims=True)
    noise = rng.random(values.shape)
    return np.argmax(np.where(is_max, noise, -1.0), axis=1)


class Policy:
    name = "policy"

    def __init__(self, K: int, R: int, rng: np.random.Generator):
        self.K, self.R, self.rng = K, R, rng
        self.n = np.zeros((R, K))  # observed impressions per arm
        self.s = np.zeros((R, K))  # observed conversions per arm

    def select(self, t: int) -> np.ndarray:  # pragma: no cover - abstract
        raise NotImplementedError

    def update(self, dn: np.ndarray, ds: np.ndarray) -> None:
        self.n += dn
        self.s += ds

    def empirical_means(self) -> np.ndarray:
        """Observed conversion rate; +inf for arms never observed (forces a first try)."""
        with np.errstate(invalid="ignore", divide="ignore"):
            return np.where(self.n > 0, self.s / np.maximum(self.n, 1), np.inf)


# ------------------------------------------------------------------ baselines
class Uniform(Policy):
    """(a) Classic A/B/n split: every visitor gets a uniformly random banner, forever."""

    name = "Uniform A/B/n"

    def select(self, t):
        return self.rng.integers(self.K, size=self.R)


class Oracle(Policy):
    """Knows the true rates (including how they drift) and always shows the best banner."""

    name = "Oracle"

    def __init__(self, K, R, rng, env):
        super().__init__(K, R, rng)
        self.env = env

    def select(self, t):
        return np.full(self.R, int(np.argmax(self.env.rates(t))))


class ABTestThenShip(Policy):
    """Classic fixed-horizon A/B test: round-robin for m visitors per arm, then ship
    the banner with the best observed rate to everyone (explore-then-commit)."""

    name = "A/B test, then ship"

    def __init__(self, K, R, rng, m_per_arm: int):
        super().__init__(K, R, rng)
        self.m = int(m_per_arm)
        self.winner = None

    def select(self, t):
        if t < self.m * self.K:
            return np.full(self.R, t % self.K)
        if self.winner is None:
            self.winner = random_argmax(self.empirical_means(), self.rng)
        return self.winner


# ------------------------------------------------------------------ epsilon family
class EpsilonGreedy(Policy):
    """(b) With probability eps show a random banner, otherwise the best-looking one.
    A fixed eps explores forever, so regret grows linearly in t."""

    name = "ε-greedy"

    def __init__(self, K, R, rng, eps: float):
        super().__init__(K, R, rng)
        self.eps = float(eps)
        self.name = f"ε-greedy (ε={eps:g})"

    def epsilon(self, t: int) -> float:
        return self.eps

    def select(self, t):
        greedy = random_argmax(self.empirical_means(), self.rng)
        explore = self.rng.random(self.R) < self.epsilon(t)
        random_arm = self.rng.integers(self.K, size=self.R)
        return np.where(explore, random_arm, greedy)


class EpsilonDecay(EpsilonGreedy):
    """ε_t = min(1, c/t): total exploration ~ c·ln T, so regret can be logarithmic
    if c is large enough for the gaps (Auer et al. 2002 use c ∝ K/Δ²)."""

    name = "ε-decay"

    def __init__(self, K, R, rng, c: float):
        super().__init__(K, R, rng, eps=1.0)
        self.c = float(c)
        self.name = f"ε-decay (c/t, c={c:g})"

    def epsilon(self, t):
        return min(1.0, self.c / (t + 1))


# ------------------------------------------------------------------ optimism
class UCB1(Policy):
    """(c) Index = mean + sqrt(2 ln t / n_i). Arms with n_i = 0 have an infinite
    index, so every arm is pulled once before the formula takes over."""

    name = "UCB1"

    def select(self, t):
        total = np.maximum(self.n.sum(axis=1, keepdims=True), 1.0)
        with np.errstate(divide="ignore", invalid="ignore"):
            bonus = np.sqrt(2.0 * np.log(total) / self.n)
        index = np.where(self.n > 0, self.s / np.maximum(self.n, 1) + bonus, np.inf)
        return random_argmax(index, self.rng)


# ------------------------------------------------------------------ Bayesian
class ThompsonSampling(Policy):
    """(d) Beta-Bernoulli TS. Posterior for arm i is Beta(α0 + s_i, β0 + n_i - s_i);
    draw one sample per arm and show the banner with the highest draw."""

    name = "Thompson Sampling"

    def __init__(self, K, R, rng, alpha0: float = 1.0, beta0: float = 1.0):
        super().__init__(K, R, rng)
        self.alpha0, self.beta0 = float(alpha0), float(beta0)

    def posterior(self):
        return self.alpha0 + self.s, self.beta0 + (self.n - self.s)

    def select(self, t):
        a, b = self.posterior()
        return np.argmax(self.rng.beta(a, b), axis=1)


class DiscountedTS(ThompsonSampling):
    """Thompson Sampling that forgets: before each update every pseudo-count is
    multiplied by γ, so an observation from k steps ago has weight γ^k.
    It forgets old data so it can adapt. Effective memory ≈ 1/(1-γ) visitors."""

    name = "Discounted TS"

    def __init__(self, K, R, rng, gamma: float, alpha0: float = 1.0, beta0: float = 1.0):
        super().__init__(K, R, rng, alpha0, beta0)
        self.gamma = float(gamma)
        self.S = np.zeros((R, K))  # discounted successes
        self.F = np.zeros((R, K))  # discounted failures
        self.name = f"Discounted TS (γ={gamma:g})"

    def update(self, dn, ds):
        super().update(dn, ds)
        self.S = self.gamma * self.S + ds
        self.F = self.gamma * self.F + (dn - ds)

    def posterior(self):
        return self.alpha0 + self.S, self.beta0 + self.F
