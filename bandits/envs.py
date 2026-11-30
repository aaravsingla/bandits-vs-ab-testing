"""Banner-test simulators: K Bernoulli arms with hidden conversion rates.

Every environment exposes `rates(t) -> (K,)` = true conversion probability of each
arm for visitor t (0-indexed). Stationary environments return the same vector every
time; non-stationary ones let it drift. The simulator, not the environment, draws the
Bernoulli outcomes, so that all algorithms can share the same random numbers.
"""
from __future__ import annotations

import numpy as np


class Environment:
    name = "env"

    def __init__(self, K: int):
        self.K = K

    def rates(self, t: int) -> np.ndarray:  # pragma: no cover - abstract
        raise NotImplementedError

    @property
    def stationary(self) -> bool:
        return False


class StationaryBernoulli(Environment):
    """Fixed hidden conversion rate per banner."""

    name = "stationary"

    def __init__(self, p):
        p = np.asarray(p, dtype=float)
        super().__init__(len(p))
        self.p = p

    def rates(self, t: int) -> np.ndarray:
        return self.p

    @property
    def stationary(self) -> bool:
        return True


class NoveltyDecay(Environment):
    """p_k(t) = base_k + boost_k * exp(-t / tau): new banners look great, then fade."""

    name = "novelty"

    def __init__(self, base, boost, tau: float):
        self.base = np.asarray(base, dtype=float)
        self.boost = np.asarray(boost, dtype=float)
        self.tau = float(tau)
        super().__init__(len(self.base))

    def rates(self, t: int) -> np.ndarray:
        return self.base + self.boost * np.exp(-t / self.tau)


class WeekendEffect(Environment):
    """Two regimes: Mon-Fri use `weekday`, Sat-Sun use `weekend`. Day 0 is a Monday."""

    name = "weekend"

    def __init__(self, weekday, weekend, visitors_per_day: int):
        self.weekday = np.asarray(weekday, dtype=float)
        self.weekend = np.asarray(weekend, dtype=float)
        self.vpd = int(visitors_per_day)
        super().__init__(len(self.weekday))

    def rates(self, t: int) -> np.ndarray:
        day = (t // self.vpd) % 7
        return self.weekend if day >= 5 else self.weekday
