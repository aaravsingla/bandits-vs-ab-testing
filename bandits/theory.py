"""Closed-form reference quantities: KL divergence, Lai-Robbins bound, A/B sample size."""
from __future__ import annotations

import numpy as np
from scipy.stats import norm


def kl_bernoulli(p: float, q: float) -> float:
    """KL(Bern(p) || Bern(q)) in nats."""
    eps = 1e-15
    p = min(max(p, eps), 1 - eps)
    q = min(max(q, eps), 1 - eps)
    return p * np.log(p / q) + (1 - p) * np.log((1 - p) / (1 - q))


def lai_robbins_constant(arms) -> float:
    """C = sum over suboptimal arms of Δ_i / KL(p_i || p*).

    Lai & Robbins (1985): any consistent policy has liminf E[R_T] / ln T >= C.
    """
    arms = np.asarray(arms, dtype=float)
    p_star = arms.max()
    return float(sum((p_star - p) / kl_bernoulli(p, p_star) for p in arms if p < p_star))


def lai_robbins_curve(arms, t) -> np.ndarray:
    return lai_robbins_constant(arms) * np.log(np.maximum(np.asarray(t, dtype=float), 1.0))


def ucb1_upper_bound(arms, t) -> np.ndarray:
    """Auer et al. (2002) finite-time bound: sum_i 8 ln t / Δ_i + (1 + π²/3) sum_i Δ_i."""
    arms = np.asarray(arms, dtype=float)
    gaps = arms.max() - arms
    gaps = gaps[gaps > 0]
    t = np.maximum(np.asarray(t, dtype=float), 1.0)
    return np.sum(8 / gaps) * np.log(t) + (1 + np.pi**2 / 3) * gaps.sum()


def epsilon_greedy_linear_rate(arms, eps: float) -> float:
    """Asymptotic regret slope of fixed ε-greedy: ε · mean_i Δ_i (exploration never stops)."""
    arms = np.asarray(arms, dtype=float)
    return eps * float(np.mean(arms.max() - arms))


def ab_sample_size(p_base: float, mde: float, alpha: float = 0.05, power: float = 0.8) -> int:
    """Visitors per arm for a two-sided two-proportion z-test to detect p_base -> p_base + mde."""
    p1, p2 = p_base, p_base + mde
    pbar = (p1 + p2) / 2
    za, zb = norm.ppf(1 - alpha / 2), norm.ppf(power)
    n = (za * np.sqrt(2 * pbar * (1 - pbar)) + zb * np.sqrt(p1 * (1 - p1) + p2 * (1 - p2))) ** 2 / mde**2
    return int(np.ceil(n))
