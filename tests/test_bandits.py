"""Correctness tests: run with `pytest -q`."""
import sys
from pathlib import Path

import numpy as np
import pytest
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from bandits import (ABTestThenShip, DiscountedTS, EpsilonDecay, EpsilonGreedy,  # noqa: E402
                     NoveltyDecay, Oracle, StationaryBernoulli, ThompsonSampling, UCB1,
                     Uniform, WeekendEffect, simulate)
from bandits.policies import random_argmax  # noqa: E402
from bandits.theory import (ab_sample_size, kl_bernoulli, lai_robbins_constant,  # noqa: E402
                            lai_robbins_curve)

ARMS = [0.02, 0.03, 0.035, 0.04, 0.05]


def one_hot(R, K, a, r):
    dn, ds = np.zeros((R, K)), np.zeros((R, K))
    dn[np.arange(R), a] = 1
    ds[np.arange(R), a] = r
    return dn, ds


def make(cls, env, R=8, seed=0, **kw):
    if cls is Oracle:
        kw["env"] = env
    return cls(env.K, R, np.random.default_rng(seed), **kw)


ALL_POLICIES = [
    (Uniform, {}), (Oracle, {}), (EpsilonGreedy, {"eps": 0.1}), (EpsilonDecay, {"c": 50}),
    (UCB1, {}), (ThompsonSampling, {}), (DiscountedTS, {"gamma": 0.99}),
    (ABTestThenShip, {"m_per_arm": 20}),
]


# ---------------------------------------------------------------- posterior update
def test_beta_posterior_update_counts():
    """Beta(α0,β0) prior + s successes in n trials -> Beta(α0+s, β0+n-s)."""
    K, R = 3, 1
    ts = ThompsonSampling(K, R, np.random.default_rng(0), alpha0=2.0, beta0=5.0)
    outcomes = [(0, 1), (0, 0), (0, 1), (2, 0), (0, 1), (2, 1), (2, 0)]
    for a, r in outcomes:
        ts.update(*one_hot(R, K, np.array([a]), np.array([r])))
    a, b = ts.posterior()
    # arm 0: 3 successes / 4 trials, arm 1: nothing, arm 2: 1 / 3
    np.testing.assert_allclose(a[0], [2 + 3, 2 + 0, 2 + 1])
    np.testing.assert_allclose(b[0], [5 + 1, 5 + 0, 5 + 2])


def test_beta_posterior_matches_bayes_rule_numerically():
    """Brute-force Bayes on a grid: prior(θ) · θ^s (1-θ)^(n-s), normalised, equals the Beta pdf."""
    alpha0, beta0, s, n = 1.0, 1.0, 7, 40
    theta = np.linspace(1e-4, 1 - 1e-4, 20001)
    unnorm = stats.beta.pdf(theta, alpha0, beta0) * theta**s * (1 - theta) ** (n - s)
    grid_post = unnorm / np.trapezoid(unnorm, theta)
    ts = ThompsonSampling(1, 1, np.random.default_rng(0), alpha0, beta0)
    ts.update(np.array([[n]], float), np.array([[s]], float))
    a, b = ts.posterior()
    np.testing.assert_allclose(grid_post, stats.beta.pdf(theta, a[0, 0], b[0, 0]), rtol=1e-3, atol=1e-6)


def test_ts_samples_follow_posterior():
    ts = ThompsonSampling(1, 1, np.random.default_rng(0))
    ts.update(np.array([[100.0]]), np.array([[30.0]]))
    a, b = ts.posterior()
    draws = ts.rng.beta(a[0, 0], b[0, 0], size=20000)
    assert abs(draws.mean() - 31 / 102) < 3e-3


def test_discounted_ts_with_gamma_one_equals_ts():
    K, R = 4, 5
    rng = np.random.default_rng(1)
    ts, dts = ThompsonSampling(K, R, rng), DiscountedTS(K, R, rng, gamma=1.0)
    for _ in range(200):
        a = rng.integers(K, size=R)
        r = rng.random(R) < 0.3
        upd = one_hot(R, K, a, r)
        ts.update(*upd)
        dts.update(*upd)
    for x, y in zip(ts.posterior(), dts.posterior()):
        np.testing.assert_allclose(x, y)


def test_discounted_ts_forgets_geometrically():
    dts = DiscountedTS(1, 1, np.random.default_rng(0), gamma=0.9)
    dts.update(np.array([[1.0]]), np.array([[1.0]]))      # one success
    for _ in range(10):
        dts.update(np.zeros((1, 1)), np.zeros((1, 1)))    # ten empty steps
    a, b = dts.posterior()
    assert a[0, 0] == pytest.approx(1 + 0.9**10)
    assert b[0, 0] == pytest.approx(1.0)


# ---------------------------------------------------------------- regret
@pytest.mark.parametrize("cls,kw", ALL_POLICIES, ids=lambda x: getattr(x, "__name__", ""))
@pytest.mark.parametrize("env", [StationaryBernoulli(ARMS),
                                 NoveltyDecay([0.02, 0.03, 0.05], [0.04, 0, 0], 500),
                                 WeekendEffect([0.02, 0.05], [0.06, 0.02], 100)],
                         ids=["stationary", "novelty", "weekend"])
def test_regret_is_nonnegative_and_nondecreasing(cls, kw, env):
    pol = make(cls, env, R=6, **kw)
    res = simulate(env, pol, 1500, env_seed=3, record_every_step=True)
    assert (res.step_regret >= -1e-12).all()
    assert (res.regret >= -1e-12).all()
    assert (np.diff(res.regret, axis=0) >= -1e-12).all()


def test_oracle_has_zero_regret_even_when_rates_drift():
    env = WeekendEffect([0.02, 0.05], [0.06, 0.02], 100)
    res = simulate(env, make(Oracle, env, R=4), 2000, env_seed=0)
    assert np.all(res.regret == 0)


def test_uniform_regret_matches_expectation():
    """Uniform play loses mean(Δ) per visitor in expectation."""
    env = StationaryBernoulli(ARMS)
    res = simulate(env, make(Uniform, env, R=200), 2000, env_seed=0)
    expected = 2000 * np.mean(max(ARMS) - np.array(ARMS))
    assert res.regret[-1].mean() == pytest.approx(expected, rel=0.03)


# ---------------------------------------------------------------- UCB1 / initial exploration
def test_ucb1_pulls_every_arm_once_first():
    env = StationaryBernoulli(ARMS)
    res = simulate(env, make(UCB1, env, R=50), 30, env_seed=0, record_every_step=True)
    first_k = np.sort(res.step_actions[: env.K].T, axis=1)  # (R, K)
    assert (first_k == np.arange(env.K)).all()


def test_ucb1_index_formula():
    ucb = UCB1(2, 1, np.random.default_rng(0))
    ucb.update(np.array([[10.0, 40.0]]), np.array([[2.0, 4.0]]))
    t = 50
    idx = np.array([0.2 + np.sqrt(2 * np.log(t) / 10), 0.1 + np.sqrt(2 * np.log(t) / 40)])
    assert ucb.select(0)[0] == np.argmax(idx)


def test_ab_test_round_robins_then_commits_to_best_observed():
    env = StationaryBernoulli([0.1, 0.9])
    pol = make(ABTestThenShip, env, R=10, m_per_arm=50)
    res = simulate(env, pol, 300, env_seed=0, record_every_step=True)
    assert (res.step_actions[:100] == (np.arange(100) % 2)[:, None]).all()
    assert (res.step_actions[100:] == 1).all()


def test_random_argmax_breaks_ties_uniformly():
    rng = np.random.default_rng(0)
    picks = random_argmax(np.zeros((20000, 4)), rng)
    counts = np.bincount(picks, minlength=4) / 20000
    np.testing.assert_allclose(counts, 0.25, atol=0.015)


# ---------------------------------------------------------------- delayed feedback
def test_delayed_feedback_conserves_observations():
    env = StationaryBernoulli(ARMS)
    pol = make(ThompsonSampling, env, R=10)
    T, D = 3000, 50
    simulate(env, pol, T, env_seed=0, delay_seed=1, delay_mean=D)
    delivered = pol.n.sum(axis=1)
    assert (delivered <= T).all()
    assert (delivered >= T - 12 * D).all()   # all but the last few delays have arrived


def test_batch_feedback_arrives_only_at_period_end():
    env = StationaryBernoulli(ARMS)
    P = 400                                       # > 255: catches counter overflow
    pol = make(ThompsonSampling, env, R=4)
    simulate(env, pol, P - 1, env_seed=0, batch_period=P)
    assert pol.n.sum() == 0                       # nothing seen during the first "day"
    pol = make(ThompsonSampling, env, R=4)
    simulate(env, pol, P, env_seed=0, batch_period=P)
    assert (pol.n.sum(axis=1) == P).all()         # the whole day arrives at once
    assert (pol.s <= pol.n).all()


def test_zero_delay_path_equals_immediate_path():
    env = StationaryBernoulli(ARMS)
    a = simulate(env, make(ThompsonSampling, env, seed=5), 500, env_seed=2)
    b = simulate(env, make(ThompsonSampling, env, seed=5), 500, env_seed=2, delay_mean=0.0)
    np.testing.assert_array_equal(a.regret, b.regret)


# ---------------------------------------------------------------- theory + reproducibility
def test_kl_bernoulli():
    assert kl_bernoulli(0.3, 0.3) == pytest.approx(0.0)
    assert kl_bernoulli(0.5, 0.25) == pytest.approx(0.5 * np.log(2) + 0.5 * np.log(0.5 / 0.75))
    assert kl_bernoulli(0.03, 0.05) > 0


def test_lai_robbins():
    c = lai_robbins_constant([0.4, 0.5])
    assert c == pytest.approx(0.1 / kl_bernoulli(0.4, 0.5))
    assert lai_robbins_curve([0.4, 0.5], [1, np.e]) == pytest.approx([0.0, c])


def test_ab_sample_size_textbook_value():
    # 10% -> 12% at alpha .05, power .8 needs ~3,841 per arm (standard calculators)
    assert abs(ab_sample_size(0.10, 0.02) - 3841) < 15


def test_simulation_is_reproducible():
    env = StationaryBernoulli(ARMS)
    r1 = simulate(env, make(ThompsonSampling, env, seed=9), 400, env_seed=4)
    r2 = simulate(env, make(ThompsonSampling, env, seed=9), 400, env_seed=4)
    np.testing.assert_array_equal(r1.regret, r2.regret)


# ---------------------------------------------------------------- contextual stretch (LinUCB)
from bandits.contextual import (BlindTS, ContextualOracle, DeviceEnvironment, LinUCB,  # noqa: E402
                                PerDeviceTS, UniformCtx, simulate_contextual)

CTX_ENV = DeviceEnvironment(["desktop", "mobile", "tablet"], [0.3, 0.6, 0.1],
                            [[0.02, 0.03, 0.05], [0.05, 0.03, 0.02], [0.03, 0.05, 0.03]])


def test_linucb_sherman_morrison_matches_direct_ridge_solution():
    rng = np.random.default_rng(0)
    R = 3
    pol = LinUCB(CTX_ENV, R, rng, alpha=0.5, ridge=1.0)
    X, A, Y = [], [], []
    for _ in range(300):
        c = rng.integers(CTX_ENV.C, size=R)
        x = CTX_ENV.features(c)
        a = rng.integers(CTX_ENV.K, size=R)
        r = (rng.random(R) < 0.3).astype(float)
        pol.update(a, c, x, r)
        X.append(x); A.append(a); Y.append(r)
    X, A, Y = np.array(X), np.array(A), np.array(Y)       # (T, R, d), (T, R), (T, R)
    for run in range(R):
        for k in range(CTX_ENV.K):
            m = A[:, run] == k
            Xk, yk = X[m, run], Y[m, run]
            M = np.eye(CTX_ENV.d) + Xk.T @ Xk
            np.testing.assert_allclose(pol.A_inv[run, k], np.linalg.inv(M), atol=1e-10)
            theta = np.linalg.solve(M, Xk.T @ yk)
            np.testing.assert_allclose(pol.A_inv[run, k] @ pol.b[run, k], theta, atol=1e-10)


def test_linucb_score_formula():
    pol = LinUCB(CTX_ENV, 1, np.random.default_rng(0), alpha=2.0)
    x = CTX_ENV.features(np.array([1]))
    s = pol.scores(x)                  # fresh: θ = 0, A⁻¹ = I  ->  score = α·||x||
    np.testing.assert_allclose(s, 2.0 * np.sqrt(2.0))


@pytest.mark.parametrize("cls", [ContextualOracle, UniformCtx, BlindTS, PerDeviceTS, LinUCB])
def test_contextual_regret_nonnegative(cls):
    kw = {"alpha": 0.5} if cls is LinUCB else {}
    pol = cls(CTX_ENV, 6, np.random.default_rng(1), **kw)
    res = simulate_contextual(CTX_ENV, pol, 1500, env_seed=0, record_every_step=True)
    assert (res.step_regret >= -1e-12).all()
    if cls is ContextualOracle:
        assert (res.regret == 0).all() and res.all_right[-1].all()


def test_context_blind_policy_pays_at_least_the_personalisation_gap():
    """Even a perfect context-blind policy loses (oracle rate - best blind rate) per visitor."""
    gap = CTX_ENV.oracle_rate() - CTX_ENV.best_blind_rate()
    res = simulate_contextual(CTX_ENV, BlindTS(CTX_ENV, 100, np.random.default_rng(0)), 3000, env_seed=0)
    assert res.regret[-1].mean() >= 0.95 * gap * 3000
