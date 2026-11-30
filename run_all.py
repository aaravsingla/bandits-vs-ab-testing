#!/usr/bin/env python
"""Regenerate every simulation, figure and table for Problem C.

    python run_all.py              # full run (200 runs per algorithm; a few minutes on 8 cores)
    python run_all.py --quick      # smoke run: 20 runs, horizons / 10, written to results_quick/
    python run_all.py --plots-only # re-draw figures from the cached raw results

All parameters and seeds come from config.yaml.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import zlib
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import yaml

from bandits import contextual as ctx
from bandits import envs, policies
from bandits import plotting as P
from bandits.simulate import SimResult, make_checkpoints, simulate
from bandits.theory import (ab_sample_size, epsilon_greedy_linear_rate, kl_bernoulli,
                            lai_robbins_constant, lai_robbins_curve)

ROOT = Path(__file__).resolve().parent


# ---------------------------------------------------------------------------- seeds
def derive_seed(master: int, *names) -> int:
    """Stable 32-bit seed from the master seed and a tuple of names."""
    ss = np.random.SeedSequence([master] + [zlib.crc32(str(n).encode()) for n in names])
    return int(ss.generate_state(1)[0])


# ---------------------------------------------------------------------------- builders
def build_env(spec):
    kind = spec["kind"]
    if kind == "stationary":
        return envs.StationaryBernoulli(spec["arms"])
    if kind == "novelty":
        return envs.NoveltyDecay(spec["base"], spec["boost"], spec["tau"])
    if kind == "weekend":
        return envs.WeekendEffect(spec["weekday"], spec["weekend"], spec["visitors_per_day"])
    raise ValueError(kind)


def build_policy(key, K, R, rng, env, cfg):
    pc = cfg["policies"]
    a0, b0 = pc["prior_alpha"], pc["prior_beta"]
    if key == "uniform":
        return policies.Uniform(K, R, rng)
    if key == "oracle":
        return policies.Oracle(K, R, rng, env)
    if key == "eps":
        return policies.EpsilonGreedy(K, R, rng, pc["epsilon"])
    if key == "epsdecay":
        return policies.EpsilonDecay(K, R, rng, pc["eps_decay_c"])
    if key == "ucb1":
        return policies.UCB1(K, R, rng)
    if key == "ts":
        return policies.ThompsonSampling(K, R, rng, a0, b0)
    if key == "dts":
        return policies.DiscountedTS(K, R, rng, pc["discount_gamma"], a0, b0)
    if key.startswith("dts_g"):
        return policies.DiscountedTS(K, R, rng, float(key[5:]), a0, b0)
    if key == "ab":
        ab = pc["ab_test"]
        m = ab_sample_size(ab["baseline"], ab["mde"], ab["alpha"], ab["power"])
        return policies.ABTestThenShip(K, R, rng, m)
    raise ValueError(key)


def build_ctx_env(cfg):
    c = cfg["contextual"]
    return ctx.DeviceEnvironment(c["devices"], c["device_probs"], c["rates"])


def build_ctx_policy(key, env, R, rng, cfg):
    if key == "oracle":
        return ctx.ContextualOracle(env, R, rng)
    if key == "uniform":
        return ctx.UniformCtx(env, R, rng)
    if key == "tsblind":
        return ctx.BlindTS(env, R, rng)
    if key == "tsdevice":
        return ctx.PerDeviceTS(env, R, rng)
    if key == "linucb":
        return ctx.LinUCB(env, R, rng, cfg["contextual"]["linucb_alpha"])
    if key.startswith("linucb_a"):
        return ctx.LinUCB(env, R, rng, float(key[8:]))
    raise ValueError(key)


def run_ctx_job(job, cfg, raw_dir):
    t0 = time.time()
    env = build_ctx_env(cfg)
    rng = np.random.default_rng(derive_seed(cfg["seed"], job["exp"], job["algo"], "policy"))
    pol = build_ctx_policy(job["algo"], env, job["R"], rng, cfg)
    res = ctx.simulate_contextual(env, pol, job["T"],
                                  env_seed=derive_seed(cfg["seed"], job["seed_group"], "env"))
    path = raw_dir / f"{job['exp']}__{job['algo']}.npz"
    np.savez_compressed(path, name=res.name, checkpoints=res.checkpoints, regret=res.regret,
                        best_pick=res.all_right, final_pulls=res.final_pulls)
    return str(path), time.time() - t0


def run_job(job, cfg, raw_dir):
    """Executed in a worker process. Saves one .npz and returns its path."""
    if job.get("contextual"):
        return run_ctx_job(job, cfg, raw_dir)
    t0 = time.time()
    env = build_env(job["env"])
    rng = np.random.default_rng(derive_seed(cfg["seed"], job["exp"], job["algo"], "policy"))
    pol = build_policy(job["algo"], env.K, job["R"], rng, env, cfg)
    res = simulate(env, pol, job["T"],
                   env_seed=derive_seed(cfg["seed"], job["seed_group"], "env"),
                   delay_seed=derive_seed(cfg["seed"], job["seed_group"], "delay"),
                   delay_mean=job.get("delay_mean", 0.0),
                   batch_period=job.get("batch_period", 0),
                   checkpoints=make_checkpoints(job["T"], job.get("extra_cps", ())))
    path = raw_dir / f"{job['exp']}__{job['algo']}.npz"
    np.savez_compressed(path, name=res.name, checkpoints=res.checkpoints, regret=res.regret,
                        best_pick=res.best_pick, final_pulls=res.final_pulls)
    return str(path), time.time() - t0


def load(raw_dir, exp, algo) -> SimResult:
    z = np.load(raw_dir / f"{exp}__{algo}.npz")
    return SimResult(str(z["name"]), z["checkpoints"], z["regret"], z["best_pick"], z["final_pulls"])


# ---------------------------------------------------------------------------- job list
MAIN_ALGOS = ["oracle", "ts", "ucb1", "eps", "epsdecay", "dts", "ab", "uniform"]
REALISM_ALGOS = ["ts", "ucb1", "eps", "uniform"]
CTX_ALGOS = ["oracle", "linucb", "tsdevice", "tsblind", "uniform"]


def make_jobs(cfg, R):
    jobs = []
    m, ns, dl, ca = cfg["main"], cfg["nonstationary"], cfg["delayed"], cfg["close_arms"]
    main_env = {"kind": "stationary", "arms": m["arms"]}
    for a in MAIN_ALGOS:
        jobs.append(dict(exp="main", seed_group="main", algo=a, env=main_env, T=m["horizon"], R=R,
                         extra_cps=(m["business_horizon"],)))
    for a in ["ts", "ucb1", "eps", "epsdecay", "uniform", "ab"]:
        jobs.append(dict(exp="close", seed_group="close", algo=a,
                         env={"kind": "stationary", "arms": ca["arms"]}, T=ca["horizon"], R=R,
                         extra_cps=(m["business_horizon"],)))
    ns_envs = {
        "novelty": {"kind": "novelty", **ns["novelty"]},
        "weekend": {"kind": "weekend", **ns["weekend"], "visitors_per_day": ns["visitors_per_day"]},
        "stationary": main_env,
    }
    for name, spec in ns_envs.items():
        algos = (["oracle"] + REALISM_ALGOS + ["dts"]) if name != "stationary" else []
        algos += [f"dts_g{g}" for g in ns["gamma_sweep"]]
        for a in algos:
            jobs.append(dict(exp=f"ns_{name}", seed_group=f"ns_{name}", algo=a, env=spec,
                             T=ns["horizon"], R=R))
    for h in dl["delay_hours"]:
        for a in REALISM_ALGOS:
            jobs.append(dict(exp=f"delay_{h}h", seed_group="delay", algo=a, env=main_env,
                             T=dl["horizon"], R=R, delay_mean=h * dl["visitors_per_hour"]))
    for a in REALISM_ALGOS:   # feedback loaded once a day by a nightly batch job
        jobs.append(dict(exp="delay_batch", seed_group="delay", algo=a, env=main_env,
                         T=dl["horizon"], R=R, batch_period=dl["batch_period"]))
    cx = cfg["contextual"]
    for a in CTX_ALGOS + [f"linucb_a{x}" for x in cx["alpha_sweep"]]:
        jobs.append(dict(exp="ctx", seed_group="ctx", algo=a, contextual=True, T=cx["horizon"], R=R))
    return jobs


# ---------------------------------------------------------------------------- figures
LABEL = {"oracle": "Oracle (always best)", "ts": "Thompson Sampling", "ucb1": "UCB1",
         "eps": "ε-greedy (ε = {eps})", "epsdecay": "ε-decay (ε = {c}/t)",
         "dts": "Discounted TS (γ = {g})", "ab": "A/B test, then ship", "uniform": "Uniform A/B/n split"}


def label(key, cfg):
    pc = cfg["policies"]
    return LABEL[key].format(eps=pc["epsilon"], c=pc["eps_decay_c"], g=pc["discount_gamma"])


def fig_main(cfg, raw, out, summary):
    m = cfg["main"]
    arms, T, TB = m["arms"], m["horizon"], m["business_horizon"]
    res = {a: load(raw, "main", a) for a in MAIN_ALGOS}

    # ---- Figure 1: cumulative regret, linear axes, with 95% CI bands
    fig, axes = P.plt.subplots(1, 2, figsize=(11, 4.2))
    for ax, horizon, title in [(axes[0], TB, f"First {TB:,} visitors"),
                               (axes[1], T, f"Full horizon ({T:,} visitors)")]:
        for a in MAIN_ALGOS:
            r = res[a]
            keep = r.checkpoints <= horizon
            mean, lo, hi = r.mean_ci()
            P.band(ax, r.checkpoints[keep], mean[keep], lo[keep], hi[keep], a, label(a, cfg), scale_x=1e3)
        ax.set_title(title, loc="left")
        ax.set_xlabel("visitors (thousands)")
        ax.set_ylabel("cumulative regret (expected conversions lost)")
        ax.set_xlim(0, horizon / 1e3)
        ax.set_ylim(bottom=0)
    axes[1].legend(loc="upper left")
    P.note(axes[0], f"mean of {res['ts'].regret.shape[1]} runs, shaded = 95% CI of the mean\n"
                    f"true rates: {', '.join(f'{p:.1%}' for p in arms)}", "upper left")
    P.save(fig, out / "fig1_regret.png")

    # ---- Figure 2: asymptotic growth on log scales + Lai-Robbins
    C = lai_robbins_constant(arms)
    show = ["ts", "ucb1", "eps", "epsdecay", "uniform", "ab"]
    cps = res["ts"].checkpoints
    slope = epsilon_greedy_linear_rate(arms, cfg["policies"]["epsilon"])
    fig, axes = P.plt.subplots(1, 3, figsize=(15.5, 4.4))

    ax = axes[0]  # log-log: linear vs logarithmic growth
    for a in show:
        r = res[a]
        ax.plot(r.checkpoints, r.mean_ci()[0], color=P.color(a), label=label(a, cfg))
    ref_t = np.array([1e3, T])
    ax.plot(ref_t, slope * ref_t, color=P.INK_2, lw=1, ls=":")
    ax.text(1.5e3, slope * 1.5e3 * 0.45, f"slope 1 (linear):\nε·mean(Δ)·t = {slope:.4f}·t", color=P.INK_2, fontsize=8)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(100, T)
    ax.set_ylim(1, None)
    ax.set_title("(a) Log-log: slope 1 = linear regret", loc="left")
    ax.set_xlabel("visitors t (log scale)")
    ax.set_ylabel("mean cumulative regret (log scale)")
    ax.legend(loc="upper left", fontsize=7.8)

    ax = axes[1]  # semilog-x: logarithmic regret is a straight line
    for a in show:
        r = res[a]
        mean, lo, hi = r.mean_ci()
        P.band(ax, r.checkpoints, mean, lo, hi, a, label(a, cfg))
    ax.plot(cps, lai_robbins_curve(arms, cps), color=P.REFERENCE, ls=(0, (5, 3)), lw=1.6,
            label=f"Lai–Robbins {C:.1f}·ln t")
    ax.set_xscale("log")
    ax.set_xlim(100, T)
    ax.set_ylim(0, 1.6 * res["ts"].mean_ci()[0][-1] + 150)
    ax.set_title("(b) Regret vs ln t: log regret = straight line", loc="left")
    ax.set_xlabel("visitors t (log scale)")
    ax.set_ylabel("cumulative regret (95% CI band)")
    ax.legend(loc="upper left", fontsize=7.8, handles=[ax.get_lines()[-1]])

    ax = axes[2]  # growth rate dR/d(ln t) vs the Lai-Robbins constant
    grid = np.unique(cps[np.searchsorted(cps, np.logspace(2.5, np.log10(T), 19)).clip(0, len(cps) - 1)])
    slopes = {}
    for a in [x for x in show if x != "ab"]:   # A/B-then-ship has slope 0 after it commits
        r = res[a]
        idx = np.searchsorted(r.checkpoints, grid)
        inc = np.diff(r.regret[idx], axis=0) / np.diff(np.log(grid))[:, None]   # per run, per window
        m_ = inc.mean(axis=1)
        h_ = 1.96 * inc.std(axis=1, ddof=1) / np.sqrt(inc.shape[1])
        mid = np.sqrt(grid[1:] * grid[:-1])
        P.band(ax, mid, m_, np.maximum(m_ - h_, 1e-1), m_ + h_, a, label(a, cfg))
        slopes[a] = {"t_mid": mid.tolist(), "slope": m_.tolist(), "ci95": h_.tolist()}
    ax.axhline(C, color=P.REFERENCE, ls=(0, (5, 3)), lw=1.6,
               label=f"Lai–Robbins C = Σ Δᵢ / KL(pᵢ‖p*) = {C:.1f}\n(asymptotic floor for any consistent policy)")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(300, T)
    ax.set_ylim(1, None)
    ax.legend(loc="upper left", fontsize=7.8, handles=[ax.get_lines()[-1]])
    ax.set_title("(c) Growth rate dR / d(ln t) vs the lower bound", loc="left")
    ax.set_xlabel("visitors t (log scale)")
    ax.set_ylabel("regret added per unit of ln t")
    P.save(fig, out / "fig2_regret_logscale.png")
    summary["growth_rate"] = slopes

    # ---- Figure 3: P(most-shown banner is the true best)
    fig, ax = P.plt.subplots(figsize=(6.4, 4.2))
    for a in ["ts", "ucb1", "eps", "epsdecay", "dts", "ab", "uniform"]:
        r = res[a]
        p = r.best_pick.mean(axis=1)
        se = np.sqrt(np.clip(p * (1 - p), 1e-12, None) / r.best_pick.shape[1])
        P.band(ax, r.checkpoints, 100 * p, 100 * (p - 1.96 * se), 100 * (p + 1.96 * se), a, label(a, cfg))
    ax.set_xscale("log")
    ax.set_xlim(100, T)
    ax.set_ylim(0, 102)
    ax.axhline(20, color=P.REFERENCE, lw=0.8, ls=":")
    ax.text(110, 6, "dotted line: random guess (1 in 5)", color=P.INK_2, fontsize=8)
    ax.set_title("Did we find the winner?", loc="left")
    ax.set_xlabel("visitors t (log scale)")
    ax.set_ylabel("% of runs whose most-shown banner is the best one")
    ax.legend(loc="lower right", bbox_to_anchor=(1.0, 0.3), fontsize=8)
    P.save(fig, out / "fig3_prob_best.png")

    # ---- numbers for the report and the memo
    table = {}
    for a in MAIN_ALGOS:
        r = res[a]
        row = {}
        for t in (10_000, TB, T):
            x = r.at(t) if t in r.checkpoints else r.regret[np.searchsorted(r.checkpoints, t)]
            idx = np.searchsorted(r.checkpoints, t)
            row[str(t)] = {
                "mean": float(x.mean()), "ci95": float(1.96 * x.std(ddof=1) / np.sqrt(len(x))),
                "median": float(np.median(x)), "p90": float(np.percentile(x, 90)),
                "p_best": float(r.best_pick[idx].mean()),
            }
        # empirical log-log slope over the last decade (1 = linear, ~0 = log)
        mean = r.mean_ci()[0]
        i0, i1 = np.searchsorted(r.checkpoints, T // 10), len(r.checkpoints) - 1
        if mean[i0] > 0:
            row["loglog_slope_last_decade"] = float(np.log(mean[i1] / mean[i0]) / np.log(r.checkpoints[i1] / r.checkpoints[i0]))
        table[a] = {"name": r.name, **row}
    best_rate = max(arms)
    summary["main"] = {
        "arms": arms, "horizon": T, "business_horizon": TB, "n_runs": int(res["ts"].regret.shape[1]),
        "lai_robbins_constant": C,
        "lai_robbins_at": {str(t): C * np.log(t) for t in (10_000, TB, T)},
        "kl_to_best": {f"{p:.3f}": kl_bernoulli(p, best_rate) for p in arms if p < best_rate},
        "eps_greedy_linear_slope": slope,
        "ab_test_n_per_arm": ab_sample_size(**{k: cfg["policies"]["ab_test"][k] for k in ("alpha", "power")},
                                            p_base=cfg["policies"]["ab_test"]["baseline"],
                                            mde=cfg["policies"]["ab_test"]["mde"]),
        "expected_conversions_oracle_business": best_rate * TB,
        "table": table,
    }


def fig_close(cfg, raw, out, summary):
    ca = cfg["close_arms"]
    algos = ["ts", "ucb1", "eps", "epsdecay", "ab", "uniform"]
    res = {a: load(raw, "close", a) for a in algos}
    fig, axes = P.plt.subplots(1, 2, figsize=(11, 4.0))
    for a in algos:
        r = res[a]
        mean, lo, hi = r.mean_ci()
        P.band(axes[0], r.checkpoints, mean, lo, hi, a, label(a, cfg), scale_x=1e3)
        p = r.best_pick.mean(axis=1)
        axes[1].plot(r.checkpoints, 100 * p, color=P.color(a), label=label(a, cfg))
    axes[0].set_title("Close arms (3.0% vs 3.1%): regret", loc="left")
    axes[0].set_xlabel("visitors (thousands)")
    axes[0].set_ylabel("cumulative regret (conversions lost)")
    axes[0].set_xlim(0, ca["horizon"] / 1e3)
    axes[0].set_ylim(bottom=0)
    axes[0].legend(loc="upper left", fontsize=8)
    axes[1].set_xscale("log")
    axes[1].set_xlim(100, ca["horizon"])
    axes[1].set_ylim(0, 102)
    axes[1].axhline(50, color=P.REFERENCE, lw=0.8, ls=":")
    axes[1].text(1.2e5, 51.5, "coin flip", color=P.INK_2, fontsize=8)
    n_ab = ab_sample_size(ca["arms"][0], ca["arms"][1] - ca["arms"][0])
    axes[1].axvline(2 * n_ab, color=P.REFERENCE, lw=0.8, ls="--")
    axes[1].text(2 * n_ab * 0.93, 8, f"A/B test needs\n{2 * n_ab:,} visitors\n(80% power)", ha="right",
                 color=P.INK_2, fontsize=8)
    axes[1].set_title("…and did we find the winner?", loc="left")
    axes[1].set_xlabel("visitors t (log scale)")
    axes[1].set_ylabel("% runs whose most-shown banner is best")
    P.save(fig, out / "fig4_close_arms.png")
    tb = cfg["main"]["business_horizon"]
    summary["close_arms"] = {
        "arms": ca["arms"], "ab_test_n_per_arm_80pct_power": n_ab,
        "table": {a: {"name": res[a].name,
                      **{str(t): {"regret_mean": float(res[a].regret[np.searchsorted(res[a].checkpoints, t)].mean()),
                                  "p_best": float(res[a].best_pick[np.searchsorted(res[a].checkpoints, t)].mean())}
                         for t in (tb, ca["horizon"])}} for a in algos},
    }


def fig_nonstationary(cfg, raw, out, summary):
    ns = cfg["nonstationary"]
    T, vpd = ns["horizon"], ns["visitors_per_day"]
    algos = REALISM_ALGOS + ["dts"]
    fig, axes = P.plt.subplots(2, 2, figsize=(11, 7.2), gridspec_kw={"height_ratios": [1, 1.6]})
    summary["nonstationary"] = {}
    t_grid = np.arange(0, T, 50)
    for col, name in enumerate(["novelty", "weekend"]):
        spec = {"kind": name, **ns[name]} if name == "novelty" else \
            {"kind": "weekend", **ns["weekend"], "visitors_per_day": vpd}
        env = build_env(spec)
        rates = np.array([env.rates(t) for t in t_grid])
        ax = axes[0, col]
        greys = ["#b9b8b2", "#a3a29c", "#8a8984", "#6f6e69", "#3d3c39"]
        ys = 100 * rates[-1]
        order = np.argsort(ys)
        label_y = ys.copy()
        for i in range(1, len(order)):          # nudge labels that would overlap
            label_y[order[i]] = max(label_y[order[i]], label_y[order[i - 1]] + 0.22)
        for k in range(env.K):
            ax.plot(t_grid / vpd, 100 * rates[:, k], lw=1.4, color=greys[k] if k else "#e34948")
            ax.text(T / vpd * 1.005, label_y[k], f"arm {k}", fontsize=7.5, color=P.INK_2, va="center")
        ax.set_xlim(0, T / vpd)
        ax.set_ylabel("true conversion rate (%)")
        ax.set_title("Novelty decay: new banner (arm 0) fades" if name == "novelty"
                     else "Weekend effect: arm 1 wins Sat–Sun", loc="left")
        ax = axes[1, col]
        rows = {}
        for a in algos:
            r = load(raw, f"ns_{name}", a)
            mean, lo, hi = r.mean_ci()
            P.band(ax, r.checkpoints / vpd, mean, lo, hi, a, label(a, cfg))
            rows[a] = {"name": r.name, "regret_mean": float(mean[-1]),
                       "ci95": float(hi[-1] - mean[-1])}
        ax.set_xlim(0, T / vpd)
        ax.set_ylim(bottom=0)
        ax.set_xlabel("day")
        ax.set_ylabel("dynamic regret (vs best banner *today*)")
        if col == 0:
            ax.legend(loc="upper left", fontsize=8)
        summary["nonstationary"][name] = rows
    P.save(fig, out / "fig5_nonstationary.png")

    # gamma sweep: forgetting helps when the world moves and costs when it doesn't
    fig, ax = P.plt.subplots(figsize=(6.4, 3.9))
    gammas = ns["gamma_sweep"]
    xs = np.arange(len(gammas))
    sweep = {}
    for name, c in [("novelty", "#e34948"), ("weekend", "#6250d6"), ("stationary", P.INK_2)]:
        ms, cis = [], []
        for g in gammas:
            r = load(raw, f"ns_{name}", f"dts_g{g}")
            x = r.regret[-1]
            ms.append(x.mean())
            cis.append(1.96 * x.std(ddof=1) / np.sqrt(len(x)))
        ax.errorbar(xs, ms, yerr=cis, color=c, marker="o", ms=5, capsize=3, lw=1.6, label=name)
        sweep[name] = {str(g): float(m_) for g, m_ in zip(gammas, ms)}
    ax.set_xticks(xs, [f"{g:g}\n({'∞' if g == 1 else f'{1 / (1 - g):,.0f}'})" for g in gammas])
    ax.set_xlabel("discount γ  (effective memory in visitors)")
    ax.set_ylabel(f"regret after {T:,} visitors")
    ax.set_title("Discounted TS: how much to forget?", loc="left")
    ax.set_ylim(bottom=0)
    ax.legend(loc="upper right")
    P.save(fig, out / "fig6_gamma_sweep.png")
    summary["nonstationary"]["gamma_sweep"] = sweep


def fig_delayed(cfg, raw, out, summary):
    dl = cfg["delayed"]
    hours = dl["delay_hours"]
    exps = [f"delay_{h}h" for h in hours] + ["delay_batch"]
    ticks = [f"{h} h" if h else "none" for h in hours] + ["nightly\nbatch"]
    fig, axes = P.plt.subplots(1, 2, figsize=(11, 4.0))
    rows = {}
    for a in REALISM_ALGOS:
        ms, cis = [], []
        for e in exps:
            x = load(raw, e, a).regret[-1]
            ms.append(x.mean())
            cis.append(1.96 * x.std(ddof=1) / np.sqrt(len(x)))
        axes[0].errorbar(range(len(exps)), ms, yerr=cis, color=P.color(a), marker="o", ms=5,
                         capsize=3, lw=1.6, label=label(a, cfg))
        rows[a] = {t.replace("\n", " "): float(m_) for t, m_ in zip(ticks, ms)}
    axes[0].axvspan(len(hours) - 0.5, len(hours) + 0.5, color=P.GRID, alpha=0.5, lw=0)
    axes[0].set_xticks(range(len(exps)), ticks)
    axes[0].set_xlabel("conversion delay (exponential, mean)  |  all feedback once a day")
    axes[0].set_ylabel(f"regret after {dl['horizon']:,} visitors")
    axes[0].set_title("Delayed feedback", loc="left")
    axes[0].set_ylim(bottom=0)
    axes[0].legend(loc="center left", fontsize=8)
    for a in REALISM_ALGOS:
        r = load(raw, "delay_batch", a)
        mean, lo, hi = r.mean_ci()
        P.band(axes[1], r.checkpoints / dl["batch_period"], mean, lo, hi, a, label(a, cfg))
    axes[1].set_xlim(0, dl["horizon"] / dl["batch_period"])
    axes[1].set_ylim(bottom=0)
    axes[1].set_title("Regret over time, feedback loaded once a day", loc="left")
    axes[1].set_xlabel("day")
    axes[1].set_ylabel("cumulative regret")
    P.save(fig, out / "fig7_delayed.png")
    summary["delayed"] = rows


def fig_contextual(cfg, raw, out, summary):
    cx = cfg["contextual"]
    env = build_ctx_env(cfg)
    T = cx["horizon"]
    lab = {"oracle": "Oracle (best banner per device)", "linucb": f"LinUCB (α = {cx['linucb_alpha']:g})",
           "tsdevice": "Thompson Sampling per device", "tsblind": "Thompson Sampling (ignores device)",
           "uniform": "Uniform A/B/n split"}
    res = {a: load(raw, "ctx", a) for a in CTX_ALGOS}
    fig, axes = P.plt.subplots(1, 3, figsize=(15.5, 4.3))
    for a in CTX_ALGOS:
        r = res[a]
        mean, lo, hi = r.mean_ci()
        P.band(axes[0], r.checkpoints / 1e3, mean, lo, hi, a, lab[a])
        if a != "oracle":
            axes[1].plot(r.checkpoints, 100 * r.best_pick.mean(axis=1), color=P.color(a),
                         ls=P.STYLES.get(a, "-"), label=lab[a])
    gap = env.oracle_rate() - env.best_blind_rate()
    axes[0].plot([0, T / 1e3], [0, gap * T], color=P.REFERENCE, lw=1, ls=":")
    axes[0].text(T / 1e3 * 0.55, gap * T * 0.55 * 0.55, f"dotted: floor for any device-blind\npolicy, {gap:.4f} per visitor",
                 color=P.INK_2, fontsize=8, ha="left")
    axes[0].set_xlim(0, T / 1e3)
    axes[0].set_ylim(bottom=0)
    axes[0].set_title("(a) Regret vs the per-device oracle", loc="left")
    axes[0].set_xlabel("visitors (thousands)")
    axes[0].set_ylabel("cumulative regret (conversions lost)")
    axes[0].legend(loc="upper left", fontsize=7.8)
    axes[1].set_xscale("log")
    axes[1].set_xlim(100, T)
    axes[1].set_ylim(0, 102)
    axes[1].set_title("(b) Right banner on every device?", loc="left")
    axes[1].text(130, 92, "device-blind policies: 0% by construction", color=P.INK_2, fontsize=8)
    axes[1].set_xlabel("visitors t (log scale)")
    axes[1].set_ylabel("% runs: most-shown banner is best on all 3 devices")
    ax = axes[2]
    alphas = cx["alpha_sweep"]
    ms, cis = [], []
    for al in alphas:
        x = load(raw, "ctx", f"linucb_a{al}").regret[-1]
        ms.append(x.mean())
        cis.append(1.96 * x.std(ddof=1) / np.sqrt(len(x)))
    ax.errorbar(range(len(alphas)), ms, yerr=cis, color=P.color("linucb"), marker="o", ms=5, capsize=3,
                lw=1.6, label="LinUCB")
    tsd = res["tsdevice"].regret[-1].mean()
    ax.axhline(tsd, color=P.color("tsdevice"), ls=P.STYLES["tsdevice"], lw=1.4, label="TS per device")
    ax.set_xticks(range(len(alphas)), [f"{al:g}" for al in alphas])
    ax.set_xlabel("LinUCB exploration weight α")
    ax.set_ylabel(f"regret after {T:,} visitors")
    ax.set_ylim(bottom=0)
    ax.set_title("(c) LinUCB is sensitive to α", loc="left")
    ax.legend(loc="upper right", fontsize=8)
    P.save(fig, out / "fig8_contextual.png")

    rows = {}
    for a in CTX_ALGOS:
        x = res[a].regret[-1]
        rows[a] = {"name": lab[a], "regret_mean": float(x.mean()),
                   "ci95": float(1.96 * x.std(ddof=1) / np.sqrt(len(x))),
                   "all_right_final": float(res[a].best_pick[-1].mean()),
                   "all_right_10k": float(res[a].best_pick[np.searchsorted(res[a].checkpoints, min(10_000, T))].mean())}
    summary["contextual"] = {
        "horizon": T, "oracle_rate": env.oracle_rate(), "best_blind_rate": env.best_blind_rate(),
        "blind_floor_regret": gap * T, "table": rows,
        "alpha_sweep": {f"{al:g}": {"mean": float(m_), "ci95": float(c_)} for al, m_, c_ in zip(alphas, ms, cis)},
    }


# ---------------------------------------------------------------------------- summary
def write_summary_md(summary, cfg, path):
    m = summary["main"]
    TB, T = m["business_horizon"], m["horizon"]
    best = max(m["arms"])
    lines = [f"# Results summary (auto-generated by run_all.py, {m['n_runs']} runs per algorithm)", "",
             f"Arms: {', '.join(f'{p:.1%}' for p in m['arms'])}. "
             f"Lai–Robbins constant C = {m['lai_robbins_constant']:.2f}, "
             f"so the bound is {m['lai_robbins_at'][str(TB)]:.0f} at t = {TB:,} and "
             f"{m['lai_robbins_at'][str(T)]:.0f} at t = {T:,}.", "",
             f"## Lost conversions (regret) per {TB:,} visitors", "",
             f"Oracle gets {best * TB:,.0f} expected conversions.", "",
             "| algorithm | lost @10k | lost @100k (±95% CI) | median | p90 | lost @1M | log-log slope (last decade) | P(best) @100k |",
             "|---|---|---|---|---|---|---|---|"]
    for a, row in m["table"].items():
        r10, rb, rT = row["10000"], row[str(TB)], row[str(T)]
        lines.append(f"| {row['name']} | {r10['mean']:.0f} | {rb['mean']:.0f} ± {rb['ci95']:.0f} | "
                     f"{rb['median']:.0f} | {rb['p90']:.0f} | {rT['mean']:.0f} | "
                     f"{row.get('loglog_slope_last_decade', float('nan')):.2f} | {100 * rb['p_best']:.0f}% |")
    c = summary["close_arms"]
    lines += ["", f"## Close arms {c['arms']}  (A/B test needs {c['ab_test_n_per_arm_80pct_power']:,} per arm)", "",
              "| algorithm | regret @100k | P(best) @100k | regret @1M | P(best) @1M |", "|---|---|---|---|---|"]
    for a, row in c["table"].items():
        r1, r2 = row[str(TB)], row[str(cfg["close_arms"]["horizon"])]
        lines.append(f"| {row['name']} | {r1['regret_mean']:.1f} | {100 * r1['p_best']:.0f}% | "
                     f"{r2['regret_mean']:.1f} | {100 * r2['p_best']:.0f}% |")
    lines += ["", "## Non-stationary (dynamic regret after 100k visitors)", "",
              "| algorithm | novelty decay | weekend effect |", "|---|---|---|"]
    ns = summary["nonstationary"]
    for a in ns["novelty"]:
        lines.append(f"| {ns['novelty'][a]['name']} | {ns['novelty'][a]['regret_mean']:.0f} ± {ns['novelty'][a]['ci95']:.0f} | "
                     f"{ns['weekend'][a]['regret_mean']:.0f} ± {ns['weekend'][a]['ci95']:.0f} |")
    lines += ["", "Discounted-TS γ sweep (regret @100k):", "",
              "| γ | " + " | ".join(ns["gamma_sweep"]["novelty"]) + " |",
              "|---|" + "---|" * len(ns["gamma_sweep"]["novelty"])]
    for name, row in ns["gamma_sweep"].items():
        lines.append(f"| {name} | " + " | ".join(f"{v:.0f}" for v in row.values()) + " |")
    d = summary["delayed"]
    hrs = list(next(iter(d.values())).keys())
    lines += ["", "## Delayed feedback (regret @100k)", "",
              "| algorithm | " + " | ".join(hrs) + " |", "|---|" + "---|" * len(hrs)]
    for a, row in d.items():
        lines.append(f"| {label(a, cfg)} | " + " | ".join(f"{v:.0f}" for v in row.values()) + " |")
    c = summary["contextual"]
    lines += ["", f"## Stretch: contextual bandit by device (regret vs per-device oracle @{c['horizon']:,})", "",
              f"Per-device oracle converts {100 * c['oracle_rate']:.2f}%, the best single banner "
              f"{100 * c['best_blind_rate']:.2f}%; a device-blind policy loses at least "
              f"{c['blind_floor_regret']:.0f}.", "",
              "| algorithm | regret (±95% CI) | right banner on every device @10k | @end |", "|---|---|---|---|"]
    for a, row in c["table"].items():
        lines.append(f"| {row['name']} | {row['regret_mean']:.0f} ± {row['ci95']:.0f} | "
                     f"{100 * row['all_right_10k']:.0f}% | {100 * row['all_right_final']:.0f}% |")
    lines += ["", "LinUCB α sweep: " + ", ".join(f"α={k}: {v['mean']:.0f}" for k, v in c["alpha_sweep"].items())]
    path.write_text("\n".join(lines) + "\n")


# ---------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=str(ROOT / "config.yaml"))
    ap.add_argument("--quick", action="store_true", help="20 runs, horizons/10, results_quick/")
    ap.add_argument("--plots-only", action="store_true", help="reuse cached raw results")
    args = ap.parse_args()

    cfg = yaml.safe_load(open(args.config))
    R = cfg["n_runs"]
    out = ROOT / "results"
    if args.quick:
        R = 20
        for sec in ("main", "close_arms", "nonstationary", "delayed", "contextual"):
            cfg[sec]["horizon"] //= 10
        cfg["main"]["business_horizon"] //= 10
        out = ROOT / "results_quick"
    raw = out / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    if args.plots_only and not any(raw.glob("*.npz")):
        sys.exit(f"--plots-only needs cached results in {raw}/, which are not in the repo. "
                 f"Run `python run_all.py{' --quick' if args.quick else ''}` once first.")

    if not args.plots_only:
        jobs = make_jobs(cfg, R)
        # longest jobs first so the pool stays busy
        jobs.sort(key=lambda j: -j["T"] * (2 if j["algo"] in ("ts", "dts") else 1))
        print(f"running {len(jobs)} simulation jobs x {R} runs on {cfg['n_workers']} workers ...", flush=True)
        t0 = time.time()
        with ProcessPoolExecutor(max_workers=min(cfg["n_workers"], os.cpu_count() or 1)) as ex:
            futs = {ex.submit(run_job, j, cfg, raw): j for j in jobs}
            for i, f in enumerate(as_completed(futs), 1):
                path, dt = f.result()
                print(f"  [{i:3d}/{len(jobs)}] {Path(path).stem:40s} {dt:6.1f}s", flush=True)
        print(f"simulations done in {time.time() - t0:.0f}s")

    P.setup()
    summary = {"config": cfg}
    fig_main(cfg, raw, out, summary)
    fig_close(cfg, raw, out, summary)
    fig_nonstationary(cfg, raw, out, summary)
    fig_delayed(cfg, raw, out, summary)
    fig_contextual(cfg, raw, out, summary)
    (out / "summary.json").write_text(json.dumps(summary, indent=2, default=float))
    write_summary_md(summary, cfg, out / "summary.md")
    print(f"figures and tables written to {out}/")


if __name__ == "__main__":
    main()
