# Problem C: Bandits for a 5-banner homepage test

All numbers are means over **200 independent seeded runs per algorithm**, with 95% confidence intervals of the mean. `python run_all.py` regenerates every number and figure ([results/summary.md](results/summary.md)). How to run it: [README.md](README.md). Product-manager memo: [MEMO.md](MEMO.md).

## 1. Setup

**Simulator.** There are $K = 5$ banners with hidden conversion rates $p = (2.0, 3.0, 3.5, 4.0, 5.0)\%$. Each visitor sees one banner and converts with probability $p_k$. Runs last $10^6$ visitors, and business numbers are read at $10^5$. Policies are vectorised over the 200 runs: their state arrays have shape runs × arms.

**Common random numbers.** Each step draws one uniform number $u_{r,k}$ per (run, arm) from an environment RNG, seeded identically for every algorithm. Banner $k$ converts if and only if $u_{r,k} < p_k$. All algorithms therefore face the same visitors, which removes most of the noise from comparisons. Every (experiment, algorithm) seed is derived from one master seed in `config.yaml`.

**Metric.** We use pseudo-regret, $R_T = \sum_{t \le T} (p^\star - p_{a_t})$: the expected conversions lost versus always showing the best banner. It is ≥ 0 by construction, and a test checks this. Under drift we use *dynamic* regret against the banner that is best at time $t$. **P(best)** is the share of runs whose most-shown banner is the true best.

**Algorithms.**

- **Required:** Uniform A/B/n; ε-greedy with ε = 0.1; UCB1; Thompson Sampling (TS) with a Beta(1,1) prior.
- **Baselines:** Oracle, which always shows the best banner (regret 0), and ε-decay with $\varepsilon_t = \min(1, 2000/t)$.
- **A/B test, then ship:** round-robin for 7,456 visitors per arm, then ship the observed winner. The test size is a two-proportion power calculation for 4% → 5% at α = 0.05 and 80% power. This is what most teams mean by "an A/B test".
- **Fix and stretch:** Discounted TS for drift (§4.1); LinUCB with device type (§4.4).

## 2. Math

### 2.1 Beta posterior update (Thompson Sampling)
Start from a prior $\theta \sim \mathrm{Beta}(\alpha_0, \beta_0)$ and observe $s$ conversions in $n$ impressions. Bayes' rule multiplies the Bernoulli likelihood by the prior:

$$p(\theta \mid s, n) \;\propto\; \theta^{s}(1-\theta)^{n-s} \cdot \theta^{\alpha_0-1}(1-\theta)^{\beta_0-1} \;=\; \theta^{\alpha_0+s-1}(1-\theta)^{\beta_0+n-s-1} \;\Longrightarrow\; \theta \mid s, n \sim \mathrm{Beta}(\alpha_0+s,\ \beta_0+n-s).$$

The prior is conjugate, so an update is two additions: a conversion adds 1 to α, and a miss adds 1 to β. The posterior mean, $(\alpha_0+s)/(\alpha_0+\beta_0+n)$, tends to $s/n$. For each banner TS draws $\tilde\theta_k \sim \mathrm{Beta}(\alpha_k, \beta_k)$ and shows $\arg\max_k \tilde\theta_k$. Each banner is therefore shown with exactly the posterior probability that it is the best. A test checks the closed form against brute-force Bayes on a 20,001-point grid.

### 2.2 Why UCB1's bonus is $\sqrt{2 \ln t / n_i}$ (Hoeffding sketch)
Take $n$ i.i.d. rewards in $[0,1]$ with mean $\mu$. Hoeffding gives $P(\mu \ge \hat\mu_n + a) \le e^{-2na^2}$. We want the bound to fail with probability at most $t^{-4}$, which sums over $t$. Setting $e^{-2na^2} = t^{-4}$ gives $a = \sqrt{2 \ln t / n}$, so $\hat\mu_i + \sqrt{2 \ln t / n_i}$ is an upper confidence bound on $\mu_i$.

A sub-optimal arm $i$ can be chosen only if one of three things happens:

- (i) the best arm's UCB falls below $\mu^\star$;
- (ii) arm $i$ is overestimated by more than its width;
- (iii) arm $i$'s width is still $\ge \Delta_i / 2$.

Events (i) and (ii) each have probability $\le t^{-4}$, so summed over all $t$ they add only a constant. Event (iii) stops once $n_i \ge 8 \ln t / \Delta_i^2$. Hence (Auer et al., 2002)

$$\mathbb{E}[R_T] \;\le\; \sum_{i:\Delta_i>0} \frac{8 \ln T}{\Delta_i} + \Big(1 + \frac{\pi^2}{3}\Big) \sum_i \Delta_i \;=\; O(\log T).$$

Because of the $\ln t$ term, a neglected arm's bonus keeps growing slowly. Every arm is therefore revisited infinitely often, but only logarithmically rarely.

### 2.3 Asymptotic regret growth and the Lai–Robbins bound
- **Uniform:** $\Theta(T)$, with slope $\bar\Delta = 0.015$ per visitor.
- **Fixed ε-greedy:** $\Theta(T)$. A fraction ε of traffic stays random forever, so the slope tends to $\varepsilon\bar\Delta = 0.0015$. It never stops paying for exploration.
- **ε-decay ($c/t$):** total exploration is $\sum_t c/t \approx c \ln T$, so regret is $O(\log T)$ if $c$ is large enough for the gaps.
- **UCB1:** $O(\log T)$, from §2.2.
- **TS:** $O(\log T)$. It is also asymptotically optimal: it matches the bound below (Agrawal & Goyal, 2012; Kaufmann et al., 2012).

**Lai–Robbins (1985).** Every consistent policy satisfies

$$\liminf_{T\to\infty} \frac{\mathbb{E}[R_T]}{\ln T} \;\ge\; C = \sum_{i:\Delta_i>0} \frac{\Delta_i}{\mathrm{KL}(p_i \,\|\, p^\star)}, \qquad \mathrm{KL}(p \,\|\, q) = p \ln\frac{p}{q} + (1-p) \ln\frac{1-p}{1-q}.$$

Our KLs are tiny, for example $\mathrm{KL}(4\% \,\|\, 5\%) = 0.0011$, which gives **C = 21.1**. This bounds the **growth rate** $dR/d\ln T$, not the level of regret at a finite $T$. With KLs this small the asymptotic regime arrives late, so we compare slopes (Fig. 2c).

## 3. Results (stationary)

| algorithm | lost @10k | **lost @100k** (± 95% CI) | p90 @100k | lost @1M | P(best) @10k | log-log slope 100k→1M |
|---|---|---|---|---|---|---|
| Oracle | 0 | 0 | 0 | 0 | 100% | — |
| **Thompson Sampling** | 51 | **90 ± 5** | 128 | **128** | 93% | 0.15 |
| ε-decay (2000/t) | 84 | 166 ± 14 | 168 | 264 | 93% | 0.20 |
| ε-greedy (0.1) | 54 | 223 ± 18 | 350 | 1,573 | 72% | 0.85 |
| Discounted TS (γ = 0.9998) | 70 | 514 ± 6 | 570 | 4,966 | 94% | 0.98 |
| A/B test, then ship | 150 | 559 | 559 | 559 | (testing) | 0 |
| UCB1 | 130 | 938 ± 5 | 980 | 3,490 | 92% | 0.57 |
| Uniform A/B/n | 150 | 1,500 | 1,504 | 15,000 | 20% | 1.00 |

<p align="center"><img src="results/fig1_regret.png" alt="Fig. 1: cumulative regret, first 100k visitors and full 1M horizon" width="62%"> <img src="results/fig3_prob_best.png" alt="Fig. 3: share of runs whose most-shown banner is the true best" width="36%"></p>

**Theory shows up empirically (Fig. 2).**

- **Log-log view (2a).** Uniform has slope 1. Fixed ε-greedy bends upward to slope 0.85 and converges onto its predicted line, $0.0015\,t$. TS and ε-decay flatten toward slope 0.
- **Semilog view (2b).** TS is a straight line in $\ln t$, the signature of logarithmic regret.
- **Growth rate (2c).** TS's $dR/d\ln t$ rises to **18 ± 2 at t ≈ 800k and approaches C = 21.1 from below**. UCB1's growth rate is about 1,320, roughly **60× the bound**. ε-decay settles at 30. That equals $c\bar\Delta = 2000 \times 0.015$: its regret is pure scheduled exploration.
- **Level versus rate.** TS's regret at 1M (128) is below $C \ln T = 292$. This is no contradiction: the bound is a liminf of $R/\ln T$, and the early phase, where $R \le \Delta t$, keeps the level low for a long time.

<p align="center"><img src="results/fig2_regret_logscale.png" alt="Fig. 2: (a) log-log regret, (b) regret vs ln t with the Lai–Robbins line, (c) growth rate dR/d ln t vs the bound" width="100%"></p>

**Why UCB1 does badly here.** Hoeffding assumes rewards anywhere in [0,1], with worst-case variance 1/4. The arms that matter convert at 3–5%, with variance $p(1-p) \approx 0.03$–$0.05$, so UCB1's confidence width is 2.3–2.9× too wide ($\sqrt{0.25/p(1-p)}$). The pulls needed to rule out a loser scale with width², so UCB1 explores about 5–9× more than it should. At 1M it still sends **23%** of traffic to losers, against 1% for TS. Variance-aware indices such as KL-UCB or UCB-V fix this; TS gets it for free from the Beta posterior.

**Did we find the winner? (Fig. 3, top right)** TS, UCB1 and ε-decay make the right call in about 93% of runs after 10k visitors, and in ≥ 99% by 100k. Fixed ε-greedy lags at 72% after 10k, and its regret has a heavy tail: median 172, mean 223. That is because 11% of runs lose more than twice the median. Those runs settle on a runner-up early and escape only through the 10% random traffic. ε-decay looks good, but only because c = 2000 suits these gaps, which we would not know in practice. Even so, about 1% of its runs lock onto the wrong banner; the worst loses 1,048.

## 4. Making it realistic: what breaks

### 4.1 Non-stationary rates and the Discounted-TS fix
We ran two drift patterns over 14 days of 7,143 visitors each:

- **Novelty decay:** a new banner starts at 6% and fades to 2.5% (τ = 20k visitors).
- **Weekend effect:** banner 1 jumps to 6% on Saturday and Sunday, while the weekday winner drops to 3.5%.

**Discounted TS** (Raj & Kalyani, 2017) shrinks its success and failure counts before every update: $S \leftarrow \gamma S + r$ and $F \leftarrow \gamma F + (1 - r)$. It samples from $\mathrm{Beta}(1+S, 1+F)$. An observation from $k$ visitors ago then carries weight $\gamma^k$, giving an effective memory of $1/(1-\gamma)$ visitors.

| dynamic regret @100k | TS | D-TS (γ = .9998) | ε-greedy | UCB1 | Uniform |
|---|---|---|---|---|---|
| novelty decay | **182 ± 12** | 518 ± 6 | 294 ± 22 | 911 | 1,293 |
| weekend effect | 791 ± 9 | **624 ± 7** | 874 ± 15 | 961 | 1,700 |

- **The weekend effect breaks TS.** Its regret is 9× its stationary value (791 vs 90). After tens of thousands of weekday visitors, its posterior is too confident to notice a 2-day regime; this shows as staircases in Fig. 5. D-TS cuts the loss by 21%, and by 28% at γ = 0.9999 (Fig. 6).
- **Novelty decay: TS survives (182).** The change happens once and early, while TS is still exploring. After that, forgetting only adds noise, so D-TS does worse.
- **Forgetting has a price.** On a stationary problem D-TS loses 5.7× more than TS, and its regret is linear again because it never becomes certain. The γ sweep (Fig. 6) is a bias–variance trade-off. The memory should match how fast the world really changes, and forgetting should be used only when drift is expected.

<p align="center"><img src="results/fig5_nonstationary.png" alt="Fig. 5: true rates and dynamic regret under novelty decay and the weekend effect" width="55%"> <img src="results/fig6_gamma_sweep.png" alt="Fig. 6: Discounted-TS memory sweep" width="38%"></p>

### 4.2 Delayed feedback
Each conversion is reported after an exponential delay with a mean of 1, 6 or 24 hours, at 300 visitors per hour. We also test a **nightly batch**, where all of a day's feedback arrives at midnight.

| regret @100k | no delay | 1 h | 6 h | 24 h | nightly batch |
|---|---|---|---|---|---|
| TS | 93 | 87 | 97 | 127 | 145 |
| UCB1 | 940 | 938 | 942 | 950 | 1,033 |
| ε-greedy | 238 | 209 | 204 | 227 | 270 |

Continuous delays cost little. At a 24-hour mean delay TS gives up 34 conversions (+37%), because feedback still streams in at every step, only staler. The **nightly batch** shows the real failure mode for deterministic policies. UCB1's index cannot change during the day, so it sends **an entire day's traffic to one banner**: the steps in Fig. 7b. TS keeps randomising from its posterior, which spreads traffic sensibly between updates. That randomisation is the main practical argument for TS in production pipelines (Chapelle & Li, 2011).

<p align="center"><img src="results/fig7_delayed.png" alt="Fig. 7: regret vs delay, and regret over time with a nightly batch" width="70%"></p>

### 4.3 Very close arms (3.0% vs 3.1%)
A properly powered A/B test needs **464,178 visitors per arm** (928k in total) to detect this gap. TS has the right banner in front in 79% of runs after 100k visitors, and in 98% after 1M. An A/B test sized for a 1-point lift ships the right banner only 69% of the time. **None of this matters much commercially.** The worst possible loss is 0.1 percentage point × visitors, and TS loses only 32 conversions per 100k. Bandits minimise *regret*, not *identification error*. When arms are this close a wrong pick is cheap, and pretending to know the winner is the bigger risk ([Fig. 4](results/fig4_close_arms.png)).

### 4.4 Stretch: contextual bandit (LinUCB) with device type
**Setup.** Visitors are 60% mobile, 30% desktop and 10% tablet, and the best banner differs by device: banner 4 (5.0%) on desktop, banner 0 (4.8%) on mobile and banner 2 (4.5%) on tablet. The policy sees $x = [1, \mathbf{1}_{\text{mobile}}, \mathbf{1}_{\text{tablet}}]$ before choosing. Regret is measured against the oracle that shows the best banner *for each device*.

**Disjoint LinUCB** (Li et al., 2010) keeps one ridge regression per banner: $A_k = I + \sum x x^\top$, $b_k = \sum r\,x$ and $\hat\theta_k = A_k^{-1} b_k$. It shows the banner that maximises

$$\hat\theta_k^\top x + \alpha \sqrt{x^\top A_k^{-1} x}.$$

The bonus is the width of the confidence ellipsoid in direction $x$, the linear analogue of UCB1's $\sqrt{2\ln t/n}$. $A_k^{-1}$ is kept current with the Sherman–Morrison rank-one update, at $O(d^2)$ per step; a test checks it against direct inversion. **Choosing α:** Li et al.'s $\alpha = 1 + \sqrt{\ln(2/\delta)/2} = 2.36$ assumes rewards spread over [0,1], the same problem as UCB1 in §3. Scaling it by the Bernoulli noise level, $\sqrt{p(1-p)} \approx 0.2$, gives α ≈ 0.5. This value was fixed *before* the sweep.

| regret @100k vs per-device oracle | regret (± 95% CI) | right banner on every device @10k | @100k |
|---|---|---|---|
| **LinUCB (α = 0.5)** | **131 ± 6** | 44% | 95% |
| Thompson Sampling per device | 191 ± 10 | 44% | 94% |
| Thompson Sampling, ignoring device | 1,175 ± 7 | 0% | 0% |
| Uniform A/B/n | 1,544 | 0% | 0% |

- **Personalisation is worth more than the choice of algorithm.** The per-device oracle converts at 4.83%, but the best single banner converts at only 3.78%. A device-blind policy therefore loses **at least 1,050 conversions per 100k**, however well it learns. Blind TS lands at 1,175.
- **LinUCB beat per-device TS by about 60 conversions.** A likely reason is that the shared intercept pools information across devices, so the low-traffic tablet segment learns faster. We did not isolate this effect.
- **LinUCB is fragile in α (Fig. 8c).** Its regret is 1,110 at α = 0.05, where it locks in early; 129 at α = 0.5; and 787 at the textbook α = 2.36, 4× worse than per-device TS. α = 0.5 was set in advance but happens to be the sweep's best value, so treat LinUCB's win as optimistic.
- With a single categorical feature, **per-device TS is the safer default**, because it needs no tuning. LinUCB pays off when there are many or continuous features and a per-segment table is infeasible.

<p align="center"><img src="results/fig8_contextual.png" alt="Fig. 8: (a) regret vs the per-device oracle, (b) right banner on every device, (c) LinUCB alpha sweep" width="100%"></p>

## 5. Limitations
- **Simple visitors.** Visitors are i.i.d. Bernoulli, with no repeat visits or interference. The contextual model assumes the device effect is additive in $x$ and fixed over time.
- **Hand-set tuning.** The ε-decay constant $c$ and the D-TS γ were set by hand. Results are sensitive to γ, and the best γ depends on drift we would not know in advance.
- **Expected, not realised, loss.** We report pseudo-regret. Realised conversions carry extra Bernoulli noise of about $\pm\sqrt{pT} \approx \pm 70$ per 100k.
- **Textbook UCB1.** We used the Hoeffding version. KL-UCB would be the fair "optimistic" competitor at low conversion rates, and would probably close most of the gap to TS.
- **Biased lift estimates.** Adaptive sampling under-samples the losing banners, so a bandit gives biased estimates of each banner's lift. If the team needs an effect size with a confidence interval, use an A/B test or keep a uniform hold-out (see [MEMO.md](MEMO.md)).

**References.** Lai & Robbins (1985), *Adv. Appl. Math.* · Auer, Cesa-Bianchi & Fischer (2002), *Machine Learning* · Agrawal & Goyal (2012), *COLT* · Kaufmann, Korda & Munos (2012), *ALT* · Chapelle & Li (2011), *NeurIPS* · Li, Chu, Langford & Schapire (2010), *WWW* · Raj & Kalyani (2017), arXiv:1707.09727.
