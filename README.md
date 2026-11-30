# Bandits vs A/B testing: picking the best of 5 homepage banners

**Problem C: Decision-Making Under Uncertainty (Experimentation and Bandits).**

A product team has 5 homepage banners, each with a hidden conversion rate between 2% and 5%. They want to find the best one while losing as few conversions as possible. This repo:
- simulates that problem;
- compares eight strategies over 200 seeded runs each;
- checks the results against the theory (Beta posterior, Hoeffding/UCB1, Lai–Robbins);
- stress-tests the strategies under drift, delayed feedback and near-identical banners;
- implements the stretch goal, a contextual bandit (LinUCB) that personalises by device type.

## Deliverables

| | File | What it is |
|---|---|---|
| 1 | **This repo** | Runnable code, fixed seeds, one command to regenerate everything, 50 tests |
| 2 | [**REPORT.pdf**](REPORT.pdf) (4 pages) · [REPORT.md](REPORT.md) | Approach, math, results, limitations. The PDF is rendered from the Markdown. |
| – | [**MEMO.pdf**](MEMO.pdf) (1 page) · [MEMO.md](MEMO.md) | Recommendation memo for a non-technical product manager: A/B test or bandit? |
| – | [results/summary.md](results/summary.md) | Every number quoted in the report, written by `run_all.py` |
| – | [AI_CHAT_WALKTHROUGH.md](AI_CHAT_WALKTHROUGH.md) | Condensed walkthrough of the AI-assisted working sessions |

## Headline result

Expected conversions lost per 100,000 visitors, compared with always showing the best banner (mean of 200 runs, ± 95% CI):

| Strategy | Lost per 100k |
|---|---|
| **Thompson Sampling** | **90 ± 5** |
| ε-decay (ε = 2000/t) | 166 ± 14 |
| ε-greedy (ε = 0.1) | 223 ± 18 |
| A/B test (power-calculated), then ship the winner | 559 |
| UCB1 | 938 ± 5 |
| Uniform split forever | 1,500 |

![Cumulative regret of every strategy, first 100k visitors and full 1M horizon](results/fig1_regret.png)

Thompson Sampling's regret grows like ln t, at a rate close to the Lai–Robbins lower bound (18 ± 2 vs C = 21.1). It also survives delayed and nightly-batched feedback. A weekend effect breaks it, which a discounted ("forgetful") variant partly fixes. Details are in the [report](REPORT.pdf).

## Quick start

You need Python 3.10 or newer. The results were produced with Python 3.12 on macOS.

```bash
git clone <this-repo-url> && cd <repo-folder>
```

```bash
python3 -m venv .venv && source .venv/bin/activate
```

```bash
pip install -r requirements.txt
```

Run the tests (50 correctness tests, about 4 s):

```bash
pytest -q
```

Run a 30-second smoke test: 20 runs per algorithm, horizons ÷ 10, written to `results_quick/`:

```bash
python run_all.py --quick
```

Run the full experiment. This means 200 runs per algorithm and every figure and table, and takes about 4 minutes on 8 cores:

```bash
python run_all.py
```

The full run writes:
- `results/fig1…fig8*.png`
- `results/summary.md` and `results/summary.json`
- cached raw arrays in `results/raw/` (git-ignored, about 30 MB)

Once the cache exists, `python run_all.py --plots-only` redraws the figures without re-simulating.

| Flag | Effect |
|---|---|
| `--config PATH` | use another config file (default `config.yaml`) |
| `--quick` | 20 runs, horizons ÷ 10, output to `results_quick/` |
| `--plots-only` | redraw figures and summary from `results/raw/` |

## Reproducibility

- **One config file.** Every parameter and seed lives in [config.yaml](config.yaml): the master seed `20261130`, the arm rates, horizons, ε, γ, α and the scenario settings.
- **Order-independent seeds.** Each simulation job gets its own seed, derived from the master seed and the job's name with `numpy.random.SeedSequence`. Results therefore do not depend on the number of worker processes or the order they run in. A test checks that the same seed gives identical results.
- **Common random numbers.** All algorithms in one experiment share the environment's random numbers. Every algorithm sees the same "would visitor *t* have converted on banner *k*?" coin flips, which makes comparisons between algorithms much less noisy.
- **Pinned dependencies.** Versions are pinned in [requirements.txt](requirements.txt).

## Repository layout

```
.
├── run_all.py            builds every job from config.yaml, runs them in parallel, draws figures, writes summary
├── config.yaml           all parameters and seeds
├── requirements.txt      pinned dependencies
├── bandits/
│   ├── envs.py           stationary, novelty-decay and weekend-effect simulators
│   ├── policies.py       Uniform, A/B-then-ship, ε-greedy, ε-decay, UCB1, Thompson Sampling,
│   │                     Discounted TS, Oracle (all vectorised over runs)
│   ├── simulate.py       vectorised simulator with optional delayed / nightly-batch feedback
│   ├── contextual.py     stretch goal: device-type environment, LinUCB, per-device TS
│   ├── theory.py         Bernoulli KL, Lai–Robbins bound, UCB1 bound, A/B sample size
│   └── plotting.py       shared figure style (one fixed colour per algorithm)
├── tests/test_bandits.py 50 pytest tests
├── tools/build_report_pdf.py   renders REPORT.md / MEMO.md to PDF (optional)
├── results/              figures + summary.md / summary.json (raw/ is git-ignored)
├── REPORT.md / REPORT.pdf
└── MEMO.md / MEMO.pdf
```

**How the simulator is fast.** Every policy keeps its state as `(runs × arms)` arrays, so one Python loop over visitors advances all 200 runs at once. One million visitors × 200 runs takes about a minute per algorithm. Policies receive feedback through a batched `update(n, s)` call, which is how delayed feedback plugs in without changing any policy.

## What is tested

`pytest -q` runs 50 tests:

- **Posterior correctness.** The Beta update matches the counts. It also matches brute-force Bayes' rule on a 20,001-point grid. TS draws have the posterior mean. Discounted TS with γ = 1 is exactly TS, and for γ < 1 it forgets geometrically.
- **Regret ≥ 0 and non-decreasing.** Checked for every policy in all three environments. The Oracle has exactly zero regret, even when rates drift. Uniform's regret equals its expectation.
- **UCB1 pulls every arm exactly once first.** Its index also matches the formula computed by hand. The A/B test round-robins and then commits to the observed winner.
- **Delayed feedback.**
  - No observations are lost or invented.
  - A nightly batch delivers nothing until the day ends, then the whole day at once.
  - A zero delay gives exactly the immediate-feedback path.
- **Theory helpers.** KL(p‖p) = 0. The Lai–Robbins constant matches its formula. The sample-size formula gives the textbook value: 3,841 per arm for 10% → 12%.
- **LinUCB.** The Sherman–Morrison inverse matches a direct ridge-regression solve. The score matches its formula. A device-blind policy pays at least the personalisation gap.
- **Reproducibility.** The same seed gives identical results.

## Rebuilding the PDFs (optional)

The PDFs are rendered from the Markdown with headless Chrome, and KaTeX typesets the math. This is not needed to run the experiments. To rebuild them you need Chrome, Chromium or Edge, plus one extra package:

```bash
pip install markdown==3.7
```

```bash
python tools/build_report_pdf.py
```

```bash
python tools/build_report_pdf.py MEMO.md MEMO.pdf
```
