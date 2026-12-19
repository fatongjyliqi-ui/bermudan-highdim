# Bermudan max-calls in high dimension: Longstaff-Schwartz vs. Deep Optimal Stopping

Faton Gjyliqi · portfolio project · code, tests and data in this repository

## Abstract

When does a neural stopping rule beat least-squares regression for Bermudan
options in high dimension? I compare Longstaff-Schwartz (LSM) with Deep
Optimal Stopping (DOS; Becker, Cheridito and Jentzen 2019) on BCJ's
symmetric and asymmetric max-call benchmarks, up to d = 100 assets.
- **Method.** Both methods produce the same stopping-rule object. One code
  path evaluates it on common paths: lower bounds on fresh paths, upper
  bounds from the Andersen-Broadie dual. Differences are paired, over 5
  seeds.
- **Result.** In the symmetric model DOS leads up to d = 5 with the default
  layout D1 and up to d = 10 with layout D2, by up to 0.14 % of the price. In
  the asymmetric model it leads up to d = 10 with D1 and up to d = 20 with D2,
  by up to 0.50 %. At
  d = 50 and 100, regressions with 12-18 basis functions that encode the
  payoff's structure are ahead:
  - symmetric: by 0.43 (0.51 % of the price) at d = 100, against D1 (D2 was
    not run there; at d = 20 and 50 the regression beats both layouts);
  - asymmetric: by 0.73 (0.24 %) at d = 100, against the better of two DOS
    layouts.
- **Bounds and cost.** The duality gaps of the structured regressions fall
  to 0.08-0.21 %. From d = 20 (symmetric) and d = 50 (asymmetric) on, their
  lower bounds also lie above BCJ's published DOS lower bounds. LSM needs
  about 50 times fewer training paths per exercise date.
- **Limit.** The generic polynomial basis becomes infeasible beyond
  d ≈ 20 with our path counts. The result is therefore "structured
  regression beats DOS at d ≥ 50 on these max-calls" (in the symmetric
  model already from d = 20 on), not "regression beats neural networks".

## 1. Problem

A Bermudan option pays g(S_{t_n}) if exercised at one of the dates
0 = t_0 < t_1 < ... < t_N. Its price is the optimal stopping value
V_0 = sup_τ E[e^{−r t_τ} g(S_{t_τ})] over stopping times with values in
{t_0, ..., t_N}. The optimal rule stops when the payoff exceeds the
continuation value C_n(S_{t_n}) = E[V_{n+1} | S_{t_n}]. In d dimensions C_n
is a function on ℝ^d, and that is where both methods differ.

Benchmarks (BCJ 2019, Sec. 4.1, Tables 1-2):

- **Max-call:** payoff (max_i S^i − K)⁺, K = 100, T = 3, N = 9 (10 equidistant
  dates including t = 0).
- **Market:** r = 5 %, dividend yield δ = 10 %, independent geometric Brownian
  motions, s₀ = 100.
- **Symmetric model:** σ_i = 0.2 for all assets.
- **Asymmetric model:** σ_i = 0.1 + i/(2d) for d > 5, up to 0.6, and
  σ_i = 0.08 + 0.32 (i − 1)/(d − 1) for d ≤ 5.

→ derivations: [`docs/notes.md`](docs/notes.md) M1-M2;
values: [`docs/benchmarks.md`](docs/benchmarks.md).

## 2. Methods

### 2.1 Common frame: one rule, two bounds

- A fitted rule decides "stop / continue" at every date. Its decision at
  t = 0 is a constant fixed from training data.
- **Lower bound L.** The mean discounted cash flow of the rule on fresh
  evaluation paths (4 × 250,000). Since the rule defines a stopping time,
  E[L] ≤ V_0.
- **Upper bound U = L + Δ.** By duality,
  V_0 ≤ E[max_n (g_n − M_n)] for every martingale M with M_0 = 0. Δ is the
  duality gap of the martingale built from the same rule by nested
  simulation (1000 outer × 1000 inner paths, Andersen-Broadie 2004).
  Δ ≥ 0 on every path, so U ≥ L in every seed.
- **Independent streams.** Training, validation, evaluation, outer and inner
  paths come from fixed, independent streams of one seed.
- **Paired differences.** All rules of a seed share the evaluation and outer
  paths, so differences between rules are paired.

→ notes M2.1, M3.1-M3.4.

### 2.2 Longstaff-Schwartz

- **Algorithm.** Backward induction on 5·10⁵ training paths: regress the
  realised discounted cash flow of the rule from t_{n+1} on basis functions
  of S_{t_n}, using in-the-money paths only. Stop where the payoff is at
  least the fitted continuation value (LS 2001). The rule is then evaluated
  out of sample.
- **Bases.** The four bases differ in how much structure of the problem they
  use. x = s/K, and x₍₁₎ ≥ ... ≥ x₍d₎ are the sorted assets:

| Input | functions | payoff | max | sorting | top-2 reduction | σ | # at d = 20 / 50 / 100 |
|-------|-----------|--------|-----|---------|-----------------|---|------------------------|
| (a) polynomial | all monomials of degree ≤ 2 in x | – | – | – | – | – | 231 / 1,326 / 5,151 |
| (b) compact | 1, x₍₁₎, …, x₍d₎, g/K, mean(x) | ✓ | ✓ | ✓ | – | – | 23 / 53 / 103 |
| (c) sorted polynomial | monomials of degree ≤ 3 in x₍₁₎, x₍₂₎, plus g/K and (g/K)² | ✓ | ✓ | ✓ | ✓ | – | 12 / 12 / 12 |
| L3 | (c) and σ of the top two assets, σ·x | ✓ | ✓ | ✓ | ✓ | ✓ | 18 / 18 / 18 |
| DOS input | (x, g) into a network | ✓ | via g | – | – | – | 5,281 / 13,321 / 34,721 parameters per date (D1) |

- Only (a) is generic.
- (b) is small and linear, but it knows the payoff and the order statistics.
- The basis per d is chosen on separate validation paths before evaluation
  (paired rule; fixed in advance for d ≥ 20, for d ≤ 10 only after the
  evaluation results were visible, section 8).

→ notes M2.2, M2.4, M5.0; `src/bermudan/lsm.py`.

### 2.3 Deep Optimal Stopping

- **Idea.** One network per date maps (x, g) to a stop probability. It is
  trained backwards to maximise the expected cash flow of the resulting
  stopping time. The relaxed objective is linear in the network output, so
  its maximiser is the hard rule (BCJ 2019).
- **Budget.** BCJ's paper budget: (3000 + d) steps × 8192 fresh paths per
  date, width d + 40.
- **Choices BCJ leave open:** depth (their text is inconsistent),
  batch-norm placement, learning rate. Two layouts are reported:
  - **D1** (default): batch norm before each ReLU;
  - **D2**: additionally on the input and the output logit.

  In evaluation mode both are networks of BCJ's form (8). The headline uses
  D1, as fixed before the runs. Claims about "DOS" are checked against D2
  where D2 was run: asymmetric at every d, symmetric at d = 10, 20 and 50.

→ notes M4.1-M4.3; `src/bermudan/dos.py`.

### 2.4 Protocol

- Hypotheses and decision rules were written down, with their date, before
  each run and are collected in
  [`docs/preregistration.md`](docs/preregistration.md). This repository was
  published after the runs, so its git history does not timestamp them.
  Where a rule was changed, the change and a new prediction are recorded
  before the run.
- Distances are given in % of the reference price: BCJ's point estimate, or
  the lattice value 13.902 for d = 2 symmetric. The 95 % intervals over seeds
  use t quantiles.

→ notes M5.0.

## 3. Benchmarks and validation

- **Literature values.** Every literature value was checked against the
  original table, with page. → [`docs/benchmarks.md`](docs/benchmarks.md)
  - AB 2004, Table 2: lattice value 13.902 for d = 2.
  - BCJ 2019, Tables 1-2: L̂, Û for d = 2-500.
  - LS 2001, Table 1: American put.
- **Closed forms as test oracles.**
  - Black-Scholes with dividends;
  - the two-asset max-call (Stulz 1982), with the bivariate normal cdf via
    Owen's T;
  - the put with two exercise dates (formula from the author's bachelor
    thesis), against which LSM recovers the critical price S* = 91.60.
- **Tests.** 155 tests in the default run, plus 13 slow ones. Every numerical
  method is tested against a hand-computed or literature value. → `tests/`
- **Finding while checking the literature.** The finite-difference value
  4.478 in LS Table 1, often read as the American put price, is the
  50-date Bermudan price: a CRR tree gives 4.4778 (50 dates) and 4.4867
  (American). → notes M0, `docs/benchmarks.md` section 4.

## 4. Results

### 4.1 Symmetric max-call

| d | L DOS D1 | L LSM (c) | DOS − (c) [% of price] | (U − L)/L DOS | (U − L)/L (c) | BCJ L̂ / Û |
|---|----------|-----------|------------------------|---------------|---------------|------------|
| 2 | 13.906 | 13.893 | +0.012 [+0.09 %] | 0.17 % | 0.24 % | 13.895 / 13.903 |
| 5 | 26.142 | 26.106 | +0.035 [+0.14 %] | 0.18 % | 0.30 % | 26.156 / 26.162 |
| 10 | 38.285 | 38.300 | −0.015 [−0.04 %] | 0.33 % | 0.27 % | 38.321 / 38.353 |
| 20 | 51.506 | 51.699 | −0.192 [−0.37 %] | 0.58 % | 0.18 % | 51.571 / 51.765 |
| 50 | 69.473 | 69.853 | −0.380 [−0.54 %] | 0.72 % | 0.10 % | 69.582 / 69.889 |
| 100 | 83.300 | 83.729 | −0.428 [−0.51 %] | 0.63 % | 0.08 % | 83.380 / 83.787 |

Means over 5 seeds; the sign of DOS − (c) is the same in 5 of 5 seeds at every
d. → notes M5.6, M5.7, M5.9.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/dos_minus_lsm_dark.svg">
  <img alt="Paired difference of lower bounds, DOS minus the best LSM basis, in % of the price, against d; symmetric and asymmetric model, DOS layouts D1 and D2" src="docs/figures/dos_minus_lsm_light.svg">
</picture>

*Figure 1. L_DOS − L_LSM in % of the price, with 95 % intervals over seeds.
Left: symmetric, against (c). D2 was run at d = 10, 20, 50 only, with 3 seeds.
Right: asymmetric, against L3. DOS leads at small d in both models.
Symmetric: the lead changes between d = 5 and 10 with D1, between d = 10
and 20 with D2. Asymmetric: between d = 10 and 20 with D1, between d = 20
and 50 with D2.*

- **Layout D2 at d = 10** (block N, seeds 1-3, run on 19 December after a
  pre-registered prediction, notes M5.14): D2 − (c) = +0.038 [+0.10 %], positive
  in 3 of 3 seeds (seed-se 0.0006), and D2 − D1 = +0.050. So DOS still leads at
  d = 10 with D2; at d = 20 it is behind with both layouts (D2 − (c) = −0.151).

- **Against (b)** (symmetric): DOS leads up to d = 10, is level at d = 20
  and behind at d = 50 and 100 (−0.30 / −0.34 %).
- **(c) and BCJ.** From d = 20 on, L(c) lies above BCJ's published DOS lower
  bound (+0.13 / +0.27 / +0.35, 9-18 SE) and below their upper bound. Our D1
  is 0.04-0.11 below BCJ's L̂ at d ≥ 10, so the shortfall is not explained by
  our DOS implementation.
- **The generic basis (a)** was run only up to d = 20.
  - There it is 0.044 / 0.214 / 0.335 / 0.546 below the best rule
    (0.31 / 0.82 / 0.88 / 1.06 %), and the worst rule at d = 10 and 20.
  - At d = 50 it has 1,326 functions: the design matrix of 5·10⁵ training
    paths takes 5.3 GB and one dual block of 2·10⁶ inner states 21 GB, beyond
    the 16 GB machine.

### 4.2 Asymmetric max-call

| d | L D1 | L D2 | L LSM L3 | D2 − L3 [%] | D1 − L3 [%] | (U − L)/L D2 | (U − L)/L L3 | BCJ L̂ / Û |
|---|------|------|----------|-------------|-------------|--------------|--------------|------------|
| 2 | 19.786 | 19.794 | 19.743 | +0.051 [+0.26 %] | +0.043 [+0.22 %] | 0.25 % | 0.57 % | 19.802 / 19.813 |
| 5 | 37.947 | 37.956 | 37.764 | +0.192 [+0.50 %] | +0.183 [+0.48 %] | 0.21 % | 0.76 % | 37.976 / 37.995 |
| 10 | 104.462 | 104.638 | 104.229 | +0.409 [+0.39 %] | +0.233 [+0.22 %] | 0.30 % | 0.70 % | 104.692 / 104.791 |
| 20 | 149.336 | 149.672 | 149.579 | +0.093 [+0.06 %] | −0.243 [−0.16 %] | 0.35 % | 0.48 % | 149.587 / 149.970 |
| 50 | 226.885 | 227.557 | 227.791 | −0.234 [−0.10 %] | −0.906 [−0.40 %] | 0.39 % | 0.28 % | 227.386 / 228.386 |
| 100 | 301.063 | 302.101 | 302.832 | −0.732 [−0.24 %] | −1.769 [−0.58 %] | 0.49 % | 0.21 % | 302.090 / 303.441 |

5 seeds; every sign in both difference columns holds in 5 of 5 seeds. →
notes M5.12.

- **DOS leads up to d = 20** with D2, and up to d = 10 with D1. L3 leads at
  d = 50 and 100 against both layouts. Even (c), without volatilities, beats
  D2 there (−0.108, −0.612).
- **The layout matters far more here** than in the symmetric case. D2 − D1 is
  +0.67 at d = 50 and +1.04 at d = 100, against +0.04-0.06 in the symmetric
  case. D2 matches BCJ's L̂ within about 1.5 SE at every d (at most
  1.55 SE, at d = 50); D1 only at d ≤ 5.
- **Against (b):** D2 leads at d = 50 (+0.477, 5 of 5 seeds), and at d = 100
  there is no clear order (+0.068, 1.2 seed-se).
- **Against BCJ:** L3 lies above BCJ's L̂ at d = 50 and 100 (+0.40, +0.74) and
  below their Û.

### 4.3 How tight are the bounds?

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/relative_gap_dark.svg">
  <img alt="Relative duality gap (U − L)/L in percent against d for every rule, symmetric and asymmetric model, log scale" src="docs/figures/relative_gap_light.svg">
</picture>

*Figure 2. Relative gap (U − L)/L against d, log scale. The gap of the
structured regressions shrinks with d. The DOS gap grows to 0.5-0.9 % (D1)
and 0.5-0.6 % (D2). The best rule stays below 1 % at every d in both models.*

- **What the gap contains.** It is an upper bound on the sub-optimality of
  each rule, plus the inner-simulation bias of 1000 inner paths.
- **Inner bias, symmetric case.** Measured by a fit gap(n) = Δ + c/n on
  common outer paths: 0.027-0.029 at d = 10 and 0.018-0.023 at d = 100 (one
  seed). That is at most 0.08 % of the price.
- **Asymmetric case.** The inner bias is not measured there (section 7).

→ notes M5.6, M5.11.

### 4.4 Cost

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/value_vs_cpu_dark.svg">
  <img alt="Lower bound relative to LSM (c) with one million paths, in percent of the price, against CPU seconds of the fit, for DOS with 300 and 1000 steps and LSM (c) with three path counts, d = 10 and 50" src="docs/figures/value_vs_cpu_light.svg">
</picture>

*Figure 3. Lower bound against CPU time of the fit (symmetric, one thread).
LSM (c) with 5·10⁴ paths (about 1 s) is above DOS with 1000 training steps
(11-32 min) by 0.07 (d = 10) and 0.41 (d = 50).*

- **Training data.** LSM uses 5·10⁵ training paths in total. DOS draws
  (3000 + d)·8192 ≈ 2.5·10⁷ fresh paths for each of the 8 trained dates:
  about 50 times more per date, and about 400 times more in total.
- **CPU times.** They vary with machine load by up to a factor of 2; the
  ordering does not change.

→ notes M5.7.

## 5. Robustness

- **Equal training paths** (block F, DOS on the same 5·10⁵ paths as LSM):
  DOS loses 0.008-0.274 against fresh-path training (d = 2-100). Its
  in-sample value overstates the out-of-sample value by 2.27 at d = 100.
  → notes M5.6, M5.9.
- **DOS layout** (D1 against D2): covered in sections 4.1-4.2. Depth (one or
  two hidden layers): one layer is lower by 0.052 (se 0.017) at d = 10, so it
  does not explain the deviation from BCJ. → notes M4.5, M5.11, M5.12.
- **Basis choice.**
  - The protocol chooses per d from seed 1, which gives (c) (symmetric) and
    L3 (asymmetric).
  - Chosen per seed, the rule would pick (c) instead of L3 in 3 of 5 seeds
    at d = 50, 100 (asymmetric).
  - Effect: at most 0.13, against distances of 0.23-1.77.
  - → notes M5.12.
- **Reproducibility.** Refitted rules reproduce earlier lower bounds and gaps
  bit for bit, on one machine and torch version. → notes M5.11, M5.12.

## 6. Discussion

**Why the regression wins at large d.** At d = 100 the network D1 has 34,721
parameters per date and sees about 50× more training paths per exercise date
than LSM. Yet LSM with basis (c), 12 functions, is 0.43 higher (0.51 %) in the
symmetric model, with the same sign in 5 of 5 seeds. My explanation, which I
have not tested: the continuation value of a max-call depends mostly on the
top order statistics. Basis (c) receives them directly; the network receives
the unsorted vector (x, g) and has to learn a permutation-symmetric function
of d + 1 inputs. More data does not make up for this. Trained on the same
5·10⁵ paths as LSM, DOS falls 0.70 behind (c) at d = 100 (a further 0.27) and
overstates its in-sample value by 2.27. In the asymmetric model the same
pattern appears from d = 50 on, already with (c); the volatility features of
L3 add at most 0.13. My guess is that near the maximum the assets have almost
equal volatilities, so the problem is nearly symmetric again. The measurement
agrees in direction; the mechanism is not tested.

This does not make DOS the worse method. DOS leads at small d in both models
(with D1 up to d = 5 symmetric and d = 10 asymmetric, with D2 up to d = 10 and
d = 20), using no structure beyond the payoff. At large d the comparison is a hand-built basis against a
generic learner. The only generic regression basis, (a), needs 5,151 functions
at d = 100, was run only up to d = 20, and was the worst rule there. I would
use DOS when I cannot write down a small set of features that captures the
problem. In both cases the dual upper bound shows whether the rule is good
enough: the gap of (c) is 0.08 % at d = 100.

**Without clear structure.** These results cover two max-call models with
independent assets (ρ = 0) and N = 9 only. I expect correlation or path
dependence to break the reduction to the top order statistics, so (c) would
lose its advantage unless new features are found; DOS needs no such step. That
D2 helps much more in the asymmetric model (+1.04 vs D1 at d = 100) I do not
understand yet.

## 7. Limitations

- **Scope.** Two max-call models only, with ρ = 0, s₀ = 100 and N = 9. Other
  payoffs are not run; the basket put is implemented but not run.
- **Not run, by decision** (notes M5.13):
  - **D2 in the symmetric case at d = 100**, so the claim there is "(c) beats
    D1". To reach (c), D2 would have to gain about 0.43, seven times its gain
    at d = 50.
  - **The inner bias in the asymmetric case.** It affects only U and the
    gaps; all "A beats B" statements rest on paired lower bounds.
- **Symmetric D2 at d = 2, 5** was not run. D1 already leads there, so the
  statement "DOS leads" does not depend on it.
- **Statistics.** 5 seeds per point; 3 for symmetric D2; one seed for the
  inner bias at d = 100.
- **DOS not tuned.** No learning-rate or width search was done; only two
  batch-norm layouts were compared.
- **Upper bounds.** They use 1000 inner paths, against BCJ's 16,384.
- **Hardware.** CPU only, one thread per run (Apple M4, 16 GB). Times are not
  comparable with BCJ's GPU times.

## 8. What went wrong

- The reference value was the wrong contract. An earlier prototype called
  Longstaff–Schwartz's 4.478 the American price. A CRR tree gives 4.4867
  (American) and 4.4778 (50 exercise dates), and 18 of the 20 FD values in LS
  Table 1 match the 50-date contract.
- My main hypothesis H1 was refuted. I expected |DOS − (c)| < 0.1 % at d = 50
  and 100 and measured 0.54 % and 0.51 %. I also expected DOS to stay above
  (b) at every d; it falls below from d = 50 on.
- The depth test refuted the depth explanation. I thought one hidden layer
  would close D1's shortfall to BCJ at d = 10 (0.024 below their interval).
  The decision rule was written before the run; the result was the opposite:
  −0.052, lower in 4 of 4 seeds.
- I extrapolated the inner bias wrongly. I assumed it was about 25 % of the
  duality gap at every d and wrote ≈ 0.1 for DOS at d ≥ 50 into the notes.
  Measured at d = 100: 0.023, i.e. 4 % of the gap.
- A decision rule whose premise failed. "Run D2 at d = 50, 100 only if L3 − D1
  < 0.2" assumed D2 − D1 ≤ 0.06, as in the symmetric model. In the asymmetric
  model it was +0.34 at d = 20. I changed the rule before the run and wrote
  down a new prediction.
- An ambiguous rule. "Smaller basis if within 2 SE" did not say which SE. I
  only noticed this after the evaluation results were visible, so I fixed it
  on the paired SE before d ≥ 20.
- Silent errors in the time grid. `_check_grid` accepted unsorted or duplicate
  time grids and discounted them wrong without any error. Fixed before the M5 runs;
  `test_rule_edge_indices_and_grid_validation` in `tests/test_lsm.py` fails without
  the check.
- Operations. The Mac went to sleep with the lid closed despite `caffeinate
  -i`, and the first retry handler deadlocked because a killed worker kept its
  semaphore slot.

## 9. Reproduction

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev,dos,plots]" -c requirements-lock.txt   # versions of the runs
python -m pytest            # 155 tests, about 30 s; python -m pytest -m slow for 13 more
python tools/make_figures.py   # figures from results/*.jsonl
```

The lock file was written on macOS arm64 with Python 3.13.9; on Linux pip adds
the CUDA build of torch (about 3 GB), CI uses the CPU index
`https://download.pytorch.org/whl/cpu` instead.

The experiments are run with `tools/m5_runs.py`. `M5_SMOKE=<dir>` runs every
block with tiny sizes (about a minute):

```bash
mkdir -p /tmp/smoke && M5_SMOKE=/tmp/smoke python tools/m5_runs.py run --blocks R P F W L3 B N A A2 \
  --dims 2 10 --seeds 2 --jobs 2 --heavy 1 --out /tmp/smoke/smoke.jsonl
```

Per-path gaps of the inner-bias runs (blocks P at d = 10 and B) are written
to `m5_inner/` next to the `--out` file.

Each block writes one JSON row per task, and the
result files are in `results/`. Times are on one
Apple M4 laptop with 4-8 tasks in parallel; they vary with the load by up to
a factor of 2.

| Block | What | Result file | Wall time per task (one d, one seed) |
|-------|------|-------------|--------------------------|
| P | paper protocol, symmetric, d = 2-100 | `m5.jsonl` | 10-88 min |
| F | DOS on the fixed LSM training set | `m5.jsonl` | 5-17 min |
| W | value against CPU time, d = 10, 50 | `m5_w.jsonl` | 17-51 min |
| B, N | inner bias (d = 100), `batch_norm_io` (d = 10, 20, 50) | `m5_followup.jsonl` | 2.5 h in all; d = 10: 23 min |
| A | asymmetric, d = 2-100 | `m5_asym.jsonl` | 8-69 min |
| A2 | D2 at d = 50, 100, asymmetric | `m5_asym_d2.jsonl` | 35-63 min (6.6 h in all) |

Example (block A). Tasks already in `--out` are skipped, so write to a new file:

```bash
mkdir -p results/rerun
python tools/m5_runs.py run --blocks A --dims 2 5 10 20 50 --seeds 5 --jobs 4 --heavy 1 --out results/rerun/m5_asym.jsonl
```

- **Compute.** All result files together took about 77 task-hours (Apple M4,
  16 GB). d = 100 needs about 12 GB per process: run it with `--jobs 1`.
  `--heavy 1` lets one task at a time hold its memory-heavy phase.
- **Linux.** Install the CPU build of PyTorch first, as the CI does:
  `pip install torch --index-url https://download.pytorch.org/whl/cpu`.
- **Versions.** The numerical packages of the runs (numpy 2.5.5, scipy 1.18.1,
  torch 2.15.0) are those in `requirements-lock.txt`. The file was frozen
  later, so packages the runs do not use (e.g. fonttools) can be newer.
- **Code version.** Except block N at d = 10, the result files were written
  between 24 and 27 November by earlier versions of this code (frozen copies). The code was refactored
  on 8 December (notes M5.0), and the batch-1 rows lack some fields
  (`results/README.md`).
  A rerun of block P (d = 2, seed 1) with the published code on Linux x86_64
  reproduced every LSM value bit for bit; DOS differed by 0.0002 in L, as
  expected on another platform and torch build. Block N at d = 10 was run
  with the published code and the lock versions on the M4; its D1 refit
  reproduces block P bit for bit in all three seeds.
- **Long runs.** Start them from a frozen copy:
  `mkdir -p .run/<commit> && git archive HEAD src tools | tar -x -C .run/<commit>`,
  then `PYTHONPATH=.run/<commit>/src python .run/<commit>/tools/m5_runs.py run …`.
  Workers re-import that copy of the script.
- **Other result files.** The commands for `m5_probe.jsonl` and blocks R and
  L3 are in the docstring of `tools/m5_runs.py`; `dos_depth.jsonl` comes from
  `tools/dos_depth_runs.py`. Field names: `results/README.md`.
- **Random numbers.** They come from fixed streams. Results are reproducible
  bit for bit on one machine and torch version.

→ notes M5.0-M5.14, [`docs/interface.md`](docs/interface.md) (interface and
stream convention).


## 10. About this repository

I developed the project locally and published it on 15 December 2026 as a
few commits grouped by topic. On 18 and 19 December I cleaned the git history
(references to my development repository removed) and moved the project to a
new repository.

I wrote the library (`src/bermudan/`), the tests and the experiment scripts
myself and ran all experiments. The figure script `tools/make_figures.py` was
written with an AI assistant; `tests/test_make_figures.py` checks its figure
data against the result files. I used AI assistants to review the code and the
text. All results in
sections 4-6 come from the files in `results/`.

## 11. References

- Andersen, L., Broadie, M. (2004). Primal-dual simulation algorithm for
  pricing multidimensional American options. *Management Science* 50(9),
  1222-1234.
- Becker, S., Cheridito, P., Jentzen, A. (2019). Deep optimal stopping.
  *Journal of Machine Learning Research* 20, 1-25.
- Glasserman, P. (2004). *Monte Carlo Methods in Financial Engineering*.
  Springer, ch. 8.
- Longstaff, F. A., Schwartz, E. S. (2001). Valuing American options by
  simulation: a simple least-squares approach. *Review of Financial Studies*
  14(1), 113-147.
- Gjyliqi, F. (2026). *Multi Exercisable Option*. Bachelor thesis,
  Universität Münster.

Cited for background only; these were not checked against the original
here, and their bibliographic details are not verified:

- Haugh, M. B., Kogan, L. (2004). Pricing American options: a duality
  approach. *Operations Research* 52(2).
- Rogers, L. C. G. (2002). Monte Carlo valuation of American options.
  *Mathematical Finance* 12(3).
- Stulz, R. M. (1982). Options on the minimum or the maximum of two risky
  assets. *Journal of Financial Economics* 10.
