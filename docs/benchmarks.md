# Benchmarks — literature values checked against the original tables

Milestone M0. Every number below was read from the PDF of its source on
2026-11-14 (the PDFs are not part of the repository). The entries that were
marked `UNVERIFIED` were re-checked against the PDFs on 2026-11-23; the results are in
section 4. Page numbers are the **printed** page numbers of the source; the
PDF page index is given in brackets where it differs.

Verification levels used in this file:

- `VERIFIED-IMG` — read from the text layer **and** compared against a rendered
  image of the page (needed where the text layer drops decimal points or is OCR).
- `VERIFIED-TXT` — read from the text layer of a born-digital PDF.
- `SECONDARY` — value quoted by one of our papers from a paper that is **not**
  in `docs/papers/`. Treat as `UNVERIFIED` against its own original.
- `DERIVED` — computed here from reported numbers, not reported by the source.
- `UNVERIFIED` — the sources in `docs/papers/` do not settle the point.

## 0. Sources

| Key  | Reference | File |
|------|-----------|------|
| BCJ  | Becker, Cheridito, Jentzen (2019), *Deep Optimal Stopping*, JMLR 20, 1–25 | `18-232.pdf` |
| AB   | Andersen, Broadie (2004), *Primal-Dual Simulation Algorithm for Pricing Multidimensional American Options*, Management Science 50(9), 1222–1234 | `primal_dual_ms_2004.pdf` |
| LS   | Longstaff, Schwartz (2001), *Valuing American Options by Simulation: A Simple Least-Squares Approach*, Review of Financial Studies 14(1), 113–147 | `LongstaffSchwartz...pdf` |
| G    | Glasserman (2004), *Monte Carlo Methods in Financial Engineering*, Springer, ch. 8 (file contains ch. 8 only; PDF page k = printed page 420 + k) | `Monte_Carlo_Methods...pdf` |
| BC   | Broadie, Cao (2008), Quantitative Finance 8(8), 845–861 | **not in folder** — only quoted via BCJ |
| TH   | Gjyliqi (2026), *Multi Exercisable Option*, Bachelor thesis, Universität Münster | `Bachelorarbeit___Multi_Exercisable_Optionen Kopie.pdf` |

## 1. Symmetric Bermudan max-call

Common parameters in all three sources: K = 100, r = 5 %, delta = 10 %,
sigma = 20 %, rho = 0, T = 3, identical initial values S_0^i = s_0.
Payoff (max_i S^i_t − K)^+, discounted at r.

### 1.1 Exercise grid per source

| Source | Grid as stated | t = 0 an exercise date? | Where |
|--------|----------------|-------------------------|-------|
| G   | "nine equally spaced dates t_i = i/3, i = 1, ..., 9" | **no** | Example 8.6.1, p. 462 |
| AB  | "t_i = iT/d, i = 0, 1, ..., d, with d = 9" | **yes** (10 dates) | Table 2 notes, p. 1230 |
| BCJ | "t_n = nT/N, n = 0, 1, ..., N", "N + 1 equidistant exercise dates", N = 9 | **yes** (10 dates) | Sec. 4.1, p. 14; Table 1 caption, p. 16 |

The two conventions give the same price here: immediate exercise pays
(s_0 − 100)^+ = 0, 0, 10 for s_0 = 90, 100, 110, far below the option value.
BCJ state this explicitly (footnote 17, p. 14: "in none of the examples in
this paper it is optimal to stop at time 0"). Our implementation uses
`times = [0, 1/3, ..., 3]` and follows AB and BCJ: t = 0 is an exercise date.
Stopping rules decide at indices 1..9; the decision at index 0 is a constant
(BCJ, Remark 6, p. 9) that is fixed when the rule is fitted, from training
data (`should_stop(0, s0)`); `evaluate.lower_bound` and `dual.dual_estimate`
(n = 0 term of the dual maximum, M_0 = 0) use that decision.

### 1.2 Reference values d = 2, 3 (lattice)

Binomial values, multidimensional BEG routine of Boyle, Evnine, Gibbs (1989).
Source: AB Table 2, p. 1230 [PDF p. 9], column "Binomial". `VERIFIED-IMG`.
AB notes: d = 2 from 1,350 time steps, "approximate error of 0.003";
d = 3 from 270 time steps, "approximate error of 0.015".

| d | s_0 = 90 | s_0 = 100 | s_0 = 110 | lattice error (AB) |
|---|----------|-----------|-----------|--------------------|
| 2 | 8.075    | 13.902    | 21.345    | 0.003              |
| 3 | 11.29    | 18.69     | 27.58     | 0.015              |

The same values are repeated in BCJ Table 1, p. 16, column "Literature".
`VERIFIED-TXT`.

Glasserman gives the d = 2 lattice values to two decimals: 13.90, 21.34, 8.08
for S(0) = 100, 110, 90 (p. 475 [PDF p. 55]; captions of Tables 8.1–8.3,
pp. 463, 476). `VERIFIED-TXT`.
Note 1: p. 462 lists them as "13.90, 8.08, and 21.34 for S_i(0) = 100, 110,
and 90, respectively" — the order there is a typo in the book; p. 475 and the
table captions have the consistent assignment.
Note 2: Glasserman's 21.34 and AB's 21.345 differ in the last digit by
rounding/lattice resolution; both are within the stated lattice error 0.003.

### 1.3 Andersen–Broadie (2004), Table 2, p. 1230 [PDF p. 9] — `VERIFIED-IMG`

Standard errors in parentheses. 95 % CI as defined in AB eq. (16):
[L − 1.96 se_L, U + 1.96 se_U].

| d | s_0 | Lower bound     | Upper bound     | 95 % CI            |
|---|-----|-----------------|-----------------|--------------------|
| 2 | 90  | 8.065 (0.006)   | 8.069 (0.007)   | [8.053, 8.082]     |
| 2 | 100 | 13.907 (0.008)  | 13.915 (0.010)  | [13.892, 13.934]   |
| 2 | 110 | 21.333 (0.009)  | 21.340 (0.010)  | [21.316, 21.359]   |
| 3 | 90  | 11.279 (0.007)  | 11.290 (0.009)  | [11.265, 11.308]   |
| 3 | 100 | 18.678 (0.009)  | 18.703 (0.013)  | [18.661, 18.728]   |
| 3 | 110 | 27.531 (0.010)  | 27.627 (0.019)  | [27.512, 27.663]   |
| 5 | 90  | 16.618 (0.008)  | 16.634 (0.010)  | [16.602, 16.655]   |
| 5 | 100 | 26.128 (0.010)  | 26.253 (0.020)  | [26.109, 26.292]   |
| 5 | 110 | 36.725 (0.011)  | 36.798 (0.017)  | [36.704, 36.832]   |

Simulation set-up (Table 2 notes):

- N_0 = 200,000 paths for the regression (exercise policy).
- N = 2,000,000 **independent** paths for the lower bound (out-of-sample).
- Upper bound: N_1 = 1,500 outer paths, N_2 = N_3 = 10,000 inner paths.
- Basis: 12 regressors + constant built from the largest two assets,
  including the European max-call on the largest two assets and its square
  and cube (text, p. 1230).
- No variance reduction (p. 1231 [PDF p. 10]).

### 1.4 Becker–Cheridito–Jentzen (2019), Table 1, p. 16 — `VERIFIED-TXT`

L̂ = lower estimate, Û = upper estimate, point estimate = (L̂ + Û)/2,
95 % CI = [L̂ − 1.96 σ̂_L/√K_L, Û + 1.96 σ̂_U/√K_U] (eq. (19), p. 13).
Timing columns t_L, t_U omitted.

| d   | s_0 | L̂       | Û       | Point est. | 95 % CI              | Literature column        |
|-----|-----|---------|---------|------------|----------------------|--------------------------|
| 2   | 90  | 8.072   | 8.075   | 8.074      | [8.060, 8.081]       | 8.075                    |
| 2   | 100 | 13.895  | 13.903  | 13.899     | [13.880, 13.910]     | 13.902                   |
| 2   | 110 | 21.353  | 21.346  | 21.349     | [21.336, 21.354]     | 21.345                   |
| 3   | 90  | 11.290  | 11.283  | 11.287     | [11.276, 11.290]     | 11.29                    |
| 3   | 100 | 18.690  | 18.691  | 18.690     | [18.673, 18.699]     | 18.69                    |
| 3   | 110 | 27.564  | 27.581  | 27.573     | [27.545, 27.591]     | 27.58                    |
| 5   | 90  | 16.648  | 16.640  | 16.644     | [16.633, 16.648]     | [16.620, 16.653] (BC)    |
| 5   | 100 | 26.156  | 26.162  | 26.159     | [26.138, 26.174]     | [26.115, 26.164] (BC)    |
| 5   | 110 | 36.766  | 36.777  | 36.772     | [36.745, 36.789]     | [36.710, 36.798] (BC)    |
| 10  | 90  | 26.208  | 26.272  | 26.240     | [26.189, 26.289]     | —                        |
| 10  | 100 | 38.321  | 38.353  | 38.337     | [38.300, 38.367]     | —                        |
| 10  | 110 | 50.857  | 50.914  | 50.886     | [50.834, 50.937]     | —                        |
| 20  | 90  | 37.701  | 37.903  | 37.802     | [37.681, 37.942]     | —                        |
| 20  | 100 | 51.571  | 51.765  | 51.668     | [51.549, 51.803]     | —                        |
| 20  | 110 | 65.494  | 65.762  | 65.628     | [65.470, 65.812]     | —                        |
| 30  | 90  | 44.797  | 45.110  | 44.953     | [44.777, 45.161]     | —                        |
| 30  | 100 | 59.498  | 59.820  | 59.659     | [59.476, 59.872]     | —                        |
| 30  | 110 | 74.221  | 74.515  | 74.368     | [74.196, 74.566]     | —                        |
| 50  | 90  | 53.903  | 54.211  | 54.057     | [53.883, 54.266]     | —                        |
| 50  | 100 | 69.582  | 69.889  | 69.736     | [69.560, 69.945]     | —                        |
| 50  | 110 | 85.229  | 85.697  | 85.463     | [85.204, 85.763]     | —                        |
| 100 | 90  | 66.342  | 66.771  | 66.556     | [66.321, 66.842]     | —                        |
| 100 | 100 | 83.380  | 83.787  | 83.584     | [83.357, 83.862]     | —                        |
| 100 | 110 | 100.420 | 100.906 | 100.663    | [100.394, 100.989]   | —                        |
| 200 | 90  | 78.993  | 79.355  | 79.174     | [78.971, 79.416]     | —                        |
| 200 | 100 | 97.405  | 97.819  | 97.612     | [97.381, 97.889]     | —                        |
| 200 | 110 | 115.800 | 116.377 | 116.088    | [115.774, 116.472]   | —                        |
| 500 | 90  | 95.956  | 96.337  | 96.147     | [95.934, 96.407]     | —                        |
| 500 | 100 | 116.235 | 116.616 | 116.425    | [116.210, 116.685]   | —                        |
| 500 | 110 | 136.547 | 136.983 | 136.765    | [136.521, 137.064]   | —                        |

The (BC) intervals are Broadie–Cao (2008) 95 % CIs as quoted in BCJ Table 1.
`SECONDARY` — the BC paper is not in `docs/papers/`.

Simulation set-up (Sec. 4.1, p. 14):

- Training: 3,000 + d steps, batch of 8,192 freshly simulated paths per step.
- Lower bound: K_L = 4,096,000 independent paths.
- Upper bound: K_U = 1,024 outer paths, J = 16,384 inner paths.
- Single precision (float32) throughout (footnote 14, p. 13).
- Standard errors are **not** reported. `DERIVED`: se_L ≈ (L̂ − CI_low)/1.96
  and se_U ≈ (CI_high − Û)/1.96, e.g. d = 5, s_0 = 100: se_L ≈ 0.009,
  se_U ≈ 0.006; d = 100, s_0 = 100: se_L ≈ 0.012, se_U ≈ 0.038. These are
  accurate to about ±0.0005 because of the three-decimal rounding.

Observations that matter for our acceptance tests:

- BCJ has L̂ > Û in three rows (d = 2, s_0 = 110; d = 3, s_0 = 90; d = 5,
  s_0 = 90). This is Monte Carlo noise: L̂ and Û are computed on independent
  samples. A test "lower <= upper in every seed" is only guaranteed if the
  dual gap is evaluated pathwise as U = L + Delta on the same outer paths
  (AB construction); with independent samples it must be a 3-SE test.
- For d >= 20 the BCJ gap Û − L̂ (0.2–0.5) is much larger than both standard
  errors, i.e. it is a genuine duality gap from the sub-optimal rule, not noise.
  The true value is only known to lie in the CI; the point estimate
  (L̂ + Û)/2 is a convention, not an unbiased estimate.

### 1.5 DOS architecture as stated in BCJ (for M4)

- Network form: F^θ = ψ ∘ a_I ∘ φ_{q_{I−1}} ∘ a_{I−1} ∘ ... ∘ φ_{q_1} ∘ a_1
  (Sec. 2.2, p. 5), hard decision f^θ in eq. (8), p. 6: affine → ReLU → ... →
  affine → logistic.
- "I = 2 and q_1 = q_2 = d + 40" (Sec. 4.1, p. 14).
  **Ambiguity in the paper:** by the definition on p. 5, depth I has I − 1
  hidden layers with widths q_1, ..., q_{I−1}, so I = 2 would mean *one*
  hidden layer, yet two widths q_1 = q_2 are given. The same wording appears
  three times (p. 14; Sec. 4.2, p. 18; Sec. 4.3, p. 19: "depth I = 2, d = 100
  and q_1 = q_2 = 140"), and footnote 3 (p. 8) only says that I and the q_i
  can be tuned. Reading "two hidden layers of width d + 40" is the natural one
  but is an interpretation. `UNVERIFIED` which one the authors' code used
  (re-checked 2026-11-23, section 4).
- Input is (X_n, g(n, X_n)) in R^{d+1}, i.e. the discounted payoff is appended
  as a feature (p. 14).
- No network at n = 0 (deterministic start; constant decision f_0) and
  f_{θ_N} ≡ 1 (p. 14).
- "Xavier initialization, batch normalization and Adam updating" (Sec. 2.3,
  p. 9). Learning rate and Adam hyper-parameters are **not** stated in the
  paper.

### 1.6 Asymmetric max-call — Becker–Cheridito–Jentzen (2019), Table 2, p. 17 — `VERIFIED-TXT`

Model (20) of the paper (multi-asset Black–Scholes, p. 13–14) with the same
payoff, exercise grid and simulation set-up as Table 1 (section 1.4): payoff
(max_i S^i_t − K)^+, t_n = nT/N, n = 0, ..., N (t = 0 is an exercise date),
K_L = 4,096,000 paths for L̂, K_U = 1,024 outer paths with J = 16,384 inner
paths for Û.

Parameters (Table 2 caption, p. 17): r = 5 %, δ = 10 %, ρ = 0, K = 100, T = 3,
N = 9. Identical initial values s_0^i = s_0 and dividend yields δ_i = δ;
ρ_ij = ρ for i ≠ j. The volatilities differ. The passage that fixes them
(Sec. 4.1, "Asymmetric case", p. 15):

> "As a second example, we studied model (20) with s_0^i = s_0, δ_i = δ for
> all i = 1, 2, ..., d, and ρ_ij = ρ for all i ≠ j, but different volatilities
> σ_1 < σ_2 < ··· < σ_d. For d ≤ 5, we chose the specification
> σ_i = 0.08 + 0.32 × (i − 1)/(d − 1), i = 1, 2, ..., d. For d > 5, we set
> σ_i = 0.1 + i/(2d), i = 1, 2, ..., d. The results are given in Table 2."

So:

| d | σ_1, ..., σ_d |
|---|---------------|
| 2 | 0.08, 0.40 |
| 3 | 0.08, 0.24, 0.40 |
| 5 | 0.08, 0.16, 0.24, 0.32, 0.40 |
| 10 | 0.15, 0.20, 0.25, ..., 0.60 (step 0.05) |
| d > 5 in general | 0.1 + i/(2d): from 0.1 + 1/(2d) up to 0.6 |

Note the jump between the two formulas: for d ≤ 5 the largest volatility is
0.40, for d > 5 it is 0.60 for every d. The values for d = 10 (about 105 at
s_0 = 100) are therefore not comparable with those for d = 5 (about 38).

| d | s_0 | L̂ | t_L (s) | Û | t_U (s) | Point est. | 95 % CI | Broadie–Cao 95 % CI (`SECONDARY`) |
|---|-----|----|---------|----|---------|------------|---------|------------|
| 2 | 90 | 14.325 | 26.8 | 14.352 | 25.4 | 14.339 | [14.299, 14.367] | — |
| 2 | 100 | 19.802 | 27.0 | 19.813 | 25.5 | 19.808 | [19.772, 19.829] | — |
| 2 | 110 | 27.170 | 26.5 | 27.147 | 25.4 | 27.158 | [27.138, 27.163] | — |
| 3 | 90 | 19.093 | 26.8 | 19.089 | 26.5 | 19.091 | [19.065, 19.104] | — |
| 3 | 100 | 26.680 | 27.5 | 26.684 | 26.4 | 26.682 | [26.648, 26.701] | — |
| 3 | 110 | 35.842 | 26.5 | 35.817 | 26.5 | 35.829 | [35.806, 35.835] | — |
| 5 | 90 | 27.662 | 28.0 | 27.662 | 28.6 | 27.662 | [27.630, 27.680] | [27.468, 27.686] |
| 5 | 100 | 37.976 | 27.5 | 37.995 | 28.6 | 37.985 | [37.940, 38.014] | [37.730, 38.020] |
| 5 | 110 | 49.485 | 28.2 | 49.513 | 28.5 | 49.499 | [49.445, 49.533] | [49.155, 49.531] |
| 10 | 90 | 85.937 | 31.8 | 86.037 | 34.4 | 85.987 | [85.857, 86.087] | — |
| 10 | 100 | 104.692 | 30.9 | 104.791 | 34.2 | 104.741 | [104.603, 104.864] | — |
| 10 | 110 | 123.668 | 31.0 | 123.823 | 34.4 | 123.745 | [123.570, 123.904] | — |
| 20 | 90 | 125.916 | 38.4 | 126.275 | 45.6 | 126.095 | [125.819, 126.383] | — |
| 20 | 100 | 149.587 | 38.2 | 149.970 | 45.2 | 149.779 | [149.480, 150.053] | — |
| 20 | 110 | 173.262 | 38.4 | 173.809 | 45.3 | 173.536 | [173.144, 173.937] | — |
| 30 | 90 | 154.486 | 46.5 | 154.913 | 57.5 | 154.699 | [154.378, 155.039] | — |
| 30 | 100 | 181.275 | 46.4 | 181.898 | 57.5 | 181.586 | [181.155, 182.033] | — |
| 30 | 110 | 208.223 | 46.4 | 208.891 | 57.4 | 208.557 | [208.091, 209.086] | — |
| 50 | 90 | 195.918 | 60.7 | 196.724 | 81.1 | 196.321 | [195.793, 196.963] | — |
| 50 | 100 | 227.386 | 60.7 | 228.386 | 81.0 | 227.886 | [227.247, 228.605] | — |
| 50 | 110 | 258.813 | 60.7 | 259.830 | 81.1 | 259.321 | [258.661, 260.092] | — |
| 100 | 90 | 263.193 | 98.5 | 264.164 | 151.2 | 263.679 | [263.043, 264.425] | — |
| 100 | 100 | 302.090 | 98.2 | 303.441 | 151.2 | 302.765 | [301.924, 303.843] | — |
| 100 | 110 | 340.763 | 97.8 | 342.387 | 151.1 | 341.575 | [340.580, 342.781] | — |
| 200 | 90 | 344.575 | 175.4 | 345.717 | 281.0 | 345.146 | [344.397, 346.134] | — |
| 200 | 100 | 392.193 | 175.1 | 393.723 | 280.7 | 392.958 | [391.996, 394.052] | — |
| 200 | 110 | 440.037 | 175.1 | 441.594 | 280.8 | 440.815 | [439.819, 441.990] | — |
| 500 | 90 | 476.293 | 504.5 | 477.911 | 760.7 | 477.102 | [476.069, 478.481] | — |
| 500 | 100 | 538.748 | 504.6 | 540.407 | 761.6 | 539.577 | [538.499, 540.817] | — |
| 500 | 110 | 601.261 | 504.9 | 603.243 | 760.8 | 602.252 | [600.988, 603.707] | — |

- Point est. = (L̂ + Û)/2; checked for all 30 rows (agreement to the rounding
  of the last digit).
- 95 % CI = [L̂ − 1.96 σ̂_L/√K_L, Û + 1.96 σ̂_U/√K_U], eq. (19) of the paper. The
  standard errors themselves are **not** tabulated.
- In three rows L̂ > Û (d = 2, s_0 = 110; d = 3, s_0 = 90 and 110): the two are
  independent estimates, see the same remark in section 1.4.
- The last column is quoted by BCJ from Broadie and Cao (2008), which is not
  in `docs/papers/`: `SECONDARY`. BCJ give it for d = 5 only.
- t_L, t_U: seconds on the authors' GPU (footnote 14, p. 13); not comparable
  with our CPU timings.
- For d = 2, 3 there is **no** lattice value in this table; the only reference
  is BCJ's own interval. A deviation "in standard errors from BCJ Table 2" can
  only use our standard errors, since theirs are not reported.

## 2. American put, d = 1 — Longstaff–Schwartz (2001), Table 1, p. 127 [PDF p. 15] — `VERIFIED-IMG`

K = 40, r = 6 %, no dividends. "Exercisable 50 times per year" (p. 126),
up to and including T. Whether t = 0 counts as an exercise date is **not
stated** in the paper; reading the 50 dates as t = 1/50, ..., 1 is our
interpretation. It does not matter for Table 1: wherever the put is in the
money at t = 0 the intrinsic value is below the tabulated value (S = 36:
4 < 4.478), so the code's convention (t = 0 admissible) gives the same price.

| S  | sigma | T | FD American | BS European | LSM simulated (s.e.) |
|----|-------|---|-------------|-------------|----------------------|
| 36 | 0.20  | 1 | 4.478       | 3.844       | 4.472 (0.010)        |
| 36 | 0.20  | 2 | 4.840       | 3.763       | 4.821 (0.012)        |
| 36 | 0.40  | 1 | 7.101       | 6.711       | 7.091 (0.020)        |
| 36 | 0.40  | 2 | 8.508       | 7.700       | 8.488 (0.024)        |
| 38 | 0.20  | 1 | 3.250       | 2.852       | 3.244 (0.009)        |
| 38 | 0.20  | 2 | 3.745       | 2.991       | 3.735 (0.011)        |
| 38 | 0.40  | 1 | 6.148       | 5.834       | 6.139 (0.019)        |
| 38 | 0.40  | 2 | 7.670       | 6.979       | 7.669 (0.022)        |
| 40 | 0.20  | 1 | 2.314       | 2.066       | 2.313 (0.009)        |
| 40 | 0.20  | 2 | 2.885       | 2.356       | 2.879 (0.010)        |
| 40 | 0.40  | 1 | 5.312       | 5.060       | 5.308 (0.018)        |
| 40 | 0.40  | 2 | 6.920       | 6.326       | 6.921 (0.022)        |
| 42 | 0.20  | 1 | 1.617       | 1.465       | 1.617 (0.007)        |
| 42 | 0.20  | 2 | 2.212       | 1.841       | 2.206 (0.010)        |
| 42 | 0.40  | 1 | 4.582       | 4.379       | 4.588 (0.017)        |
| 42 | 0.40  | 2 | 6.248       | 5.736       | 6.243 (0.021)        |
| 44 | 0.20  | 1 | 1.110       | 1.017       | 1.118 (0.007)        |
| 44 | 0.20  | 2 | 1.690       | 1.429       | 1.675 (0.009)        |
| 44 | 0.40  | 1 | 3.948       | 3.783       | 3.957 (0.017)        |
| 44 | 0.40  | 2 | 5.647       | 5.202       | 5.622 (0.021)        |

Set-up:

- FD column: implicit finite differences, 40,000 time steps per year, 1,000
  stock-price steps (p. 126). The text does not say whether the FD scheme
  allows exercise at every time step or only at the 50 dates per year; the
  caption of Table 1 says the compared option "is exercisable 50 times per
  year". Our binomial check (section 4) shows that the FD values are those of
  the **50-date** contract, not of continuous exercise.
- LSM column: 100,000 paths (50,000 + 50,000 antithetic), 50 exercise points
  per year, basis = constant + first three (weighted) Laguerre polynomials,
  regression on in-the-money paths, **in-sample** valuation (same paths for
  regression and pricing).
- The European column is a free closed-form check for `bs_put`:
  S = 36, sigma = 0.2, T = 1 → 3.844.

Consequences for the test "American put within ±0.02 of the literature value":

- 4.478 is the value of the 50-date contract itself (section 4), not of the
  American put (continuous exercise: 4.4867, `DERIVED`). Two independent own
  computations agree: backward induction by quadrature for exactly the 50-date
  contract, Richardson-extrapolated (`tests/reference_values.py`, comes with
  M2): 4.4778; CRR binomial tree with exercise restricted to the 50 dates:
  4.4778. An out-of-sample LSM estimate is low-biased against this value.
  These are our computations, not literature values.
- LS's own estimate is 4.472 with s.e. 0.010, so ±0.02 around 4.478 is a
  2-SE band at LS's path count; the test must use enough paths that 3 SE of
  our estimate is clearly below 0.02.

## 3. What is *not* covered by the papers in the folder

- d = 5 intervals of Broadie–Cao (2008): only via BCJ (`SECONDARY`).
- No reference value for a basket put in any of the five PDFs.
- The numerical examples of the bachelor thesis (two exercise dates) are used
  in `tests/test_closed_form.py`: Beispiel 1 (S_0 = K = 100, sigma = 0.20,
  r = 0.05, T_1 = 0.5, T_2 = 0.75): S* = 91.60, price 5.2777; Beispiel 3
  (S_0 = 100, K = 105, sigma = 0.15, r = 0.02, T_1 = 0.25, T_2 = 0.5):
  S* = 96.26, price 6.6707. TH, Sec. 6.2, validation table, p. 35 (printed
  page = PDF page). `VERIFIED-IMG`. These "exact" prices are the thesis's own
  numerical evaluation of its formula (6.30), with S* found by bisection on
  (0, K); they agree with the thesis's CRR values to 0.0002 at N = 10,000. The
  formula has no exercise at t = 0; see `docs/notes.md` (M1).

## 4. Re-check of the `UNVERIFIED` entries (2026-11-23)

Only the entries marked `UNVERIFIED` were re-checked; all
other values are taken over as they were verified on 2026-11-14.

| Entry | Source checked | Result |
|-------|----------------|--------|
| DOS depth: one or two hidden layers for "I = 2, q_1 = q_2 = d + 40" (1.5) | BCJ pp. 5, 6, 8 (fn. 3), 14, 18, 19 | **still `UNVERIFIED`.** The contradiction is in the paper itself, in all three places; nothing in the paper resolves it. Only the authors' code could. |
| LS FD value 4.478: continuous or 50-date exercise (2) | LS pp. 126–127; own binomial check | **resolved, `DERIVED`: 50-date contract.** See below. |
| Printed page of the thesis examples (3) | TH, PDF p. 35 | **`VERIFIED-IMG`:** printed page 35 = PDF page 35; all four values as stated. |
| Broadie–Cao intervals (`SECONDARY`, 1.4, 1.6) | — | not checkable: BC is not in `docs/papers/`. Remains `SECONDARY`. |

**Binomial check of LS Table 1.** CRR tree with 20,000 steps per year
(K = 40, r = 0.06), once with exercise at every step ("American") and once
only at the 50 dates per year ("B50"); 40,000 steps change the results by less
than 1e-4 in the first row. Of the 20 FD values, 18 are closer to B50 and 2 to
the American value; all ten rows with T = 1 lie within 0.0006 of B50 and about
0.003 or more away from the American value.

| S | sigma | T | LS FD | American | B50 |
|---|-------|---|-------|----------|-----|
| 36 | 0.20 | 1 | 4.478 | 4.4867 | 4.4778 |
| 36 | 0.20 | 2 | 4.840 | 4.8483 | 4.8402 |
| 36 | 0.40 | 1 | 7.101 | 7.1090 | 7.1013 |
| 36 | 0.40 | 2 | 8.508 | 8.5142 | 8.5068 |
| 38 | 0.20 | 1 | 3.250 | 3.2572 | 3.2501 |
| 38 | 0.20 | 2 | 3.745 | 3.7514 | 3.7448 |
| 38 | 0.40 | 1 | 6.148 | 6.1546 | 6.1476 |
| 38 | 0.40 | 2 | 7.670 | 7.6749 | 7.6680 |
| 40 | 0.20 | 1 | 2.314 | 2.3196 | 2.3141 |
| 40 | 0.20 | 2 | 2.885 | 2.8899 | 2.8846 |
| 40 | 0.40 | 1 | 5.312 | 5.3183 | 5.3119 |
| 40 | 0.40 | 2 | 6.920 | 6.9234 | 6.9171 |
| 42 | 0.20 | 1 | 1.617 | 1.6212 | 1.6170 |
| 42 | 0.20 | 2 | 2.212 | 2.2167 | 2.2124 |
| 42 | 0.40 | 1 | 4.582 | 4.5882 | 4.5825 |
| 42 | 0.40 | 2 | 6.248 | 6.2503 | 6.2443 |
| 44 | 0.20 | 1 | 1.110 | 1.1130 | 1.1099 |
| 44 | 0.20 | 2 | 1.690 | 1.6933 | 1.6898 |
| 44 | 0.40 | 1 | 3.948 | 3.9528 | 3.9477 |
| 44 | 0.40 | 2 | 5.647 | 5.6467 | 5.6413 |

The two exceptions (42 / 0.40 / 2 and 44 / 0.40 / 2) are the longest-dated,
high-volatility rows, where the deviations from B50 grow (0.001–0.006); this
is consistent with discretisation error of the FD grid (1,000 price steps), but
that explanation is our interpretation. For the reference value used in the
tests (36 / 0.20 / 1) the answer is unambiguous: 4.478 is the 50-date value.
