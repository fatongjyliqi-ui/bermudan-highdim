# Design notes and derivations

One section per milestone: design choices with reasons, and the key
derivations behind the code. Literature values only with source.

## M0 — literature and benchmarks

All reference values, with paper, table and page, are in `docs/benchmarks.md`.

**Ground truth hierarchy.** (1) closed forms, (2) literature values checked
against the original tables, (3) internal consistency (L <= U, monotonicity in
s_0 and d, Bermudan >= European). Agreement between two implementations is not
ground truth: both can misread the same paper in the same way.

**Verification levels.** Every number carries a tag: `VERIFIED-IMG` (text
layer compared with a rendered page; needed for scanned PDFs such as LS),
`VERIFIED-TXT`, `SECONDARY` (quoted from a paper we do not have),
`DERIVED` (our own computation), `UNVERIFIED`. Tests may only use the first
two as literature values; `DERIVED` values must be labelled as ours.

**Exercise grid.** AB and BCJ use t_n = nT/N, n = 0, ..., N with N = 9, so
t = 0 is an exercise date; Glasserman uses t_1, ..., t_9 only. Both give the
same price for the max-call benchmarks: the value V_0 of the option with
exercise allowed at t = 0 is max(g(s_0), C_0), where C_0 is the value without
it, and g(s_0) = (s_0 - 100)^+ <= 10 is far below C_0 >= 8 (s_0 = 90), 13.9
(100), 21.3 (110). We follow AB/BCJ: the decision at t = 0 is a constant f_0
of the fitted rule (BCJ, Remark 3, p. 5), learned from training data.

**Point estimates.** BCJ report L̂ and Û; their "point estimate" (L̂ + Û)/2 is a
convention, not an unbiased estimator. For d >= 20 the gap Û − L̂ is a real
duality gap of the sub-optimal rule, not noise; the true price is only known
to lie in the 95 % CI. Tests therefore check "inside the literature CI", not
"within k SE of the point estimate".

**American put reference (LS Table 1).** The finite-difference value 4.478
(S = 36, sigma = 0.2, T = 1) is the price of the **50-date** Bermudan, not of
the American put. Argument: for a fixed set of exercise dates
D_1 ⊂ D_2, the stopping times with values in D_1 are a subset of those with
values in D_2, so V(D_1) <= V(D_2); the 50-date value is a lower bound for the
American value, and here strictly lower (4.4778 vs. 4.4867 by a CRR tree,
benchmarks.md section 4). LS's 4.478 matches the former to 0.0002. Hence an
out-of-sample LSM estimate on the 50-date grid should lie slightly *below*
4.478 (sub-optimal rule).

**Open.** BCJ's "I = 2 and q_1 = q_2 = d + 40" contradicts their own
definition of depth (I − 1 hidden layers). Not resolvable from the paper; the
choice made for M4 has to be stated as an interpretation.

## M1 — simulator and closed forms

Modules: `models.py`, `payoffs.py`, `closed_form.py`. `norm_cdf` / `bvn_cdf`
use Owen's T (see 3.2).

### 1. Payoffs

For a state s ∈ (0, ∞)^d and strike K:

- max-call: (max_i s_i − K)⁺
- basket put: (K − (1/d) Σ_i s_i)⁺ (equally weighted **arithmetic** basket)
- put: (K − s)⁺, defined for d = 1 only

All payoffs act on the last (asset) axis and are **undiscounted**: the amount
received at the exercise date, in time-of-exercise money.

Design choices and pitfalls:

- **Discounting is not part of the payoff.** Becker–Cheridito–Jentzen define
  g(n, x) = e^{−r t_n}(max_i x_i − K)⁺ with the discount factor inside; here
  the evaluation code discounts. Mixing the conventions discounts twice or not
  at all (a factor e^{−0.15} at T = 3), which only a test against a closed-form
  price detects.
- **Basket definition is a choice.** No paper in `docs/papers/` fixes a basket
  put benchmark; the arithmetic equally weighted mean is our convention. A
  geometric basket would have a closed form (useful as a control).
- **In the money** must always be defined by the payoff (max or mean of all
  assets), never by a single asset; LSM regresses on {payoff > 0}.
- **Symmetry.** Max-call and equally weighted basket are permutation
  invariant; with identical parameters the value function is symmetric, which
  sorted-asset features exploit. This is a property of the benchmark, not of
  the method; hence the asymmetric case in M5.

### 2. Simulation (`models`)

Under the risk-neutral measure, for i = 1, ..., d,

    S^i_t = s_0^i exp((r − δ_i − σ_i²/2) t + σ_i W^i_t),   d⟨W^i, W^j⟩_t = ρ_ij dt.

On a grid 0 = t_0 < ... < t_N the log-increments are independent across steps
and jointly Gaussian across assets:

    log S^i_{t_n} − log S^i_{t_{n−1}} = (r − δ_i − σ_i²/2) Δt_n + σ_i √Δt_n (L Z_n)_i,

Z_n ~ N(0, I_d) i.i.d., L L^T = ρ (lower Cholesky factor). The transition law
is known in closed form, so the simulation is **exact in distribution** at the
grid points: no Euler bias, and the grid only has to contain the exercise
dates.

*Martingale check.* e^{−(r−δ_i)t} S^i_t is a martingale, since
E[exp(σ W_t − σ²t/2)] = 1. Its sample mean must equal s_0^i within Monte Carlo
error at every grid point, not only at T.

*Random-number convention* (fixed in the interface, for reproducibility):
`default_rng(seed)`; all normals in one draw of shape (paths, steps, assets);
correlation as Z L^T on the last axis; cumulative sum along time,
exponentiate, multiply by s_0. Another order (e.g. step by step) gives paths
with the same law but different numbers.

*Independent streams from one seed.* A run needs independent training,
evaluation (lower bound), outer and inner (dual) paths, plus the DOS network
initialisation; if the rule is not independent of the evaluation or outer
paths, the bounds are not bounds. "seed + 1000" works only as long as nobody
passes the same integer twice, and a short run with the same seed is the
prefix of a longer one. So all streams come from one user seed and a fixed
role: `stream(seed, role, *index) = SeedSequence(entropy=seed,
spawn_key=(role_id, *index))`, role ids train 0, evaluation 1, outer 2,
inner 3, init 4, validation 5. This is NumPy's spawning mechanism. What is
guaranteed: distinct keys give distinct 128-bit entropy pools unless the hash
collides (probability about k²/2¹²⁹ for k streams; the test checks > 5000 keys
pairwise). "Independent" means disjoint, statistically unrelated PCG64
sequences — the standard assumption of parallel Monte Carlo, not a theorem.
Validation paths serve only to *choose* between fitted rules; the value of the
chosen rule on them is the maximum of noisy estimates, biased high, and never
a lower bound.

Pitfalls:

- **Cholesky orientation**: Z U with U = L^T equals Z L^T, but U Z does not. A
  wrong orientation is invisible for ρ = 0 (the benchmark case); the test with
  ρ ≠ 0 and the explicit 2×2 factor W¹ = Z¹, W² = ρZ¹ + √(1−ρ²)Z² catches it.
- **Itô correction** r − δ − σ²/2 in the drift of log S; caught by the
  martingale test unless σ is tiny.
- **Dividend yield**: with δ > r (benchmark: r = 5 %, δ = 10 %) the forward is
  below spot; this is what makes early exercise of the call valuable at all.
  (Without dividends the American call equals the European one.)
- **Non-uniform grids**: √Δt_n per step, never one Δt = T/N.
- **Memory**: paths × (N+1) × d doubles; for d = 100, N = 9 and the 4·10⁶
  lower-bound paths of BCJ this is 32 GB, so large evaluations run in batches
  with different stream indices.
- **Positive definiteness**: ρ_ij = ρ for all i ≠ j is positive definite only
  for −1/(d−1) < ρ < 1 (eigenvalues 1 + (d−1)ρ and 1 − ρ).

### 3. Closed forms (`closed_form`)

Notation: Φ standard normal cdf, M(a, b; ρ) = P(X ≤ a, Y ≤ b) for a standard
bivariate normal pair with correlation ρ.

#### 3.1 Black-Scholes with dividend yield

    d₁ = [ln(S₀/K) + (r − δ + σ²/2) T] / (σ√T),   d₂ = d₁ − σ√T,
    C = S₀ e^{−δT} Φ(d₁) − K e^{−rT} Φ(d₂),
    P = K e^{−rT} Φ(−d₂) − S₀ e^{−δT} Φ(−d₁).

Checks: LS (2001) Table 1, p. 127, column "Closed form European" (five
entries); r = δ, S₀ = K, where d₁ = −d₂ = σ√T/2 and
C = e^{−rT} S₀ (2Φ(σ√T/2) − 1); put-call parity C − P = S₀e^{−δT} − Ke^{−rT}.

#### 3.2 Bivariate normal cdf (own implementation)

Owen (1956) expresses M through Owen's T function
T(h, a) = (1/2π) ∫₀^a exp(−h²(1 + x²)/2) / (1 + x²) dx:

    M(h, k; ρ) = ½(Φ(h) + Φ(k)) − T(h, a_h) − T(k, a_k) − β,
    a_h = (k − ρh) / (h√(1−ρ²)),   a_k = (h − ρk) / (k√(1−ρ²)),
    β = 0 if hk > 0 or (hk = 0 and h + k ≥ 0), ½ otherwise.

The derivation is in Owen (1956), Ann. Math. Statist. 27(4); the equation
number is `UNVERIFIED` (paper not in `docs/papers/`). Special cases:
h = 0, k ≠ 0: a_h → sign(k)·∞ and T(0, a) = arctan(a)/(2π), so T(0, a_h) is
replaced by its limit sign(k)/4; h = k = 0: Sheppard's formula
1/4 + arcsin(ρ)/(2π); |ρ| = 1: M(a, b; 1) = Φ(min(a, b)),
M(a, b; −1) = (Φ(a) + Φ(b) − 1)⁺; infinite arguments reduce to Φ.

Why not Plackett's quadrature (used in the prototype): Plackett's identity
∂M/∂ρ = φ₂ with 128-point Gauss–Legendre loses accuracy for |ρ| → 1 with
a ≈ ±b (boundary layer near θ = ±π/2); at
|ρ| ≤ 0.99 the two agree to 1e−16, so this matters only closer to 1.
`scipy.special.owens_t` avoids the quadrature altogether, and the formula is symmetric in (h, k), so M(h, k) = M(k, h) holds
exactly in floating point.

Checks: Sheppard (exact, ρ = 1/2 gives 1/3), independence at ρ = 0,
marginals for k → ∞, M(a, b; ρ) + M(a, −b; −ρ) = Φ(a), scipy's
`multivariate_normal`; plus, outside the test suite, Plackett's integral on
245 points including h, k ∈ {0, ±1e−8} and |ρ| = 0.9999 (max abs error
1.7e−16). Against the prototype implementation, `max_call_2d` and
`bermudan_2dates` agree to 2e−14 on the test cases.

#### 3.3 European call on the maximum of two assets (Stulz 1982, Johnson 1987)

Decompose

    (max(S¹, S²) − K)⁺ = S¹ 1{S¹ > S², S¹ > K} + S² 1{S² > S¹, S² > K} − K 1{max(S¹, S²) > K}.

*Third term.* 1 − P*(S¹_T ≤ K, S²_T ≤ K) = 1 − M(−y₁ + σ₁√T, −y₂ + σ₂√T; ρ),
y_i = [ln(S_i/K) + (r − δ_i + σ_i²/2) T] / (σ_i√T).

*First term.* Change to the measure Q¹ with numéraire S¹_t e^{δ₁t}. Under Q¹
the Brownian motions gain the drifts σ₁ (asset 1) and ρσ₁ (asset 2), so
{S¹_T > K} = {X ≤ y₁}, {S¹_T > S²_T} = {Y ≤ d} with
d = [ln(S¹/S²) + (δ₂ − δ₁ + σ²/2) T] / (σ√T),
σ² = σ₁² + σ₂² − 2ρσ₁σ₂ (variance rate of ln(S¹/S²)), and
corr(X, Y) = ρ₁ = (σ₁ − ρσ₂)/σ. The first term is S¹e^{−δ₁T} M(y₁, d; ρ₁);
the second follows by exchanging the assets (−d + σ√T, ρ₂ = (σ₂ − ρσ₁)/σ):

    C_max = S¹e^{−δ₁T} M(y₁, d; ρ₁) + S²e^{−δ₂T} M(y₂, −d + σ√T; ρ₂)
            − Ke^{−rT} [1 − M(−y₁ + σ₁√T, −y₂ + σ₂√T; ρ)].

Source status: derived above and checked numerically; page references in
Stulz (1982) and Johnson (1987) are `UNVERIFIED` (not in `docs/papers/`).

Checks: 2-d trapezoidal quadrature (three parameter sets, ρ ≠ 0, δ₁ ≠ δ₂),
agreement 2·10⁻³; S² → 0 gives the single-asset call; K → 0 gives
S²e^{−δ₂T} + Margrabe; identical assets with ρ → 1 give the single-asset
call; Monte Carlo within 3 SE (`test_models`). For the benchmark the European
values 6.655, 11.196, 16.929 (s₀ = 90, 100, 110; our computation) lie below
the Bermudan lattice values 8.075, 13.902, 21.345 (AB Table 2): the
early-exercise premium is about 20 % of the price, so a pricer that ignores
early exercise fails clearly.

Pitfalls: σ₁ = σ₂ with ρ = 1 gives σ = 0 (ratio deterministic, formula
undefined, raises); dividend sign δ₂ − δ₁ in d (invisible with equal yields,
hence a test with δ₁ ≠ δ₂); ρ₁, ρ₂ may exceed 1 in absolute value by rounding
and are clipped.

#### 3.4 Put with two exercise dates (bachelor thesis, Sec. 6.1, formula (6.30))

Exercise dates T₁ < T₂. At T₁ the holder compares the intrinsic value with
the remaining European put, ΔT = T₂ − T₁:
U(T₁) = max((K − S_{T₁})⁺, p_BS(S_{T₁}, ΔT)).

*Critical price.* f(x) = p_BS(x, ΔT) − (K − x) is continuous on (0, K) with
f(0+) = K(e^{−rΔT} − 1) < 0 for r > 0, f(K) > 0 and
f′(x) = 1 − e^{−δΔT} Φ(−h₁(x)) > 0, so there is a unique root S* ∈ (0, K),
found by bisection; exercise at T₁ iff S_{T₁} ≤ S*. For r ≤ 0 (δ ≥ 0),
f > 0 on (0, K): never exercise early, the price is the European put to T₂.

*Price.* With ρ = √(T₁/T₂), d₁,₂ the Black-Scholes quantities for "strike" S*
and maturity T₁, c₁,₂ those for strike K and maturity T₂:

    P = Ke^{−rT₁} Φ(−d₂) − S₀e^{−δT₁} Φ(−d₁)
      + Ke^{−rT₂} M(d₂, −c₂; −ρ) − S₀e^{−δT₂} M(d₁, −c₁; −ρ).

First line: exercise at T₁ on {S_{T₁} ≤ S*}. Second line: the European put on
{S_{T₁} > S*}, by the tower property, since
Φ(−h₂(S_{T₁}, ΔT)) = P*(S_{T₂} ≤ K | F_{T₁}); the K-term is
P*(S_{T₁} > S*, S_{T₂} ≤ K) = M(d₂, −c₂; −ρ), the S-term the same probability
under the stock measure. Corr(W_{T₁}, W_{T₂})/√(T₁T₂) = √(T₁/T₂); the minus
sign comes from the upper tail of the first event.

The thesis treats δ = 0; the factors e^{−δT_i} and the drift r − δ are our
extension (numéraire S_t e^{δt}), validated by quadrature only.

Checks: thesis validation table, p. 35 (Beispiel 1: S* = 91.60, 5.2777;
Beispiel 3: S* = 96.26, 6.6707) — these come from the thesis's own
implementation of the same formula, the independent evidence there is the
CRR convergence (5.2778, 6.6706 at N = 10,000); 1-d quadrature of
e^{−rT₁}E*[U(T₁)] for nine parameter sets including δ > 0, agreement 10⁻⁶
(independent of the bivariate cdf); European(T₁), European(T₂) ≤ P < 4.478
for S₀ = 36, K = 40, T₁ = 0.5, T₂ = 1 — the upper reference is the 50-date
Bermudan of LS Table 1, valid because {0.5, 1} is a subset of the 50 dates
(benchmarks.md, section 4).

Pitfalls: a later LSM/DOS test against this formula must use the grid
{T₁, T₂} exactly; the Monte Carlo code also allows exercise at t = 0, so the
two agree only while K − S₀ is below the formula value. The sign of the
correlation (−ρ) and the mixed signs of the arguments are the classic error
source; the quadrature test catches them.

## M2 — Longstaff-Schwartz

Modules: `evaluate.py`; in `lsm.py` the bases, `LSMRule`, `decide_at_zero`,
`fit_lsm` and `LSMRule.should_stop`; tests in `tests/test_lsm.py` and
`tests/reference_values.py`. Sections 4-7 describe the algorithm as
implemented in `fit_lsm`.

### 1. Stopping rules and lower bounds (`evaluate`)

Conventions (fixed for the whole package):

- **Grid.** times = (t_0 = 0, t_1, ..., t_N); the exercise dates are
  t_0, ..., t_N, so **t_0 = 0 is an exercise date** (AB, BCJ).
- **The decision at t = 0 belongs to the rule.** The initial state is
  deterministic, so the decision is a constant, fixed when the rule is fitted,
  from training data: stop iff g_0 = payoff(s_0) ≥ estimated C_0, the value of
  following the rule from t_1 (BCJ, Remark 6). Evaluation never decides again:
  the lower bound is g_0 (se 0) if the rule stops at 0, else the mean cash flow
  from t_1.
- **Contracts without exercise at t = 0** (Glasserman's grid, the two-date
  formula) have the same value as long as g_0 does not exceed the
  continuation value. True for every benchmark in `docs/benchmarks.md`; false
  for deep in-the-money options (two-date put with s_0 = 70, K = 100: formula
  27.61, contract with t = 0 worth 30).
- **Exercise index** n refers to t_n; every rule stops at N.
- **Discounting.** Payoffs are undiscounted; every cash flow is discounted to
  t = 0, g_n = e^{−r t_n} payoff(S_{t_n}). No per-step discount factors appear
  anywhere.

*Why a rule gives a lower bound.* A stopping rule is a family of regions
D_n ⊂ ℝ^d with D_N = ℝ^d and D_0 ∈ {∅, ℝ^d}. It defines the stopping time
τ = min{n : S_{t_n} ∈ D_n} — a stopping time because {τ = n} depends only on
S_{t_0}, ..., S_{t_n} — and the value L = E[g_τ] ≤ sup_τ E[g_τ] = V_0. The
sample mean of g_τ over m paths, with standard error s/√m, is unbiased for L,
hence biased low for V_0, **if and only if the rule is independent of the
evaluation paths.**

Pitfalls:

- **Never max(g_0, L̂) on evaluation paths.** By Jensen
  E[max(g_0, L̂)] ≥ max(g_0, L), with a bias of 0.4 SE when g_0 = L
  (E[max(0, Z)] = 1/√(2π) ≈ 0.40 for Z ~ N(0, 1)). The result is the value of
  no stopping rule. (In the prototype this estimator was in the code for a
  while; on the exercise boundary of the two-date put it was +0.032 above the
  exact value over 20 seeds, 2.9 SE.)
- **A wrong decision at t = 0 costs value, not validity.** The training
  estimate of C_0 is noisy and, in sample, too high, which tilts close
  decisions towards continuing; the loss is at most |g_0 − C_0|, so it matters
  only when g_0 and C_0 are within the size of that bias, and it shows up in
  the duality gap. It never invalidates a bound: the decision is part of the
  rule, and the rule is evaluated out of sample.
- **Out-of-sample is not optional.** On the training paths the regression has
  seen the future of these very paths (positive foresight bias of unknown
  size). Test: 300 training paths in d = 5 give an in-sample value near 28 for
  a price of 26.16, while the same rule is worth about 25.0 out of sample.
  The in-sample value (`LSMRule.in_sample`) therefore carries this upward bias
  on top of the downward sub-optimality bias; the sign of the total is
  unknown, and it is never a lower bound.
- **"Lower bound" is a statement about the expectation**: tests check
  L − 3 SE ≤ price, never L ≤ price.
- **The standard error measures noise only**, not the sub-optimality
  V_0 − L; only an upper bound measures that.
- **The upper bound is formed in `evaluate`**: U = L + Δ with the duality gap
  Δ of the same rule (M3), se_U = √(se_L² + se_Δ²). Δ ≥ 0 on every path, so
  U ≥ L in every seed. The formula assumes independent samples for L and Δ and
  has no term for the (upward) inner-simulation bias of Δ.
- **Forced exercise at N**: paths that never trigger the rule receive the
  final payoff (possibly 0); dropping them inflates the value.
- **One rule object for all methods**: LSM and DOS are evaluated by the same
  code on the same paths, so differences in lower bounds come from the rule.
- **Common random numbers**: comparing two rules on the same evaluation
  paths gives a paired difference with a far smaller standard error.

### 2. Bases (`lsm`)

All bases divide the state by a scale (the strike): same span, better
conditioning.

- (a) **polynomial**: all monomials up to total degree p in the d assets;
  binom(d + p, p) functions (d = 5, p = 2: 21; d = 100, p = 2: 5151).
- (b) **compact**: constant, assets sorted decreasingly, payoff, mean;
  d + 3 functions. The maximum is the first sorted asset and is not added
  again (singular design matrix). For d = 1 the mean equals the single asset
  and is dropped for the same reason (3 functions). For d = 1 and a put the
  payoff K − s is collinear with s; use (a).
- (c) **sorted polynomial** (reference addition): monomials up to degree 3 in
  the two largest assets plus payoff and payoff²; 12 functions for every d.
  Not part of the original specification; added because (a) and (b) leave a
  sub-optimality gap of 0.5-1.5 % for the max-call benchmark.
  Motivated by AB (2004, p. 1230), who regress on the two largest assets;
  their basis also contains the European max-call on these two, ours not.
- (L3) **sorted sigma**: (c) plus v1, v2, v1·x1, v1·x2, v2·x1, v2·x2 with v_i
  the volatility of the currently i-th largest asset (asymmetric case, M5).
  Defined before any run.

**Generic vs. structured** (for the write-up). The functions of (b), from
`lsm.compact_basis`, with x = s/K and x₍₁₎ ≥ ... ≥ x₍d₎ the sorted assets:

    1,  x₍₁₎, x₍₂₎, ..., x₍d₎,  g/K = (x₍₁₎ − 1)⁺,  (1/d) Σᵢ xᵢ.

All functions are linear in the sorted assets, except the payoff kink. There
are no products and no squares. Classification by the problem knowledge each
input uses:

| Input | payoff g | maximum x₍₁₎ | sorting (permutation invariance) | top-k reduction | model parameters | nonlinear in x |
|-------|----------|--------------|----------------------------------|-----------------|------------------|----------------|
| (a) polynomial | no | no | no | no | no | degree 2 |
| (b) compact | yes | yes | yes, all d | no | no | only via g |
| (c) sorted polynomial | yes (g, g²) | yes | yes | top 2 | no | cubic in x₍₁₎, x₍₂₎ |
| L3 | yes | yes | yes | top 2 | σ of the top 2 assets | cubic, plus σ·x |
| DOS input (x, g) | yes | via g only | no | no | no | network |

- Only (a) is generic: it knows neither the payoff nor the symmetry.
- (b) is structured, although it is small and linear. It contains the
  payoff, the maximum and the order statistics, i.e. exactly the invariance
  of the symmetric max-call.
- (c) and L3 add the reduction to the two largest assets and, for L3, the
  volatilities.
- DOS gets the payoff as an input (BCJ, Sec. 4.1, p. 14) and nothing else.
  The comparison "DOS vs. LSM" is therefore always "a network with the
  payoff vs. a regression with a stated amount of structure".
- In the asymmetric case, sorting discards which asset is the largest, and
  with it its volatility. That information is missing from (b) and (c);
  L3 puts it back.

### 3. Regression references in `test_lsm.py`

`LSM_MEASURED` holds lower bounds of the three bases for the max-call
(d = 2, 5; 200,000 training paths, 5·10⁶ pooled evaluation paths), measured
with the prototype's `fit_lsm` (rerun in M5, block R). They are **our measurements, not literature
values**. The test requires agreement within 3·√(se² + se_ref²) (about
±0.03), so a different but legitimate variant of the algorithm (e.g. another
least-squares solver) passes, while a different method (e.g. regressing on all
paths, or passing fitted values backwards) is meant to fail.

| Case | Reference value | (a) degree 2 | (b) compact | (c) sorted |
|------|-----------------|--------------|-------------|------------|
| Put, S = 36, 50 dates | 4.4778 (50-date contract, ours; LS 4.478) | 4.467 (0.005)* | — | — |
| Max-call d = 2 | 13.902 (AB lattice) | 13.853 (0.007) | 13.692 (0.007) | 13.890 (0.007) |
| Max-call d = 5 | 26.159 (BCJ point est.) | 25.926 (0.008) | 25.871 (0.009) | 26.108 (0.009) |
| Max-call d = 10 | 38.337 (BCJ point est.) | 37.947 (0.009) | 38.072 (0.010) | 38.286 (0.010) |

\* 100,000 training and 400,000 evaluation paths, one sample; degree 3 gives
4.479 (0.005). All values from the prototype implementation.

Reading: the gaps to the references are many SE wide, so they are
sub-optimality of the basis, not noise; they shrink as the basis improves.
Bases (a) and (b) do not reach the AB interval for d = 2, 5; (c) misses its
lower end by 0.002 (d = 2) and 0.001 (d = 5), i.e. within noise. (b) is worse
than (a) for d = 2, 5 and better for d = 10. A weak LSM basis makes DOS look
better than it is — relevant for M5.

Glasserman (2004, Table 8.1, p. 463; VERIFIED-TXT) shows the same effect for
d = 2: polynomial bases of up to nine functions give 13.62-13.79 against the
true price 13.90; the interaction S₁S₂ and the payoff as a feature help most.

Evaluation noise: one evaluation sample of 10⁶ paths has an SE of about 0.02,
as large as the differences between bases. In the prototype a single d = 5
sample was 2.3 SE low (the same rule gave 26.063-26.146 on five samples), so
the table uses five pooled samples. Method comparisons need pooled samples or
common random numbers, and several training seeds.

### 4. Algorithm (`fit_lsm`, `LSMRule.should_stop`)

*Dynamic programming.* With g_n the payoff discounted to t = 0, the Snell
envelope is V_N = g_N, V_n = max(g_n, C_n), with continuation value
C_n = E[V_{n+1} | S_{t_n}] (Markov property of S). The rule
τ* = min{n : g_n ≥ C_n} is optimal and V_0 = E[g_{τ*}].

*Longstaff-Schwartz.* C_n is replaced by a projection on basis functions ψ,
fitted backwards on m training paths:

1. Y = g_N, τ = N on every path.
2. For n = N − 1, ..., 1: on the paths with payoff > 0 at t_n, regress Y on
   ψ(S_{t_n}), Ĉ_n = ψ·β̂_n. Where payoff > 0 and g_n ≥ Ĉ_n, set Y = g_n and
   τ = n; elsewhere keep Y.
3. β̂_1, ..., β̂_{N−1} and the constant decision at t = 0 define the rule.

*Why the realised cash flow is the right regressand.* After step 2 for
n + 1, ..., N − 1, Y = g_{τ_{n+1}} with τ_{n+1} the stopping time of the fitted
rule from n + 1 on. Hence E[Y | S_{t_n}] = C_n^{τ}, the continuation value of
*this* rule, and C_n^{τ} = C_n if τ_{n+1} is optimal. The least-squares
coefficient is the empirical version of the L²-projection of C_n^{τ} on
span ψ, restricted to the in-the-money region. Regressing on the fitted values
max(g_{n+1}, Ĉ_{n+1}) instead (Tsitsiklis-Van Roy) propagates regression errors
through all dates and biases the in-sample value upwards. Longstaff and
Schwartz use Ĉ_n for the decision only: "we use actual realized cash flows"
(LS, p. 118; VERIFIED-TXT).

*Why only in-the-money paths.* The decision is only needed where payoff > 0;
restricting the regression there lets a low-order basis fit C_n where it
matters (LS, p. 117; VERIFIED-TXT). Consequence: Ĉ_n has no meaning out of the
money, and the rule never stops there.

*Discounting to t = 0 changes no decision.* β̂ is linear in Y. With
Y⁽⁰⁾ = e^{−r t_n} Y⁽ⁿ⁾ on every path that is still alive at n (both regressands
refer to the same cash flow, discounted to 0 resp. to t_n),
β̂⁽⁰⁾ = e^{−r t_n} β̂⁽ⁿ⁾, and
e^{−r t_n}·payoff ≥ ψ·β̂⁽⁰⁾ ⇔ payoff ≥ ψ·β̂⁽ⁿ⁾. The stored coefficients
are β̂⁽⁰⁾; they differ from the paper's by exactly this factor.

*Why the result is a stopping rule.* β̂_n depends on the training paths only.
On independent paths the event {τ = n} depends on S_{t_0}, ..., S_{t_n} alone,
so τ is a stopping time and section 1 gives L ≤ V_0.

### 5. Implementation choices

- **Decision:** stop at 1 ≤ n ≤ N − 1 ⇔ payoff > 0 and
  e^{−r t_n}·payoff ≥ ψ(s)·β̂_n; ties (probability 0) stop. n = 0 returns the
  constant `stop_at_zero`, n = N stops everywhere.
- **Fewer in-the-money paths than basis functions** (or none): no regression,
  `coefficients[n] = None`, the rule does not stop at n.
- **The backward pass uses the rule's own `should_stop`.** In step 2 the
  decision on the training paths is taken by the same method that is later
  applied to evaluation paths, so training and evaluation cannot drift apart.
  Check: on 200,000 max-call paths (d = 5, N = 9, degree 2) the in-sample mean
  and the mean of `exercise_cashflows(rule, training paths)` agree exactly
  (25.918070809123293). Cost: the basis is evaluated twice per date, about
  40 % of the fitting time in that example; the first feature matrix is freed
  before the second is built, so the peak memory is one matrix.
- **Solver:** `numpy.linalg.lstsq` (SVD, minimum-norm solution). It stays
  defined for rank-deficient designs, e.g. all assets equal at an early date or
  collinear features; solving the normal equations would fail or lose accuracy.
  With rank deficiency the coefficients are not unique, the fitted values are.
- **In-sample value** (`in_sample`): mean and SE (ddof = 1) of Y after the pass;
  its mean is the estimate of C_0 for `decide_at_zero`. Not a lower bound.
- **Input checks:** `evaluate._check_grid` (shape, t_0 = 0, strictly increasing
  times; the last check was added later, with a test that fails without it), at least one
  path, finite r, payoff of shape (m,), finite regression inputs.

### 6. Pitfalls

- **In-sample value.** With many paths per basis function it is close to the
  out-of-sample value; with few it is far above the price (test: 300 paths,
  21 functions, d = 5).
- **Overfitting vs. basis size.** More functions reduce the sub-optimality
  bias and need more paths; with a fixed budget the out-of-sample value first
  rises, then falls.
- **Extrapolation.** A polynomial is unreliable outside the range of the
  in-the-money training states. In the eight-path example of LS the fitted
  rule would not exercise the put at S = 0.5, far below all training states —
  wrong, harmless only because such states are rare.
- **Basis cost in high dimension.** Degree 2 in d = 100 has 5151 functions; the
  feature matrix of 10⁵ in-the-money paths alone is 4 GB. Only bases with O(d)
  or O(1) functions (compact, sorted) are practical there; the choice for M5 is
  still open.

### 7. Validation (`tests/test_lsm.py`)

- LS worked example (pp. 116-120): coefficients at t = 1, 2, stopping matrix,
  value 0.1144, European value 0.0564. The paper's printed continuation values
  come from its rounded coefficients and differ from the exact regression by up
  to 5·10⁻⁴.
- American put against LS Table 1 (50-date contract, quadrature 4.4778).
- Two exercise dates against the thesis formula (both examples), and the
  fitted boundary against S* = 91.60.
- One exercise date: the European Monte Carlo value exactly, the closed form
  within 3 SE.
- Call without dividends: no early exercise on any evaluation path.
- Max-call d = 2, 5 for all three bases: L − 3 SE not above the price, and
  agreement within 3 SE with the regression references of section 3.
- Grids that are not strictly increasing raise `ValueError`.

## M3 — Andersen-Broadie upper bound

Modules: `dual.py` and `tests/test_dual.py`; `dual_estimate` checks
`rule.n_steps` against the grid. All 33 tests pass with `fit_lsm`. All values are discounted to t = 0; exercise indices are
n = 0, ..., N, and the decision at n = 0 is the rule's constant.

### 1. Duality

For every martingale M with M_0 = 0 (Rogers 2002; Haugh-Kogan 2004; no PDF in
`docs/papers/`, not checked):

    V_0 = sup_τ E[g_τ] ≤ E[max_{0≤n≤N} (g_n − M_n)],

since E[g_τ] = E[g_τ − M_τ] ≤ E[max_n (g_n − M_n)] by optional sampling
(E[M_τ] = 0 for bounded τ). Equality holds for the martingale part of the Snell
envelope. Any martingale gives an upper bound; a good one comes from a good
stopping rule.

### 2. The martingale of a stopping rule

For a rule with stopping regions D_n let L_n be the value of following it from
n (L_n = g_n on D_n, L_N = g_N) and C_n = E_n[L_{n+1}], n = 0, ..., N − 1. On
the continuation region L_n = C_n. Define

    M_0 = 0,   M_n = M_{n−1} + L_n − C_{n−1}   (n = 1, ..., N).

M is a martingale (E_{n−1}[L_n] = C_{n−1}), and with
G = max_{n≥1} (g_n − C_0 − M_n)

    V_0 ≤ U = E[max(g_0, C_0 + G)].

**G ≥ 0 on every path.** Let τ ≥ 1 be the first stopping index of the rule.
For 1 ≤ j < τ, L_j = C_j, so the sum telescopes, M_τ = L_τ − C_0 = g_τ − C_0,
and the term n = τ of the maximum is 0. This survives noisy estimates of the
C_n, since the same estimate of C_j enters with opposite signs; in particular G
does not depend on the estimate of C_0 at all.

**Exercise at t = 0.** The dual decides nothing at t = 0; it reads the rule's
decision. L_0 = g_0 if the rule stops at 0, else C_0, and Δ = U − L_0 is

- E[max(g_0 − C_0, G)] if the rule continues. For a correct decision
  (g_0 < C_0) this is E[G] (G ≥ 0 > g_0 − C_0). For a wrong one (g_0 > C_0)
  every path pays at least g_0 − C_0: the gap shows the price of the mistake.
- E[max(0, C_0 + G − g_0)] if the rule stops.

So Δ ≥ 0 on every path, and "upper = lower + Δ ≥ lower" is an identity, not a
statistical statement.

**Pooled C_0.** C_0 is one number for all outer paths (they share s_0),
estimated once by the mean ĉ_0 of all n_outer · n_inner inner paths started at
0; no decision is taken from it. ĉ_0 uses only the n = 0 inner draws, which
are independent of G (outer paths and inner draws at n ≥ 1). Since
x ↦ max(g_0, x + G) is convex and E[ĉ_0] = C_0, Jensen conditionally on G gives
E[max(g_0, ĉ_0 + G)] ≥ E[max(g_0, C_0 + G)] = U: with an unbiased L̂ the reported
L̂ + Δ̂ has expectation ≥ U, biased high by inner noise only.

### 3. Nested simulation

At every outer path and every n = 0, ..., N − 1, C_n is estimated by n_inner
sub-paths that start at the outer state and follow the rule from n + 1 on.

- Where the rule continues at n, this gives L_n = C_n.
- Where it stops at n, L_n = g_n is known, **but C_n is still needed** for the
  next increment L_{n+1} − C_n. Skipping it is the classic error: M is then no
  martingale and the "bound" is invalid.
- Inner paths follow the rule from n + 1, not from n, and are never forced to
  continue at n + 1.

Cost: n_outer · N inner simulations of n_inner paths with average length about
N/2, i.e. O(n_outer · n_inner · N²) state updates; stopped inner paths are
dropped at once. The order of the inner draws is fixed in `docs/interface.md`; it makes
the gap reproducible, and for n_outer · n_inner ≤ `MAX_STATES` = 2·10⁶ it does
not depend on the block size.

### 4. Bias and standard errors

- **Inner noise biases the bound upwards.** The estimated M is the true one
  plus conditionally centred noise, so the expectation stays ≥ V_0, and since
  max is convex the noise adds a positive bias of order 1/n_inner. Measured
  with our code on the optimal two-date rule (true gap 0; 2000 outer paths,
  seed 1):

  | n_inner | 20 | 100 | 200 | 1000 | 2000 |
  |---|---|---|---|---|---|
  | gap (se) | 0.134 (0.011) | 0.029 (0.003) | 0.014 (0.002) | 0.0037 (0.0007) | 0.0016 (0.0004) |

  n_inner · gap is about 2.7-3.7, consistent with 1/n_inner.
- The bias does not show in the standard error. It makes the bound less sharp,
  not invalid; the remedy is more inner paths, not more outer paths.
- **How U is reported.** `dual` returns Δ̂ and its SE only; `evaluate.upper_bound`
  forms U = L̂ + Δ̂ with L̂ from a large independent sample of the same rule
  (AB form), se_U = √(se_L² + se_Δ²). This requires the lower-bound paths and
  the nested simulation to be independent. The *direct* estimator
  ĉ_0 + mean max_n(g_n − M̂_n) is valid for U too but adds Δ̂ to a second noisy
  estimate of L_0; in the prototype it fell below an independent lower bound in
  3 of 60 runs (d = 2), and for the same budget it is less precise, because Δ
  has far smaller variance than the payoff.
- **Two independent estimates can cross.** BCJ (2019, Table 1, p. 16;
  VERIFIED-TXT) report L̂ > Û in three rows (d = 2, s_0 = 110; d = 3, s_0 = 90;
  d = 5, s_0 = 90). With U = L̂ + Δ̂ this cannot happen.
- **Confidence interval** (AB 2004, eq. (16); VERIFIED-TXT):
  [L̂ − 1.96 se_L, L̂ + Δ̂ + 1.96 √(se_L² + se_Δ²)]. Conservative: it covers the
  whole interval [L, U], and the two biases point outwards. With z = 1.96 its
  coverage for the true price is at least 95 % asymptotically.
- **Block size.** `max_states` (default `MAX_STATES`) bounds the inner states
  held in memory. It does not change the distribution of the estimator, only
  the order of the inner draws, and hence the numbers once
  n_outer · n_inner > `max_states`.
- **Extrapolating the inner bias** (`fit_inner_bias`). Generalized least
  squares for gap(n) = Δ + c/n with X = [1, 1/n], W = Cov⁻¹:
  (Δ, c) = (X'WX)⁻¹X'W·gaps, covariance (X'WX)⁻¹, χ² = r'Wr with k − 2 degrees
  of freedom for k values of n. The 1/n form is an assumption (the first-order
  term of the Jensen bias); χ² tests it when k ≥ 3. Gaps on the same outer
  paths are correlated; `inner_bias_from_paths` takes Cov from the per-path
  gaps (sample covariance / n_outer), so this correlation is accounted for.
- **Independence.** Outer paths, inner paths, training paths and lower-bound
  paths must be independent; outer paths equal to the training paths invalidate
  the bound like an in-sample lower bound. The dual takes its outer and inner
  streams from the seed with the fixed roles "outer" and "inner" (M1,
  `models.stream`), so passing the training seed reuses nothing.

### 5. Results against the benchmarks (reference measurements)

Measured with the prototype's `fit_lsm`: rules from 200,000 training
paths; L̂ from five pooled evaluation samples of 10⁶ paths; gap from 1000 outer
× 1000 inner paths. Rerun with this repository's `fit_lsm` in M5 (block R). References: 13.902 (d = 2, AB lattice),
26.159 and 38.337 (d = 5, 10; BCJ point estimates, CIs [26.138, 26.174] and
[38.300, 38.367], see `docs/benchmarks.md`).

| d | Basis | L̂ (se) | gap (se) | U | rel. gap | 95 % CI |
|---|-------|--------|----------|---|----------|---------|
| 2 | (a) degree 2 | 13.853 (0.007) | 0.096 (0.014) | 13.949 | 0.70 % | [13.840, 13.979] |
| 2 | (b) compact | 13.692 (0.007) | 0.257 (0.017) | 13.949 | 1.88 % | [13.678, 13.986] |
| 2 | (c) sorted | 13.890 (0.007) | 0.039 (0.005) | 13.930 | 0.28 % | [13.877, 13.946] |
| 5 | (a) degree 2 | 25.926 (0.008) | 0.329 (0.028) | 26.255 | 1.27 % | [25.910, 26.312] |
| 5 | (b) compact | 25.871 (0.009) | 0.329 (0.019) | 26.200 | 1.27 % | [25.853, 26.241] |
| 5 | (c) sorted | 26.108 (0.009) | 0.074 (0.007) | 26.182 | 0.28 % | [26.090, 26.204] |
| 10 | (a) degree 2 | 37.947 (0.009) | 0.503 (0.032) | 38.451 | 1.33 % | [37.930, 38.516] |
| 10 | (b) compact | 38.072 (0.010) | 0.374 (0.022) | 38.446 | 0.98 % | [38.052, 38.494] |
| 10 | (c) sorted | 38.286 (0.010) | 0.115 (0.010) | 38.401 | 0.30 % | [38.267, 38.429] |

- All nine intervals contain the reference value. "Relative gap below 1 % for
  d = 5" holds for basis (c) only.
- **U − V is consistently much smaller than V − L.** A mediocre rule yields a
  good martingale: the dual depends on how well the rule's value process tracks
  the Snell envelope, which is less sensitive to exercise errors. The
  three-date put test shows the same (rules with L between 4.93 and 5.10 give U
  between 5.32 and 5.36 for 5.335). Consequence: for a weak rule the midpoint
  (L + U)/2 is a poor point estimate; the price sits nearer U (d = 2, basis (b):
  L = 13.692, U = 13.949, price 13.902).

### 6. Validation (`tests/test_dual.py`)

- A rule whose `n_steps` differs from len(times) − 1 (or that has none) is
  rejected with `ValueError` (added in this repo; without it an LSM rule fitted
  on two dates runs silently on a three-date grid: it is asked at indices it
  was not fitted for and, at its own last index, forced to stop before the
  contract's maturity).
- U = L + Δ against a hand-computed example; Δ ≥ 0 on every outer path for two
  deliberately bad rules and n_inner = 1, 3, 50 (three seeds each).
- One exercise date: gap identically 0, inner estimate = European price within
  3 SE.
- Two dates, optimal threshold S* (thesis): U within 3 SE of 5.2777, gap < 0.01;
  inner-noise bias positive and decreasing in n_inner.
- Three dates, quadrature reference 5.3350 (the quadrature is checked against
  the two-date formula): three poor rules give L clearly below and U not below
  it.
- Exercise at t = 0, two-date put: s_0 = 70 with a rule that stops at 0 (both
  bounds 30) and the same rule continuing (L = 27.61, gap 2.39 on every path,
  U = 30); s_0 = 89 with the European rule (stop: L = 11; continue:
  L = 10.70; same U) and with the optimal rule (both bounds at 11.20).
- Fitted decision at 0 (uses `fit_lsm`): stop for s_0 = 70 and 88 (g_0 0.9 %
  above C_0), continue for s_0 = 100. On the boundary (s_0 = 88.344,
  g_0 = C_0 = 11.656), 20 seeds with 2000 training paths: 11 stop, mean lower
  bound −0.006 (se 0.013) from the exact value (measured with
  `fit_lsm`).
- Randomness: with one inner path per outer path the inner estimate is
  uncorrelated with the outer payoff; the outer paths are those of the "outer"
  stream, not of the plain stream of the seed.
- Correlation ρ = 0.3 and different volatilities: inner European max-call
  against the closed form 15.1143 (ρ = 0 would give 15.9844). Asymmetric
  volatilities (0.08, 0.40): against Stulz 16.7716, and a rule on the second
  asset detects swapped volatilities. All benchmark cases have ρ = 0 and equal
  σ, where a missing Cholesky factor or a scalar σ would be invisible.
- Max-call d = 2, 5, three seeds, LSM with the sorted basis, 10⁶ evaluation
  paths: interval contains the literature value and is at most 1 % wide, each
  bound on its side within 3 SE, relative gap below 0.6 % (acceptance
  criterion 1 %).

## M4 — Deep Optimal Stopping

Modules: `dos.py` and `tests/test_dos.py`. PyTorch is the optional extra `dos`; CI runs
the DOS tests on Python 3.12 only.

### 1. Idea

For a Markov process every stopping time "first n with f_n(X_n) = 1", with
decision functions f_n: ℝ^d → {0, 1} and f_N ≡ 1, is a stopping time, and the
optimal one is of this form (BCJ, Theorem 1 and Remark 2, Sec. 2.1; not
re-checked here). Such stopping times satisfy

    τ_n = n · f_n(X_n) + τ_{n+1} · (1 − f_n(X_n)),   τ_N = N.

Given τ_{n+1}, the best decision at n maximises
E[g_n f_n(X_n) + g_{τ_{n+1}} (1 − f_n(X_n))]. A {0, 1}-valued f has no
gradient, so BCJ train a network F_n with logistic output in (0, 1) on the same
objective (their eq. (15)) and set f_n = 1{F_n ≥ 1/2} afterwards. The objective
is linear in F:

    E[g_{τ_{n+1}}] + E[(g_n − g_{τ_{n+1}}) F_n(X_n)]
      = E[g_{τ_{n+1}}] + E[(g_n − C_n^τ(X_n)) F_n(X_n)],

with C_n^τ(x) = E[g_{τ_{n+1}} | X_n = x] (tower property). Over all measurable
F with values in [0, 1] the maximiser is F = 1{g_n ≥ C_n^τ}: the relaxed problem
has the hard rule as its solution, which pushes the network towards 0/1
outputs. Training runs backwards, n = N − 1, ..., 1; later networks are frozen
and enter only through the realised cash flow g_{τ_{n+1}} of each path, as in
Longstaff-Schwartz.

**Difference to LSM.** LSM estimates the continuation value by regression and
derives the decision from it; DOS parametrises the decision and optimises the
value of the resulting stopping time. Both give a `StoppingRule`, evaluated by
the same code on the same paths.

### 2. What BCJ specify (checked against the PDF, VERIFIED-TXT)

| Item | BCJ | Where |
|------|-----|-------|
| Network | affine → ReLU → ... → affine → logistic, I affine maps | eq. (8), pp. 5-6 |
| Depth, width | "(8) with I = 2 and q₁ = q₂ = d + 40" | Sec. 4.1, p. 14 |
| Input | (X_n, g(n, X_n)) ∈ ℝ^{d+1} | Sec. 4.1, p. 14 |
| Training | Xavier initialisation, batch normalisation, Adam | Sec. 2.3, p. 9 |
| Budget | 3000 + d steps, batch of 8192 paths per step | Sec. 4.1, p. 14 |
| Decision at t = 0 | constant (Remark 6); never optimal to stop in their examples | p. 9; fn. 17, p. 14 |
| Lower bound | K_L = 4,096,000 paths | Sec. 4.1, p. 14 |
| Upper bound | K_U = 1024 outer paths, J = 16,384 inner paths | Sec. 4.1, p. 14 |
| Precision | float32 on a GPU | fn. 14, p. 13 |

The depth is inconsistent: by (8) a network with I affine maps has I − 1 hidden
layers, so "I = 2" means one hidden layer of width q₁, and q₂ has no meaning.
Section 5 tests both readings.

**Batch normalisation: used, placement not stated** (full-text search of the
PDF, 25 pages, for "batch norm", "normaliz", "Ioffe", "standardi", "layer").
The only statement is in Sec. 2.3, p. 9: "mini-batch gradient ascent with
Xavier initialization ..., batch normalization (Ioffe and Szegedy, 2015) and
Adam updating"; the other hit is the reference list (p. 23). The network
definition (8) (pp. 5-6) contains affine maps, ReLU and the logistic output
only, no normalisation layer; nothing is said about the input, the output, or
which hidden layers are normalised, nor about input scaling. Consequences:

- Neither our default (after every hidden affine map, before the ReLU) nor
  `batch_norm_io` (in addition on the input and on the output logit) is "the
  paper's configuration"; both are readings of one sentence. The default
  follows the placement that Ioffe and Szegedy propose, directly before the
  nonlinearity (their Sec. 3.2, from memory; their paper is not in
  `docs/papers/`, not checked).
- Both layouts are consistent with (8) at evaluation: in evaluation mode a
  batch-norm layer is the fixed affine map x ↦ γ(x − μ)/√(σ² + ε) + β, which
  can be merged into the neighbouring affine map a_i (on the input into a_1, on
  the output logit into a_I; the fixed input standardisation likewise). The
  trained rule is therefore a network of form (8) in either case; the layouts
  differ only in how training proceeds.
- So the d = 10 deviation (section 6) is a deviation of our default, not
  evidence that we deviate from a specified setting. That `batch_norm_io`
  reproduces BCJ's L̂ (38.323 vs. 38.321) is compatible with BCJ having used
  it, but does not show it.

### 3. Choices not specified by BCJ

No code of the authors was found (reference search: arXiv abstract page, v1,
v2 and the JMLR version; GitHub repositories are re-implementations by others;
arXiv v3 and the TeX source not checked). Everything here is our choice:

- **Depth:** two hidden layers by default (`hidden_layers = 2`); see section 5.
- **Learning rate:** not stated. Adam with 0.01, × 0.1 after 50 % and 80 % of
  the steps.
- **Batch normalisation:** BCJ use it but do not say where (section 2). Our
  default: after each hidden affine map, before the ReLU; inputs standardised
  with a fixed mean and standard deviation. Option `batch_norm_io`: also on
  the input and on the output logit.
- **Simulation effort:** `fit_dos_fresh` draws separate fresh batches for every
  date (N − 1 times the simulations, later networks fully trained first);
  `fit_dos_joint` uses one batch per step for all dates (BCJ, p. 9, say this is
  possible). The interface `fit_dos(paths, ...)` takes a fixed training set and
  draws mini-batches from it with replacement.
  - `fit_dos_fresh` has no fixed set that could be memorised; its cost is
    steps × batch size simulated paths per date plus one forward pass
    through all later networks per step. `in_sample` is NaN.
  - `fit_dos_joint` simulates steps × batch size paths in total, but network
    n is trained against later networks that are still changing (in the first
    steps: untrained) instead of fully trained ones. Whether BCJ trained this
    way is not stated. At d = 10 it is 0.007 below the default (section 6) in
    29 % of the time.
- **In the money only:** the rule stops only where payoff > 0, like LSM.
  Stopping at payoff 0 is never better than continuing (the continuation
  value is ≥ 0), so this cannot lower the value.
- **Reward scaling:** the loss is divided by the mean |g_n − g_{τ_{n+1}}| of a
  pilot batch; this does not change the maximiser.
- **Undiscounted payoff as input:** BCJ append the discounted g(n, X_n); for a
  fixed n the two differ by the factor e^{−r t_n}, which the per-date input
  standardisation removes: the two inputs are equivalent up to floating-point
  rounding.
- **t = 0:** no network; the constant is fixed from training data
  (`fresh`/`joint`: one extra batch of 16 × batch size paths, unbiased; fixed
  set: the in-sample cash flows).

### 4. Pitfalls

- **Soft in training, hard in evaluation.** The soft objective is the value of
  a randomised rule, not a lower bound for this rule. The cash flows passed
  backwards must come from the hard decisions, otherwise τ_{n+1} is not the
  stopping time that is evaluated later.
- **Batch normalisation has two modes.** Decisions in the backward pass and
  out of sample must use evaluation mode (running averages); in training mode
  the decision of one path depends on the other paths in the batch.
- **Saturation.** Near F = 0 or 1 the logistic gradient vanishes;
  standardised inputs and batch normalisation keep the initial logits near 0.
- **Non-convex and stochastic.** One training run is one draw; comparisons
  need several seeds and paired evaluation.
- **In-sample value** of a fixed training set is not a lower bound; a network
  can memorise the set (test: 2000 paths, in-sample far above the price).
- **Payoff as input** is the analogue of the payoff in an LSM basis; DOS with
  payoff against LSM without it would be unfair.
- **Symmetry.** LSM with sorted features knows the symmetry of the benchmark,
  the network does not; this favours LSM in the symmetric case.
- **Reproducibility** holds on one machine and torch version only (`docs/interface.md`).

### 5. Depth test: one or two hidden layers?

*Question.* With the default (two hidden layers) the d = 10 lower bound is
38.276 (se 0.006, 10 seeds, reference measurement), 0.024 below BCJ's interval
[38.300, 38.367] (L̂ = 38.321, Û = 38.353). Does the literal reading of
"I = 2" (one hidden layer of width d + 40) explain the deviation? The
expectation and a decision rule were written into `docs/preregistration.md` before the
first run: A explains the deviation iff its mean L ≥ 38.300 and A − B ≥ +2 SE;
A − B ≤ −2 SE contradicts reading A.

*Design* (`tools/dos_depth_runs.py`, raw rows in `results/dos_depth.jsonl`):
symmetric max-call d = 10, `fit_dos_fresh` with the paper budget (3010 steps,
batch 8192), everything else at the default; seeds 1-4; both readings of one
seed on the same 4 × 250,000 evaluation paths, so A − B is a paired
difference; duality gap from 1000 × 1000 paths. One thread per run, 8 runs in
parallel on an Apple M4.

| Seed | A: 1 layer, L (se) | A: gap | B: 2 layers, L (se) | B: gap | A − B (se) |
|------|--------------------|--------|---------------------|--------|------------|
| 1 | 38.2254 (0.0220) | 0.203 | 38.2973 (0.0216) | 0.135 | −0.0718 (0.0064) |
| 2 | 38.2185 (0.0220) | 0.220 | 38.3079 (0.0216) | 0.111 | −0.0894 (0.0065) |
| 3 | 38.2556 (0.0218) | 0.169 | 38.2839 (0.0215) | 0.135 | −0.0283 (0.0058) |
| 4 | 38.2420 (0.0218) | 0.127 | 38.2611 (0.0215) | 0.114 | −0.0191 (0.0057) |
| Mean | 38.2354 (0.0084) | 0.180 | 38.2875 (0.0101) | 0.124 | −0.0522 (0.0169) |

Parameters per network: 751 (A) against 3,401 (B). Training time per run:
18-19 min (A), 21 min (B).

*Result.*

- A is lower in all four seeds, paired difference −0.052 (se 0.017, over
  seeds; per seed −0.019 to −0.089; t = −3.08 with 3 degrees of freedom). This
  meets the criterion fixed in advance for "reading A contradicted"
  (A − B ≤ −2 SE). Mean lower bounds 38.235 (A) and 38.288 (B) against BCJ's
  38.321; mean duality gaps 0.180 (A) and 0.124 (B). The estimate rests on four
  seeds.
- **Reading B reproduces the prototype bit for bit**: all four lower bounds,
  standard errors and gaps equal the stored rows of the prototype's validation
  runs (same code, same streams, torch 2.15.0).
- **What this does not show.** It tests the literal reading with all other
  choices at our default, in particular the learning-rate schedule, which was
  never tuned for one layer. A one-layer network with other training choices
  could do better; the test says only that the depth alone does not explain
  the deviation. The deviation therefore stays a known deviation of the
  default (section 6); the default is unchanged.
- Our upper bounds (38.37 to 38.44) lie above BCJ's Û = 38.353 for both
  readings. BCJ use J = 16,384 inner paths against our 1000; how much of the
  difference is inner-simulation bias is not measured for d = 10 (M3,
  section 4, gives about 3/n_inner for the two-date put only). Planned for M5.

### 6. Results against BCJ (reference measurements)

Measured in the prototype with the same `dos.py` (section 5 shows that the
code reproduces it bit for bit); the LSM column is rerun in M5 (block R). Symmetric max-call, s₀ = 100, paper budget, one training seed. L̂
from five pooled evaluation samples of 10⁶ paths, gap from 1000 × 1000 paths,
U = L̂ + gap. LSM (c): sorted basis, 200,000 training paths (prototype's
`fit_lsm`).

| d | BCJ L̂ | BCJ 95 % CI | DOS L̂ (se) | gap (se) | U | our 95 % CI | LSM (c) L̂ (se) |
|---|-------|-------------|------------|----------|---|-------------|-----------------|
| 2 | 13.895 | [13.880, 13.910] | 13.901 (0.007) | 0.021 (0.003) | 13.922 | [13.888, 13.936] | 13.890 (0.007) |
| 5 | 26.156 | [26.138, 26.174] | 26.137 (0.009) | 0.042 (0.005) | 26.179 | [26.120, 26.199] | 26.108 (0.009) |
| 10 | 38.321 | [38.300, 38.367] | 38.276 (0.010) | 0.125 (0.017) | 38.401 | [38.257, 38.439] | 38.286 (0.010) |

- d = 2 agrees with BCJ and with the lattice value 13.902; d = 5 is 0.019
  (2 SE) below BCJ's L̂, at the lower end of their interval.
- **d = 10: known deviation.** 0.045 (4 SE) below BCJ's L̂ and 0.024 below
  their interval; our interval [L̂ − 1.96 se, U + 1.96 se] still contains their
  point estimate 38.337.
- Hypotheses tested in the prototype, d = 10, 10 seeds each, paired with the
  default (one choice changed per row):

  | Variant | L (se) | Variant − default (se) | Gap |
  |---------|--------|------------------------|-----|
  | default | 38.276 (0.006) | — | 0.120 |
  | learning rate 0.001, constant | 38.235 (0.007) | −0.041 (0.002) | 0.162 |
  | batch norm also on input and output | 38.323 (0.007) | +0.047 (0.003) | 0.062 |
  | joint training, one batch per step | 38.269 (0.007) | −0.007 (0.003) | 0.121 |
  | one hidden layer (this repo, 4 seeds) | 38.235 (0.008) | −0.052 (0.017) | 0.180 |

  Only `batch_norm_io` removes the deviation. It is not the default: under a
  rule fixed before the runs it had to be at least as good for d = 2 and 5,
  and it is slightly worse for d = 2 (−0.002, 2.6 SE). Which layout BCJ used
  is unknown; the agreement 38.323 vs. 38.321 may partly be chance.
- **DOS vs. LSM (reference, paired, 10 seeds):** +0.013 (0.001) for d = 2,
  +0.034 (0.002) for d = 5, −0.012 (0.004) for d = 10 with the default and
  +0.035 (0.002) with `batch_norm_io`. The sign for d = 10 depends on one
  unspecified design choice, so "LSM beats DOS from d = 10 on" would be an
  artefact (measured in M5.14: D2 − (c) = +0.038). Differences are 0.03-0.13 % of the price; LSM needs about 2 s,
  DOS 8-27 min on one CPU thread.

### 7. Validation (`tests/test_dos.py`)

Fast tests (reduced budget, CI on Python 3.12):

- architecture (input d + 1, width d + 40, two batch-norm layers, networks at
  n = 1, ..., N − 1 only), configuration handling, reproducibility for a fixed
  seed, network initialisation from the "init" stream;
- soft output in (0, 1), hard decision = {F ≥ 1/2} ∩ {payoff > 0}, recursion
  τ_n = n if stop else τ_{n+1};
- one exercise date: identical to the European Monte Carlo value;
- two exercise dates: within 3 SE of 5.2777 and boundary within 1.5 of
  S* = 91.60, for the fixed-set, fresh and joint modes and the variants;
- discounting: put with r = 20 %, exercise at t = 1, 2, price 4.8391 and
  S* = 94.68 (closed form); with r·t = 0.025 as in the thesis example an
  undiscounted exercise value went unnoticed;
- fresh training draws every batch from its own "train" stream; joint training
  uses exactly one simulation per step;
- call without dividends: no early exercise; decision at t = 0 fitted from
  training streams only;
- max-call d = 2, reduced budget: valid lower bound within 1 % of 13.902;
- a fixed set of 2000 paths: in-sample far above, out-of-sample below the
  price.

Marked `slow` for CI time (2026-11-24; `pytest -m slow -k 'not paper_budget'`,
about 30 s): the DOS variants, the fixed-set overfitting test and the call
without dividends. Their properties stay in CI through the default on the same
two-date put and through the LSM tests. Likewise seeds 2 and 3 of the dual
max-call test, the weak-basis dual test and the LSM regression references of
bases (a) and (b) for d = 5.

Slow tests (`pytest -m slow`, local only): paper budget for d = 2, 5, 10; our
interval contains BCJ's point estimate, L within 0.5 % of BCJ's L̂, relative
gap below 1 %. All 13 pass with the published code (rerun 2026-12-18).

## M5 — experiments

**Status: batches 1-3 run (d ≤ 100 and block W, sections 6-9); blocks B
and N run (section 11), blocks A and A2 run (section 12); limitations in
section 13.** Hypotheses H1-H4 are in
`docs/preregistration.md` (2026-11-24), written before any M5 run.

### 0. Common protocol

- Model: symmetric max-call, K = 100, r = 5 %, δ = 10 %, σ = 20 %, ρ = 0,
  T = 3, N = 9, s₀ = 100; d ∈ {2, 5, 10, 20, 50, 100}; seeds 1-5.
  References: d = 2 AB lattice 13.902; d = 5-100 BCJ Table 1 (26.159, 38.337,
  51.668, 69.736, 83.584, point estimates).
- Rules: DOS default (two hidden layers, `fit_dos_fresh`, paper budget
  3000 + d steps × 8192) and LSM with the bases
  (a) polynomial degree 2, (b) compact, (c) sorted, (L3) sorted sigma.
  - (a) has binom(d + 2, 2) functions: 6, 21, 66, 231, 1326, 5151. Run for
    d ≤ 20 only: at d = 50 the design matrix of 5·10⁵ paths is 5.3 GB and one
    dual block of 2·10⁶ inner states 21 GB.
  - (L3) adds v₁, v₂ and v_i·x_j. With equal volatilities v_i = 0.2 is
    constant, so these columns lie in the span of (c) and (L3) gives the same
    fitted values as (c) up to round-off. Run once as a check (d = 10, seed 1),
    not in the grid. Equal only **in the money**: on the regression set
    g = 100(x₁ − 1), so already in (c) the columns g and g² lie in the span of
    1, x₁, x₁² and the design is rank-deficient. `lstsq` returns the
    minimum-norm coefficients, and these extrapolate differently to g = 0.
    Found in the smoke test of `tools/m5_runs.py`: d = 10, 4000 training paths,
    |C_c − C_L3| ≤ 7·10⁻¹² in the money, up to 1.8 out of the money. This has
    no effect on the rule, which never stops out of the money. The check
    therefore compares in-the-money states only. The same collinearity means
    that, for the symmetric max-call, (c) is effectively the cubic polynomial
    in x₁, x₂ with 10 functions, not 12.
- Streams: training "train", basis choice "validation", lower bound
  "evaluation" (4 × 250,000 fresh paths, the same for all rules of a seed, so
  differences are paired), upper bound "outer"/"inner" (AB, 1000 × 1000; the
  same outer paths for all rules of a seed).
- **Which LSM is "LSM".** Per d, the basis with the highest lower bound on
  250,000 validation paths (seed 1), fixed before the evaluation paths are
  touched; if two bases differ by less than 2 SE, the smaller one. All bases
  are reported, the headline comparison uses the selected one. This also
  decides the basis for d = 100 (candidates (b) and (c)).
- **Distances in % of the price.** In the result tables (sections 6-12)
  a number in square brackets is a distance divided by the reference price,
  in %. Reference prices:
  - symmetric: 13.902 (d = 2, AB lattice) and BCJ Table 1 point estimates
    26.159 / 38.337 / 51.668 / 69.736 / 83.584 (d = 5-100);
  - asymmetric: BCJ Table 2 point estimates 19.808 / 37.985 / 104.741 /
    149.779 / 227.886 / 302.765.

  The point estimate is a convention (M0), but as a scale it is exact enough:
  a different scale within the BCJ interval changes no percentage in the
  second decimal. Relative gaps (U − L)/L stay relative to L.
- One thread per run, runs in parallel on the Apple M4 (10 cores, 16 GB), long
  runs with `caffeinate -i` in the background. Times are CPU minutes of one
  thread.
- Import side effect: `tools/m5_runs.py` sets `OMP`, `MKL`, `OPENBLAS` and
  `VECLIB_MAXIMUM_NUM_THREADS` to 1 at import (`setdefault`). DOS results are
  bit-reproducible only at a fixed thread count, so a script that imports
  `m5_runs` after torch can get different DOS bits than one that does not
  (seen in the reference runs for a refactor, 2026-12-08; NumPy parts
  unaffected). Left as is; set the thread count explicitly when comparing.

### 1. Experiment table

| Block | d | Rules | Seeds | Training | Lower bound | Upper bound | Est. time per seed | Est. total |
|-------|---|-------|-------|----------|-------------|-------------|--------------------|------------|
| R: reference tables rerun with `fit_lsm` | put; 2, 5, 10 | LSM (a), (b), (c) | 1 | 200,000 | 5 × 10⁶ pooled | 1000 × 1000 | — | 30 min |
| B: inner bias | 10 | DOS, LSM (c) | 5 | from block P | — | 1000 outer × n_inner ∈ {250, 1000, 4000} | 5 min | 25 min (rules reused from P) |
| P: paper protocol | 2 | DOS fresh; LSM (a)-(c) | 5 | DOS: paper budget; LSM: 500,000 | 10⁶ | 1000 × 1000 | 12 min | 1 h |
| P | 5 | as above | 5 | as above | 10⁶ | 1000 × 1000 | 18 min | 1.5 h |
| P | 10 | as above | 5 | as above | 10⁶ | 1000 × 1000 | 28 min | 2.5 h |
| P | 20 | as above | 5 | as above | 10⁶ | 1000 × 1000 | 50-60 min | 5 h |
| P | 50 | DOS; LSM (b), (c) | 5 | as above | 10⁶ | 1000 × 1000 | 1.7-2.3 h | 10 h |
| P | 100 | DOS; LSM (b), (c) | 5 | as above | 10⁶ | 1000 × 1000 | 3.3-4.5 h | 20 h |
| F: fixed path count | 2-100 | DOS fixed set (`fit_dos`); same set for LSM as in P | 5 | M = 500,000 for both | 10⁶ | 1000 × 1000 (DOS) | 1/4-1/3 of DOS fresh | 12 h |
| W: wall-clock curves | 10, 50 | DOS fresh with 300 / 1000 steps; LSM (c) with 5·10⁴ / 2·10⁵ / 10⁶ paths | 5 | varies | 10⁶ | — | — | 5 h |

Sum: about 55-60 CPU hours. With 8 parallel workers about 8-10 h wall time,
bounded below by the single d = 100 DOS runs (3-4.5 h each) and by memory:
a training set of 5·10⁵ paths at d = 100 is 4 GB (LSM in P, both methods in
F), so at most three such runs in parallel. Proposed batches: (1) R, P and F for
d ≤ 10, B, the (L3) check, timing probe: about 2-3 h; (2) d = 20 and W:
about 3 h; (3) d = 50, 100 overnight.

**How the times are estimated** (uncertain, to be calibrated):

- DOS fresh, measured in the prototype with one thread per run: 8, 13, 21-27
  min for d = 2, 5, 10 (21 min in the depth test). Linear in d this gives 37 /
  85 / 165 min for d = 20 / 50 / 100; scaling with the network cost
  (d + 40)² + (d + 1)(d + 40) instead gives about 35 / 90 / 230 min. Table:
  the range of both.
- DOS fixed set: no simulation and no forward pass through the later networks
  per step, so estimated at a quarter to a third of fresh; not measured.
- LSM fit with 5·10⁵ paths: seconds for (c), about a minute for (b) at
  d = 100, a few minutes for (a) at d = 20 (231 columns).
- AB 1000 × 1000: 20-35 s per rule at d = 10 (reference); scaled with d and
  the network size about 1, 3-5 and 5-10 min at d = 20, 50, 100.
- Step 0 before batch 1: a timing probe (100 training steps of DOS fresh and
  fixed set, one LSM fit and one dual with 100 × 100 paths per d, about 10 min
  in total), to replace these estimates before the long runs.

**Timing probe, measured (2026-11-24, `results/m5_probe.jsonl`).** DOS was
trained with 30 and 90 steps per exercise date. The difference gives the
per-step time, and the rest is overhead; the full run (3000 + d steps) is
extrapolated linearly. Each dual was run with 100 × 100 paths and scaled
× 100. d ≤ 50 ran with 5 processes in parallel, d = 100 alone. Each process
used 1 thread on a machine with 4 performance and 6 efficiency cores, so the
numbers depend on which core a process got. They are projections from short
runs, not measurements of full runs.

| d | DOS fresh, s/step | DOS fresh full | DOS fixed full | P per seed (proj.) | P estimated | F per seed (proj.) |
|---|-------------------|----------------|----------------|--------------------|-------------|--------------------|
| 2 | 0.092 | 4.6 min | 2.3 min | 5 min | 12 min | 2.5 min |
| 5 | 0.151 | 7.6 min | 1.8 min | 8.5 min | 18 min | 2 min |
| 10 | 0.268 | 13.5 min | 2.0 min | 18 min (with B) | 28 min | 2.5 min |
| 20 | 0.353 | 17.8 min | 1.5 min | 22 min | 50-60 min | 2 min |
| 50 | 0.811 | 41 min | 1.8 min | 44 min | 1.7-2.3 h | 3 min |
| 100 | 1.124 | 58 min | 3.4 min | 64 min | 3.3-4.5 h | 6 min |

- All rows lie **below** the estimates, so block F is not cut.
- The time per step grows sublinearly in d: ×4 from d = 10 to 100, not ×10
  and not like the network cost. At these widths the cost of a step is
  mostly fixed overhead, not arithmetic.
- d = 10 is faster than the 21 min of the M4 depth test, which ran 8
  processes in parallel. Under the full load of a batch the probe numbers
  are therefore lower bounds on the wall time.
- DOS on a fixed set costs a tenth or less of fresh, not a quarter to a
  third: a step neither simulates paths nor runs the later networks.
- **Memory:** the d = 100 probe peaked at 11.4 GB resident in one process.
  It held 5·10⁵ training paths (4 GB) and the float32 features of `fit_dos`
  at the same time, and swap grew from 1.9 to 6.6 GB. For batch 3 this
  means: no two d = 100 tasks of block F in parallel. The parallelism
  follows from the free RAM measured right before the batch.

**Local or Colab.** Local. `dos.py` runs on the CPU only (no device handling),
so a Colab GPU would need a code change first, and a Colab CPU is slower than
the M4. d = 100 fits into one night locally. If the probe lies clearly above
these estimates, block F is cut first, to d ∈ {10, 50, 100}; seeds of P and W are dropped only after that.

**Parallelism for batch 3** (d = 50, 100) is planned from the free RAM measured
right before the batch, not from the 16 GB of the machine.

**Caveat for all results at d ≥ 50:** the inner-simulation bias of the upper
bound is measured at d = 10 only (block B). Upper bounds and gaps for d = 20,
50, 100 carry an inner bias of unknown size; the reported U is still a valid
upper bound in expectation (biased high), but its distance to BCJ's Û (J =
16,384 inner paths) cannot be split into rule quality and inner bias.

### 2. Fixed path count vs. fixed wall-clock budget

- **Fixed path count (block F).** Both methods see the same M = 5·10⁵ training
  paths: LSM by regression, DOS by `fit_dos` (mini-batches of 8192 from the
  fixed set, 3000 + d steps). This is the fair "same data" comparison; the
  paper-style DOS of block P sees about 2.5·10⁷ fresh paths per date.
- **Fixed wall-clock (block W).** A single budget is not meaningful: LSM fits
  in seconds to minutes, DOS needs hours. At DOS's budget LSM is limited by
  memory (16 GB: about 10⁶ paths at d = 100), not by time; at LSM's budget DOS
  gets a few dozen steps. So block W measures value against CPU time for both
  methods (DOS: 300, 1000, 3000 + d steps; LSM: 5·10⁴ to 10⁶ paths, plus the
  P runs), and the comparison at a given budget is read off the two curves.
  Using DOS's budget for a larger LSM basis would be a new hypothesis and is
  not part of this plan.

### 3. Inner-simulation bias at d = 10 (block B)

Same rule, same 1000 outer paths (seed fixed), n_inner ∈ {250, 1000, 4000}.
Model gap(n) = Δ + c/n, fitted by weighted least squares (weights 1/se²) on
the three points; the third point tests the 1/n form (residual against its
SE). Paired outer paths make the differences between the three gaps much more
precise than the gaps themselves; their SE comes from the per-path gaps.
Output: c, Δ and the bias c/1000 at our standard n_inner, for DOS and LSM (c),
and the bias at BCJ's J = 16,384 for comparison with their Û. The estimator
gets a unit test against a hand-computed example.

### 4. Reruns with `fit_lsm` (block R)

M2 section 3 (`LSM_MEASURED`), M3 section 5 and the LSM column of M4 section 6
were measured with the prototype's `fit_lsm`. Rerun with the same protocol. The prototype does not record the seeds behind these tables (they
predate the stream roles; one earlier version used "seed 1000"), so the rerun
uses this repo's streams (training `stream(1, "train")`, evaluation
`stream(1, "evaluation", j)`, j = 0..4, dual seed 1) and the comparison is
statistical: agreement within 3·√(se² + se_ref²) per entry. No bitwise
comparison with the prototype. The tables are then
replaced, with a note on any difference.

### 5. Outputs

`tools/m5_runs.py` (one task per (block, d, seed), JSON lines, restartable),
`results/m5_*.jsonl`, a summary script for the tables; results and their
reading in this section; each block's hypotheses checked against the preregistration
entry, failures reported as such.

### 6. Batch 1 results (2026-11-24, `results/m5.jsonl`)

Batch 1 covers P and F for d ∈ {2, 5, 10} (5 seeds each), R, B at d = 10,
and the L3 check: 35 tasks, 8 processes. Means are over the 5 seeds. "seed-se"
is the standard deviation over seeds divided by √5, so it includes training
and evaluation noise. Per-seed SEs are in the jsonl.

**Run conditions.** The machine slept from 17:51 to 18:36 (`pmset -g log`,
clamshell sleep plus short DarkWakes). The 8 tasks that started first (P,
d = 5 seeds 1-3 and d = 10 seeds 1-5) ran across this pause, and their rows
carry no `t_start_wall`. Their wall times are excluded from every timing
statement. The pause does not affect values: random numbers come from fixed
streams.

**Timings under load** (rows with `slept = False`; CPU time ≈ wall time):

| d | P measured | P probe projection | F measured | F probe projection |
|---|------------|--------------------|------------|--------------------|
| 2 | 11.5-12.2 min | 5 min | 5.0-5.3 min | 2.5 min |
| 5 | 18.3-18.6 min | 8.5 min | 5.7-6.1 min | 2 min |
| 10 | (slept) | 18 min | 6.8-7.1 min | 2.5 min |

- With 8 processes, each task needs 2.1-2.5 times the probe projection, and
  CPU time grows by the same factor, so this is no waiting time.
- Probable cause: more processes on efficiency cores and shared caches and
  memory bandwidth. This is not verified.
- The original estimates (12 / 18 / 28 min for P) were about right; the
  probe was too optimistic.
- Consequence for block W: CPU time is also load dependent. W is compared
  within one batch and over seeds only.

**R: reference tables rerun with `fit_lsm`** (seed 1, new streams,
so the training and evaluation paths differ from those of the prototype):

| Case | (a) | (b) | (c) | reference (a) / (b) / (c) |
|------|-----|-----|-----|---------------------------|
| put S = 36, degree 2 / 3 | 4.456 (0.005) / 4.470 (0.005) | — | — | 4.467 / 4.479 |
| max-call d = 2 | 13.860 (0.007) | 13.704 (0.007) | 13.891 (0.007) | 13.853 / 13.692 / 13.890 |
| max-call d = 5 | 25.929 (0.008) | 25.871 (0.009) | 26.101 (0.009) | 25.926 / 25.871 / 26.108 |
| max-call d = 10 | 37.963 (0.009) | 38.094 (0.010) | 38.313 (0.010) | 37.947 / 38.072 / 38.286 |

- The largest deviation, measured with evaluation noise only, is 2.0 SE
  ((c), d = 10: +0.027, combined SE 0.014).
- A comparison of two independent fits must also include the training
  variance. Block P gives a seed sd of 0.016 for (c) at d = 10, so the
  combined SE is ≈ 0.027 and the deviation 1.0 SE.
- Gaps (1000 × 1000) agree with the reference table to within 1.6 SE
  (largest: (c) d = 5, 0.091 vs. 0.074, combined SE 0.011).
- `fit_lsm` reproduces the prototype tables statistically.

**P: paper protocol, lower bounds L, gaps and U = L + gap** (5 seeds):

| d | rule | L (seed-se) | gap | U | (U − L)/L |
|---|------|-------------|-----|---|-----------|
| 2 | DOS | 13.906 (0.007) | 0.024 | 13.929 | 0.17 % |
| 2 | LSM (a) / (b) / (c) | 13.862 / 13.703 / 13.893 | 0.108 / 0.248 / 0.033 | 13.970 / 13.951 / 13.926 | 0.78 / 1.81 / 0.24 % |
| 5 | DOS | 26.142 (0.012) | 0.046 | 26.188 | 0.18 % |
| 5 | LSM (a) / (b) / (c) | 25.928 / 25.870 / 26.106 | 0.288 / 0.352 / 0.079 | 26.216 / 26.222 / 26.185 | 1.11 / 1.36 / 0.30 % |
| 10 | DOS | 38.285 (0.008) | 0.126 | 38.411 | 0.33 % |
| 10 | LSM (a) / (b) / (c) | 37.965 / 38.081 / 38.300 | 0.480 / 0.361 / 0.104 | 38.444 / 38.442 / 38.404 | 1.26 / 0.95 / 0.27 % |

Paired differences DOS − LSM on the common evaluation paths (mean over
seeds, seed-se):

| d | DOS − (a) | DOS − (b) | DOS − (c) | sign of DOS − (c) per seed |
|---|-----------|-----------|-----------|----------------------------|
| 2 | +0.044 (0.001) [+0.31 %] | +0.202 (0.002) [+1.46 %] | +0.012 (0.0004) [+0.09 %] | + in 5 of 5 (per-seed SE ≈ 0.003) |
| 5 | +0.214 (0.003) [+0.82 %] | +0.271 (0.004) [+1.04 %] | +0.035 (0.002) [+0.14 %] | + in 5 of 5 (≈ 0.006) |
| 10 | +0.320 (0.006) [+0.83 %] | +0.204 (0.003) [+0.53 %] | −0.015 (0.004) [−0.04 %] | − in 5 of 5 (≈ 0.0075) |

- Against BCJ Table 1: d = 2 and 5 lie inside BCJ's CI (13.906 in [13.880,
  13.910], 26.142 in [26.138, 26.174]). At d = 10, 38.285 lies below BCJ's
  lower end 38.300, as in M4 (depth test, configuration B: 38.288).
- d = 2 is consistent with the lattice value 13.902: L = 13.906 is 0.5 SE
  above it, and U = 13.929 lies above it.
- The minimum per-path gap over all rules and seeds is −1.4·10⁻¹⁴, which is
  round-off; G ≥ 0 holds.
- All rules continue at t = 0.

**Basis choice (seed 1, validation paths).** The plan says "if two bases differ by less than 2 SE, the
smaller one" and does not say which SE.

| d | best on validation | difference to the runner-up | paired SE | unpaired SE |
|---|--------------------|-----------------------------|-----------|-------------|
| 2 | (c) 13.863 | (c) − (a) = 0.030 [0.22 %] | 0.008 | 0.042 |
| 5 | (c) 26.078 | (c) − (a) = 0.133 [0.51 %] | 0.016 | 0.054 |
| 10 | (c) 38.291 | (c) − (b) = 0.220 [0.57 %] | 0.018 | 0.063 |

- d = 5 and 10: (c) under every reading.
- d = 2: (c) if the SE of the paired difference is meant (3.6 SE). If the
  SEs of the single estimates are meant, (a) is chosen: 6 functions against
  12, and 0.030 < 2 × 0.042.
- **Decision (2026-11-24): the SE of the paired difference.** Only
  that is the SE of a difference. Hence (c) at d = 2, 5, 10, and the
  headline comparison is DOS − (c). The decision was taken after the
  evaluation results were visible. With the other reading the headline at
  d = 2 would be DOS − (a) = +0.044 instead of +0.012; both are in the
  table above. For d ≥ 20 the rule is now fixed before the runs: paired
  differences on the validation paths, the smaller basis if the difference
  is below 2 paired SE.

**B: inner-simulation bias at d = 10** (GLS on n_inner ∈ {250, 1000, 4000},
the same 1000 outer paths per seed, `dual.inner_bias_from_paths`):

| rule | c (seed mean, sd) | c (inverse-variance pooled) | bias c/1000 | Δ = gap(∞) (mean) | bias at J = 16,384 |
|------|-------------------|-----------------------------|-------------|-------------------|--------------------|
| DOS | 29.2 (3.9) | 29.0 (1.6) | 0.029 [0.08 %] | 0.094 [0.25 %] | 0.0018 |
| LSM (c) | 27.3 (4.7) | 26.7 (1.4) | 0.027 [0.07 %] | 0.072 [0.19 %] | 0.0016 |

- H3 (c of order 10-50) holds. At n_inner = 1000 the inner bias is about
  22-23 % of the gap.
- Bias-corrected U at d = 10: DOS 38.285 + 0.094 = 38.379; LSM (c)
  38.300 + 0.072 = 38.372.
- The difference to BCJ's Û = 38.353 (bias ≈ 0.002 at their J) shrinks from
  0.06 to 0.02-0.03.
- Test of the 1/n form: χ² values per fit (1 df) are 0.04-5.44, with a sum
  of 18.6 over 10 fits (p ≈ 0.05). The fits are not independent, since DOS
  and LSM of one seed share the outer paths.
- Mean ratio of the drops (250→1000)/(1000→4000): 3.5 (DOS) and 3.0
  (LSM (c)) against 4 for an exact 1/n. This suggests slightly slower decay,
  roughly n^−0.8 to n^−0.9; the evidence is weak.
- c/n is a usable first-order correction. Extrapolations to large J are
  uncertain at the level of a few 0.001.

**F: fixed path count** (DOS `fit_dos` on the same 5·10⁵ training paths as
LSM; LSM (c) is identical to P, bit for bit):

| d | DOS fixed L | in-sample | fresh − fixed | DOS fixed − LSM (c) (seed-se) | gap DOS fixed |
|---|-------------|-----------|---------------|-------------------------------|---------------|
| 2 | 13.898 | 13.901 | +0.008 [+0.06 %] | +0.004 (0.0015) [+0.03 %] | 0.029 |
| 5 | 26.113 | 26.260 | +0.029 [+0.11 %] | +0.006 (0.003) [+0.02 %] | 0.074 |
| 10 | 38.211 | 38.578 | +0.074 [+0.19 %] | −0.090 (0.006) [−0.23 %] | 0.225 |

- H4 holds so far: the loss from the fixed set grows with d, and the
  in-sample value overstates the value by 0.37 at d = 10, which is
  memorisation.
- At equal path count, DOS is ahead of LSM (c) by 0.004-0.006 at d = 2 and
  5 and behind by 0.090 at d = 10.

**L3 check** (d = 10, seed 1, 5·10⁵ training paths): in the money,
max |C_c − C_L3| = 2.7·10⁻¹², with 0 different decisions on 10⁵ × 8 states.
The lower bounds are identical. (L3) = (c) is confirmed.

**Hypotheses H1-H4 (preregistration, 2026-11-24) after batch 1:**

- H1: DOS > (a) and (b) at d = 2, 5, 10, as expected. DOS < (c) at d = 10,
  as expected.
- H2: relative gaps as expected (DOS 0.17 / 0.18 / 0.33 %, LSM (c) 0.24 /
  0.30 / 0.27 %).
- H3: as expected.
- H4: as expected so far.
- d ≥ 20 is still open.

### 7. Batch 2 results (2026-11-24, `results/m5.jsonl`, `results/m5_w.jsonl`)

Batch 2 covers P and F at d = 20 and block W at d = 10, 50, with 5 seeds
each: 20 tasks in two parallel invocations with 5 and 4 processes. No task
slept, and none was lost. Notation as in section 6.

**Run conditions.** From about 20:25 to 20:50 the memory pressure was
high: kernel level 2 for several minutes, swap 6-13 GB, swap-ins of up to
5 GB in 20 s. Three P tasks were in their evaluation/dual phase (about 4 GB
each), which `--heavy` did not cover. On top came a desktop VM
(4 GB resident, 6 GB compressed).

- No task was killed: there is no `memorystatus` line in the kernel log,
  and every finished worker has its row.
- Values are not affected, since all random numbers come from fixed streams.
- Wall and CPU times of these tasks are load dependent; see W below.
- `max_rss_gb` (ru_maxrss) counts resident pages only and is too low under
  compression. F at d = 20 shows 2.7-3.5 GB for the seeds that ran under
  pressure and 5.1-5.3 GB for the two that ran later. For memory planning
  only values measured without pressure count: P d = 20 5.4 GB, F d = 20
  5.3 GB, W d = 50 with 10⁶ paths 8.4 GB, d = 100 probe 11.4 GB.

**P at d = 20** (paper protocol):

| rule | L (seed-se) | gap | U | (U − L)/L |
|------|-------------|-----|---|-----------|
| DOS | 51.506 (0.008) | 0.300 | 51.806 | 0.58 % |
| LSM (a) | 51.152 (0.009) | 0.657 | 51.809 | 1.28 % |
| LSM (b) | 51.499 (0.010) | 0.314 | 51.813 | 0.61 % |
| LSM (c) | 51.699 (0.009) | 0.093 | 51.791 | 0.18 % |

Paired differences (mean over seeds, seed-se; per-seed SE in brackets):

- DOS − (a) = +0.354 (0.001), + in 5 of 5 seeds (≈ 0.011).
- DOS − (b) = +0.007 (0.006), signs + + − − +, each within 1.6 per-seed SE
  (≈ 0.008).
- DOS − (c) = −0.192 (0.002), − in 5 of 5 seeds (≈ 0.009).

Further points:

- **Basis choice** (paired rule, fixed before the run): (c) is best on the
  validation paths in all 5 seeds. (c) − (b) = 0.17-0.24 with paired SE
  0.018, and (c) − (a) = 0.51-0.56 with paired SE 0.022. (c) is also the
  smallest basis (12 functions against 23 and 231), so the choice is (c)
  under every reading. Headline: DOS − (c) = −0.192.
- **Against BCJ Table 1** (d = 20: L̂ 51.571, Û 51.765, CI [51.549,
  51.803]; `docs/benchmarks.md`):
  - Our DOS (51.506) is 0.065 below BCJ's DOS lower bound. BCJ's SE is
    ≈ 0.011 from the CI; with our seed-se 0.008 the difference is about
    4-5 SE. At d = 10 the shortfall was 0.036 (38.285 vs. 38.321).
  - The shortfall grows with d. Probable causes are the choices not fixed
    by BCJ (section M4.3, e.g. batch-norm placement). This is not verified.
  - LSM (c) has L = 51.699 > BCJ's L̂. This is consistent, since 51.699 <
    BCJ's Û 51.765 and < our U(c) 51.791.
  - With both sources the price lies in about [51.70, 51.77]. Our U
    includes the inner bias, which at d = 10 was ≈ 0.03 at n_inner = 1000
    (block B); it is not measured at d = 20.
- G ≥ 0: the smallest per-path gap is −1.4·10⁻¹⁴, which is round-off.
- All rules continue at t = 0.
- **Times** (load: 9 processes, part of it under memory pressure):
  - P: 59-88 min wall; `t_fit_dos` 47-50 min, against the probe's 17.8 min
    (2.6-2.8×); waiting for `--heavy` 0-8 min.
  - LSM fits: (a) 121 s (231 functions), (b) 8 s, (c) 7 s.

**F at d = 20** (DOS `fit_dos` on the fixed 5·10⁵ training paths):

- DOS fixed L = 51.408 (seed-se 0.007), in-sample 52.212, gap 0.410.
- Fresh − fixed = +0.098 (seed-se 0.003), per seed 0.090-0.106. The series
  over d = 2 / 5 / 10 / 20 is +0.008 / +0.029 / +0.074 / +0.098.
- The in-sample value overstates the evaluation value by 0.80, against 0.37
  at d = 10. Memorisation grows with d.
- DOS fixed − LSM (c) = −0.290 (0.004), − in 5 of 5 seeds.
- LSM (c) is identical to P bit for bit in all seeds.

**W: value against CPU time** (CPU seconds of the fitting process; lower
bounds on the common evaluation paths; differences paired, seed-se):

| d | rule | L (seed-se) | CPU fit | DOS 1000 − rule |
|---|------|-------------|---------|-----------------|
| 10 | DOS 300 steps | 38.142 (0.010) | 198 s (181-207) | +0.077 (0.003) [+0.20 %] |
| 10 | DOS 1000 steps | 38.219 (0.010) | 657 s (614-693) | — |
| 10 | LSM (c), 5·10⁴ / 2·10⁵ / 10⁶ paths | 38.292 / 38.298 / 38.301 | 0.6 / 2.7 / 19 s | −0.073 / −0.079 / −0.082 [−0.19 / −0.21 / −0.21 %] |
| 50 | DOS 300 steps | 69.388 (0.020) | 500 s (464-644) | +0.054 (0.020) [+0.08 %] |
| 50 | DOS 1000 steps | 69.442 (0.014) | 1933 s (1763-1980) | — |
| 50 | LSM (c), 5·10⁴ / 2·10⁵ / 10⁶ paths | 69.849 / 69.852 / 69.854 | 1.2 / 4.9 / 30 s | −0.408 / −0.411 / −0.412 [−0.59 / −0.59 / −0.59 %] |

- On this max-call, LSM (c) with 5·10⁴ paths and about 1 s of CPU time beats
  DOS with 1000 steps and 11-32 min of CPU time. The margin is 0.07 at
  d = 10 and 0.41 at d = 50.
- For DOS, the paper budget (3000 + d steps) is still worth +0.066 over 1000
  steps at d = 10 (P: 38.285). At d = 50 this follows from batch 3.
- **LSM (c) at d = 50** (69.85) lies above BCJ's L̂ 69.582 and below BCJ's
  Û 69.889. A lower bound above Û would point to an error. Our own U at
  d = 50 follows in batch 3 and has to come out ≥ 69.85.
- **CPU times are load dependent.** The LSM fit with 10⁶ paths took
  13-23 s at d = 10 and 20-38 s at d = 50. Seed 5, which ran last after the
  pressure had gone, is the fastest at both d (13.4 s and 20.5 s).
  - Probable cause: decompressing compressed pages counts as system time of
    the process, plus efficiency cores and shared memory bandwidth. This is
    not verified.
  - The spread is a factor ≤ 2 and does not change the conclusion. Even
    the cheapest DOS (300 steps) needs 10-17 times the CPU time of the most
    expensive LSM fit (10⁶ paths), and LSM is higher in every pair.

**Hypotheses after batch 2 (d = 20):**

- H1: DOS is not higher than (c) at d = 20 (−0.19), as expected. Higher than
  (a), as expected.
  - Against (b) the expectation "DOS higher" is **not confirmed** at d = 20:
    +0.007 ± 0.006, signs 3:2.
  - (b) improves with d relative to (a). Its compact features (sorted
    assets, mean) are close to what a symmetric max-call needs.
- H2: DOS 0.58 % lies in the expected 0.5-0.8 %. LSM (c) 0.18 % lies below
  the expected 0.3-0.6 %, i.e. better than expected. (a) grows to 1.28 % and
  (b) shrinks to 0.61 %, as expected. The better rule is below 1 %.
- H3: measured at d = 10 only (section 6).
- H4: as expected. Fresh − fixed grows to +0.098 at d = 20.

### 8. Batch 3 plan (d = 50, 100; P and F, 5 seeds)

Decided on 2026-11-24:

- `--heavy` now covers the evaluation, validation and dual phases as well.
- d = 100 runs with `--jobs 1`, with no other heavy task in parallel.
- The desktop application that holds the 4 GB VM is closed during the runs,
  and batch 3 is started from a plain terminal.

**Changes to `tools/m5_runs.py` since batch 2:**

1. `_heavy` around `_validation`, `_lower_bounds` and `_gap`. Times inside
   (`t_eval`, `t_dual_*`) start after the slot is acquired. `_heavy` is
   re-entrant within a process.
2. **Lost tasks.**
   - Mechanism: `multiprocessing.Pool` waits forever for the result of a
     worker that is killed from outside. Each task therefore writes a start
     marker `<out>.running/<pid>.json`. If its process is gone and its
     result has not come within 60 s, the task is submitted again, at most
     2 runs in all.
   - Slots of killed workers: a semaphore is not released when its holder
     dies, so a flag `<pid>.heavy` marks a held slot and the main process
     releases it.
   - Smoke test: a worker was killed with SIGKILL inside its heavy phase.
     The slot was released, the task was rescheduled, all 4 rows were
     written, and the rescheduled row is identical in all 46 value fields to
     an undisturbed run.
   - Untested and accepted: a kill in the microseconds between acquiring
     the slot and writing the flag would leave the slot taken; a kill
     between releasing it and removing the flag costs one extra slot, never
     a deadlock.

**Memory** (16 GB; about 12 GB usable with the app closed; peaks measured
without pressure):

- d = 50: one heavy phase ≤ 6 GB (F with fixed set; estimated as half of the
  11.4 GB d = 100 probe) plus 3 DOS-fresh processes at ≤ 1 GB → ≤ 9 GB.
- d = 100: one process, peak ≈ 11.4 GB (probe).

**Commands and expected times:**

1. d = 50: `--blocks P F --dims 50 --seeds 5 --jobs 4 --heavy 1`.
   - P: DOS fresh 41 min in the probe, at 4 processes probably 50-60 min.
     With the rest of the task about 60-70 min per seed.
   - F: about 6 min per seed, serial by `--heavy`.
   - In all about 2-2.5 h.
2. d = 100: `--blocks P F --dims 100 --seeds 5 --jobs 1`.
   - P: about 65 min per seed (probe: DOS fresh 58 min, LSM 33 s, dual
     about 4 min).
   - F: about 6 min per seed.
   - In all about 6 h.
3. Both under one `caffeinate -i -s` (Mac on mains power, lid open), in
   order, appending to `results/m5.jsonl`.

**Caveat for every result at d ≥ 50:** the bias of the inner simulation is
measured only at d = 10 (block B: c ≈ 27-29, ≈ 0.03 at n_inner = 1000).
Upper bounds and gaps at d = 50, 100 contain an inner bias of unknown size.

### 9. Batch 3 results (2026-11-24/25, `results/m5.jsonl`)

Batch 3 covers P and F at d = 50 (`--jobs 4 --heavy 1`) and at d = 100
(`--jobs 1`), with 5 seeds each. It was started from a terminal with other
memory-heavy applications closed and ran from 21:08 to 04:34. It produced 20 tasks; none
slept (`sleep_s` ≤ 0.035 s) and none was lost. The memory pressure stayed
normal.

**P at d = 50 and 100** (5 seeds; seed-se; per-seed SE of L ≈ 0.024):

| d | rule | L (seed-se) | gap | U | (U − L)/L |
|---|------|-------------|-----|---|-----------|
| 50 | DOS | 69.473 (0.016) | 0.499 | 69.972 | 0.72 % |
| 50 | LSM (b) | 69.682 (0.005) | 0.255 | 69.937 | 0.37 % |
| 50 | LSM (c) | 69.853 (0.010) | 0.071 | 69.925 | 0.10 % |
| 100 | DOS | 83.300 (0.028) | 0.528 | 83.828 | 0.63 % |
| 100 | LSM (b) | 83.581 (0.019) | 0.251 | 83.832 | 0.30 % |
| 100 | LSM (c) | 83.729 (0.017) | 0.066 | 83.795 | 0.08 % |

Paired differences:

- d = 50: DOS − (c) = −0.380 (0.010); DOS − (b) = −0.209 (0.011).
- d = 100: DOS − (c) = −0.428 (0.018); DOS − (b) = −0.280 (0.017).
- All four are negative in 5 of 5 seeds; the per-seed SE is ≈ 0.009-0.010.

Further points:

- **Basis choice** (paired rule): (c) is best on the validation paths in
  every seed. (c) − (b) = 0.16-0.21 (d = 50) and 0.14-0.17 (d = 100) with
  paired SE ≈ 0.017; (c) is the smaller basis (12 against d + 3 functions).
  Headline: DOS − (c).
- G ≥ 0: the smallest per-path gap is −7.1·10⁻¹⁵, which is round-off.
- All rules continue at t = 0.
- **Times:**
  - d = 50 (4 processes): `t_fit_dos` 49 min, against 41 min in the probe;
    the last seed ran nearly alone and took 34 min. P took 39-65 min and F
    6-15 min, including up to 13 min waiting for `--heavy`.
  - d = 100 (one process): P 64.0-64.1 min (`t_fit_dos` 58.0 min, LSM (b)
    22 s, (c) 12 s, evaluation 50 s, dual 69-92 s per rule) and F 6.4 min,
    as planned.
- **Memory** (without pressure): peaks of 8.7 GB for P and 9.9 GB for F at
  d = 50, and 11.7 GB for P and 12.3 GB for F at d = 100. The F peak at
  d = 100 is above the probe's 11.4 GB.

**Against BCJ Table 1** (checked again in the PDF, text layer of p. 16, on
2026-11-25):

| d | BCJ L̂ | BCJ Û | σ(L̂) from CI | L(c) − BCJ L̂ | BCJ Û − L(c) | our DOS − BCJ L̂ |
|---|-------|-------|---------------|---------------|---------------|-----------------|
| 10 | 38.321 | 38.353 | 0.011 | −0.021 [−0.05 %] | +0.053 [+0.14 %] | −0.036 [−0.09 %] |
| 20 | 51.571 | 51.765 | 0.011 | +0.128 (9 SE) [+0.25 %] | +0.066 [+0.13 %] | −0.065 (4.8 SE) [−0.13 %] |
| 50 | 69.582 | 69.889 | 0.011 | +0.271 (18 SE) [+0.39 %] | +0.036 [+0.05 %] | −0.109 (5.6 SE) [−0.16 %] |
| 100 | 83.380 | 83.787 | 0.012 | +0.349 (17 SE) [+0.42 %] | +0.058 [+0.07 %] | −0.080 (2.6 SE) [−0.10 %] |

σ(L̂) = (L̂ − lower end of the CI)/1.96. The SE of a difference combines it
with our seed-se. Consequences:

- **From d = 20 on, LSM (c) lies far above BCJ's published DOS lower
  bound** (+0.13 / +0.27 / +0.35, 9-18 SE). Both are unbiased estimates of
  the value of their stopping rule on independent paths. So the (c) rule is
  worth more than BCJ's trained DOS rule, not only more than ours.
- The DOS − (c) shortfall is therefore not caused by our DOS
  implementation alone. Our implementation explains only 0.04-0.11 of the
  0.19-0.43.
- **Consistency:** L(c) < BCJ Û at every d (by 0.04-0.07; the largest
  single seed at d = 50 is 69.878 < 69.889). Our U(c) ≥ L(c) at every d.
- At d = 100 our U(c) = 83.795 lies 0.008 above BCJ's Û, which was
  computed with 16,384 inner paths. Our 1000 inner paths add an inner bias
  that is measured only at d = 10 (≈ 0.03 there).
- A plausible bracket for the price is [L(c), min(U(c), BCJ Û)]:
  [69.85, 69.89] at d = 50 and [83.73, 83.79] at d = 100.

**F at d = 50 and 100:**

| d | DOS fixed L | in-sample | gap | fresh − fixed | DOS fixed − (c) |
|---|-------------|-----------|-----|---------------|-----------------|
| 50 | 69.295 (0.009) | 70.931 | 0.686 | +0.178 (0.010) [+0.26 %] | −0.558 (0.008) [−0.80 %] |
| 100 | 83.027 (0.026) | 85.298 | 0.802 | +0.274 (0.009) [+0.33 %] | −0.702 (0.014) [−0.84 %] |

- Fresh − fixed over d = 2 / 5 / 10 / 20 / 50 / 100: +0.008 / +0.029 /
  +0.074 / +0.098 / +0.178 / +0.274.
- The in-sample overstatement grows to 1.64 (d = 50) and 2.27 (d = 100).
- LSM (c) is identical to P bit for bit.

**DOS − LSM over d** (P, seed-se; relative to L(c)):

| d | 2 | 5 | 10 | 20 | 50 | 100 |
|---|---|---|----|----|----|-----|
| DOS − (c) | +0.012 | +0.035 | −0.015 | −0.192 | −0.380 | −0.428 |
| [% of price] | +0.09 % | +0.14 % | −0.04 % | −0.37 % | −0.54 % | −0.51 % |
| DOS − (b) | +0.202 | +0.271 | +0.204 | +0.007 | −0.209 | −0.280 |
| [% of price] | +1.46 % | +1.04 % | +0.53 % | +0.01 % | −0.30 % | −0.34 % |

**Hypotheses after batch 3:**

- **H1 refuted at d = 50, 100.**
  - H1 expected DOS at most equal to (c) there (|DOS − (c)| < 0.1 % of the
    price). Measured: DOS is 0.38 and 0.43 below, which is 0.54 % and
    0.51 %, at 24-38 seed-se.
  - The distance in absolute terms grows with d (0.19 → 0.38 → 0.43).
    Relative to the price it grows up to d = 50 and then stays at about
    0.5 %.
  - The second part of H1 (DOS above the bases (a) and (b) at every d;
    H1 called them "generic", but (b) is not, see M2.2) also
    fails against (b): equal at d = 20, below at d = 50 and 100 (−0.21,
    −0.28).
  - The refutation does not depend on our DOS implementation: (c) lies
    0.27 / 0.35 above BCJ's own DOS L̂.
  - Scope: this holds for the symmetric max-call, whose continuation value
    depends mostly on the top order statistics that (c) receives directly.
    It is not a statement about DOS against LSM in general; the asymmetric
    case (BCJ Table 2) is the natural test.
- H2: DOS 0.72 / 0.63 % lies in the expected 0.5-0.8 %. LSM (c) 0.10 / 0.08 %
  lies below the expected 0.3-0.6 %, i.e. better than expected. The better
  rule is below 1 % at every d.
- H3: measured at d = 10 (section 6) and, after batch 3, at d = 100 for
  seed 1 (block B, section 11). The extrapolation first written here (DOS
  gaps of ≈ 0.5 contain ≈ 0.1 of inner bias, if the bias is ≈ 25 % of the
  gap as at d = 10) is **wrong**. At d = 100 the DOS bias at n_inner = 1000
  is 0.023 (≈ 4 % of the gap), and the LSM (c) bias is 0.018 (≈ 23 %). The
  inner bias at d = 50 remains unmeasured.
- H4: as expected. Fresh − fixed grows monotonically to +0.274, and the
  fixed-set DOS is 0.70 below LSM (c) at d = 100.

### 10. Follow-up blocks B, N, A (plan, 2026-11-25, before the runs)

Decided after batch 3. All three run with the protocol of block P
(same streams, sizes and settings); code in `tools/m5_runs.py`.
Long runs start from a frozen copy `.run/<commit>/` so that later edits of
the runner do not reach workers that start later; each worker imports the
script anew.

- **B at d = 100, seed 1: inner bias for LSM (c) and DOS.**
  - Both rules are refitted as in P. They are deterministic, so the gaps at
    1000 inner paths must reproduce the P row bit for bit; this doubles as a
    reproducibility check.
  - Gaps for n_inner ∈ {250, 1000, 4000} on the same 1000 outer paths, with
    the GLS fit gap(n) = Δ + c/n (`dual.inner_bias_from_paths`).
  - Precision: with one seed the bias at n = 1000 is known to about ±0.004
    (from block B at d = 10). Expected time ≈ 85 min.
- **N at d = 20, 50, seeds 1-3: DOS with `batch_norm_io` (D2) against the
  default (D1).**
  - Both are refitted with the paper budget on the same evaluation and outer
    paths. D1 must reproduce `low_dos` of P bit for bit, so D1 − D2 is a
    properly paired difference.
  - Question: does D2 close the shortfall to BCJ's L̂ (0.065 at d = 20,
    0.109 at d = 50)? At d = 10 the prototype had D2 − D1 = +0.047, which
    reproduced BCJ's L̂.
  - **The M5 headline stays D1** (fixed before the run). D2 is reported as a
    sensitivity analysis.
  - H1 would change only if D2 gained more than L(c) − BCJ L̂ = 0.27 / 0.35,
    which is implausible.
  - Expected time ≈ 105 min (d = 50) and ≈ 47 min (d = 20) per task.
- **Wall time:** B and N in one invocation with `--jobs 4 --heavy 1`,
  about 2.5 h.
- **A (asymmetric max-call, BCJ Table 2, s₀ = 100):**
  - Grid: d = 2, 5, 10, 20, 50, 100, 5 seeds.
  - Rules: LSM (b), (c), L3 and DOS D1, plus D2 (`batch_norm_io`) for
    d ≤ 20 (decided after N; reading rule in the preregistration, 2026-11-25).
    Paired differences against both D1 and D2.
  - The basis is chosen by the paired validation rule. Basis sizes are
    recorded per row (`n_basis`; (b) has d + 3 functions, (c) 12, L3 18).
  - Hypotheses HA1-HA4 are in `docs/preregistration.md` (2026-11-25), written
    before the code.
  - Plausibility check before the runs (LSM on 2·10⁵ paths, 4·10⁵
    evaluation paths, 300 × 300 dual):
    - d = 2: L3 L = 19.765 (0.050), U = 19.992.
    - d = 5: L3 L = 37.713 (0.060), U = 38.181.
    - Against BCJ L̂ / Û 19.802 / 19.813 and 37.976 / 37.995, and against
      the prototype's L3 means 19.733 and 37.769: consistent.
  - Expected time: d ≤ 50 at 4 processes about 3 h, d = 100 alone about
    5.5 h, so one night.

### 11. Results of blocks B (d = 100) and N (2026-11-25, `results/m5_followup.jsonl`)

Run from a frozen copy of the code, 16:24-18:55,
`--jobs 4 --heavy 1`. It produced 7 tasks; none slept (`sleep_s` ≤ 0.047 s)
and none was lost.

**Reproducibility:** in all 7 tasks the refitted DOS default and LSM (c)
reproduce the rows of block P bit for bit: the lower bounds in N, and the
gaps at n_inner = 1000 in B and N.

**B: inner bias at d = 100, seed 1** (same 1000 outer paths; GLS
gap(n) = Δ + c/n; SE in brackets):

| rule | gap(250) | gap(1000) | gap(4000) | Δ | c | bias at 1000 | χ² (1 df) |
|------|----------|-----------|-----------|---|---|--------------|-----------|
| LSM (c) | 0.123 | 0.079 | 0.058 | 0.053 (0.008) [0.06 %] | 18.0 (3.3) | 0.018 (0.003) [0.02 %] | 1.39 |
| DOS | 0.638 | 0.560 | 0.550 | 0.542 (0.048) [0.65 %] | 23.1 (5.2) | 0.023 (0.005) [0.03 %] | 0.49 |

- c at d = 100 (18, 23) is not larger than at d = 10 (27, 29; section 6).
  At n_inner = 1000 the inner bias is about 0.02 in both cases.
- **DOS:** the bias is 4 % of the gap. The DOS gap of ≈ 0.54 at d = 100 is
  sub-optimality of the rule, not simulation bias.
- **LSM (c):** the bias is 23 % of the gap, as at d = 10.
  - The decay looks slower than 1/n: the ratio of the drops
    (250→1000)/(1000→4000) is 2.1, against 4 for an exact 1/n. A power law
    with this ratio has exponent log 2.1 / log 4 ≈ 0.55.
  - Under n^−0.55 the bias at 1000 would be ≈ 0.04 and Δ ≈ 0.04 instead
    of 0.053. This is an exploratory calculation on one seed.
  - χ² = 1.39 does not reject the 1/n form. Both readings are reported. At
    d = 10 the ratios were 3.0-3.5 (section 6).
- Bias-corrected U(c) at d = 100 (mean over the five P seeds minus 0.018):
  ≈ 83.78, against BCJ Û 83.787. Together with L(c) = 83.729 the price lies
  in about [83.73, 83.78].

**N: DOS with `batch_norm_io` (D2) against the default (D1)**, seeds 1-3,
paired on the evaluation paths of P (per-seed paired SE ≈ 0.007):

| d | D2 − D1 per seed | mean (seed-se) | D1 − BCJ L̂ | D2 − BCJ L̂ | D2 − LSM (c) | gap D1 / D2 |
|---|------------------|----------------|-------------|-------------|--------------|-------------|
| 20 | +0.019 / +0.048 / +0.061 | +0.043 (0.012) [+0.08 %] | −0.061 [−0.12 %] | −0.019 (0.7 SE) [−0.04 %] | −0.151 [−0.29 %] | 0.307 / 0.278 |
| 50 | +0.065 / +0.052 / +0.073 | +0.063 (0.006) [+0.09 %] | −0.121 [−0.17 %] | −0.058 (2.6 SE) [−0.08 %] | −0.326 [−0.47 %] | 0.506 / 0.421 |

- D2 is better than D1 in all 6 seeds, each by ≥ 2.8 paired SE.
- Against BCJ's L̂:
  - d = 20: D2 closes the shortfall (−0.019, 0.7 SE). At d = 10 the
    reference had D2 = 38.323 against BCJ's 38.321.
  - d = 50: D2 closes about half of it; 0.058 remain (2.6 SE).
  - BCJ's layout remains unknown (notes M4.2). D2 is the closer reading up to
    d = 20 and does not fully explain the shortfall at d = 50.
- The extra cost is small: a D2 fit takes 19 / 51 min against 18 / 49 min
  for D1.
- **H1 is unchanged:** D2 stays below LSM (c) by 0.15 (d = 20) and 0.33
  (d = 50).
- **Headline:** M5 keeps D1, as fixed before the run (section 10). D2 is
  reported as a sensitivity: "with the batch-norm layout that reproduces
  BCJ's L̂ at d ≤ 20, DOS gains 0.04-0.06 and is still 0.15-0.33 below
  (c)".

### 12. Results of block A: asymmetric max-call (2026-11-26, `results/m5_asym.jsonl`)

BCJ Table 2 model (s₀ = 100; σ_i as in `docs/benchmarks.md` 1.6; otherwise
as P). Run from a frozen copy of the code,
2026-11-25 21:01 to 2026-11-26 06:25: d ≤ 50 with `--jobs 4 --heavy 1`, then
d = 100 alone. It produced 30 of 30 tasks; none slept (`sleep_s` ≤ 0.037 s),
none was lost, and the peak was 12.0 GB (d = 100). Minimum per-path gap
−2.3·10⁻¹³ (round-off). All rules continue at t = 0.

The per-seed SE of L is 0.03-0.18, 3-7 times that of the symmetric case
(volatilities up to 0.6). Paired differences have per-seed SEs of
0.008-0.085.

**Lower bounds, gaps, U** (5 seeds, seed-se; gaps 1000 × 1000, including
inner bias, which is not measured in the asymmetric case):

| d | rule | L (seed-se) | gap | U | (U − L)/L | L − BCJ L̂ |
|---|------|-------------|-----|---|-----------|------------|
| 2 | LSM (b) / (c) / L3 | 19.476 / 19.655 / 19.743 | 0.438 / 0.225 / 0.113 | 19.913 / 19.880 / 19.856 | 2.25 / 1.15 / 0.57 % | −0.326 / −0.147 / −0.059 [−1.65 / −0.74 / −0.30 %] |
| 2 | DOS D1 / D2 | 19.786 (0.015) / 19.794 (0.011) | 0.062 / 0.049 | 19.848 / 19.843 | 0.31 / 0.25 % | −0.016 / −0.008 [−0.08 / −0.04 %] |
| 5 | LSM (b) / (c) / L3 | 37.305 / 37.521 / 37.764 | 0.839 / 0.583 / 0.288 | 38.144 / 38.104 / 38.052 | 2.25 / 1.55 / 0.76 % | −0.671 / −0.455 / −0.212 [−1.77 / −1.20 / −0.56 %] |
| 5 | DOS D1 / D2 | 37.947 (0.016) / 37.956 (0.018) | 0.088 / 0.081 | 38.036 / 38.037 | 0.23 / 0.21 % | −0.029 / −0.020 [−0.08 / −0.05 %] |
| 10 | LSM (b) / (c) / L3 | 103.662 / 104.017 / 104.229 | 1.470 / 0.981 / 0.729 | 105.132 / 104.998 / 104.958 | 1.42 / 0.94 / 0.70 % | −1.030 / −0.675 / −0.463 [−0.98 / −0.64 / −0.44 %] |
| 10 | DOS D1 / D2 | 104.462 (0.050) / 104.638 (0.035) | 0.510 / 0.316 | 104.972 / 104.953 | 0.49 / 0.30 % | −0.230 / −0.054 [−0.22 / −0.05 %] |
| 20 | LSM (b) / (c) / L3 | 148.921 / 149.407 / 149.579 | 1.417 / 0.883 / 0.717 | 150.338 / 150.291 / 150.296 | 0.95 / 0.59 / 0.48 % | −0.666 / −0.180 / −0.008 [−0.44 / −0.12 / −0.01 %] |
| 20 | DOS D1 / D2 | 149.336 (0.054) / 149.672 (0.064) | 0.913 / 0.523 | 150.249 / 150.196 | 0.61 / 0.35 % | −0.251 / +0.085 [−0.17 / +0.06 %] |
| 50 | LSM (b) / (c) / L3 | 227.081 / 227.665 / 227.791 (0.075) | 1.494 / 0.833 / 0.630 | 228.574 / 228.498 / 228.421 | 0.66 / 0.37 / 0.28 % | −0.305 / +0.279 / +0.405 [−0.13 / +0.12 / +0.18 %] |
| 50 | DOS D1 | 226.885 (0.094) | 1.648 | 228.533 | 0.73 % | −0.501 [−0.22 %] |
| 100 | LSM (b) / (c) / L3 | 302.033 / 302.713 / 302.832 (0.125) | 1.450 / 0.778 / 0.636 | 303.483 / 303.491 / 303.469 | 0.48 / 0.26 / 0.21 % | −0.057 / +0.623 / +0.742 [−0.02 / +0.21 / +0.25 %] |
| 100 | DOS D1 | 301.063 (0.135) | 2.647 | 303.710 | 0.88 % | −1.027 [−0.34 %] |

BCJ Table 2 (p. 17, `docs/benchmarks.md` 1.6): L̂ / Û = 19.802 / 19.813,
37.976 / 37.995, 104.692 / 104.791, 149.587 / 149.970, 227.386 / 228.386,
302.090 / 303.441. σ(L̂) from their CI ≈ 0.045 / 0.055 / 0.071 / 0.085 at
d = 10 / 20 / 50 / 100.

**Paired differences** (mean, seed-se; sign count over 5 seeds):

| d | D1 − L3 | D2 − L3 | D1 − (c) | D1 − (b) | D2 − D1 |
|---|---------|---------|----------|----------|---------|
| 2 | +0.043 (0.006), 5:0 [+0.22 %] | +0.051 (0.004), 5:0 [+0.26 %] | +0.132 (0.005) [+0.67 %] | +0.311 (0.008) [+1.57 %] | +0.008 (0.005), 3:2 [+0.04 %] |
| 5 | +0.183 (0.007), 5:0 [+0.48 %] | +0.192 (0.009), 5:0 [+0.50 %] | +0.427 (0.008) [+1.12 %] | +0.642 (0.006) [+1.69 %] | +0.008 (0.003), 5:0 [+0.02 %] |
| 10 | +0.233 (0.028), 5:0 [+0.22 %] | +0.409 (0.010), 5:0 [+0.39 %] | +0.445 (0.026) [+0.42 %] | +0.800 (0.029) [+0.76 %] | +0.176 (0.027), 5:0 [+0.17 %] |
| 20 | −0.243 (0.042), 0:5 [−0.16 %] | +0.093 (0.019), 5:0 [+0.06 %] | −0.071 (0.048), 1:4 [−0.05 %] | +0.415 (0.046) [+0.28 %] | +0.336 (0.031), 5:0 [+0.22 %] |
| 50 | −0.906 (0.062), 0:5 [−0.40 %] | — | −0.780 (0.030) [−0.34 %] | −0.196 (0.033) [−0.09 %] | — |
| 100 | −1.769 (0.024), 0:5 [−0.58 %] | — | −1.650 (0.025) [−0.54 %] | −0.970 (0.041) [−0.32 %] | — |

Relative to L(L3): D1 − L3 = +0.22 / +0.49 / +0.22 / −0.16 / −0.40 /
−0.58 %.

**Basis choice** (paired validation rule, smaller basis if the best is
ahead by less than 2 paired SE):

- d ≤ 20: L3 in all 20 seeds (z = 2.0-10.1; at d = 20, seed 5 has
  z = 2.01, right at the threshold).
- d = 50: L3 in seeds 1 and 4, (c) in seeds 2, 3, 5 (z = 0.4-0.9).
- d = 100: L3 in seeds 1 and 2, (c) in seeds 3-5 (in seed 5, (c) is best on
  the validation paths).
- **Stated openly:** the protocol (M5.0) chooses the basis per d from
  seed 1, and seed 1 gives L3 at every d, so the headline compares with L3.
  - A per-seed choice would have taken (c) in 3 of 5 seeds at d = 50 and at
    d = 100.
  - The effect is at most 0.13: L3 − (c) = +0.126 (d = 50) and +0.119
    (d = 100), against DOS − L3 distances of 0.91 and 1.77.
  - D1 − (c) is in the table for that reason.

**Hypotheses HA1-HA4 (preregistration, 2026-11-25):**

- **HA1 (DOS against L3) holds for D1.** Expected +0.04 / +0.17 / +0.17
  (± 0.03), about 0 at d = 20 (−0.3 to +0.1), −0.7 to −1.1 at d = 50 and
  −0.9 to −1.5 at d = 100. Measured +0.043 / +0.183 / +0.233 / −0.243 /
  −0.906 / −1.769.
  - d = 10 is 0.06 above the range, and d = 100 is 0.27 below it. The sign
    change between d = 10 and 20 is as predicted.
  - Neither refutation criterion is met. There was no DOS − L3 > 0 at
    d = 50, 100, and no DOS − L3 < 0 at d = 10.
- **But at d = 20, D2 beats L3:** +0.093 (seed-se 0.019, 5 of 5 seeds,
  per-seed paired SE ≈ 0.041). By the reading rule fixed before the run
  (preregistration 2026-11-25), "L3 beats DOS" therefore does **not** hold at
  d = 20. It holds only against D1.
- **D2 gains much more than in the symmetric case:** +0.008 / +0.008 /
  +0.176 / +0.336 at d = 2 / 5 / 10 / 20, against +0.043 / +0.063 in the
  symmetric case at d = 20 / 50 (section 11). The prototype had +0.007 /
  +0.005 / +0.170 at d = 2 / 5 / 10, which is consistent.
- **The D2 rule for d = 50, 100.** The rule says D2 runs only if
  L3 − D1 < 0.2. Measured: 0.906 and 1.769, so by the rule there is no
  second night, and "L3 beats D1" there is read as robust. The rule's stated
  reason, however, was that D2 gained at most +0.063 in the symmetric case.
  In the asymmetric case it gains +0.336 at d = 20 and grows with d. The
  reason does not carry over. Whether D2 closes 0.9 at d = 50 is open. Until
  D2 has run there, d = 50, 100 are stated as "L3 beats D1" only.
  - **Decided (2026-11-26): D2 runs at d = 50, 100 anyway.** This is
    a documented deviation from the rule. The new prediction and reading
    rule are in `docs/preregistration.md` (2026-11-26), written before the run.
  - Design: refit (c) and L3, which must reproduce block A bit for bit, and
    fit D2. Lower bounds on the same evaluation paths, plus the D2 gap. There
    is no D1 refit; D2 − D1 is the exact difference of means on the same
    paths, with seed-se.
- **HA2 holds.**
  - L3 ≥ (c) at every d: +0.09 / +0.24 / +0.21 / +0.17 / +0.13 / +0.12.
    Relative to the price this is 0.45 / 0.65 / 0.20 / 0.12 / 0.06 /
    0.04 %, shrinking from d = 5 on.
  - (b) is below (c) at every d.
  - The validation rule chooses L3 at every d ≤ 20. At d = 50, 100 the
    per-seed choice is mixed, as anticipated ("possibly (c)").
- **HA3 holds, with d = 100 slightly outside.**
  - D1 − BCJ L̂ = −0.22 / −0.17 / −0.22 / −0.34 % at d = 10 / 20 / 50 / 100
    (expected −0.1 to −0.3 %).
  - D2 closes the shortfall at d = 10 (−0.054, ≈ 1 SE) and lies above
    BCJ's L̂ at d = 20 (+0.085, ≈ 1.0 SE).
  - L3 is below BCJ's L̂ at d ≤ 10 and above it at d = 50, 100 (+0.405,
    ≈ 4 SE; +0.742, ≈ 5 SE).
  - Consistency: L(L3) < BCJ Û at every d (227.791 < 228.386,
    302.832 < 303.441).
- **HA4 holds.** At d ≤ 10 the L3 gap is larger than the DOS gap (0.113 /
  0.288 / 0.729 against 0.062 / 0.088 / 0.510). At d = 50, 100 it is smaller
  (0.630 / 0.636 against 1.648 / 2.647). The relative gap of the rule with
  the highest L is below 1 % at every d: 0.31 / 0.23 / 0.30 (D2) / 0.35 (D2)
  / 0.28 / 0.21 %.

**Reading.**

- The asymmetric case does not rescue DOS at large d. With the default
  layout, DOS loses to L3 from d = 20 on, and by 0.58 % at d = 100.
- DOS's advantage at d ≤ 10 is larger than in the symmetric case (up to
  0.49 % against 0.14 %). L3 knows the volatilities of the top two assets
  only.
- The batch-norm layout is not a detail here. D2 − D1 grows to +0.336 at
  d = 20 and flips the d = 20 comparison. The statement for d = 50, 100
  needs D2 there before it can be made about "DOS" rather than "D1".

**Times:**

- `t_fit_dos`: 5 / 8 / 14 / 21 / 48 / 58 min at d = 2 / 5 / 10 / 20 / 50 /
  100; D2 takes the same within 1 min.
- Tasks: 8-12 / 18-19 / 30-32 / 45-57 / 56-68 / 68-69 min.

**D2 at d = 50, 100 (block A2, 2026-11-26/27, `results/m5_asym_d2.jsonl`).**

- **Run:** a documented deviation from the D2 reading rule. The prediction
  and the new reading rule were written into `docs/preregistration.md` (2026-11-26)
  before the run.
  - From a frozen copy of the code, 21:01-03:40.
  - Completion: 10 of 10 tasks, none slept (`sleep_s` ≤ 0.046 s), none lost;
    peak 11.9 GB.
  - The refitted (c) and L3 reproduce the block A lower bounds bit for bit in
    all 10 rows, so the differences below are paired with block A.
  - Minimum per-path gap −1.1·10⁻¹³; no rule stops at t = 0.

| d | D2 L (seed-se) | gap | U | (U − L)/L | D2 − L3 | D2 − (c) | D2 − (b) | D2 − D1 | D2 − BCJ L̂ |
|---|----------------|-----|---|-----------|---------|----------|----------|---------|-------------|
| 50 | 227.557 (0.085) | 0.891 | 228.448 | 0.39 % | −0.234 (0.034), 0:5 [−0.10 %] | −0.108 (0.027), 0:5 [−0.05 %] | +0.477 (0.050), 5:0 [+0.21 %] | +0.673 (0.050) [+0.30 %] | +0.171 (1.5 SE) [+0.08 %] |
| 100 | 302.101 (0.143) | 1.491 | 303.592 | 0.49 % | −0.732 (0.035), 0:5 [−0.24 %] | −0.612 (0.041), 0:5 [−0.20 %] | +0.068 (0.055), 3:2 [+0.02 %] | +1.038 (0.034) [+0.34 %] | +0.011 (0.1 SE) [+0.00 %] |

Per-seed paired SE of D2 − L3 ≈ 0.053 (d = 50) and 0.064 (d = 100). D2 − D1
and D2 − (b) are differences of means on the same paths: block A's `low_dos`
and `low_lsm_b`, with seed-se only.

D2 − (b) needed no run (preregistration 2026-11-27). Block A had already evaluated
(b) on these paths, and a refit of (b) is deterministic. A blind prediction
was not possible, since the value follows from numbers already reported.
Reading rule as for D2 − L3:

- d = 50: **D2 beats (b)**, +0.477 (9.6 seed-se, 5 of 5 seeds).
- d = 100: **no clear order**, +0.068 (1.2 seed-se, signs 3:2).

**Against the prediction (preregistration 2026-11-26):**

- **D2 − D1:** predicted +0.3 to +0.8 (d = 50) and +0.4 to +1.2 (d = 100);
  measured +0.673 and +1.038, so both are inside. In relative terms that is
  0.30 % and 0.34 %, also inside.
- **D2 − L3:** predicted −0.6 to −0.1 (central −0.45) and −1.4 to −0.6
  (central −1.1); measured −0.234 and −0.732. Both are inside, nearer the
  upper ends: D2 does better than the central prediction.
- **D2 − BCJ L̂:** predicted −0.4 to +0.1 and −0.6 to +0.1. At d = 50 the
  measured +0.171 is **outside**, above the range. At d = 100, +0.011 is
  inside.

**Reading rule (fixed before the run):**

- At d = 50 and 100, D2 − L3 < 0 by 6.9 and 21 seed-se, negative in 5 of 5
  seeds. So **"L3 beats DOS" holds at d = 50, 100** against both layouts.
- Even (c) beats D2 there (−0.108 and −0.612, 5 of 5 seeds). The per-seed
  basis choice therefore does not matter for this statement.

**Asymmetric case, best DOS layout against L3** (D2 where it ran):

| d | 2 | 5 | 10 | 20 | 50 | 100 |
|---|---|---|----|----|----|-----|
| D2 − L3 | +0.051 | +0.192 | +0.409 | +0.093 | −0.234 | −0.732 |
| [% of price] | +0.26 % | +0.50 % | +0.39 % | +0.06 % | −0.10 % | −0.24 % |
| D1 − L3 | +0.043 | +0.183 | +0.233 | −0.243 | −0.906 | −1.769 |
| [% of price] | +0.22 % | +0.48 % | +0.22 % | −0.16 % | −0.40 % | −0.58 % |

- DOS beats L3 up to d = 20 with D2 and up to d = 10 with D1. L3 beats both
  layouts at d = 50 and 100.
- The crossover lies between d = 20 and 50 for D2, and between 10 and 20 for
  D1.
- D2 agrees with BCJ's L̂ at every asymmetric d to within about 1.5 SE (−0.008 /
  −0.020 / −0.054 / +0.085 / +0.171 / +0.011). D1 does not from d = 10 on (−0.17 % to
  −0.34 %). In the asymmetric case D2 is the layout that reproduces BCJ's
  DOS; there D1 is a weak default.
- L3 also lies above BCJ's published L̂ at d = 50, 100 (+0.405, +0.742).
  So the result is not an artefact of our DOS implementation.
- Gaps: D2 0.39 / 0.49 % against L3 0.28 / 0.21 % at d = 50 / 100. The inner
  bias is not measured in the asymmetric case.

**Consequences:**

- The M5 headline was fixed as D1 before the runs, and it stays so. But D1
  understates DOS by up to 1.04 in the asymmetric case, against 0.06 in the
  symmetric one. The write-up must report D2 next to D1, and every statement
  about "DOS" must hold for both.
- After block A2 this holds at d = 50, 100 in the asymmetric case, and at
  d = 20, 50 in the symmetric case (section 11). In the symmetric case D2 at
  d = 100 has not run.
- Scope: both LSM bases that win at large d use problem knowledge. (c) uses
  the order statistics; L3 also uses the volatilities of the top two assets.
  The result says that this knowledge is worth more than DOS's flexibility at
  d ≥ 50 here. It does not say that LSM with a generic basis such as (a) beats DOS.
  Against (b), which uses the payoff and the sorted assets but is linear
  (M2.2), D1 is ahead up to d = 20 and behind at d = 50, 100 (−0.196,
  −0.970). D2 is ahead at d = 50 (+0.477) and level at d = 100 (+0.068,
  1.2 seed-se).

### 13. Limitations / not done

Decided on 2026-11-27: the first two items are not run, but stated
with their reasons. Every statement in the write-up has to respect them.

- **D2 in the symmetric case at d = 100.**
  - What is known (section 11): in the symmetric case D2 − D1 = +0.043 at
    d = 20 and +0.063 at d = 50, and D2 stays below (c) by 0.15 and 0.33.
  - At d = 100, D1 − (c) = −0.428 [−0.51 %]. For D2 to reach (c), it would
    have to gain about 0.43, i.e. 7 times its gain at d = 50. Between d = 20
    and 50 the gain grew only from 0.043 to 0.063.
  - Why not run: that the order flips at d = 100 is implausible on this
    evidence. The run would cost about 5.5 h (5 seeds, one process).
  - Caveat: the asymmetric case showed that D2 − D1 can grow fast with d
    (+0.18 → +1.04). The extrapolation is therefore an argument, not a
    measurement.
  - Wording: at d = 100 symmetric the result is "(c) beats D1"; "(c) beats
    DOS" holds at d = 20, 50 only.
- **Inner-simulation bias in the asymmetric case.**
  - What is known: it is measured only in the symmetric case (sections 6
    and 11). At n_inner = 1000 it is 0.027-0.029 at d = 10 and 0.018-0.023 at
    d = 100 (one seed), i.e. ≤ 0.08 % of the price.
  - Why not run: the bias enters only the upper bounds U and the gaps. Every
    "A beats B" statement rests on paired lower-bound differences, which
    contain no inner simulation.
  - What it limits:
    - Asymmetric gaps and U are upper bounds including an unknown inner
      bias. The payoffs there have larger variance (σ up to 0.6, prices 3.6
      times higher), so c may be larger than in the symmetric case.
    - The gap ordering D2 vs. L3 at d = 50 (0.89 against 0.63) and the
      comparisons of our U with BCJ's Û (J = 16,384) carry this caveat.
    - At d = 100 the gap difference is 0.85, which a bias of the symmetric
      size cannot reverse.
  - Cost if needed later: block B at d = 100 for L3 and D2, one seed, about
    2-3 h.
- **Further points not covered:**
  - The per-seed paired SE of D2 − (b) and D2 − D1 (only seed-se; D2's
    per-path cash flows are not stored).
  - Basis (a) above d = 20 (memory, section 0).
  - s₀ = 90, 110 and d = 200, 500 of BCJ's tables.
  - Payoffs other than the max-call (the basket put is implemented but not
    run).
  - A tuned DOS (learning rate, width); more than 5 seeds; GPU/float32
    timings.

### 14. Block N at d = 10 (2026-12-19, `results/m5_followup.jsonl`)

Pre-registered on 2026-12-19 before the run (`docs/preregistration.md`,
committed before the start). Run with the published code (v1.0.1) and the
versions of `requirements-lock.txt` on the M4: `--blocks N --dims 10
--seeds 3 --jobs 3`, 12:11-12:34, 3 of 3 tasks, none slept (`sleep_s` ≤ 0),
none lost, peak 2.2 GB.

- **Reproduction:** the D1 refit reproduces `low_dos` and `gap_dos` of block P
  bit for bit in all three seeds.
- **Results** (seeds 1-3; mean, seed-se in parentheses):

| d | L D2 | D2 − D1 (paired) | D2 − (c) | sign of D2 − (c) | (U − L)/L D2 |
|---|------|------------------|----------|------------------|--------------|
| 10 | 38.346 (0.008) | +0.050 (0.006) [+0.13 %] | +0.038 (0.0006) [+0.10 %] | + in 3 of 3 | 0.17 % |

- **Prediction against measurement:** predicted D2 − D1 ≈ +0.04 to +0.05 and
  D2 − (c) ≈ +0.03; measured +0.050 and +0.038.
- **Reading rule:** D2 − (c) > 0 by 64 seed-se and in 3 of 3 seeds, so "D2
  beats (c)" at d = 10.
- **Against BCJ:** D2 is +0.025 above BCJ's L̂ = 38.321 (1.8 SE) and below
  their Û = 38.353.
- **Consequence for the write-up:** in the symmetric model the lead changes
  between d = 5 and 10 with D1 and between d = 10 and 20 with D2 (D2 − (c) =
  −0.151 at d = 20, section 11). "LSM beats DOS from d = 10 on" holds for D1
  only, as notes M4.6 expected.
