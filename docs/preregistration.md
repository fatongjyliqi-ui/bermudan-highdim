# Pre-registered hypotheses and decision rules

Each entry below was written before the run it refers to, on the date in its
heading, in my project journal. The entries were collected here when the
repository was published on 15 December 2026, so the git history does not
timestamp them. Results and their reading against these entries are in
`docs/notes.md` (M4.5, M5).
"Prototype" refers to an earlier implementation of the same methods whose
stored runs served as prior information.

## 2026-11-24: M4 depth test (one or two hidden layers)

BCJ write "I = 2, q_1 = q_2 = d + 40"; by their own definition (8) depth I has
I − 1 hidden layers, so the text allows one hidden layer (reading A) or two
(reading B, the prototype's default). The prototype never ran reading A; its
d = 10 lower bound with B is 38.276 (se 0.006, 10 seeds), 0.024 below BCJ's CI
[38.300, 38.367] (L̂ = 38.321, Û = 38.353, Table 1, p. 16).

Design: symmetric max-call d = 10, `fit_dos_fresh` with the paper budget
(3010 steps, batch 8192), seeds 1-4, both readings; both rules of one seed on
the same 4 × 250,000 evaluation paths (paired difference A − B), duality gap
with 1000 × 1000 paths. Reading B reruns the prototype's protocol, so its four
lower bounds should reproduce the stored prototype rows (38.2973, 38.3079,
38.2839, 38.2611) exactly if torch 2.15.0 behaves identically here.

Expectation: A has a quarter of the parameters per network (751 vs. 3,401)
and less capacity for the exercise boundary in d = 10. I expect A to be LOWER
than B by 0.01-0.05, i.e. to move away from the paper, and its duality gap to
be larger. Probability that A closes the gap: about 15 %.

Decision rule, fixed now: reading A explains the deviation iff (i) its mean
lower bound over the four seeds is ≥ 38.300 and (ii) the mean paired
difference A − B is ≥ +2 SE. If A − B ≤ −2 SE, the one-layer reading is
contradicted by the data. Anything else is inconclusive. Either way the default
(two hidden layers) only changes if (i) and (ii) hold.

## 2026-11-24: M5 hypotheses H1-H4 (symmetric max-call)

**M5 hypotheses, written before any M5 run.** Symmetric max-call (K = 100,
r = 5 %, delta = 10 %, sigma = 20 %, rho = 0, T = 3, N = 9, s0 = 100). Known
so far (prototype, 10 seeds, paired, DOS default against LSM with the sorted
basis (c)): DOS − LSM = +0.013 (d = 2), +0.034 (d = 5), −0.012 (d = 10).

- H1 (DOS vs. LSM, lower bound). The answer depends on the basis.
  - Against the generic bases (a) polynomial and (b) compact: DOS is higher at
    every d where they can be run; already true for d = 2, 5, 10 in the
    prototype (e.g. d = 5: 26.137 against 25.926 / 25.871).
  - Against the sorted basis (c), which encodes the symmetry and the two
    largest assets: I expect DOS NOT to be higher at d = 10, 20 and to be at
    most equal (|DOS − LSM| < 0.1 % of the price) at d = 50, 100. Reason: the
    continuation value of a symmetric max-call depends mostly on the top order
    statistics, which (c) receives directly, while the network has to learn a
    symmetric function of d inputs. Confidence: low (about 60 %); the sign at
    d = 10 already depended on one batch-norm choice.
  - So the expected answer to "from which d is DOS higher than LSM?" is "from
    d = 2 against (a)/(b), at no d ≥ 10 against (c)". A statement about
    "LSM" without the basis is not meaningful.
- H2 (relative gap (U − L)/L, 1000 × 1000 nested paths, i.e. including inner
  bias). Prototype values: DOS 0.15 / 0.16 / 0.33 %, LSM (c) 0.28 / 0.28 /
  0.30 % for d = 2 / 5 / 10. BCJ (Table 1, J = 16,384 inner paths): 0.06 /
  0.02 / 0.08 / 0.38 / 0.44 / 0.49 % for d = 2 / 5 / 10 / 20 / 50 / 100.
  - DOS: grows with d, to about 0.5-0.8 % at d = 20-100 (BCJ's pattern plus
    more inner bias at our n_inner).
  - LSM (c): grows slowly, about 0.3-0.6 % at d = 20-100; LSM (a) grows
    (1.3 % at d = 5, 10 in the prototype); LSM (b) shrinks with d
    (1.9 / 1.3 / 1.0 %).
  - The gap of the better rule stays below 1 % up to d = 100.
- H3 (inner bias at d = 10). Gap ≈ Δ + c/n_inner with c of the order of 10-50
  (two-date put: c ≈ 3; the max-call has larger payoff variance); at
  n_inner = 1000 the bias is then 0.01-0.05, a noticeable part of DOS's gap
  0.12.
- H4 (fixed path count). With the same fixed training set for both methods
  (`fit_dos` on M paths), DOS loses more than LSM as d grows, because a fixed
  set is memorised (prototype, d = 10, 5·10⁵ paths: 0.09 below fresh-path DOS).

## 2026-11-25: hypotheses HA1-HA4 (asymmetric max-call)

Written before the block-A code exists and before any asymmetric run in this
repository. Model: BCJ Table 2, s₀ = 100, σ_i = 0.08 + 0.32 (i − 1)/(d − 1) for
d ≤ 5 and 0.1 + i/(2d) for d > 5; d = 2, 5, 10, 20, 50, 100, 5 seeds; LSM (b),
(c), L3 on 5·10⁵ paths, DOS D1 (default) with the paper budget.

- **Prior information.** Prototype runs of the asymmetric case:
  10 seeds, LSM on 2·10⁵ paths. Mean lower
  bounds, D1 − L3: +0.053 (d = 2), +0.187 (d = 5), +0.190 (d = 10), i.e.
  0.27 / 0.49 / 0.18 % of the price.
- **HA1 (DOS against L3; the main hypothesis).** The question "from which d
  on does DOS beat L3" assumes that DOS wins at large d. I expect the
  opposite: **DOS beats L3 at small d and stops doing so between d = 10 and
  d = 20.**
  - d = 2, 5, 10: DOS − L3 = +0.04 / +0.17 / +0.17 (± 0.03 each). This is
    the prototype value minus a little, since L3 gains slightly from 5·10⁵
    instead of 2·10⁵ paths (block W: +0.009 at d = 10).
  - d = 20: about 0 (between −0.3 and +0.1, i.e. −0.2 to +0.1 % of ≈ 150).
  - d = 50 and 100: DOS below L3 by 0.3-0.5 % of the price, i.e. about
    −0.7 to −1.1 (≈ 227) and −0.9 to −1.5 (≈ 302).
  - Reasoning: for d > 5 the largest volatilities are 0.6 − k/(2d). At
    large d the assets that compete for the maximum have nearly equal
    volatilities (steps of 0.01 at d = 50, 0.005 at d = 100). The problem
    then becomes nearly symmetric among them. The advantage DOS has from the
    asymmetry shrinks, while its symmetric-case deficit (≈ 0.5 % against (c)
    at d = 50, 100) remains.
  - Confidence: low, about 55 %. The asymmetric case could also keep DOS
    ahead, because DOS sees all assets and L3 only the top two.
- **HA2 (bases).** L3 ≥ (c) at every d, with the difference shrinking in
  relative terms as d grows (prototype d = 10: +0.21, 0.2 %). (b) is below
  (c) at every d. The paired validation rule chooses L3 at every d ≤ 20;
  at d = 50, 100 possibly (c), if L3 − (c) < 2 paired SE.
- **HA3 (against BCJ Table 2).** Our D1 lies below BCJ's L̂ by 0.1-0.3 % at
  d ≥ 10 (prototype d = 10: 104.452 against 104.692, −0.23 %). L3 lies below
  BCJ's L̂ at d ≤ 10 and possibly above it at d ≥ 50.
- **HA4 (gaps).** At d ≤ 10 the L3 gap is larger than the DOS gap
  (prototype d = 10: 0.73 against 0.31). At d ≥ 50 it is smaller (as for
  (c) in the symmetric case). Relative gaps of the better rule stay below
  1 %.
- **What would refute HA1:** DOS − L3 > 0 at d = 50 and 100 with more than
  3 seed-se, or DOS − L3 < 0 already at d = 10.
- The inner bias is measured at d = 10 (and at d = 100 symmetric, block B,
  run today) only. Gaps at other d carry that caveat.

## 2026-11-25: D2 in block A and the reading rule for "L3 beats DOS"

- **Decided before any asymmetric run:** block A runs DOS D1 at
  every d, and in addition D2 (`batch_norm_io`) for d ≤ 20.
- **Reading rule:**
  - The statement "L3 beats DOS" at d ≥ 20 holds only if L3 beats D2 as
    well, not only D1.
  - At d = 20 this is tested in the same run.
  - For d = 50 and 100, D2 runs in a second night only if the distance
    L3 − D1 there is smaller than 0.2. With a larger distance it is read as
    robust, since D2 gained at most +0.063 over D1 in the symmetric case
    (block N).
  - Until then, any "L3 beats DOS" at d = 50, 100 is stated as "L3 beats
    D1".
- The headline stays D1 (section 10). D2 is a sensitivity analysis.

## 2026-11-26: rule change before the D2 run at d = 50, 100

- **Documented deviation from the reading rule of 2026-11-25.**
  - That rule ran D2 at d = 50, 100 only if L3 − D1 < 0.2 there. Its premise
    was that D2 gains at most ≈ 0.06 over D1 (symmetric case, block N:
    +0.043 / +0.063).
  - Block A refutes the premise for the asymmetric case: D2 − D1 = +0.176
    (d = 10) and +0.336 (d = 20), growing with d.
  - So D2 now runs at d = 50 and 100 (5 seeds) although L3 − D1 = 0.91 /
    1.77 > 0.2.
  - The change is made after the D1 results at d = 50, 100 were seen. No D2
    result at d = 50, 100 exists yet.
- **Design:**
  - Refit LSM (c) and L3 (seconds; deterministic, so they must reproduce the
    block A lower bounds bit for bit) and fit D2 with the paper budget.
  - Lower bounds on the evaluation paths of block A, so D2 − L3 and D2 − (c)
    are paired.
  - Gap of D2 with 1000 × 1000. No D1 refit: D2 − D1 is the difference of
    the two means on the same paths, exact, with seed-se only.
- **Prediction, written before the run:**
  - D2 − D1 at d = 50: +0.3 to +0.8; at d = 100: +0.4 to +1.2. In relative
    terms that is about 0.15-0.35 % at d = 50 and 0.15-0.4 % at d = 100.
    Reasoning: relative to the price, D2 − D1 was 0.17 % (d = 10) and 0.22 %
    (d = 20), and in the symmetric case it was flat in d (0.08 / 0.09 %).
  - Hence **D2 − L3 at d = 50: −0.6 to −0.1 (central −0.45); at d = 100:
    −1.4 to −0.6 (central −1.1).**
  - L3 stays ahead of D2 at both d. Confidence: about 70 % at d = 50 and
    85 % at d = 100.
  - D2 − BCJ L̂: −0.4 to +0.1 at d = 50 and −0.6 to +0.1 at d = 100.
  - Why D2 helps more in the asymmetric case is not understood; no mechanism
    is claimed.
- **Reading rule for d = 50, 100, fixed now:**
  - "L3 beats DOS" iff D2 − L3 < 0 by at least 2 seed-se and in at least 4
    of 5 seeds.
  - "D2 beats L3" iff D2 − L3 > 0 by at least 2 seed-se.
  - Otherwise "no clear order".
  - D2 − (c) is reported alongside (the per-seed basis rule chooses (c) in 3
    of 5 seeds at these d).
  - The headline DOS rule stays D1; this result decides only the wording
    about "DOS".

## 2026-11-27: D2 − (b), before computing it

- **Question:** D2 − (b) at d = 50, 100, with LSM fit and lower bound on
  the evaluation paths of block A, and a prediction first.
- **No run is needed, and no blind prediction is possible.**
  - Block A already fitted (b) on the same training stream and evaluated it on
    the same 4 × 250,000 evaluation paths (`low_lsm_b` in
    `results/m5_asym.jsonl`).
  - Block A2 evaluated D2 on exactly these paths: its refits of (c) and L3
    reproduce block A bit for bit.
  - `fit_lsm` is deterministic, so a refit of (b) would only reproduce
    `low_lsm_b`.
  - The paired mean D2 − (b) is therefore the identity
    mean(D2) − mean(b) = (D2 − L3) + (L3 − (b)) of numbers already in notes
    M5.12: about +0.48 at d = 50 and +0.07 at d = 100.
  - Writing that down now as a "prediction" would be arithmetic, not a
    forecast. It is recorded as such.
- **What a new run could add:** only the per-seed paired SE of D2 − (b). That
  needs D2's per-path cash flows, which are not stored. It would mean refitting
  D2: about 1 h at d = 50 with 4 processes, 5 h at d = 100. The reading rule
  uses the seed-se, which the existing rows give. Not run.
- **Reading rule (same as for D2 − L3, 2026-11-26):** "D2 beats (b)" iff
  D2 − (b) > 0 by at least 2 seed-se and in at least 4 of 5 seeds; "(b) beats
  D2" in the mirrored case; otherwise "no clear order".

## 2026-12-19: D2 in the symmetric case at d = 10, before the run

- **Question:** Does the symmetric order at d = 10 depend on the layout?
  D1 − (c) = −0.015 (5 of 5 seeds, block P); D2 was not run at d ≤ 10.
- **Run:** block N at d = 10, seeds 1-3, same protocol as at d = 20, 50
  (`results/rerun/m5_n10.jsonl`). D1 must reproduce block P bit for bit.
- **Prediction:** D2 − D1 ≈ +0.04 to +0.05 (prototype +0.047; +0.043 at
  d = 20 here), so D2 − (c) ≈ +0.03 > 0.
- **Reading rule:** "D2 beats (c)" iff D2 − (c) > 0 by at least 2 seed-se and
  in 3 of 3 seeds; "(c) beats D2" in the mirrored case; otherwise "no clear
  order".
