# Interface and conventions

The contract between the modules. LSM and DOS both return a `StoppingRule`;
`evaluate.py` and `dual.py` only ever see that object, which is what makes the
comparison fair. Signatures, the meaning of `should_stop(0, s0)`, the stream
roles, the order of the inner draws and `dual.MAX_STATES` have been fixed
since the first version of the interface (v0.1); the only later change (v0.2) is additive: the stream role
`validation` = 5 for paths used to choose between fitted rules (values on
validation paths are never reported as bounds), and `sigma` (like `s0` and
`delta`) may be a vector of shape (d,) in `simulate_gbm` and in
`model_params` of the dual.

```
src/bermudan/
  models.py       simulate_gbm(s0, r, delta, sigma, corr, times, n_paths, seed)
                  -> ndarray (n_paths, len(times), d), times[0] = 0
  payoffs.py      max_call(s, k), basket_put(s, k), put(s, k)
                  s has shape (..., d); returns shape (...); undiscounted
  closed_form.py  bs_call, bs_put, max_call_2d (Stulz/Johnson),
                  bermudan_2dates (formula from the bachelor thesis)
  lsm.py          fit_lsm(paths, times, payoff, r, basis) -> StoppingRule
  dos.py          fit_dos(paths, times, payoff, r, config) -> StoppingRule
  evaluate.py     lower_bound(rule, paths, times, payoff, r) -> (mean, se)
                  upper_bound(lower, lower_se, gap, gap_se) -> (mean, se)
  dual.py         duality_gap(rule, model_params, times, payoff, r,
                              n_outer, n_inner, seed) -> (mean, se)
```

**Lower and upper bound.** `dual.py` does not return
an upper bound. It returns the duality gap Delta = E[max_n (g_n - pi_n)] of the
rule with its standard error; Delta >= 0 on every outer path. The upper bound
U = L + Delta, SE = sqrt(se_L^2 + se_Delta^2), is formed in `evaluate.py` from
the lower bound of the same rule. Reason: adding Delta to the dual's own noisy inner estimate of L_0 can
fall below an independent lower bound; "lower <= upper in every seed" holds
only for U = L + Delta.

`StoppingRule.should_stop(n, s) -> bool array`: decision at exercise index
`n` = 0, ..., N for states `s` of shape (m, d). At the last exercise date it
always returns True.

**t = 0:** `should_stop(0, s0)` is a
constant that `fit_lsm` / `fit_dos` fix from TRAINING data: stop iff
payoff(s0) >= estimated C_0, the mean training cash flow of the rule followed
from n = 1 (for fresh-path DOS: one extra training batch,
`stream(seed, "train", 0, steps + 1)`, 16 x batch_size paths).
`lower_bound` returns (payoff(s0), 0.0) if the rule stops at 0 and the mean
cash flow from n = 1 otherwise; the dual reads the same decision. Neither
compares g_0 with anything on evaluation or outer paths: max(g_0, L-hat) is
biased high when g_0 is close to L. Hand-made rules must answer n = 0 too.

Both LSM and DOS produce this same object; `evaluate.py` and `dual.py`
only ever see a `StoppingRule`. This is what makes the comparison fair.

**Random numbers (reproducibility):** use
`numpy.random.default_rng(seed)` and draw the normals in one call of shape
`(n_paths, n_steps, d)`; apply the Cholesky factor of `corr` on the last axis;
exact log-normal stepping (no Euler discretisation error).

**Random streams (independent, reproducible):**
`models.stream(seed, role, *index)` returns
`SeedSequence(entropy=seed, spawn_key=(role_id, *index))` with the fixed role
ids train = 0, evaluation = 1, outer = 2, inner = 3, init = 4,
validation = 5. `simulate_gbm` accepts an int or a `SeedSequence` as `seed`. The dual draws its outer paths
with `simulate_gbm(..., stream(seed, "outer"))` and all inner normals from
`default_rng(stream(seed, "inner"))`; DOS uses "init" and "train". Training
and evaluation paths in tests and scripts use `stream(seed, "train")` and
`stream(seed, "evaluation", j)`.

**Order of the inner draws of the dual (a reproducible gap needs all of
it):**

1. Block size: `dual.MAX_STATES = 2_000_000`;
   `block = max(1, MAX_STATES // n_inner)` outer paths per block.
2. Outermost loop over n = 0, ..., N − 1; inside it over the blocks of
   consecutive outer paths, in order.
3. Inner states of a block: `numpy.repeat(states, n_inner, axis=0)` (the inner
   paths of outer path i are the contiguous rows i·n_inner, ...), all started
   at the outer state at index n.
4. For m = n + 1, ..., N: one call `rng.standard_normal((alive, d))` for the
   rows of the block that have not stopped yet, in increasing row order;
   step `x * exp(drift_m + vol_m * (z @ L.T))`; ask the rule at m (all stop at
   m = N); remove the stopped rows before the next draw; no further draw once
   no row is alive.
5. C_0 for the t = 0 terms is the mean of all inner estimates at n = 0.

For n_outer·n_inner ≤ MAX_STATES there is one block and the result does not
depend on MAX_STATES. Above that limit it does.

PyTorch seeds (DOS; reproducible on one machine and torch version only): network initialisation
`torch.manual_seed(k("init"))`, mini-batch indices of `fit_dos` from a
generator seeded with `k("train")`, where
`k(role) = stream(seed, role).generate_state(1, uint64)[0] >> 1`.
