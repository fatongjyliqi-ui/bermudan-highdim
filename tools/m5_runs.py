#!/usr/bin/env python
"""M5 experiments: LSM vs. DOS on the symmetric max-call, d = 2 ... 100.

    python tools/m5_runs.py probe --dims 2 5 10 20 50 100 --out results/m5_probe.jsonl
    python tools/m5_runs.py run --blocks R P F L3 --dims 2 5 10 --seeds 5 \
        --out results/m5.jsonl --jobs 8
    python tools/m5_runs.py run --task B:100:1 --task N:20:1 --out results/m5_followup.jsonl

Blocks after batch 3 (docs/notes.md, M5, section 10): B (inner bias at any d), N (DOS
with batch_norm_io as a sensitivity), A (asymmetric max-call of BCJ Table 2).

The plan, the blocks (R, B, P, F, W, L3) and the time estimates are in docs/notes.md, M5;
the hypotheses in docs/preregistration.md (2026-11-24), written before the first run. One task is
one (block, d, seed); one JSON line per finished task is appended to ``--out``, and
finished tasks are skipped on restart. One thread per task; the tasks run in parallel
processes.

Streams (models.stream): LSM training set "train" (also the fixed set of block F), DOS
fresh training "train" with (n, step) indices, basis choice "validation", lower bounds
"evaluation" with index j = 0..3 (4 x 250,000 paths, shared by all rules of a seed, so
differences are paired), upper bounds "outer"/"inner" of the seed (shared outer paths).
"""

from __future__ import annotations

import os

for _var in ("OMP", "MKL", "OPENBLAS", "VECLIB_MAXIMUM"):
    os.environ.setdefault(f"{_var}_NUM_THREADS", "1")

import argparse  # noqa: E402
import contextlib  # noqa: E402
import gc  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import resource  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from functools import partial  # noqa: E402
from multiprocessing import get_context  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

TIMES = np.linspace(0.0, 3.0, 10)
R, DELTA, SIGMA, STRIKE, S0 = 0.05, 0.1, 0.2, 100.0, 100.0
N_TRAIN = 500_000
N_EVAL_SAMPLES, N_EVAL = 4, 250_000
N_VALID = 250_000
N_OUTER = N_INNER = 1000
INNER_BIAS_N = (250, 1000, 4000)
POLY_MAX_D = 20  # basis (a) only up to this dimension (docs/notes.md, M5, section 0)
# block A also fits DOS with batch_norm_io up to this d (docs/preregistration.md, 2026-11-25)
A_BNIO_MAX_D = 20
# per-path gaps of the inner-bias runs go next to the --out file (main() passes the
# directory to the spawned workers through M5_INNER_DIR)
INNER_DIR = Path(os.environ.get("M5_INNER_DIR", "results/m5_inner"))
DOS_EXTRA: dict = {}  # extra DOSConfig fields (only used by the smoke test)
W_STEPS, W_TRAIN = (300, 1000), (50_000, 200_000, 1_000_000)
R_TRAIN, R_EVAL_SAMPLES, R_EVAL = 200_000, 10, 500_000
PUT_TRAIN, PUT_EVAL = 100_000, 400_000

if os.environ.get("M5_SMOKE"):  # tiny sizes: checks that every block runs end to end
    N_TRAIN, N_EVAL, N_VALID, N_OUTER, N_INNER = 4000, 2000, 2000, 20, 20
    INNER_BIAS_N = (10, 20, 40)
    INNER_DIR = Path(os.environ["M5_SMOKE"]) / "m5_inner"
    DOS_EXTRA = dict(steps=4, batch_size=256)
    W_STEPS, W_TRAIN = (2, 4), (2000, 4000)
    R_TRAIN, R_EVAL_SAMPLES, R_EVAL = 4000, 2, 2000
    PUT_TRAIN, PUT_EVAL = 4000, 4000


def asym_sigma(d: int) -> np.ndarray:
    """Volatilities of the asymmetric max-call, Becker-Cheridito-Jentzen (2019), Sec. 4.1,
    p. 15 (docs/benchmarks.md, section 1.6): sigma_i = 0.08 + 0.32 (i - 1)/(d - 1) for
    d <= 5 and sigma_i = 0.1 + i/(2d) for d > 5, i = 1, ..., d."""
    if d < 2:
        raise ValueError("the asymmetric case needs d >= 2")
    i = np.arange(1, d + 1)
    if d <= 5:
        return 0.08 + 0.32 * (i - 1) / (d - 1)
    return 0.1 + i / (2 * d)


def _setup(d: int, sigma=SIGMA):
    """Payoff, dual model parameters and path simulator; ``sigma`` scalar or shape (d,)."""
    from bermudan.models import simulate_gbm
    from bermudan.payoffs import max_call

    corr = np.eye(d)
    payoff = partial(max_call, k=STRIKE)
    params = dict(s0=S0, delta=DELTA, sigma=sigma, corr=corr)

    def simulate(n_paths, seed_sequence):
        return simulate_gbm(S0, R, DELTA, sigma, corr, TIMES, n_paths, seed_sequence)

    return payoff, params, simulate


def _bases(d: int) -> dict:
    from bermudan.lsm import compact_basis, polynomial_basis, sorted_polynomial_basis

    bases = {"b": compact_basis(STRIKE), "c": sorted_polynomial_basis(2, 3, STRIKE)}
    if d <= POLY_MAX_D:
        bases["a"] = polynomial_basis(2, STRIKE)
    return dict(sorted(bases.items()))


#: limits the memory-heavy phases across the worker processes: training set in memory,
#: LSM design matrices, validation and evaluation paths, inner states of the dual (at
#: d = 20 the evaluation/dual phase alone needs ~4 GB; batch 2, docs/notes.md, M5);
#: a multiprocessing.Semaphore set by the pool initializer (--heavy)
_HEAVY = None
_HELD = False  # this process holds a slot (nested _heavy calls do not wait again)
#: directory of start markers: one file per running task, named after the worker's pid
_RUNNING: Path | None = None


def _init_worker(semaphore, running) -> None:
    global _HEAVY, _RUNNING
    _HEAVY, _RUNNING = semaphore, running


@contextlib.contextmanager
def _heavy(row: dict):
    """Hold one of the --heavy slots; the waiting time is recorded in ``t_wait_heavy``.

    Time measurements inside the block start after the slot is acquired, so they do not
    include the waiting time.
    """
    global _HELD
    if _HELD:
        yield
        return
    # a flag file "<pid>.heavy" next to the start marker says that this process holds a
    # slot: a semaphore is not given back when its holder is killed, so main() releases
    # the slot of a lost task itself. Order: release, then remove the flag (a kill in
    # between costs one extra slot, never a deadlock).
    flag = _RUNNING / f"{os.getpid()}.heavy" if _RUNNING is not None else None
    t0 = time.time()
    if _HEAVY is not None:
        _HEAVY.acquire()
    if flag is not None:
        flag.touch()
    row["t_wait_heavy"] = row.get("t_wait_heavy", 0.0) + time.time() - t0
    _HELD = True
    try:
        yield
    finally:
        _HELD = False
        if _HEAVY is not None:
            _HEAVY.release()
        if flag is not None:
            flag.unlink(missing_ok=True)


def _mean_se(x: np.ndarray) -> tuple[float, float]:
    return float(x.mean()), float(x.std(ddof=1) / math.sqrt(x.size))


def _cash(rules: dict, simulate, payoff, seed: int, role: str, samples: int, size: int):
    """Cash flows of every rule on the same paths, ``samples`` x ``size`` from ``role``."""
    from bermudan.evaluate import exercise_cashflows
    from bermudan.models import stream

    cash = {name: [] for name in rules}
    for j in range(samples):
        paths = simulate(size, stream(seed, role, j))
        for name, rule in rules.items():
            cash[name].append(exercise_cashflows(rule, paths, TIMES, payoff, R)[0])
        del paths
    return {name: np.concatenate(c) for name, c in cash.items()}


def _lower_bounds(
    row: dict, rules: dict, simulate, payoff, seed: int, reference: str, also: tuple = ()
):
    """Lower bound of every rule on the evaluation paths and paired differences
    ``diff_{ref}_{name}`` = ref - name for ``reference`` and every rule in ``also``."""
    with _heavy(row):
        t0 = time.time()
        cash = _cash(rules, simulate, payoff, seed, "evaluation", N_EVAL_SAMPLES, N_EVAL)
        row["t_eval"] = time.time() - t0
    for name, c in cash.items():
        row[f"low_{name}"], row[f"low_se_{name}"] = _mean_se(c)
        for ref in (reference, *also):
            if name != ref and ref in cash:
                row[f"diff_{ref}_{name}"], row[f"diff_se_{ref}_{name}"] = _mean_se(
                    cash[ref] - c
                )


def _validation(row: dict, rules: dict, simulate, payoff, seed: int):
    with _heavy(row):
        cash = _cash(rules, simulate, payoff, seed, "validation", 1, N_VALID)
    for name, c in cash.items():
        row[f"valid_{name}"], row[f"valid_se_{name}"] = _mean_se(c)
    # basis rule (docs/notes.md, M5, section 6): paired differences to the best LSM basis;
    # the smaller basis is chosen if its difference is below 2 paired SE
    lsm = [k for k in cash if k.startswith("lsm_")]
    best = max(lsm, key=lambda k: cash[k].mean())
    row["valid_best_lsm"] = best
    for name in lsm:
        if name != best:
            row[f"valid_diff_{best}_{name}"], row[f"valid_diff_se_{best}_{name}"] = _mean_se(
                cash[best] - cash[name]
            )


def chosen_basis(row: dict, z: float = 2.0) -> str:
    """Basis chosen by the paired validation rule (docs/notes.md, M5.6): the smallest LSM
    basis whose validation value lies within ``z`` paired SE of the best basis."""
    d, best = row["d"], row["valid_best_lsm"]
    size = {"lsm_a": math.comb(d + 2, 2), "lsm_b": d + 3, "lsm_c": 12, "lsm_l3": 18}
    prefix = f"valid_diff_{best}_"
    close = [best] + [
        key[len(prefix):]
        for key in row
        if key.startswith(prefix)
        and row[key] < z * row["valid_diff_se_" + key[len("valid_diff_"):]]
    ]
    return min(close, key=size.__getitem__)


def _gap(row: dict, name: str, rule, params, payoff, seed: int, n_inner: int = N_INNER):
    from bermudan.dual import dual_estimate

    with _heavy(row):
        t0 = time.time()
        res = dual_estimate(rule, params, TIMES, payoff, R, N_OUTER, n_inner, seed)
        t_dual = time.time() - t0
    suffix = name if n_inner == N_INNER else f"{name}_n{n_inner}"
    row[f"gap_{suffix}"], row[f"gap_se_{suffix}"] = res.gap, res.gap_se
    row[f"min_path_gap_{suffix}"] = float(res.path_gaps.min())
    row[f"t_dual_{suffix}"] = t_dual
    return res


def _fit_lsm_all(row: dict, train, payoff, bases: dict) -> dict:
    from bermudan.lsm import fit_lsm

    rules = {}
    for key, basis in bases.items():
        t0 = time.time()
        rules[f"lsm_{key}"] = fit_lsm(train, TIMES, payoff, R, basis)
        row[f"t_fit_lsm_{key}"] = time.time() - t0
        row[f"in_sample_lsm_{key}"] = rules[f"lsm_{key}"].in_sample[0]
    return rules


# --------------------------------------------------------------------------- blocks


def block_p(d: int, seed: int) -> dict:
    """Paper protocol: DOS fresh (paper budget) and LSM (a)-(c) on 500,000 paths."""
    from bermudan.dos import fit_dos_fresh
    from bermudan.models import stream

    payoff, params, simulate = _setup(d)
    row = dict(block="P", d=d, seed=seed)
    with _heavy(row):
        train = simulate(N_TRAIN, stream(seed, "train"))
        rules = _fit_lsm_all(row, train, payoff, _bases(d))
        del train
        gc.collect()
    t0 = time.time()
    rules["dos"] = fit_dos_fresh(simulate, TIMES, payoff, R, dict(seed=seed, **DOS_EXTRA))
    row["t_fit_dos"] = time.time() - t0
    row["stop_at_zero"] = {k: bool(v.stop_at_zero) for k, v in rules.items()}
    _validation(row, rules, simulate, payoff, seed)
    _lower_bounds(row, rules, simulate, payoff, seed, reference="dos")
    for name, rule in rules.items():
        res = _gap(row, name, rule, params, payoff, seed)
        if d == 10 and name in ("dos", "lsm_c"):  # block B: inner bias, same outer paths
            INNER_DIR.mkdir(parents=True, exist_ok=True)
            gaps = {N_INNER: res.path_gaps}
            for n_inner in INNER_BIAS_N:
                if n_inner != N_INNER:
                    gaps[n_inner] = _gap(row, name, rule, params, payoff, seed, n_inner).path_gaps
            np.savez(
                INNER_DIR / f"d{d}_s{seed}_{name}.npz",
                **{f"n{n}": gaps[n] for n in INNER_BIAS_N},
            )
    return row


def block_f(d: int, seed: int) -> dict:
    """Fixed path count: DOS on the same fixed set of 500,000 paths as LSM; LSM (c) refitted
    for the paired difference (deterministic, identical to block P)."""
    from bermudan.dos import fit_dos
    from bermudan.models import stream

    payoff, params, simulate = _setup(d)
    row = dict(block="F", d=d, seed=seed)
    with _heavy(row):
        train = simulate(N_TRAIN, stream(seed, "train"))
        rules = _fit_lsm_all(row, train, payoff, {"c": _bases(d)["c"]})
        t0 = time.time()
        rules["dos_fixed"] = fit_dos(train, TIMES, payoff, R, dict(seed=seed, **DOS_EXTRA))
        row["t_fit_dos_fixed"] = time.time() - t0
        row["in_sample_dos_fixed"] = rules["dos_fixed"].in_sample[0]
        del train
        gc.collect()
    _lower_bounds(row, rules, simulate, payoff, seed, reference="dos_fixed")
    _gap(row, "dos_fixed", rules["dos_fixed"], params, payoff, seed)
    return row


def block_w(d: int, seed: int) -> dict:
    """Value against CPU time: DOS fresh with fewer steps, LSM (c) with fewer/more paths.

    Times are CPU seconds of this process (``time.process_time``, one thread), not wall
    clock: they do not count sleep or time spent waiting for a core. They DO still depend
    on the core type (performance vs. efficiency core), which the scheduler picks; compare
    seeds, not single runs. Run block W only while the machine stays awake (docs/notes.md,
    M5).
    """
    from bermudan.dos import fit_dos_fresh
    from bermudan.lsm import fit_lsm
    from bermudan.models import stream

    payoff, _, simulate = _setup(d)
    row = dict(block="W", d=d, seed=seed)
    rules = {}
    for steps in W_STEPS:
        c0 = time.process_time()
        rules[f"dos_{steps}"] = fit_dos_fresh(
            simulate, TIMES, payoff, R, {**DOS_EXTRA, "seed": seed, "steps": steps}
        )
        row[f"cpu_fit_dos_{steps}"] = time.process_time() - c0
    basis = _bases(d)["c"]
    for n_train in W_TRAIN:
        with _heavy(row):
            train = simulate(n_train, stream(seed, "train"))
            c0 = time.process_time()
            rules[f"lsm_c_{n_train}"] = fit_lsm(train, TIMES, payoff, R, basis)
            row[f"cpu_fit_lsm_c_{n_train}"] = time.process_time() - c0
            del train
            gc.collect()
    _lower_bounds(row, rules, simulate, payoff, seed, reference=f"dos_{W_STEPS[-1]}")
    return row


def block_r(case: str) -> dict:
    """Reference tables of M2/M3 rerun with this repo's fit_lsm (seed 1)."""
    from bermudan.dual import dual_estimate
    from bermudan.evaluate import lower_bound
    from bermudan.lsm import fit_lsm, polynomial_basis
    from bermudan.models import simulate_gbm, stream
    from bermudan.payoffs import put

    seed = 1
    row = dict(block="R", case=case, seed=seed)
    if case == "put":
        times, payoff = np.linspace(0.0, 1.0, 51), partial(put, k=40.0)
        model = (36.0, 0.06, 0.0, 0.2, np.eye(1), times)
        train = simulate_gbm(*model, PUT_TRAIN, stream(seed, "train"))
        evaluation = simulate_gbm(*model, PUT_EVAL, stream(seed, "evaluation"))
        for degree in (2, 3):
            rule = fit_lsm(train, times, payoff, 0.06, polynomial_basis(degree, 40.0))
            row[f"low_poly{degree}"], row[f"low_se_poly{degree}"] = lower_bound(
                rule, evaluation, times, payoff, 0.06
            )
        return row
    d = int(case.removeprefix("maxcall"))
    payoff, params, simulate = _setup(d)
    train = simulate(R_TRAIN, stream(seed, "train"))
    rules = _fit_lsm_all(row, train, payoff, _bases(d))
    del train
    cash = _cash(rules, simulate, payoff, seed, "evaluation", R_EVAL_SAMPLES, R_EVAL)
    for name, c in cash.items():
        row[f"low_{name}"], row[f"low_se_{name}"] = _mean_se(c)
        res = dual_estimate(rules[name], params, TIMES, payoff, R, N_OUTER, N_INNER, seed)
        row[f"gap_{name}"], row[f"gap_se_{name}"] = res.gap, res.gap_se
    return row


def block_l3(d: int, seed: int) -> dict:
    """Check: with equal volatilities basis L3 spans the same space as (c)."""
    from bermudan.lsm import fit_lsm, sorted_polynomial_basis, sorted_sigma_basis
    from bermudan.models import stream

    payoff, _, simulate = _setup(d)
    row = dict(block="L3", d=d, seed=seed)
    train = simulate(N_TRAIN, stream(seed, "train"))
    rules = {
        "lsm_c": fit_lsm(train, TIMES, payoff, R, sorted_polynomial_basis(2, 3, STRIKE)),
        "lsm_l3": fit_lsm(train, TIMES, payoff, R, sorted_sigma_basis(np.full(d, SIGMA), STRIKE)),
    }
    states = simulate(min(N_EVAL, 100_000), stream(seed, "evaluation", 0))
    diffs, flips = [], 0
    for n in range(1, TIMES.size - 1):
        cc, cl = (rules[k].continuation_value(n, states[:, n, :]) for k in ("lsm_c", "lsm_l3"))
        # in the money only: the regression sees only these states, and there g = x1 - K
        # makes the columns g, g^2 of (c) collinear with the monomials, so the minimum-norm
        # coefficients extrapolate differently to g = 0, where the rule never stops anyway
        ok = np.isfinite(cc) & np.isfinite(cl) & (payoff(states[:, n, :]) > 0)
        diffs.append(float(np.max(np.abs(cc[ok] - cl[ok]))) if ok.any() else 0.0)
        flips += int(
            (rules["lsm_c"].should_stop(n, states[:, n, :])
             != rules["lsm_l3"].should_stop(n, states[:, n, :])).sum()
        )
    row["max_abs_continuation_diff"] = max(diffs)
    row["decision_flips"] = flips
    _lower_bounds(row, rules, simulate, payoff, seed, reference="lsm_c")
    return row


def probe(d: int) -> dict:
    """Timing probe: per-step and fixed costs, to calibrate the estimates of the plan."""
    import torch

    torch.set_num_threads(1)
    from bermudan.dos import fit_dos, fit_dos_fresh
    from bermudan.dual import dual_estimate
    from bermudan.evaluate import exercise_cashflows
    from bermudan.models import stream

    payoff, params, simulate = _setup(d)
    row = dict(block="probe", d=d)
    t = {}
    for steps in (30, 90):
        t0 = time.time()
        fresh = fit_dos_fresh(simulate, TIMES, payoff, R, dict(seed=1, steps=steps))
        t[("fresh", steps)] = time.time() - t0
    t0 = time.time()
    train = simulate(N_TRAIN, stream(1, "train"))
    row["t_simulate_train"] = time.time() - t0
    for steps in (30, 90):
        t0 = time.time()
        fit_dos(train, TIMES, payoff, R, dict(seed=1, steps=steps))
        t[("fixed", steps)] = time.time() - t0
    full = 3000 + d
    for mode in ("fresh", "fixed"):
        per_step = (t[(mode, 90)] - t[(mode, 30)]) / 60
        row[f"dos_{mode}_per_step"] = per_step
        row[f"dos_{mode}_overhead"] = t[(mode, 30)] - 30 * per_step
        row[f"est_dos_{mode}_full_min"] = (row[f"dos_{mode}_overhead"] + full * per_step) / 60
    lsm = _fit_lsm_all(row, train, payoff, _bases(d))
    del train
    gc.collect()
    t0 = time.time()
    paths = simulate(N_EVAL, stream(1, "evaluation", 0))
    row["t_simulate_eval_chunk"] = time.time() - t0
    for name, rule in [("dos", fresh), *lsm.items()]:
        t0 = time.time()
        exercise_cashflows(rule, paths, TIMES, payoff, R)
        row[f"t_eval_chunk_{name}"] = time.time() - t0
        t0 = time.time()
        dual_estimate(rule, params, TIMES, payoff, R, 100, 100, 1)
        row[f"est_dual_{name}_min"] = (time.time() - t0) * 100 / 60  # 1000 x 1000 = 100 x
    return row


def block_b(d: int, seed: int) -> dict:
    """Inner-simulation bias at any d (block B of section 6 was d = 10 inside P).

    LSM (c) and DOS refitted exactly as in block P (same streams and settings, so the
    rules and the gaps at N_INNER inner paths reproduce the P row of this (d, seed)); gaps
    on the same outer paths for every n_inner in INNER_BIAS_N, per-path gaps saved, and
    the GLS fit gap(n) = delta + c/n.
    """
    from bermudan.dos import fit_dos_fresh
    from bermudan.dual import inner_bias_from_paths
    from bermudan.models import stream

    payoff, params, simulate = _setup(d)
    row = dict(block="B", d=d, seed=seed)
    with _heavy(row):
        train = simulate(N_TRAIN, stream(seed, "train"))
        rules = _fit_lsm_all(row, train, payoff, {"c": _bases(d)["c"]})
        del train
        gc.collect()
    t0 = time.time()
    rules["dos"] = fit_dos_fresh(simulate, TIMES, payoff, R, dict(seed=seed, **DOS_EXTRA))
    row["t_fit_dos"] = time.time() - t0
    INNER_DIR.mkdir(parents=True, exist_ok=True)
    for name, rule in rules.items():
        gaps = {n: _gap(row, name, rule, params, payoff, seed, n).path_gaps for n in INNER_BIAS_N}
        np.savez(INNER_DIR / f"d{d}_s{seed}_{name}.npz", **{f"n{n}": gaps[n] for n in INNER_BIAS_N})
        fit = inner_bias_from_paths(INNER_BIAS_N, [gaps[n] for n in INNER_BIAS_N])
        row[f"bias_delta_{name}"], row[f"bias_c_{name}"] = fit.delta, fit.c
        row[f"bias_delta_se_{name}"] = float(math.sqrt(fit.cov[0, 0]))
        row[f"bias_c_se_{name}"] = float(math.sqrt(fit.cov[1, 1]))
        row[f"bias_chi2_{name}"] = fit.chi2
    return row


def block_n(d: int, seed: int) -> dict:
    """Sensitivity of DOS to the batch-norm layout (BCJ do not fix it; notes M4.2-M4.3).

    DOS default (refitted as in block P, so it reproduces the P row) and DOS with
    ``batch_norm_io`` (batch norm also on the input and the output logit), both with the
    paper budget, on the same evaluation and outer paths; paired difference default - bnio.
    The headline of M5 stays the default; this block is a sensitivity analysis only.
    """
    from bermudan.dos import fit_dos_fresh

    payoff, params, simulate = _setup(d)
    row = dict(block="N", d=d, seed=seed)
    rules = {}
    for name, extra in (("dos", {}), ("dos_bnio", {"batch_norm_io": True})):
        t0 = time.time()
        rules[name] = fit_dos_fresh(
            simulate, TIMES, payoff, R, dict(seed=seed, **extra, **DOS_EXTRA)
        )
        row[f"t_fit_{name}"] = time.time() - t0
    row["stop_at_zero"] = {k: bool(v.stop_at_zero) for k, v in rules.items()}
    _lower_bounds(row, rules, simulate, payoff, seed, reference="dos")
    for name, rule in rules.items():
        _gap(row, name, rule, params, payoff, seed)
    return row


def block_a(d: int, seed: int) -> dict:
    """Asymmetric max-call (BCJ Table 2, s0 = 100): LSM (b), (c), L3 and DOS default; for
    d <= A_BNIO_MAX_D also DOS with ``batch_norm_io`` ("dos_bnio", sensitivity only).

    Same protocol as block P: LSM on N_TRAIN paths, DOS fresh with the paper budget,
    basis choice on the validation paths (paired rule, docs/notes.md, M5, section 6),
    lower bounds on the common evaluation paths, gaps of every rule. Hypotheses HA1-HA4
    in docs/preregistration.md (2026-11-25), written before the first run.
    """
    from bermudan.dos import fit_dos_fresh
    from bermudan.lsm import compact_basis, sorted_polynomial_basis, sorted_sigma_basis
    from bermudan.models import stream

    sigma = asym_sigma(d)
    payoff, params, simulate = _setup(d, sigma)
    row = dict(block="A", d=d, seed=seed, sigma=sigma.tolist())
    bases = {
        "b": compact_basis(STRIKE),
        "c": sorted_polynomial_basis(2, 3, STRIKE),
        "l3": sorted_sigma_basis(sigma, STRIKE),
    }
    probe_s = np.full((2, d), S0) * np.linspace(1.0, 1.1, d)
    row["n_basis"] = {k: int(b(probe_s, payoff(probe_s)).shape[1]) for k, b in bases.items()}
    with _heavy(row):
        train = simulate(N_TRAIN, stream(seed, "train"))
        rules = _fit_lsm_all(row, train, payoff, bases)
        del train
        gc.collect()
    t0 = time.time()
    rules["dos"] = fit_dos_fresh(simulate, TIMES, payoff, R, dict(seed=seed, **DOS_EXTRA))
    row["t_fit_dos"] = time.time() - t0
    if d <= A_BNIO_MAX_D:
        t0 = time.time()
        rules["dos_bnio"] = fit_dos_fresh(
            simulate, TIMES, payoff, R, dict(seed=seed, batch_norm_io=True, **DOS_EXTRA)
        )
        row["t_fit_dos_bnio"] = time.time() - t0
    row["stop_at_zero"] = {k: bool(v.stop_at_zero) for k, v in rules.items()}
    _validation(row, rules, simulate, payoff, seed)
    _lower_bounds(row, rules, simulate, payoff, seed, reference="dos", also=("dos_bnio",))
    for name, rule in rules.items():
        _gap(row, name, rule, params, payoff, seed)
    return row


def block_a2(d: int, seed: int) -> dict:
    """Asymmetric max-call, DOS with ``batch_norm_io`` (D2) at the d where block A ran D1
    only (docs/preregistration.md, 2026-11-26: documented change of the D2 reading rule,
    prediction and reading rule written before the run).

    LSM (c) and L3 are refitted as in block A (deterministic: their lower bounds must
    reproduce the block A rows bit for bit), D2 is fitted with the paper budget, and all
    three are evaluated on the evaluation paths of block A, so D2 - L3 and D2 - (c) are
    paired. Gap of D2 only (the LSM gaps are in block A). No D1 refit: D2 - D1 is the
    difference of the two means on the same paths.
    """
    from bermudan.dos import fit_dos_fresh
    from bermudan.lsm import sorted_polynomial_basis, sorted_sigma_basis
    from bermudan.models import stream

    sigma = asym_sigma(d)
    payoff, params, simulate = _setup(d, sigma)
    row = dict(block="A2", d=d, seed=seed, sigma=sigma.tolist())
    bases = {"c": sorted_polynomial_basis(2, 3, STRIKE), "l3": sorted_sigma_basis(sigma, STRIKE)}
    with _heavy(row):
        train = simulate(N_TRAIN, stream(seed, "train"))
        rules = _fit_lsm_all(row, train, payoff, bases)
        del train
        gc.collect()
    t0 = time.time()
    rules["dos_bnio"] = fit_dos_fresh(
        simulate, TIMES, payoff, R, dict(seed=seed, batch_norm_io=True, **DOS_EXTRA)
    )
    row["t_fit_dos_bnio"] = time.time() - t0
    row["stop_at_zero"] = {k: bool(v.stop_at_zero) for k, v in rules.items()}
    _lower_bounds(row, rules, simulate, payoff, seed, reference="dos_bnio")
    _gap(row, "dos_bnio", rules["dos_bnio"], params, payoff, seed)
    return row


TASKS = {
    "P": block_p, "F": block_f, "W": block_w, "L3": block_l3,
    "B": block_b, "N": block_n, "A": block_a, "A2": block_a2,
}


def run_task(args):
    import torch

    torch.set_num_threads(1)
    kind, key = args
    if _RUNNING is not None:  # start marker: lets main() notice a worker killed mid-task
        tmp = _RUNNING / f"{os.getpid()}.tmp"
        tmp.write_text(json.dumps([kind, key]))
        tmp.rename(_RUNNING / f"{os.getpid()}.json")
    t0, m0, c0 = time.time(), time.monotonic(), time.process_time()
    if kind == "probe":
        row = probe(key)
    elif kind == "R":
        row = block_r(key)
    else:
        row = TASKS[kind](*key)
    row["t_total"] = time.time() - t0
    # sleep detection: time.monotonic() is mach_absolute_time() on macOS, which stops
    # while the machine sleeps, time.time() does not. A task that ran across a sleep has
    # wall-clock times that are not run times; its rows are excluded from timing analyses.
    row["t_start_wall"], row["t_end_wall"] = t0, time.time()
    row["sleep_s"] = row["t_total"] - (time.monotonic() - m0)
    row["slept"] = bool(row["sleep_s"] > 5.0)
    row["cpu_total"] = time.process_time() - c0
    # peak resident memory of this task's process (bytes on macOS, KiB on Linux)
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    row["max_rss_gb"] = rss / (1e9 if sys.platform == "darwin" else 1e6)
    return row


def _key(row: dict):
    return (row["block"], row.get("d"), row.get("seed"), row.get("case"))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("mode", choices=["probe", "run"])
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--blocks",
        nargs="+",
        default=["P"],
        choices=["R", "P", "F", "W", "L3", "B", "N", "A", "A2"],
    )
    parser.add_argument(
        "--task", action="append", default=[], metavar="BLOCK:D:SEED",
        help="explicit task, repeatable; replaces the grid of --blocks/--dims/--seeds",
    )
    parser.add_argument("--dims", nargs="+", type=int, default=[2, 5, 10])
    parser.add_argument("--seeds", type=int, default=5, help="seeds 1..SEEDS")
    parser.add_argument("--jobs", type=int, default=8)
    parser.add_argument(
        "--heavy", type=int, default=0,
        help="at most this many tasks in a memory-heavy phase at once (0: no limit)",
    )
    args = parser.parse_args()
    if not os.environ.get("M5_SMOKE"):
        os.environ["M5_INNER_DIR"] = str(args.out.parent / "m5_inner")

    done = set()
    if args.out.exists():
        done = {_key(json.loads(x)) for x in args.out.read_text().splitlines()}
    tasks = []
    if args.mode == "probe":
        tasks = [("probe", d) for d in args.dims if ("probe", d, None, None) not in done]
    elif args.task:
        for spec in args.task:
            block, d, seed = spec.split(":")
            if block not in TASKS:
                parser.error(f"--task {spec}: block must be one of {sorted(TASKS)}")
            if (block, int(d), int(seed), None) not in done:
                tasks.append((block, (int(d), int(seed))))
    else:
        for block in args.blocks:
            if block == "R":
                for case in ("put", "maxcall2", "maxcall5", "maxcall10"):
                    if ("R", None, 1, case) not in done:
                        tasks.append(("R", case))
            elif block == "L3":
                if ("L3", 10, 1, None) not in done:
                    tasks.append(("L3", (10, 1)))
            else:
                for d in args.dims:
                    for seed in range(1, args.seeds + 1):
                        if (block, d, seed, None) not in done:
                            tasks.append((block, (d, seed)))
    # longest tasks first, so that the pool is not left waiting for one long run at the end
    order = {"P": 0, "A": 0, "A2": 0, "B": 0, "N": 0, "W": 1, "F": 2, "R": 3, "L3": 4, "probe": 0}
    tasks.sort(key=lambda t: (order[t[0]], -(t[1][0] if isinstance(t[1], tuple) else 0)))
    print(f"{len(tasks)} tasks", flush=True)
    # A worker killed from outside (e.g. by macOS under memory pressure) loses its task, and
    # multiprocessing.Pool would wait for that result forever. Each task writes a start
    # marker named after its worker's pid; a marker whose process is gone while its task
    # has no result after LOST_GRACE seconds means the task was lost, and it is submitted
    # again (at most MAX_ATTEMPTS runs in all). Other tasks are not touched. One invocation
    # per --out file at a time (the marker directory belongs to it).
    running = args.out.with_name(args.out.name + ".running")
    running.mkdir(exist_ok=True)
    for stale in running.iterdir():
        stale.unlink()
    ctx = get_context("spawn")
    semaphore = ctx.Semaphore(args.heavy) if args.heavy > 0 else None
    failed = []
    with ctx.Pool(args.jobs, _init_worker, (semaphore, running), maxtasksperchild=1) as pool:
        pending = {t: (pool.apply_async(run_task, (t,)), 1) for t in tasks}
        dead_since: dict[int, float] = {}
        while pending:
            time.sleep(2)
            for task, (res, _) in list(pending.items()):
                if res.ready():
                    row = res.get()
                    with args.out.open("a") as f:
                        f.write(json.dumps(row) + "\n")
                    print(json.dumps({k: row[k] for k in ("block", "d", "seed", "case",
                                                          "t_total") if k in row}), flush=True)
                    del pending[task]
            for marker in running.glob("*.json"):
                pid, task = int(marker.stem), _task(json.loads(marker.read_text()))
                if task not in pending:
                    marker.unlink()
                    continue
                if _alive(pid):
                    continue
                if time.time() - dead_since.setdefault(pid, time.time()) < LOST_GRACE:
                    continue  # its result may still be on the way
                marker.unlink()
                del dead_since[pid]
                flag = running / f"{pid}.heavy"
                held = flag.exists()
                if held:  # it died holding a --heavy slot: give the slot back
                    flag.unlink()
                    if semaphore is not None:
                        semaphore.release()
                attempts = pending[task][1]
                lost = {"lost": task, "pid": pid, "attempts": attempts, "slot_released": held}
                if attempts >= MAX_ATTEMPTS:
                    failed.append(task)
                    del pending[task]
                    print(json.dumps({**lost, "given_up": True}), flush=True)
                else:
                    pending[task] = (pool.apply_async(run_task, (task,)), attempts + 1)
                    print(json.dumps({**lost, "rescheduled": True}), flush=True)
    return 1 if failed else 0


LOST_GRACE, MAX_ATTEMPTS = 60.0, 2


def _task(x: list) -> tuple:
    """Task tuple back from its JSON form (the key is a (d, seed) pair or a case name)."""
    kind, key = x
    return kind, tuple(key) if isinstance(key, list) else key


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True


if __name__ == "__main__":
    raise SystemExit(main())
