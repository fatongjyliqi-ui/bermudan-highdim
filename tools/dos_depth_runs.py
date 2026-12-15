#!/usr/bin/env python
"""Depth test for DOS: one vs. two hidden layers of width d + 40 (BCJ 2019, Sec. 4.1).

    python tools/dos_depth_runs.py --out results/dos_depth.jsonl --cash-dir CASH_DIR \
        --layers 1 2 --dim 10 --seeds 4 --jobs 8
    python tools/dos_depth_runs.py --out results/dos_depth.jsonl --cash-dir CASH_DIR --summary

BCJ write "I = 2, q_1 = q_2 = d + 40", while their definition (8) gives a network of depth
I exactly I - 1 hidden layers. Reading A: one hidden layer; reading B (default of this
package): two. The expectation and the decision rule were written into
docs/preregistration.md before the first run.

One task = one (layers, seed): ``fit_dos_fresh`` with the paper budget (3000 + d steps,
batches of 8192 fresh paths), lower bound on 4 x 250,000 evaluation paths from
``stream(seed, "evaluation", j)`` (the protocol of the prototype's validation runs, so
reading B can be compared with its stored rows), duality gap with 1000 outer x 1000 inner
paths. Both readings of one seed see the same evaluation paths; the per-path cash flows
are saved to ``--cash-dir`` so that ``--summary`` can form the paired difference A - B.

Model: symmetric max-call, K = 100, r = 5 %, delta = 10 %, sigma = 20 %, rho = 0, T = 3,
t_n = n / 3, s0 = 100 (docs/benchmarks.md).
"""

from __future__ import annotations

import os

# one thread per task: the tasks run in parallel processes
for _var in ("OMP", "MKL", "OPENBLAS", "VECLIB_MAXIMUM"):
    os.environ.setdefault(f"{_var}_NUM_THREADS", "1")

import argparse  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import time  # noqa: E402
from functools import partial  # noqa: E402
from multiprocessing import get_context  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

TIMES = np.linspace(0.0, 3.0, 10)
R, DELTA, SIGMA, STRIKE, S0 = 0.05, 0.1, 0.2, 100.0, 100.0
N_EVAL_SAMPLES, N_EVAL = 4, 250_000
N_OUTER = N_INNER = 1000
#: BCJ (2019), Table 1, p. 16, d = 10, s0 = 100: L-hat, U-hat, 95 % CI
BCJ_10 = dict(low=38.321, up=38.353, ci=(38.300, 38.367))


def task(args: tuple[int, int, int, str, int | None]) -> dict:
    layers, d, seed, cash_dir, steps = args
    import torch

    torch.set_num_threads(1)
    from bermudan.dos import fit_dos_fresh
    from bermudan.dual import dual_estimate
    from bermudan.evaluate import exercise_cashflows
    from bermudan.models import simulate_gbm, stream
    from bermudan.payoffs import max_call

    payoff = partial(max_call, k=STRIKE)
    corr = np.eye(d)
    params = dict(s0=S0, delta=DELTA, sigma=SIGMA, corr=corr)

    def simulate(n_paths, seed_sequence):
        return simulate_gbm(S0, R, DELTA, SIGMA, corr, TIMES, n_paths, seed_sequence)

    config = dict(hidden_layers=layers, seed=seed)
    if steps is not None:
        config["steps"] = steps
    t0 = time.time()
    rule = fit_dos_fresh(simulate, TIMES, payoff, R, config)
    t_fit = time.time() - t0

    cash = np.concatenate(
        [
            exercise_cashflows(rule, simulate(N_EVAL, stream(seed, "evaluation", j)), TIMES,
                               payoff, R)[0]
            for j in range(N_EVAL_SAMPLES)
        ]
    )
    np.save(Path(cash_dir) / f"cash_d{d}_l{layers}_s{seed}.npy", cash)
    t0 = time.time()
    res = dual_estimate(rule, params, TIMES, payoff, R, N_OUTER, N_INNER, seed)
    return dict(
        layers=layers, d=d, seed=seed, steps=steps, n_eval=int(cash.size),
        low=float(cash.mean()), low_se=float(cash.std(ddof=1) / math.sqrt(cash.size)),
        gap=res.gap, gap_se=res.gap_se, min_path_gap=float(res.path_gaps.min()),
        stop_at_zero=rule.stop_at_zero,
        n_parameters=int(sum(p.numel() for p in rule.nets[1].parameters())),
        t_fit=t_fit, t_dual=time.time() - t0,
    )


def summary(rows: list[dict], cash_dir: Path, d: int) -> None:
    by = {(r["layers"], r["seed"]): r for r in rows if r["d"] == d}
    seeds = sorted({s for (_, s) in by})
    for layers in (1, 2):
        rs = [by[(layers, s)] for s in seeds if (layers, s) in by]
        if not rs:
            continue
        lows = np.array([r["low"] for r in rs])
        gaps = np.array([r["gap"] for r in rs])
        se = lows.std(ddof=1) / math.sqrt(lows.size) if lows.size > 1 else math.nan
        print(f"layers={layers}: params {rs[0]['n_parameters']}, seeds {[r['seed'] for r in rs]}")
        for r in rs:
            print(
                f"  seed {r['seed']}: L {r['low']:.4f} ({r['low_se']:.4f})  gap {r['gap']:.4f} "
                f"({r['gap_se']:.4f})  U {r['low'] + r['gap']:.4f}  fit {r['t_fit'] / 60:.0f} min"
            )
        print(f"  mean over seeds: L {lows.mean():.4f} (se {se:.4f}), gap {gaps.mean():.4f}, "
              f"U {lows.mean() + gaps.mean():.4f}")
    diffs = []
    for s in seeds:
        files = [cash_dir / f"cash_d{d}_l{layers}_s{s}.npy" for layers in (1, 2)]
        if all(f.exists() for f in files):
            a, b = (np.load(f) for f in files)
            diffs.append((s, float((a - b).mean()), float((a - b).std(ddof=1) / math.sqrt(a.size))))
    if diffs:
        print("paired difference A - B (one minus two hidden layers), same evaluation paths:")
        for s, m, se in diffs:
            print(f"  seed {s}: {m:+.4f} ({se:.4f})")
        m = np.array([x for _, x, _ in diffs])
        se = m.std(ddof=1) / math.sqrt(m.size) if m.size > 1 else math.nan
        print(f"  mean over seeds: {m.mean():+.4f} (se {se:.4f}), z = {m.mean() / se:+.2f}")
    if d == 10:
        print(f"BCJ d = 10: L {BCJ_10['low']}, U {BCJ_10['up']}, CI {BCJ_10['ci']}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--cash-dir", type=Path, required=True)
    parser.add_argument("--layers", nargs="+", type=int, default=[1, 2])
    parser.add_argument("--dim", type=int, default=10)
    parser.add_argument("--seeds", type=int, default=4, help="seeds 1..SEEDS")
    parser.add_argument("--jobs", type=int, default=8)
    parser.add_argument("--steps", type=int, help="override the training steps (smoke test)")
    parser.add_argument("--summary", action="store_true", help="only summarise --out")
    args = parser.parse_args()

    rows = [json.loads(x) for x in args.out.read_text().splitlines()] if args.out.exists() else []
    if args.summary:
        summary(rows, args.cash_dir, args.dim)
        return 0
    args.cash_dir.mkdir(parents=True, exist_ok=True)
    done = {(r["layers"], r["d"], r["seed"], r["steps"]) for r in rows}
    tasks = [
        (layers, args.dim, seed, str(args.cash_dir), args.steps)
        for seed in range(1, args.seeds + 1)
        for layers in args.layers
        if (layers, args.dim, seed, args.steps) not in done
    ]
    with get_context("spawn").Pool(args.jobs) as pool:
        for row in pool.imap_unordered(task, tasks):
            with args.out.open("a") as f:
                f.write(json.dumps(row) + "\n")
            print(json.dumps(row), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
