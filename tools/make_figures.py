"""Figures of the README (M6) from the M5 result files; nothing is simulated here.

usage: python tools/make_figures.py [--results results] [--out docs/figures]

Writes, each in a light and a dark variant (``<name>_light.svg``, ``<name>_dark.svg``):

- ``dos_minus_lsm``: paired difference L_DOS - L_LSM against d, symmetric (DOS - (c)) and
  asymmetric (DOS - L3) side by side, for both DOS layouts D1 and D2.
- ``relative_gap``: (U - L)/L against d for every rule, both models.
- ``value_vs_cpu``: block W, lower bound against the CPU time of the fit, d = 10 and 50.

Distances are in % of the reference price (docs/notes.md, M5.0). Error bars are 95 %
intervals over seeds, t quantile with n - 1 degrees of freedom times the seed-se (5 seeds:
2.78, 3 seeds: 4.30); they contain training and evaluation noise.

The data preparation (``figure_data``) needs numpy and scipy only, so it is tested without
matplotlib; plotting needs the optional extra ``plots``.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
from scipy import stats

DIMS = (2, 5, 10, 20, 50, 100)
# reference prices for "% of price" (docs/notes.md, M5.0): AB lattice (d = 2) and BCJ
# Table 1 point estimates (symmetric), BCJ Table 2 point estimates (asymmetric)
PRICE = {
    "sym": {2: 13.902, 5: 26.159, 10: 38.337, 20: 51.668, 50: 69.736, 100: 83.584},
    "asym": {2: 19.808, 5: 37.985, 10: 104.741, 20: 149.779, 50: 227.886, 100: 302.765},
}


def load(path: Path) -> list[dict]:
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def by_key(rows: list[dict], block: str) -> dict[tuple[int, int], dict]:
    return {(r["d"], r["seed"]): r for r in rows if r.get("block") == block}


def summary(values) -> tuple[float, float, int]:
    """Mean, half-width of the 95 % t interval over seeds, number of seeds."""
    v = np.asarray(values, dtype=float)
    n = v.size
    if n < 2:
        raise ValueError("need at least two seeds for an interval")
    se = v.std(ddof=1) / math.sqrt(n)
    return float(v.mean()), float(stats.t.ppf(0.975, n - 1) * se), n


def _series(per_seed: dict[int, list[float]], model: str) -> dict[int, tuple[float, float, int]]:
    """Per-seed distances in price units -> {d: (mean %, half-width %, n)}."""
    out = {}
    for d, vals in sorted(per_seed.items()):
        if len(vals) >= 2:
            m, h, n = summary(np.asarray(vals) / PRICE[model][d] * 100.0)
            out[d] = (m, h, n)
    return out


def figure_data(results: Path) -> dict:
    p = by_key(load(results / "m5.jsonl"), "P")
    n = by_key(load(results / "m5_followup.jsonl"), "N")
    a = by_key(load(results / "m5_asym.jsonl"), "A")
    a2 = by_key(load(results / "m5_asym_d2.jsonl"), "A2")
    w = [r for r in load(results / "m5_w.jsonl") if r.get("block") == "W"]

    def collect(rows, fn):
        per = {}
        for (d, _), r in sorted(rows.items()):
            x = fn(d, r)
            if x is not None:
                per.setdefault(d, []).append(x)
        return per

    data: dict = {"dos_minus_lsm": {}, "relative_gap": {}, "value_vs_cpu": {}}
    # (i) paired differences. Symmetric D2 (block N) is on the evaluation paths of block P,
    # so D2 - (c) is the difference of the two means on the same paths.
    data["dos_minus_lsm"]["sym"] = {
        "D1": _series(collect(p, lambda d, r: r["diff_dos_lsm_c"]), "sym"),
        "D2": _series(
            collect(n, lambda d, r: r["low_dos_bnio"] - p[(d, r["seed"])]["low_lsm_c"]), "sym"
        ),
    }
    d2_asym = collect(a, lambda d, r: r.get("diff_dos_bnio_lsm_l3"))
    for d, vals in collect(a2, lambda d, r: r["diff_dos_bnio_lsm_l3"]).items():
        d2_asym.setdefault(d, []).extend(vals)
    data["dos_minus_lsm"]["asym"] = {
        "D1": _series(collect(a, lambda d, r: r["diff_dos_lsm_l3"]), "asym"),
        "D2": d2_asym and _series(d2_asym, "asym"),
    }

    # (ii) relative gap (U - L)/L in %, per seed gap/L
    def rel(rows, rule):
        return collect(rows, lambda d, r: 100 * r[f"gap_{rule}"] / r[f"low_{rule}"]
                       if f"gap_{rule}" in r else None)

    def gap_series(per):
        return {d: summary(v) for d, v in sorted(per.items()) if len(v) >= 2}

    asym_d2 = rel(a, "dos_bnio")
    for d, vals in rel(a2, "dos_bnio").items():
        asym_d2.setdefault(d, []).extend(vals)
    data["relative_gap"]["sym"] = {
        "DOS D1": gap_series(rel(p, "dos")),
        "DOS D2": gap_series(rel(n, "dos_bnio")),
        "LSM (a)": gap_series(rel(p, "lsm_a")),
        "LSM (b)": gap_series(rel(p, "lsm_b")),
        "LSM (c)": gap_series(rel(p, "lsm_c")),
    }
    data["relative_gap"]["asym"] = {
        "DOS D1": gap_series(rel(a, "dos")),
        "DOS D2": gap_series(asym_d2),
        "LSM (b)": gap_series(rel(a, "lsm_b")),
        "LSM (c)": gap_series(rel(a, "lsm_c")),
        "LSM L3": gap_series(rel(a, "lsm_l3")),
    }

    # (iii) block W: L - L(LSM (c), 10^6 paths) in % of price, paired per seed, against CPU s
    for d in sorted({r["d"] for r in w}):
        rows = [r for r in w if r["d"] == d]
        ref = "diff_dos_1000_lsm_c_1000000"
        # name -> (CPU key, key of DOS 1000 - rule, or None for DOS 1000 itself)
        spec = {"DOS 300 steps": ("cpu_fit_dos_300", "diff_dos_1000_dos_300"),
                "DOS 1000 steps": ("cpu_fit_dos_1000", None)}
        for k in (50000, 200000, 1000000):
            spec[f"LSM (c) {k}"] = (f"cpu_fit_lsm_c_{k}", f"diff_dos_1000_lsm_c_{k}")
        points = {}
        for name, (cpu_key, diff_key) in spec.items():
            cpu = np.array([r[cpu_key] for r in rows])
            # rule - LSM (c) 10^6 = (DOS 1000 - LSM 10^6) - (DOS 1000 - rule), paired per seed
            diff = np.array([r[ref] - (r[diff_key] if diff_key else 0.0) for r in rows])
            m, h, n_s = summary(diff / PRICE["sym"][d] * 100)
            points[name] = dict(cpu_median=float(np.median(cpu)), cpu_min=float(cpu.min()),
                                cpu_max=float(cpu.max()), mean=m, half=h, n=n_s)
        data["value_vs_cpu"][d] = points
    return data


# --------------------------------------------------------------------------- plotting

# Reference palette of the dataviz method, first six slots in their fixed order (validated
# there for adjacent pairs in both modes); colour follows the rule, not its rank.
THEMES = {
    "light": dict(surface="#fcfcfb", text="#0b0b0b", muted="#52514e",
                  series=["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300"]),
    "dark": dict(surface="#1a1a19", text="#f0efec", muted="#c3c2b7",
                 series=["#3987e5", "#d95926", "#199e70", "#c98500", "#d55181", "#0ca30c"]),
}
RULES = ["DOS D1", "DOS D2", "LSM (c)", "LSM L3", "LSM (b)", "LSM (a)"]  # colour slots 1-6
MARKERS = {"DOS D1": "o", "DOS D2": "s", "LSM (c)": "^", "LSM L3": "D", "LSM (b)": "v",
           "LSM (a)": "P"}


def _style(plt, theme: dict):
    plt.rcParams.update({
        "figure.facecolor": theme["surface"], "axes.facecolor": theme["surface"],
        "savefig.facecolor": theme["surface"], "text.color": theme["text"],
        "axes.labelcolor": theme["text"], "axes.edgecolor": theme["muted"],
        "xtick.color": theme["muted"], "ytick.color": theme["muted"],
        "axes.grid": True, "grid.color": theme["muted"], "grid.alpha": 0.18,
        "grid.linewidth": 0.6, "axes.spines.top": False, "axes.spines.right": False,
        "font.size": 9, "axes.titlesize": 10, "legend.frameon": False,
        "lines.linewidth": 2, "lines.markersize": 6, "svg.hashsalt": "bermudan-highdim",
        "svg.fonttype": "path",
    })


def _dims_axis(ax):
    ax.set_xscale("log")
    ax.set_xticks(DIMS)
    ax.set_xticklabels([str(d) for d in DIMS])
    ax.minorticks_off()
    ax.set_xlabel("dimension d")


def plot_all(data: dict, out: Path) -> list[Path]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out.mkdir(parents=True, exist_ok=True)
    written = []
    for mode, theme in THEMES.items():
        _style(plt, theme)
        colour = dict(zip(RULES, theme["series"], strict=True))

        # (i) DOS - LSM
        fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.4), sharey=True)
        titles = {"sym": "symmetric: DOS − LSM (c)", "asym": "asymmetric: DOS − LSM L3"}
        for ax, model in zip(axes, ("sym", "asym"), strict=True):
            ax.axhline(0.0, color=theme["muted"], linewidth=1)
            for k, (layout, ser) in enumerate(data["dos_minus_lsm"][model].items()):
                rule = f"DOS {layout}"
                ds = list(ser)
                ms = [ser[d][0] for d in ds]
                hs = [ser[d][1] for d in ds]
                xs = [d * (0.96 if k == 0 else 1.04) for d in ds]  # small dodge
                ax.errorbar(xs, ms, yerr=hs, color=colour[rule], marker=MARKERS[rule],
                            linestyle="-" if layout == "D1" else "--", capsize=2,
                            elinewidth=1, label=rule + ("" if len(ds) == 6 else
                                                        f" (d = {', '.join(map(str, ds))})"))
            _dims_axis(ax)
            ax.set_title(titles[model], loc="left")
            ax.legend(loc="lower left")
        axes[0].set_ylabel("paired difference of lower bounds, % of price")
        fig.tight_layout()
        written.append(_save(fig, out / f"dos_minus_lsm_{mode}.svg"))
        plt.close(fig)

        # (ii) relative gap
        fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.4), sharey=True)
        titles = {"sym": "symmetric", "asym": "asymmetric"}
        for ax, model in zip(axes, ("sym", "asym"), strict=True):
            for rule, ser in data["relative_gap"][model].items():
                ds = list(ser)
                ms = [ser[d][0] for d in ds]
                ax.errorbar(ds, ms, yerr=[ser[d][1] for d in ds], color=colour[rule],
                            marker=MARKERS[rule], capsize=2, elinewidth=1, label=rule,
                            linestyle="-" if rule.startswith("DOS") else "--")
            _dims_axis(ax)
            ax.set_yscale("log")
            ax.set_title(titles[model], loc="left")
        axes[0].set_ylabel("relative gap (U − L)/L, %")
        handles = {}
        for ax in axes:  # one legend for both panels, every rule once, in colour order
            for h, lab in zip(*ax.get_legend_handles_labels(), strict=True):
                handles.setdefault(lab, h)
        order = [r for r in RULES if r in handles]
        fig.legend([handles[r] for r in order], order, loc="lower center", ncol=len(order))
        fig.tight_layout(rect=(0, 0.08, 1, 1))
        written.append(_save(fig, out / f"relative_gap_{mode}.svg"))
        plt.close(fig)

        # (iii) value vs CPU time
        vc = data["value_vs_cpu"]
        fig, axes = plt.subplots(1, len(vc), figsize=(8.4, 3.2), sharey=True)
        for ax, (d, pts) in zip(np.atleast_1d(axes), vc.items(), strict=True):
            ax.axhline(0.0, color=theme["muted"], linewidth=1)
            labels = {"DOS 300 steps": "300 steps", "DOS 1000 steps": "1000 steps",
                      "LSM (c) 50000": "5·10⁴", "LSM (c) 200000": "2·10⁵",
                      "LSM (c) 1000000": "10⁶ paths"}
            for name, q in pts.items():
                rule = "DOS D1" if name.startswith("DOS") else "LSM (c)"
                x = q["cpu_median"]
                ax.errorbar(x, q["mean"], yerr=q["half"],
                            xerr=[[x - q["cpu_min"]], [q["cpu_max"] - x]],
                            color=colour[rule], marker=MARKERS[rule], capsize=2, elinewidth=1,
                            label="DOS D1, 300 / 1000 training steps" if name == "DOS 300 steps"
                            else "LSM (c)" if name == "LSM (c) 50000" else None)
                ax.annotate(labels[name], (x, q["mean"]),
                            xytext=(0, -14 if rule == "LSM (c)" else 8),
                            textcoords="offset points", ha="center", fontsize=8,
                            color=theme["text"])
            ax.set_xscale("log")
            ax.set_xlim(0.2, 2e4)
            ax.legend(loc="lower left")
            ax.set_xlabel("CPU seconds of the fit (median, min-max)")
            ax.set_title(f"symmetric, d = {d}", loc="left")
        np.atleast_1d(axes)[0].set_ylabel("L − L(LSM (c), 10⁶ paths), % of price")
        fig.tight_layout()
        written.append(_save(fig, out / f"value_vs_cpu_{mode}.svg"))
        plt.close(fig)
    return written


def _save(fig, path: Path) -> Path:
    fig.savefig(path, format="svg", metadata={"Date": None})
    return path


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument("--out", type=Path, default=Path("docs/figures"))
    args = parser.parse_args(argv)
    for path in plot_all(figure_data(args.results), args.out):
        print(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
