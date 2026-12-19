# Result files

One JSON object per line, one line per task (block, d, seed). The files are
written by `tools/m5_runs.py`; `dos_depth.jsonl` by `tools/dos_depth_runs.py`.
All values are time-0 prices. Times are in seconds.

| File | Content | Used in |
|------|---------|---------|
| `m5.jsonl` | Block P (paper protocol, symmetric, d = 2-100), F (DOS on the fixed LSM training set), R (reference reruns), L3 (check at d = 10) | README 4.1, 4.3, 5; notes M5.6-M5.9 |
| `m5_w.jsonl` | Block W (value against CPU time, d = 10, 50) | README 4.4, Figure 3; notes M5.7 |
| `m5_followup.jsonl` | Block B (inner bias, d = 100, seed 1), N (layout D2, symmetric, d = 10, 20, 50, 3 seeds; d = 10 added on 19 December) | README 4.1, 4.3; notes M5.11, M5.14 |
| `m5_asym.jsonl` | Block A (asymmetric, D1 at every d, D2 at d ≤ 20) | README 4.2; notes M5.12 |
| `m5_asym_d2.jsonl` | Block A2 (asymmetric, D2 at d = 50, 100) | README 4.2; notes M5.12 |
| `m5_probe.jsonl` | Timing and memory probe | notes M5.1 |
| `dos_depth.jsonl` | Depth test, one vs. two hidden layers, d = 10 | README 5; notes M4.5 |
| `m5_inner/*.npz` | Per-path gaps for 250, 1000 and 4000 inner paths | README 4.3; notes M5.6, M5.11 |
| `*.log` | Console output of the runs | notes M5.6-M5.12 (run conditions) |

## Rule names

`lsm_a`, `lsm_b`, `lsm_c`, `lsm_l3`: LSM with bases (a), (b), (c) and L3.
`dos`: DOS with layout D1 (default). `dos_bnio`: DOS with layout D2
(`batch_norm_io`). `dos_fixed`: DOS trained on the fixed LSM training set
(block F). Block W adds the training size to the name, e.g. `dos_1000`
(1000 steps) or `lsm_c_50000` (50,000 paths).

## Fields

| Field | Meaning |
|-------|---------|
| `low_<rule>`, `low_se_<rule>` | Lower bound on 4 × 250,000 evaluation paths and its standard error |
| `diff_<x>_<y>`, `diff_se_<x>_<y>` | Paired difference x − y on the same evaluation paths |
| `gap_<rule>`, `gap_se_<rule>` | Duality gap Δ with 1000 outer × 1000 inner paths; suffix `_n250`, `_n4000` for other numbers of inner paths |
| `min_path_gap_<rule>` | Smallest per-path gap (≥ 0 up to rounding) |
| `valid_<rule>`, `valid_se_<rule>` | Value on the validation paths; used only to choose the basis, never a bound |
| `valid_best_lsm` | LSM basis with the highest validation value. The protocol's choice (the smallest basis within 2 paired SE of the best) is `chosen_basis(row)` in `tools/m5_runs.py` |
| `valid_diff_<best>_<rule>` | Paired validation difference to the best basis, with `valid_diff_se_…` |
| `in_sample_<rule>` | Value on the training paths; not a bound |
| `stop_at_zero` | Decision of each rule at t = 0 |
| `bias_*` | Fit gap(n) = Δ + c/n of the inner bias (block B) |
| `t_*`, `cpu_*` | Wall and CPU times |
| `max_rss_gb`, `sleep_s`, `slept`, `t_wait_heavy` | Peak memory, whether the machine slept during the task, waiting time for a memory-heavy slot |

Older rows have fewer fields, because the runner gained fields during the runs:
the 15 block-P rows with d ≤ 10 (batch 1) have no `valid_best_lsm`,
`valid_diff_*` or `t_wait_heavy` (the paired rule was fixed later, so
`chosen_basis(row)` does not apply to them; notes M5.6 gives the paired SEs),
8 of them also no `sleep_s`, `slept`, `t_start_wall` or `cpu_total`, and the
rows of `m5_probe.jsonl` only times and, in one row, `max_rss_gb`.

## Compute

About 77 task-hours in total (sum of `t_total`), run between 24 and 27
November 2026 (block N at d = 10: 19 December 2026, 3 × 23 min) on an Apple M4 with 16 GB. d = 100 needs about 12 GB per
process.
