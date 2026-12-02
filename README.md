# Vibration Trend Classification

[![make.fun · u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08?utm_source=github&utm_medium=readme&utm_campaign=u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)
[![rank](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/musemosmouses/vibration-trend/rank.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)
[![reward](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/musemosmouses/vibration-trend/reward.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08?utm_source=github&utm_medium=readme&utm_campaign=u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)

Classify an irregularly sampled vibration series and estimate the start of
any lasting or temporary change.

## Format

`main.py` (Python 3.13 stdlib only, deterministic) reads one UTF-8 JSON line
per case from a `.in` file in `MAKEFUN_INPUT_DIR` (default `/input`) and
writes one JSON line to the matching `.out` in `MAKEFUN_OUTPUT_DIR`
(default `/output`).

Input: `{"timestamps": [...], "values": [...]}` — equal-length arrays of
4–30000 readings, times finite strictly increasing elapsed days in
[0, 3650], values finite positive, at most 1,000,000.

Output: `{"label": ..., "onset_time": ...}` — `onset_time` is finite and
inside the input time range for a change, `null` otherwise.

Labels: `sustained_rise`, `step_stable`, `spike_recovery`, `no_change`,
`insufficient_data`.

## Approach

1. **Floor split** — a multiplicative gap in the sorted values, validated by
   time overlap or a tight-and-tiny low cluster, separates inactive-period
   floor readings from active ones.
2. **Rules A/B** — fewer than 15 active readings, or an active span under
   14 days, is `insufficient_data`.
3. **Glitch removal** — a point far from the midpoint of its neighbours
   while the neighbours agree is dropped (endpoints one-sided).
4. **Departure** — first reading above baseline + 4σ with at least 70% of
   the next 10 also above baseline + 3σ; baseline is the median of the
   first 10 readings, σ is 1.4826 × MAD of first differences (robust to
   steps and slopes).
5. **Walk-back with hysteresis** — walk back from the departure until the
   3-reading median is at baseline (strong stop) or below baseline + 1.5σ
   for three consecutive windows (weak stop).
6. **Onset refinement** — when the early segment keeps rising, fit a
   least-squares line on the first thirty post-onset points (least squares,
   not a median of pair slopes, which is biased toward zero on irregular
   sampling) and intersect it with the baseline, clamped to at most 60 days
   before the walk-back point.
7. **Rule C** — a departure confirmed only at the very end, with 2–5
   elevated readings and under 7 days to the last reading, is
   `insufficient_data`.
8. **Shape** — spike (peak ≥ baseline + 5σ, elevated ≥ 3 days, then
   recovers ≥ 70%), chunk persistence (once a quarter rises, all later
   quarters must stay up, else `no_change`), rise (end > early + 3σ or the
   second half of the post-onset series still climbs > 4σ), else
   `step_stable`.

## How to run

```sh
MAKEFUN_INPUT_DIR=/input MAKEFUN_OUTPUT_DIR=/output python3 main.py
```

## Tests (synthetic, seeded)

23 hand-built cases covering every label and rules A/B/C, plus steps with
gaps, ramps, overshoot, floor readings, recurring levels, transients and
glitches: **19/23 pass, labels correct in all 23**. The four misses are
onset precision only, on slow or accelerating rises with 5% noise (estimated
onset 15–30 days late, or early on a two-stage rise). A 30,000-point case
runs in 0.22 s (cap 1.2 s/case) and the output is byte-identical across runs.
