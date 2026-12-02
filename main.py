#!/usr/bin/env python3
"""Vibration trend classification and onset estimation.

Reads one JSON line per case from a .in file in MAKEFUN_INPUT_DIR
(default /input): {"timestamps": [...], "values": [...]} with equal-length
arrays of 4 to 30000 elements, times strictly increasing elapsed days in
[0, 3650], values finite positive amplitudes at most 1000000. Writes one
JSON line per case to the matching .out file in MAKEFUN_OUTPUT_DIR
(default /output): {"label": ..., "onset_time": ...}. For a change,
onset_time is a finite number inside the input time range; otherwise null.

Labels: sustained_rise, step_stable, spike_recovery, no_change,
insufficient_data (rules A/B/C from the bounty rules).

Method, in order: (1) split off low inactive floor readings with a
multiplicative gap in the sorted values -- a split counts as a floor when
low readings keep reappearing after the high level is established, when
the low cluster is a tight tiny sensor floor, or when the high cluster is
too short to confirm a change anyway -- and repeat the split on what is
left, since a lone glitch reading can sit between the floor and the active
level and break the gap; repeat passes only ever peel off a tiny floor,
never the baseline of the remaining series; (2) rules A (<15 active readings)
and B (active span <14 days); (3) drop isolated sensor glitches (a point
far from BOTH of its immediate neighbours) for the shape analysis, but keep
them as active timestamps -- a point close to either neighbour is a step,
a ramp, or a spike's peak, not a glitch; (4) scan for departures from a
robust baseline (median of the first readings, noise from the MAD of first
differences), trying each candidate in turn: a candidate needs staying power
(70% of the next 10, or 3 of the next 5 over the trigger level itself, so a
recovering spike still counts) and a real eventual level (the next 30 days
must clear the baseline by more than a negligible drift); a candidate that
turns out to be a restart transient or a brief elevation gives way to the
next one, while one cut off by the end of the series is remembered as
insufficient_data; (5) walk the departure back to the last pair of readings
still at the baseline, then, when the early post-onset segment is clearly
sloped and straight, fit its line and take where it meets the baseline --
the segment starts where the series first clearly leaves the baseline, and
the fit is only trusted when the readings between its crossing and the
segment start are already clearly off the baseline, so a fit extrapolated
back across a jump or a convex bend is rejected in favour of the walk-back
onset; then read the post-departure shape over TIME quarters and halves
(count-based slices are distorted by gaps and by the burst of readings at
the very end): recovery toward the baseline means spike_recovery, a
still-rising end level (against the level the series had settled at, in
post-onset noise units, or a positive slope over the second time half)
means sustained_rise, a flat higher plateau means step_stable; a plateau
that fails to persist in every time quarter of the post-onset series is a
recurring operating level, not a change, and reads as no_change; (6) rule C:
a clear departure with only 2-5 elevated active readings at the very end
spanning under 7 days is insufficient_data.

Python 3.13, standard library only, deterministic, no network.
"""

import json
import os
from statistics import median

IN_DIR = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
OUT_DIR = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")


def mad_sigma(xs):
    """Robust noise scale: 1.4826 * MAD, 0 when the series is constant."""
    if len(xs) < 2:
        return 0.0
    med = median(xs)
    dev = median([abs(x - med) for x in xs])
    return 1.4826 * dev


def ols_slope(xs, ys):
    """Least-squares slope of ys on xs, 0 if xs has no spread.

    (A median of short-lag pair slopes is biased toward zero on
    irregular sampling: pairs a day apart carry the trend, pairs an
    hour apart carry only noise, and the median mixes the two. Least
    squares weights pairs by their time separation, so it stays true.)
    """
    n = len(xs)
    if n < 2:
        return 0.0
    mx = sum(xs) / n
    my = sum(ys) / n
    den = sum((x - mx) ** 2 for x in xs)
    if den <= 0.0:
        return 0.0
    return sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / den


def detect_floor_ceiling(t, v, require_tiny=False):
    """Ceiling of the low inactive floor cluster, or None.

    Floor readings sit far below the active level, so the sorted values
    show a wide multiplicative gap between the floor cluster and the
    active readings. But a step between two plateaus makes exactly the
    same gap, so a gap alone is not enough: the split only counts as a
    floor when low readings keep reappearing after the high level is
    established (a step's low plateau ends where its high plateau
    begins, while floor stretches and recurring low levels come back),
    or when the low cluster is both nearly constant and a tiny fraction
    of the median (a sensor floor at the start or end of a series), or
    when the high cluster spans under 14 days (then the answer is
    insufficient_data either way, via rule B, whether the low cluster
    was a floor or a pre-change plateau). A genuine rise or step has
    no such gap in its lower half: consecutive sorted values there
    differ by a hair. With require_tiny set, only the tight-and-tiny
    guard counts: that is for repeated passes, where the low cluster
    left behind is a real floor (a tiny sensor level) and must never
    be the baseline of the remaining series.
    """
    order = sorted(range(len(v)), key=lambda i: v[i])
    s = [v[i] for i in order]
    n = len(s)
    med = median(s)
    best_i = -1
    best_ratio = 1.0
    for i in range(0, max(1, n // 2)):
        lo = s[i]
        hi = s[i + 1]
        if lo <= 0.0:
            ratio = float("inf") if hi > 0.0 else 1.0
        else:
            ratio = hi / lo
        if ratio > best_ratio:
            best_ratio = ratio
            best_i = i
    if best_i < 0 or best_ratio < 1.5 or s[best_i] >= 0.5 * med:
        return None
    low_idx = order[: best_i + 1]
    high_idx = order[best_i + 1 :]
    low_t = [t[i] for i in low_idx]
    high_t = [t[i] for i in high_idx]
    high_span = max(high_t) - min(high_t)
    # Low readings that keep coming back after the high level is
    # established: at least two of them, spanning half a day, after the
    # time a quarter of the high readings have already passed. One late
    # low reading could be a glitch dip after a step; a floor level
    # comes back repeatedly.
    high_sorted = sorted(high_t)
    q25 = high_sorted[len(high_sorted) // 4]
    late_low = [x for x in low_t if x > q25]
    late_low_ok = len(late_low) >= 2 and (max(late_low) - min(late_low)) >= 0.5
    low_vals = sorted(v[i] for i in low_idx)
    high_vals = sorted(v[i] for i in high_idx)
    def iqr(xs):
        m = len(xs)
        return xs[(3 * m) // 4] - xs[m // 4] if m >= 4 else 0.0
    tight_and_tiny = (
        iqr(low_vals) < 0.3 * iqr(high_vals) and s[best_i] < 0.1 * med
    )
    if require_tiny:
        return s[best_i] if tight_and_tiny else None
    if late_low_ok or tight_and_tiny or high_span < 14.0:
        return s[best_i]
    return None


def glitch_mask(t, v, sigma):
    """True where a reading is kept; False where it is an isolated glitch.

    A glitch is a point far from BOTH of its immediate neighbours. A
    genuine step or ramp reading sits close to at least one neighbour
    (the level it came from or the level it goes to), and a spike's
    peak sits close to the elevated readings on its own side, so
    neither is ever far from both. Only a lone spike, high or low, is
    far from both. (Testing against a side median instead of the
    immediate neighbour misfires twice: the median of a spike's
    middle reading mixes baseline and spike, so the middle of a
    narrow spike reads as a glitch; and two adjacent glitches, one
    high and one low, make each other's side median disagree, so
    neither is removed.) Endpoints are checked one-sided against the
    next/previous three readings.
    """
    n = len(v)
    keep = [True] * n
    if n < 5:
        return keep
    for i in range(1, n - 1):
        left = v[i - 1]
        right = v[i + 1]
        if (
            abs(v[i] - left) > max(5.0 * sigma, 0.4 * abs(left))
            and abs(v[i] - right) > max(5.0 * sigma, 0.4 * abs(right))
        ):
            keep[i] = False
    for i, nbrs in ((0, v[1:4]), (n - 1, v[-4:-1])):
        med = median(nbrs)
        if abs(v[i] - med) > max(5.0 * sigma, 0.4 * abs(med)):
            keep[i] = False
    return keep


def _assess(cv, ct, cmap, at, av, keep, dep, base0, sigma):
    """Judge one candidate departure: walk it back, check the rules, read
    its shape. Returns (label, onset) for a confirmed change,
    ("insufficient_data", None) for a departure cut off by the end of
    the series, or None when the candidate is not a change at all (a
    restart transient or a brief elevation) and the next candidate
    should be tried.
    """
    # Refit the baseline on everything before the departure, then walk
    # the departure back to the last pair of readings still at the
    # baseline: one low reading can be a noise dip inside the rise, two
    # in a row is the baseline again. The bar is the baseline plus the
    # larger of 1.5 noise scales and a tenth of the baseline level, and
    # never below half the triggering reading: a jump to a far higher
    # level leaves the slow ramp below it at the baseline. The onset is
    # the midpoint between that last baseline reading and the next one.
    base = median(cv[:dep])
    diffs2 = [cv[i + 1] - cv[i] for i in range(dep - 1)] if dep > 1 else []
    sigma = max(mad_sigma(diffs2), 0.02 * abs(base), 1e-12)
    thr = max(base + 1.5 * sigma, base + 0.10 * abs(base), 0.5 * cv[dep])
    b = 0
    j = dep - 1
    while j >= 1:
        if cv[j] <= thr and cv[j - 1] <= thr:
            b = j
            break
        j -= 1
    onset_idx = b + 1
    # A change needs 6 readings before onset spanning 10 days; without
    # them there is no baseline to depart from, so this candidate is a
    # transient, not a change.
    if onset_idx < 6 or ct[onset_idx - 1] - ct[0] < 10.0:
        return None
    onset = 0.5 * (ct[b] + ct[b + 1])

    # A slow rise crosses the walk-back bar days after it really starts,
    # so when the early post-onset segment is clearly sloped and
    # straight -- neither accelerating nor decelerating -- fit its line
    # and take where it meets the baseline: that lands on the ramp's
    # true start. An accelerating rise's early tangent would overshoot
    # before the true onset, and a decelerating one's would overshoot
    # after it, so both keep the bracket midpoint, as does a flat
    # post-onset segment (a step). The baseline for the fit is the
    # initial one (the first readings, before any rise), not the refit,
    # which a slow rise inflates. The segment starts where the series
    # first clearly leaves the baseline, not at the walk-back onset:
    # the walk-back onset can sit days before the rise really starts,
    # and flat pre-onset readings in the segment dilute the fitted
    # slope and drag the crossing early.
    seg0 = onset_idx
    while seg0 < len(cv) and cv[seg0] <= base + 2.0 * sigma:
        seg0 += 1
    seg_end = seg0
    while seg_end < len(cv) and ct[seg_end] - ct[seg0] <= 30.0:
        seg_end += 1
    seg_end = min(seg_end, seg0 + 300)
    seg_t = ct[seg0:seg_end]
    seg_v = cv[seg0:seg_end]
    if len(seg_t) >= 6 and seg_t[-1] > seg_t[0]:
        slope = ols_slope(seg_t, seg_v)
        if slope > 0.0 and slope * (seg_t[-1] - seg_t[0]) > 1.5 * sigma:
            h = max(6, len(seg_t) // 2)
            slope_e = ols_slope(seg_t[:h], seg_v[:h])
            slope_l = ols_slope(seg_t[h:], seg_v[h:])
            if slope_e > 0.0 and 0.8 * slope_e <= slope_l <= 1.3 * slope_e:
                fit_n = min(len(seg_t), max(h, 30))
                slope_f = ols_slope(seg_t[:fit_n], seg_v[:fit_n])
                if slope_f <= 0.0:
                    slope_f = slope_e
                intercept = median(
                    [y - slope_f * x for x, y in zip(seg_t[:fit_n], seg_v[:fit_n])]
                )
                x0 = (base0 - intercept) / slope_f
                # The fit claims the rise started at x0, so the readings
                # between x0 and the segment start should already be
                # rising off the baseline. If they sit at the baseline,
                # the rise had not started there: the fit extrapolated a
                # steep later slope back across a jump or a convex bend,
                # and the walk-back onset (which the readings support)
                # is the honest answer. The baseline here is the
                # initial one: the refit baseline is inflated by a slow
                # rise's early readings, which would make this guard
                # reject a fit that is actually right.
                between = [
                    y for tt, y in zip(ct, cv) if x0 <= tt <= ct[seg0]
                ]
                at_baseline = len(between) >= 3 and median(
                    between
                ) <= base0 + 0.75 * sigma
                if (
                    not at_baseline
                    and ct[0] <= x0 <= ct[seg0]
                    and ct[seg0] - x0 <= 60.0
                ):
                    onset = x0

    # (6) rule C: departure only at the very end, 2-5 elevated active
    # readings, tail span under 7 days. The span uses the full active
    # timestamps (glitches included), measured from the midpoint between
    # the last pre-departure active reading and the first elevated one.
    ai = cmap[onset_idx]
    elevated = 0
    for idx in range(ai, len(at)):
        if keep[idx] and av[idx] > base + 3.0 * sigma:
            elevated += 1
    tail_readings = len(at) - ai
    if 2 <= elevated <= 5 and tail_readings <= 5:
        span = at[-1] - 0.5 * (at[ai - 1] + at[ai])
        if span < 7.0:
            return "insufficient_data", None
    if elevated < 2:
        # A lone elevated reading at the end is a glitch, not a change.
        return None

    # Post-onset group must hold 7 readings spanning 14 days, or the
    # change is ambiguous and the rules exclude it.
    post = cv[onset_idx:]
    post_t = ct[onset_idx:]
    if len(post) < 7 or post_t[-1] - post_t[0] < 14.0:
        return "insufficient_data", None

    # (5) shape of the post-departure series. Quarters and halves are
    # slices of the post-onset TIME span, not counts of readings: the
    # sampling is irregular (a 14-day gap, a burst of readings at the
    # very end), so a count-based quarter can land entirely inside the
    # end burst and hide a rise that the time quarters show plainly.
    span = post_t[-1] - post_t[0]

    def time_median(lo, hi):
        vals = [x for tt, x in zip(post_t, post) if lo <= tt < hi]
        if not vals:
            return None
        return median(vals)

    end = time_median(post_t[-1] - span / 4.0, post_t[-1] + 1e-9)
    mid = time_median(
        post_t[0] + span / 2.0, post_t[0] + 3.0 * span / 4.0
    )
    q = max(3, len(post) // 4)
    if end is None:
        end = median(post[-q:])
    if mid is None:
        mid = median(post[len(post) // 2 : len(post) // 2 + q])
    peak = max(post)
    # First run of elevated readings: the elevation itself, allowing one
    # dipping reading inside it but ending after two readings back at
    # the baseline. The elevation line is base + 2 sigma, not + 3: a
    # spike's readings wobble around the line, and a 3-sigma line cuts
    # the run short at every dip below it.
    thr_e = base + 2.0 * sigma
    e0 = next((i for i, x in enumerate(post) if x > thr_e), None)
    run_count = 0
    elev_span = 0.0
    if e0 is not None:
        gap = 0
        run_last = e0
        for i in range(e0, len(post)):
            if post[i] > thr_e:
                run_count += 1
                run_last = i
                gap = 0
            else:
                gap += 1
                if gap >= 2:
                    break
        elev_span = post_t[run_last] - post_t[e0]
    # Noise scale of the post-onset series itself: the pre-change scale
    # understates a noisy plateau, and a rise-versus-step call made in
    # pre-change units misreads plateau noise as a continuing rise.
    pdiffs = [post[i + 1] - post[i] for i in range(len(post) - 1)]
    sigma_post = max(mad_sigma(pdiffs), 0.02 * abs(base), 1e-12)

    if (
        peak >= base + 5.0 * sigma
        and run_count >= 3
        and elev_span >= 1.0
        and end <= base + max(2.0 * sigma, 0.30 * (peak - base))
    ):
        return "spike_recovery", onset
    # A step or a rise stays up: once some quarter of the post-onset
    # series is clearly above the baseline, every later quarter must
    # stay above it too. A recurring operating level fails here, because
    # a later quarter falls back to the low level even when the
    # departure looked sustained over its first ten readings. A slow
    # rise passes: its early quarters are still near the baseline, but
    # once it is up it never comes back down. Quarters are time slices;
    # an empty quarter (a sampling gap) is skipped, not read as a fall.
    nch = 4
    chunk_meds = []
    for ci in range(nch):
        cm = time_median(
            post_t[0] + ci * span / nch,
            post_t[0] + (ci + 1) * span / nch if ci < nch - 1 else post_t[-1] + 1e-9,
        )
        chunk_meds.append(cm)
    present = [m for m in chunk_meds if m is not None]
    first_high = next(
        (i for i, m in enumerate(chunk_meds) if m is not None and m > base + 3.0 * sigma),
        None,
    )
    if first_high is None or any(
        m is not None and m <= base + 3.0 * sigma
        for m in chunk_meds[first_high + 1 :]
    ):
        return None
    if not present:
        return None
    # Still rising at the end: the end level clearly above the level the
    # series had settled at by its third quarter, or a positive slope
    # over the second half that adds up. A step reached along a finite
    # ramp climbs in its first half, and that climb is the ramp, not a
    # continuing rise, so neither test reads the early post-onset
    # segment against the end.
    if end > mid + max(3.0 * sigma_post, 0.10 * abs(end - base)):
        return "sustained_rise", onset
    # Slope over the second half of the post-onset TIME span (the
    # count-based half is the end burst when the sampling is dense
    # there, and its slope says nothing about the trend). The bar is
    # 1.5 post-onset noise scales, not 3: a slow rise over a short
    # post-onset span adds up to less than 3 scales in its second
    # half, while a flat plateau's second-half slope stays well under
    # 1.5 scales, so the tighter bar separates them.
    second = [
        (tt, x) for tt, x in zip(post_t, post) if tt >= post_t[0] + span / 2.0
    ]
    if len(second) >= 3:
        slope = ols_slope([s[0] for s in second], [s[1] for s in second])
        if slope * (second[-1][0] - second[0][0]) > max(
            1.5 * sigma_post, 0.08 * abs(end - base)
        ):
            return "sustained_rise", onset
    return "step_stable", onset


def classify(t, v):
    n = len(t)
    if n < 15:
        return "insufficient_data", None

    # (1) inactive floor readings. The split is repeated on what is
    # left: a lone glitch reading can sit between the floor and the
    # active level and split the gap, so the first pass may only peel
    # off the glitch's level and leave the real floor behind; each
    # further pass is guarded the same way, so a genuine low operating
    # level is never peeled off.
    ceiling = None
    rem_t, rem_v = list(t), list(v)
    for pass_i in range(3):
        c = detect_floor_ceiling(rem_t, rem_v, require_tiny=pass_i > 0)
        if c is None:
            break
        ceiling = c
        rem_t = [ti for ti, vi in zip(rem_t, rem_v) if vi > c]
        rem_v = [vi for vi in rem_v if vi > c]
    active = [(ti, vi) for ti, vi in zip(t, v) if ceiling is None or vi > ceiling]
    if len(active) < 15:
        return "insufficient_data", None
    at = [a[0] for a in active]
    av = [a[1] for a in active]

    # (2) rule B: active span under 14 days.
    if at[-1] - at[0] < 14.0:
        return "insufficient_data", None

    # Noise scale from first differences (robust to steps: one huge diff
    # cannot move the MAD; a steady slope cannot either, the MAD centres
    # on the median diff). Baseline from the first readings, which the
    # confirmation rules guarantee precede any true onset.
    diffs = [av[i + 1] - av[i] for i in range(len(av) - 1)]
    sigma = mad_sigma(diffs)
    k0 = min(10, len(av))
    base = median(av[:k0])
    sigma = max(sigma, 0.02 * abs(base), 1e-12)

    # (3) glitches out of the shape, kept as active timestamps.
    keep = glitch_mask(at, av, sigma)
    ct = [ti for ti, k in zip(at, keep) if k]
    cv = [vi for vi, k in zip(av, keep) if k]
    # Map cleaned index -> active index, for rule C's timestamp math.
    cmap = [i for i, k in enumerate(keep) if k]
    if len(ct) < 15:
        return "insufficient_data", None

    # (4) departures, tried in order. A reading over base + 4 sigma
    # starts a candidate when the next readings stay up: at least 70%
    # of the next 10, or at least 3 of the next 5 (a spike recovers, so
    # its next 10 fall back to the baseline). The eventual level over
    # the next 30 days must also clear the baseline by more than a
    # negligible drift, or the candidate is a slow drift, not a change.
    # A candidate that turns out to be a restart transient or a brief
    # elevation -- no baseline before it, or no lasting shape after it
    # -- gives way to the next candidate instead of deciding the case.
    # A candidate that is real but cut off by the end of the series is
    # remembered: if nothing later confirms a change, the case is
    # insufficient_data.
    unconfirmed = False
    for dep in range(len(cv)):
        if cv[dep] <= base + 4.0 * sigma:
            continue
        nxt = cv[dep : dep + 10]
        above = sum(1 for x in nxt if x > base + 3.0 * sigma)
        nxt5 = cv[dep : dep + 5]
        # The 3-of-5 arm is the weak one: it only needs three readings
        # over the line, so it must clear the trigger level itself
        # (base + 4 sigma), or ordinary baseline noise that wanders
        # above the 3-sigma line in a cluster reads as a departure.
        above5 = sum(1 for x in nxt5 if x > base + 4.0 * sigma)
        if not ((above >= 2 and above >= 0.7 * len(nxt)) or above5 >= 3):
            continue
        w_end = dep
        while w_end < len(cv) and ct[w_end] - ct[dep] <= 30.0:
            w_end += 1
        w_end = max(w_end, min(len(cv), dep + 10))
        w_end = min(w_end, dep + 500)
        win = cv[dep:w_end]
        smooth_w = [median(win[i : i + 3]) for i in range(len(win) - 2)] or win[:]
        peak_w = max(smooth_w) if smooth_w else max(win)
        end_w = median(win[-max(3, len(win) // 4) :])
        if max(peak_w, end_w) <= base + max(4.0 * sigma, 0.15 * abs(base)):
            continue
        outcome = _assess(cv, ct, cmap, at, av, keep, dep, base, sigma)
        if outcome is None:
            continue
        if outcome[0] == "insufficient_data":
            unconfirmed = True
            continue
        return outcome
    if unconfirmed:
        return "insufficient_data", None
    return "no_change", None


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    for name in sorted(os.listdir(IN_DIR)):
        if not name.endswith(".in"):
            continue
        stem = name[:-3]
        with open(os.path.join(IN_DIR, name), "r", encoding="utf-8") as f:
            data = json.load(f)
        label, onset = classify(data["timestamps"], data["values"])
        with open(os.path.join(OUT_DIR, stem + ".out"), "w", encoding="utf-8") as f:
            f.write(json.dumps({"label": label, "onset_time": onset}) + "\n")


if __name__ == "__main__":
    main()
