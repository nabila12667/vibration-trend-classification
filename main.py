#!/usr/bin/env python3
"""Vibration trend classification and onset estimation.

Reads one JSON line per .in file (keys: timestamps, values), writes one
JSON line per .out file with keys: label, onset_time.
Labels: sustained_rise, step_stable, spike_recovery, no_change,
insufficient_data.  Python 3.13 standard library only, deterministic.
"""
import json
import math
import os
import sys
from bisect import bisect_left

LABELS = ("sustained_rise", "step_stable", "spike_recovery",
          "no_change", "insufficient_data")


def median(xs):
    s = sorted(xs)
    n = len(s)
    if n == 0:
        return 0.0
    m = n // 2
    if n % 2:
        return s[m]
    return 0.5 * (s[m - 1] + s[m])


def percentile(xs, q):
    s = sorted(xs)
    if not s:
        return 0.0
    if len(s) == 1:
        return s[0]
    pos = q * (len(s) - 1)
    lo = int(math.floor(pos))
    hi = min(lo + 1, len(s) - 1)
    frac = pos - lo
    return s[lo] * (1.0 - frac) + s[hi] * frac


def mad_scale(xs):
    """Robust noise scale from first differences of a series."""
    if len(xs) < 3:
        return 0.0
    diffs = [abs(xs[i + 1] - xs[i]) for i in range(len(xs) - 1)]
    return 1.4826 * median(diffs) / 1.4142135623730951


def medfilt(xs, w=5):
    """Running median, window w (odd), edge-truncated. Deterministic."""
    n = len(xs)
    half = w // 2
    out = []
    for i in range(n):
        lo = max(0, i - half)
        hi = min(n, i + half + 1)
        out.append(median(xs[lo:hi]))
    return out


def active_readings(ts, vs):
    """Drop low floor readings logged during inactive periods.

    Floor readings sit in a tight cluster near the global minimum, far
    below the live baseline.  A genuine low baseline (e.g. the early leg
    of a big rise) is NOT near the minimum cluster in this sense, and
    values above 10% of the median are never treated as floor.
    Returns (times, values) of active readings, in original order.
    """
    n = len(vs)
    if n == 0:
        return [], []
    # Floor readings form a tight low cluster separated from the live
    # values by a large gap in the sorted values.  Scan gaps from the
    # bottom up and take the first one where the jump exceeds 30% of
    # the live value above it and the cluster below sits under 30%
    # of that live value.  The ratio test keeps recurring operating
    # levels (e.g. 20 vs 35) from being mistaken for floor, and
    # anchoring to the gap (not to the global median) keeps a series
    # that rises 50x from losing its whole early baseline.
    srt = sorted(vs)
    floor_cut = -1.0
    for i in range(0, min(n - 1, n // 2)):
        lo_v = srt[i]
        hi_v = srt[i + 1]
        if hi_v <= 0.0:
            continue
        if hi_v - lo_v > 0.3 * hi_v and lo_v < 0.3 * hi_v:
            floor_cut = lo_v
            break
    out_t, out_v = [], []
    for t, v in zip(ts, vs):
        if floor_cut > 0.0 and v <= floor_cut:
            continue
        out_t.append(t)
        out_v.append(v)
    if not out_t:  # every reading looked like floor: keep everything
        return list(ts), list(vs)
    return out_t, out_v


def remove_glitches(ts, vs):
    """Drop isolated single-reading spikes/dips (sensor glitches).

    A glitch deviates strongly from the median of its neighbours while
    the neighbours agree with each other.  Genuine multi-reading
    excursions survive because neighbours share the excursion.
    Returns (times, values, kept_indices_into_input).
    """
    n = len(vs)
    if n < 5:
        return list(ts), list(vs), list(range(n))
    keep_t, keep_v, keep_i = [], [], []
    for i in range(n):
        neigh = []
        for j in (i - 2, i - 1, i + 1, i + 2):
            if 0 <= j < n and j != i:
                neigh.append(vs[j])
        loc = median(neigh)
        v = vs[i]
        glitch = False
        if loc > 0.0:
            if v > 3.0 * loc and v - loc > 0.5 * loc:
                glitch = True
            elif v < 0.34 * loc and loc - v > 0.5 * loc:
                glitch = True
        if not glitch:
            keep_t.append(ts[i])
            keep_v.append(vs[i])
            keep_i.append(i)
    if len(keep_t) < 3:  # pathological: keep everything
        return list(ts), list(vs), list(range(n))
    return keep_t, keep_v, keep_i


def rule_c_insufficient(at, av, ct, cv):
    """Rule C: clear upward departure only at the very end, with only
    2..5 elevated active readings (glitches excluded from the count),
    and the last active timestamp less than 7 days after the midpoint
    between the last pre-departure active timestamp and the first
    elevated tail timestamp (full active timestamps, glitches kept,
    used for both time calculations).  Returns True if Rule C applies.
    A restart transient, a return to an earlier high regime, or a lone
    glitch does not trigger it.
    """
    n = len(cv)
    if n < 8:
        return False
    # Baseline from the earlier bulk of the series.
    base_n = max(6, n - 8)
    base = median(cv[:base_n])
    noise = mad_scale(cv[:base_n])
    if base <= 0.0:
        return False
    thresh = base + max(0.25 * base, 4.0 * noise, 1e-9)
    # Count consecutive elevated readings at the very end.
    tail = 0
    while tail < n and cv[n - 1 - tail] > thresh:
        tail += 1
    if tail < 2 or tail > 5:
        return False
    # Tail must not be decaying (restart transient decays).
    tail_vals = cv[n - tail:]
    if tail_vals[-1] < 0.8 * tail_vals[0]:
        return False
    # Return to an earlier high regime: some earlier sustained window
    # already sat near the tail level.
    tail_med = median(tail_vals)
    for s in range(0, max(1, n - tail - 5)):
        win = cv[s:s + 6]
        if len(win) >= 6 and abs(median(win) - tail_med) <= 0.2 * tail_med:
            return False
    # Time check on the FULL active timestamps (glitches kept).
    # First elevated tail reading in cleaned coords -> map to active idx.
    # The cleaned tail starts at active position (n - tail) in cleaned
    # order; find the matching active timestamp by value/time order:
    # cleaned readings keep original order, so the first tail reading
    # is the (n - tail)-th cleaned reading; its active timestamp is
    # found by scanning active readings in order.
    # We stored no index map here, so approximate with cleaned times:
    # ct holds cleaned times, at holds full active times.
    first_tail_t = ct[n - tail]
    # Last pre-departure active timestamp: latest active time < first_tail_t.
    pre = [t for t in at if t < first_tail_t]
    if not pre:
        return False
    last_pre_t = pre[-1]
    mid = 0.5 * (last_pre_t + first_tail_t)
    return (at[-1] - mid) < 7.0


def lin_slope(xs, ys):
    """Least-squares slope of ys vs xs (deterministic)."""
    n = len(xs)
    if n < 2:
        return 0.0
    mx = sum(xs) / n
    my = sum(ys) / n
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    den = sum((x - mx) ** 2 for x in xs)
    if den <= 0.0:
        return 0.0
    return num / den


def estimate_onset(ct, s, cv, base0, up, noise):
    """Estimate the onset time and its index.  Primary method: fit a
    line to the rising limb (smoothed values between 5% and 40% of
    the total rise) and extrapolate it back to the baseline level --
    this lands on the true start even for a slow-starting rise, where
    any threshold crossing is late.  Fallback: the first low-threshold
    crossing confirmed on the RAW values, either because the very
    next reading is already clearly elevated (so this reading sits
    right at the departure), or because readings within the next
    7 days stay above the low threshold with the latest above a mid
    threshold (a genuine departure keeps rising; a decaying noise
    burst does not).  Returns (onset_time, onset_index)."""
    n = len(s)
    thr_lo = base0 + max(0.9 * noise, 0.01 * up)
    thr_hi = base0 + max(3.0 * noise, 0.20 * up)
    # Limb band kept clear of the noise floor so pre-onset noise
    # cannot enter the fit: lower edge max(5% of rise, 1.5*noise),
    # upper edge max(20% of rise, 2.5*noise).
    lo_b = base0 + max(0.05 * up, 1.5 * noise)
    hi_b = base0 + max(0.20 * up, 2.5 * noise)
    j_hi = None
    for i, v in enumerate(s):
        if v > hi_b:
            j_hi = i
            break
    if j_hi is not None and j_hi >= 3:
        # Walk back from the clear departure, collecting the
        # contiguous limb run (tolerating one dipped reading).
        pts = []
        below = 0
        j = j_hi - 1
        while j >= 0:
            if s[j] > lo_b:
                pts.append(j)
                below = 0
            else:
                below += 1
                if below >= 2:
                    break
            j -= 1
        pts.reverse()
        if len(pts) >= 3 and ct[pts[-1]] - ct[pts[0]] >= 2.0:
            xs = [ct[j] for j in pts]
            ys = [s[j] for j in pts]
            slope = lin_slope(xs, ys)
            if slope > 0.0:
                mx = sum(xs) / len(xs)
                my = sum(ys) / len(ys)
                inter = my - slope * mx
                t0 = (base0 - inter) / slope
                span = ct[-1] - ct[0]
                if (ct[pts[0]] - 0.5 * span <= t0 <= ct[pts[0]]
                        and t0 >= ct[0]):
                    oi = bisect_left(ct, t0)
                    return (t0, min(oi, n - 1))
    thr_lo = base0 + max(0.9 * noise, 0.01 * up)
    thr_mid = base0 + max(1.5 * noise, 0.03 * up)
    for i in range(n):
        if s[i] <= thr_lo:
            continue
        # (b) the very next reading is already clearly elevated, so
        # this reading sits right at the departure.
        hi_ok = i + 1 < n and cv[i + 1] > thr_hi
        # (a) the departure persists: the median raw value over the
        # next 14 days stays above the mid threshold.  A noise burst
        # decays back to baseline within days and fails this.
        win = [cv[j] for j in range(i + 1, n)
               if ct[j] - ct[i] <= 14.0]
        persist = len(win) >= 3 and median(win) > thr_mid
        if hi_ok or persist:
            return (ct[i], i)
    return (ct[0], 0)


def tail_unconfirmed(ct, cv):
    """A clear upward departure sits at the very end but its post
    group is too small/short to confirm a change (fewer than 7
    readings, or spanning under 14 days).  Ambiguous, not no-change."""
    n = len(cv)
    if n < 8:
        return False
    base_n = max(6, n - 8)
    base = median(cv[:base_n])
    noise = mad_scale(cv[:base_n])
    if base <= 0.0:
        return False
    thr = base + max(0.25 * base, 4.0 * noise)
    f = n
    while f > 0 and cv[f - 1] > thr:
        f -= 1
    cnt = n - f
    if cnt < 2:
        return False
    if cnt >= 7 and ct[-1] - ct[f] >= 14.0:
        return False
    return True


def first_sustained(s, thr, start=0):
    """First index >= start where s rises above thr and stays above
    for the next reading too (or is the last reading)."""
    n = len(s)
    for i in range(start, n):
        if s[i] > thr:
            if i + 1 >= n or s[i + 1] > thr:
                return i
            # single-point poke above: keep scanning, but accept it if
            # everything after stays above
            if all(v > thr for v in s[i + 1:]):
                return i
    return None


def confirmation_ok(ct, onset_idx):
    """A confirmed change needs >=6 readings strictly before onset
    spanning >=10 days, and >=7 readings at/after onset spanning
    >=14 days.  Borderline (6 post-onset, or post span 7..<14d) is
    ambiguous, so it fails here too."""
    n = len(ct)
    if onset_idx < 6:
        return False
    if onset_idx < 1 or ct[onset_idx - 1] - ct[0] < 10.0:
        return False
    if n - onset_idx < 7:
        return False
    if ct[-1] - ct[onset_idx] < 14.0:
        return False
    return True


def classify(ts, vs):
    """Full classification.  Returns (label, onset_time_or_None)."""
    at, av = active_readings(ts, vs)
    # Rule A: fewer than 15 active readings (glitches count).
    if len(at) < 15:
        return ("insufficient_data", None)
    # Rule B: active span under 14 days (glitch timestamps kept).
    if at[-1] - at[0] < 14.0:
        return ("insufficient_data", None)
    ct, cv, _kept = remove_glitches(at, av)
    # Rule C: upward departure only at the very end, 2..5 readings.
    if rule_c_insufficient(at, av, ct, cv):
        return ("insufficient_data", None)

    n = len(cv)
    s = medfilt(cv, 5)
    noise = mad_scale(cv)
    k0 = max(6, n // 5)
    k1 = max(6, n // 5)
    base0 = median(cv[:k0])
    end_level = median(s[-k1:])
    if base0 <= 0.0:
        return ("no_change", None)
    big = max(0.25 * base0, 4.0 * noise)
    peak = max(s)
    peak_i = s.index(peak)

    # --- spike_recovery: genuine multi-reading, multi-day elevation
    # that returns (fully or mostly) toward the earlier baseline.
    # A brief restart transient is NOT a spike: the elevation above
    # half-peak must last at least 10 days and cover >= 4 readings.
    if peak > base0 + big:
        rec_ok = (end_level - base0) <= max(0.20 * base0, 2.5 * noise,
                                            0.20 * (peak - base0))
        if rec_ok:
            thr_half = base0 + 0.5 * (peak - base0)
            elev = [i for i, v in enumerate(s) if v > thr_half]
            if (len(elev) >= 4 and elev and
                    ct[elev[-1]] - ct[elev[0]] >= 10.0):
                t0, oi = estimate_onset(ct, s, cv, base0, peak - base0, noise)
                if oi is not None and oi < peak_i + 1:
                    if confirmation_ok(ct, oi):
                        return ("spike_recovery", t0)
                    return ("insufficient_data", None)
    # --- change vs no change
    up = end_level - base0
    if up <= big and peak <= base0 + big:
        if tail_unconfirmed(ct, cv):
            return ("insufficient_data", None)
        return ("no_change", None)
    if up <= big:
        # A big transient that did not recover and did not persist:
        # not a confirmed step/rise; treat as no confirmed change.
        if tail_unconfirmed(ct, cv):
            return ("insufficient_data", None)
        return ("no_change", None)
    # --- sustained rise vs step: is the level still climbing at end?
    # A step reaches its plateau and stays; a rise keeps climbing,
    # even slowly.  Three signals: late slope, late-window medians,
    # and a wide transition (in both days and readings, so a step
    # across a time gap does not look like a wide transition).
    m = max(7, n // 3)
    late_t = ct[-m:]
    late_s = s[-m:]
    slope = lin_slope(late_t, late_s)
    late_span = late_t[-1] - late_t[0]
    late_rising = slope > 0.0 and slope * late_span > max(
        0.04 * end_level, 1.5 * noise)
    w_a = max(6, n // 5)
    late_diff = median(s[-w_a:]) - median(s[-2 * w_a:-w_a]) if n >= 2 * w_a else 0.0
    late_creep = late_diff > max(0.8 * noise, 0.02 * end_level)
    i20 = first_sustained(s, base0 + 0.20 * up)
    i80 = first_sustained(s, base0 + 0.80 * up)
    wide = (i20 is not None and i80 is not None and i80 > i20 and
            ct[i80] - ct[i20] > 0.15 * (ct[-1] - ct[0]) and
            (i80 - i20) > 0.12 * n)
    if late_rising or late_creep or wide:
        t0, oi = estimate_onset(ct, s, cv, base0, up, noise)
        if confirmation_ok(ct, oi):
            return ("sustained_rise", t0)
        return ("insufficient_data", None)
    # --- step_stable: transition start.
    t0, oi = estimate_onset(ct, s, cv, base0, up, noise)
    onset_t = t0
    if oi > 0 and ct[oi] - ct[oi - 1] > 2.0:
        onset_t = 0.5 * (ct[oi - 1] + ct[oi])
    if confirmation_ok(ct, oi):
        return ("step_stable", onset_t)
    return ("insufficient_data", None)


def process_file(in_path, out_path):
    with open(in_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    ts = [float(x) for x in data["timestamps"]]
    vs = [float(x) for x in data["values"]]
    label, onset = classify(ts, vs)
    if label in ("sustained_rise", "step_stable", "spike_recovery"):
        if onset is None:
            onset = ts[0]
        onset = min(max(float(onset), ts[0]), ts[-1])
    else:
        onset = None
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(json.dumps({"label": label, "onset_time": onset}) + "\n")


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    os.makedirs(out_dir, exist_ok=True)
    names = sorted(os.listdir(in_dir))
    for name in names:
        if not name.endswith(".in"):
            continue
        stem = name[:-3]
        process_file(os.path.join(in_dir, name),
                     os.path.join(out_dir, stem + ".out"))


if __name__ == "__main__":
    main()
