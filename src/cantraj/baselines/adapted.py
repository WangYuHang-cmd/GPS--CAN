"""Adapted offline attacker for the degradation experiment (KDD E2): read the released stream, work out how it was
coarsened, rebuild a plausible signal, then decode with an unchanged map beam search.

The publisher's spec is never read. `infer_release` looks at the released values of one stream only:
  quantisation  every released value is a multiple of one step: the step is the approximate greatest common divisor of
                the gaps between the distinct released values (0 when two values are closer than a material step);
  hold          the value changes only at the first event of a regular bin: the period is fitted to the gaps between
                the change times (each gap is a whole number of periods, within the event spacing; a change seen late
                after a message gap is set aside, and the fit does not rest on the smallest gap alone);
  direction     the steering takes at most three values -c, 0, +c: a direction-only release, or a quantiser of step c
                whose stream never left its first step; either way |angle| >= c / 2 when the value is not 0;
  offset noise  the step across the borders of regular bins is larger than the steps next to it (steering only; the
                candidate bin lengths are fixed below and aligned to the time axis).
`reconstruct_stream` then undoes what it found, per signal:
  hold          linear interpolation between the first sample of each hold bin (`undo_hold`);
  quantisation  knots at the level-crossing times, linear in between, clipped to the released level plus or minus half
                a step, with the released level approached between crossings (`undo_quant`);
  direction     the released direction times a magnitude that depends on the speed, from a table built on TRAINING
                drives only (`build_sign_table`, file reports/kdd/steer_sign_table.csv; `undo_sign`). The band of
                the quantisation rule does not apply to a three-level stream (see `undo_sign`);
  offset noise  recon mode 1: a moving average over the bin means that keeps the shape inside each bin, its width
                chosen from the stream (`smooth_bins`, `smooth_width`); recon mode 2: the jumps at the bin borders are
                removed (`destep_bins`), which also takes out the slow part of the offsets.
When a hold is found on a quantised signal only the hold is undone (crossing times are not observable under a hold). A
time delay (steer_delay) and per-event speed noise are not inferred. The constants below were fixed on training and
validation drives; none is tuned on an evaluation fold.

What is read: the event times, speed and steering-wheel angle, the content of a release (`perturb.RELEASED_SIGNALS`).
Any other column of the stream (signal group G3 also carries the steering-wheel rate, which the probe does not
degrade) is passed on untouched and is read neither here nor by the beam search.

Offline only: interpolating between held samples uses later samples, which is legitimate for an attacker who works on
a released file and is not a causal filter. `AdaptedOffline(base, recon)` hands the reconstructed events to
`base.reconstruct`; with recon=None it is the base method, bit for bit.

`adapted_variants()` gives name -> factory for the runner (one pass over the drives runs many variants),
`variants_for_level(tag)` the names to run on a level; `LEVELS` is the full degradation grid of the experiment and
`RESERVE_LEVELS` the levels kept for validation.

    PYTHONPATH=src python -m cantraj.baselines.adapted --build-sign-table   # reports/kdd/steer_sign_table.csv
"""
from __future__ import annotations

import copy
import math
import os
from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from .. import paths
from ..events import EventStream
from .base import OfflineBaseline
from .map_beam import MapBeamSearch

# ---------------------------------------------------------------------------------------------------------------------
# Degradation grid (tag -> (perturbation spec, family, operation)). Families: steer, speed, joint.
# The 13 existing levels are those of scripts/run_icde_probe.sh; the 10 new levels extend each operation until the
# fixed attacks are expected to break. Reserve levels are run on the validation fold only (see the pre-registration).
EXISTING_LEVELS = {
    "sq2": ("steer_quant=2", "steer", "quant"), "sq5": ("steer_quant=5", "steer", "quant"),
    "sq10": ("steer_quant=10", "steer", "quant"), "sq20": ("steer_quant=20", "steer", "quant"),
    "s1hz": ("steer_hz=1", "steer", "hold"), "s02hz": ("steer_hz=0.2", "steer", "hold"),
    "sn2": ("steer_noise=2", "steer", "noise"), "sn5": ("steer_noise=5", "steer", "noise"),
    "sd05": ("steer_delay=0.5", "steer", "delay"),
    "pq1": ("speed_quant=1", "speed", "quant"), "pq2": ("speed_quant=2", "speed", "quant"),
    "pq5": ("speed_quant=5", "speed", "quant"), "v1hz": ("speed_hz=1", "speed", "hold"),
}
NEW_LEVELS = {
    "sq45": ("steer_quant=45", "steer", "quant"), "sq90": ("steer_quant=90", "steer", "quant"),
    "ss10": ("steer_sign=10", "steer", "sign"),
    "s01hz": ("steer_hz=0.1", "steer", "hold"), "s005hz": ("steer_hz=0.05", "steer", "hold"),
    "sn20": ("steer_noise=20", "steer", "noise"),
    "pq10": ("speed_quant=10", "speed", "quant"),
    "v02hz": ("speed_hz=0.2", "speed", "hold"), "v01hz": ("speed_hz=0.1", "speed", "hold"),
    "j1": ("steer_quant=20,speed_quant=5", "joint", "joint"),
}
LEVELS = {**EXISTING_LEVELS, **NEW_LEVELS}
RESERVE_LEVELS = {
    "sn50": ("steer_noise=50", "steer", "noise"), "pq20": ("speed_quant=20", "speed", "quant"),
    "s002hz": ("steer_hz=0.02", "steer", "hold"),
}

# ---------------------------------------------------------------------------------------------------------------------
# Constants of the inference (fixed before any run; none is tuned on an evaluation fold)
MIN_STEER_STEP_DEG = 1.0        # a steering step below this is the sensor's own resolution, not a release step
MIN_SPEED_STEP_MPS = 0.25
MIN_HOLD_S = 0.25               # a hold shorter than this is the message rate, not a release hold
MIN_HOLD_CHANGES = 4            # value changes needed before a hold period is fitted
MIN_HOLD_EXPLAINED = 0.9        # share of the gaps between changes that must be whole numbers of periods
MIN_HOLD_OCCUPANCY = 0.1        # share of the hold bins in which the value changed
MAX_HOLD_DIVISOR = 8            # the period is a seed gap divided by 1 to this number
HOLD_SEED_SHARES = (0.0, 0.05, 0.1)   # seed gaps of the period fit: the smallest, then the gap at these shares of the sorted gaps
MAX_HOLD_CHANCE = 1e-6          # largest chance probability of the period fit that is accepted
NOISE_BINS_S = (0.5, 1.0, 2.0, 5.0, 10.0)   # candidate bin lengths of piecewise-constant offset noise
NOISE_SHARE = 0.6               # share of bin borders whose step is larger than both neighbouring steps (chance: 1/3)
MIN_NOISE_BORDERS = 20
MIN_NOISE_DEG = 0.5
SMOOTH_WIDTHS = (1, 3, 5, 9, 15)   # candidate widths (bins) of the moving average in `smooth_bins`; 1 = leave as is
QUANT_REF_PERCENTILE = 50.0     # `undo_quant`: percentile of the level passage times that sets the ramp time
DESTEP_WINDOW_BINS = 121        # running mean that re-centres the offsets in `destep_bins` when no spread is given
DESTEP_HORIZON_BINS = 10        # bins over which a decoder is taken to average the offsets (see `destep_bins`)
GAP_S = 0.3                     # event gap (also 3 nominal periods), as in map_beam.integrate_can

SIGN_SPEED_EDGES = (0.0, 2.5, 5.0, 7.5, 10.0, 12.5, 15.0, 20.0, 25.0, 30.0)   # m/s; the last bin is open
SIGN_DEAD_BANDS = (1.0, 2.5, 5.0, 10.0, 22.5, 45.0)                           # degrees
SIGN_TABLE_HZ = 10.0
MIN_SIGN_VISIT_S = 0.5          # shortest non-zero visit counted as evidence in `undo_sign`
SIGN_TABLE_FILE = os.path.join(paths.REPORTS, "kdd", "steer_sign_table.csv")


@dataclass(frozen=True)
class SignalRelease:
    """What the released stream of one signal shows. 0 / False = not found."""
    step: float = 0.0           # quantisation step
    period: float = 0.0         # hold period (s)
    three_level: bool = False   # values in {-step, 0, +step} only (direction-like)
    noise: float = 0.0          # spread of piecewise-constant offsets
    noise_bin: float = 0.0      # their bin length (s)


# ---------------------------------------------------------------------------------------------------------------------
# Inference from the released stream
def _approx_gcd(values, tol, floor):
    """Largest g such that every value is within tol of a multiple of g (nearest-integer Euclid); 0 below `floor`."""
    g = 0.0
    for x in values:
        a, b = (float(x), g) if x >= g else (g, float(x))
        while b > tol:
            a, b = b, abs(a - round(a / b) * b)
            if a < floor:
                return 0.0
        g = a
        if g < floor:
            return 0.0
    return g


def infer_step(x, floor):
    """(step, three_level) of a released signal. step = 0 when fewer than two distinct values were released, two of
    them are closer than `floor`, or the values are not multiples of the common divisor of their gaps."""
    u = np.unique(x[np.isfinite(x)])
    if len(u) < 2:
        return 0.0, False
    mags = np.unique(np.abs(u))
    nz = mags[mags > 0]
    if len(nz) == 1 and nz[0] >= floor:                       # {-c, 0, +c} or a subset with one magnitude
        return float(nz[0]), True
    d = np.diff(u)
    if d.min() < floor:
        return 0.0, False
    tol = 1e-9 * max(1.0, float(np.abs(u).max()))
    g = float(_approx_gcd(np.unique(d), tol, floor))
    if g <= 0 or np.abs(u - np.round(u / g) * g).max() > tol:            # a quantiser releases multiples of its step
        return 0.0, False
    return g, False


def _log_binom_tail(n, k, p):
    """log P(X >= k) for X ~ Binomial(n, p), in log space (n can be thousands of gaps)."""
    if p >= 1.0 or k <= 0:
        return 0.0
    terms = [math.lgamma(n + 1) - math.lgamma(j + 1) - math.lgamma(n - j + 1) + j * math.log(p) + (n - j) * math.log1p(-p)
             for j in range(k, n + 1)]
    top = max(terms)
    return top + math.log(sum(math.exp(x - top) for x in terms))


def _fit_period(d, tol, p_min):
    """Period P such that the gaps d (sorted ascending) are whole numbers of P within tol; (0, 0) if no candidate
    explains MIN_HOLD_EXPLAINED of them with a fit that chance does not produce. Candidates: a seed gap divided by
    1, 2, ... (largest first). The seed is the smallest gap; when no candidate from it is kept, the gaps at the
    shares HOLD_SEED_SHARES of the sorted gaps are tried in turn, because one message that comes late makes the
    smallest gap shorter than a period and no other gap is a multiple of it (up to a tenth of the gaps may be off
    the grid, so a seed beyond that share cannot help). The estimate is refined with every accepted gap, shortest
    first, so that long gaps are rounded with an accurate period. Chance: a gap at a random place fits with
    probability 2 tol / P; the fit is kept when the binomial probability of at least the observed number of fitting
    gaps is below MAX_HOLD_CHANCE."""
    n = len(d)
    seeds = []
    for share in HOLD_SEED_SHARES:
        j = min(int(share * n), n - 1)
        if j not in seeds:
            seeds.append(j)
    for j in seeds:
        for m in range(1, MAX_HOLD_DIVISOR + 1):
            p = d[j] / m
            if p < p_min:
                break
            sd = sk = 0.0
            ok = 0
            for di in d:
                k = round(di / p)
                if k >= 1 and abs(di - k * p) <= tol:
                    sd += di
                    sk += k
                    ok += 1
                    p = sd / sk
            if ok < MIN_HOLD_EXPLAINED * n:
                continue
            if _log_binom_tail(n, ok, min(2.0 * tol / p, 1.0)) < math.log(MAX_HOLD_CHANCE):
                return float(p), ok / n
    return 0.0, 0.0


def infer_hold(t, x, nominal_dt=None):
    """Hold period (s) of a released signal, 0 if the stream does not look held. The first event of a hold bin comes
    up to one event spacing after the bin border, so the gaps between changes are whole periods within about one
    spacing: the tolerance is 1.5 spacings and the shortest period looked for is four tolerances (and MIN_HOLD_S).
    A change seen first after a message gap is late (the bin started inside the gap), so the next change can follow
    it by less than a period: the two gaps next to such a change are set aside before anything is tested, so that
    a message gap does not switch the inference off (as long as enough other changes remain)."""
    fin = np.isfinite(x)
    tf, xf = t[fin], x[fin]
    if len(tf) < 3:
        return 0.0
    chg = np.flatnonzero(xf[1:] != xf[:-1]) + 1
    if len(chg) < MIN_HOLD_CHANGES:
        return 0.0
    dt = nominal_dt or float(np.median(np.diff(tf)))
    tol = max(1.5 * dt, 0.015)
    p_min = max(MIN_HOLD_S, 4.0 * tol)
    c = tf[chg]
    after_gap = (c - tf[chg - 1]) > max(3.0 * dt, GAP_S)      # a change seen first after a message gap is late
    d = np.diff(c)[~(after_gap[1:] | after_gap[:-1])]
    if len(d) < MIN_HOLD_CHANGES - 1:
        return 0.0
    if d.min() < p_min - tol:                                 # two changes closer than any release hold
        return 0.0
    p, _ = _fit_period(np.sort(d), tol, p_min)
    if p <= 0:
        return 0.0
    n_bins = max((tf[-1] - tf[0]) / p, 1.0)
    if len(chg) < MIN_HOLD_OCCUPANCY * n_bins:
        return 0.0
    return p


def infer_noise(t, x, nominal_dt=None):
    """(spread, bin length) of piecewise-constant offset noise, (0, 0) if none. For every candidate bin length the
    jump across each bin border is compared with the two steps next to it (the one before and the one after, both
    inside a bin): without noise the border step is the largest of the three about one time in three, with offsets it
    almost always is. The candidate is the shortest bin length whose share of largest border steps is within 0.05 of
    the best one; it is kept when that share reaches NOISE_SHARE and the spread, the median absolute border jump /
    (0.6745 sqrt 2) (the Gaussian estimate for a difference of two offsets), reaches MIN_NOISE_DEG."""
    fin = np.isfinite(x)
    tf, xf = t[fin], x[fin]
    if len(tf) < 20:
        return 0.0, 0.0
    dt = nominal_dt or float(np.median(np.diff(tf)))
    dx = np.abs(np.diff(xf))
    near = np.diff(tf) <= max(3.0 * dt, GAP_S)
    cand = []
    for b in NOISE_BINS_S:
        bins = np.floor(tf / b)
        border = bins[1:] != bins[:-1]
        i = np.flatnonzero(border[1:-1] & ~border[:-2] & ~border[2:] & near[1:-1] & near[:-2] & near[2:]) + 1
        if len(i) < MIN_NOISE_BORDERS:
            continue
        share = float(np.mean(dx[i] > np.maximum(dx[i - 1], dx[i + 1])))
        cand.append((share, float(b), float(np.median(dx[i])) / (0.6745 * math.sqrt(2.0))))
    if not cand:
        return 0.0, 0.0
    top = max(c[0] for c in cand)
    share, b, spread = next(c for c in cand if c[0] >= top - 0.05)
    if share >= NOISE_SHARE and spread >= MIN_NOISE_DEG:
        return spread, b
    return 0.0, 0.0


def infer_release(ev: EventStream) -> dict:
    """{'speed': SignalRelease, 'steer_angle': SignalRelease} for the signals present, from the released values only."""
    out = {}
    t = ev.t_s
    if "speed" in ev.cols:
        v = ev.cols["speed"]
        step, _ = infer_step(v, MIN_SPEED_STEP_MPS)
        out["speed"] = SignalRelease(step=step, period=infer_hold(t, v, ev.nominal_dt))
    if "steer_angle" in ev.cols:
        st = ev.cols["steer_angle"]
        step, three = infer_step(st, MIN_STEER_STEP_DEG)
        period = infer_hold(t, st, ev.nominal_dt)
        noise, noise_bin = (0.0, 0.0) if (step > 0 or period > 0) else infer_noise(t, st, ev.nominal_dt)
        out["steer_angle"] = SignalRelease(step=step, period=period, three_level=three, noise=noise, noise_bin=noise_bin)
    return out


# ---------------------------------------------------------------------------------------------------------------------
# Reconstruction
def _fill(t, x, tf, yf):
    """Values yf at the finite samples tf spread over every event time (linear inside, constant outside)."""
    return np.interp(t, tf, yf) if len(tf) else x.copy()


def undo_hold(t, x, period, nominal_dt=None):
    """Linear interpolation between the first sample of each hold bin. A bin whose value did not change repeats the
    previous value, so its first sample is a knot too: the signal stays flat until one period before the next change
    and then ramps. After the last change the value is kept. A change seen first after a message gap (no event of any
    kind for more than GAP_S or three spacings) is late, because its bin started inside the gap: it is a knot at its
    own time, the flat stretch before it ends with the last bin seen before the gap, and the bins after it are counted
    back from the next change. A signal that is linear in time is recovered exactly between the first and the last
    change, also across a message gap that starts inside a bin. On a stream without a message gap the rule changes
    nothing (missing values are not a message gap: a bin whose first sample is missing counts as unchanged)."""
    fin = np.isfinite(x)
    tf, xf = t[fin], x[fin]
    if len(tf) < 2 or period <= 0:
        return x.copy()
    chg = np.flatnonzero(xf[1:] != xf[:-1]) + 1
    dt = nominal_dt or float(np.median(np.diff(tf)))
    late = (tf[chg] - t[np.flatnonzero(fin)[chg] - 1]) > max(3.0 * dt, GAP_S)   # time since the event before, finite or not
    kt, kv = [tf[0]], [xf[0]]
    prev, anchored = 0, False                                 # anchored: the previous knot is the first sample of a bin
    for i, is_late in zip(chg, late):
        gap = tf[i] - tf[prev]
        if is_late:                                           # unchanged bins seen before the gap: flat until the last of them
            m = int(math.floor((tf[i - 1] - tf[prev] + 0.5 * dt) / period)) if anchored else 0
            if m >= 1:
                kt.append(tf[prev] + m * period)
                kv.append(xf[prev])
        elif anchored:
            k = int(round(gap / period))
            if k >= 2:                                        # unchanged bins in between: flat until the last of them
                kt.append(tf[i] - gap / k)
                kv.append(xf[prev])
        elif gap > 1.05 * period:                             # the previous knot is inside a bin: count back from the change
            kt.append(tf[i] - period)
            kv.append(xf[prev])
        kt.append(tf[i])
        kv.append(xf[i])
        prev, anchored = i, not is_late
    return np.interp(t, np.array(kt), np.array(kv))


def undo_quant(t, x, step, lo=None, hi=None, relax=True, ref_q=QUANT_REF_PERCENTILE, tau=None):
    """Knots at the level-crossing times (midway between the two events around a change of level, value midway
    between the two levels), linear in between, clipped to the released level plus or minus half a step (and to
    [lo, hi]). With relax=True (default) the knowledge that the signal was on a threshold is taken to fade: the signal
    is assumed to move on at the stream's typical crossing slope until it reaches the released level, the centre of the
    quantisation bin, and to stay there until one such ramp before the next crossing. The ramp time tau is half the
    `ref_q` percentile of the time the stream took to pass through a level (enter on one side, leave on the other). A
    visit shorter than two ramps keeps the straight line when it is a passage and gets a proportionally smaller
    excursion when it enters and leaves on the same side. `tau` sets the ramp time directly. relax=False is the plain
    rule (flat on the threshold at a local extreme), kept for comparison: on validation drives it was further from the
    original signal than the released stream itself."""
    fin = np.isfinite(x)
    tf, xf = t[fin], x[fin]
    if len(tf) < 2 or step <= 0:
        return x.copy()
    chg = np.flatnonzero(xf[1:] != xf[:-1]) + 1
    if len(chg) == 0:
        return x.copy()
    ct = 0.5 * (tf[chg] + tf[chg - 1])                        # crossing times and threshold values
    cv = 0.5 * (xf[chg] + xf[chg - 1])
    kt, kv = list(ct), list(cv)
    if relax:
        lev = np.r_[xf[0], xf[chg]]                           # level of run j (run 0 before the first crossing)
        n = len(chg)
        dur = np.diff(ct)                                     # duration of the interior runs 1 .. n-1
        passage = np.sign(lev[1:n] - lev[0:n - 1]) == np.sign(lev[2:n + 1] - lev[1:n])
        if tau is None:
            if passage.any():
                tau = 0.5 * float(np.percentile(dur[passage], ref_q))
            elif len(dur):
                tau = 0.5 * float(np.percentile(dur, ref_q))
            else:
                tau = 0.5 * (float(ct[0] - tf[0]) or float(tf[-1] - ct[0]) or 1.0)
        tau = max(float(tau), 1e-6)
        for j in range(n - 1):
            a, b, level = ct[j], ct[j + 1], lev[j + 1]
            if b - a >= 2.0 * tau:
                kt += [a + tau, b - tau]
                kv += [level, level]
            elif not passage[j]:
                thr = 0.5 * (cv[j] + cv[j + 1])
                kt.append(0.5 * (a + b))
                kv.append(thr + (level - thr) * (b - a) / (2.0 * tau))
        for t_edge, t_cross, v_cross, level in ((tf[0], ct[0], cv[0], lev[0]), (tf[-1], ct[-1], cv[-1], lev[-1])):
            span = abs(t_cross - t_edge)
            if span <= 0:
                continue
            if span >= tau:                                   # level reached: knot one ramp away from the crossing
                kt.append(t_cross + math.copysign(tau, t_edge - t_cross))
                kv.append(level)
            kt.append(t_edge)
            kv.append(level if span >= tau else v_cross + (level - v_cross) * span / tau)
    order = np.argsort(np.array(kt), kind="stable")
    kt, kv = np.array(kt)[order], np.array(kv)[order]
    keep = np.r_[True, np.diff(kt) > 0]
    yf = np.clip(np.interp(tf, kt[keep], kv[keep]), xf - 0.5 * step, xf + 0.5 * step)
    if lo is not None or hi is not None:
        yf = np.clip(yf, lo, hi)
    return _fill(t, x, tf, yf)


def _bin_index(tf, bin_s):
    b = np.floor(tf / bin_s).astype(np.int64)
    return b - b[0]


def _bin_means(tf, xf, bin_s):
    b = _bin_index(tf, bin_s)
    nb = int(b[-1]) + 1
    cnt = np.bincount(b, minlength=nb).astype(float)
    return b, np.bincount(b, weights=xf, minlength=nb) / np.maximum(cnt, 1.0), cnt > 0


def _moving_average(mean, has, width):
    """Centred mean over `width` bins, existing bins only."""
    nb, h = len(mean), width // 2
    cs = np.r_[0.0, np.cumsum(np.where(has, mean, 0.0))]
    cn = np.r_[0.0, np.cumsum(has.astype(float))]
    i0 = np.maximum(np.arange(nb) - h, 0)
    i1 = np.minimum(np.arange(nb) + h + 1, nb)
    return (cs[i1] - cs[i0]) / np.maximum(cn[i1] - cn[i0], 1.0)


def smooth_width(t, x, bin_s, spread, widths=SMOOTH_WIDTHS):
    """Width of the moving average with the smallest expected squared error of a bin mean, from the stream alone: a
    width W leaves spread^2 / W of the offsets and removes, besides (1 - 1/W) spread^2 of offsets, whatever part of the
    signal changes faster than W bins; that part is the variance the average removes minus the offsets' share."""
    fin = np.isfinite(x)
    tf, xf = t[fin], x[fin]
    if len(tf) < 2 or spread <= 0:
        return 1
    _, mean, has = _bin_means(tf, xf, bin_s)
    best, best_err = 1, spread ** 2
    for w in widths:
        if w <= 1:
            continue
        removed = float(np.mean((mean - _moving_average(mean, has, w))[has] ** 2))
        err = spread ** 2 / w + max(removed - (1.0 - 1.0 / w) * spread ** 2, 0.0)
        if err < best_err:
            best, best_err = w, err
    return best


def smooth_bins(t, x, bin_s=1.0, width=5):
    """Moving average for piecewise-constant offset noise: the mean of every bin is replaced by the mean over `width`
    neighbouring bins (centred, existing bins only) and the shape inside each bin is kept. It lowers the offset of one
    bin by about sqrt(width) but leaves the slow part of the offsets, which is what a heading integration reads, and
    it flattens the part of the signal that changes faster than `width` bins (see `smooth_width`)."""
    fin = np.isfinite(x)
    tf, xf = t[fin], x[fin]
    if len(tf) < 2 or width <= 1:
        return x.copy()
    b, mean, has = _bin_means(tf, xf, bin_s)
    return _fill(t, x, tf, xf - (mean - _moving_average(mean, has, width))[b])


def _border_jump(tf, xf, b, i, slope_events, gap):
    """Step of the signal between events i-1 and i beyond what the local slope predicts (slope from up to
    `slope_events` events on each side that share the bin of i-1, respectively of i, and are not across a gap)."""
    slopes = []
    j = max(i - 1 - slope_events, 0)
    while j < i - 1 and (b[j] != b[i - 1] or tf[i - 1] - tf[j] > gap):
        j += 1
    if j < i - 1:
        slopes.append((xf[i - 1] - xf[j]) / (tf[i - 1] - tf[j]))
    j = min(i + slope_events, len(tf) - 1)
    while j > i and (b[j] != b[i] or tf[j] - tf[i] > gap):
        j -= 1
    if j > i:
        slopes.append((xf[j] - xf[i]) / (tf[j] - tf[i]))
    return (xf[i] - xf[i - 1]) - (float(np.mean(slopes)) if slopes else 0.0) * (tf[i] - tf[i - 1])


def destep_bins(t, x, bin_s=1.0, spread=None, window=None, slope_events=10):
    """Remove piecewise-constant offsets by their jumps: at each bin border the step of the released signal, minus the
    change the local slope predicts, is the difference of two consecutive offsets; the running sum of these steps is
    every offset up to a slowly drifting error, which a running mean over `window` bins removes (offsets have mean
    zero). A message gap starts a new segment.

    With `spread` (the inferred spread of the offsets) the window is set from the stream: the error of one border
    step, sigma_d, is measured at the middle of the bins, where there is no offset step; the remaining error variance
    is about spread^2 / W + sigma_d^2 W / 12, smallest at W = sqrt(12) spread / sigma_d. That error is slow, so it is
    compared with what a decoder that averages over DESTEP_HORIZON_BINS bins sees of the untouched offsets
    (spread^2 / horizon): when the removal would not be better, the stream is returned unchanged."""
    fin = np.isfinite(x)
    tf, xf = t[fin], x[fin]
    if len(tf) < 3:
        return x.copy()
    b = _bin_index(tf, bin_s)
    nb = int(b[-1]) + 1
    gap = max(3.0 * float(np.median(np.diff(tf))), GAP_S)
    first = np.flatnonzero(b[1:] != b[:-1]) + 1               # first event of every later bin
    if window is None:
        window = DESTEP_WINDOW_BINS
        if spread is not None:
            mid = (np.r_[0, first] + np.r_[first, len(tf)]) // 2
            mid = mid[(mid >= 1) & (b[mid] == b[mid - 1]) & (tf[mid] - tf[mid - 1] <= gap)]
            sigma_d = math.sqrt(float(np.mean([_border_jump(tf, xf, b, i, slope_events, gap) ** 2 for i in mid]))) if len(mid) else 0.0
            w_best = math.sqrt(12.0) * spread / max(sigma_d, 1e-6)
            if spread ** 2 / w_best + sigma_d ** 2 * w_best / 12.0 >= spread ** 2 / DESTEP_HORIZON_BINS:
                return x.copy()
            window = int(min(max(w_best, 5.0), 601.0)) | 1
    cum = np.zeros(nb)
    seg = np.zeros(nb, dtype=np.int64)
    acc, s = 0.0, 0
    for i in first:
        if tf[i] - tf[i - 1] > gap:
            acc, s = 0.0, s + 1
        else:
            acc += _border_jump(tf, xf, b, i, slope_events, gap)
        cum[b[i]] = acc
        seg[b[i]] = s
    present = np.zeros(nb, dtype=bool)
    present[b] = True
    off = np.zeros(nb)
    h = window // 2
    for s_ in np.unique(seg[present]):
        idx = np.flatnonzero(present & (seg == s_))
        c = cum[idx]
        cs = np.r_[0.0, np.cumsum(c)]
        i0 = np.maximum(np.arange(len(idx)) - h, 0)
        i1 = np.minimum(np.arange(len(idx)) + h + 1, len(idx))
        off[idx] = c - (cs[i1] - cs[i0]) / (i1 - i0)
    return _fill(t, x, tf, xf - off[b])


# ---------------------------------------------------------------------------------------------------------------------
# Direction-only steering: magnitude by speed, from training drives
def _speed_bin(v, edges=SIGN_SPEED_EDGES):
    return np.clip(np.searchsorted(np.asarray(edges), v, side="right") - 1, 0, len(edges) - 1)


def build_sign_table(streams, dead_bands=SIGN_DEAD_BANDS, edges=SIGN_SPEED_EDGES, hz=SIGN_TABLE_HZ):
    """Mean absolute steering-wheel angle outside each dead band, by speed bin. `streams` yields (driver, t, speed,
    steer) arrays of TRAINING drives; every drive is read on a regular `hz` grid (last event at or before each grid
    time) so that the statistics are weighted by time. Returns a list of row dicts."""
    nd, ns = len(dead_bands), len(edges)
    n_in = np.zeros(ns)
    n_out = np.zeros((nd, ns))
    s_out = np.zeros((nd, ns))
    n_bnd = np.zeros((nd, ns))                                # outside the dead band D and inside 3 D (first step of 2 D)
    s_bnd = np.zeros((nd, ns))
    drivers, n_drives = set(), 0
    for driver, t, v, st in streams:
        t, v, st = np.asarray(t, float), np.asarray(v, float), np.asarray(st, float)
        if len(t) < 2:
            continue
        grid = np.arange(t[0], t[-1], 1.0 / hz)
        i = np.searchsorted(t, grid, side="right") - 1
        fresh = (grid - t[i]) <= GAP_S
        vg, sg = v[i], st[i]
        ok = fresh & np.isfinite(vg) & np.isfinite(sg)
        if not ok.any():
            continue
        sb = _speed_bin(vg[ok], edges)
        mag = np.abs(sg[ok])
        n_in += np.bincount(sb, minlength=ns)
        for k, d in enumerate(dead_bands):
            m = mag > d
            n_out[k] += np.bincount(sb[m], minlength=ns)
            s_out[k] += np.bincount(sb[m], weights=mag[m], minlength=ns)
            m = m & (mag < 3.0 * d)
            n_bnd[k] += np.bincount(sb[m], minlength=ns)
            s_bnd[k] += np.bincount(sb[m], weights=mag[m], minlength=ns)
        drivers.add(driver)
        n_drives += 1
    rows = []
    for k, d in enumerate(dead_bands):
        for j in range(ns):
            rows.append(dict(dead_band_deg=float(d), speed_lo_mps=float(edges[j]),
                             speed_hi_mps=float(edges[j + 1]) if j + 1 < ns else float("inf"),
                             n_samples=int(n_in[j]), n_outside=int(n_out[k, j]),
                             share_outside=float(n_out[k, j] / n_in[j]) if n_in[j] else float("nan"),
                             mean_abs_deg=float(s_out[k, j] / n_out[k, j]) if n_out[k, j] else float("nan"),
                             n_first_step=int(n_bnd[k, j]),
                             share_first_step=float(n_bnd[k, j] / n_out[k, j]) if n_out[k, j] else float("nan"),
                             mean_abs_first_step_deg=float(s_bnd[k, j] / n_bnd[k, j]) if n_bnd[k, j] else float("nan"),
                             n_drives=n_drives, n_drivers=len(drivers), grid_hz=float(hz)))
    return rows


def train_streams(max_drives=None, log=None):
    """(driver, t, speed, steer) of the training drives with valid speed and steering, from the native event tables
    (the GPS reference is never opened)."""
    import pandas as pd
    import pyarrow.parquet as pq
    sd = pd.read_csv(os.path.join(paths.MANIFESTS, "split_drives.csv"), usecols=["set", "driver", "drive", "fold"])
    aw = pd.read_csv(os.path.join(paths.MANIFESTS, "availability_wide.csv"), usecols=["driver", "drive", "G3"])
    sd = sd[(sd.fold == "train") & (sd["set"] == "main")].merge(aw, on=["driver", "drive"], how="left")
    sd = sd[sd.G3.fillna(False).astype(bool)].sort_values(["driver", "drive"], kind="stable")
    if max_drives:
        sd = sd.iloc[:: max(len(sd) // int(max_drives), 1)].head(int(max_drives))
    for n, r in enumerate(sd.itertuples(index=False)):
        p = os.path.join(paths.native_dir(r.driver, r.drive), "carstate.parquet")
        if not os.path.exists(p):
            continue
        tb = pq.read_table(p, columns=["t_s", "vEgo", "steeringAngleDeg"])
        t = tb.column("t_s").to_numpy()
        order = np.argsort(t, kind="stable")
        if log and n % 200 == 0:
            log(f"  {n}/{len(sd)} training drives")
        yield r.driver, t[order], tb.column("vEgo").to_numpy()[order], tb.column("steeringAngleDeg").to_numpy()[order]


def _fill_nearest(m):
    good = np.flatnonzero(np.isfinite(m))
    if len(good) == 0:
        return None
    return m[good[np.argmin(np.abs(good[None, :] - np.arange(len(m))[:, None]), axis=1)]]


@lru_cache(maxsize=4)
def load_sign_table(path=None):
    """The table as dict(edges, mean, first_mean, first_share), each of the last three {dead band: array by speed
    bin}. Empty bins take the magnitude of the nearest filled bin and a first-step share of 1."""
    import pandas as pd
    path = path or SIGN_TABLE_FILE
    if not os.path.exists(path):
        raise FileNotFoundError(f"{path} is missing: run `PYTHONPATH=src python -m cantraj.baselines.adapted --build-sign-table`")
    df = pd.read_csv(path)
    out = dict(edges=np.array(sorted(df.speed_lo_mps.unique()), dtype=float), mean={}, first_mean={}, first_share={})
    for d, g in df.groupby("dead_band_deg"):
        g = g.sort_values("speed_lo_mps")
        mean = _fill_nearest(g.mean_abs_deg.to_numpy(dtype=float))
        if mean is None:
            continue
        first = _fill_nearest(g.mean_abs_first_step_deg.to_numpy(dtype=float))
        out["mean"][float(d)] = mean
        out["first_mean"][float(d)] = first if first is not None else mean
        out["first_share"][float(d)] = np.nan_to_num(g.share_first_step.to_numpy(dtype=float), nan=1.0)
    return out


def sign_band(dead_band, table):
    """The table's dead band nearest to `dead_band` (log distance)."""
    bands = np.array(sorted(table["mean"]))
    return float(bands[np.argmin(np.abs(np.log(bands) - math.log(max(dead_band, 1e-9))))])


def undo_sign(t, x, speed, table):
    """Three-level steering (-c, 0, +c): the released direction times a magnitude for the current speed from the
    training table. The dead band is c / 2. Two publishers give such a stream: a direction-only release (any angle
    beyond the dead band) and a quantiser of step c whose stream stayed inside its first step (angle below 1.5 c).
    The stream cannot tell them apart for certain, so the two magnitudes are mixed with the posterior weight of each
    publisher under equal priors: the likelihood of the quantiser is the product, over the non-zero visits of at least
    MIN_SIGN_VISIT_S, of the training share of first-step angles at the lowest speed of the visit (a slow, long turn
    is unlikely to stay inside the first step), the likelihood of the direction-only release is 1. The weight of the
    direction-only release is therefore never below one half, and the result is NOT confined to the band of a
    quantiser (c plus or minus c / 2): on a window of quantised steering that stayed inside its first step the
    magnitude can be further from the original than the released level. This is the one place where the band of
    `undo_quant` does not hold."""
    fin = np.isfinite(x)
    v = np.asarray(speed, dtype=float)
    vf = np.isfinite(v)
    if not fin.any() or not vf.any():
        return x.copy()
    d = sign_band(0.5 * float(np.abs(x[fin]).max()), table)
    held = np.maximum.accumulate(np.where(vf, np.arange(len(v)), -1))        # last finite speed at or before each event
    sb = _speed_bin(v[np.where(held >= 0, held, np.flatnonzero(vf)[0])], table["edges"])
    sgn = np.where(fin, np.sign(x), 0.0)
    start = np.flatnonzero((sgn != 0) & (np.r_[0.0, sgn[:-1]] != sgn))
    end = np.flatnonzero((sgn != 0) & (np.r_[sgn[1:], 0.0] != sgn))
    logl = 0.0
    for a, b in zip(start, end):
        if t[b] - t[a] >= MIN_SIGN_VISIT_S:
            logl += math.log(max(float(table["first_share"][d][sb[a:b + 1].min()]), 1e-3))
    w = 1.0 / (1.0 + math.exp(logl))                          # posterior weight of the direction-only release
    mag = w * table["mean"][d][sb] + (1.0 - w) * table["first_mean"][d][sb]
    return np.where(fin, sgn * mag, x)


def reconstruct_stream(ev: EventStream, info: dict | None = None, table=None, noise: str = "smooth") -> EventStream:
    """The attacker's reconstruction of a released stream: `infer_release`, then undo what was found. Signals for which
    nothing is found are returned unchanged (bit for bit). `noise`: "smooth" (moving average, the registered attacker)
    or "destep" (jump removal). `table`: the direction table (see `load_sign_table`), default the training table."""
    info = infer_release(ev) if info is None else info
    cols = {k: v.copy() for k, v in ev.cols.items()}
    t = ev.t_s
    s = info.get("speed")
    if s is not None:
        if s.period > 0:
            cols["speed"] = undo_hold(t, cols["speed"], s.period, ev.nominal_dt)
        elif s.step > 0:
            cols["speed"] = undo_quant(t, cols["speed"], s.step, lo=0.0)
    s = info.get("steer_angle")
    if s is not None:
        st = cols["steer_angle"]
        if s.three_level and "speed" in cols:
            st = undo_sign(t, st, cols["speed"], table if table is not None else load_sign_table())
            if s.period > 0:
                st = undo_hold(t, st, s.period, ev.nominal_dt)
        elif s.period > 0:
            st = undo_hold(t, st, s.period, ev.nominal_dt)
        elif s.step > 0:
            st = undo_quant(t, st, s.step)
        elif s.noise > 0:
            if noise == "destep":
                st = destep_bins(t, st, s.noise_bin, spread=s.noise)
            else:
                st = smooth_bins(t, st, s.noise_bin, smooth_width(t, st, s.noise_bin, s.noise))
        cols["steer_angle"] = st
    return EventStream(t.copy(), cols, ev.nominal_dt)


def reconstruct_stream_destep(ev: EventStream) -> EventStream:
    return reconstruct_stream(ev, noise="destep")


RECON = {0: None, 1: reconstruct_stream, 2: reconstruct_stream_destep}   # recon mode of a variant -> function


# ---------------------------------------------------------------------------------------------------------------------
# Wrapper and variants
class AdaptedOffline(OfflineBaseline):
    """`base` run on the reconstructed events. recon=None: the base method itself (same call, same inputs)."""

    def __init__(self, base, recon=None):
        self.base, self.recon = base, recon
        self.name = getattr(base, "name", "base") + ("_adapted" if recon is not None else "")
        self.needs = getattr(base, "needs", ())

    def reconstruct(self, inputs, t_query):
        if self.recon is None:
            return self.base.reconstruct(inputs, t_query)
        inp = copy.copy(inputs)                               # the caller's inputs keep the released events
        inp.events = self.recon(inputs.events)
        return self.base.reconstruct(inp, t_query)


STEER_SIGMAS = ((15.0, 20.0), (30.0, 40.0), (45.0, 60.0))     # (sigma_heading, sigma_turn) in degrees
ANCHOR_GAINS = (0.3, 0.6)
SPEED_SIGMAS = ((15.0, 20.0), (30.0, 40.0))
LEN_SIGMAS = ((0.02, 10.0), (0.05, 25.0), (0.10, 50.0))       # (sigma_len_frac, sigma_len_min_m)
DEFAULT_VARIANT = "adp_beam_r0_h15_g03_l02"                   # recon off, default parameters = map_beam_steer
SPEED_ONLY_VARIANTS = ("adp_beam_none_r0", "adp_beam_none_r1")   # r0 = map_beam_none
FAMILIES = ("steer", "steer_noise", "speed", "joint", "speed_only")


def variant_name(recon, sigma_heading_deg, anchor_gain, sigma_len_frac):
    """adp_beam_r<recon>_h<sigma_heading>_g<10 x anchor gain>_l<100 x sigma_len_frac>; recon 0 = off, 1 = on,
    2 = on with jump removal for offset noise."""
    return f"adp_beam_r{int(recon)}_h{int(round(sigma_heading_deg))}_g{int(round(anchor_gain * 10)):02d}_l{int(round(sigma_len_frac * 100)):02d}"


def _steer_grid(family):
    """(recon, sigma_heading, sigma_turn, anchor_gain, sigma_len_frac, sigma_len_min) of a family, no duplicates."""
    out = []
    if family in ("steer", "steer_noise", "joint"):
        modes = (0, 1, 2) if family == "steer_noise" else (0, 1)
        out += [(r, h, tn, g, LEN_SIGMAS[0][0], LEN_SIGMAS[0][1]) for r in modes for h, tn in STEER_SIGMAS for g in ANCHOR_GAINS]
    if family in ("speed", "joint"):
        out += [(r, h, tn, ANCHOR_GAINS[0], lf, lm) for r in (0, 1) for h, tn in SPEED_SIGMAS for lf, lm in LEN_SIGMAS]
    seen, uniq = set(), []
    for p in out:
        if p not in seen:
            seen.add(p)
            uniq.append(p)
    return uniq


def variant_params(family=None):
    """name -> dict(source, recon, sigma_heading_deg, sigma_turn_deg, anchor_gain, sigma_len_frac, sigma_len_min_m).
    family: 'steer' (recon {off, on} x 3 sigma pairs x 2 anchor gains = 12 variants), 'steer_noise' (the same with
    the third recon mode, jump removal = 18; it differs from 'on' only on a stream with offset noise), 'speed'
    (recon {off, on} x 2 sigma pairs x 3 length sigmas = 12), 'joint' (steer and speed together, 20 distinct),
    'speed_only' (the speed-only beam, recon {off, on} = 2), None (all 28)."""
    if family is not None and family not in FAMILIES:
        raise ValueError(f"unknown family {family!r}; known: {FAMILIES}")
    out = {}
    for fam in ((family,) if family else ("joint", "steer_noise")):
        if fam == "speed_only":
            continue
        for r, h, tn, g, lf, lm in _steer_grid(fam):
            out[variant_name(r, h, g, lf)] = dict(source="steer", recon=r, sigma_heading_deg=h, sigma_turn_deg=tn, anchor_gain=g,
                                                  sigma_len_frac=lf, sigma_len_min_m=lm)
    if family in (None, "speed_only"):
        for r, name in enumerate(SPEED_ONLY_VARIANTS):
            out[name] = dict(source="none", recon=r)
    return out


def _factory(p):
    kw = {k: v for k, v in p.items() if k not in ("source", "recon")}
    return lambda: AdaptedOffline(MapBeamSearch(p["source"], **kw), RECON[p["recon"]])


def adapted_variants(family=None):
    """name -> factory, to be merged into the runner's registry (`BASELINES.update(adapted_variants())`). Steering
    variants read speed and steering (group G3); the two speed-only variants read speed only (group G1)."""
    return {name: _factory(p) for name, p in variant_params(family).items()}


def level_family(tag):
    """Variant family of a level: steer, steer_noise (offset noise levels), speed or joint."""
    _, family, operation = {**LEVELS, **RESERVE_LEVELS}[tag]
    return "steer_noise" if operation == "noise" else family


def variants_for_level(tag):
    """Variant names to run on a level, by signal group: {'G3': [...], 'G1': [...]}. Steering levels leave the
    speed-only beam unchanged, so its clean rows are the reference there and no G1 pass is needed."""
    family = level_family(tag)
    out = {"G3": list(variant_params(family))}
    if family in ("speed", "joint"):
        out["G1"] = list(SPEED_ONLY_VARIANTS)
    return out


def _main():
    import argparse

    import pandas as pd
    ap = argparse.ArgumentParser(description="Build the direction-only magnitude table from training drives")
    ap.add_argument("--build-sign-table", action="store_true")
    ap.add_argument("--out", default=SIGN_TABLE_FILE)
    ap.add_argument("--max-drives", type=int, default=None, help="evenly spaced subset of the training drives (default: all)")
    args = ap.parse_args()
    if not args.build_sign_table:
        ap.error("nothing to do: pass --build-sign-table")
    rows = build_sign_table(train_streams(args.max_drives, log=lambda m: print(m, flush=True)))
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    df = pd.DataFrame(rows)
    df.round(4).to_csv(args.out, index=False)
    print(df.round(2).to_string(index=False))
    print(f"{args.out}: {len(df)} rows, {rows[0]['n_drives'] if rows else 0} training drives, {rows[0]['n_drivers'] if rows else 0} drivers")


if __name__ == "__main__":
    _main()
