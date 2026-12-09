#!/usr/bin/env python3
"""Utility proxies of the degradation experiment (KDD E2): what a released CAN stream still supports, from CAN alone.

For every whole drive of the two evaluation folds and every degradation level, the original stream (speed and
steering-wheel angle from the native event table) is compared with the released stream (`cantraj.perturb`) and with
the released stream after the attacker's reconstruction (`cantraj.baselines.adapted.reconstruct_stream`; on the offset
noise levels also with the jump removal). Only native event tables are read: no reference position, no map. The stream
is a release as `cantraj.perturb` defines it (event times, speed, steering-wheel angle): no other column is read.

Proxies and thresholds (all fixed before any run; none is tuned). Signals are read on a regular 10 Hz grid (last event
at or before each grid time; a grid time more than 0.3 s or three message periods after its event is not used):
  trip_distance        integral of the speed over the events; retention = 1 - |released - original| / original
                       (drives of at least 100 m).
  harsh_brake_3.0_f1   acceleration = 1 s central difference of the speed, (v(t + 0.5) - v(t - 0.5)) / 1 s; an event is
  harsh_brake_2.0_f1   a run of at least 0.3 s with acceleration at or below -3.0 (-2.0) m/s2, or at or above +2.5 m/s2,
  harsh_accel_2.5_f1   placed at the middle of the run; events of the two streams are matched one to one within 3 s;
                       F1 = 2 matched / (events original + events released), pooled over drives.
  time_above_13.9      share of the grid time with speed above 13.9, 25.0 and 31.3 m/s (50, 90 and about 113 km/h);
  time_above_25        retention = 1 - |share released - share original|.
  time_above_31.3
  turn_f1              heading from speed and steering as in map_beam.integrate_can (nominal wheelbase and steering
  turn_count           ratio of the drive's platform); a turn is a run in which the heading changes by more than 45
                       degrees within 10 s (heading 5 s ahead minus heading 5 s back), placed at the middle of
                       the run; turns are matched one to one within 5 s, same direction; F1 pooled over drives;
                       count retention = 1 - |turns released - turns original| / turns original (drives with a turn).
  steer_reversal_rate  steering-wheel reversals per minute while the speed is above 5 m/s: the angle is low-pass
                       filtered at 0.6 Hz (second-order Butterworth magnitude, zero phase) and a reversal is a swing of
                       at least 3 degrees between stationary points (Markkula and Engstrom 2006); retention =
                       1 - |rate released - rate original| / rate original (drives with at least one minute above
                       5 m/s and at least one reversal).
Every value is a retention between 0 and 1 (1 = the released stream gives what the original gives). The proxies are
stand-ins for uses of the data, not measures of those uses, and they are not combined into one score. Primary proxy per
panel (fixed in advance): steer_reversal_rate for steering levels, harsh_brake_3.0_f1 for speed levels.

Statistics: pooled F1 = ratio of sums over drives; the other proxies = mean over drives; 95% percentile intervals from
1000 resamples of DRIVERS (seed as cantraj.stats). A drive on which a proxy is not defined is left out of that proxy
only (the rule looks at the original stream alone, never at an error); n_drives counts the drives used.

Output columns: level, spec, family, operation, proxy, statistic, variant (released, reconstructed, and on offset
noise levels reconstructed_jump_removal), fold (each fold and 'both'), value, ci_lo, ci_hi, n_drives, n_drivers,
primary. The level 'clean' (nothing degraded) is always written as a check: every retention on it is 1.

Command line. Nothing runs without saying which drives: a bare call stops with a message. The registered run on the
two evaluation folds needs --evaluation and is the only run that may write the registered output; an evaluation fold
is never read without that flag. Any other run (other folds, a subset of drives or of levels) is partial and needs its
own --out. Reserve levels: --with-reserve adds all of them and is for the validation fold only; a reserve level that
the reserve rule of the pre-registration added to the evaluation grid is passed by tag with --promoted-reserve.

    python scripts/kdd_utility.py --evaluation --workers 2    # -> reports/kdd/tables/utility_levels.csv
    python scripts/kdd_utility.py --evaluation --promoted-reserve sn50 --workers 2     # with a promoted reserve level
    python scripts/kdd_utility.py --folds val --max-drives 20 --out /some/scratch/utility_smoke.csv     # smoke test
    python scripts/kdd_utility.py --folds val --with-reserve --out /some/scratch/utility_val.csv        # validation
"""
import argparse
import math
import os
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
from cantraj import paths, stats  # noqa: E402
from cantraj.baselines import adapted  # noqa: E402
from cantraj.events import EventStream  # noqa: E402
from cantraj.perturb import episode_rng, parse_spec, perturb_stream  # noqa: E402

EVAL_FOLDS = ("test", "few_shot_heldout")
GRID_HZ = 10.0
GAP_S = 0.3
ACC_HALF_S = 0.5
HARSH = {"harsh_brake_3.0_f1": (-1, 3.0), "harsh_brake_2.0_f1": (-1, 2.0), "harsh_accel_2.5_f1": (+1, 2.5)}   # sign, m/s2
HARSH_MIN_RUN_S = 0.3
HARSH_MATCH_S = 3.0
SPEED_LEVELS_MPS = (13.9, 25.0, 31.3)
TURN_DEG = 45.0
TURN_HALF_WINDOW_S = 5.0
TURN_MATCH_S = 5.0
SRR_CUTOFF_HZ = 0.6
SRR_GAP_DEG = 3.0
SRR_MIN_SPEED_MPS = 5.0
SRR_MIN_MINUTES = 1.0
MIN_TRIP_M = 100.0
PRIMARY = {"steer": "steer_reversal_rate", "speed": "harsh_brake_3.0_f1"}
POOLED = tuple(HARSH) + ("turn_f1",)
MEAN = ("trip_distance",) + tuple(f"time_above_{v:g}" for v in SPEED_LEVELS_MPS) + ("turn_count", "steer_reversal_rate")
DEFAULT_OUT = os.path.join(paths.REPORTS, "kdd", "tables", "utility_levels.csv")


# ---------------------------------------------------------------------------------------------------------------------
# Building blocks (pure functions of arrays; tested in tests/test_utility.py)
def ffill(x, initial=np.nan):
    """Last finite value at or before each sample (`initial` before the first one)."""
    x = np.asarray(x, dtype=float)
    fin = np.isfinite(x)
    idx = np.maximum.accumulate(np.where(fin, np.arange(len(x)), -1))
    return np.where(idx >= 0, x[np.maximum(idx, 0)], initial)


def grid_index(t, hz=GRID_HZ, nominal_dt=None):
    """Regular grid over the stream: (grid times, index of the last event at or before each, fresh mask)."""
    t = np.asarray(t, dtype=float)
    grid = t[0] + np.arange(int(math.floor((t[-1] - t[0]) * hz)) + 1) / hz
    idx = np.searchsorted(t, grid, side="right") - 1
    dt = nominal_dt or (float(np.median(np.diff(t))) if len(t) > 1 else 0.1)
    return grid, idx, (grid - t[idx]) <= max(3.0 * dt, GAP_S)


def acceleration(v, valid, hz=GRID_HZ):
    """Central difference over 1 s on the grid; NaN at the ends and where an end point is not valid."""
    h = int(round(ACC_HALF_S * hz))
    a = np.full(len(v), np.nan)
    if len(v) > 2 * h:
        a[h:-h] = (v[2 * h:] - v[:-2 * h]) / (2.0 * h / hz)
        a[h:-h][~(valid[2 * h:] & valid[:-2 * h])] = np.nan
    return a


def runs(mask, min_len=1):
    """(start, end) index pairs (inclusive) of the runs of True that are at least min_len samples long."""
    m = np.asarray(mask, dtype=bool)
    if not m.any():
        return np.zeros((0, 2), dtype=np.int64)
    d = np.diff(np.r_[False, m, False].astype(np.int8))
    s, e = np.flatnonzero(d == 1), np.flatnonzero(d == -1) - 1
    keep = (e - s + 1) >= min_len
    return np.column_stack([s[keep], e[keep]])


def harsh_events(tg, v, valid, sign, level, hz=GRID_HZ):
    """Times of the harsh events: runs of at least HARSH_MIN_RUN_S with sign * acceleration >= level."""
    a = acceleration(v, valid, hz)
    with np.errstate(invalid="ignore"):
        r = runs(sign * a >= level, int(round(HARSH_MIN_RUN_S * hz)))
    return 0.5 * (tg[r[:, 0]] + tg[r[:, 1]]) if len(r) else np.zeros(0)


def match_events(a, b, tol):
    """Number of one-to-one matches between two sorted time lists with |a - b| <= tol (greedy in time order, which is
    optimal for one tolerance on a line)."""
    i = j = n = 0
    while i < len(a) and j < len(b):
        if abs(a[i] - b[j]) <= tol:
            n, i, j = n + 1, i + 1, j + 1
        elif a[i] < b[j]:
            i += 1
        else:
            j += 1
    return n


def f1(matched, n_a, n_b):
    """2 matched / (n_a + n_b); 1 when neither stream has an event (nothing to find, nothing invented)."""
    return 1.0 if (n_a + n_b) == 0 else 2.0 * matched / (n_a + n_b)


def retention(released, original):
    """1 - |released - original| / original, floored at 0."""
    return max(0.0, 1.0 - abs(released - original) / original)


def can_distance_heading(t, v, steer, wheelbase, ratio, nominal_dt=None):
    """Cumulative distance and heading (rad, left positive) at the event times, the arithmetic of
    map_beam.integrate_can for source 'steer' without offset: speed and yaw rate are held between events, the yaw rate
    is zero across a gap, a missing value keeps the last finite one."""
    t = np.asarray(t, dtype=float)
    thr = max(3.0 * (nominal_dt or 0.1), GAP_S)
    v_h = ffill(v, 0.0)
    om = ffill(v_h * np.tan(np.radians(np.asarray(steer, dtype=float)) / ratio) / wheelbase, 0.0) if steer is not None else np.zeros(len(t))
    dt = np.diff(t)
    return np.r_[0.0, np.cumsum(v_h[:-1] * dt)], np.r_[0.0, np.cumsum(np.where(dt > thr, 0.0, om[:-1]) * dt)]


def turn_events(tg, psi, hz=GRID_HZ):
    """(times, directions) of the turns: runs where the heading 5 s ahead minus the heading 5 s back exceeds
    TURN_DEG in one direction (+1 left, -1 right), placed at the middle of the run (the centre of a single turn)."""
    h = int(round(TURN_HALF_WINDOW_S * hz))
    if len(psi) <= 2 * h:
        return np.zeros(0), np.zeros(0)
    d = psi[2 * h:] - psi[:-2 * h]
    tc = tg[h:-h]
    thr = math.radians(TURN_DEG)
    times, dirs = [], []
    for sgn in (1.0, -1.0):
        for s, e in runs(sgn * d > thr):
            times.append(0.5 * (tc[s] + tc[e]))
            dirs.append(sgn)
    order = np.argsort(times)
    return np.array(times)[order], np.array(dirs)[order]


def match_turns(a, b):
    """Matched turns between (times, directions) a and b: within TURN_MATCH_S and in the same direction."""
    return sum(match_events(a[0][a[1] == s], b[0][b[1] == s], TURN_MATCH_S) for s in (1.0, -1.0))


def lowpass(x, hz=GRID_HZ, cutoff=SRR_CUTOFF_HZ):
    """Zero-phase low-pass with the squared magnitude of a second-order Butterworth filter (what a forward and
    backward pass of that filter gives), applied in the frequency domain on an odd-reflected signal."""
    x = np.asarray(x, dtype=float)
    n = len(x)
    pad = min(int(round(3.0 * hz / cutoff)), n - 1)
    if n < 3 or pad < 1:
        return x.copy()
    ext = np.r_[2.0 * x[0] - x[pad:0:-1], x, 2.0 * x[-1] - x[-2:-pad - 2:-1]]
    f = np.fft.rfftfreq(len(ext), 1.0 / hz)
    return np.fft.irfft(np.fft.rfft(ext) / (1.0 + (f / cutoff) ** 4), len(ext))[pad:pad + n]


def reversals(theta, gap=SRR_GAP_DEG):
    """Indices at which a steering reversal is completed (Markkula and Engstrom 2006): between stationary points of
    the filtered angle (and the two ends), an upward swing of at least `gap` counts once, and so does a downward one."""
    theta = np.asarray(theta, dtype=float)
    if len(theta) < 3:
        return np.zeros(0, dtype=np.int64)
    d = np.diff(theta)
    s = ffill(np.where(d != 0, np.sign(d), np.nan), 0.0)
    e = np.r_[0, np.flatnonzero(s[1:] * s[:-1] < 0) + 1, len(theta) - 1]
    out = []
    for th in (theta[e], -theta[e]):
        k = 0
        for j in range(1, len(e)):
            if th[j] - th[k] >= gap:
                out.append(e[j])
                k = j
            elif th[j] < th[k]:
                k = j
    return np.sort(np.array(out, dtype=np.int64))


def reversal_rate(steer, speed, valid, hz=GRID_HZ):
    """(reversals per minute while the speed is above SRR_MIN_SPEED_MPS, minutes above that speed)."""
    with np.errstate(invalid="ignore"):
        moving = valid & (speed > SRR_MIN_SPEED_MPS)
    minutes = float(moving.sum()) / hz / 60.0
    if minutes <= 0:
        return float("nan"), 0.0
    r = reversals(lowpass(ffill(steer, 0.0), hz))
    return float(moving[r].sum()) / minutes, minutes


# ---------------------------------------------------------------------------------------------------------------------
# One stream -> measurements; two streams -> per-drive components
def measure(ev, gi, static):
    """Everything the proxies need from one stream. gi = grid_index of the drive (shared by all its streams)."""
    tg, idx, fresh = gi
    v = ffill(ev.cols["speed"])[idx]
    valid = fresh & np.isfinite(v)
    out = dict(valid=valid)
    dist, psi = can_distance_heading(ev.t_s, ev.cols["speed"], ev.cols.get("steer_angle") if static else None,
                                     static[0] if static else 1.0, static[1] if static else 1.0, ev.nominal_dt)
    out["dist"] = float(dist[-1])
    out["harsh"] = {name: harsh_events(tg, v, valid, sgn, lev) for name, (sgn, lev) in HARSH.items()}
    with np.errstate(invalid="ignore"):
        out["above"] = {lev: float((valid & (v > lev)).sum()) / max(int(valid.sum()), 1) for lev in SPEED_LEVELS_MPS}
    if "steer_angle" in ev.cols:
        out["srr"], out["srr_minutes"] = reversal_rate(ev.cols["steer_angle"][idx], v, valid)
        out["turns"] = turn_events(tg, np.interp(tg, ev.t_s, psi)) if static else None
    return out


def compare(orig, rel):
    """Per-drive components of every proxy for one released stream against the original: {proxy: (a, b)}; pooled
    proxies carry (2 x matched, events original + events released), the others (retention, 1); NaN = not defined."""
    nan = (float("nan"), float("nan"))
    out = {}
    out["trip_distance"] = (retention(rel["dist"], orig["dist"]), 1.0) if orig["dist"] >= MIN_TRIP_M else nan
    for name in HARSH:
        a, b = orig["harsh"][name], rel["harsh"][name]
        out[name] = (2.0 * match_events(a, b, HARSH_MATCH_S), float(len(a) + len(b)))
    for lev in SPEED_LEVELS_MPS:
        out[f"time_above_{lev:g}"] = (1.0 - abs(rel["above"][lev] - orig["above"][lev]), 1.0)
    if orig.get("turns") is not None and rel.get("turns") is not None:
        n_o, n_r = len(orig["turns"][0]), len(rel["turns"][0])
        out["turn_f1"] = (2.0 * match_turns(orig["turns"], rel["turns"]), float(n_o + n_r))
        out["turn_count"] = (retention(n_r, n_o), 1.0) if n_o >= 1 else nan
    else:
        out["turn_f1"], out["turn_count"] = nan, nan
    if "srr" in orig and "srr" in rel and orig["srr_minutes"] >= SRR_MIN_MINUTES and orig["srr"] > 0 and math.isfinite(rel["srr"]):
        out["steer_reversal_rate"] = (retention(rel["srr"], orig["srr"]), 1.0)
    else:
        out["steer_reversal_rate"] = nan
    return out


def variants_for(operation):
    """Streams compared with the original on a level: released, reconstructed, and on offset noise the jump removal."""
    out = {"released": None, "reconstructed": adapted.reconstruct_stream}
    if operation == "noise":
        out["reconstructed_jump_removal"] = adapted.reconstruct_stream_destep
    return out


def drive_components(ev, static, levels, key):
    """Rows (level, variant, proxy, a, b) for one drive. levels: {tag: (spec, family, operation)}; the tag 'clean'
    (empty spec) is always added as a check: its retention is 1 by construction."""
    gi = grid_index(ev.t_s, GRID_HZ, ev.nominal_dt)
    orig = measure(ev, gi, static)
    rows = []
    for tag, (spec, _, operation) in {"clean": ("", "none", "none"), **levels}.items():
        released = perturb_stream(ev, parse_spec(spec), episode_rng(key, spec), drive_key=key) if spec else ev
        for variant, fn in variants_for(operation).items():
            stream = released if fn is None else fn(released)
            for proxy, (a, b) in compare(orig, measure(stream, gi, static)).items():
                rows.append((tag, variant, proxy, a, b))
    return rows


# ---------------------------------------------------------------------------------------------------------------------
# Aggregation
def pooled_ci(num, den, clusters, n_boot=1000, ci=0.95, seed=stats.SEED):
    """sum(num) / sum(den) (1 when the denominator is 0) with a percentile interval over cluster resamples."""
    num, den = np.asarray(num, dtype=float), np.asarray(den, dtype=float)
    uniq, inv = np.unique(np.asarray(clusters), return_inverse=True)
    ratio = lambda n, d: np.where(d > 0, n / np.where(d > 0, d, 1.0), 1.0)  # noqa: E731
    point = float(ratio(num.sum(), den.sum()))
    if len(uniq) < 2:
        return point, (point, point)
    sn, sd = np.bincount(inv, weights=num, minlength=len(uniq)), np.bincount(inv, weights=den, minlength=len(uniq))
    picks = np.random.default_rng(seed).integers(0, len(uniq), (n_boot, len(uniq)))
    boots = ratio(sn[picks].sum(axis=1), sd[picks].sum(axis=1))
    lo, hi = np.percentile(boots, [(1 - ci) / 2 * 100, (1 + ci) / 2 * 100])
    return point, (float(lo), float(hi))


def aggregate(comp, levels, n_boot=1000):
    """comp: frame with driver, drive, fold, level, variant, proxy, a, b. One row per level, proxy, variant and fold
    (plus fold 'both')."""
    info = {"clean": ("", "none", "none"), **levels}
    rows = []
    folds = sorted(comp.fold.unique())
    for fold in folds + (["both"] if len(folds) > 1 else []):
        c = comp if fold == "both" else comp[comp.fold == fold]
        for (level, variant, proxy), g in c.groupby(["level", "variant", "proxy"], sort=False):
            g = g[np.isfinite(g.a) & np.isfinite(g.b)]
            spec, family, operation = info[level]
            if len(g) == 0:
                value, lo, hi = float("nan"), float("nan"), float("nan")
            elif proxy in POOLED:
                value, (lo, hi) = pooled_ci(g.a, g.b, g.driver, n_boot)
            else:
                value, (lo, hi) = stats.mean_ci(g.a, g.driver, n_boot)
            rows.append(dict(level=level, spec=spec, family=family, operation=operation, proxy=proxy,
                             statistic="pooled_f1" if proxy in POOLED else "mean_retention", variant=variant, fold=fold,
                             value=value, ci_lo=lo, ci_hi=hi, n_drives=int(len(g)), n_drivers=int(g.driver.nunique()),
                             primary=bool(proxy == PRIMARY.get(family) or (family == "joint" and proxy in PRIMARY.values()))))
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------------------------------------------------
# Drives
def drive_list(folds, max_drives=None):
    """Drives of the folds with valid speed and a native event table; G3 says whether the steering is valid."""
    sd = pd.read_csv(os.path.join(paths.MANIFESTS, "split_drives.csv"), usecols=["set", "driver", "drive", "fold"])
    aw = pd.read_csv(os.path.join(paths.MANIFESTS, "availability_wide.csv"), usecols=["driver", "drive", "G1", "G3"])
    sd = sd[(sd["set"] == "main") & sd.fold.isin(folds)].merge(aw, on=["driver", "drive"], how="left")
    sd = sd[sd.G1.fillna(False).astype(bool)].sort_values(["driver", "drive"], kind="stable").reset_index(drop=True)
    sd["G3"] = sd.G3.fillna(False).astype(bool)
    if max_drives and len(sd) > max_drives:
        sd = sd.iloc[:: max(len(sd) // int(max_drives), 1)].head(int(max_drives)).reset_index(drop=True)
    dp = pd.read_csv(os.path.join(paths.MANIFESTS, "drive_platform.csv"), usecols=["driver", "drive", "platform"])
    vp = pd.read_csv(os.path.join(paths.MANIFESTS, "vehicle_params.csv"), usecols=["platform", "wheelbase_m", "steer_ratio"])
    return sd.merge(dp, on=["driver", "drive"], how="left").merge(vp, on="platform", how="left")


def _drive_job(job):
    driver, drive, fold, has_steer, wheelbase, ratio, levels = job
    import pyarrow.parquet as pq
    t0 = time.time()
    p = os.path.join(paths.native_dir(driver, drive), "carstate.parquet")
    if not os.path.exists(p):
        return driver, drive, fold, None, "no native event table", 0.0, 0.0
    cols = ["t_s", "vEgo"] + (["steeringAngleDeg"] if has_steer else [])
    tb = pq.read_table(p, columns=cols)
    t = tb.column("t_s").to_numpy()
    if len(t) < 100:
        return driver, drive, fold, None, "fewer than 100 events", 0.0, 0.0
    c = {"speed": tb.column("vEgo").to_numpy()}
    if has_steer:
        c["steer_angle"] = tb.column("steeringAngleDeg").to_numpy()
    ev = EventStream(t, c)
    ok = has_steer and np.isfinite(wheelbase) and np.isfinite(ratio) and wheelbase > 0 and ratio > 0
    lv = levels if has_steer else {k: v for k, v in levels.items() if v[1] == "speed"}
    rows = drive_components(ev, (float(wheelbase), float(ratio)) if ok else None, lv, f"{driver}/{drive}")
    return driver, drive, fold, rows, None, time.time() - t0, float(ev.t_s[-1] - ev.t_s[0])


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--evaluation", action="store_true",
                    help="the registered run on the two evaluation folds; no evaluation drive is read without this flag")
    ap.add_argument("--folds", nargs="+", default=None, help="folds of a partial run, e.g. val (not an evaluation fold; needs its own --out)")
    ap.add_argument("--levels", nargs="+", default=None, help="level tags (default: the 23 levels of adapted.LEVELS)")
    ap.add_argument("--with-reserve", action="store_true", help="add all reserve levels (validation only)")
    ap.add_argument("--promoted-reserve", nargs="+", default=[], metavar="TAG",
                    help="reserve levels that the reserve rule added to the evaluation grid (part 2 of the pre-registration)")
    ap.add_argument("--max-drives", type=int, default=None, help="evenly spaced subset of the drives (smoke test)")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--out", default=DEFAULT_OUT)
    ap.add_argument("--drives-out", default=None, help="optional parquet with the per-drive components")
    return ap.parse_args(argv)


def resolve_run(args):
    """(folds, levels, partial) of a command line; SystemExit with a message when the call is not allowed. No drive is
    read here. The rules are those of the module text: an explicit flag for the evaluation folds, the registered
    output for the complete evaluation run only, all reserve levels on validation only, promoted ones by tag."""
    if args.workers > 2:
        raise SystemExit("at most 2 workers on this machine")
    if args.evaluation and args.folds:
        raise SystemExit("--evaluation runs the two evaluation folds; do not pass --folds with it")
    if not args.evaluation and not args.folds:
        raise SystemExit("nothing to run: pass --evaluation for the registered run on the evaluation folds, "
                         "or --folds val with --out for a partial run")
    if not args.evaluation and any(f in EVAL_FOLDS for f in args.folds):
        raise SystemExit("an evaluation fold is read only with --evaluation")
    folds = list(EVAL_FOLDS) if args.evaluation else list(args.folds)
    if args.with_reserve and args.evaluation:
        raise SystemExit("--with-reserve adds every reserve level and is for the validation fold only; "
                         "on the evaluation folds pass the promoted levels with --promoted-reserve")
    unknown = [t for t in args.promoted_reserve if t not in adapted.RESERVE_LEVELS]
    if unknown:
        raise SystemExit(f"not reserve levels: {unknown}; the reserve levels are {sorted(adapted.RESERVE_LEVELS)}")
    levels = dict(adapted.LEVELS)
    levels.update(adapted.RESERVE_LEVELS if args.with_reserve else {t: adapted.RESERVE_LEVELS[t] for t in args.promoted_reserve})
    if args.levels:
        unknown = [k for k in args.levels if k not in levels]
        if unknown:
            raise SystemExit(f"unknown levels: {unknown} (a reserve level needs --with-reserve or --promoted-reserve)")
        levels = {k: levels[k] for k in args.levels}
    partial = bool(not args.evaluation or args.max_drives or args.levels)
    if partial and os.path.abspath(args.out) == os.path.abspath(DEFAULT_OUT):
        raise SystemExit("a partial run (other folds, a subset of drives or levels) needs its own --out")
    return folds, levels, partial


def main(argv=None):
    args = parse_args(argv)
    folds, levels, _ = resolve_run(args)
    drives = drive_list(folds, args.max_drives)
    jobs = [(r.driver, r.drive, r.fold, bool(r.G3), r.wheelbase_m, r.steer_ratio, levels) for r in drives.itertuples(index=False)]
    print(f"{len(jobs)} drives of {folds}, {drives.driver.nunique()} drivers, {len(levels)} levels, workers {args.workers}", flush=True)
    t_run = time.time()
    comp, skipped, secs, dur = [], [], [], []

    def collect(res):
        driver, drive, fold, rows, reason, sec, d = res
        if rows is None:
            skipped.append(reason)
            return
        secs.append(sec)
        dur.append(d)
        comp.extend((driver, drive, fold) + r for r in rows)
        if len(secs) % 100 == 0:
            print(f"  {len(secs)}/{len(jobs)} drives, {time.time() - t_run:.0f} s", flush=True)

    if args.workers > 1 and len(jobs) > 1:
        from concurrent.futures import ProcessPoolExecutor
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            for res in ex.map(_drive_job, jobs, chunksize=4):
                collect(res)
    else:
        for j in jobs:
            collect(_drive_job(j))
    comp = pd.DataFrame(comp, columns=["driver", "drive", "fold", "level", "variant", "proxy", "a", "b"])
    table = aggregate(comp, levels, args.n_boot)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    table.round(6).to_csv(args.out, index=False)
    if args.drives_out:
        os.makedirs(os.path.dirname(os.path.abspath(args.drives_out)), exist_ok=True)
        comp.to_parquet(args.drives_out, index=False)
    if skipped:
        print("drives skipped:", pd.Series(skipped).value_counts().to_dict(), flush=True)
    clean = table[(table.level == "clean") & table.value.notna()]
    print(f"check, level 'clean': retention min {clean.value.min():.6f} (must be 1)", flush=True)
    print(f"{len(secs)} drives in {time.time() - t_run:.0f} s wall; per drive median {np.median(secs):.2f} s, mean {np.mean(secs):.2f} s, "
          f"max {np.max(secs):.1f} s; drive length median {np.median(dur) / 60:.1f} min; {np.sum(secs) / (np.sum(dur) / 3600):.1f} s per drive hour", flush=True)
    print(f"{args.out}: {len(table)} rows", flush=True)


if __name__ == "__main__":
    main()
