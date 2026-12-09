#!/usr/bin/env python3
"""kdd_start_tables.py: tables of the start-position prior experiment (KDD E1, reports/kdd/prereg_E1_start_prior.md).

    python scripts/kdd_start_tables.py --run kdd_start [--folds test few_shot_heldout] [--out reports/kdd/tables]

Reads the prediction files of the run (stems `<baseline>__<group>` for the exact start, `<baseline>_r<R>__<group>` for a
disc of radius R metres, `<baseline>_vec__<group>` for the exact start decoded with the vectorised advance, as written
by scripts/run_kdd_start.sh), rebuilds the 1 Hz reference of every cohort window and computes per window: route
recovered (the scorer's rule), start / end within 100 m, lock and acquisition times (src/cantraj/lockmetrics.py).
Driver-clustered intervals and paired differences against R = 0 come from cantraj.stats.

Denominators and completeness. A cohort window is `attempted` for a stem when the runner wrote a prediction for it or
recorded it in its timing or skipped file. An attempted window without a prediction is a failure of the decoder and stays
in every denominator. The following are NOT decoder failures and are never counted as such in silence: a window the
runner never attempted (a chain step that was killed, or resumed incompletely), a stem whose part meta is still a
partial flush, a window whose reference cannot be rebuilt, and an expected row without any file. They are listed, and
the tables are not written. --allow-incomplete writes them anyway, flagged in the columns n_not_attempted,
n_ref_missing, partial and complete (an unattempted window then counts as no output, visibly).

Outputs (no coordinates, no episode identifiers):
  start_prior_w05.csv, start_prior_w15.csv   one row per fold x decoder x radius; `d_*` = paired difference against the
                                             exact start with the unchanged per-edge advance (the pre-registered
                                             reference), `dvec_*` = against the exact start with the vectorised advance
                                             (the advance of every disc row; like-for-like sensitivity).
                                             After every other column, `start_on_map_*` (amendment A10; a sensitivity
                                             analysis, NOT the registered result, which stays the one on all windows):
                                             the primary outcomes (route recovered, start within 100 m, locked within
                                             100 m, median lock time) and their paired differences against both R = 0
                                             rows (`start_on_map_d_*`, `start_on_map_dvec_*`) on the windows that start
                                             within 50 m of a mapped drivable edge (manifests/episode_map_v11.parquet,
                                             column start_edge_dist_m; no method output)
  start_prior_lock_curve.csv                 share locked / acquired by time t; after every other column, the lock100
                                             curve on the A10 subset (`start_on_map_*`, sensitivity analysis)
  start_prior_strata.csv                     five-minute cohort by turn count, road density tertile, road km in the
                                             disc; after those rows, the A10 stratum (start within 50 m of a mapped
                                             drivable edge, sensitivity analysis)
  start_prior_ref_gaps.csv                   cohort windows by the largest gap between reference seconds (manifest column
                                             max_gap_s); --gaps-only writes this table alone, without loading any drive
The per-window table goes to <bench>/scores/<run>/start_prior_windows.parquet (cache, not a report).

    python scripts/kdd_start_tables.py --val --run kdd_dev [--pilot-time-log FILE] [--write-frozen [--rule3-deviation ID] [--frozen-out PATH]]

Validation selection (pre-registration section 8, amendments and deviations; fold val only, run by
scripts/run_kdd_start_val.sh and scripts/run_kdd_start_val2.sh): one row per configuration and one row per
pre-registered paired comparison (with its driver-clustered interval, the two seed-to-seed noise-floor comparisons and
the noise floor of the vectorised advance; every paired row also counts the windows whose route outcome changes, rises
and falls: n_changed, n_gained, n_lost) in start_prior_val_selection.csv, and on stdout the outcome of the rules
(spacing saturation, shrink at 1 km and at 5 km, vectorised advance, pilot cost) and of the check of deviation D1.

Rule 4 is judged on the pilot row run with the spacing of rule 1 and the shrink setting of rule 2 (10 m: the two pilot
rows of the first chain; 5 m with shrink on: the pilot row of run_kdd_start_val2.sh; any other combination: undecided,
no such row is planned), on both limits of section 8: the median seconds per window (runner timing file) and the peak
memory per process, read as "Maximum resident set size" from the GNU time -v record of that run in the file given with
--pilot-time-log (without it, the memory limit and rule 4 are undecided).

--write-frozen also writes the frozen values (default reports/kdd/start_prior_frozen.json; --frozen-out writes elsewhere;
an existing file is never overwritten). It refuses when rule 1, 2 or 3 is undecided, when rule 3 is not met (unless
--rule3-deviation ID is given, the pre-registration holds a line starting with "**ID." after the line
"## Deviations (append only)", and the rows of the D1 check exist and are complete, whatever the check shows), when a
validation row is incomplete, and unless rule 4 is met on both limits on the chosen pilot row.
"""
import argparse
import datetime
import glob
import json
import os
import sys
import tempfile
import time
from fractions import Fraction

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cantraj import io, lockmetrics, metrics as M, paths, stats  # noqa: E402
from cantraj.episodes import DriveData  # noqa: E402
from paper_curves import episode_errors, turn_times  # noqa: E402
from score import LightEpisode  # noqa: E402

# key, baseline, group, protocol, radii (metres; 0 = exact start, heading unknown, unchanged per-edge advance)
DECODERS = [
    ("pf_online", "map_pf_steer", "G3", "O-M-Hm", (0, 250, 1000, 2500, 5000)),
    ("pf_lineage", "map_pf_steer_lineage", "G3", "F-M-Hm", (0, 250, 1000, 2500, 5000)),
    ("pf_speed_lineage", "map_pf_none_lineage", "G1", "F-M-Hm", (0, 250, 1000)),
    ("beam", "map_beam_steer", "G3", "F-M-Hm", (0, 250)),
]
FROZEN_RADII = {"pf_online", "pf_lineage"}          # decoders whose disc radii follow radii_w05 / radii_w15 of the frozen file
# like-for-like sensitivity rows: the exact start decoded with the vectorised advance (stem suffix _vec). Every disc row
# of the filter uses that advance, and it does not have the same distribution as the per-edge advance of the R = 0 rows
VEC0 = {"pf_online": "pf_online_vec0", "pf_lineage": "pf_lineage_vec0", "pf_speed_lineage": "pf_speed_lineage_vec0"}
RATES = ["route_ok", "start_within_100", "end_within_100", "end_within_500", "locked100", "locked50", "acquired100"]
TIMES = ["lock100_s", "lock50_s", "acq100_s", "start_err_m"]
PAIRED = ["route_ok", "start_within_100", "end_within_100", "locked100"]
NOGAP = ["locked100", "acquired100"]               # also reported on the windows without a reference gap
GAP_FREE_S = 1.5                                   # a window is gap-free when no two reference seconds are farther apart
GAP_LEVELS_S = (1.5, 5.0, 30.0)
CURVE_STEP_S = 5.0
# amendment A10 (sensitivity analysis, not the registered result): windows that start within 50 m (the start search
# radius of the exact-start decoders) of a mapped drivable edge, by the map table column start_edge_dist_m
START_ON_MAP_M = 50.0
SOM = "start_on_map_"                              # column prefix of the A10 sensitivity analysis
SOM_RATES = ["route_ok", "start_within_100", "locked100"]   # the primary outcomes (section 12) as shares
SOM_LABEL = "A10 sensitivity analysis (registered result: all windows)"   # the value of the column start_on_map_analysis
# validation selection: (key, stem of run kdd_dev), protocol F-M-Hm; the pilot rows cover the first PILOT_N windows of the file
VAL_PROTO = "F-M-Hm"
VAL_ROWS = [("exact_per_edge", "map_pf_steer_lineage__G3"), ("exact_vec", "map_pf_steer_lineage_vec__G3"),
            ("exact_per_edge_s1", "map_pf_steer_lineage_s1__G3"),
            ("r1000_sp20", "map_pf_steer_lineage_r1000_sp20__G3"), ("r1000_sp10", "map_pf_steer_lineage_r1000_sp10__G3"),
            ("r1000_sp5", "map_pf_steer_lineage_r1000_sp5__G3"), ("r1000_sp10_shrink", "map_pf_steer_lineage_r1000_sp10_shrink__G3"),
            ("r1000_sp10_s1", "map_pf_steer_lineage_s1_r1000_sp10__G3"),
            ("r5000_pilot", "map_pf_steer_lineage_r5000_pilot__G3"), ("r5000_pilot_shrink", "map_pf_steer_lineage_r5000_pilot_shrink__G3"),
            # second validation chain (scripts/run_kdd_start_val2.sh): the check of deviation D1 (vectorised advance,
            # filter seed 1) and the cost pilot at the spacing and shrink setting chosen by rules 1 and 2
            ("exact_vec_s1", "map_pf_steer_lineage_s1_vec__G3"),
            ("r5000_pilot_sp5_shrink", "map_pf_steer_lineage_r5000_pilot_sp5_shrink__G3")]
VAL_PILOT_KEYS = {"r5000_pilot", "r5000_pilot_shrink", "r5000_pilot_sp5_shrink"}
VAL_PAIRS = [("spacing 20 m minus 10 m", "r1000_sp20", "r1000_sp10"), ("spacing 10 m minus 5 m", "r1000_sp10", "r1000_sp5"),
             ("shrink on minus off (R = 1 km, 10 m)", "r1000_sp10_shrink", "r1000_sp10"),
             ("shrink on minus off (R = 5 km, pilot windows)", "r5000_pilot_shrink", "r5000_pilot"),
             ("vectorised minus per-edge advance (exact start)", "exact_vec", "exact_per_edge"),
             ("noise floor: seed 1 minus seed 0 (exact start, per-edge advance)", "exact_per_edge_s1", "exact_per_edge"),
             ("noise floor: seed 1 minus seed 0 (R = 1 km, 10 m)", "r1000_sp10_s1", "r1000_sp10"),
             ("vectorised minus per-edge advance (exact start, seed 1)", "exact_vec_s1", "exact_per_edge_s1"),
             ("noise floor: seed 1 minus seed 0 (exact start, vectorised advance)", "exact_vec_s1", "exact_vec")]
PILOT_N = 120
SATURATION_POINT = 0.01            # 1 point of route-recovered share
PILOT_MAX_MEDIAN_S = 60.0
# Peak memory limit of rule 4 (at most 3.5 GB per process). GNU time -v prints "Maximum resident set size (kbytes)",
# the ru_maxrss of getrusage(2), which Linux counts in units of 1024 bytes. 3.5 GB is read as 3.5e9 bytes (SI
# gigabytes, the strictest of the usual readings; 3.5 GiB would be 3,670,016 kB), so the limit in those units is
# 3.5e9 / 1024 = 3,417,968.75 kB: a run meets it when its peak is at most 3,417,968 kB.
PILOT_MAX_RSS_GB = 3.5
PILOT_MAX_RSS_KB = PILOT_MAX_RSS_GB * 1e9 / 1024
PILOT_BASELINE = "map_pf_steer_lineage"
# rule 4 is judged on the pilot row run with the spacing of rule 1 and the shrink setting of rule 2:
# (spacing m, shrink) -> (row key, stem suffix of its runner command). The first chain ran the pilot at 10 m with shrink
# off and on, the second chain at 5 m with shrink on; no other pilot row is planned
PILOT_ROW_OF = {(10, False): ("r5000_pilot", "_r5000_pilot"), (10, True): ("r5000_pilot_shrink", "_r5000_pilot_shrink"),
                (5, True): ("r5000_pilot_sp5_shrink", "_r5000_pilot_sp5_shrink")}
# deviation D1 (rule 3 not met): the four paired differences of route recovered its check reads, all at the exact start
D1_PAIRS = dict(s0=("exact_vec", "exact_per_edge"), s1=("exact_vec_s1", "exact_per_edge_s1"),
                floor_per_edge=("exact_per_edge_s1", "exact_per_edge"), floor_vec=("exact_vec_s1", "exact_vec"))
D1_MIN_MEAN = Fraction(1, 100)     # 1 point, compared exactly
DEVIATIONS_HEADING = "## Deviations (append only)"
TURN_BINS = ((0, 1, "0 to 1"), (2, 3, "2 to 3"), (4, 10 ** 9, "4 or more"))


def stem(baseline, group, radius):
    return f"{baseline}{'' if radius == 0 else f'_r{int(radius)}'}__{group}"


def expected_rows(wins, frozen_path=None):
    """(win, decoder key, baseline, group, protocol, radius, stem) of every row scripts/run_kdd_start.sh writes. The disc
    radii of the two steering filters follow radii_<win> of the frozen file when it names them (pre-registered fallback:
    5 km on the five-minute cohort only)."""
    fz = json.load(open(frozen_path)) if frozen_path and os.path.exists(frozen_path) else {}
    out = []
    for win in wins:
        allowed = {int(r) for r in fz[f"radii_{win}"]} if f"radii_{win}" in fz else None
        for key, baseline, group, proto, radii in DECODERS:
            for R in radii:
                if R == 0 or key not in FROZEN_RADII or allowed is None or int(R) in allowed:
                    out.append((win, key, baseline, group, proto, int(R), stem(baseline, group, R)))
            if key in VEC0:
                out.append((win, VEC0[key], baseline, group, proto, 0, f"{baseline}_vec__{group}"))
    return out


def window_metrics(ep, pred):
    """Per-window metrics from the Top-1 predictions (pred = None or empty: no output)."""
    if pred is None or len(pred) == 0:
        out = dict(no_output=True, route_ok=False, end_within_100=False, end_within_500=False)
        out.update(lockmetrics.no_output_summary())
    else:
        err, t_rel, xy = episode_errors(ep, pred)
        e = np.where(np.isfinite(err), err, np.inf)
        pr = M.path_recovery(xy, np.column_stack([ep._x, ep._y])).get(f"path_recall{int(M.ROUTE_OK[0])}", np.nan)
        out = dict(no_output=False, route_ok=bool(np.isfinite(pr) and pr >= M.ROUTE_OK[1]),
                   end_within_100=bool(len(e) and e[-1] <= 100.0), end_within_500=bool(len(e) and e[-1] <= 500.0))
        out.update(lockmetrics.lock_summary(err, t_rel))
    out["locked100"] = bool(np.isfinite(out["lock100_s"]))
    out["locked50"] = bool(np.isfinite(out["lock50_s"]))
    out["acquired100"] = bool(np.isfinite(out["acq100_s"]))
    return out


def load_references(man, limit_log=100):
    """LightEpisode of every manifest window, one light drive load per drive (GPS reference + speed grid)."""
    gman = io.load_manifest().set_index(["driver", "drive"])
    eps = {}
    t0 = time.time()
    groups = list(man.groupby(["driver", "drive"], sort=True))
    for n, ((driver, drive), g) in enumerate(groups):
        if (driver, drive) not in gman.index:
            continue
        r = gman.loc[(driver, drive)]
        dd = DriveData(driver, drive, delta_s=io.time_compensation(r["gps_sources"], r["gps_rate_hz"]), input_layer="events", light=True)
        want = set(g.episode_id)
        for w in g.win.unique():
            for e in dd.episodes(w):
                if e.episode_id in want:
                    eps[e.episode_id] = LightEpisode(e)
        del dd
        if n % limit_log == 0:
            print(f"  references: {n}/{len(groups)} drives, {len(eps)} windows, {time.time() - t0:.0f} s", flush=True)
    return eps


def read_preds(run, proto, st):
    files = sorted(glob.glob(os.path.join(paths.PREDS, run, proto, f"{st}.part*.parquet")))
    if not files:
        return None
    df = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    return df[df.candidate_id == 0].drop_duplicates(["episode_id", "t"])


def read_side(run, proto, st):
    files = sorted(glob.glob(os.path.join(paths.PREDS, run, proto, f"{st}.part*.startprior.csv")))
    if not files:
        return pd.DataFrame(columns=["episode_id", "n_init", "capped", "road_m", "n_final", "n_absent_tiles"])
    return pd.concat([pd.read_csv(f) for f in files], ignore_index=True).drop_duplicates("episode_id", keep="last")


def read_attempts(run, proto, st):
    """What the runner recorded for a stem besides its predictions: the windows it attempted without necessarily writing
    a prediction (timing rows of the protocol, output or failure; skipped rows with their reason), and whether any part
    meta is still a partial flush (a pass that did not reach its final write). Returns (set of episode ids, partial)."""
    d = os.path.join(paths.PREDS, run, proto)
    att = set()
    for f in sorted(glob.glob(os.path.join(d, f"{st}.part*.timing.csv"))):
        t = pd.read_csv(f)
        att |= set(t.key[t.protocol == proto])
    for f in sorted(glob.glob(os.path.join(d, f"{st}.part*.skipped.csv"))):
        att |= set(pd.read_csv(f).episode_id)
    partial = False
    for f in sorted(glob.glob(os.path.join(d, f"{st}.part*.meta.json"))):
        with open(f) as fh:
            partial |= bool(json.load(fh).get("partial"))
    return att, partial


def median_ci(values, drivers):
    """Median with failures as +inf and a driver-clustered interval with nearest-rank bounds. The resamples are those of
    stats.median_inf; that function interpolates between order statistics (np.percentile), which gives NaN when a bound
    falls between two infinite bootstrap medians, the usual case once about half of the windows never lock. Nearest-rank
    bounds are always one of the bootstrap medians: a number or +inf, never NaN."""
    return stats.seed_median(np.asarray(values, dtype=float)[None, :], np.asarray(drivers))


def rate_cols(d, n_ref_missing=0):
    """Shares with driver-clustered intervals, medians of the times with failures as +inf, completeness counts."""
    n_na = int((~d.attempted.astype(bool)).sum())
    partial = bool(d.partial.astype(bool).any())
    row = dict(n=int(len(d)), n_drivers=int(d.driver.nunique()), n_no_output=int(d.no_output.sum()), n_not_attempted=n_na,
               n_ref_missing=int(n_ref_missing), partial=partial, complete=bool(n_na == 0 and n_ref_missing == 0 and not partial),
               n_capped=int(d.capped.fillna(False).astype(bool).sum()), n_absent_tiles=int((d.n_absent_tiles.fillna(0) > 0).sum()))
    for c in RATES:
        m, (lo, hi) = stats.mean_ci(d[c].astype(float).to_numpy(), d.driver.to_numpy())
        row[c], row[f"{c}_lo"], row[f"{c}_hi"] = m, lo, hi
    for c in TIMES:
        m, (lo, hi) = median_ci(d[c].to_numpy(dtype=float), d.driver.to_numpy())
        row[f"{c}_median"], row[f"{c}_median_lo"], row[f"{c}_median_hi"] = m, lo, hi
    g = d[d.max_gap_s <= GAP_FREE_S]                     # sensitivity: windows whose reference has no gap
    row["n_nogap"] = int(len(g))
    for c in NOGAP:
        m, (lo, hi) = stats.mean_ci(g[c].astype(float).to_numpy(), g.driver.to_numpy()) if len(g) else (np.nan, (np.nan, np.nan))
        row[f"{c}_nogap"], row[f"{c}_nogap_lo"], row[f"{c}_nogap_hi"] = m, lo, hi
    return row


def paired_cols(d, d0, prefix="d_", cols=PAIRED):
    """Mean paired difference (d minus d0) on the same windows, driver-clustered interval."""
    row = {}
    j = d.merge(d0[["episode_id"] + list(cols)], on="episode_id", suffixes=("", "_r0"))
    for c in cols:
        p = stats.paired(j[c].astype(float).to_numpy(), j[f"{c}_r0"].astype(float).to_numpy(), j.driver.to_numpy()) if len(j) else dict(n=0)
        row[f"{prefix}{c}"], row[f"{prefix}{c}_lo"], row[f"{prefix}{c}_hi"] = p.get("mean", np.nan), p.get("mean_lo", np.nan), p.get("mean_hi", np.nan)
        row[f"{prefix}{c}_n"] = p.get("n", 0)
        row[f"{prefix}{c}_excludes_zero"] = bool(p.get("n", 0) and (p["mean_lo"] > 0 or p["mean_hi"] < 0))
    return row


# ---- amendment A10: windows that start on a mapped road (sensitivity analysis)

def start_on_map_flags(episode_ids, map_table):
    """A10: True for the windows that start within START_ON_MAP_M of a mapped drivable edge, by the map table column
    start_edge_dist_m (a property of the map and the true start, no method output). A window the table does not list, or
    without a finite distance, does not start on the map."""
    dist = dict(zip(map_table.episode_id, map_table.start_edge_dist_m))
    v = np.array([dist.get(e, np.nan) for e in episode_ids], dtype=float)
    return np.isfinite(v) & (v <= START_ON_MAP_M)


def start_on_map_cols(d, d0=None, dv=None):
    """A10 sensitivity columns of a summary-table row: the primary outcomes on the windows of the row that start within
    50 m of a mapped drivable edge, and their paired differences on the same subset against the exact start with the
    per-edge advance (d0: start_on_map_d_*) and with the vectorised advance (dv: start_on_map_dvec_*)."""
    s = d[d.start_on_map.astype(bool)]
    row = {f"{SOM}analysis": SOM_LABEL, f"{SOM}n": int(len(s)), f"{SOM}n_drivers": int(s.driver.nunique()),
           f"{SOM}n_no_output": int(s.no_output.astype(bool).sum())}
    for c in SOM_RATES:
        m, (lo, hi) = stats.mean_ci(s[c].astype(float).to_numpy(), s.driver.to_numpy()) if len(s) else (np.nan, (np.nan, np.nan))
        row[f"{SOM}{c}"], row[f"{SOM}{c}_lo"], row[f"{SOM}{c}_hi"] = m, lo, hi
    m, (lo, hi) = median_ci(s.lock100_s.to_numpy(dtype=float), s.driver.to_numpy()) if len(s) else (np.nan, (np.nan, np.nan))
    row[f"{SOM}lock100_s_median"], row[f"{SOM}lock100_s_median_lo"], row[f"{SOM}lock100_s_median_hi"] = m, lo, hi
    if d0 is not None and len(d0):
        row.update(paired_cols(s, d0[d0.start_on_map.astype(bool)], f"{SOM}d_", SOM_RATES))
    if dv is not None and len(dv):
        row.update(paired_cols(s, dv[dv.start_on_map.astype(bool)], f"{SOM}dvec_", SOM_RATES))
    return row


def start_on_map_curve(d, grid):
    """A10 sensitivity columns of the lock curve: share locked within 100 m by time t on the windows that start within
    50 m of a mapped drivable edge, with its driver-clustered interval."""
    s = d[d.start_on_map.astype(bool)]
    v, drv = s.lock100_s.to_numpy(dtype=float), s.driver.to_numpy()
    out = {f"{SOM}n": int(len(s)), f"{SOM}share_lock100": lockmetrics.share_by_time(v, grid)}
    ci = [stats.mean_ci((v <= t).astype(float), drv)[1] for t in grid] if len(s) else [(np.nan, np.nan)] * len(grid)
    out[f"{SOM}share_lock100_lo"], out[f"{SOM}share_lock100_hi"] = [x[0] for x in ci], [x[1] for x in ci]
    return out


def eval_cohorts(args):
    """Evaluation cohorts from the manifests alone (no prediction is read): the windows of the cohort lists in the
    manifest folds that pass the v1.1 map rule, with the A10 flag start_on_map."""
    man = pd.read_parquet(args.manifest)
    man = man[man.eligible_main & man.fold.isin(args.folds)]
    if "set" in man:                                   # the controlled supplement never enters a statistic
        man = man[man["set"] != "controlled"]
    man = man[man.fold != "supplement"]
    map_tab = pd.read_parquet(args.map_episodes, columns=["episode_id", "map_ok", "start_edge_dist_m"])
    map_ok = set(map_tab.episode_id[map_tab.map_ok])
    cohorts = {}
    for win, path in (("w05", args.w05_cohort), ("w15", args.w15_cohort)):
        if not path or not os.path.exists(path):
            continue
        ids = set(pd.read_csv(path).episode_id)
        c = man[man.episode_id.isin(ids) & (man.win == win)]
        n_all = len(c)
        c = c[c.episode_id.isin(map_ok)]
        c = c[["episode_id", "driver", "drive", "win", "fold", "max_gap_s"]].reset_index(drop=True)
        c["start_on_map"] = start_on_map_flags(c.episode_id, map_tab)
        cohorts[win] = c
        print(f"{win} cohort: {len(ids)} listed, {n_all} in the manifest folds {args.folds}, {len(c)} with the v1.1 map rule", flush=True)
        n_on = int(c.start_on_map.sum())
        print(f"{win} cohort: {n_on} of {len(c)} windows start within {START_ON_MAP_M:.0f} m of a mapped drivable edge, {len(c) - n_on} do not "
              f"(A10 stratum start_on_map, map table column start_edge_dist_m; "
              + ", ".join(f"{f} {int(c.start_on_map[c.fold == f].sum())} of {int((c.fold == f).sum())}" for f in args.folds) + ")", flush=True)
    return cohorts


def gap_table(cohorts, fold_sets):
    """Cohort windows by the largest gap between consecutive reference seconds (manifest column max_gap_s). The lock and
    acquisition metrics are evaluated at the available reference seconds, so a hold of 30 reference points spans more than
    30 s in a window with a gap."""
    rows = []
    for win, coh in cohorts.items():
        for fname, fl in fold_sets:
            c = coh[coh.fold.isin(fl)]
            g = c.max_gap_s.to_numpy(dtype=float)
            row = dict(win=win, fold=fname, n=int(len(c)), n_drivers=int(c.driver.nunique()))
            for lv in GAP_LEVELS_S:
                row[f"n_gap_above_{lv:g}_s".replace(".", "p")] = int((g > lv).sum())
            row["n_gap_free"] = int((g <= GAP_FREE_S).sum())
            rows.append(row)
    return pd.DataFrame(rows)


def read_secs(run, proto, st):
    """Per-window decoder seconds from the runner's timing file."""
    files = sorted(glob.glob(os.path.join(paths.PREDS, run, proto, f"{st}.part*.timing.csv")))
    if not files:
        return {}
    t = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    t = t[t.protocol == proto].drop_duplicates("key", keep="last")
    return dict(zip(t.key, t.secs))


# ---- validation rules (section 8, amendments A2, A3, A5, deviation D1): pure functions of the paired differences

def within_point(m):
    """True when a paired difference of route-recovered share is below 1 point in absolute value; None when missing. The
    result is a Python bool (a numpy comparison gives numpy.bool_, which the rules below would not read as False)."""
    return bool(abs(m) < SATURATION_POINT) if m is not None and np.isfinite(m) else None


def rule_spacing(d20_10, d10_5):
    """Rule 1 from the paired differences 20 m minus 10 m and 10 m minus 5 m (None: comparison missing): (spacing_m,
    saturated); (None, None) when undecided. The rule is read in its order: 20 m if 20 m minus 10 m is below 1 point;
    otherwise 10 m if 10 m minus 5 m is; otherwise 5 m. A missing comparison that the order reaches leaves it undecided
    (without 20 m minus 10 m, 20 m can be neither chosen nor ruled out)."""
    s20, s10 = within_point(d20_10), within_point(d10_5)
    if s20 is None:
        return None, None
    if s20:
        return 20, True
    if s10 is None:
        return None, None
    return (10, True) if s10 else (5, False)


def rule_shrink(d_1km, d_5km):
    """Rule 2 (amendment A3): shrink on only if within 1 point at 1 km AND at 5 km; None when a comparison is missing."""
    sh1, sh5 = within_point(d_1km), within_point(d_5km)
    return None if (sh1 is None or sh5 is None) else bool(sh1 and sh5)


def route_changes(a, b):
    """Windows whose route outcome changes between two rows on the same windows (a minus b): n_changed, n_gained (not
    recovered in b, recovered in a), n_lost (the reverse)."""
    d = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    return dict(n_changed=int((d != 0).sum()), n_gained=int((d > 0).sum()), n_lost=int((d < 0).sum()))


def d1_check(diff):
    """The check of deviation D1 of the pre-registration (rule 3 not met), as D1 states it: the explanation counts as
    confirmed if vectorised minus per-edge at seed 1 is positive as well (as at seed 0: both same-seed differences
    positive), and if the mean of the two same-seed differences is at least 1 point and larger in absolute value than
    both seed-to-seed differences (per-edge: exact_per_edge_s1 minus exact_per_edge; vectorised: exact_vec_s1 minus
    exact_vec). Otherwise it is `not confirmed` (the source is reported as undecided between 2 and 3).

    diff: {(a, b): dict(n, n_gained, n_lost, complete, ...)}, route recovered on the same windows. Every difference is
    taken as (gained - lost) / n, the mean of the per-window differences, and compared as an exact fraction, so a value
    on the 1-point boundary is not decided by rounding. Returns (status, info); status `undecided` when one of the four
    comparisons is missing, incomplete or empty, or when they are not on the same number of windows."""
    missing = [f"{a} minus {b}" for a, b in D1_PAIRS.values()
               if (a, b) not in diff or not diff[(a, b)].get("complete") or not diff[(a, b)].get("n")]
    if missing:
        return "undecided", dict(missing=missing)
    ns = sorted({int(diff[p]["n"]) for p in D1_PAIRS.values()})
    if len(ns) != 1:
        return "undecided", dict(missing=[f"the four comparisons are on different numbers of windows {ns}"])
    v = {k: Fraction(int(diff[p]["n_gained"]) - int(diff[p]["n_lost"]), int(diff[p]["n"])) for k, p in D1_PAIRS.items()}
    mean = (v["s0"] + v["s1"]) / 2
    info = dict(values=v, mean=mean, positive=bool(v["s0"] > 0 and v["s1"] > 0), at_least_1_point=bool(mean >= D1_MIN_MEAN),
                above_floors=bool(abs(mean) > abs(v["floor_per_edge"]) and abs(mean) > abs(v["floor_vec"])))
    ok = info["positive"] and info["at_least_1_point"] and info["above_floors"]
    return ("confirmed" if ok else "not confirmed"), info


def pilot_row_for(spacing, shrink):
    """(row key, stem suffix) of the pilot row rule 4 is judged on: the row run with the spacing of rule 1 and the shrink
    setting of rule 2. None when rule 1 or 2 is undecided, or when no pilot row with that combination is planned."""
    if spacing is None or shrink is None:
        return None
    return PILOT_ROW_OF.get((int(spacing), bool(shrink)))


def rule4_outcome(median_s, peak_kb):
    """Rule 4 on the chosen pilot row, both limits of section 8: (met, time_ok, mem_ok), each True, False or None
    (undecided). time_ok: median seconds per window at most PILOT_MAX_MEDIAN_S; mem_ok: peak resident set size (kB of
    1024 bytes, GNU time) at most PILOT_MAX_RSS_KB. met is False as soon as one limit is not met (the fallbacks of rule 4
    then apply), True when both are met, None otherwise."""
    time_ok = None if median_s is None or not np.isfinite(median_s) else bool(median_s <= PILOT_MAX_MEDIAN_S)
    mem_ok = None if peak_kb is None else bool(peak_kb <= PILOT_MAX_RSS_KB)
    met = False if (time_ok is False or mem_ok is False) else (True if (time_ok and mem_ok) else None)
    return met, time_ok, mem_ok


def parse_gnu_time(text):
    """The records of GNU `time -v` output in a text: a file written with time -v -o (or -a -o), or a chain log that
    holds such output among other lines. One dict per "Command being timed" line: command (str), max_rss_kb (int or None),
    exit_status (int or None), abnormal (the "Command exited with non-zero status ..." or "Command terminated by signal
    ..." line GNU time prints before the record, or None)."""
    recs, pending = [], None

    def num(s):
        try:
            return int(s.rsplit(":", 1)[1].strip())
        except ValueError:
            return None
    for line in text.splitlines():
        s = line.strip()
        if s.startswith(("Command exited with non-zero status", "Command terminated by signal")):
            pending = s
        elif s.startswith("Command being timed:"):
            cmd = s[len("Command being timed:"):].strip()
            if len(cmd) >= 2 and cmd[0] == cmd[-1] == '"':
                cmd = cmd[1:-1]
            recs.append(dict(command=cmd, max_rss_kb=None, exit_status=None, abnormal=pending))
            pending = None
        elif recs and s.startswith("Maximum resident set size (kbytes):"):
            recs[-1]["max_rss_kb"] = num(s)
        elif recs and s.startswith("Exit status:"):
            recs[-1]["exit_status"] = num(s)
    return recs


def pilot_peak_rss(records, stem_suffix, run, baseline=PILOT_BASELINE):
    """Peak memory per process of one pilot row: the largest "Maximum resident set size" over the GNU time records whose
    command runs scripts/run_baseline.py for that run, that baseline and exactly that stem suffix (several records: a
    step that was resumed, or a killed attempt; the largest counts). Returns (peak kB or None, number of such records)."""
    vals = []
    for r in records or []:
        tok = r["command"].split()

        def arg(name):
            return {tok[i + 1] for i in range(len(tok) - 1) if tok[i] == name}
        if (any(t.endswith("run_baseline.py") for t in tok) and stem_suffix in arg("--stem-suffix") and run in arg("--run")
                and baseline in arg("--baselines") and r["max_rss_kb"] is not None):
            vals.append(int(r["max_rss_kb"]))
    return (max(vals) if vals else None), len(vals)


def deviation_declared(text, dev_id):
    """True when the pre-registration text holds a line starting with "**<dev_id>." after the line "## Deviations
    (append only)" (a deviation is a dated paragraph appended under that heading)."""
    lines = text.splitlines()
    heads = [k for k, ln in enumerate(lines) if ln.rstrip() == DEVIATIONS_HEADING]
    return bool(heads) and any(ln.startswith(f"**{dev_id}.") for ln in lines[heads[0] + 1:])


def val_outcomes(diff, medians, time_records, run):
    """Outcomes of the pre-registered rules and of the D1 check. diff: {(a, b): dict(mean, lo, hi, complete, n,
    n_changed, n_gained, n_lost)} of route recovered; medians: {pilot key: median seconds per window or None};
    time_records: parse_gnu_time of --pilot-time-log (None: no file). Pure: reads no file."""
    def m(a, b):
        return diff[(a, b)]["mean"] if (a, b) in diff else None
    spacing, saturated = rule_spacing(m("r1000_sp20", "r1000_sp10"), m("r1000_sp10", "r1000_sp5"))
    shrink = rule_shrink(m("r1000_sp10_shrink", "r1000_sp10"), m("r5000_pilot_shrink", "r5000_pilot"))
    vec_ok = within_point(m("exact_vec", "exact_per_edge"))
    nf0 = m("exact_per_edge_s1", "exact_per_edge")
    within_floor = None
    if vec_ok is not None and nf0 is not None and np.isfinite(nf0):
        within_floor = bool(abs(m("exact_vec", "exact_per_edge")) <= abs(nf0))
    d1, d1_info = d1_check(diff)
    pilot = pilot_row_for(spacing, shrink)
    median = medians.get(pilot[0]) if pilot else None
    peak, n_rec = pilot_peak_rss(time_records, pilot[1], run) if (pilot and time_records is not None) else (None, 0)
    met, time_ok, mem_ok = rule4_outcome(median, peak) if pilot else (None, None, None)
    return dict(spacing=spacing, saturated=saturated, shrink=shrink, vec_ok=vec_ok, within_floor=within_floor, d1=d1, d1_info=d1_info,
                pilot=pilot, pilot_median=median, pilot_peak_kb=peak, pilot_n_records=n_rec, rule4=met, time_ok=time_ok, mem_ok=mem_ok)


def rule_lines(o, diff, medians, time_log=None, time_log_found=False):
    """The printed outcome of every rule (with its paired difference, its driver-clustered interval and the seed-to-seed
    noise floor) and of the D1 check (with its inputs)."""
    def show(a, b):
        if (a, b) not in diff or not np.isfinite(diff[(a, b)]["mean"]):
            return "not available"
        x = diff[(a, b)]
        return f"{100 * x['mean']:+.2f} points [{100 * x['lo']:+.2f}, {100 * x['hi']:+.2f}]" + ("" if x["complete"] else " (INCOMPLETE rows)")

    def counted(a, b):
        if (a, b) not in diff:
            return "not available"
        x = diff[(a, b)]
        return f"{show(a, b)} ({x['n_changed']} windows change, {x['n_gained']} gained, {x['n_lost']} lost, of {x['n']})"

    def yes(v):
        return "yes" if v else "no"
    spacing, saturated, shrink, vec_ok, within_floor = o["spacing"], o["saturated"], o["shrink"], o["vec_ok"], o["within_floor"]
    nf0, nf1 = ("exact_per_edge_s1", "exact_per_edge"), ("r1000_sp10_s1", "r1000_sp10")
    L = [f"noise floor, seed 1 minus seed 0, exact start (per-edge advance): {show(*nf0)}",
         f"noise floor, seed 1 minus seed 0, R = 1 km at 10 m: {show(*nf1)}",
         f"rule 1 (spacing): {'undecided (rows missing)' if spacing is None else f'{spacing} m' + ('' if saturated else ', saturation NOT shown')}"
         f"; 20 m minus 10 m: {show('r1000_sp20', 'r1000_sp10')}; 10 m minus 5 m: {show('r1000_sp10', 'r1000_sp5')}",
         f"rule 2 (shrink, on only if within 1 point at 1 km and at 5 km): {'undecided (rows missing)' if shrink is None else 'on' if shrink else 'off'}"
         f"; on minus off at 1 km: {show('r1000_sp10_shrink', 'r1000_sp10')}; at 5 km (pilot windows): {show('r5000_pilot_shrink', 'r5000_pilot')}",
         f"rule 3 (vectorised advance within 1 point of the per-edge advance): {'undecided (rows missing)' if vec_ok is None else 'met' if vec_ok else 'NOT met: stop and explain'}"
         f"; vectorised minus per-edge: {show('exact_vec', 'exact_per_edge')}"
         + ("" if within_floor is None else f"; absolute difference {'not larger' if within_floor else 'LARGER'} than the seed-to-seed noise floor")]
    # deviation D1
    if o["d1"] == "undecided":
        verdict = f"undecided (missing or incomplete: {', '.join(o['d1_info']['missing'])})"
    else:
        i = o["d1_info"]
        verdict = (("confirmed" if o["d1"] == "confirmed" else "not confirmed (the source is reported as undecided between 2 and 3)")
                   + f"; mean of the two same-seed differences {100 * float(i['mean']):+.2f} points (both same-seed differences positive: "
                   f"{yes(i['positive'])}; at least 1 point: {yes(i['at_least_1_point'])}; larger in absolute value than both "
                   f"seed-to-seed differences: {yes(i['above_floors'])})")
    L.append("D1 check (confirmed if vectorised minus per-edge at seed 1 is positive as well, and the mean of the two same-seed differences is "
             "at least 1 point and larger in absolute value than both seed-to-seed differences): " + verdict
             + f"; inputs, route recovered on the same windows: vectorised minus per-edge, seed 0: {counted(*D1_PAIRS['s0'])}"
             f"; seed 1: {counted(*D1_PAIRS['s1'])}; seed 1 minus seed 0, per-edge advance: {counted(*D1_PAIRS['floor_per_edge'])}"
             f"; seed 1 minus seed 0, vectorised advance: {counted(*D1_PAIRS['floor_vec'])}")
    # rule 4
    lim = (f"limits: median seconds per window at most {PILOT_MAX_MEDIAN_S:.0f}, peak memory per process at most {PILOT_MAX_RSS_GB:g} GB "
           f"= {PILOT_MAX_RSS_KB:,.2f} kB of 1024 bytes (GNU time Maximum resident set size)")
    if o["pilot"] is None:
        why = ("rule 1 or 2 undecided" if (spacing is None or shrink is None)
               else f"no pilot row is planned for {spacing} m spacing with shrink {'on' if shrink else 'off'}")
        s = f"rule 4 (pilot at R = 5 km; {lim}): undecided ({why})"
    else:
        status = {True: "met", False: "NOT met", None: "undecided"}[o["rule4"]]
        t = ("not available (row missing or without timing)" if o["pilot_median"] is None
             else f"{o['pilot_median']:.1f} s ({'met' if o['time_ok'] else 'NOT met'})")
        if o["pilot_peak_kb"] is not None:
            pk = o["pilot_peak_kb"]
            mem = (f"{pk} kB = {pk * 1024 / 1e9:.2f} GB ({'met' if o['mem_ok'] else 'NOT met'}; largest of {o['pilot_n_records']} "
                   f"GNU time record(s) of this run in {time_log})")
        elif time_log is None:
            mem = "undecided (no --pilot-time-log)"
        elif not time_log_found:
            mem = f"undecided ({time_log} not found)"
        else:
            mem = f"undecided (no GNU time record of this row's runner command in {time_log})"
        s = (f"rule 4 (pilot at R = 5 km, judged on the row with the spacing of rule 1 and the shrink setting of rule 2: {o['pilot'][0]}; {lim}): "
             f"{status}; median {t}; peak memory {mem}")
    L.append(s + "; medians " + ", ".join(f"{k} {'not available' if v is None else f'{v:.1f} s'}" for k, v in medians.items()))
    return L


def project_relpath(p):
    """A path relative to the project directory when it lies inside it (as the frozen file records its source)."""
    a, root = os.path.abspath(p), os.path.abspath(paths.GPS_DIR)
    return os.path.relpath(a, root) if os.path.commonpath([a, root]) == root else a


def write_new_file(path, text):
    """Write a new file in one step: a temporary file in the same directory, then a hard link to the final name, which
    fails when the name exists. The file is never overwritten and never left half written."""
    d = os.path.dirname(os.path.abspath(path))
    os.makedirs(d, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=d, prefix=".tmp_frozen_", suffix=".json")
    try:
        with os.fdopen(fd, "w") as fh:
            fh.write(text)
            fh.flush()
            os.fsync(fh.fileno())
        try:
            os.link(tmp, path)
        except FileExistsError:
            raise SystemExit(f"{path} exists: frozen values are not overwritten") from None
    finally:
        os.unlink(tmp)


def write_frozen(o, complete, run, source, frozen_out, prereg, rule3_deviation=None):
    """The frozen values of the validation selection, written to frozen_out after every guard passed (see the module
    text). o: val_outcomes; complete: {row key: complete} of the validation rows found; source: the selection table these
    values come from. Returns the dict written."""
    if o["spacing"] is None or o["shrink"] is None or o["vec_ok"] is None:
        raise SystemExit("not frozen: a rule is undecided or the vectorised advance check is not met")
    if not o["vec_ok"]:
        if not rule3_deviation:
            raise SystemExit("not frozen: a rule is undecided or the vectorised advance check is not met")
        text = open(prereg).read() if os.path.exists(prereg) else ""
        if not deviation_declared(text, rule3_deviation):
            raise SystemExit(f"not frozen: rule 3 is not met and {prereg} holds no line starting with '**{rule3_deviation}.' after the line "
                             f"'{DEVIATIONS_HEADING}'")
        if o["d1"] == "undecided":
            raise SystemExit(f"not frozen: rule 3 is not met and the rows of the D1 check are missing or incomplete ({', '.join(o['d1_info']['missing'])})")
    bad = [k for k, c_ in complete.items() if not c_]
    if bad:
        raise SystemExit(f"not frozen: incomplete validation rows {bad} (windows never attempted, a partial flush or a missing reference)")
    if o["rule4"] is not True:
        raise SystemExit("not frozen: rule 4 is not met on both limits on the pilot row chosen by rules 1 and 2 "
                         f"({'no such row' if o['pilot'] is None else o['pilot'][0]}: median seconds per window "
                         f"{'undecided' if o['time_ok'] is None else 'met' if o['time_ok'] else 'NOT met'}, peak memory "
                         f"{'undecided' if o['mem_ok'] is None else 'met' if o['mem_ok'] else 'NOT met'})")
    if os.path.exists(frozen_out):
        raise SystemExit(f"{frozen_out} exists: frozen values are not overwritten")
    fz = dict(spacing_m=o["spacing"], saturated=bool(o["saturated"]), shrink=int(bool(o["shrink"])), vec=1, n_max=400000,
              source=source, run=run, written=datetime.datetime.now().astimezone().isoformat(timespec="seconds"),
              rule3_met=bool(o["vec_ok"]), rule3_deviation=None if o["vec_ok"] else rule3_deviation, d1_check=o["d1"],
              pilot_row=o["pilot"][0], pilot_median_s=float(o["pilot_median"]), pilot_peak_rss_kb=int(o["pilot_peak_kb"]))
    write_new_file(frozen_out, json.dumps(fz, indent=1))
    return fz


def val_selection(args):
    """Validation fold only: configurations of run kdd_dev, the pre-registered paired comparisons and the rule outcomes."""
    if args.folds != ["val"]:
        raise SystemExit("--val works on the validation fold only (--folds val)")
    man = pd.read_parquet(args.manifest)
    man = man[man.eligible_main & (man.fold == "val") & (man.win == "w05")]
    listed = pd.read_csv(args.val_cohort)
    map_ok = pd.read_parquet(args.map_episodes, columns=["episode_id", "map_ok"])
    ok = set(man.episode_id) & set(map_ok.episode_id[map_ok.map_ok])
    coh = listed[listed.episode_id.isin(ok)][["episode_id", "driver", "drive"]].reset_index(drop=True)
    pilot_ids = set(listed.head(PILOT_N).episode_id) & ok
    print(f"validation cohort: {len(listed)} listed, {len(coh)} run, pilot {len(pilot_ids)}", flush=True)
    eps = load_references(man[man.episode_id.isin(set(coh.episode_id))])
    W, rows, complete = {}, [], {}
    for key, st in VAL_ROWS:
        pred = read_preds(args.run, VAL_PROTO, st)
        att, partial = read_attempts(args.run, VAL_PROTO, st)
        if pred is None and not att:
            print(f"{st}: no prediction, timing or skipped file (the chain step did not run)", flush=True)
            continue
        by = dict(tuple(pred.groupby("episode_id", sort=False))) if pred is not None else {}
        side = read_side(args.run, VAL_PROTO, st).set_index("episode_id")
        secs = read_secs(args.run, VAL_PROTO, st)
        c = coh[coh.episode_id.isin(pilot_ids)] if key in VAL_PILOT_KEYS else coh
        recs, n_ref_missing = [], 0
        for r in c.itertuples(index=False):
            if r.episode_id not in eps:              # the reference could not be rebuilt: counted, the row is incomplete
                n_ref_missing += 1
                continue
            m = window_metrics(eps[r.episode_id], by.get(r.episode_id))
            sd = side.loc[r.episode_id] if r.episode_id in side.index else None
            recs.append(dict(episode_id=r.episode_id, driver=r.driver, route_ok=float(m["route_ok"]), start_within_100=float(m["start_within_100"]),
                             no_output=bool(m["no_output"]), attempted=bool(r.episode_id in by or r.episode_id in att),
                             secs=secs.get(r.episode_id, np.nan),
                             capped=bool(sd["capped"]) if sd is not None and pd.notna(sd["capped"]) else False,
                             n_init=float(sd["n_init"]) if sd is not None and pd.notna(sd["n_init"]) else np.nan,
                             n_final=float(sd["n_final"]) if sd is not None and pd.notna(sd["n_final"]) else np.nan))
        if not recs:
            print(f"{st}: no window with a reference ({n_ref_missing} without one); row skipped", flush=True)
            continue
        d = W[key] = pd.DataFrame(recs)
        n_na = int((~d.attempted).sum())
        complete[key] = bool(n_na == 0 and n_ref_missing == 0 and not partial)
        row = dict(kind="configuration", key=key, method=st, n=len(d), n_drivers=int(d.driver.nunique()), n_no_output=int(d.no_output.sum()),
                   n_not_attempted=n_na, n_ref_missing=n_ref_missing, partial=bool(partial), complete=complete[key], n_capped=int(d.capped.sum()),
                   median_n_init=float(d.n_init.median()) if d.n_init.notna().any() else np.nan,
                   median_n_final=float(d.n_final.median()) if d.n_final.notna().any() else np.nan)
        for c_ in ("route_ok", "start_within_100"):
            m_, (lo, hi) = stats.mean_ci(d[c_].to_numpy(), d.driver.to_numpy())
            row[c_], row[f"{c_}_lo"], row[f"{c_}_hi"] = m_, lo, hi
        if d.secs.notna().any():
            row["secs_median"], row["secs_p90"], row["secs_max"] = float(d.secs.median()), float(d.secs.quantile(0.9)), float(d.secs.max())
        rows.append(row)
        if not complete[key]:
            print(f"{st}: INCOMPLETE ({n_na} windows never attempted, {n_ref_missing} without a reference, partial flush {bool(partial)})", flush=True)
    diff = {}
    for label, a, b in VAL_PAIRS:
        if a not in W or b not in W:
            continue
        j = W[a].merge(W[b][["episode_id", "route_ok", "start_within_100"]], on="episode_id", suffixes=("", "_b"))
        row = dict(kind="paired difference", key=f"{a} minus {b}", method=label, n=len(j), n_drivers=int(j.driver.nunique()),
                   complete=bool(complete[a] and complete[b]))
        for c_ in ("route_ok", "start_within_100"):
            pr = stats.paired(j[c_].to_numpy(), j[f"{c_}_b"].to_numpy(), j.driver.to_numpy())
            row[c_], row[f"{c_}_lo"], row[f"{c_}_hi"] = pr.get("mean", np.nan), pr.get("mean_lo", np.nan), pr.get("mean_hi", np.nan)
        row.update(route_changes(j["route_ok"].to_numpy(), j["route_ok_b"].to_numpy()))     # windows whose route outcome changes
        diff[(a, b)] = dict(mean=row["route_ok"], lo=row["route_ok_lo"], hi=row["route_ok_hi"], complete=row["complete"], n=row["n"],
                            n_changed=row["n_changed"], n_gained=row["n_gained"], n_lost=row["n_lost"])
        rows.append(row)
    if not rows:
        raise SystemExit(f"no validation rows found in run {args.run}")
    os.makedirs(args.out, exist_ok=True)
    p = os.path.join(args.out, "start_prior_val_selection.csv")
    pd.DataFrame(rows).to_csv(p, index=False)
    print(f"wrote {p} ({len(rows)} rows)", flush=True)

    # ---- the pre-registered rules (section 8 and amendments) and the check of deviation D1; a missing comparison leaves
    # its rule undecided. Rule 4 is judged on the pilot row with the spacing of rule 1 and the shrink setting of rule 2
    records, found = None, False
    if args.pilot_time_log:
        found = os.path.exists(args.pilot_time_log)
        if found:
            with open(args.pilot_time_log) as fh:
                records = parse_gnu_time(fh.read())
    med = {k: (float(W[k].secs.median()) if k in W and W[k].secs.notna().any() else None) for k in sorted(VAL_PILOT_KEYS)}
    o = val_outcomes(diff, med, records, args.run)
    for line in rule_lines(o, diff, med, args.pilot_time_log, found):
        print(line)
    if args.write_frozen:
        if args.rule3_deviation and o["vec_ok"]:
            print(f"rule 3 is met: --rule3-deviation {args.rule3_deviation} is not used", flush=True)
        fz = write_frozen(o, complete, args.run, project_relpath(p), args.frozen_out, args.prereg, args.rule3_deviation)
        print(f"wrote {args.frozen_out}: " + ", ".join(f"{k}={v}" for k, v in fz.items() if k not in ("source", "written")), flush=True)


def tertile(values):
    """Tertile labels (1 = lowest) over the finite values; NaN stays unlabelled."""
    v = np.asarray(values, dtype=float)
    out = np.full(len(v), "", dtype=object)
    ok = np.isfinite(v)
    if ok.sum() >= 3:
        q1, q2 = np.quantile(v[ok], [1 / 3, 2 / 3])
        out[ok] = np.where(v[ok] <= q1, "tertile 1 (low)", np.where(v[ok] <= q2, "tertile 2", "tertile 3 (high)"))
    return out


def summary_table(W, win, fold_sets, n_rm):
    """start_prior_<win>.csv: the registered rows (all windows) exactly as before, then, after every other column, the A10
    sensitivity columns start_on_map_*. None when no row has a window."""
    out_rows = []
    for fname, fl in fold_sets:
        for key, baseline, group, proto, radii in DECODERS:
            base = W[(W.win == win) & (W.decoder == key) & W.fold.isin(fl)]
            d0 = base[base.radius_m == 0]
            dv = W[(W.win == win) & (W.decoder == VEC0.get(key, "")) & W.fold.isin(fl)]
            is_pf = key in VEC0
            for R in radii:
                d = base[base.radius_m == R]
                if d.empty:
                    continue
                row = dict(win=win, fold=fname, decoder=key, method=stem(baseline, group, R), protocol=proto, radius_m=int(R),
                           advance=("per_edge" if R == 0 else "vectorised") if is_pf else "")
                row.update(rate_cols(d, n_rm(win, key, R, fl)))
                row["median_n_init"] = float(d.n_init.median()) if d.n_init.notna().any() else np.nan
                row["median_road_km"] = float(d.road_m.median() / 1000.0) if d.road_m.notna().any() else np.nan
                if R != 0 and len(d0):
                    row.update(paired_cols(d, d0))
                if R != 0 and len(dv):
                    row.update(paired_cols(d, dv, "dvec_"))
                row.update(start_on_map_cols(d, d0 if R != 0 else None, dv if R != 0 else None))
                out_rows.append(row)
            if len(dv):                            # the exact start with the vectorised advance; d_* = minus the per-edge advance
                row = dict(win=win, fold=fname, decoder=VEC0[key], method=f"{baseline}_vec__{group}", protocol=proto, radius_m=0, advance="vectorised")
                row.update(rate_cols(dv, n_rm(win, VEC0[key], 0, fl)))
                if len(d0):
                    row.update(paired_cols(dv, d0))
                row.update(start_on_map_cols(dv, d0, None))
                out_rows.append(row)
    if not out_rows:
        return None
    df = pd.DataFrame(out_rows)
    som = [c for c in df.columns if c.startswith(SOM)]
    return df[[c for c in df.columns if c not in som] + som]


def stratum_row(g, fname, key, R, kind, level):
    """One row of start_prior_strata.csv: shares with driver-clustered intervals on the windows g of a stratum level."""
    row = dict(win="w05", fold=fname, decoder=key, radius_m=int(R), stratum=kind, level=level, n=int(len(g)), n_drivers=int(g.driver.nunique()),
               n_not_attempted=int((~g.attempted.astype(bool)).sum()))
    for c in ("route_ok", "start_within_100", "locked100"):
        m, (lo_, hi_) = stats.mean_ci(g[c].astype(float).to_numpy(), g.driver.to_numpy())
        row[c], row[f"{c}_lo"], row[f"{c}_hi"] = m, lo_, hi_
    return row


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", default="kdd_start")
    ap.add_argument("--manifest", default=os.path.join(paths.MANIFESTS, "episode_manifest_v1.parquet"))
    ap.add_argument("--map-episodes", default=os.path.join(paths.MANIFESTS, "episode_map_v11.parquet"))
    ap.add_argument("--density", default=os.path.join(paths.MANIFESTS, "episode_density_v11.parquet"))
    ap.add_argument("--w05-cohort", default=os.path.join(paths.MANIFESTS, "icde_agent_cohort.csv"))
    ap.add_argument("--w15-cohort", default=os.path.join(paths.MANIFESTS, "cohort_v11_episodes.csv"))
    ap.add_argument("--folds", nargs="+", default=["test", "few_shot_heldout"])
    ap.add_argument("--out", default=os.path.join(paths.REPORTS, "kdd", "tables"))
    ap.add_argument("--frozen", default=os.path.join(paths.REPORTS, "kdd", "start_prior_frozen.json"), help="frozen values: its radii_w05 / radii_w15 lists say which disc rows are expected")
    ap.add_argument("--allow-incomplete", action="store_true", help="write the tables although rows are missing or incomplete (flagged in the columns n_not_attempted, n_ref_missing, partial, complete)")
    ap.add_argument("--gaps-only", action="store_true", help="write start_prior_ref_gaps.csv from the manifests and stop (no drive is loaded, no prediction is read)")
    ap.add_argument("--val", action="store_true", help="validation selection table of run kdd_dev (fold val only)")
    ap.add_argument("--val-cohort", default=os.path.join(paths.MANIFESTS, "icde_agent_val.csv"))
    ap.add_argument("--write-frozen", action="store_true", help="with --val: write the frozen values (--frozen-out) from the pre-registered rules")
    ap.add_argument("--pilot-time-log", default=None, help="with --val: GNU time -v output (file or chain log) of the pilot run rule 4 is judged on; its 'Maximum resident set size' is the peak memory. Without it the memory limit and rule 4 are undecided")
    ap.add_argument("--rule3-deviation", default=None, metavar="ID", help="with --val --write-frozen: accept a rule 3 that is not met when the pre-registration (--prereg) holds a line starting with '**ID.' after the line '## Deviations (append only)' and the rows of the D1 check exist and are complete")
    ap.add_argument("--prereg", default=os.path.join(paths.REPORTS, "kdd", "prereg_E1_start_prior.md"), help="the pre-registration searched for the deviation named by --rule3-deviation")
    ap.add_argument("--frozen-out", default=os.path.join(paths.REPORTS, "kdd", "start_prior_frozen.json"), help="with --val --write-frozen: output path of the frozen values (default: the registered path); an existing file is never overwritten")
    args = ap.parse_args()
    if args.val:
        args.folds = ["val"]
        return val_selection(args)
    if args.write_frozen:
        raise SystemExit("--write-frozen belongs to the validation selection (--val)")
    os.makedirs(args.out, exist_ok=True)
    t_start = time.time()

    cohorts = eval_cohorts(args)
    if not cohorts or not sum(len(c) for c in cohorts.values()):
        raise SystemExit("no cohort windows")
    fold_sets = [(f, [f]) for f in args.folds] + ([("both", list(args.folds))] if len(args.folds) > 1 else [])

    # ---- reference gaps of the cohorts (manifest only)
    p = os.path.join(args.out, "start_prior_ref_gaps.csv")
    gap_table(cohorts, fold_sets).to_csv(p, index=False)
    print(f"wrote {p}", flush=True)
    if args.gaps_only:
        return

    eps = load_references(pd.concat(cohorts.values()))
    dens = pd.read_parquet(args.density, columns=["episode_id", "nodes_per_km2"]) if os.path.exists(args.density) else pd.DataFrame(columns=["episode_id", "nodes_per_km2"])

    # ---- per-window metrics
    rows, ref_missing, problems = [], [], []
    for win, key, baseline, group, proto, R, st in expected_rows(list(cohorts), args.frozen):
        coh = cohorts[win]
        ids = set(coh.episode_id)
        pred = read_preds(args.run, proto, st)
        att, partial = read_attempts(args.run, proto, st)
        by = {}
        if pred is not None:
            pred = pred[pred.episode_id.isin(ids)]
            by = dict(tuple(pred.groupby("episode_id", sort=False)))
        if not by and not (att & ids):                 # neither an output nor a recorded attempt: the chain step did not run
            problems.append(f"{win} {proto} {st}: no prediction, timing or skipped file for this cohort (row missing)")
            continue
        side = read_side(args.run, proto, st).set_index("episode_id")
        n_ref_missing = n_scored = n_no_out = n_not_att = 0
        for r in coh.itertuples(index=False):
            ep = eps.get(r.episode_id)
            if ep is None:                             # the reference could not be rebuilt: counted per row, never dropped in silence
                n_ref_missing += 1
                ref_missing.append(dict(win=win, decoder=key, radius_m=int(R), fold=r.fold))
                continue
            m = window_metrics(ep, by.get(r.episode_id))
            attempted = bool(r.episode_id in by or r.episode_id in att)
            n_scored += 1
            n_no_out += bool(m["no_output"])
            n_not_att += not attempted
            s = side.loc[r.episode_id] if r.episode_id in side.index else None
            m.update(episode_id=r.episode_id, driver=r.driver, fold=r.fold, win=win, decoder=key, radius_m=int(R), protocol=proto, method=st,
                     attempted=attempted, partial=bool(partial), max_gap_s=float(r.max_gap_s),
                     capped=bool(s["capped"]) if s is not None and pd.notna(s["capped"]) else False,
                     road_m=float(s["road_m"]) if s is not None and pd.notna(s["road_m"]) else np.nan,
                     n_init=float(s["n_init"]) if s is not None and pd.notna(s["n_init"]) else np.nan,
                     n_absent_tiles=float(s["n_absent_tiles"]) if s is not None and pd.notna(s["n_absent_tiles"]) else 0.0,
                     start_on_map=bool(r.start_on_map))
            rows.append(m)
        print(f"{win} {proto} {st}: {n_scored} windows, {n_no_out} without output"
              + (f", {n_not_att} of them never attempted" if n_not_att else "") + (", partial flush" if partial else "")
              + (f", {n_ref_missing} without a reference (not scored)" if n_ref_missing else ""), flush=True)
        if n_not_att or n_ref_missing or partial:
            problems.append(f"{win} {proto} {st}: {n_not_att} windows never attempted, {n_ref_missing} without a reference, partial flush {bool(partial)}")
    if problems:
        print("INCOMPLETE rows (not decoder failures):", flush=True)
        for pr in problems:
            print(f"  {pr}", flush=True)
        if not args.allow_incomplete:
            raise SystemExit("the tables were not written: finish the chain steps listed above (they resume), or pass --allow-incomplete to write flagged tables")
    if not rows:
        raise SystemExit(f"no prediction rows found for run {args.run}")
    W = pd.DataFrame(rows)
    RM = pd.DataFrame(ref_missing, columns=["win", "decoder", "radius_m", "fold"])
    cache = os.path.join(paths.SCORES, args.run)
    os.makedirs(cache, exist_ok=True)
    W.to_parquet(os.path.join(cache, "start_prior_windows.parquet"), index=False)

    def n_rm(win, key, R, fl):
        return int(((RM.win == win) & (RM.decoder == key) & (RM.radius_m == R) & RM.fold.isin(fl)).sum())

    # ---- summary tables, one per window class (A10 sensitivity columns after the registered ones)
    for win in cohorts:
        tab = summary_table(W, win, fold_sets, n_rm)
        if tab is not None:
            p = os.path.join(args.out, f"start_prior_{win}.csv")
            tab.to_csv(p, index=False)
            print(f"wrote {p} ({len(tab)} rows)", flush=True)

    # ---- share locked / acquired by time t (A10 sensitivity columns after the registered ones)
    curve = []
    for win in cohorts:
        dur = 300.0 if win == "w05" else 900.0
        grid = np.arange(0.0, dur + 1e-9, CURVE_STEP_S)
        for fname, fl in fold_sets:
            for (key, R), d in W[(W.win == win) & W.fold.isin(fl)].groupby(["decoder", "radius_m"], sort=True):
                drv = d.driver.to_numpy()
                cols = {}
                for name, c in (("lock100", "lock100_s"), ("lock50", "lock50_s"), ("acq100", "acq100_s")):
                    v = d[c].to_numpy(dtype=float)
                    cols[f"share_{name}"] = lockmetrics.share_by_time(v, grid)
                    if name != "lock50":           # intervals for the two curves that are plotted
                        ci = [stats.mean_ci((v <= t).astype(float), drv)[1] for t in grid]
                        cols[f"share_{name}_lo"], cols[f"share_{name}_hi"] = [x[0] for x in ci], [x[1] for x in ci]
                f = pd.DataFrame(dict(win=win, fold=fname, decoder=key, radius_m=int(R), t_s=grid, n=len(d),
                                      complete=bool(d.attempted.all() and not d.partial.any() and n_rm(win, key, R, fl) == 0), **cols))
                curve.append(f.assign(**{f"{SOM}analysis": SOM_LABEL}, **start_on_map_curve(d, grid)))
    if curve:
        p = os.path.join(args.out, "start_prior_lock_curve.csv")
        pd.concat(curve, ignore_index=True).to_csv(p, index=False)
        print(f"wrote {p}", flush=True)

    # ---- strata, five-minute cohort (defined from the reference path and the map, never from a method's error)
    if "w05" in cohorts:
        coh = cohorts["w05"]
        turns = {eid: int(len(turn_times(eps[eid]))) for eid in coh.episode_id if eid in eps}
        S = W[W.win == "w05"].copy()
        S["n_turns"] = S.episode_id.map(turns)
        S["turns"] = ""
        for lo, hi, label in TURN_BINS:
            S.loc[S.n_turns.between(lo, hi), "turns"] = label
        d_of = dict(zip(dens.episode_id, dens.nodes_per_km2))
        coh_d = np.array([d_of.get(e, np.nan) for e in coh.episode_id], dtype=float)
        S["density"] = S.episode_id.map(dict(zip(coh.episode_id, tertile(coh_d))))
        # road length in the disc: a property of (window, radius), recorded by every decoder that ran the window. A window
        # whose decoder failed takes the value another decoder recorded for the same disc, so failures keep their stratum;
        # a window no decoder recorded is shown as its own level
        known = S[S.road_m.notna()].groupby(["episode_id", "radius_m"]).road_m.first()
        S["road_m"] = [known.get((e, r), np.nan) for e, r in zip(S.episode_id, S.radius_m)]
        S["road_km"] = ""
        for (key, R), idx in S.groupby(["decoder", "radius_m"]).groups.items():
            if R != 0:
                lab = tertile(S.loc[idx, "road_m"].to_numpy(dtype=float))
                S.loc[idx, "road_km"] = np.where(lab == "", "not recorded", lab)
        srows = []
        for fname, fl in fold_sets:
            for key, _, _, _, radii in DECODERS:
                for R in radii:
                    d = S[(S.decoder == key) & S.fold.isin(fl) & (S.radius_m == R)]
                    for kind, col in (("turn count", "turns"), ("road density (nodes per km2 around the start)", "density"), ("directed road km in the disc", "road_km")):
                        for level, g in d[d[col] != ""].groupby(col, sort=True):
                            row = stratum_row(g, fname, key, R, kind, level)
                            if col == "road_km":
                                row["road_km_min"], row["road_km_max"] = float(g.road_m.min() / 1000.0), float(g.road_m.max() / 1000.0)
                            srows.append(row)
        # amendment A10 (sensitivity analysis), after every row of section 13: start within 50 m of a mapped drivable edge
        S["start_on_map_level"] = np.where(S.start_on_map.astype(bool), f"within {START_ON_MAP_M:.0f} m (start_on_map)", f"beyond {START_ON_MAP_M:.0f} m")
        for fname, fl in fold_sets:
            for key, _, _, _, radii in DECODERS:
                for R in radii:
                    d = S[(S.decoder == key) & S.fold.isin(fl) & (S.radius_m == R)]
                    for level, g in d.groupby("start_on_map_level", sort=True):
                        srows.append(stratum_row(g, fname, key, R, "start within 50 m of a mapped drivable edge (A10, sensitivity analysis)", level))
        if srows:
            p = os.path.join(args.out, "start_prior_strata.csv")
            pd.DataFrame(srows).to_csv(p, index=False)
            print(f"wrote {p} ({len(srows)} rows)", flush=True)
    print(f"done in {(time.time() - t_start) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
