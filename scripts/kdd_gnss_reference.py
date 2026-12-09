#!/usr/bin/env python3
"""The GNSS reference per receiver: the time compensation (delay) applied to it, and the horizontal accuracy that the
receivers report. Aggregates only; no fix, position, time or drive identifier is written.

Delay (no new estimate). manifests/time_alignment.json holds one compensation per stratum (fix source of the drive plus
rate class: "hires" at 8 Hz or more), frozen in configs/benchmark_v1.yaml; scripts/m0_sign_units.py estimated it on
training drives (best shift of GNSS speed against CAN speed per drive, at most 120 sampled drives per stratum; the
value is the median over the stratum's drives) and kept the per-drive shifts in reports/m0_time_alignment_drives.csv.
This script checks that the median per stratum gives the value of the JSON file and of the frozen config, and counts
the training drives behind each value and the benchmark drives and held-out drives it is applied to (delta_s of the
episode manifest, one value per drive).

Accuracy. Column h_acc_m of the reference files (the horizontal accuracy the receiver reports, metres), read where the
benchmark reads the reference (cantraj.io.load_gps: rows with fix_ok = 1, time shifted by the drive's delta, stable
sort) and reduced to the view the benchmark scores against (cantraj.episodes.view_1hz: one fix per second). Only the
columns time_s, source, h_acc_m and fix_ok are read; no location column. Populations:
  ref_bench   every 1 Hz reference fix of the benchmark drives (drives with at least one eligible episode)
  ref_w05     the 1 Hz fixes inside the eligible five-minute windows of the two held-out groups that start on the
              road map (the windows of the map rows of the main board), each window (t0, t_end] as in DriveData.episodes
  anchor_w05  the start fixes of those windows (anchor_h_acc_m of the episode manifest)
Receiver of a drive (as scripts/kdd_dataset_stats.py): "modem" when its source is qcomdiag, "ublox" when the source
contains ublox. Every statistic is also given per fix source within the receiver (column source; "all" pools them).
A fix whose h_acc_m is missing, infinite or not above zero has no usable accuracy: it counts in n_fixes and not in
n_valid, and the quantiles are taken over the usable values only.

Output: reports/kdd/tables/gnss_reference.csv, long format: block, population, receiver, source, key, value.
  block delay:    keys delta_s, delta_s_json, delta_s_config, n_train_drives, n_bench_drives, n_heldout_drives
  block accuracy: keys n_fixes, n_valid, share_valid, n_distinct_valid, n_missing (no value), n_zero, q10, q25, median, q75, q90 (metres)

    python scripts/kdd_gnss_reference.py [--out PATH] [--limit N]     (--limit: first N drives only, for a smoke test)
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import pandas as pd
import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "src"))
from cantraj import paths  # noqa: E402
from cantraj.episodes import view_1hz  # noqa: E402  (the 1 Hz view of the benchmark; read only)

OUT = os.path.join(paths.REPORTS, "kdd", "tables", "gnss_reference.csv")
GROUPS = ("test", "few_shot_heldout")
QUANTILES = (("q10", 0.10), ("q25", 0.25), ("median", 0.50), ("q75", 0.75), ("q90", 0.90))
READ_COLS = ["time_s", "source", "h_acc_m", "fix_ok"]      # never a location column


def receiver(source):
    s = str(source)
    return "modem" if s == "qcomdiag" else "ublox" if "ublox" in s else "other"


def stratum_of(source, rate_hz, hires_min):
    return f"{source}_{'hires' if (rate_hz or 0) >= hires_min else 'lowrate'}"


def load_tables():
    man = pd.read_parquet(os.path.join(paths.MANIFESTS, "episode_manifest_v1.parquet"),
                          columns=["episode_id", "driver", "drive", "win", "fold", "eligible_main", "set", "t0_s", "t_end_s", "delta_s", "anchor_h_acc_m"])
    man = man[man.eligible_main & (man["set"] == "main")]
    sd = pd.read_csv(os.path.join(paths.MANIFESTS, "split_drives.csv"), usecols=["set", "driver", "drive", "gps_source", "gps_rate_hz"])
    sd = sd[sd["set"] == "main"].drop(columns="set")
    drives = man.groupby(["driver", "drive"], sort=True).agg(fold=("fold", "first"), delta_s=("delta_s", "first"), n_delta=("delta_s", "nunique")).reset_index()
    assert (drives.n_delta == 1).all(), "a drive has more than one delta_s in the episode manifest"
    drives = drives.merge(sd, on=["driver", "drive"], how="left", validate="one_to_one")
    assert drives.gps_source.notna().all(), "a benchmark drive is not in split_drives.csv"
    drives["receiver"] = drives.gps_source.map(receiver)
    me = pd.read_parquet(os.path.join(paths.MANIFESTS, "episode_map_v11.parquet"), columns=["episode_id", "map_ok"])
    w = man[(man.win == "w05") & man.fold.isin(GROUPS)].merge(me, on="episode_id", how="left")
    w = w[w.map_ok.fillna(False).astype(bool)]
    return drives, w


def delay_rows(drives):
    cfg_win = yaml.safe_load(open(os.path.join(paths.GPS_DIR, "configs", "windows.yaml")))
    hires_min = float(cfg_win["reference"]["hires_min_rate_hz"])
    js = json.load(open(os.path.join(paths.MANIFESTS, "time_alignment.json")))["delta_s"]
    cfg = yaml.safe_load(open(os.path.join(paths.GPS_DIR, "configs", "benchmark_v1.yaml")))["time_compensation"]
    lag = pd.read_csv(os.path.join(paths.REPORTS, "m0_time_alignment_drives.csv"), usecols=["source", "hires", "lag_s"])
    lag["stratum"] = lag.source + np.where(lag.hires, "_hires", "_lowrate")
    est = lag.groupby("stratum").lag_s.agg(lambda s: float(-s.median()))
    n_train = lag.groupby("stratum").size()
    drives = drives.assign(stratum=[stratum_of(s, r, hires_min) for s, r in zip(drives.gps_source, drives.gps_rate_hz)])
    assert set(js) == set(cfg) == set(est.index), f"strata differ: json {sorted(js)}, config {sorted(cfg)}, per-drive table {sorted(est.index)}"
    rows = []
    for st in sorted(js):
        assert abs(est[st] - js[st]) < 1e-9 and abs(float(cfg[st]) - js[st]) < 1e-9, f"{st}: median {est[st]}, json {js[st]}, config {cfg[st]}"
        d = drives[drives.stratum == st]
        assert (np.abs(d.delta_s - js[st]) < 1e-9).all(), f"{st}: a drive of the stratum carries another delta_s in the episode manifest"
        rec = receiver(st.rsplit("_", 1)[0])
        for key, v in (("delta_s", est[st]), ("delta_s_json", js[st]), ("delta_s_config", float(cfg[st])), ("n_train_drives", int(n_train[st])),
                       ("n_bench_drives", int(len(d))), ("n_heldout_drives", int(d.fold.isin(GROUPS).sum()))):
            rows.append(dict(block="delay", population="strata", receiver=rec, source=st, key=key, value=v))
    left = drives[~drives.stratum.isin(list(js))]
    assert left.empty, f"{len(left)} benchmark drives fall in no stratum of the compensation table"
    return rows


def accuracy_stats(values):
    v = np.asarray(values, dtype=float)
    ok = np.isfinite(v) & (v > 0)
    out = dict(n_fixes=int(len(v)), n_valid=int(ok.sum()), share_valid=float(ok.mean()) if len(v) else np.nan, n_distinct_valid=int(len(np.unique(v[ok]))),
               n_missing=int(np.isnan(v).sum()), n_zero=int((v == 0).sum()))
    for name, q in QUANTILES:
        out[name] = float(np.quantile(v[ok], q)) if ok.any() else np.nan
    return out


def scan(drives, w, limit=None):
    """One pass over the reference files of the benchmark drives; returns {(population, receiver, source): [arrays]}."""
    tol = None                                                   # view_1hz reads the frozen tolerance itself
    acc = {}
    win = {k: g[["t0_s", "t_end_s"]].to_numpy(dtype=float) for k, g in w.groupby(["driver", "drive"])}
    todo = drives if limit is None else drives.head(limit)
    t_start = time.time()
    for i, r in enumerate(todo.itertuples(index=False), 1):
        df = pd.read_csv(paths.gps_path(r.driver, r.drive), usecols=READ_COLS)
        df = df[df["fix_ok"] == 1].copy()
        df = df.rename(columns={"time_s": "time_s_raw"})
        df["time_s"] = df["time_s_raw"].to_numpy(dtype=float) - float(r.delta_s or 0.0)
        df = df.sort_values("time_s", kind="stable").reset_index(drop=True)       # as cantraj.io.load_gps
        v1 = view_1hz(df, tol)
        t, src, h = v1.time_s.to_numpy(dtype=float), v1.source.astype(str).to_numpy(), v1.h_acc_m.to_numpy(dtype=float)
        inw = np.zeros(len(t), dtype=bool)
        for t0, t1 in win.get((r.driver, r.drive), np.empty((0, 2))):
            inw |= (t > t0) & (t <= t1)
        for pop, mask in (("ref_bench", np.ones(len(t), dtype=bool)), ("ref_w05", inw)):
            for s in np.unique(src[mask]):
                acc.setdefault((pop, r.receiver, s), []).append(h[mask & (src == s)].astype(np.float32))
        if i % 250 == 0:
            print(f"  {i} of {len(todo)} drives read, {time.time() - t_start:.0f} s", flush=True)
    return acc


def accuracy_rows(drives, w, acc):
    rows = []

    def emit(pop, rec, source, values):
        for key, v in accuracy_stats(values).items():
            rows.append(dict(block="accuracy", population=pop, receiver=rec, source=source, key=key, value=v))

    for pop in ("ref_bench", "ref_w05"):
        for rec in sorted({k[1] for k in acc if k[0] == pop}):
            parts = {k[2]: np.concatenate(v) for k, v in acc.items() if k[0] == pop and k[1] == rec}
            emit(pop, rec, "all", np.concatenate(list(parts.values())))
            for s in sorted(parts):
                emit(pop, rec, s, parts[s])
    a = w.merge(drives[["driver", "drive", "receiver"]], on=["driver", "drive"], how="left")
    for rec, g in a.groupby("receiver"):
        emit("anchor_w05", rec, "all", g.anchor_h_acc_m.to_numpy(dtype=float))
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--limit", type=int, help="read the first N drives only (smoke test; the output is then not the statistic)")
    args = ap.parse_args()
    drives, w = load_tables()
    rows = delay_rows(drives)
    print(f"delay: {len(rows)} values; benchmark drives {len(drives)}; held-out map-ready five-minute windows {len(w)}")
    acc = scan(drives, w, args.limit)
    rows += accuracy_rows(drives, w, acc)
    t = pd.DataFrame(rows)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    t.to_csv(args.out, index=False, float_format="%.10g")
    pd.set_option("display.width", 200)
    piv = t[t.block == "accuracy"].pivot_table(index=["population", "receiver", "source"], columns="key", values="value", aggfunc="first")
    print(t[t.block == "delay"].pivot_table(index=["receiver", "source"], columns="key", values="value", aggfunc="first").to_string())
    print(piv[["n_fixes", "n_valid", "share_valid", "n_distinct_valid", "n_missing", "n_zero", "q10", "q25", "median", "q75", "q90"]].round(3).to_string())
    print(f"written {os.path.relpath(args.out, paths.GPS_DIR)}" + (" (SMOKE TEST, --limit)" if args.limit else ""))


if __name__ == "__main__":
    main()
