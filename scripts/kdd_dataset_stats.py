#!/usr/bin/env python3
"""Dataset statistics for the KDD version, computed from the manifests only.

Two populations, defined exactly as scripts/icde_macros.py defines them:
  release    drives of the paired corpus: GPS manifest rows with status "ok" in the set "main"
  benchmark  drives with at least one eligible episode (episode_manifest_v1, eligible_main)
The script re-derives the dataset macros of the paper's macros_numbers.tex from its own drive tables and stops if one
of them differs, so every new statistic sits on the same populations as the numbers already in the text.

Rules built in: the Controlled supplement is dropped from every table before any count; no location column is read
(the GPS manifest is opened with an explicit column list, no GPS reference file is opened); no output has a row per
driver or per drive, only counts, shares, quantiles and binned distributions; an identifier gate re-reads every output.
No output describes a single driver or a handful of drivers either:
  drives per driver  no maximum; quantiles stop at the 95th percentile and at least MIN_DRIVERS_BEYOND_QUANTILE drivers
                     lie at or beyond the outermost ones; a non-empty bin holds at least MIN_DRIVERS_PER_BIN drivers; the
                     two pooled groups of large drivers (the ten largest, the open top bin) differ by at least that
                     many drivers, so no subtraction of two rows gives the drives of one driver
  brands             a brand is named only if it has at least MIN_DRIVERS_PER_BRAND drivers and no single driver holds
                     more than MAX_DRIVER_SHARE_PER_BRAND of its drives; the N_TOP_BRANDS largest of these (by drives) are
                     named, every other brand is pooled as "other" (this can pool a brand with more drives than a named
                     one: brand.n_larger_pooled counts them)

Definitions
  drive duration   length of the trimmed GNSS track (trim_hi_s - trim_lo_s of the GPS manifest), minutes
  path length      path length of the same track (path_len_km of split_drives), km
  whole-drive episode duration / length (benchmark only): dur_s and path_len_m of the "full" episode; their sums are
                   the paper's hours and km (a drive without an eligible whole-drive episode has none)
  platform, brand  drive_platform.csv; brand = first token of the platform; a missing or "mock" platform is unconfirmed.
                   platform_unconfirmed.n_drives counts every such release drive; the paper's existing count of
                   unconfirmed drives (NPlatformUnconfirmedDrives) is the part of them that has an episode of the
                   admission class platform_unconfirmed (platform_unconfirmed.n_drives_with_episode)
  receiver         gps_source: "qcomdiag" = modem receiver, a source containing "ublox" = u-blox receiver
  log rate         native_manifest: every segment read from the full log = 100 Hz, every segment read from the
                   compressed log = 10 Hz, both kinds in one drive = mixed
  signal valid     status "valid" in availability_wide.csv (speed, steering angle, continuous accelerator pedal = gas,
                   pedal pressed flags = gas_pressed and brake_pressed both valid, CAN yaw rate). The other statuses are
                   reported next to it: "undetermined" (signal expected but silent, little activity, or a decoder the
                   check does not know) and "unsupported" (the brand decoder never assigns the field). A drive that is
                   not valid is therefore not shown to lack the signal.
  inertial sensor  imu_rate_hz of at least 50 in native_manifest. This is the rate condition alone, not the benchmark
                   group G8 (G8 also requires G7), so it is not the size of the G8 subset.

Outputs in reports/kdd/tables: dataset_stats.csv (key, value, unit, population, note) and dataset_dist_<name>.csv for
drives_per_driver, drive_minutes, drive_km, brand, signal, fold, log_rate, receiver. Shares are fractions of 1.
The script also re-derives 22 dataset macros of macros_numbers.tex (the 16 named in the work package and 6 more that
coincide with a row) and stops if one differs; kdd_macros.py turns exactly these rows into aliases."""
import glob
import os
import re
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cantraj import paths  # noqa: E402
from icde_macros import n, pct  # noqa: E402  (number formats of the existing macros; icde_macros.main is never called)

OUT_DIR = os.path.join(paths.REPORTS, "kdd", "tables")
K = ["driver", "drive"]
CONTROLLED = {f"driver_{i}" for i in range(461, 475)}
POPULATIONS = ("release", "benchmark")
FOLDS = ("train", "val", "test", "few_shot_heldout", "unassigned")
N_TOP_BRANDS = 8
MIN_DRIVERS_PER_BIN = 5                                    # a non-empty drives-per-driver bin never describes fewer drivers
N_LARGEST_DRIVERS = 10                                     # size of the pooled group "the drivers with the most drives"
MIN_DRIVERS_BEYOND_QUANTILE = 10                           # drivers at or beyond the outermost quantiles of drives per driver
MIN_DRIVERS_PER_BRAND = 10                                 # a brand with fewer drivers is never named ...
MAX_DRIVER_SHARE_PER_BRAND = 0.5                           # ... nor one in which a single driver holds more than this share of the drives
QUANTILES = ((0.05, "q05"), (0.10, "q10"), (0.25, "q25"), (0.50, "median"), (0.75, "q75"), (0.90, "q90"), (0.95, "q95"), (0.99, "q99"))
QUANTILES_PER_DRIVER = tuple(q for q in QUANTILES if q[0] <= 0.95)   # over drivers: no 99th percentile, no maximum
# bins [lo, hi): drives per driver (integers, hi exclusive), minutes, km; None = open end
# drives per driver: 1, 2, 3 to 4, 5 to 8, 9 to 16, 17 to 32, 33 or more (each bin ends at twice the end of the one before)
BINS_DRIVES_PER_DRIVER = ((1, 2), (2, 3), (3, 5), (5, 9), (9, 17), (17, 33), (33, None))
BINS_MINUTES = tuple((lo, lo + 5) for lo in range(0, 60, 5)) + ((60, 90), (90, 120), (120, None))
BINS_KM = ((0, 1), (1, 2), (2, 5), (5, 10), (10, 20), (20, 50), (50, 100), (100, 200), (200, None))
STATUSES = ("valid", "undetermined", "unsupported")       # availability_wide.csv (scripts/m0_availability.py)
STATUS_NOTE = {"undetermined": "status undetermined: signal expected but silent, little activity, or a decoder the check does not know; not evidence that the signal is missing",
               "unsupported": "status unsupported: the brand decoder never assigns the field"}
IMU_NOTE = "rate condition alone (imu_rate_hz of at least 50); not the group G8, which also requires G7"
# key, label, status columns of availability_wide.csv that must all be "valid" (None: the inertial sensor, a rate rule)
SIGNALS = (
    ("speed", "speed", ("speed",)),
    ("steer_angle", "steering angle", ("steer_angle",)),
    ("pedal_flags", "pedal pressed flags (accelerator and brake)", ("gas_pressed", "brake_pressed")),
    ("gas_pressed", "accelerator pressed flag", ("gas_pressed",)),
    ("brake_pressed", "brake pressed flag", ("brake_pressed",)),
    ("accel_pedal", "accelerator pedal position (continuous)", ("gas",)),
    ("yaw_rate_can", "CAN yaw rate", ("yaw_rate_can",)),
    ("imu_50hz", "inertial sensor at 50 Hz or more", None),
)
STATUS_COLUMNS = tuple(sorted({c for _, _, cols in SIGNALS if cols for c in cols}))
# existing macro -> (population, key in dataset_stats.csv); all are counts formatted with n()
# REPRODUCED: the macros named in the work package. ALSO_EQUAL: further macros of macros_numbers.tex that are the same
# quantity as a row. Both lists are asserted, and kdd_macros.py writes an alias instead of a second value for each.
REPRODUCED = (
    ("NReleaseDrives", "release", "n_drives"), ("NReleaseDrivers", "release", "n_drivers"), ("NReleaseHours", "release", "hours_track"),
    ("NDrives", "benchmark", "n_drives"), ("NDrivers", "benchmark", "n_drivers"),
    ("NHours", "benchmark", "hours_whole_drive_episodes"), ("NKm", "benchmark", "km_whole_drive_episodes"),
    ("NPlatforms", "benchmark", "n_platforms"), ("NBrands", "benchmark", "n_brands"),
    ("NTestDrivers", "benchmark", "fold.test.n_drivers"), ("NTestDrives", "benchmark", "fold.test.n_drives"),
    ("NFewShotDrivers", "benchmark", "fold.few_shot_heldout.n_drivers"), ("NFewShotDrives", "benchmark", "fold.few_shot_heldout.n_drives"),
    ("NDrivesQcom", "benchmark", "receiver.n.modem"), ("NDrivesUblox", "benchmark", "receiver.n.ublox"),
    ("NPedalTestDrives", "benchmark", "fold.test.n_drives_accel_pedal_valid"),
)
ALSO_EQUAL = (
    ("NValDrivers", "benchmark", "fold.val.n_drivers"), ("NValDrives", "benchmark", "fold.val.n_drives"),
    ("NUnassignedDrivers", "benchmark", "fold.unassigned.n_drivers"), ("NUnassignedDrives", "benchmark", "fold.unassigned.n_drives"),
    ("NPedalFewShotDrives", "benchmark", "fold.few_shot_heldout.n_drives_accel_pedal_valid"),
    ("NPlatformUnconfirmedDrives", "release", "platform_unconfirmed.n_drives_with_episode"),
)
FORBIDDEN = re.compile(r"driver_\d|drive_\d|\b[0-9a-f]{16}\b|[0-9a-f]{8}--[0-9a-f]{10}|\d{4}-\d{2}-\d{2}--|\blat|\blon|dongle|route|/(?:home|data)/", re.I)


def share(v):
    """Share of 1 as a percentage without decimals (pct of icde_macros.py); decimals are added where rounding would
    print 0 or 100 for a share that is neither. Used by the macro file and by the figure labels alike."""
    v = float(v)
    for d in (0, 1, 2):
        s = pct(v, d)
        if not ((float(s) == 100 and v < 1) or (float(s) == 0 and v > 0)):
            break
    return s


def reference_macros_path():
    """The owner's macros_numbers.tex: CANTRAJ_MACROS_REF, else the single paper/*/macros_numbers.tex, else paper_icde/."""
    if os.environ.get("CANTRAJ_MACROS_REF"):
        return os.environ["CANTRAJ_MACROS_REF"]
    hits = sorted(glob.glob(os.path.join(paths.GPS_DIR, "paper", "*", "macros_numbers.tex")))
    if len(hits) == 1:
        return hits[0]
    return os.path.join(paths.GPS_DIR, "paper_icde", "macros_numbers.tex")


def read_macros(path):
    """name -> body of every \\newcommand line of a macro file."""
    out = {}
    with open(path) as f:
        for line in f:
            m = re.match(r"\\newcommand\{\\([A-Za-z]+)\}\{(.*)\}\s*(%.*)?$", line.rstrip("\n"))
            if m:
                out[m.group(1)] = m.group(2)
    return out


def _main_only(df):
    """Drop the Controlled supplement (by set where the table has one, and by driver in any case)."""
    if "set" in df.columns:
        df = df[df["set"] == "main"]
    return df[~df.driver.isin(CONTROLLED)]


def load():
    """Drive tables of the two populations, one row per drive (in memory only)."""
    man = pd.read_parquet(os.path.join(paths.MANIFESTS, "episode_manifest_v1.parquet"),
                          columns=K + ["win", "dur_s", "path_len_m", "eligible_main", "fold", "platform", "gps_source", "set", "admission"])
    e = _main_only(man[man.eligible_main])
    assert len(e) == int(man.eligible_main.sum()), "an eligible episode belongs to the Controlled supplement"
    # drives with an episode of the admission class platform_unconfirmed (the population of NPlatformUnconfirmedDrives)
    pu = _main_only(man[man.admission == "platform_unconfirmed"])[K].drop_duplicates().assign(pu_episode=True)
    bench = e.drop_duplicates(K)[K + ["fold", "platform", "gps_source"]].rename(
        columns={"fold": "fold_em", "platform": "platform_em", "gps_source": "gps_source_em"})
    full = e[e.win == "full"]
    assert not full.duplicated(K).any()
    bench = bench.merge(full[K].assign(full_minutes=full.dur_s / 60.0, full_km=full.path_len_m / 1000.0), on=K, how="left", validate="one_to_one")

    gm = pd.read_csv(paths.GPS_MANIFEST, usecols=["set", "driver", "drive", "status", "trim_lo_s", "trim_hi_s"])   # no location columns
    rel = _main_only(gm[gm.status == "ok"])
    rel = rel[K].assign(minutes=(rel.trim_hi_s - rel.trim_lo_s).clip(lower=0) / 60.0)
    assert not rel.duplicated(K).any()

    split = _main_only(pd.read_csv(os.path.join(paths.MANIFESTS, "split_drives.csv"), usecols=["set"] + K + ["fold", "gps_source", "path_len_km"]))
    plat = pd.read_csv(os.path.join(paths.MANIFESTS, "drive_platform.csv"), usecols=K + ["platform"])
    avail = pd.read_csv(os.path.join(paths.MANIFESTS, "availability_wide.csv"),
                        usecols=K + ["speed", "steer_angle", "gas", "gas_pressed", "brake_pressed", "yaw_rate_can"])
    nat = _main_only(pd.read_csv(os.path.join(paths.MANIFESTS, "native_manifest.csv"),
                                 usecols=["set"] + K + ["status", "n_seg_rlog", "n_seg_qlog", "cs_dt_med_s", "imu_rate_hz"]))
    nat = nat.rename(columns={"status": "native_status"}).drop(columns="set")

    def table(keys):
        d = keys.merge(split.drop(columns="set"), on=K, how="left", validate="one_to_one")
        d = d.merge(plat, on=K, how="left", validate="one_to_one").merge(avail, on=K, how="left", validate="one_to_one")
        d = d.merge(nat, on=K, how="left", validate="one_to_one").merge(pu, on=K, how="left", validate="one_to_one")
        d["pu_episode"] = d.pu_episode.eq(True)
        for c in STATUS_COLUMNS:
            assert set(d[c]) <= set(STATUSES), f"unknown availability status in {c}"
        for c in ("fold", "gps_source", "path_len_km", "speed", "native_status"):
            assert d[c].notna().all(), f"drives without {c}"
        assert (d.native_status == "ok").all() and ((d.n_seg_rlog + d.n_seg_qlog) > 0).all()
        assert not d.driver.isin(CONTROLLED).any() and set(d.fold) <= set(FOLDS)
        unconfirmed = d.platform.isna() | d.platform.astype(str).str.lower().eq("mock")      # rule of build_episodes.py
        d["platform"] = d.platform.where(~unconfirmed)
        d["brand"] = d.platform.str.split("_").str[0]
        d["receiver"] = np.where(d.gps_source == "qcomdiag", "modem", np.where(d.gps_source.astype(str).str.contains("ublox"), "ublox", "other"))
        d["log_rate"] = np.where(d.n_seg_qlog == 0, "100hz", np.where(d.n_seg_rlog == 0, "10hz", "mixed"))
        assert (d.cs_dt_med_s[d.log_rate == "100hz"].round(2) == 0.01).all() and (d.cs_dt_med_s[d.log_rate == "10hz"].round(2) == 0.10).all()
        for key, _, cols in SIGNALS:
            valid = (d[list(cols)] == "valid").all(axis=1) if cols else d.imu_rate_hz.fillna(0) >= 50
            d["sig_" + key] = valid.to_numpy(dtype=bool)
        assert not (d.pu_episode & d.platform.notna()).any(), "a drive with a confirmed platform has an episode of the class platform_unconfirmed"
        return d

    rel = table(rel)
    assert int(rel.pu_episode.sum()) == len(pu), "a drive of the admission class platform_unconfirmed is not in the release"
    bench = table(bench.merge(rel[K + ["minutes"]], on=K, how="left", validate="one_to_one"))
    assert bench.minutes.notna().all(), "a benchmark drive is not in the release"
    assert (bench.fold == bench.fold_em).all() and (bench.gps_source == bench.gps_source_em).all()
    assert bench.platform.notna().all() and (bench.platform == bench.platform_em).all()
    return {"release": rel, "benchmark": bench}


def bin_label(lo, hi, integer=False):
    if hi is None:
        return f"{lo} or more"
    if integer:
        return str(lo) if hi - lo == 1 else f"{lo} to {hi - 1}"
    return f"{lo} to {hi}"


def binned(values, bins, integer=False):
    """Counts of values in [lo, hi) bins (lo, hi are the edges, hi empty for an open end); every value must fall in one bin."""
    v = np.asarray(values, dtype=float)
    rows = []
    for lo, hi in bins:
        inside = (v >= lo) & ((v < hi) if hi is not None else True)
        rows.append(dict(bin=bin_label(lo, hi, integer), lo=lo, hi=hi if hi is not None else np.nan, n=int(inside.sum())))
    out = pd.DataFrame(rows)
    assert out.n.sum() == len(v), "a value falls outside the bins"
    return out


class Stats:
    def __init__(self):
        self.rows = []

    def add(self, pop, key, value, unit, note=""):
        self.rows.append(dict(key=key, value=value, unit=unit, population=pop, note=note))

    def quantiles(self, pop, key, s, unit, note, quantiles=QUANTILES):
        """n, mean and quantiles; never a minimum or a maximum (those are single rows of the data)."""
        s = pd.Series(s).dropna()
        self.add(pop, f"{key}.n", len(s), "count", note)
        self.add(pop, f"{key}.mean", float(s.mean()), unit, note)
        for q, tag in quantiles:
            self.add(pop, f"{key}.{tag}", float(s.quantile(q)), unit, note)

    def frame(self):
        return pd.DataFrame(self.rows, columns=["key", "value", "unit", "population", "note"])


def compute(tables):
    st, dist = Stats(), {k: [] for k in ("drives_per_driver", "drive_minutes", "drive_km", "brand", "signal", "fold", "log_rate", "receiver")}
    for pop in POPULATIONS:
        d = tables[pop]
        nd = len(d)
        st.add(pop, "n_drives", nd, "drives")
        st.add(pop, "n_drivers", d.driver.nunique(), "drivers")
        st.add(pop, "hours_track", float(d.minutes.sum() / 60.0), "h", "trimmed GNSS track")
        st.add(pop, "km_track", float(d.path_len_km.sum()), "km", "path length of the trimmed GNSS track")
        if pop == "benchmark":
            st.add(pop, "n_drives_whole_drive_episode", int(d.full_minutes.notna().sum()), "drives", "drives with an eligible whole-drive episode")
            st.add(pop, "hours_whole_drive_episodes", float(d.full_minutes.sum() / 60.0), "h", "sum over whole-drive episodes")
            st.add(pop, "km_whole_drive_episodes", float(d.full_km.sum()), "km", "sum over whole-drive episodes")
        st.add(pop, "n_platforms", d.platform.nunique(), "platforms", "confirmed platforms")
        st.add(pop, "n_brands", d.brand.nunique(), "brands", "brands of confirmed platforms")
        unc = d.platform.isna()
        if pop == "release":
            st.add(pop, "platform_unconfirmed.n_drives", int(unc.sum()), "drives",
                   "every release drive whose platform is missing or mock, with or without an episode; not the count NPlatformUnconfirmedDrives of the paper")
            st.add(pop, "platform_unconfirmed.share_drives", float(unc.mean()), "share of drives", "as platform_unconfirmed.n_drives")
            st.add(pop, "platform_unconfirmed.n_drives_with_episode", int((unc & d.pu_episode).sum()), "drives",
                   "of these, drives with an episode of the admission class platform_unconfirmed")
            st.add(pop, "platform_unconfirmed.n_drives_without_episode", int((unc & ~d.pu_episode).sum()), "drives",
                   "of these, drives without such an episode (no admissible start, or no window of that class)")
        else:
            assert not unc.any(), "a benchmark drive has no confirmed platform"

        # drives per driver: quantiles and bins, never a row per driver
        per = d.groupby("driver").size()
        note = "drives per driver"
        st.quantiles(pop, "drives_per_driver", per, "drives", note, quantiles=QUANTILES_PER_DRIVER)
        q_lo, q_hi = per.quantile(QUANTILES_PER_DRIVER[0][0]), per.quantile(QUANTILES_PER_DRIVER[-1][0])
        assert min((per <= q_lo).sum(), (per >= q_hi).sum()) >= MIN_DRIVERS_BEYOND_QUANTILE, "an outer quantile of drives per driver rests on too few drivers"
        st.add(pop, "drives_per_driver.share_drivers_one_drive", float((per == 1).mean()), "share of drivers", note)
        st.add(pop, "drives_per_driver.share_drives_top10_drivers", float(per.nlargest(N_LARGEST_DRIVERS).sum() / nd), "share of drives",
               f"the {N_LARGEST_DRIVERS} drivers with the most drives, pooled")
        b = binned(per, BINS_DRIVES_PER_DRIVER, integer=True).rename(columns={"n": "n_drivers"})
        b["share_drivers"] = b.n_drivers / len(per)
        b["n_drives"] = [int(per[(per >= lo) & ((per < hi) if hi is not None else True)].sum()) for lo, hi in BINS_DRIVES_PER_DRIVER]
        b["share_drives"] = b.n_drives / nd
        assert (b.n_drivers[b.n_drivers > 0] >= MIN_DRIVERS_PER_BIN).all(), "a drives-per-driver bin holds too few drivers"
        dist["drives_per_driver"].append(b.assign(population=pop))
        last = b.iloc[-1]                                     # the open top bin: the pooled drivers with the most drives
        note = f"drivers with {last.bin} drives, pooled (the open top bin)"
        st.add(pop, "drives_per_driver.top_bin.from", int(last.lo), "drives", "lower edge of the open top bin")
        st.add(pop, "drives_per_driver.top_bin.n_drivers", int(last.n_drivers), "drivers", note)
        st.add(pop, "drives_per_driver.top_bin.share_drivers", float(last.share_drivers), "share of drivers", note)
        st.add(pop, "drives_per_driver.top_bin.share_drives", float(last.share_drives), "share of drives", note)
        # two pooled groups of the drivers with the most drives are reported (the ten largest, the open top bin); a third one
        # that differs from either by a few drivers would give those drivers' drives by subtraction, so there is none
        assert int(last.n_drivers) - N_LARGEST_DRIVERS >= MIN_DRIVERS_PER_BIN, "the open top bin and the ten largest drivers differ by too few drivers"

        # duration and path length
        measures = [("drive", d.minutes, d.path_len_km)] + ([("whole_drive_episode", d.full_minutes, d.full_km)] if pop == "benchmark" else [])
        for measure, minutes, km in measures:
            pre = "drive" if measure == "drive" else "whole_drive_episode"
            note = "trimmed GNSS track" if measure == "drive" else "whole-drive episodes"
            st.quantiles(pop, f"{pre}_minutes", minutes, "min", note)
            st.quantiles(pop, f"{pre}_km", km, "km", note)
            m = minutes.dropna()
            st.add(pop, f"{pre}_minutes.share_under_5", float((m < 5).mean()), "share of drives", note)
            st.add(pop, f"{pre}_minutes.share_over_60", float((m >= 60).mean()), "share of drives", note + ", 60 min or more")
            for name, vals, bins in (("drive_minutes", m, BINS_MINUTES), ("drive_km", km.dropna(), BINS_KM)):
                b = binned(vals, bins).rename(columns={"n": "n_drives"})
                b["share_drives"] = b.n_drives / len(vals)
                dist[name].append(b.assign(population=pop, measure=measure))

        # brands: a brand is named only with enough drivers and no dominant driver; the largest of these by drives are
        # named, every other confirmed brand is pooled, unconfirmed platforms stay apart
        g = d.groupby("brand").agg(n_drives=("drive", "size"), n_drivers=("driver", "nunique"), n_platforms=("platform", "nunique"))
        g["largest_driver_share"] = d.groupby(["brand", "driver"]).size().groupby("brand").max() / g.n_drives   # in memory only, never written
        g = g.reset_index().sort_values(["n_drives", "brand"], ascending=[False, True], kind="mergesort").reset_index(drop=True)
        nameable = (g.n_drivers >= MIN_DRIVERS_PER_BRAND) & (g.largest_driver_share <= MAX_DRIVER_SHARE_PER_BRAND)
        top = g[nameable].iloc[:N_TOP_BRANDS]
        rest = g[~g.brand.isin(top.brand)]
        assert len(top) > 0, "no brand may be named"
        rows = [dict(brand=r.brand, rank=i + 1, n_brands=1, n_drives=int(r.n_drives), n_drivers=int(r.n_drivers), n_platforms=int(r.n_platforms))
                for i, r in enumerate(top.itertuples())]
        other = d[d.brand.isin(rest.brand)]
        rows.append(dict(brand="other", rank=len(top) + 1, n_brands=len(rest), n_drives=len(other), n_drivers=other.driver.nunique(), n_platforms=other.platform.nunique()))
        unc = d[d.platform.isna()]
        if len(unc):
            rows.append(dict(brand="unconfirmed", rank=len(top) + 2, n_brands=0, n_drives=len(unc), n_drivers=unc.driver.nunique(), n_platforms=0))
        b = pd.DataFrame(rows)
        b["share_drives"] = b.n_drives / nd
        b["share_drivers"] = b.n_drivers / d.driver.nunique()   # drivers with at least one drive of the brand: a driver with two brands counts in both
        assert b.n_drives.sum() == nd
        assert (b.n_drivers[b.n_drives > 0] >= MIN_DRIVERS_PER_BRAND).all(), "a row of the brand table describes too few drivers"
        b = b[["brand", "rank", "n_brands", "n_drives", "share_drives", "n_drivers", "share_drivers", "n_platforms"]]
        dist["brand"].append(b.assign(population=pop))
        for r in b.itertuples():
            what = {"other": f"the {r.n_brands} brands that are not named, pooled", "unconfirmed": "platform unconfirmed"}.get(
                r.brand, f"rank {r.rank} by drives among the brands that may be named")
            st.add(pop, f"brand.share.{r.brand}", float(r.share_drives), "share of drives", what)
            st.add(pop, f"brand.share_drivers.{r.brand}", float(r.share_drivers), "share of drivers", what + "; drivers with at least one drive of it")
        rule = f"at least {MIN_DRIVERS_PER_BRAND} drivers and no driver with more than {MAX_DRIVER_SHARE_PER_BRAND:g} of the brand's drives"
        st.add(pop, "brand.n_named", len(top), "brands", f"the brands with the most drives among those that may be named ({rule})")
        st.add(pop, "brand.share_named", float(top.n_drives.sum() / nd), "share of drives", "the named brands, pooled")
        st.add(pop, "brand.n_other", len(rest), "brands", "brands pooled as other")
        st.add(pop, "brand.n_larger_pooled", int((rest.n_drives > top.n_drives.min()).sum()), "brands",
               "brands pooled as other although they have more drives than the smallest named brand (they fail the driver rule)")
        st.add(pop, "brand.min_drivers_to_name", MIN_DRIVERS_PER_BRAND, "drivers", "a brand with fewer drivers is never named")
        st.add(pop, "brand.n_brands_under_min_drivers", int((g.n_drivers < MIN_DRIVERS_PER_BRAND).sum()), "brands", f"brands with fewer than {MIN_DRIVERS_PER_BRAND} drivers")

        # receiver and log rate
        for name, col, levels in (("receiver", "receiver", ("modem", "ublox", "other")), ("log_rate", "log_rate", ("100hz", "10hz", "mixed"))):
            c = d[col].value_counts()
            assert set(c.index) <= set(levels)
            rows = [dict(level=lv, n_drives=int(c.get(lv, 0)), share_drives=float(c.get(lv, 0) / nd)) for lv in levels if lv != "other" or c.get(lv, 0)]
            dist[name].append(pd.DataFrame(rows).assign(population=pop))
            for r in rows:
                st.add(pop, f"{name}.n.{r['level']}", r["n_drives"], "drives")
                st.add(pop, f"{name}.share.{r['level']}", r["share_drives"], "share of drives")

        # signal availability
        # (valid is one of three statuses; the other two are reported for every signal that is one status column)
        rows = []
        for key, label, cols in SIGNALS:
            v = d["sig_" + key]
            row = dict(signal=key, label=label, n_valid=int(v.sum()), share_valid=float(v.mean()))
            note = label if cols else f"{label}; {IMU_NOTE}"
            st.add(pop, f"signal.n_valid.{key}", int(v.sum()), "drives", note)
            st.add(pop, f"signal.share_valid.{key}", float(v.mean()), "share of drives", note)
            if cols and len(cols) == 1:
                status = d[cols[0]]
                assert int((status == "valid").sum()) == row["n_valid"] and status.isin(STATUSES).all()
                for other in STATUSES[1:]:
                    row[f"n_{other}"], row[f"share_{other}"] = int((status == other).sum()), float((status == other).mean())
                    st.add(pop, f"signal.n_{other}.{key}", row[f"n_{other}"], "drives", f"{label}; {STATUS_NOTE[other]}")
                    st.add(pop, f"signal.share_{other}.{key}", row[f"share_{other}"], "share of drives", f"{label}; {STATUS_NOTE[other]}")
                assert row["n_valid"] + row["n_undetermined"] + row["n_unsupported"] == nd
            rows.append(row)
        t = pd.DataFrame(rows)
        for c in ("n_undetermined", "n_unsupported"):
            t[c] = t[c].astype("Int64")                       # empty for the pedal flags (two columns) and the inertial sensor (a rate rule)
        dist["signal"].append(t.assign(population=pop))

        # folds
        rows = []
        for fold in FOLDS:
            f = d[d.fold == fold]
            row = dict(fold=fold, n_drivers=f.driver.nunique(), n_drives=len(f), hours_track=float(f.minutes.sum() / 60.0),
                       n_drives_accel_pedal_valid=int(f.sig_accel_pedal.sum()))
            if pop == "benchmark":
                row["hours_whole_drive_episodes"] = float(f.full_minutes.sum() / 60.0)
            rows.append(row)
            for k, v in row.items():
                if k != "fold":
                    st.add(pop, f"fold.{fold}.{k}", v, "h" if k.startswith("hours") else ("drivers" if k == "n_drivers" else "drives"),
                           "belongs to no fold, not used" if fold == "unassigned" else "")
        dist["fold"].append(pd.DataFrame(rows).assign(population=pop))
        assert d.groupby("driver").fold.nunique().max() == 1, "a driver occurs in two folds"
    return st.frame(), {k: pd.concat(v, ignore_index=True) for k, v in dist.items()}


def check_reproduced(stats, ref_path):
    """Existing dataset macros re-derived from the drive tables; every one must equal the file's value."""
    ref = read_macros(ref_path)
    val = {(r.population, r.key): r.value for r in stats.itertuples()}
    rows = []
    for macro, pop, key in REPRODUCED + ALSO_EQUAL:
        got = n(val[(pop, key)])
        rows.append(dict(macro=macro, population=pop, key=key, reproduced=got, existing=ref.get(macro), equal=got == ref.get(macro),
                         listed=(macro, pop, key) in REPRODUCED))
    cmp = pd.DataFrame(rows)
    print(f"reproduced macros against {os.path.relpath(ref_path, paths.GPS_DIR)}")
    print(cmp.to_string(index=False))
    assert cmp.equal.all(), "a reproduced macro differs from macros_numbers.tex"
    note = {(pop, key): f"equals \\{macro}" for macro, pop, key in REPRODUCED + ALSO_EQUAL}
    assert len(note) == len(REPRODUCED + ALSO_EQUAL), "two existing macros point to one row"
    stats["note"] = [f"{note[(r.population, r.key)]}; {r.note}".rstrip("; ") if (r.population, r.key) in note else r.note for r in stats.itertuples()]
    return cmp


def fmt_value(v):
    if isinstance(v, (int, np.integer)):
        return str(int(v))
    return f"{float(v):.10g}"


def write(stats, dist):
    os.makedirs(OUT_DIR, exist_ok=True)
    written = []
    s = stats.copy()
    s["value"] = s.value.map(fmt_value)
    assert not s.duplicated(["population", "key"]).any()
    p = os.path.join(OUT_DIR, "dataset_stats.csv")
    s.to_csv(p, index=False)
    written.append(p)
    for name, df in dist.items():
        lead = ["population"] + (["measure"] if "measure" in df.columns else [])
        df = df[lead + [c for c in df.columns if c not in lead]]
        p = os.path.join(OUT_DIR, f"dataset_dist_{name}.csv")
        df.to_csv(p, index=False, float_format="%.6g")
        written.append(p)
    for p in written:                                      # identifier gate: no driver or drive ids, no paths, no location fields
        with open(p) as f:
            bad = [ln.strip() for ln in f if FORBIDDEN.search(ln)]
        assert not bad, f"identifier gate failed for {os.path.basename(p)}: {len(bad)} lines"
    return written


def headline(stats):
    """Compact table for the console: the same numbers the macros will carry."""
    val = {(r.population, r.key): r.value for r in stats.itertuples()}
    rows = [("drives", "n_drives", n), ("drivers", "n_drivers", n), ("hours of GNSS track", "hours_track", n), ("km of GNSS track", "km_track", n),
            ("platforms (confirmed)", "n_platforms", n), ("brands", "n_brands", n), ("drives, platform unconfirmed (all)", "platform_unconfirmed.n_drives", n),
            ("drives per driver, median", "drives_per_driver.median", lambda v: f"{v:.0f}"), ("drives per driver, mean", "drives_per_driver.mean", lambda v: f"{v:.1f}"),
            ("drives per driver, 90th pct", "drives_per_driver.q90", lambda v: f"{v:.0f}"),
            ("drivers with one drive, %", "drives_per_driver.share_drivers_one_drive", lambda v: f"{100 * v:.0f}"),
            ("drives from top ten drivers, %", "drives_per_driver.share_drives_top10_drivers", lambda v: f"{100 * v:.0f}"),
            ("open top bin of drives per driver, from", "drives_per_driver.top_bin.from", lambda v: f"{v:.0f}"),
            ("drivers in the top bin, %", "drives_per_driver.top_bin.share_drivers", lambda v: f"{100 * v:.0f}"),
            ("drives from the top bin, %", "drives_per_driver.top_bin.share_drives", lambda v: f"{100 * v:.0f}"),
            ("drive minutes, median", "drive_minutes.median", lambda v: f"{v:.1f}"), ("drive minutes, q25", "drive_minutes.q25", lambda v: f"{v:.1f}"),
            ("drive minutes, q75", "drive_minutes.q75", lambda v: f"{v:.1f}"), ("drive minutes, q90", "drive_minutes.q90", lambda v: f"{v:.1f}"),
            ("drive km, median", "drive_km.median", lambda v: f"{v:.1f}"), ("drive km, q90", "drive_km.q90", lambda v: f"{v:.1f}"),
            ("named brands", "brand.n_named", n), ("named brands, % of drives", "brand.share_named", lambda v: f"{100 * v:.0f}"),
            ("other brands, pooled, % of drives", "brand.share.other", lambda v: f"{100 * v:.0f}"),
            ("larger brands pooled by the driver rule", "brand.n_larger_pooled", n),
            ("modem receiver, %", "receiver.share.modem", lambda v: f"{100 * v:.0f}"), ("u-blox receiver, %", "receiver.share.ublox", lambda v: f"{100 * v:.0f}"),
            ("logged at 100 Hz, %", "log_rate.share.100hz", lambda v: f"{100 * v:.0f}"), ("logged at 10 Hz, %", "log_rate.share.10hz", lambda v: f"{100 * v:.0f}"),
            ("mixed 100 and 10 Hz, %", "log_rate.share.mixed", lambda v: f"{100 * v:.0f}")]
    rows += [(f"valid: {label}, %", f"signal.share_valid.{key}", lambda v: f"{100 * v:.1f}") for key, label, _ in SIGNALS]
    rows += [(f"undetermined: {label}, %", f"signal.share_undetermined.{key}", lambda v: f"{100 * v:.1f}") for key, label, cols in SIGNALS if cols and len(cols) == 1]
    rows += [(f"unsupported: {label}, %", f"signal.share_unsupported.{key}", lambda v: f"{100 * v:.1f}") for key, label, cols in SIGNALS if cols and len(cols) == 1]
    cell = lambda pop, key, f: f(val[(pop, key)]).replace("{,}", ",") if (pop, key) in val else ""   # a row defined for one population only
    out = pd.DataFrame([dict(statistic=name, **{pop: cell(pop, key, f) for pop in POPULATIONS}) for name, key, f in rows])
    print(out.to_string(index=False))


def main():
    tables = load()
    stats, dist = compute(tables)
    check_reproduced(stats, reference_macros_path())
    written = write(stats, dist)
    headline(stats)
    print(dist["fold"].assign(hours_track=lambda t: t.hours_track.round(0)).round(0).to_string(index=False))
    for p in written:
        print("wrote", os.path.relpath(p, paths.GPS_DIR))


if __name__ == "__main__":
    main()
