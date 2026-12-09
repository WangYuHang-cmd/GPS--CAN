#!/usr/bin/env python3
"""KDD tables from existing results only (benchmark v1.1, run icde_v11): composition of the two held-out groups and a
window-position analysis of the five-minute windows. No method is run and no drive or map is loaded: the script reads
the per-episode scores, the manifests and published tables under reports/icde/tables.

Why: the main table reports every eligible five-minute window of a held-out group (a drive with many windows counts
many times), a later study uses one window per drive, the FIRST eligible one (manifests/icde_agent_cohort.csv). The
two weightings give different route-recovery shares for the same method; these tables show both and what differs.

Outputs (reports/kdd/):
  tables/eval_groups.csv            one row per held-out group: drivers, drives, eligible windows per window class,
                                    share of drives whose vehicle platform does not occur in the training fold (under
                                    two readings of the platform name, see "Platform names" below, plus the model
                                    label as a third identifier), median drive duration, median road density of the
                                    five-minute windows, share of drives with a continuous accelerator signal, drives
                                    per driver, and how concentrated the five-minute windows are on few drives and
                                    drivers. Drivers and drives are counted as in the ICDE paper (at least one eligible
                                    window of any class). No location column.
  tables/window_position.csv        per method row, group and subset: route-recovered share and failure-aware median
                                    ADE with driver-clustered 95 percent intervals. Subsets: all windows (the published
                                    weighting), all windows with every drive weighted equally, the first eligible
                                    window of each drive, windows by position in the drive, windows by start time
                                    since the first reference fix of the drive (the tiling clock, and as a sensitivity
                                    row set the first fix time of split_drives.csv), and windows by position counted
                                    from both ends of the drive (only / first / middle / last window). Method rows: the
                                    15 rows of the trimmed main board of the KDD paper (METHODS; the first five keep
                                    their place, the other ten were appended on 2026-12-07). A row with training seeds
                                    (the learned GRU motion) gets the mean over its seeds of every per-seed statistic,
                                    interval bounds included, the convention of the main board; a row without a map
                                    (dead reckoning) ranks a window among all eligible five-minute windows of its drive,
                                    because its protocol does not require the map.
  tables/window_position_pairs.csv  block "paired": first windows against later windows of the SAME drives (the
                                    requested comparison) and exploratory companions (first against second, first
                                    against last, first and last against middle windows), with driver-clustered
                                    intervals; block "unpaired": first windows of one-window drives against first
                                    windows of longer drives; block "covariates": what differs between the bins (road
                                    density at the window start, reference turns, mean speed, ...).
  window_position.md                reproduction checks, a hedged reading of the tables, a caption suggestion. Every
                                    number in it is formatted from the data frames written above.

Reproduction checks (the script stops with an error if one fails, after writing the report): the all-windows rows
against reports/icde/tables/main_board.csv, the first windows against manifests/icde_agent_cohort.csv and the beam row
of reports/icde/tables/agent_w05.csv, the bins against the all-windows rows, the platform stratum (names as logged)
against T7c_platform_strata_v11.csv, the pedal subset against the CAN-Trace row, the group counts against the ICDE
paper's generated number file (read only), the internal consistency of the platform rename table.

Platform names. The platform of a drive is its name in manifests/drive_platform.csv (the logged platform string,
normalised). The upstream car-interface library renamed platforms over time, so one platform can occur there under an
older and a newer name, and a comparison of the names as logged counts an older name as a platform the training fold
does not have. Every platform statistic is therefore written twice: `as_logged` (the raw strings; the definition of
scripts/failure_analysis.py and of the published stratum) and `renames_merged` (older names first replaced by the
current name, PLATFORM_RENAMES below). By the upstream table the as-logged share overstates the drives on a platform
that is not in the training fold; which identifier the paper quotes is the owner's decision.

Conventions (identical to scripts/icde_tables.py, whose `expected` is imported): the expected windows of a row are
fixed before looking at outputs (eligible, start on the map and every tile present, the method's signals valid); an
expected window without a scored output is a failure (ADE = +inf in medians, route not recovered) and stays in every
denominator. The position of a window is its rank among the eligible map-ready five-minute windows of its drive in
time order (rank 1 = the window scripts/build_agent_cohort.py selects); no error or output of any method is consulted.
The start time of a window is measured from the first reference fix of its drive in the clock that tiles the drive
(the smallest nominal start among the drive's manifest rows), so a second window never starts before minute 5. Every
tile starts where the previous one ends (or later, when no valid start point is found at once), so the start-time
bins are close to a relabelling of the tile index: "0 to 5 min" is exactly the first tile of a drive (check F) and
the start-time table is not a second view that is independent of the position table. Many windows start on or just
after a bin edge; the rows measured from the first fix of split_drives.csv show how much the first bin moves when the
clock is shifted by up to two seconds.
The bootstrap resamples drivers (cantraj.stats, same seed as the published tables).

    python scripts/kdd_group_tables.py [--run icde_v11] [--n-boot 1000] [--out-dir DIR]
    python scripts/kdd_group_tables.py --check-renames <path to opendbc/car/fingerprints.py>   (verifies PLATFORM_RENAMES, writes nothing)
"""
import argparse
import os
import re
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "src"))
sys.path.insert(0, HERE)
from cantraj import paths, stats  # noqa: E402
import icde_tables as T  # noqa: E402  (imported for MAIN and expected(); never run as a program)

KDD = os.path.join(paths.REPORTS, "kdd")
OUT = os.path.join(KDD, "tables")
ICDE_TABLES = os.path.join(paths.REPORTS, "icde", "tables")
GROUPS = list(T.FOLDS)                               # ["test", "few_shot_heldout"]
BOTH = "both_heldout"                                # pooled rows (not in the published main table)
WIN = "w05"
ROW = {k: (stem, proto, req, hp) for k, stem, proto, _, _, req, hp in T.MAIN}     # stem: a string, or a list of seed stems
LABEL = {k: label for k, _, _, label, _, _, _ in T.MAIN}
# (key in icde_tables.MAIN, short description); the first five rows are the original ones and keep their place
METHODS = [("beam", "map beam, steering, offline, start heading known"),
           ("pf", "map particle filter, steering, online, start heading known"),
           ("beam_hm", "map beam, steering, offline, start heading unknown"),
           ("beam_none", "map beam, speed only, offline, start heading known"),
           ("opd2", "OPD-II (3 s delayed), start heading known"),
           # the other rows of the trimmed main board of the KDD paper (scripts/kdd_tables_tex.py, BOARD), added 2026-12-07
           ("dewri", "Dewri et al., speed, offline, start heading unknown"),
           ("ep", "Elastic Pathing, speed, offline, start heading unknown"),
           ("ct_area", "CAN-Trace with the 5 km area prior, speed and pedal, offline, start heading unknown (pedal subset)"),
           ("spy_area", "SPy with the 5 km area prior, steering, offline, start heading unknown"),
           ("macro", "MacroTracking, steering, online, start heading known"),
           ("dr", "steering dead reckoning, no map, online, start heading known"),
           ("pf_none", "map particle filter, speed only, online, start heading known"),
           ("pf_hm", "map particle filter, steering, online, start heading unknown"),
           ("lineage", "map particle filter, steering, lineage read-out (offline), start heading known"),
           ("pf_gru", "map particle filter, learned GRU motion, online, start heading known (mean of three training seeds)")]


def stems_of(key):
    """The stems of a row: one, or one per training seed."""
    s = ROW[key][0]
    return list(s) if isinstance(s, (list, tuple)) else [s]


def stem_text(key):
    """The stem column of a row: the stem, or the seed stems joined by ';'."""
    return ";".join(stems_of(key))


def has_map(key):
    return ROW[key][1].split("-")[1] == "M"
PAIR_METHODS = ["beam", "pf"]
POS_BINS = [(1, 1, "first"), (2, 2, "second"), (3, 5, "third to fifth"), (6, 10 ** 9, "sixth and later")]
TIME_BINS = [(0.0, 5.0, "0 to 5 min"), (5.0, 10.0, "5 to 10 min"), (10.0, 20.0, "10 to 20 min"), (20.0, np.inf, "20 min and more")]
END_LEVELS = ["only window of the drive", "first of two or more", "middle", "last of two or more"]
S_ALL, S_FIRST, S_POS, S_TIME, S_ENDS = ("all windows", "first eligible window of each drive", "position", "start time since first reference fix",
                                         "position from both ends of the drive")
S_TIME_ALT = "start time since the first fix of split_drives.csv (sensitivity)"      # the same bins in the other clock; first bin open below
W_WINDOW, W_DRIVE = "windows weighted equally", "drives weighted equally"
FLOAT_FMT = "%.10g"                                  # CSV precision: ten significant digits
ID_LOGGED, ID_MERGED = "as_logged", "renames_merged"  # the two readings of the platform name (column suffixes)

# Older platform name -> current name of the same platform. Source: the MIGRATION table of the upstream car-interface
# library (opendbc, car/fingerprints.py; checkout of 2024-08-19, commit ff1c8b4e), old and new name normalised as in
# scripts/m0_vehicle_params.py (upper case, every run of other characters replaced by "_"), restricted to the names that
# occur in manifests/episode_manifest_v1.parquet and that the table changes. The table also folds some variants of a
# platform (for example a hybrid and a non-hybrid entry) into one name. Names the table does not list stay as they are,
# including names from later versions of the library. `--check-renames <fingerprints.py>` re-derives the table.
PLATFORM_RENAMES = {
    "CHEVROLET_BOLT_EUV_2022": "CHEVROLET_BOLT_EUV", "CHEVROLET_EQUINOX_2019": "CHEVROLET_EQUINOX", "CHEVROLET_SILVERADO_1500_2020": "CHEVROLET_SILVERADO",
    "CHEVROLET_TRAILBLAZER_2021": "CHEVROLET_TRAILBLAZER", "CHEVROLET_VOLT_PREMIER_2017": "CHEVROLET_VOLT", "FORD_BRONCO_SPORT_1ST_GEN": "FORD_BRONCO_SPORT_MK1",
    "FORD_EXPLORER_6TH_GEN": "FORD_EXPLORER_MK6", "FORD_F_150_14TH_GEN": "FORD_F_150_MK14", "FORD_F_150_LIGHTNING_1ST_GEN": "FORD_F_150_LIGHTNING_MK1",
    "FORD_MAVERICK_1ST_GEN": "FORD_MAVERICK_MK1", "FORD_MUSTANG_MACH_E_1ST_GEN": "FORD_MUSTANG_MACH_E_MK1", "HONDA_ACCORD_HYBRID_2018": "HONDA_ACCORD",
    "HONDA_CIVIC_BOSCH_2019": "HONDA_CIVIC_BOSCH", "HONDA_ODYSSEY_2018": "HONDA_ODYSSEY", "HONDA_ODYSSEY_CHN_2019": "HONDA_ODYSSEY_CHN", "HONDA_RIDGELINE_2017": "HONDA_RIDGELINE",
    "HYUNDAI_IONIQ_5_2022": "HYUNDAI_IONIQ_5", "HYUNDAI_IONIQ_6_2023": "HYUNDAI_IONIQ_6", "HYUNDAI_IONIQ_ELECTRIC_2020": "HYUNDAI_IONIQ_EV_2020",
    "HYUNDAI_IONIQ_PHEV_2020": "HYUNDAI_IONIQ_PHEV", "HYUNDAI_KONA_2020": "HYUNDAI_KONA", "HYUNDAI_KONA_ELECTRIC_2019": "HYUNDAI_KONA_EV", "HYUNDAI_SANTA_FE_2019": "HYUNDAI_SANTA_FE",
    "HYUNDAI_SONATA_2020": "HYUNDAI_SONATA", "HYUNDAI_SONATA_HYBRID_2021": "HYUNDAI_SONATA_HYBRID", "HYUNDAI_TUCSON_2019": "HYUNDAI_TUCSON",
    "HYUNDAI_TUCSON_HYBRID_4TH_GEN": "HYUNDAI_TUCSON_4TH_GEN", "KIA_EV6_2022": "KIA_EV6", "KIA_K8_HYBRID_1ST_GEN": "KIA_K8_HEV_1ST_GEN", "KIA_NIRO_EV_2020": "KIA_NIRO_EV",
    "KIA_NIRO_HYBRID_2ND_GEN": "KIA_NIRO_HEV_2ND_GEN", "LEXUS_LC_2024": "LEXUS_LC_TSS2", "LEXUS_RX_2020": "LEXUS_RX_TSS2", "LEXUS_RX_HYBRID_2017": "LEXUS_RX",
    "MAZDA_CX_5_2022": "MAZDA_CX5_2022", "NISSAN_LEAF_2018": "NISSAN_LEAF", "NISSAN_LEAF_2018_INSTRUMENT_CLUSTER": "NISSAN_LEAF_IC", "SKODA_KODIAQ_1ST_GEN": "SKODA_KODIAQ_MK1",
    "SKODA_SUPERB_3RD_GEN": "SKODA_SUPERB_MK3", "SUBARU_FORESTER_2019": "SUBARU_FORESTER", "SUBARU_IMPREZA_LIMITED_2019": "SUBARU_IMPREZA",
    "SUBARU_OUTBACK_2015_2017": "SUBARU_OUTBACK_PREGLOBAL", "SUBARU_OUTBACK_2018_2019": "SUBARU_OUTBACK_PREGLOBAL_2018", "TOYOTA_ALPHARD_2020": "TOYOTA_ALPHARD_TSS2",
    "TOYOTA_CAMRY_2021": "TOYOTA_CAMRY_TSS2", "TOYOTA_CAMRY_HYBRID_2018": "TOYOTA_CAMRY", "TOYOTA_CAMRY_HYBRID_2021": "TOYOTA_CAMRY_TSS2", "TOYOTA_COROLLA_2017": "TOYOTA_COROLLA",
    "TOYOTA_COROLLA_TSS2_2019": "TOYOTA_COROLLA_TSS2", "TOYOTA_C_HR_2018": "TOYOTA_CHR", "TOYOTA_C_HR_2021": "TOYOTA_CHR_TSS2", "TOYOTA_HIGHLANDER_2020": "TOYOTA_HIGHLANDER_TSS2",
    "TOYOTA_HIGHLANDER_HYBRID_2020": "TOYOTA_HIGHLANDER_TSS2", "TOYOTA_PRIUS_2017": "TOYOTA_PRIUS", "TOYOTA_PRIUS_TSS2_2021": "TOYOTA_PRIUS_TSS2", "TOYOTA_RAV4_2017": "TOYOTA_RAV4",
    "TOYOTA_RAV4_2019": "TOYOTA_RAV4_TSS2", "TOYOTA_RAV4_2022": "TOYOTA_RAV4_TSS2_2022", "TOYOTA_RAV4_2023": "TOYOTA_RAV4_TSS2_2023", "TOYOTA_RAV4_HYBRID_2023": "TOYOTA_RAV4_TSS2_2023",
    "VOLKSWAGEN_ATLAS_1ST_GEN": "VOLKSWAGEN_ATLAS_MK1", "VOLKSWAGEN_CADDY_3RD_GEN": "VOLKSWAGEN_CADDY_MK3", "VOLKSWAGEN_GOLF_7TH_GEN": "VOLKSWAGEN_GOLF_MK7",
    "VOLKSWAGEN_JETTA_7TH_GEN": "VOLKSWAGEN_JETTA_MK7", "VOLKSWAGEN_POLO_6TH_GEN": "VOLKSWAGEN_POLO_MK6", "VOLKSWAGEN_SHARAN_2ND_GEN": "VOLKSWAGEN_SHARAN_MK2",
    "VOLKSWAGEN_TIGUAN_2ND_GEN": "VOLKSWAGEN_TIGUAN_MK2", "VOLKSWAGEN_TOURAN_2ND_GEN": "VOLKSWAGEN_TOURAN_MK2",
}


def platform_norm(name):
    """Normalisation of a platform name, as scripts/m0_vehicle_params.norm."""
    return re.sub(r"[^A-Z0-9]+", "_", str(name).upper()).strip("_")


def merged_platform(name):
    """The current name of a platform: an older name is replaced with PLATFORM_RENAMES, any other name is kept."""
    return PLATFORM_RENAMES.get(name, name)


# ---------------------------------------------------------------- loading
def load_manifest():
    """The expected-set manifest exactly as icde_tables.load builds it (all window classes of the two held-out groups),
    plus the per-window columns the position analysis needs. No GPS-derived position is read."""
    cols = ["episode_id", "driver", "drive", "fold", "win", "eligible_main", "k", "t0_s", "t_nominal_s", "dur_s", "path_len_m", "moving_frac", "platform",
            "model_canon", "anchor_speed_mps", "anchor_bearing_acc_deg", "ref_frac"]
    full = pd.read_parquet(os.path.join(paths.MANIFESTS, "episode_manifest_v1.parquet"), columns=cols)
    full["platform_merged"] = full.platform.map(merged_platform)
    train = full[full.fold == "train"]
    train_platforms = dict(as_logged=set(train.platform.dropna()),               # as scripts/failure_analysis.py (the published stratum)
                           renames_merged=set(train.platform_merged.dropna()),
                           model_label=set(train.model_canon.dropna()),
                           names=set(full.platform[full.fold != "supplement"].dropna()))   # every platform name of the main set (names only)
    # every window class starts tiling at the first reference fix: the smallest nominal start of a drive's rows is that time
    full["first_ref_s"] = full.groupby(["driver", "drive"]).t_nominal_s.transform("min")
    me = pd.read_parquet(os.path.join(paths.MANIFESTS, "episode_map_v11.parquet"), columns=["episode_id", "map_ok"])
    aw = pd.read_parquet(os.path.join(paths.MANIFESTS, "availability_wide.parquet"))
    man = full[full.eligible_main & full.fold.isin(GROUPS)].merge(me, on="episode_id", how="left").merge(aw, on=["driver", "drive"], how="left")
    man["map_ok"] = man.map_ok.fillna(False).astype(bool)
    man["pedal_ok"] = man.gas == "valid"
    man["platform_unseen"] = ~man.platform.isin(train_platforms["as_logged"])                    # names as logged
    man["platform_unseen_merged"] = ~man.platform_merged.isin(train_platforms["renames_merged"])   # older names merged first
    man["model_label_unseen"] = ~man.model_canon.isin(train_platforms["model_label"])              # third identifier: the model label
    return man, train_platforms


def load_scores(run, stems):
    cols = ["episode_id", "method", "protocol", "win", "ade", "route_ok"]
    ep = pd.read_parquet(os.path.join(paths.SCORES, run, "episodes_all.parquet"), columns=cols, filters=[("method", "in", sorted(stems))])
    return ep[ep.win == WIN]


def split_drives():
    """Drive-level table of the split: fold, first and last reference fix time (seconds in the drive's own clock)."""
    sd = pd.read_csv(os.path.join(paths.MANIFESTS, "split_drives.csv"), usecols=["set", "driver", "drive", "fold", "first_fix_s", "last_fix_s"])
    return sd[sd["set"] == "main"]


def values(ep, stem, proto, ids, col="ade"):
    """Failure-aware per-window values in the order of ids (ADE: +inf without output; route: 0 without output)."""
    g = ep[(ep.method == stem) & (ep.protocol == proto)].drop_duplicates("episode_id").set_index("episode_id")
    if col == "ade":
        v = g.ade.reindex(ids).to_numpy(dtype=float)
        return np.where(np.isnan(v), np.inf, v)
    return g[col].reindex(ids).astype(float).fillna(0.0).to_numpy()


def position_frame(man, sd, map_only=True):
    """Method-independent frame of the eligible, map-ready five-minute windows of the two groups with their position in
    the drive (rank in time order, 1 = first), the number of such windows in the drive, the start time since the first
    reference fix of the drive (minutes) and descriptive covariates (none is a location). map_only=False: every
    eligible five-minute window, map-ready or not (the frame of the protocols without a map)."""
    b = man[(man.win == WIN) & (man.map_ok if map_only else True)].copy()
    b = b.sort_values(["driver", "drive", "k"], kind="stable")
    key = [b.driver, b.drive]
    b["rank"] = b.groupby(key).cumcount() + 1
    b["n_in_drive"] = b.groupby(key).episode_id.transform("size")
    b = b.merge(sd[["driver", "drive", "first_fix_s"]], on=["driver", "drive"], how="left")
    b["start_min"] = (b.t0_s - b.first_ref_s) / 60.0                 # the clock that tiles the drive (never negative)
    b["start_min_alt"] = (b.t0_s - b.first_fix_s) / 60.0             # sensitivity: first fix time of split_drives.csv (can be slightly negative)
    b["drive_key"] = b.driver + "/" + b.drive
    b["end_level"] = np.where(b.n_in_drive == 1, END_LEVELS[0], np.where(b["rank"] == 1, END_LEVELS[1], np.where(b["rank"] == b.n_in_drive, END_LEVELS[3], END_LEVELS[2])))
    dens = pd.read_parquet(os.path.join(paths.MANIFESTS, "episode_density_v11.parquet"), columns=["episode_id", "nodes_per_km2"])
    b = b.merge(dens, on="episode_id", how="left")
    ac = os.path.join(ICDE_TABLES, "area_check_episodes.csv")
    if os.path.exists(ac):
        b = b.merge(pd.read_csv(ac, usecols=["episode_id", "n_turns", "max_r_m"]), on="episode_id", how="left")
    else:
        b["n_turns"], b["max_r_m"] = np.nan, np.nan
    b["mean_speed_kmh"] = 3.6 * b.path_len_m / b.dur_s          # reference path length over the window duration
    b["start_speed_kmh"] = 3.6 * b.anchor_speed_mps            # reference speed at the window start
    b["turns_per_km"] = b.n_turns / (b.path_len_m / 1000.0)
    return b.reset_index(drop=True)


# ---------------------------------------------------------------- table 1: the two held-out groups
def eval_groups_table(man, train_platforms, sd):
    """One row per held-out group. `drivers` and `drives` follow the published dataset counts (drivers and drives with at
    least one eligible window of any class); the drive-level statistics (platform, duration, accelerator, drives per
    driver) are taken over these drives. `*_assigned` counts every drive the split gives to the group, `*_5min` the
    drives behind the five-minute table. The platform statistics come twice, `*_as_logged` and `*_renames_merged` (see
    PLATFORM_RENAMES), next to the model label as a third identifier. No location column is read or written."""
    nm = pd.read_csv(os.path.join(paths.MANIFESTS, "native_manifest.csv"), usecols=["driver", "drive", "duration_s"])
    aw = pd.read_parquet(os.path.join(paths.MANIFESTS, "availability_wide.parquet"), columns=["driver", "drive", "gas"])
    dens = pd.read_parquet(os.path.join(paths.MANIFESTS, "episode_density_v11.parquet"), columns=["episode_id", "nodes_per_km2"])
    drv = man.drop_duplicates(["driver", "drive"])[["driver", "drive", "fold", "platform", "platform_merged", "platform_unseen", "platform_unseen_merged", "model_label_unseen"]]
    drv = drv.merge(sd[["driver", "drive", "first_fix_s", "last_fix_s"]], on=["driver", "drive"], how="left").merge(nm, on=["driver", "drive"], how="left").merge(aw, on=["driver", "drive"], how="left")
    drv["gas_continuous"] = drv.gas == "valid"
    drv["duration_min"] = drv.duration_s / 60.0                              # length of the drive's signal table
    drv["ref_span_min"] = (drv.last_fix_s - drv.first_fix_s) / 60.0
    rows = []
    for g in GROUPS:
        a, m, ev = sd[sd.fold == g], man[man.fold == g], drv[drv.fold == g]
        row = dict(group=g, drivers_assigned=int(a.driver.nunique()), drives_assigned=int(len(a)), drivers=int(ev.driver.nunique()), drives=int(len(ev)))
        for w, name in (("w05", "5min"), ("w15", "15min"), ("full", "whole_drive")):
            e = m[m.win == w]
            row[f"windows_{name}"] = int(len(e))
            row[f"windows_{name}_map_ready"] = int(e.map_ok.sum())
            row[f"drives_{name}"] = int(e[["driver", "drive"]].drop_duplicates().shape[0])
            row[f"drivers_{name}"] = int(e.driver.nunique())
        e5 = m[m.win == "w05"]
        per_drive = e5.groupby(["driver", "drive"]).size()
        per_driver = e5.groupby("driver").size()
        drives_per_driver = ev.groupby("driver").size()
        n_top = int(np.ceil(0.1 * len(per_drive)))
        row["windows_5min_pedal_subset"] = int(len(T.expected(man, "w05", g, "F-M-Hm", "pedal", False)))      # the published pedal-subset rows
        for tag, name_col, flag in ((ID_LOGGED, "platform", "platform_unseen"), (ID_MERGED, "platform_merged", "platform_unseen_merged")):
            row[f"platforms_{tag}"] = int(ev[name_col].nunique())
            row[f"n_drives_platform_not_in_train_{tag}"] = int(ev[flag].sum())
            row[f"share_drives_platform_not_in_train_{tag}"] = float(ev[flag].mean())
            row[f"share_drivers_platform_not_in_train_{tag}"] = float(ev.groupby("driver")[flag].max().mean())
            row[f"share_windows_5min_platform_not_in_train_{tag}"] = float(e5[flag].mean())
        row.update(
            n_drives_model_label_not_in_train=int(ev.model_label_unseen.sum()),
            share_drives_model_label_not_in_train=float(ev.model_label_unseen.mean()),
            share_windows_5min_model_label_not_in_train=float(e5.model_label_unseen.mean()),
            median_drive_duration_min=float(ev.duration_min.median()),
            median_reference_span_min=float(ev.ref_span_min.median()),
            median_whole_drive_window_min=float(m[m.win == "full"].dur_s.median() / 60.0),
            median_road_density_5min_nodes_per_km2=float(e5.merge(dens, on="episode_id", how="left").nodes_per_km2.median()),
            n_drives_continuous_accelerator=int(ev.gas_continuous.sum()),
            share_drives_continuous_accelerator=float(ev.gas_continuous.mean()),
            share_drivers_continuous_accelerator=float(ev.groupby("driver").gas_continuous.max().mean()),
            median_drives_per_driver=float(drives_per_driver.median()),
            max_drives_per_driver=int(drives_per_driver.max()),
            share_drives_from_top5_drivers=float(drives_per_driver.nlargest(5).sum() / len(ev)),
            median_windows_5min_per_drive=float(per_drive.median()),
            max_windows_5min_per_drive=int(per_drive.max()),
            share_drives_one_window_5min=float((per_drive == 1).mean()),
            share_windows_5min_from_top_tenth_of_drives=float(per_drive.nlargest(n_top).sum() / per_drive.sum()),
            median_windows_5min_per_driver=float(per_driver.median()),
            share_windows_5min_from_top5_drivers=float(per_driver.nlargest(5).sum() / per_driver.sum()),
            share_windows_5min_from_top_driver=float(per_driver.max() / per_driver.sum()))
        rows.append(row)
    t = pd.DataFrame(rows)
    t.to_csv(os.path.join(OUT, "eval_groups.csv"), index=False, float_format=FLOAT_FMT)
    return t


# ---------------------------------------------------------------- table 2: window position
def expected_frame(man, pos, ep, key, group, stem=None, pos_nomap=None):
    """Expected five-minute windows of one method row and group (both = the two groups pooled) with position columns,
    failure-aware route flag and ADE. `stem`: one seed stem of a row with seeds (default: the row's only stem).
    A row without a map takes its positions from `pos_nomap` (every eligible window, map-ready or not)."""
    row_stem, proto, req, hp = ROW[key]
    stem = row_stem if stem is None else stem
    assert isinstance(stem, str), f"row {key} has seeds: pass the stem of one seed"
    if not has_map(key):
        assert pos_nomap is not None, f"row {key} has no map: pass the position frame without the map condition"
        pos = pos_nomap
    folds = GROUPS if group == BOTH else [group]
    exp = pd.concat([T.expected(man, WIN, f, proto, req, hp) for f in folds])
    d = exp[["episode_id"]].merge(pos, on="episode_id", how="left")
    assert d["rank"].notna().all(), "an expected window of a map protocol is not in the position frame"
    d["route"] = values(ep, stem, proto, d.episode_id.to_numpy(), "route_ok")
    d["ade"] = values(ep, stem, proto, d.episode_id.to_numpy(), "ade")
    return d


def window_stats(d, n_boot):
    """Window-weighted statistics of a set of expected windows (the published weighting)."""
    drv = d.driver.to_numpy()
    r, (rlo, rhi) = stats.mean_ci(d.route.to_numpy(), drv, n_boot)
    med, (lo, hi) = stats.median_inf(d.ade.to_numpy(), drv, n_boot)
    return dict(weighting=W_WINDOW, n_windows=len(d), n_drives=int(d.drive_key.nunique()), n_drivers=int(d.driver.nunique()),
                n_fail=int(np.isinf(d.ade).sum()), route_share=r, route_lo=rlo, route_hi=rhi, ade_median=med, ade_lo=lo, ade_hi=hi)


def drive_equal_stats(d, n_boot):
    """Every drive counts once: mean over drives of the drive's route share, median over drives of the drive's
    failure-aware median ADE; drivers are still the resampling unit."""
    per = d.groupby("drive_key").agg(driver=("driver", "first"), route=("route", "mean"), ade=("ade", "median"), n=("route", "size"))
    drv = per.driver.to_numpy()
    r, (rlo, rhi) = stats.mean_ci(per.route.to_numpy(), drv, n_boot)
    med, (lo, hi) = stats.median_inf(per.ade.to_numpy(), drv, n_boot)
    return dict(weighting=W_DRIVE, n_windows=len(d), n_drives=len(per), n_drivers=int(per.driver.nunique()), n_fail=int(np.isinf(d.ade).sum()),
                route_share=r, route_lo=rlo, route_hi=rhi, ade_median=med, ade_lo=lo, ade_hi=hi)


def bin_masks(d):
    """(subset, level, mask) for the position bins, the start-time bins, the position counted from both ends and the
    start-time bins in the clock of split_drives.csv (sensitivity)."""
    out = [(S_POS, lab, (d["rank"] >= lo) & (d["rank"] <= hi)) for lo, hi, lab in POS_BINS]
    out += [(S_TIME, lab, (d.start_min >= lo - 1e-6) & (d.start_min < hi - 1e-6)) for lo, hi, lab in TIME_BINS]
    out += [(S_ENDS, lab, d.end_level == lab) for lab in END_LEVELS]
    # sensitivity of the start-time bins to the clock: same edges, first bin open below (this clock differs by up to two seconds)
    out += [(S_TIME_ALT, lab, (d.start_min_alt >= (lo - 1e-6 if i else -np.inf)) & (d.start_min_alt < hi - 1e-6)) for i, (lo, hi, lab) in enumerate(TIME_BINS)]
    return out


def seed_mean(per_seed):
    """One statistics dict from the dicts of the seeds of a row: the mean over the seeds of every numeric entry, interval
    bounds included (the convention of the main board, icde_tables.main); an entry that is the same whole number for
    every seed (windows, drives, drivers) stays that whole number."""
    out = dict(per_seed[0])
    for k, v in per_seed[0].items():
        if isinstance(v, (int, float, np.integer, np.floating)) and not isinstance(v, (bool, np.bool_)):
            vals = [s[k] for s in per_seed]
            same_int = all(isinstance(x, (int, np.integer)) for x in vals) and len(set(vals)) == 1
            out[k] = v if same_int else float(np.mean(vals))
    return out


def row_stats(man, pos, ep, key, group, n_boot, pos_nomap=None):
    """[(subset, level, statistics)] of one method row and group, in the order of the CSV: all windows, the same windows
    with drives weighted equally, the first windows, then the bins. A row with seeds is computed per seed and averaged
    (seed_mean); a row with one stem is computed exactly as before the seed rows were added."""
    per_seed = []
    for stem in stems_of(key):
        d = expected_frame(man, pos, ep, key, group, stem, pos_nomap)
        if not len(d):
            return []
        out = [(S_ALL, "all", window_stats(d, n_boot)), (S_ALL, "all", drive_equal_stats(d, n_boot)),
               (S_FIRST, "first", window_stats(d[d["rank"] == 1], n_boot))]
        out += [(subset, level, window_stats(d[mask], n_boot)) for subset, level, mask in bin_masks(d) if mask.any()]
        per_seed.append(out)
    if len(per_seed) == 1:
        return per_seed[0]
    assert all([x[:2] for x in o] == [x[:2] for x in per_seed[0]] for o in per_seed), f"row {key}: the seeds give different subsets"
    return [(s, lv, seed_mean([o[i][2] for o in per_seed])) for i, (s, lv, _) in enumerate(per_seed[0])]


def window_position_table(man, pos, ep, n_boot, pos_nomap=None):
    rows = []
    for key, desc in METHODS:
        _, proto, _, _ = ROW[key]
        missing = [s for s in stems_of(key) if not ((ep.method == s) & (ep.protocol == proto)).any()]
        if missing:
            print(f"window position: no scores for {', '.join(missing)} {proto}, row {key} skipped")
            continue
        for group in GROUPS + [BOTH]:
            base = dict(key=key, method=LABEL[key], description=desc, stem=stem_text(key), protocol=proto, group=group)
            for subset, level, st in row_stats(man, pos, ep, key, group, n_boot, pos_nomap):
                rows.append(dict(base, subset=subset, level=level, **st))
    t = pd.DataFrame(rows)
    t.to_csv(os.path.join(OUT, "window_position.csv"), index=False, float_format=FLOAT_FMT)
    return t


# ---------------------------------------------------------------- table 3: same-drive pairs and covariates
def _ratio_diff_ci(num_a, den_a, num_b, den_b, clusters, n_boot, ci=0.95, seed=stats.SEED):
    """share_a - share_b where each share is a ratio of sums over windows; the driver resampling recomputes both shares
    (the two sides may hold different numbers of windows per driver; a resample in which one side has no window is
    skipped)."""
    uniq, inv = np.unique(np.asarray(clusters), return_inverse=True)
    s = [np.bincount(inv, weights=np.asarray(x, dtype=float), minlength=len(uniq)) for x in (num_a, den_a, num_b, den_b)]
    point = float(s[0].sum() / s[1].sum() - s[2].sum() / s[3].sum())
    if len(uniq) < 2:
        return point, (point, point)
    rng = np.random.default_rng(seed)
    picks = rng.integers(0, len(uniq), (n_boot, len(uniq)))
    da, db = s[1][picks].sum(axis=1), s[3][picks].sum(axis=1)
    ok = (da > 0) & (db > 0)
    boots = s[0][picks].sum(axis=1)[ok] / da[ok] - s[2][picks].sum(axis=1)[ok] / db[ok]
    lo, hi = np.percentile(boots, [(1 - ci) / 2 * 100, (1 + ci) / 2 * 100])
    return point, (float(lo), float(hi))


def paired_row(d, mask_a, mask_b, n_boot):
    """Windows mask_a against windows mask_b of the SAME drives (drives that have both kinds). Route: (i) mean over
    drives of [share over the drive's a windows minus share over its b windows] (every drive counts once) and (ii) the
    difference of the two window-pooled shares; failures count as not recovered and every drive stays in. ADE: median
    over drives of [failure-aware median ADE of the drive's a windows minus that of its b windows]. That difference is
    undefined when either median is +inf (at least half of the windows on that side failed), so the ADE column, and
    only it, is taken over the `n_drives_ade` drives where both medians are finite (the convention of
    cantraj.stats.paired); compare n_drives_ade with n_drives before reading it. Intervals resample drivers."""
    a, b = d[mask_a], d[mask_b]
    drives = sorted(set(a.drive_key) & set(b.drive_key))
    if not drives:
        return None
    a, b = a[a.drive_key.isin(drives)], b[b.drive_key.isin(drives)]
    pa = a.groupby("drive_key").agg(driver=("driver", "first"), route=("route", "mean"), ade=("ade", "median")).loc[drives]
    pb = b.groupby("drive_key").agg(route=("route", "mean"), ade=("ade", "median")).loc[drives]
    drv = pa.driver.to_numpy()
    diff = pa.route.to_numpy() - pb.route.to_numpy()
    m, (lo, hi) = stats.mean_ci(diff, drv, n_boot)
    both = pd.concat([a.assign(side_a=1.0), b.assign(side_a=0.0)])
    p, (plo, phi) = _ratio_diff_ci(both.route * both.side_a, both.side_a, both.route * (1 - both.side_a), 1 - both.side_a, both.driver.to_numpy(), n_boot)
    ade_a, ade_b = pa.ade.to_numpy(dtype=float), pb.ade.to_numpy(dtype=float)
    fin = np.isfinite(ade_a) & np.isfinite(ade_b)
    ad = ade_a[fin] - ade_b[fin]                                   # subtract after the selection: inf minus inf never occurs
    amed, (alo, ahi) = stats.median_inf(ad, drv[fin], n_boot) if fin.any() else (np.nan, (np.nan, np.nan))
    return dict(n_drives=len(drives), n_drivers=int(len(set(drv))), n_windows_a=len(a), n_windows_b=len(b),
                route_a=float(a.route.mean()), route_b=float(b.route.mean()), route_a_drive_equal=float(pa.route.mean()), route_b_drive_equal=float(pb.route.mean()),
                route_diff_drive_equal=m, route_diff_drive_equal_lo=lo, route_diff_drive_equal_hi=hi,
                route_diff_pooled=p, route_diff_pooled_lo=plo, route_diff_pooled_hi=phi,
                share_drives_a_lower=float(np.mean(diff < 0)), share_drives_a_higher=float(np.mean(diff > 0)),
                ade_median_a=float(np.median(a.ade)), ade_median_b=float(np.median(b.ade)),
                n_drives_ade=int(fin.sum()), ade_diff_median=amed, ade_diff_lo=alo, ade_diff_hi=ahi)


def unpaired_row(d, mask_a, mask_b, n_boot):
    """Two disjoint sets of windows (different drives): difference of the window-pooled route shares, driver resampling."""
    a, b = d[mask_a], d[mask_b]
    if not len(a) or not len(b):
        return None
    both = pd.concat([a.assign(side_a=1.0), b.assign(side_a=0.0)])
    p, (plo, phi) = _ratio_diff_ci(both.route * both.side_a, both.side_a, both.route * (1 - both.side_a), 1 - both.side_a, both.driver.to_numpy(), n_boot)
    return dict(n_drives=int(both.drive_key.nunique()), n_drivers=int(both.driver.nunique()), n_windows_a=len(a), n_windows_b=len(b),
                route_a=float(a.route.mean()), route_b=float(b.route.mean()), route_diff_pooled=p, route_diff_pooled_lo=plo, route_diff_pooled_hi=phi,
                ade_median_a=float(np.median(a.ade)), ade_median_b=float(np.median(b.ade)))


FIRST, LAST = (lambda d: d["rank"] == 1), (lambda d: (d["rank"] == d.n_in_drive) & (d.n_in_drive >= 2))
MIDDLE = lambda d: (d["rank"] > 1) & (d["rank"] < d.n_in_drive)  # noqa: E731
COMPARISONS = [  # (name, block, role, a, b) as functions of the expected frame; "requested" = the comparison fixed by the work package
    ("first minus later windows, same drives", "paired", "requested", FIRST, lambda d: d["rank"] >= 2),
    ("first minus second window, same drives", "paired", "exploratory", FIRST, lambda d: d["rank"] == 2),
    ("first minus last window, same drives", "paired", "exploratory", FIRST, LAST),
    ("first minus middle windows, same drives", "paired", "exploratory", FIRST, MIDDLE),
    ("last minus middle windows, same drives", "paired", "exploratory", LAST, MIDDLE),
    ("first windows: drives with one window minus drives with two or more", "unpaired", "exploratory",
     lambda d: (d["rank"] == 1) & (d.n_in_drive == 1), lambda d: (d["rank"] == 1) & (d.n_in_drive >= 2)),
]
COVARIATES = [("nodes_per_km2", "median_road_density_nodes_per_km2"), ("n_turns", "median_reference_turns"), ("turns_per_km", "median_reference_turns_per_km"),
              ("mean_speed_kmh", "median_mean_speed_kmh"), ("start_speed_kmh", "median_start_speed_kmh"), ("moving_frac", "median_moving_share"),
              ("path_len_km", "median_path_length_km"), ("anchor_bearing_acc_deg", "median_start_bearing_accuracy_deg"), ("ref_frac", "median_reference_coverage"),
              ("max_r_km", "median_max_distance_from_start_km"), ("start_min", "median_start_min_since_first_fix")]
COV_SETS = "same-drive sets"


def covariate_rows(pos):
    """Descriptive covariates of the eligible map-ready five-minute windows per group and bin (method independent)."""
    p = pos.assign(path_len_km=pos.path_len_m / 1000.0, max_r_km=pos.max_r_m / 1000.0)
    time_edges = {lab: (lo, hi) for lo, hi, lab in TIME_BINS}
    rows = []
    for group in GROUPS + [BOTH]:
        d = p if group == BOTH else p[p.fold == group]
        sets = [(S_ALL, "all", np.ones(len(d), dtype=bool))] + bin_masks(d)
        sets += [(COV_SETS, "later, drives with two or more windows", (d["rank"] >= 2))]     # the b side of the requested comparison
        for subset, level, mask in sets:
            g = d[np.asarray(mask)]
            if not len(g):
                continue
            row = dict(block="covariates", group=group, subset=subset, level=level, n_windows=len(g), n_drives=int(g.drive_key.nunique()), n_drivers=int(g.driver.nunique()))
            for col, name in COVARIATES:
                row[name] = float(g[col].median()) if g[col].notna().any() else np.nan
            for tag, flag in ((ID_LOGGED, "platform_unseen"), (ID_MERGED, "platform_unseen_merged")):
                row[f"n_windows_platform_not_in_train_{tag}"] = int(g[flag].sum())
                row[f"share_windows_platform_not_in_train_{tag}"] = float(g[flag].mean())
            row["median_windows_in_drive"] = float(g.n_in_drive.median())
            row["n_windows_first_tile_of_drive"] = int((g.k == 0).sum())
            row["share_windows_first_tile_of_drive"] = float((g.k == 0).mean())
            # how the start-time bins relate to the tiling: windows that start on or within 2 s after a multiple of five
            # minutes (a bin edge), and, for a start-time bin, windows whose tile index k (taken at 5 k minutes) lies in the bin
            row["n_windows_start_within_2s_after_multiple_of_5min"] = int((np.mod(60.0 * g.start_min + 1e-6, 300.0) < 2.0 + 1e-6).sum())
            if level in time_edges and subset in (S_TIME, S_TIME_ALT):
                lo, hi = time_edges[level]
                row["n_windows_tile_index_in_bin"] = int(((5.0 * g.k >= lo) & (5.0 * g.k < hi)).sum())
            rows.append(row)
    return rows


def pairs_table(man, pos, ep, n_boot):
    rows = []
    for key in PAIR_METHODS:
        stem, proto, _, _ = ROW[key]
        for group in GROUPS + [BOTH]:
            d = expected_frame(man, pos, ep, key, group)
            for name, kind, role, fa, fb in COMPARISONS:
                r = (paired_row if kind == "paired" else unpaired_row)(d, fa(d), fb(d), n_boot)
                if r is not None:
                    rows.append(dict(block=kind, role=role, key=key, method=LABEL[key], stem=stem, protocol=proto, group=group, comparison=name, **r))
    t = pd.DataFrame(rows + covariate_rows(pos))
    t.to_csv(os.path.join(OUT, "window_position_pairs.csv"), index=False, float_format=FLOAT_FMT)
    return t


# ---------------------------------------------------------------- reproduction checks
def published_macros():
    """Numeric \\newcommand values of the ICDE paper's generated number file (empty when the file is absent)."""
    f = os.path.join(paths.GPS_DIR, "paper_icde", "macros_numbers.tex")
    out = {}
    if os.path.exists(f):
        with open(f) as fh:
            for line in fh:
                m = re.match(r"\\newcommand\{\\(\w+)\}\{(.*)\}\s*$", line)
                if m:
                    try:
                        out[m.group(1)] = float(m.group(2).replace("{,}", ""))
                    except ValueError:
                        pass
    return out


def reproduction_checks(man, pos, ep, eg, wp, n_boot, train_platforms):
    """Checks against the published tables and internal consistency checks (for the latter `published` holds the expected
    value); returns a frame (check, group, key, quantity, published, here, abs_diff, ok)."""
    rows = []

    def add(check, group, key, quantity, published, here, tol):
        p, h = float(published), float(here)
        # an infinite median ADE (most windows without output, the CAN-Trace area row) and its undefined interval bounds
        # agree when both sides have them; abs(inf - inf) would be NaN
        same_undefined = (np.isnan(p) and np.isnan(h)) or (np.isinf(p) and p == h)
        diff = 0.0 if same_undefined else abs(p - h)
        rows.append(dict(check=check, group=group, key=key, quantity=quantity, published=p, here=h, abs_diff=diff, ok=bool(diff <= tol)))

    mb = pd.read_csv(os.path.join(ICDE_TABLES, "main_board.csv"))
    mb = mb[mb.win == WIN]
    allw = wp[(wp.subset == S_ALL) & (wp.weighting == W_WINDOW)]
    for _, r in allw[allw.group.isin(GROUPS)].iterrows():
        p = mb[(mb.key == r.key) & (mb.fold == r.group)]
        if p.empty:
            continue
        p = p.iloc[0]
        for q_pub, q_here, tol in (("n_expected", "n_windows", 0), ("n_fail", "n_fail", 0), ("n_drivers", "n_drivers", 0), ("route_ok", "route_share", 1e-9),
                                   ("ade_median", "ade_median", 1e-6), ("ade_lo", "ade_lo", 1e-6), ("ade_hi", "ade_hi", 1e-6)):
            add("A all windows vs main_board.csv", r.group, r.key, q_pub, p[q_pub], r[q_here], tol)
    # B: the first windows are the agent cohort, and the beam row of the agent table is reproduced
    cohort = pd.read_csv(os.path.join(paths.MANIFESTS, "icde_agent_cohort.csv"), usecols=["episode_id", "fold"])
    first = pos[pos["rank"] == 1]
    for g in GROUPS:
        a, b = set(cohort.episode_id[cohort.fold == g]), set(first.episode_id[first.fold == g])
        add("B first windows vs icde_agent_cohort.csv", g, "", "windows in cohort", len(a), len(b), 0)
        add("B first windows vs icde_agent_cohort.csv", g, "", "windows not shared", 0, len(a ^ b), 0)
    ag = pd.read_csv(os.path.join(ICDE_TABLES, "agent_w05.csv"))
    ag = ag[ag.row == "beam"]
    fw = wp[(wp.subset == S_FIRST) & (wp.key == "beam")]
    for g in GROUPS:
        p, r = ag[ag.fold == g], fw[fw.group == g]
        if p.empty or r.empty:
            continue
        p, r = p.iloc[0], r.iloc[0]
        add("B beam on first windows vs agent_w05.csv", g, "beam", "n", p["n"], r.n_windows, 0)
        add("B beam on first windows vs agent_w05.csv", g, "beam", "n_drivers", p.n_drivers, r.n_drivers, 0)
        for q_pub, q_here in (("route_pct", "route_share"), ("route_lo", "route_lo"), ("route_hi", "route_hi")):
            add("B beam on first windows vs agent_w05.csv", g, "beam", q_pub, p[q_pub], 100 * r[q_here], 1e-6)
        add("B beam on first windows vs agent_w05.csv", g, "beam", "ade_median", p.ade_median, r.ade_median, 1e-6)
        # the agent table's ADE interval uses stats.seed_median (nearest-rank bounds): recomputed that way for the check only
        d = expected_frame(man, pos, ep, "beam", g)
        d = d[d["rank"] == 1]
        _, (lo, hi) = stats.seed_median(d.ade.to_numpy()[None], d.driver.to_numpy(), n_boot)
        add("B beam on first windows vs agent_w05.csv", g, "beam", "ade_lo (seed_median bounds)", p.ade_lo, lo, 1e-6)
        add("B beam on first windows vs agent_w05.csv", g, "beam", "ade_hi (seed_median bounds)", p.ade_hi, hi, 1e-6)
    # C: the bins partition the expected windows and their weighted shares give back the all-windows share
    for (key, group), g in wp[wp.weighting == W_WINDOW].groupby(["key", "group"]):
        a = g[g.subset == S_ALL].iloc[0]
        for subset in (S_POS, S_TIME, S_ENDS, S_TIME_ALT):
            s = g[g.subset == subset]
            add("C bins partition the windows", group, key, f"n_windows ({subset})", a.n_windows, s.n_windows.sum(), 0)
            add("C bins partition the windows", group, key, f"route_share ({subset})", a.route_share, (s.route_share * s.n_windows).sum() / s.n_windows.sum(), 1e-9)
    # D: platform stratum of the failure analysis (five-minute windows of both groups whose platform is not in train,
    # names as logged: the published stratum compares the raw strings)
    t7 = os.path.join(ICDE_TABLES, "T7c_platform_strata_v11.csv")
    if os.path.exists(t7):
        t7 = pd.read_csv(t7)
        p = t7[(t7.method == "map_pf_steer__G3") & (t7.protocol == "O-M-Hp") & (t7.win == WIN) & (t7.fold == "main") & (t7.level == "unseen")]
        if len(p):
            add("D platform not in train (names as logged) vs T7c_platform_strata_v11.csv", BOTH, "pf", "n_episodes", p.iloc[0].n_episodes, int(pos.platform_unseen.sum()), 0)
    # E: the pedal-subset count of eval_groups.csv is the expected count of the published CAN-Trace row
    for g in GROUPS:
        p = mb[(mb.key == "ct") & (mb.fold == g)]
        if len(p):
            add("E pedal subset vs main_board.csv (CAN-Trace row)", g, "ct", "n_expected", p.iloc[0].n_expected, eg[eg.group == g].windows_5min_pedal_subset.iloc[0], 0)
    # G: the group counts against the numbers of the ICDE paper (paper_icde/macros_numbers.tex, read only)
    mac = published_macros()
    for g, tag in zip(GROUPS, ("Test", "FewShot")):
        r = eg[eg.group == g].iloc[0]
        for name, col, tol in ((f"N{tag}Drivers", "drivers", 0), (f"N{tag}Drives", "drives", 0), (f"N{tag}FiveMin", "windows_5min", 0), (f"N{tag}FifteenMin", "windows_15min", 0),
                               (f"N{tag}FullMin", "windows_whole_drive", 0), (f"NPedal{tag}Drives", "n_drives_continuous_accelerator", 0),
                               (f"FullDurMed{tag}", "median_whole_drive_window_min", 0.5)):
            if name in mac:
                add("G group counts vs paper_icde/macros_numbers.tex", g, "", f"{name} ({col})", mac[name], r[col], tol)
    # H: the manifest's platform column against manifests/drive_platform.csv on the held-out drives
    dp = pd.read_csv(os.path.join(paths.MANIFESTS, "drive_platform.csv"), usecols=["driver", "drive", "platform"]).rename(columns={"platform": "platform_dp"})
    x = man.drop_duplicates(["driver", "drive"]).merge(dp, on=["driver", "drive"], how="left")
    add("H platform: manifest vs drive_platform.csv", BOTH, "", "drives with a different or missing platform", 0, int((x.platform != x.platform_dp).sum()), 0)
    # F: the first reference time taken from the manifest against split_drives.csv (they differ by the time compensation only)
    dd = pos.drop_duplicates("drive_key")
    add("F first reference fix: manifest vs split_drives.csv (seconds, tolerance 2 s)", BOTH, "", "largest absolute difference", 0.0,
        float((dd.first_ref_s - dd.first_fix_s).abs().max()), 2.0)
    add("F first reference fix: manifest vs split_drives.csv (seconds, tolerance 2 s)", BOTH, "", "second windows starting before minute 5", 0,
        int(((pos["rank"] >= 2) & (pos.start_min < 5.0 - 1e-6)).sum()), 0)
    # in the tiling clock the first start-time bin is exactly the first tile of the drive (a later tile never starts before minute 5)
    first_bin = (pos.start_min >= TIME_BINS[0][0] - 1e-6) & (pos.start_min < TIME_BINS[0][1] - 1e-6)
    add("F first reference fix: manifest vs split_drives.csv (seconds, tolerance 2 s)", BOTH, "", "windows where 'first start-time bin' and 'first tile of the drive' disagree", 0,
        int((first_bin != (pos.k == 0)).sum()), 0)
    # I: the platform rename table. Merging is one function applied to both sides, so it can only move a drive from "not
    # in train" to "in train"; no target is itself renamed (no chains); no entry is unused; every name is in normal form
    drv = man.drop_duplicates(["driver", "drive"])
    name = "I platform rename table (internal consistency)"
    add(name, BOTH, "", "held-out drives in train as logged but not in train after merging", 0, int((~drv.platform_unseen & drv.platform_unseen_merged).sum()), 0)
    add(name, BOTH, "", "rename targets that are themselves renamed", 0, sum(v in PLATFORM_RENAMES for v in PLATFORM_RENAMES.values()), 0)
    add(name, BOTH, "", "renames whose old name is not in the manifest", 0, len(set(PLATFORM_RENAMES) - train_platforms["names"]), 0)
    add(name, BOTH, "", "renames whose old or new name is not in normal form", 0, sum(platform_norm(x) != x for kv in PLATFORM_RENAMES.items() for x in kv), 0)
    return pd.DataFrame(rows)


def upstream_renames(fingerprints_py):
    """The MIGRATION table of a checkout of the upstream car-interface library (path of its car/fingerprints.py), old
    and new name normalised with platform_norm: {old name: new name}."""
    with open(fingerprints_py) as fh:
        txt = fh.read()
    body = txt[txt.index("MIGRATION = {"):]
    body = body[:body.index("\n}")]
    table = {}
    for old, new in re.findall(r'^\s*"([^"]+)"\s*:\s*[A-Za-z_]+\.([A-Za-z0-9_]+)\s*,', body, flags=re.M):
        old, new = platform_norm(old), platform_norm(new)
        assert table.get(old, new) == new, f"the upstream table maps {old} to two names"
        table[old] = new
    return table


def check_renames(fingerprints_py):
    """Re-derive the rename table from a checkout of the upstream car-interface library (the path of its
    car/fingerprints.py is given on the command line) and compare it with PLATFORM_RENAMES on every platform name of the
    manifest. Prints the result and writes nothing. Returns True when the two agree."""
    table = upstream_renames(fingerprints_py)
    names = pd.read_parquet(os.path.join(paths.MANIFESTS, "episode_manifest_v1.parquet"), columns=["fold", "platform"])
    names = sorted(set(names.platform[names.fold != "supplement"].dropna()))
    derived = {n: table[n] for n in names if table.get(n, n) != n}
    chains = sorted(v for v in derived.values() if table.get(v, v) != v)
    missing = sorted(set(derived) - set(PLATFORM_RENAMES))
    extra = sorted(set(PLATFORM_RENAMES) - set(derived))
    differ = sorted(k for k in set(derived) & set(PLATFORM_RENAMES) if derived[k] != PLATFORM_RENAMES[k])
    print(f"upstream table: {len(table)} entries; platform names in the manifest: {len(names)}; changed by the table: {len(derived)}; embedded renames: {len(PLATFORM_RENAMES)}")
    print(f"missing in PLATFORM_RENAMES: {missing}; not derived from the table: {extra}; different target: {differ}; targets the table renames again: {chains}")
    ok = not (missing or extra or differ or chains)
    print("PLATFORM_RENAMES agrees with the upstream table" if ok else "PLATFORM_RENAMES does NOT agree with the upstream table")
    return ok


# ---------------------------------------------------------------- report
def pct(x, nd=1):
    return f"{100 * x:.{nd}f}"


def pts(x, nd=1):
    return f"{100 * x:+.{nd}f}"


def interval_reading(lo, hi, below="lower", above="higher"):
    """Wording rule: an interval that includes zero is 'no clear evidence'."""
    if hi < 0:
        return below
    if lo > 0:
        return above
    return "no clear evidence of a difference"


def md_table(df, cols, fmt):
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join(fmt[c](r[c]) if c in fmt else str(r[c]) for c in cols) + " |")
    return "\n".join(lines)


def _ade_drives_note(pp):
    """Sentence on how many paired rows lose drives in the ADE column (finite-only rule)."""
    p = pp[pp.block == "paired"]
    short = p[p.n_drives_ade < p.n_drives]
    if short.empty:
        return f"In all {len(p)} paired rows below it uses every drive of the row."
    return (f"In {len(short)} of the {len(p)} paired rows below it uses fewer drives than the row has (up to {int((short.n_drives - short.n_drives_ade).max())} fewer), "
            "so in those rows the ADE column describes a subset of the drives.")


def _first_bin_summary(wp, keys, groups):
    """Over the row keys and groups: number of combinations, in how many the first start-time bin has the lowest route
    share of the bins under the tiling clock and under the clock of split_drives.csv, and the largest absolute change of
    the first-bin share between the two clocks."""
    w = wp[wp.weighting == W_WINDOW]
    first = TIME_BINS[0][2]
    n, low_tile, low_alt, move = 0, 0, 0, 0.0
    for key in keys:
        for group in groups:
            a = w[(w.key == key) & (w.group == group) & (w.subset == S_TIME)].set_index("level").route_share
            b = w[(w.key == key) & (w.group == group) & (w.subset == S_TIME_ALT)].set_index("level").route_share
            if first in a.index and first in b.index:
                n += 1
                low_tile += int(a[first] <= a.min())
                low_alt += int(b[first] <= b.min())
                move = max(move, abs(float(a[first] - b[first])))
    return n, low_tile, low_alt, move


def write_report(run, n_boot, eg, wp, pr, chk):
    """reports/kdd/window_position.md; every number is formatted from the frames written to reports/kdd/tables."""
    keys = list(dict.fromkeys(wp.key))
    groups = GROUPS + [BOTH]
    pp = pr[pr.block.isin(["paired", "unpaired"])]
    cv = pr[pr.block == "covariates"]

    def pick(key, group, subset, level, weighting=W_WINDOW):
        x = wp[(wp.key == key) & (wp.group == group) & (wp.subset == subset) & (wp.level == level) & (wp.weighting == weighting)]
        return x.iloc[0] if len(x) else None

    def cell(r):
        """Share with interval and the number of units behind it: windows, or drives for a drive-weighted row."""
        if r is None:
            return ""
        n = f"{int(r.n_drives)} drives" if r.weighting == W_DRIVE else f"n={int(r.n_windows)}"
        return f"{pct(r.route_share)} [{pct(r.route_lo)}, {pct(r.route_hi)}] ({n})"

    def ade_cell(r):
        return f"{T.fmt_m(r.ade_median)} [{T.fmt_m(r.ade_lo)}, {T.fmt_m(r.ade_hi)}]" if r is not None else ""

    def grid(subset_levels, f=cell):
        """Markdown table: one line per row key and group, one column per (subset, level, weighting, header)."""
        lines = ["| row | group | " + " | ".join(c[3] for c in subset_levels) + " |", "|---|---|" + "---|" * len(subset_levels)]
        for key in keys:
            for group in groups:
                rr = [pick(key, group, s, lv, w) for s, lv, w, _ in subset_levels]
                if any(r is not None for r in rr):
                    lines.append(f"| {key} | {group} | " + " | ".join(f(r) for r in rr) + " |")
        return "\n".join(lines) + "\n"

    def comp(key, group, name):
        x = pp[(pp.key == key) & (pp.group == group) & (pp.comparison == name)]
        return x.iloc[0] if len(x) else None

    def de(r):
        return (f"{pts(r.route_diff_drive_equal)} points, interval {pts(r.route_diff_drive_equal_lo)} to {pts(r.route_diff_drive_equal_hi)} "
                f"({interval_reading(r.route_diff_drive_equal_lo, r.route_diff_drive_equal_hi)})")

    def po(r):
        return f"{pts(r.route_diff_pooled)} points, interval {pts(r.route_diff_pooled_lo)} to {pts(r.route_diff_pooled_hi)} ({interval_reading(r.route_diff_pooled_lo, r.route_diff_pooled_hi)})"

    c_all = cv[(cv.group == BOTH) & (cv.subset == S_ALL)].iloc[0]
    tile_note = (int(cv[(cv.group == BOTH) & (cv.subset == S_TIME)].n_windows_tile_index_in_bin.sum()), int(c_all.n_windows_start_within_2s_after_multiple_of_5min), int(c_all.n_windows))
    L = ["# Window position and the two held-out groups (existing results only)\n"]
    L.append(f"Written by `scripts/kdd_group_tables.py` from run `{run}` (benchmark v1.1), {n_boot} driver resamples, seed as the published tables. "
             "No method was run; no drive or map was loaded. Every number below is formatted from `reports/kdd/tables/eval_groups.csv`, "
             "`window_position.csv` and `window_position_pairs.csv` (section 1 from the script's check frame). The two held-out groups keep their file names `test` and `few_shot_heldout`; "
             f"`{BOTH}` pools them (rows the published tables do not have).\n")
    L.append("Definitions. Route recovered: path recall at 50 m of at least 0.8, as in the published main table; an expected window without output is not recovered and has ADE +inf. "
             "Position: rank of a window among the eligible five-minute windows of its drive that start on the map with every tile present, in time order; no method output is used. "
             "Start time: window start minus the first reference fix of the drive, in the clock that tiles the drive. A drive is tiled from that fix and every tile starts where the previous one ends "
             "(or later, when no valid start point is found at once), so the start-time bins are close to a relabelling of the tile index and are not a second view that is independent of the "
             f"position table: `{TIME_BINS[0][2]}` is exactly the first tile of a drive (check F), {tile_note[0]} of the {tile_note[2]} windows fall into the start-time bin of their tile index "
             f"(tile k taken at 5 k minutes), and {tile_note[1]} windows start on or within 2 s after a multiple of five minutes, that is at a bin edge. "
             "Road density: map nodes within 2 km of the window start, per km2 (`manifests/episode_density_v11.parquet`). "
             "Reference turns: heading changes above 45 degrees within 10 s (`reports/icde/tables/area_check_episodes.csv`). Mean speed: reference path length of the window divided by its duration. "
             "Platform not in train: the platform name of a drive (`manifests/drive_platform.csv`) is compared with the names of the training fold in two ways, as logged and with renamed "
             "platforms merged (section 2 explains the difference). "
             "Row keys: " + "; ".join(f"`{k}` = {d} (`{stem_text(k)}`, {ROW[k][1]})" for k, d in METHODS if k in keys) + ".\n")

    # ---- 1 checks
    L.append("## 1. Reproduction checks\n")
    L.append(f"{int(chk.ok.sum())} of {len(chk)} comparisons agree within tolerance (counts exactly, shares within 1e-9, metres and percentages within 1e-6, check F within 2 s, the rounded median of check G within 0.5 min).\n")
    for name, g in chk.groupby("check", sort=True):
        L.append(f"* **{name}**: {int(g.ok.sum())} of {len(g)} agree, largest absolute difference {g.abs_diff.max():.3g}.")
    bad = chk[~chk.ok]
    if len(bad):
        L.append("\nComparisons that do NOT agree:\n")
        L.append(md_table(bad, ["check", "group", "key", "quantity", "published", "here", "abs_diff"], {"published": lambda v: f"{v:.6g}", "here": lambda v: f"{v:.6g}", "abs_diff": lambda v: f"{v:.3g}"}))
    L.append("\nCheck A, the published five-minute rows (`reports/icde/tables/main_board.csv`) and the same rows recomputed here (route share in percent, median ADE in metres):\n")
    a = chk[chk.check.str.startswith("A ")]
    piv = a.pivot_table(index=["key", "group"], columns="quantity", values=["published", "here"], sort=False)
    lines = ["| row | group | windows (published / here) | failures (published / here) | route % (published / here) | median ADE (published / here) | ADE interval (published / here) |", "|" + "---|" * 7]
    for (key, group), r in piv.iterrows():
        lines.append(f"| {key} | {group} | {r[('published', 'n_expected')]:.0f} / {r[('here', 'n_expected')]:.0f} | {r[('published', 'n_fail')]:.0f} / {r[('here', 'n_fail')]:.0f} | "
                     f"{100 * r[('published', 'route_ok')]:.2f} / {100 * r[('here', 'route_ok')]:.2f} | {r[('published', 'ade_median')]:.2f} / {r[('here', 'ade_median')]:.2f} | "
                     f"[{r[('published', 'ade_lo')]:.2f}, {r[('published', 'ade_hi')]:.2f}] / [{r[('here', 'ade_lo')]:.2f}, {r[('here', 'ade_hi')]:.2f}] |")
    L.append("\n".join(lines))
    c = chk[chk.check.str.startswith("B first")]
    L.append("\nCheck B, the first-window set against `manifests/icde_agent_cohort.csv`: " + "; ".join(
        f"{g}: {int(x[x.quantity == 'windows in cohort'].published.iloc[0])} cohort windows, {int(x[x.quantity == 'windows in cohort'].here.iloc[0])} first windows here, "
        f"{int(x[x.quantity == 'windows not shared'].here.iloc[0])} not shared" for g, x in c.groupby("group", sort=False)) + ". "
        "The beam on these windows against the beam row of `reports/icde/tables/agent_w05.csv` (that table bounds its ADE interval with `stats.seed_median`; "
        "`window_position.csv` uses `stats.median_inf` as the main table does, so its ADE bounds for this row can differ slightly from the agent table):\n")
    b = chk[chk.check.str.startswith("B beam")]
    L.append(md_table(b, ["group", "quantity", "published", "here", "abs_diff"], {"published": lambda v: f"{v:.4f}", "here": lambda v: f"{v:.4f}", "abs_diff": lambda v: f"{v:.2g}"}))
    f_ = chk[chk.check.str.startswith("F ")]
    L.append(f"\nCheck F: the first reference time read from the manifest differs from `split_drives.csv` by at most {f_[f_.quantity == 'largest absolute difference'].here.iloc[0]:.2f} s; "
             f"{int(f_[f_.quantity == 'second windows starting before minute 5'].here.iloc[0])} second or later windows start before minute 5.\n")

    # ---- 2 groups
    L.append("## 2. The two held-out groups (`tables/eval_groups.csv`)\n")
    show = [("drivers", "drivers with an eligible window", "{:.0f}"), ("drives", "drives with an eligible window", "{:.0f}"),
            ("drivers_assigned", "drivers assigned by the split (with or without an eligible window)", "{:.0f}"), ("drives_assigned", "drives assigned by the split", "{:.0f}"),
            ("windows_5min", "eligible five-minute windows", "{:.0f}"), ("windows_5min_map_ready", "of these on the map with every tile present", "{:.0f}"),
            ("drivers_5min", "drivers with an eligible five-minute window", "{:.0f}"), ("drives_5min", "drives with an eligible five-minute window", "{:.0f}"),
            ("windows_15min", "eligible fifteen-minute windows", "{:.0f}"), ("windows_whole_drive", "eligible whole-drive windows", "{:.0f}"),
            (f"share_drives_platform_not_in_train_{ID_MERGED}", "share of drives whose vehicle platform does not occur in the training fold, renamed platforms merged (%)", "pct"),
            (f"share_windows_5min_platform_not_in_train_{ID_MERGED}", "the same share over five-minute windows, renamed platforms merged (%)", "pct"),
            (f"share_drives_platform_not_in_train_{ID_LOGGED}", "share of drives whose platform name as logged does not occur in the training fold (%, overstates: see below)", "pct"),
            (f"share_windows_5min_platform_not_in_train_{ID_LOGGED}", "the same share over five-minute windows, names as logged (%)", "pct"),
            ("share_drives_model_label_not_in_train", "share of drives whose model label does not occur in the training fold (%, third identifier)", "pct"),
            ("median_drive_duration_min", "median drive duration (min, length of the drive's signal table)", "{:.1f}"),
            ("median_reference_span_min", "median span from first to last reference fix (min)", "{:.1f}"),
            ("median_whole_drive_window_min", "median duration of the eligible whole-drive windows (min)", "{:.1f}"),
            ("median_road_density_5min_nodes_per_km2", "median road density at the start of the five-minute windows (nodes per km2)", "{:.0f}"),
            ("n_drives_continuous_accelerator", "drives with a continuous accelerator signal", "{:.0f}"),
            ("share_drives_continuous_accelerator", "share of drives with a continuous accelerator signal (%)", "pct"),
            ("median_drives_per_driver", "median number of drives per driver", "{:.1f}"),
            ("max_drives_per_driver", "largest number of drives of one driver", "{:.0f}"),
            ("share_drives_from_top5_drivers", "share of drives from the five drivers with most drives (%)", "pct"),
            ("median_windows_5min_per_drive", "median eligible five-minute windows per drive", "{:.1f}"),
            ("max_windows_5min_per_drive", "largest number of eligible five-minute windows in one drive", "{:.0f}"),
            ("share_drives_one_window_5min", "share of drives with a single eligible five-minute window (%)", "pct"),
            ("share_windows_5min_from_top_tenth_of_drives", "share of five-minute windows from the tenth of the drives with most windows (%)", "pct"),
            ("share_windows_5min_from_top5_drivers", "share of five-minute windows from the five drivers with most windows (%)", "pct")]
    lines = ["| statistic | " + " | ".join(eg.group) + " |", "|---|" + "---|" * len(eg)]
    for col, name, f in show:
        lines.append(f"| {name} | " + " | ".join(pct(v) if f == "pct" else f.format(v) for v in eg[col]) + " |")
    L.append("\n".join(lines))
    L.append("\nDrive-level statistics (platform, duration, accelerator, drives per driver) are taken over the drives with at least one eligible window of any class, "
             "the base of the drive counts in the ICDE paper (check G). The table describes how the two groups differ in composition; it does not say why, and it carries no location column.\n")
    moved = {g: int(eg[eg.group == g][f"n_drives_platform_not_in_train_{ID_LOGGED}"].iloc[0] - eg[eg.group == g][f"n_drives_platform_not_in_train_{ID_MERGED}"].iloc[0]) for g in GROUPS}
    stratum = {tag: int(cv[(cv.group == BOTH) & (cv.subset == S_ALL)].iloc[0][f"n_windows_platform_not_in_train_{tag}"]) for tag in (ID_LOGGED, ID_MERGED)}
    share_cols = [f"share_drives_platform_not_in_train_{ID_MERGED}", f"share_drives_platform_not_in_train_{ID_LOGGED}", "share_drives_model_label_not_in_train"]
    test_higher = [float(eg[eg.group == GROUPS[0]][c].iloc[0]) > float(eg[eg.group == GROUPS[1]][c].iloc[0]) for c in share_cols]
    L.append("Platform names, a caveat. The platform of a drive is its name in `manifests/drive_platform.csv`, and one platform can occur there under an older and a newer name. Compared as logged, "
             "an older name counts as a platform that the training fold does not have even when the training fold has the same platform under its newer name. "
             "With renamed platforms merged, every older name is first replaced by the current name that the migration table of the upstream car-interface library gives for it "
             f"(`PLATFORM_RENAMES` in the script: {len(PLATFORM_RENAMES)} names of the manifest; the upstream table also folds some variants of a platform, for example a hybrid and a non-hybrid entry, "
             "into one name). This moves " + " and ".join(f"{moved[g]} drives of `{g}`" for g in GROUPS) + " from not in train to in train and no drive the other way (check I); the distinct platform "
             "names of the eligible drives go from " + " and ".join(f"{int(eg[eg.group == g][f'platforms_{ID_LOGGED}'].iloc[0])} to {int(eg[eg.group == g][f'platforms_{ID_MERGED}'].iloc[0])} (`{g}`)" for g in GROUPS)
             + ". By that table the as-logged share therefore overstates the drives on a platform that does not occur in the training fold, and it should not be quoted as that share. "
             "The published platform stratum (`reports/icde/tables/T7c_platform_strata_v11.csv`, check D) compares the names as logged: over the eligible map-ready five-minute windows of both groups "
             f"the stratum of platforms not in train holds {stratum[ID_LOGGED]} windows as logged and {stratum[ID_MERGED]} with renamed platforms merged. "
             "Names that the upstream table does not list stay separate, so the merged share can still count a renamed platform as not in train, and through the folded variants it treats a variant "
             "as in train when a sibling variant is; neither reading is an exact count. "
             "The model label (`model_canon` column of the manifest) is given as a third identifier for comparison only. "
             + (f"In all three readings the share of drives is higher in `{GROUPS[0]}` than in `{GROUPS[1]}`. " if all(test_higher) else
                f"The three readings do not agree on which group has the higher share of drives ({sum(test_higher)} of {len(test_higher)} put `{GROUPS[0]}` higher). ")
             + "Which identifier the paper uses, and whether the published stratum needs a note, is a decision for the owner.\n")

    # ---- 3 position
    L.append("## 3. Route recovery by weighting and by window position (`tables/window_position.csv`)\n")
    L.append("Route-recovered share in percent with driver-clustered 95 percent intervals; failures stay in the denominator. The first column is the published weighting. "
             "The count in parentheses is the number of units behind the share: windows (`n=`), or drives in the column that weights drives equally "
             "(a mean over drives of the drive's own share; the windows behind it are those of the first column).\n")
    L.append(grid([(S_ALL, "all", W_WINDOW, "all windows"), (S_ALL, "all", W_DRIVE, "all windows, drives weighted equally"), (S_FIRST, "first", W_WINDOW, "first eligible window of each drive")]))
    L.append("By position in the drive:\n")
    L.append(grid([(S_POS, b[2], W_WINDOW, b[2]) for b in POS_BINS]))
    L.append(f"By start time since the first reference fix of the drive (`{TIME_BINS[0][2]}` is exactly the first tile of the drive; as the definitions say, this table is close to a relabelling "
             "of the tile index and is not independent of the position table above):\n")
    L.append(grid([(S_TIME, b[2], W_WINDOW, b[2]) for b in TIME_BINS]))
    t0 = TIME_BINS[0][2]
    ca = cv[(cv.group == BOTH) & (cv.level == t0)].set_index("subset")
    if {S_TIME, S_TIME_ALT} <= set(ca.index):
        tile, alt = ca.loc[S_TIME], ca.loc[S_TIME_ALT]
        f_ = chk[chk.check.str.startswith("F ") & (chk.quantity == "largest absolute difference")]
        L.append(f"Sensitivity of the first bin to the clock. Because many windows start on or just after a bin edge, the bin of a window depends on the clock. The table above uses the clock that tiles "
                 f"the drive: its `{t0}` bin holds {int(tile.n_windows)} windows of the two groups, "
                 f"{'all' if int(tile.n_windows_first_tile_of_drive) == int(tile.n_windows) else int(tile.n_windows_first_tile_of_drive)} of them the first tile of their drive. "
                 f"Measured from the first fix time of `manifests/split_drives.csv` instead (it differs by at most {f_.here.iloc[0]:.2f} s, check F; first bin open below), the bin holds "
                 f"{int(alt.n_windows)} windows, of which {int(alt.n_windows - alt.n_windows_first_tile_of_drive)} are not the first tile of their drive. "
                 f"The `{t0}` share under the two clocks (the other bins are in `window_position.csv`, subset `{S_TIME_ALT}`):\n")
        L.append(grid([(S_TIME, t0, W_WINDOW, f"{t0}, tiling clock (table above)"), (S_TIME_ALT, t0, W_WINDOW, f"{t0}, clock of split_drives.csv")]))
        n_rows, low_tile, low_alt, max_move = _first_bin_summary(wp, keys, groups)
        L.append(f"Over the {n_rows} row and group combinations the `{t0}` share moves by at most {100 * max_move:.1f} points between the two clocks; it is the lowest of the four bins in "
                 f"{low_tile} combinations under the tiling clock and in {low_alt} under the other clock. The tiling clock is the one the benchmark tiles from, so its bins are the ones to quote; "
                 "the comparison shows that the first-bin share depends on a shift of the clock by a second or two.\n")
    L.append("By position counted from both ends of the drive (an addition to the requested bins: it separates the last window of a drive from the windows in between):\n")
    L.append(grid([(S_ENDS, lv, W_WINDOW, lv) for lv in END_LEVELS]))
    L.append("Median ADE in metres with driver-clustered 95 percent intervals (window-weighted; failures count as +inf):\n")
    L.append(grid([(S_ALL, "all", W_WINDOW, "all windows")] + [(S_POS, b[2], W_WINDOW, b[2]) for b in POS_BINS], ade_cell))

    # ---- 4 pairs
    L.append("## 4. First windows against later windows of the same drives (`tables/window_position_pairs.csv`)\n")
    L.append("Differences in percentage points of route recovery (a minus b). `drive-equal`: mean over drives of the drive's own difference, every drive counted once; `pooled`: difference of the two "
             "window-pooled shares, so drives with many later windows weigh more. Intervals resample drivers. The first comparison is the one requested for this analysis; the others are exploratory "
             "and were added after seeing the position table. In the route columns a failure counts as not recovered and every drive stays in. "
             "ADE: median over drives of the drive's own difference of failure-aware median ADE. That difference is undefined for a drive whose median on either side is +inf "
             "(at least half of the windows on that side have no output), so this one column is taken over the drives where both medians are finite, as `cantraj.stats.paired` does; "
             "the number of drives behind it is printed in the column (`n_drives_ade` in the CSV) and is to be compared with the drive count of the row. " + _ade_drives_note(pp) + "\n")
    lines = ["| row | group | comparison | role | drives (drivers) | windows a / b | route a / b (%) | difference, drive-equal | difference, pooled | ADE difference (m), drives used |", "|" + "---|" * 10]
    for _, r in pp.iterrows():
        d1 = f"{pts(r.route_diff_drive_equal)} [{pts(r.route_diff_drive_equal_lo)}, {pts(r.route_diff_drive_equal_hi)}]" if np.isfinite(r.route_diff_drive_equal) else "n/a (different drives)"
        ad = (f"{r.ade_diff_median:+.1f} [{r.ade_diff_lo:+.1f}, {r.ade_diff_hi:+.1f}], {int(r.n_drives_ade)} of {int(r.n_drives)} drives" if np.isfinite(r.ade_diff_median)
              else f"n/a, 0 of {int(r.n_drives)} drives" if r.block == "paired" else "n/a")
        lines.append(f"| {r.key} | {r.group} | {r.comparison} | {r.role} | {int(r.n_drives)} ({int(r.n_drivers)}) | {int(r.n_windows_a)} / {int(r.n_windows_b)} | {pct(r.route_a)} / {pct(r.route_b)} | {d1} | "
                     f"{pts(r.route_diff_pooled)} [{pts(r.route_diff_pooled_lo)}, {pts(r.route_diff_pooled_hi)}] | {ad} |")
    L.append("\n".join(lines) + "\n")
    L.append("What differs between the bins (medians over the eligible map-ready five-minute windows; method independent):\n")
    cc = [("median_road_density_nodes_per_km2", "road density (nodes per km2)", "{:.0f}"), ("median_reference_turns", "reference turns", "{:.0f}"),
          ("median_reference_turns_per_km", "turns per km", "{:.2f}"), ("median_mean_speed_kmh", "mean speed (km/h)", "{:.1f}"),
          ("median_start_speed_kmh", "speed at start (km/h)", "{:.1f}"), ("median_moving_share", "moving share", "{:.2f}"), ("median_path_length_km", "path length (km)", "{:.2f}"),
          ("median_start_bearing_accuracy_deg", "bearing accuracy at start (deg)", "{:.2f}"), ("median_reference_coverage", "reference coverage", "{:.2f}"),
          ("median_start_min_since_first_fix", "start (min)", "{:.1f}"), ("median_windows_in_drive", "windows in the drive", "{:.0f}"),
          (f"share_windows_platform_not_in_train_{ID_MERGED}", "platform not in train, renames merged (%)", "pct"),
          (f"share_windows_platform_not_in_train_{ID_LOGGED}", "platform name as logged not in train (%)", "pct")]
    lines = ["| group | subset | level | windows | drives | " + " | ".join(c[1] for c in cc) + " |", "|---|---|---|---|---|" + "---|" * len(cc)]
    for _, r in cv.iterrows():
        lines.append(f"| {r.group} | {r.subset} | {r.level} | {int(r.n_windows)} | {int(r.n_drives)} | " + " | ".join(
            ("n/a" if not np.isfinite(r[c]) else pct(r[c]) if f == "pct" else f.format(r[c])) for c, _, f in cc) + " |")
    L.append("\n".join(lines) + "\n")

    # ---- 5 reading
    L.append("## 5. What the tables show (associations, not causes)\n")
    L.append("Weighting.\n")
    for group in GROUPS:
        a, dq, f = pick("beam", group, S_ALL, "all"), pick("beam", group, S_ALL, "all", W_DRIVE), pick("beam", group, S_FIRST, "first")
        g = eg[eg.group == group].iloc[0]
        L.append(f"* `{group}`, offline beam with steering: {pct(a.route_share)} percent of all {int(a.n_windows)} five-minute windows are route-recovered (the published number), "
                 f"{pct(dq.route_share)} percent when each of the {int(dq.n_drives)} drives counts once (interval {pct(dq.route_lo)} to {pct(dq.route_hi)}), and {pct(f.route_share)} percent of the "
                 f"{int(f.n_windows)} first windows (interval {pct(f.route_lo)} to {pct(f.route_hi)}). The windows are concentrated: the tenth of the drives with most windows holds "
                 f"{pct(g.share_windows_5min_from_top_tenth_of_drives)} percent of them (one drive has {int(g.max_windows_5min_per_drive)}) and the five drivers with most windows hold "
                 f"{pct(g.share_windows_5min_from_top5_drivers)} percent, while {pct(g.share_drives_one_window_5min)} percent of the drives have a single window.")
    L.append("\nFirst window against later windows of the same drives (the requested comparison).\n")
    for key in PAIR_METHODS:
        for group in groups:
            r = comp(key, group, COMPARISONS[0][0])
            if r is not None:
                L.append(f"* `{key}`, `{group}` ({int(r.n_drives)} drives with two or more windows, {int(r.n_drivers)} drivers): first windows {pct(r.route_a)} percent, later windows {pct(r.route_b)} percent; "
                         f"drive-equal difference {de(r)}; pooled difference {po(r)}.")
    L.append("\nBoth ends of a drive against the windows in between (exploratory).\n")
    for key in PAIR_METHODS:
        for group in groups:
            lv = [pick(key, group, S_ENDS, x) for x in END_LEVELS]
            fm, lm, fl = comp(key, group, COMPARISONS[3][0]), comp(key, group, COMPARISONS[4][0]), comp(key, group, COMPARISONS[2][0])
            if any(x is None for x in lv + [fm, lm, fl]):
                continue
            L.append(f"* `{key}`, `{group}`: first windows {pct(lv[1].route_share)} percent, middle windows {pct(lv[2].route_share)} percent, last windows {pct(lv[3].route_share)} percent "
                     f"(drives with two or more windows), only windows {pct(lv[0].route_share)} percent. Same drives, drive-equal: first minus middle {de(fm)}; last minus middle {de(lm)}; "
                     f"first minus last {de(fl)}.")
    L.append("\nDrives with a single window (exploratory).\n")
    for group in groups:
        r = comp("beam", group, COMPARISONS[5][0])
        if r is not None:
            L.append(f"* `beam`, `{group}`, first windows only, drives with one window ({int(r.n_windows_a)}) against drives with two or more ({int(r.n_windows_b)}): "
                     f"{pct(r.route_a)} against {pct(r.route_b)} percent; difference {po(r)}.")
    L.append("\nWhat differs between the bins.\n")
    for group in groups:
        c = cv[(cv.group == group) & (cv.subset == S_ENDS)].set_index("level")
        p1 = cv[(cv.group == group) & (cv.subset == S_POS)].set_index("level")
        if set(END_LEVELS[1:]) <= set(c.index) and "first" in p1.index:
            x = [c.loc[k] for k in END_LEVELS[1:]]
            L.append(f"* `{group}`: first, middle and last windows of drives with two or more windows have a median road density of "
                     + ", ".join(f"{v.median_road_density_nodes_per_km2:.0f}" for v in x) + " nodes per km2, " + ", ".join(f"{v.median_reference_turns:.0f}" for v in x)
                     + " reference turns and a mean speed of " + ", ".join(f"{v.median_mean_speed_kmh:.0f}" for v in x) + " km/h. "
                     f"{pct(p1.loc['first'].share_windows_first_tile_of_drive)} percent of the first eligible windows are also the first tile of their drive.")
    L.append("\nReading.\n")

    def tally(name, lo="route_diff_drive_equal_lo", hi="route_diff_drive_equal_hi"):
        rs = [r for r in (comp(k, g, name) for k in PAIR_METHODS for g in groups) if r is not None and np.isfinite(r[lo])]
        return sum(r[hi] < 0 for r in rs), sum(r[lo] > 0 for r in rs), len(rs)

    def tally_text(name, **kw):
        below, above, n = tally(name, **kw)
        return f"below zero in {below} of {n}" + (f", above zero in {above}" if above else "")

    L.append("* The gap between the published all-windows share and the first-window share goes together with two things. Weighting: windows that are neither the first nor the last of their "
             "drive make up " + " and ".join(f"{pct(pick('beam', g, S_ENDS, END_LEVELS[2]).n_windows / pick('beam', g, S_ALL, 'all').n_windows)} percent ({g})" for g in GROUPS)
             + " of the all-windows set, and few drives and drivers supply most windows (numbers above). Kind of window: over the beam and filter rows and the three group columns (the two groups and their pool, "
             f"which are not independent), the drive-equal interval lies {tally_text(COMPARISONS[3][0])} combinations for first minus middle windows, "
             f"{tally_text(COMPARISONS[4][0])} for last minus middle windows and {tally_text(COMPARISONS[2][0])} for first minus last windows; "
             "where it includes zero there is no clear evidence of a difference.")
    ends_differ = []
    for group in GROUPS:
        c = cv[(cv.group == group) & (cv.subset == S_ENDS)].set_index("level")
        if set(END_LEVELS[1:]) <= set(c.index):
            f1, mid, last = (c.loc[k] for k in END_LEVELS[1:])
            ends_differ.append(all(e.median_road_density_nodes_per_km2 > mid.median_road_density_nodes_per_km2 and e.median_reference_turns > mid.median_reference_turns
                                   and e.median_mean_speed_kmh < mid.median_mean_speed_kmh for e in (f1, last)))
    if ends_differ and all(ends_differ):
        L.append("* In both groups the first and the last windows of a drive have a denser road network around the start, more reference turns and a lower mean speed than the windows in between "
                 "(medians above). These covariates change together with position and with drive length, so the tables describe where recovery is lower; they cannot say which covariate, "
                 "if any, accounts for it.")
    else:
        L.append("* The covariate medians above do not order the first, middle and last windows the same way in both groups; the tables describe where recovery is lower and cannot say "
                 "which covariate, if any, accounts for it.")
    L.append("* Where an interval includes zero the row is reported as no clear evidence of a difference; the drive-equal and the pooled difference answer different questions "
             "(a typical drive against the window-weighted set) and need not agree. The exploratory comparisons were not fixed in advance and are not corrected for multiplicity.")
    below, above, n = tally(COMPARISONS[0][0], lo="ade_diff_lo", hi="ade_diff_hi")
    L.append(f"* The paired difference of a drive's median ADE between its first and its later windows has an interval that includes zero in {n - below - above} of {n} row and group combinations "
             "(ADE column of section 4), so where that holds there is no clear evidence that the typical error of a drive differs with position; the position pattern is seen in the share of "
             "windows that miss the route criterion.\n")

    # ---- 6 caption
    L.append("## 6. Suggested caption wording\n")
    a = {g: pick("beam", g, S_ALL, "all") for g in GROUPS}
    f = {g: pick("beam", g, S_FIRST, "first") for g in GROUPS}
    dq = {g: pick("beam", g, S_ALL, "all", W_DRIVE) for g in GROUPS}
    L.append("One sentence for the caption of the main five-minute table (numbers filled from `window_position.csv`; `test` and `few-shot` stand for the paper's names of the two groups):\n")
    L.append("> Every eligible five-minute window counts once, so a long drive contributes many windows; with one window per drive (its first eligible window, the cohort of the "
             f"agent study) the map beam with steering recovers the route in {pct(f['test'].route_share, 0)} percent (test) and {pct(f['few_shot_heldout'].route_share, 0)} percent (few-shot) "
             f"of the windows, against {pct(a['test'].route_share, 0)} and {pct(a['few_shot_heldout'].route_share, 0)} percent over all windows.\n")
    L.append("Variant that keeps every window and weights drives equally:\n")
    L.append("> Every eligible five-minute window counts once, so a long drive contributes many windows; when every drive counts once the map beam with steering recovers the route in "
             f"{pct(dq['test'].route_share, 0)} percent (test) and {pct(dq['few_shot_heldout'].route_share, 0)} percent (few-shot) of a drive's windows on average, against "
             f"{pct(a['test'].route_share, 0)} and {pct(a['few_shot_heldout'].route_share, 0)} percent over all windows.\n")
    with open(os.path.join(KDD, "window_position.md"), "w") as fh:
        fh.write("\n".join(L) + "\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", default="icde_v11")
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--check-renames", metavar="FINGERPRINTS_PY", help="verify PLATFORM_RENAMES against this car/fingerprints.py of the upstream library and exit (nothing is written)")
    ap.add_argument("--out-dir", help="write the three CSV files and window_position.md to this directory instead of reports/kdd (for comparisons)")
    args = ap.parse_args()
    global OUT, KDD
    if args.check_renames:
        raise SystemExit(0 if check_renames(args.check_renames) else 1)
    if args.out_dir:
        OUT = KDD = args.out_dir
    os.makedirs(OUT, exist_ok=True)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 40)
    man, train_platforms = load_manifest()
    assert not (man.fold == "supplement").any() and not man.driver.isin([f"driver_{i}" for i in range(461, 475)]).any()   # the supplement never enters
    sd = split_drives()
    pos = position_frame(man, sd)
    pos_nomap = position_frame(man, sd, map_only=False)          # positions of the rows without a map
    ep = load_scores(args.run, {s for k, _ in METHODS for s in stems_of(k)})
    eg = eval_groups_table(man, train_platforms, sd)
    wp = window_position_table(man, pos, ep, args.n_boot, pos_nomap)
    pr = pairs_table(man, pos, ep, args.n_boot)
    chk = reproduction_checks(man, pos, ep, eg, wp, args.n_boot, train_platforms)
    print(chk.groupby("check").agg(n=("ok", "size"), ok=("ok", "sum"), max_abs_diff=("abs_diff", "max")).to_string())
    write_report(args.run, args.n_boot, eg, wp, pr, chk)
    if not chk.ok.all():
        print(chk[~chk.ok].to_string())
        raise SystemExit("reproduction checks failed: see the rows above and reports/kdd/window_position.md")
    print(f"written eval_groups.csv ({len(eg)} rows), window_position.csv ({len(wp)} rows), window_position_pairs.csv ({len(pr)} rows) in {OUT} and window_position.md in {KDD}")


if __name__ == "__main__":
    main()
