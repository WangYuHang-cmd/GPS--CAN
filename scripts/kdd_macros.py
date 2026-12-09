#!/usr/bin/env python3
"""LaTeX macros for the numbers that are new in the KDD version (paper_kdd/macros_kdd.tex), one \\newcommand per line, each
with a trailing comment naming the CSV row it comes from. The file complements macros_numbers.tex and never redefines
one of its macros: a name collision stops the script. Nothing else is written.

Structure: GROUPS is a list of (title, prefix, function); each function returns Macro(name, value, source) entries read
from CSV files under reports/. To add the macros of a later experiment, write one more group function and append it.
A Macro may carry two optional fields:
  alias    name of a macro of macros_numbers.tex that is the same quantity; the new macro then expands to that macro
           instead of repeating the number (build() checks that the existing macro has exactly this value)
  relaxed  True lets a value through that is undefined ("nan", "inf", "--") or contains TeX (a backslash, braces other
           than the thousands separator {,}); without it such a value stops the script, so a missing result cannot
           reach the paper unnoticed

Group "dataset statistics" (prefix Ds, from reports/kdd/tables/dataset_stats.csv, run kdd_dataset_stats.py first).
Both populations are named in the macro, there is no unprefixed form:
  \\DsRelease<Name>  the release set (every released drive)
  \\DsBench<Name>    the benchmark set (drives with at least one eligible episode)
Each family is complete: a row of the CSV that already exists as a macro of macros_numbers.tex (note "equals \\N...")
is written as an alias, for example \\DsBenchFoldTestDrivers expands to \\NTestDrivers.
Number formats are those of icde_macros.py: n() for counts, pct() for shares in per cent (share() of kdd_dataset_stats.py
adds decimals where a share would otherwise print as 0 or 100 without being either), fixed decimals otherwise.

Group "held-out groups" (prefix Grp, from reports/kdd/tables/eval_groups.csv, run kdd_group_tables.py first):
  \\Grp<Test|FewShot><Name>  composition of the two held-out groups: drivers, drives and windows per window length,
  platforms that do not occur in the training fold, drive duration, accelerator signal, concentration of drives and
  windows on few drivers. Platform statistics are written with renamed platforms merged only: the as-logged columns of
  the CSV overstate the share and get no macro. Columns that describe one driver or one drive (largest number of
  drives of a driver, largest number of windows of a drive, share of windows of the largest driver) and the model-label
  identifier get no macro either.

Group "weighting and window position" (prefix Pos, from reports/kdd/tables/window_position.csv):
  \\Pos<Beam|Pf><Subset><Test|FewShot|Both><Route|RouteLo|RouteHi|N|Drives>  route-recovered share of the offline
  beam and of the online map particle filter (speed and steering, start heading known, five-minute windows) in per cent
  with the bounds of its driver-clustered 95 percent interval, and the windows and drives behind it. Subsets: All
  (every expected window counts once, the weighting of the main board), DriveEq (the same windows, every drive
  weighted equally), First (the first eligible window of each drive), and by position counted from both ends of a
  drive: OnlyWindow, EndFirst, Middle, EndLast. Both = the two held-out groups pooled.

Group "main board" (prefix Mb, from reports/icde/tables/main_board.csv):
  \\MbNoOut<Row><Test|FewShot>  share of the expected five-minute windows of a row of the trimmed main board for which
  the method gave no output, in per cent, in the format of the table column (rows of scripts/kdd_tables_tex.py).

Groups added on 2026-12-07 (each appended after the groups above, so that no earlier line of the macro file moves):
  \\Pos<Row><DriveEq|First><Test|FewShot><Route|RouteLo|RouteHi>  (window_position.csv) the same two weightings for
      every other row of the trimmed main board (Row = camel case of the row key, as in the \\Res macros: BeamHm,
      BeamNone, OpdTwo, Dewri, Ep, CtArea, SpyArea, Macro, Dr, PfNone, PfHm, Lineage, PfGru). A row with training seeds
      carries the mean over the seeds of every statistic, interval bounds included; dead reckoning (no map) ranks a
      window among all eligible five-minute windows of its drive.
  \\PosBeamMiddle<Test|FewShot|Both>ShareOfAll  (window_position.csv) middle windows as a share of all expected
      five-minute windows of the beam, in per cent.
  \\PosPair<Beam|Pf><FirstMinusMiddle|LastMinusMiddle|FirstMinusLast><Test|FewShot><RouteDiff|RouteLo|RouteHi|Drives>
      (window_position_pairs.csv) paired difference of route recovery on the same drives, every drive weighted
      equally, in percentage points with the bounds of its driver-clustered interval, and the drives behind it.
  \\SelVsBeam<Test|FewShot><RouteDiff|RouteLo|RouteHi|N|Drivers>  (selection_pairs_w05.csv, scripts/kdd_selection_pairs.py)
      paired difference supervised selector minus beam of route recovery on the cohort of the selection table, in
      percentage points.
  \\Gnss...  (gnss_reference.csv, scripts/kdd_gnss_reference.py) time compensation of the GNSS reference per receiver
      and the horizontal accuracy the receivers report.
  \\Ds<Release|Bench>PlatformsMerged  (platform_counts.csv, scripts/kdd_platform_counts.py) vehicle platforms with
      renamed platforms merged.

Groups added on 2026-12-07, second round (appended after every group above, so that no earlier line of the macro file moves):
  \\PosPair<Beam|Pf>FirstMinusLater<Test|FewShot><RouteDiff|RouteLo|RouteHi|Drives>  (window_position_pairs.csv, role
      requested) the paired comparison fixed before the position table was seen: the first window of a drive minus its
      later windows, on the drives with two or more windows, every drive weighted equally (the metric and the weighting
      were not fixed in advance).
  \\SpVal...  (start_prior_val_selection.csv, written by scripts/kdd_start_tables.py --val) the validation rules of the
      start-prior experiment E1: paired differences of route recovery in percentage points with their driver-clustered
      intervals and the windows gained and lost (rule 1 spacing, rule 2 thinning, rule 3 advance, the check of deviation
      D1, the seed-to-seed noise floors), the timing of the cost pilot of rule 4, and the windows and drivers behind them.
  \\SpFrozen...  (start_prior_frozen.json) frozen values of E1: spacing, largest particle count, and the peak memory of
      the cost pilot (checked against its GNU time record, logs/kdd_dev_pilot_sp5_shrink.time).
  \\PfAdv...  (pf_advance_val.csv, written by scripts/kdd_pf_advance_val.py) the per-edge and the vectorised advance of
      the reference filter on the validation windows, in the configuration of the main-board filter row, and the
      seed-to-seed difference measured without the heading, for comparison.
  The text states the outcome of every rule in words (one point or more, an interval above zero or including zero, no
  capped window); each function stops when a value no longer supports those words.

Groups added on 2026-12-08 (appended after every group above, so that no earlier line of the macro file moves):
  \\SpRes...  results of E1 on the held-out groups (run kdd_start), read from the tables of scripts/kdd_start_tables.py:
      start_prior_w05.csv (five-minute cohort: primary outcome 1 of the lineage read-out in each group and pooled, the
      secondary rows, the counts of windows without output, capped windows and windows with absent tiles, and the
      sensitivity analysis A10), start_prior_w15.csv (fifteen-minute cohort: locked, route and acquisition shares of the
      online read-out, the sensitivity analysis A6, and the lineage read-out as a secondary row),
      start_prior_lock_curve.csv (the lock curves one minute into the window) and
      start_prior_strata.csv (exploratory strata). Names \\SpRes<Five|Fifteen><Lin|Onl|Spd|Beam><Test|FewShot|Both>
      <Exact|ExactPerEdge|TwoFiftyM|OneKm|TwoHalfKm|FiveKm><Stat>: Exact is the exact start decoded with the vectorised
      advance, the comparator of the registered primary comparisons; ExactPerEdge the exact start of benchmark v1.1.
  \\PosPair<Beam|Pf>FirstMinusLater<Test|FewShot><PooledDiff|PooledLo|PooledHi>  (window_position_pairs.csv) the comparison
      fixed before the position table was seen with the windows pooled (a sensitivity weighting).
  \\SpValLargestDriverN  (manifests/icde_agent_val.csv) the largest number of validation windows of one driver.
  As for the groups above, the text states readings in words (intervals below zero or including zero, orderings, counts
  that occur only at one radius); each function stops when a value no longer supports them.

Every macro carries a one-line meaning; the catalogue paper_kdd/MACROS_KDD.md (name, printed value, meaning, source) is
written together with the macro file and checked with it.

    python scripts/kdd_macros.py            write paper_kdd/macros_kdd.tex and paper_kdd/MACROS_KDD.md
    python scripts/kdd_macros.py --check    compare both with the files on disk, write nothing"""
import argparse
import json
import os
import re
import sys
from collections import namedtuple

import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cantraj import paths  # noqa: E402
from icde_macros import camel, n, signed  # noqa: E402  (formatting helpers only; icde_macros.main is never called)
from kdd_dataset_stats import SIGNALS, read_macros, reference_macros_path, share  # noqa: E402

OUT = os.path.join(paths.GPS_DIR, "paper_kdd", "macros_kdd.tex")
CATALOGUE = os.path.join(paths.GPS_DIR, "paper_kdd", "MACROS_KDD.md")
TABLES = os.path.join(paths.REPORTS, "kdd", "tables")
ICDE_TABLES = os.path.join(paths.REPORTS, "icde", "tables")
Macro = namedtuple("Macro", "name value source alias relaxed meaning", defaults=(None, False, None))
UNDEFINED = re.compile(r"(?i)(?<![a-z])(nan|inf|infinity|none|null)(?![a-z])|--")


def dec(d):
    """Fixed decimals, as the f-strings of icde_macros.py."""
    return lambda v: f"{float(v):.{d}f}"


def count(v):
    """n() for a whole number; one decimal for an interpolated quantile of counts (5.5)."""
    v = float(v)
    return n(v) if abs(v - round(v)) < 1e-9 else f"{v:.1f}"


# ---------------------------------------------------------------- group: dataset statistics
FOLD_TAG = {"train": "Train", "val": "Val", "test": "Test", "few_shot_heldout": "FewShot", "unassigned": "Unassigned"}
SIGNAL_TAG = {"speed": "Speed", "steer_angle": "Steer", "pedal_flags": "PedalFlags", "gas_pressed": "AccelFlag", "brake_pressed": "BrakeFlag",
              "accel_pedal": "AccelPedal", "yaw_rate_can": "CanYaw", "imu_50hz": "ImuFiftyHz"}
STATUS_SIGNALS = [key for key, _, cols in SIGNALS if cols and len(cols) == 1]      # signals with the three-status breakdown
RATE_TAG = {"100hz": "HundredHz", "10hz": "TenHz", "mixed": "MixedHz"}
RECEIVER_TAG = {"modem": "Modem", "ublox": "Ublox"}
QUANT_TAG = {"q25": "QTwentyFive", "median": "Median", "q75": "QSeventyFive", "q90": "QNinety", "mean": "Mean"}
# (macro name without prefix, key, format)
DATASET_SPEC = (
    [("Drives", "n_drives", n), ("Drivers", "n_drivers", n), ("TrackHours", "hours_track", n), ("TrackKm", "km_track", n),
     ("DrivesWithWholeDriveEpisode", "n_drives_whole_drive_episode", n),
     ("WholeDriveHours", "hours_whole_drive_episodes", n), ("WholeDriveKm", "km_whole_drive_episodes", n),
     ("Platforms", "n_platforms", n), ("Brands", "n_brands", n),
     # every release drive without a confirmed platform; the paper's \NPlatformUnconfirmedDrives is the part with an episode
     ("PlatformUnconfirmedAllDrives", "platform_unconfirmed.n_drives", n), ("SharePlatformUnconfirmedAllDrives", "platform_unconfirmed.share_drives", share),
     ("PlatformUnconfirmedDrivesWithEpisode", "platform_unconfirmed.n_drives_with_episode", n),
     ("PlatformUnconfirmedDrivesWithoutEpisode", "platform_unconfirmed.n_drives_without_episode", n)]
    + [(f"{tag}DrivesPerDriver", f"drives_per_driver.{q}", dec(1) if q == "mean" else count) for q, tag in QUANT_TAG.items()]
    + [("ShareDriversOneDrive", "drives_per_driver.share_drivers_one_drive", share),
       ("ShareDrivesTopTenDrivers", "drives_per_driver.share_drives_top10_drivers", share),
       ("DrivesPerDriverTopBinFrom", "drives_per_driver.top_bin.from", n), ("DriversInTopBin", "drives_per_driver.top_bin.n_drivers", n),
       ("ShareDriversInTopBin", "drives_per_driver.top_bin.share_drivers", share), ("ShareDrivesInTopBin", "drives_per_driver.top_bin.share_drives", share)]
    + [(f"{tag}Drive{unit}", f"drive_{key}.{q}", dec(0)) for key, unit in (("minutes", "Minutes"), ("km", "Km")) for q, tag in QUANT_TAG.items()]
    + [("ShareDrivesUnderFiveMinutes", "drive_minutes.share_under_5", share), ("ShareDrivesOverSixtyMinutes", "drive_minutes.share_over_60", share)]
    + [(f"{tag}WholeDrive{unit}", f"whole_drive_episode_{key}.{q}", dec(0)) for key, unit in (("minutes", "Minutes"), ("km", "Km")) for q, tag in QUANT_TAG.items()]
    + [("BrandsNamed", "brand.n_named", n), ("BrandShareNamed", "brand.share_named", share), ("BrandsOther", "brand.n_other", n),
       ("BrandsLargerPooled", "brand.n_larger_pooled", n), ("BrandMinDriversToName", "brand.min_drivers_to_name", n),
       ("BrandsUnderMinDrivers", "brand.n_brands_under_min_drivers", n)]
    + [(f"{kind}{tag}", f"receiver.{stat}.{lv}", f) for lv, tag in RECEIVER_TAG.items() for kind, stat, f in (("Drives", "n", n), ("Share", "share", share))]
    + [(f"{kind}{tag}", f"log_rate.{stat}.{lv}", f) for lv, tag in RATE_TAG.items() for kind, stat, f in (("Drives", "n", n), ("Share", "share", share))]
    + [(f"{kind}{tag}", f"signal.{stat}.{sig}", f) for sig, tag in SIGNAL_TAG.items() for kind, stat, f in (("DrivesValid", "n_valid", n), ("ShareValid", "share_valid", share))]
    + [(f"{kind}{status.title()}{SIGNAL_TAG[sig]}", f"signal.{stat}_{status}.{sig}", f) for sig in STATUS_SIGNALS for status in ("undetermined", "unsupported")
       for kind, stat, f in (("Drives", "n", n), ("Share", "share", share))]
    + [(f"Fold{tag}{name}", f"fold.{fold}.{col}", n) for fold, tag in FOLD_TAG.items()
       for name, col in (("Drivers", "n_drivers"), ("Drives", "n_drives"), ("TrackHours", "hours_track"), ("WholeDriveHours", "hours_whole_drive_episodes"),
                         ("DrivesAccelPedal", "n_drives_accel_pedal_valid"))]
)
BRAND_SPEC = (("brand.share.", "BrandShare"), ("brand.share_drivers.", "BrandDriverShare"))   # one macro per row of the brand table: the names follow the data
POP_PREFIX = (("release", "DsRelease"), ("benchmark", "DsBench"))                             # no unprefixed population


# ---- meanings (catalogue only; the macro file does not print them)
POP_TEXT = {"release": "Release set (every released drive)", "benchmark": "Benchmark set (drives with at least one eligible episode)"}
STAT_TEXT = {"q25": "25th percentile", "median": "median", "q75": "75th percentile", "q90": "90th percentile", "mean": "mean"}
FOLD_TEXT = {"train": "training fold", "val": "validation fold", "test": "held-out group test", "few_shot_heldout": "held-out group few-shot",
             "unassigned": "drives that belong to no fold (not used)"}
RATE_TEXT = {"100hz": "at 100 Hz (every segment read from the full log)", "10hz": "at 10 Hz (every segment read from the decimated log)",
             "mixed": "at both rates (segments of both kinds in one drive)"}
RECEIVER_TEXT = {"modem": "the modem receiver", "ublox": "a u-blox receiver"}
STATUS_TEXT = {"undetermined": "undetermined (signal expected but silent, little activity, or a decoder the check does not know; not evidence that the signal is missing)",
               "unsupported": "unsupported (the brand decoder never assigns the field)"}
SIGNAL_TEXT = {key: label for key, label, _ in SIGNALS}
SIGNAL_TEXT["imu_50hz"] = "an inertial sensor at 50 Hz or more (the rate condition alone, not the benchmark signal group G8)"
FOLD_COL_TEXT = {"n_drivers": "number of drivers", "n_drives": "number of drives", "hours_track": "hours of trimmed GNSS track, summed over the drives",
                 "hours_whole_drive_episodes": "hours summed over the eligible whole-drive episodes",
                 "n_drives_accel_pedal_valid": "number of drives with a valid continuous accelerator pedal signal"}
DS_TEXT = {
    "n_drives": "number of drives",
    "n_drivers": "number of drivers",
    "hours_track": "hours of trimmed GNSS track, summed over the drives",
    "km_track": "path length of the trimmed GNSS track in km, summed over the drives",
    "n_drives_whole_drive_episode": "number of drives with an eligible whole-drive episode",
    "hours_whole_drive_episodes": "hours summed over the eligible whole-drive episodes",
    "km_whole_drive_episodes": "path length in km summed over the eligible whole-drive episodes",
    "n_platforms": "number of confirmed vehicle platforms, counted by platform name as logged (an older and a newer name of one platform are not merged)",
    "n_brands": "number of brands of the confirmed platforms (brand: first token of the platform name)",
    "platform_unconfirmed.n_drives": "number of drives whose platform is missing or not confirmed, with or without an episode",
    "platform_unconfirmed.share_drives": "share of drives whose platform is missing or not confirmed, with or without an episode, in per cent",
    "platform_unconfirmed.n_drives_with_episode": "number of drives with an unconfirmed platform that have an episode of the admission class platform_unconfirmed",
    "platform_unconfirmed.n_drives_without_episode": "number of drives with an unconfirmed platform that have no such episode",
    "drives_per_driver.share_drivers_one_drive": "share of drivers with exactly one drive, in per cent",
    "drives_per_driver.share_drives_top10_drivers": "share of drives that come from the ten drivers with the most drives, pooled, in per cent",
    "drives_per_driver.top_bin.from": "lower edge of the open top bin of drives per driver (a number of drives)",
    "drives_per_driver.top_bin.n_drivers": "number of drivers in the open top bin of drives per driver, pooled",
    "drives_per_driver.top_bin.share_drivers": "share of drivers in the open top bin of drives per driver, in per cent",
    "drives_per_driver.top_bin.share_drives": "share of drives that come from the drivers in the open top bin of drives per driver, in per cent",
    "drive_minutes.share_under_5": "share of drives whose trimmed GNSS track is shorter than 5 minutes, in per cent",
    "drive_minutes.share_over_60": "share of drives whose trimmed GNSS track lasts 60 minutes or more, in per cent",
    "brand.n_named": "number of brands that are named (the largest by drives among the brands with enough drivers and no dominant driver)",
    "brand.share_named": "share of drives of the named brands, pooled, in per cent",
    "brand.n_other": "number of brands pooled as other",
    "brand.n_larger_pooled": "number of brands pooled as other although they have more drives than the smallest named brand (they fail the driver rule)",
    "brand.min_drivers_to_name": "smallest number of drivers a brand needs to be named",
    "brand.n_brands_under_min_drivers": "number of brands with fewer drivers than that minimum",
}


def ds_meaning(pop, key):
    """One-line meaning of a row of dataset_stats.csv (population, quantity, unit)."""
    parts = key.split(".")
    if key in DS_TEXT:
        text = DS_TEXT[key]
    elif parts[0] == "drives_per_driver" and parts[1] in STAT_TEXT:
        text = f"drives per driver, {STAT_TEXT[parts[1]]} over the drivers"
    elif parts[0] == "drive_minutes" and parts[1] in STAT_TEXT:
        text = f"drive duration in minutes (length of the trimmed GNSS track), {STAT_TEXT[parts[1]]} over the drives"
    elif parts[0] == "drive_km" and parts[1] in STAT_TEXT:
        text = f"drive length in km (path length of the trimmed GNSS track), {STAT_TEXT[parts[1]]} over the drives"
    elif parts[0] == "whole_drive_episode_minutes" and parts[1] in STAT_TEXT:
        text = f"duration of the eligible whole-drive episodes in minutes, {STAT_TEXT[parts[1]]}"
    elif parts[0] == "whole_drive_episode_km" and parts[1] in STAT_TEXT:
        text = f"path length of the eligible whole-drive episodes in km, {STAT_TEXT[parts[1]]}"
    elif parts[0] == "receiver":
        text = ("number of drives" if parts[1] == "n" else "share of drives, in per cent,") + f" whose GNSS reference comes from {RECEIVER_TEXT[parts[2]]}"
    elif parts[0] == "log_rate":
        text = ("number of drives" if parts[1] == "n" else "share of drives, in per cent,") + f" whose message tables are {RATE_TEXT[parts[2]]}"
    elif parts[0] == "signal":
        kind, _, status = parts[1].partition("_")
        what = "number of drives" if kind == "n" else "share of drives, in per cent,"
        text = (f"{what} on which {SIGNAL_TEXT[parts[2]]} is valid" if status == "valid"
                else f"{what} on which the status of {SIGNAL_TEXT[parts[2]]} is {STATUS_TEXT[status]}")
    elif parts[0] == "fold":
        text = f"{FOLD_TEXT[parts[1]]}: {FOLD_COL_TEXT[parts[2]]}"
    elif parts[0] == "brand" and parts[1] in ("share", "share_drivers"):
        who = "the brands that are not named, pooled" if parts[2] == "other" else f"the brand {parts[2].title()}"
        text = (f"share of drives of {who}, in per cent" if parts[1] == "share" else f"share of drivers with at least one drive of {who}, in per cent")
    else:
        raise AssertionError(f"no meaning rule for the key {key}")
    return f"{POP_TEXT[pop]}: {text}."


def dataset_macros():
    t = pd.read_csv(os.path.join(TABLES, "dataset_stats.csv"), keep_default_na=False)
    rows = {(r.population, r.key): r for r in t.itertuples()}
    out = []
    for pop, prefix in POP_PREFIX:
        for name, key, f in DATASET_SPEC:
            r = rows.get((pop, key))
            if r is None:                                   # a statistic defined for one population only
                continue
            alias = r.note.split(";")[0][len("equals \\"):] if r.note.startswith("equals \\") else None   # already a macro of macros_numbers.tex
            out.append(Macro(prefix + name, f(float(r.value)), f"{pop}: {key}", alias, meaning=ds_meaning(pop, key)))
        for (p, key), r in rows.items():
            for stem, tag in BRAND_SPEC:
                if p == pop and key.startswith(stem):
                    out.append(Macro(f"{prefix}{tag}{key[len(stem):].title()}", share(float(r.value)), f"{pop}: {key}", meaning=ds_meaning(pop, key)))
    missing = [name for name, key, _ in DATASET_SPEC if not any((pop, key) in rows for pop, _ in POP_PREFIX)]
    assert not missing, f"keys missing from dataset_stats.csv: {missing}"
    return out


# ---------------------------------------------------------------- group: composition of the two held-out groups
GROUP_TAG = {"test": "Test", "few_shot_heldout": "FewShot"}
GROUP_TEXT = {"test": "Held-out group test", "few_shot_heldout": "Held-out group few-shot"}
ANY = "drives with at least one eligible window of any length"
# (macro name without prefix, column of eval_groups.csv, format, alias in macros_numbers.tex with {g} = Test | FewShot or None, meaning)
GROUP_SPEC = [
    ("Drivers", "drivers", n, "N{g}Drivers", "number of drivers with at least one eligible window of any length"),
    ("Drives", "drives", n, "N{g}Drives", "number of " + ANY),
    ("DriversAssigned", "drivers_assigned", n, None, "number of drivers assigned to the group, with or without an eligible window"),
    ("DrivesAssigned", "drives_assigned", n, None, "number of drives assigned to the group, with or without an eligible window"),
    ("WindowsFive", "windows_5min", n, "N{g}FiveMin", "number of eligible five-minute windows"),
    ("WindowsFiveMapReady", "windows_5min_map_ready", n, None,
     "number of eligible five-minute windows that start on the road map with every map tile present (the windows of the protocols with a road map)"),
    ("DrivesFive", "drives_5min", n, None, "number of drives with at least one eligible five-minute window"),
    ("DriversFive", "drivers_5min", n, None, "number of drivers with at least one eligible five-minute window"),
    ("WindowsFifteen", "windows_15min", n, "N{g}FifteenMin", "number of eligible fifteen-minute windows"),
    ("WindowsFifteenMapReady", "windows_15min_map_ready", n, None, "number of eligible fifteen-minute windows that start on the road map with every map tile present"),
    ("DrivesFifteen", "drives_15min", n, None, "number of drives with at least one eligible fifteen-minute window"),
    ("DriversFifteen", "drivers_15min", n, None, "number of drivers with at least one eligible fifteen-minute window"),
    ("WindowsWholeDrive", "windows_whole_drive", n, "N{g}FullMin", "number of eligible whole-drive windows"),
    ("WindowsWholeDriveMapReady", "windows_whole_drive_map_ready", n, None, "number of eligible whole-drive windows that start on the road map with every map tile present"),
    ("DrivesWholeDrive", "drives_whole_drive", n, None, "number of drives with an eligible whole-drive window"),
    ("DriversWholeDrive", "drivers_whole_drive", n, None, "number of drivers with at least one eligible whole-drive window"),
    ("WindowsFivePedal", "windows_5min_pedal_subset", n, "ResCtFive{g}N",
     "number of expected five-minute windows of the pedal subset (windows on the road map of drives with a valid continuous accelerator signal and valid steering; the windows CAN-Trace is run on)"),
    ("Platforms", "platforms_renames_merged", n, None, f"number of distinct vehicle platforms among the {ANY}, renamed platforms merged"),
    ("DrivesPlatformNotInTrain", "n_drives_platform_not_in_train_renames_merged", n, None,
     f"number of {ANY} whose vehicle platform does not occur in the training fold, renamed platforms merged"),
    ("ShareDrivesPlatformNotInTrain", "share_drives_platform_not_in_train_renames_merged", share, None,
     f"share of the {ANY} whose vehicle platform does not occur in the training fold, renamed platforms merged, in per cent"),
    ("ShareDriversPlatformNotInTrain", "share_drivers_platform_not_in_train_renames_merged", share, None,
     "share of drivers with at least one drive on a vehicle platform that does not occur in the training fold, renamed platforms merged, in per cent"),
    ("ShareWindowsFivePlatformNotInTrain", "share_windows_5min_platform_not_in_train_renames_merged", share, None,
     "share of eligible five-minute windows on a vehicle platform that does not occur in the training fold, renamed platforms merged, in per cent"),
    ("MedianDriveMinutes", "median_drive_duration_min", dec(0), None,
     f"median drive duration in minutes over the {ANY}; duration is the length of the drive's signal table (not the trimmed GNSS track of the Ds macros)"),
    ("MedianReferenceSpanMinutes", "median_reference_span_min", dec(0), None,
     f"median span from the first to the last reference fix of a drive, in minutes, over the {ANY}"),
    ("MedianWholeDriveWindowMinutes", "median_whole_drive_window_min", dec(0), "FullDurMed{g}", "median duration of the eligible whole-drive windows, in minutes"),
    ("MedianRoadDensityFive", "median_road_density_5min_nodes_per_km2", dec(0), None,
     "median road density at the start of the eligible five-minute windows: map nodes within 2 km of the window start, per square km"),
    ("DrivesAccelPedal", "n_drives_continuous_accelerator", n, "NPedal{g}Drives", f"number of {ANY} that have a valid continuous accelerator pedal signal"),
    ("ShareDrivesAccelPedal", "share_drives_continuous_accelerator", share, None,
     f"share of the {ANY} that have a valid continuous accelerator pedal signal, in per cent"),
    ("ShareDriversAccelPedal", "share_drivers_continuous_accelerator", share, None,
     "share of drivers with at least one drive that has a valid continuous accelerator pedal signal, in per cent"),
    ("MedianDrivesPerDriver", "median_drives_per_driver", count, None, f"median number of drives per driver ({ANY})"),
    ("ShareDrivesTopFiveDrivers", "share_drives_from_top5_drivers", share, None,
     f"share of the {ANY} that come from the five drivers with the most drives, pooled, in per cent"),
    ("MedianWindowsFivePerDrive", "median_windows_5min_per_drive", count, None,
     "median number of eligible five-minute windows per drive, over the drives with at least one"),
    ("ShareDrivesOneWindowFive", "share_drives_one_window_5min", share, None,
     "share of drives with exactly one eligible five-minute window, among the drives with at least one, in per cent"),
    ("ShareWindowsFiveTopTenthDrives", "share_windows_5min_from_top_tenth_of_drives", share, None,
     "share of eligible five-minute windows that come from the tenth of the drives with the most such windows, in per cent"),
    ("MedianWindowsFivePerDriver", "median_windows_5min_per_driver", count, None,
     "median number of eligible five-minute windows per driver, over the drivers with at least one"),
    ("ShareWindowsFiveTopFiveDrivers", "share_windows_5min_from_top5_drivers", share, None,
     "share of eligible five-minute windows that come from the five drivers with the most such windows, pooled, in per cent"),
]
# columns of eval_groups.csv without a macro, by rule: a column that is not used and matches none of these stops the script
GROUP_EXCLUDED = (
    (r"_as_logged$", "platform names as logged overstate the share of platforms that are not in the training fold; never quoted"),
    (r"model_label", "third platform identifier, kept in the CSV as a cross-check only"),
    (r"^max_|_from_top_driver$", "describes a single driver or a single drive"),
    (r"^group$", "row key"),
)


def group_macros():
    t = pd.read_csv(os.path.join(TABLES, "eval_groups.csv"))
    used = {col for _, col, _, _, _ in GROUP_SPEC}
    assert not any(re.search(pat, col) for col in used for pat, _ in GROUP_EXCLUDED[:3]), "an excluded column is in GROUP_SPEC"
    stray = [c for c in t.columns if c not in used and not any(re.search(pat, c) for pat, _ in GROUP_EXCLUDED)]
    assert not stray, f"columns of eval_groups.csv that are neither used nor excluded by a rule: {stray}"
    assert sorted(t.group) == sorted(GROUP_TAG), f"groups of eval_groups.csv: {list(t.group)}"
    out = []
    for g, tag in GROUP_TAG.items():
        r = t[t.group == g].iloc[0]
        for name, col, f, alias, meaning in GROUP_SPEC:
            out.append(Macro(f"Grp{tag}{name}", f(float(r[col])), f"group {g}: {col}", alias.format(g=tag) if alias else None,
                             meaning=f"{GROUP_TEXT[g]}: {meaning}."))
    return out


# ---------------------------------------------------------------- group: weighting and window position (five-minute windows)
POS_METHOD = {"beam": ("Beam", "offline map beam with speed and steering, start heading known"),
              "pf": ("Pf", "online map particle filter with speed and steering, start heading known")}
POS_GROUP = {"test": ("Test", "held-out group test"), "few_shot_heldout": ("FewShot", "held-out group few-shot"),
             "both_heldout": ("Both", "the two held-out groups pooled")}
W_WINDOW, W_DRIVE = "windows weighted equally", "drives weighted equally"       # values of the column weighting
S_ENDS = "position from both ends of the drive"
# (tag, subset, level, weighting, meaning)
POS_SUBSET = [
    ("All", "all windows", "all", W_WINDOW, "all expected five-minute windows, every window counted once (the weighting of the main board)"),
    ("DriveEq", "all windows", "all", W_DRIVE, "all expected five-minute windows, every drive weighted equally (mean over the drives of each drive's own share)"),
    ("First", "first eligible window of each drive", "first", W_WINDOW, "the first eligible five-minute window of each drive (one window per drive)"),
    ("OnlyWindow", S_ENDS, "only window of the drive", W_WINDOW, "the windows of drives that have a single eligible five-minute window"),
    ("EndFirst", S_ENDS, "first of two or more", W_WINDOW, "the first window of each drive that has two or more eligible five-minute windows"),
    ("Middle", S_ENDS, "middle", W_WINDOW, "the windows that are neither the first nor the last eligible five-minute window of their drive"),
    ("EndLast", S_ENDS, "last of two or more", W_WINDOW, "the last window of each drive that has two or more eligible five-minute windows"),
]
pct0 = lambda v: f"{100 * float(v):.0f}"  # noqa: E731  (the format of the \Res...Route and \Agent...Route macros)
# (stat tag, column, format, meaning)
POS_STAT = [
    ("Route", "route_share", pct0, "route-recovered share in per cent (a window without output counts as not recovered)"),
    ("RouteLo", "route_lo", pct0, "lower bound of the driver-clustered 95 percent interval of the route-recovered share, in per cent"),
    ("RouteHi", "route_hi", pct0, "upper bound of the driver-clustered 95 percent interval of the route-recovered share, in per cent"),
    ("N", "n_windows", n, "number of windows behind the share"),
    ("Drives", "n_drives", n, "number of drives behind the share"),
]


def pos_alias(key, sub, group, stat):
    """Name of the macro of macros_numbers.tex that is the same quantity, or None."""
    if group not in GROUP_TAG:
        return "AgentCohortAllN" if (sub, stat) == ("First", "N") else None
    g = GROUP_TAG[group]
    if sub == "All" and stat in ("Route", "N"):
        return f"Res{camel(key)}Five{g}{stat}"                    # the published main-board row
    if sub == "First" and stat == "N":
        return f"AgentCohort{g}N"                                  # the one-window-per-drive cohort
    if sub == "First" and stat == "Drives":
        return f"AgentCohort{g}Drives"
    if sub == "First" and key == "beam" and stat in ("Route", "RouteLo", "RouteHi"):
        return f"AgentBeam{g}{stat}"                               # the beam row of the selection table
    return None


def position_macros():
    t = pd.read_csv(os.path.join(TABLES, "window_position.csv"))
    out = []
    for key, (mtag, mtext) in POS_METHOD.items():
        for sub, subset, level, weighting, stext in POS_SUBSET:
            for group, (gtag, gtext) in POS_GROUP.items():
                d = t[(t.key == key) & (t.group == group) & (t.subset == subset) & (t.level == level) & (t.weighting == weighting)]
                assert len(d) == 1, f"window_position.csv: {len(d)} rows for {key}, {group}, {subset}, {level}, {weighting}"
                r = d.iloc[0]
                for stat, col, f, mean in POS_STAT:
                    out.append(Macro(f"Pos{mtag}{sub}{gtag}{stat}", f(float(r[col])), f"key {key}, group {group}, subset {subset}, level {level}, {weighting}: {col}",
                                     pos_alias(key, sub, group, stat), meaning=f"{mtext[0].upper() + mtext[1:]}; {gtext}; {stext}: {mean}."))
    return out


# ---------------------------------------------------------------- group: rows of the trimmed main board
def board_macros():
    import kdd_tables_tex as K  # noqa: E402  (row set and number format of the table; nothing is written)
    t = K.board_frame()
    plain = K.board_plain(t)
    out = []
    for _, key, _, _ in K.BOARD:
        for fold, lab in K.FOLDS:
            r = t[(t.key == key) & (t.fold == fold)].iloc[0]
            v = K.fmt_noout(r.n_fail, r.n_expected)
            out.append(Macro(f"MbNoOut{camel(key)}{GROUP_TAG[fold]}", v, f"key {key}, win {K.WIN}, fold {fold}: n_fail / n_expected", None, "$" in v,
                             f"{plain[key]}; held-out group {lab}; five-minute windows: share of the expected windows for which the method gave no output, "
                             "in per cent with one decimal (0 means none); these windows count as not recovered."))
    return out


# ---------------------------------------------------------------- groups added on 2026-12-07 (appended after the groups above)
POS_ROW_SUBSETS = [s for s in POS_SUBSET if s[0] in ("DriveEq", "First")]
POS_ROW_STATS = [s for s in POS_STAT if s[0] in ("Route", "RouteLo", "RouteHi")]
# rows of Table 2 whose statistics follow a convention of their own (added to the meaning; the value is unchanged)
POS_ROW_NOTE = {"pf_gru": "; the mean over the three training seeds of the per-seed value, interval bounds included",
                "dr": "; dead reckoning has no map, so its windows (and the first window of a drive) are taken among all "
                      "eligible five-minute windows of the drive, without the map-start condition"}
HELD_OUT = {g: POS_GROUP[g] for g in GROUP_TAG}                        # test and few-shot (no pooled rows)


def position_row_macros():
    """Pos<Row><DriveEq|First><Test|FewShot><Route|RouteLo|RouteHi> for every row of the trimmed main board (Table 2, the
    rows of scripts/kdd_tables_tex.py) other than the beam and the filter of POS_METHOD, which have the full family."""
    import kdd_tables_tex as K  # noqa: E402  (row set and plain-word row descriptions of Table 2; nothing is written)
    plain = K.board_plain(K.board_frame())
    t = pd.read_csv(os.path.join(TABLES, "window_position.csv"))
    keys = [key for _, key, _, _ in K.BOARD if key not in POS_METHOD]
    missing = sorted(set(keys) - set(t.key))
    assert keys and not missing, f"rows of Table 2 without rows in window_position.csv (run scripts/kdd_group_tables.py): {missing}"
    out = []
    for key in keys:
        for sub, subset, level, weighting, stext in POS_ROW_SUBSETS:
            for group, (gtag, gtext) in HELD_OUT.items():
                d = t[(t.key == key) & (t.group == group) & (t.subset == subset) & (t.level == level) & (t.weighting == weighting)]
                assert len(d) == 1, f"window_position.csv: {len(d)} rows for {key}, {group}, {subset}, {level}, {weighting}"
                r = d.iloc[0]
                for stat, col, f, mean in POS_ROW_STATS:
                    out.append(Macro(f"Pos{camel(key)}{sub}{gtag}{stat}", f(float(r[col])), f"key {key}, group {group}, subset {subset}, level {level}, {weighting}: {col}",
                                     pos_alias(key, sub, group, stat), meaning=f"{plain[key]}; {gtext}; {stext}: {mean}{POS_ROW_NOTE.get(key, '')}."))
    return out


def position_share_macros():
    """PosBeamMiddle<Test|FewShot|Both>ShareOfAll: the middle windows (neither the first nor the last eligible
    five-minute window of their drive) as a share of all expected five-minute windows of the beam, in per cent; the
    ratio of \\PosBeamMiddle...N to \\PosBeamAll...N."""
    t = pd.read_csv(os.path.join(TABLES, "window_position.csv"))
    out = []
    for group, (gtag, gtext) in POS_GROUP.items():
        def one(subset, level):
            d = t[(t.key == "beam") & (t.group == group) & (t.subset == subset) & (t.level == level) & (t.weighting == W_WINDOW)]
            assert len(d) == 1, f"window_position.csv: {len(d)} rows for beam, {group}, {subset}, {level}"
            return float(d.n_windows.iloc[0])
        mid, allw = one(S_ENDS, "middle"), one("all windows", "all")
        out.append(Macro(f"PosBeamMiddle{gtag}ShareOfAll", pct0(mid / allw),
                         f"key beam, group {group}: n_windows of subset {S_ENDS}, level middle, divided by n_windows of subset all windows, level all ({W_WINDOW})",
                         meaning=f"{POS_METHOD['beam'][1][0].upper() + POS_METHOD['beam'][1][1:]}; {gtext}; share of all expected five-minute windows that are "
                                 "neither the first nor the last eligible five-minute window of their drive, in per cent."))
    return out


# (tag, comparison in window_position_pairs.csv, words)
POS_PAIR = [("FirstMinusMiddle", "first minus middle windows, same drives", "first windows minus middle windows"),
            ("LastMinusMiddle", "last minus middle windows, same drives", "last windows minus middle windows"),
            ("FirstMinusLast", "first minus last window, same drives", "first window minus last window")]
POS_PAIR_STAT = [("RouteDiff", "route_diff_drive_equal", "difference of route recovery in percentage points"),
                 ("RouteLo", "route_diff_drive_equal_lo", "lower bound of the driver-clustered 95 percent interval of that difference, in percentage points"),
                 ("RouteHi", "route_diff_drive_equal_hi", "upper bound of the driver-clustered 95 percent interval of that difference, in percentage points"),
                 ("Drives", "n_drives", "number of drives behind the difference (drives that have windows of both kinds)")]


def position_pair_macros():
    """PosPair<Beam|Pf><Comparison><Test|FewShot><RouteDiff|RouteLo|RouteHi|Drives>: route recovery of one kind of window
    minus another on the same drives, every drive weighted equally (mean over the drives of the drive's own
    difference), from block paired of window_position_pairs.csv. These comparisons are exploratory (chosen after the
    position table was seen)."""
    t = pd.read_csv(os.path.join(TABLES, "window_position_pairs.csv"))
    t = t[t.block == "paired"]
    out = []
    for key, (mtag, mtext) in POS_METHOD.items():
        for ctag, comp, cwords in POS_PAIR:
            for group, (gtag, gtext) in HELD_OUT.items():
                d = t[(t.key == key) & (t.group == group) & (t.comparison == comp)]
                assert len(d) == 1 and d.role.iloc[0] == "exploratory", f"window_position_pairs.csv: {len(d)} rows for {key}, {group}, {comp}"
                r = d.iloc[0]
                for stat, col, mean in POS_PAIR_STAT:
                    v = n(float(r[col])) if stat == "Drives" else signed(100 * float(r[col]))
                    out.append(Macro(f"PosPair{mtag}{ctag}{gtag}{stat}", v, f"block paired, key {key}, group {group}, comparison {comp}: {col}",
                                     meaning=f"{mtext[0].upper() + mtext[1:]}; {gtext}; five-minute windows of drives with windows of both kinds, {cwords}, "
                                             f"every drive weighted equally (exploratory): {mean}."))
    return out


SEL_STAT = [("RouteDiff", "route_diff_pp", signed, None, "paired difference of route recovery, selector minus beam, in percentage points (mean over the windows of the per-window difference)"),
            ("RouteLo", "route_lo_pp", signed, None, "lower bound of the driver-clustered 95 percent interval of that difference, in percentage points"),
            ("RouteHi", "route_hi_pp", signed, None, "upper bound of the driver-clustered 95 percent interval of that difference, in percentage points"),
            ("N", "n", n, "AgentCohort{g}N", "number of windows behind the difference (one per drive)"),
            ("Drivers", "n_drivers", n, "AgentCohort{g}Drivers", "number of drivers behind the difference")]


def selection_pair_macros():
    """SelVsBeam<Test|FewShot><Stat>: the supervised selector of the selection study minus the beam on the cohort of the
    selection table (first eligible five-minute window of each held-out drive), route recovered, failure-aware. The
    script that writes the CSV reproduces every published agent pair exactly before it writes anything."""
    t = pd.read_csv(os.path.join(TABLES, "selection_pairs_w05.csv"))
    out = []
    for g, tag in GROUP_TAG.items():
        d = t[(t.pair == "selector_vs_beam") & (t.fold == g)]
        assert len(d) == 1, f"selection_pairs_w05.csv: {len(d)} rows for selector_vs_beam, {g}"
        r = d.iloc[0]
        assert float(r.check_max_abs_diff) == 0.0, "selection_pairs_w05.csv: the published agent pairs were not reproduced exactly"
        for stat, col, f, alias, mean in SEL_STAT:
            out.append(Macro(f"SelVsBeam{tag}{stat}", f(float(r[col])), f"pair selector_vs_beam, fold {g}: {col}", alias.format(g=tag) if alias else None,
                             meaning=f"Selection study (supervised selector against the offline beam with speed and steering, start heading known); {GROUP_TEXT[g].lower()}; "
                                     f"first eligible five-minute window of each drive: {mean}."))
    return out


def gnss_macros():
    """Gnss...: the time compensation of the GNSS reference per receiver (block delay of gnss_reference.csv) and the
    horizontal accuracy the receivers report (block accuracy). The modem receiver reports no accuracy: the script stops
    if that changes, because the text says so in words."""
    t = pd.read_csv(os.path.join(TABLES, "gnss_reference.csv"))

    def val(block, pop, rec, src, key):
        d = t[(t.block == block) & (t.population == pop) & (t.receiver == rec) & (t.source == src) & (t.key == key)]
        assert len(d) == 1, f"gnss_reference.csv: {len(d)} rows for {block} {pop} {rec} {src} {key}"
        return float(d.value.iloc[0])

    dl = t[t.block == "delay"]
    strata = {rec: sorted(set(dl[dl.receiver == rec].source)) for rec in ("modem", "ublox")}
    mixed = [s for s in strata["ublox"] if ";" in s]                    # a drive whose log names two fix sources
    plain_ublox = [s for s in strata["ublox"] if ";" not in s]
    assert strata["modem"] == ["qcomdiag_lowrate"] and sorted(plain_ublox) == ["ublox_hires", "ublox_lowrate"] and len(mixed) == 1, f"delay strata: {strata}"
    ub = {val("delay", "strata", "ublox", s, "delta_s") for s in plain_ublox}
    assert len(ub) == 1, f"the two rate classes of the u-blox receiver have different delays: {ub}"
    for s in strata["modem"] + strata["ublox"]:
        rec = "modem" if s in strata["modem"] else "ublox"
        assert val("delay", "strata", rec, s, "delta_s") == val("delay", "strata", rec, s, "delta_s_json") == val("delay", "strata", rec, s, "delta_s_config")
    delay_text = ("Time compensation of the GNSS reference: delay in seconds subtracted from the time of every fix of {who}, "
                  "estimated on the training fold as the median over drives of the shift that best matches GNSS speed to CAN speed.")
    out = [Macro("GnssDelayModem", dec(1)(val("delay", "strata", "modem", "qcomdiag_lowrate", "delta_s")), "block delay, receiver modem, stratum qcomdiag_lowrate: delta_s",
                 meaning=delay_text.format(who="the drives of the modem receiver")),
           Macro("GnssDelayModemTrainDrives", n(val("delay", "strata", "modem", "qcomdiag_lowrate", "n_train_drives")), "block delay, receiver modem, stratum qcomdiag_lowrate: n_train_drives",
                 meaning="Time compensation of the GNSS reference: number of training drives of the modem receiver behind the delay."),
           Macro("GnssDelayUblox", dec(1)(ub.pop()), "block delay, receiver ublox, strata ublox_hires and ublox_lowrate (equal): delta_s",
                 meaning=delay_text.format(who="the drives of the u-blox receiver at either logging rate (both rate classes have this value)")),
           Macro("GnssDelayUbloxTrainDrives", n(min(val("delay", "strata", "ublox", s, "n_train_drives") for s in plain_ublox)),
                 "block delay, receiver ublox, strata ublox_hires and ublox_lowrate: smaller n_train_drives",
                 meaning="Time compensation of the GNSS reference: number of training drives behind the delay of each rate class of the u-blox receiver (the smaller of the two)."),
           Macro("GnssDelayMixedSource", dec(1)(val("delay", "strata", "ublox", mixed[0], "delta_s")), f"block delay, receiver ublox, stratum {mixed[0]}: delta_s",
                 meaning=delay_text.format(who="the drives whose log names two fix sources, one of them the u-blox receiver")),
           Macro("GnssDelayMixedSourceDrives", n(val("delay", "strata", "ublox", mixed[0], "n_bench_drives")), f"block delay, receiver ublox, stratum {mixed[0]}: n_bench_drives",
                 meaning="Time compensation of the GNSS reference: number of benchmark drives whose log names two fix sources, one of them the u-blox receiver.")]
    assert val("accuracy", "ref_bench", "modem", "all", "n_valid") == 0, "the modem receiver now reports an accuracy: revise the sentence that says it reports none"
    pops = (("", "ref_bench", "the 1 Hz reference fixes of its benchmark drives"),
            ("Windows", "ref_w05", "its 1 Hz reference fixes inside the eligible five-minute windows of the two held-out groups that start on the road map"),
            ("Anchor", "anchor_w05", "its start fixes of the eligible five-minute windows of the two held-out groups that start on the road map"))
    for ptag, pop, ptext in pops:
        for qtag, q, qtext in (("Median", "median", "median"), ("QNinety", "q90", "90th percentile")):
            out.append(Macro(f"GnssAccUblox{ptag}{qtag}", dec(1)(val("accuracy", pop, "ublox", "all", q)), f"block accuracy, population {pop}, receiver ublox, source all: {q}",
                             meaning=f"Horizontal accuracy that the u-blox receiver reports (h_acc_m), {qtext} over {ptext}, in metres."))
    for rec, rtag in (("modem", "Modem"), ("ublox", "Ublox")):
        out.append(Macro(f"GnssAcc{rtag}Fixes", n(val("accuracy", "ref_bench", rec, "all", "n_fixes")), f"block accuracy, population ref_bench, receiver {rec}, source all: n_fixes",
                         meaning=f"Number of 1 Hz reference fixes of the benchmark drives of {RECEIVER_TEXT[rec]}."))
        out.append(Macro(f"GnssAcc{rtag}FixesWithValue", n(val("accuracy", "ref_bench", rec, "all", "n_valid")), f"block accuracy, population ref_bench, receiver {rec}, source all: n_valid",
                         meaning=f"Number of 1 Hz reference fixes of the benchmark drives of {RECEIVER_TEXT[rec]} that carry a horizontal accuracy above zero."))
    return out


def platform_macros():
    """Ds<Release|Bench>PlatformsMerged: distinct confirmed vehicle platforms with renamed platforms merged (the as-logged
    counts are \\DsReleasePlatforms and \\DsBenchPlatforms)."""
    t = pd.read_csv(os.path.join(TABLES, "platform_counts.csv"))
    out = []
    for pop, prefix in POP_PREFIX:
        d = t[(t.population == pop) & (t.key == "n_platforms_renames_merged")]
        assert len(d) == 1, f"platform_counts.csv: {len(d)} rows for {pop}"
        out.append(Macro(f"{prefix}PlatformsMerged", n(float(d.value.iloc[0])), f"{pop}: n_platforms_renames_merged",
                         meaning=f"{POP_TEXT[pop]}: number of confirmed vehicle platforms with renamed platforms merged (an older name replaced by the current name "
                                 "of the same platform, the rename table of scripts/kdd_group_tables.py)."))
    return out


# ---------------------------------------------------------------- groups added on 2026-12-07, second round (appended after all groups above)
# the paired comparison fixed before the position table was seen (role "requested" in window_position_pairs.csv)
POS_PAIR_REQUESTED = ("FirstMinusLater", "first minus later windows, same drives", "first window minus the later windows")
POS_PAIR_SAME_DRIVES = "first minus last window, same drives"          # the exploratory pair on the same drives (two or more windows)
# what Appendix E.1 says of the route interval of each requested row (its ADE interval includes zero in all four)
POS_PAIR_REQUESTED_READING = {("beam", "test"): "includes zero", ("beam", "few_shot_heldout"): "below zero",
                              ("pf", "test"): "below zero", ("pf", "few_shot_heldout"): "below zero"}


def position_pair_requested_macros():
    """PosPair<Beam|Pf>FirstMinusLater<Test|FewShot><RouteDiff|RouteLo|RouteHi|Drives>: the paired comparison fixed before
    the position table was seen (role requested in window_position_pairs.csv; position_pair_macros accepts role
    exploratory only): route recovery of the first window of a drive minus that of its later windows, on the drives with
    two or more windows, every drive weighted equally (the comparison was fixed, its metric and weighting were not). Its
    drives are those of first minus last (both need two or more windows): the script stops if they differ, because the
    caption of the position table counts them once. Appendix E.1 reads each route interval (POS_PAIR_REQUESTED_READING)
    and says that the interval of the paired median ADE difference includes zero for both methods in both groups: the
    script stops when a row no longer supports those words."""
    t = pd.read_csv(os.path.join(TABLES, "window_position_pairs.csv"))
    t = t[t.block == "paired"]
    ctag, comp, cwords = POS_PAIR_REQUESTED
    out = []
    for key, (mtag, mtext) in POS_METHOD.items():
        for group, (gtag, gtext) in HELD_OUT.items():
            d = t[(t.key == key) & (t.group == group) & (t.comparison == comp)]
            assert len(d) == 1 and d.role.iloc[0] == "requested", f"window_position_pairs.csv: {len(d)} rows for {key}, {group}, {comp} (role requested expected)"
            r = d.iloc[0]
            same = t[(t.key == key) & (t.group == group) & (t.comparison == POS_PAIR_SAME_DRIVES)]
            assert len(same) == 1 and int(same.n_drives.iloc[0]) == int(r.n_drives), f"window_position_pairs.csv: {key}, {group}: {comp} and {POS_PAIR_SAME_DRIVES} differ in drives"
            lo, hi, reading = float(r.route_diff_drive_equal_lo), float(r.route_diff_drive_equal_hi), POS_PAIR_REQUESTED_READING[(key, group)]
            assert (lo <= 0 <= hi) if reading == "includes zero" else (hi < 0), \
                f"window_position_pairs.csv: {key}, {group}, {comp}: Appendix E.1 says that the route interval {reading}, it is [{lo:.4f}, {hi:.4f}]"
            assert float(r.ade_diff_lo) <= 0 <= float(r.ade_diff_hi), \
                f"window_position_pairs.csv: {key}, {group}, {comp}: Appendix E.1 says that the interval of the paired median ADE difference includes zero"
            for stat, col, mean in POS_PAIR_STAT:
                v = n(float(r[col])) if stat == "Drives" else signed(100 * float(r[col]))
                out.append(Macro(f"PosPair{mtag}{ctag}{gtag}{stat}", v, f"block paired, role requested, key {key}, group {group}, comparison {comp}: {col}",
                                 meaning=f"{mtext[0].upper() + mtext[1:]}; {gtext}; five-minute windows of drives with two or more windows, {cwords}, every drive "
                                         f"weighted equally (the comparison was fixed before the position table was seen, its metric and weighting were not; "
                                         f"like every comparison other than the five primary ones, exploratory): {mean}."))
    return out


# start-prior experiment E1 (reports/kdd/prereg_E1_start_prior.md, section 8 with amendments A3, A5 and A11, deviation D1, note N1)
SP_TABLE = os.path.join(TABLES, "start_prior_val_selection.csv")
SP_FROZEN = os.path.join(paths.REPORTS, "kdd", "start_prior_frozen.json")
SP_PILOT_TIME = os.path.join(paths.GPS_DIR, "logs", "kdd_dev_pilot_sp5_shrink.time")   # GNU time -v record of the pilot row (read only)
SP_PILOT = "r5000_pilot_sp5_shrink"          # the pilot row rule 4 is judged on: radius 5 km, spacing 5 m, thinning on
SP_POINT = 0.01                              # one point of route recovery, the threshold of rules 1 to 3 and of the D1 check
SP_MAX_MEDIAN_S = 60.0                       # rule 4: median seconds per five-minute window
SP_MAX_RSS_KB = 3.5e9 / 1024                 # rule 4 as read in N1: 3.5e9 bytes, in the kB of 1024 bytes of the GNU time record
SP_TEXT = "Start-prior experiment E1, validation windows (run kdd_dev), filter with speed and steering, lineage read-out, no start heading"
# (tag, key of the paired-difference row of start_prior_val_selection.csv, words): each row is the first named run minus the second
SP_PAIRS = [
    ("SpacingTwentyTen", "r1000_sp20 minus r1000_sp10", "rule 1, spacing 20 m minus 10 m at radius 1 km"),
    ("SpacingTenFive", "r1000_sp10 minus r1000_sp5", "rule 1, spacing 10 m minus 5 m at radius 1 km"),
    ("ThinOneKm", "r1000_sp10_shrink minus r1000_sp10", "rule 2, thinning on minus off at radius 1 km and spacing 10 m"),
    ("ThinFiveKm", "r5000_pilot_shrink minus r5000_pilot", "rule 2, thinning on minus off at radius 5 km and spacing 10 m on the pilot windows"),
    ("Advance", "exact_vec minus exact_per_edge", "rule 3, vectorised minus per-edge advance at the exact start, filter seed 0"),
    ("AdvanceSeedOne", "exact_vec_s1 minus exact_per_edge_s1", "check of deviation D1, vectorised minus per-edge advance at the exact start, filter seed 1"),
    ("SeedPerEdge", "exact_per_edge_s1 minus exact_per_edge", "noise floor, filter seed 1 minus seed 0 at the exact start, per-edge advance"),
    ("SeedVec", "exact_vec_s1 minus exact_vec", "noise floor, filter seed 1 minus seed 0 at the exact start, vectorised advance"),
    ("SeedOneKm", "r1000_sp10_s1 minus r1000_sp10", "noise floor, filter seed 1 minus seed 0 at radius 1 km and spacing 10 m (vectorised advance)"),
]
SP_STAT = [("RouteDiff", "route_ok", "paired difference of route recovery in percentage points (mean of the per-window differences)"),
           ("RouteLo", "route_ok_lo", "lower bound of the driver-clustered 95 percent interval of that difference, in percentage points"),
           ("RouteHi", "route_ok_hi", "upper bound of the driver-clustered 95 percent interval of that difference, in percentage points"),
           ("Gained", "n_gained", "number of windows whose route the first run recovers and the second does not"),
           ("Lost", "n_lost", "number of windows whose route the second run recovers and the first does not")]


def sp_rule_values(t):
    """{tag: (difference, lower, upper)} of route recovered of the rows of SP_PAIRS (shares, not points), and the mean of
    the two same-seed differences of the D1 check. Every row must be complete."""
    assert t.complete.astype(str).eq("True").all(), "start_prior_val_selection.csv: a row is incomplete"
    pair = t[t.kind == "paired difference"].set_index("key")
    v = {tag: tuple(float(pair.loc[key][c]) for c in ("route_ok", "route_ok_lo", "route_ok_hi")) for tag, key, _ in SP_PAIRS}
    return v, (v["Advance"][0] + v["AdvanceSeedOne"][0]) / 2


def start_prior_val_macros():
    """SpVal...: the validation rules of E1 (start_prior_val_selection.csv). The text states each outcome in words: rule 1,
    one point or more at both steps, the interval of the first step reaching zero (its upper end prints 0.0); rule 2,
    below one point at 1 km and at 5 km, both intervals including zero; rule 3, one point or more with an
    interval above zero; the D1 check confirmed (both same-seed differences positive, their mean at least one point and
    larger than both seed-to-seed differences), its interval at seed 1 and both seed-to-seed intervals including zero;
    no window without an output; no pilot window capped; the pilot median within 60 s. The script stops otherwise."""
    t = pd.read_csv(SP_TABLE)
    conf = t[t.kind == "configuration"].set_index("key")
    pair = t[t.kind == "paired difference"].set_index("key")
    v, mean = sp_rule_values(t)
    assert (conf[["n_no_output", "n_not_attempted", "n_ref_missing"]].astype(float) == 0).all().all(), "a validation row has a window without an output"
    assert abs(v["SpacingTwentyTen"][0]) >= SP_POINT and abs(v["SpacingTenFive"][0]) >= SP_POINT, "rule 1: halving the spacing changed route recovery by less than one point"
    assert v["SpacingTwentyTen"][1] < 0 and round(100 * v["SpacingTwentyTen"][2], 1) == 0, "rule 1: the text says that the interval of the first step reaches zero"
    assert abs(v["ThinOneKm"][0]) < SP_POINT and abs(v["ThinFiveKm"][0]) < SP_POINT, "rule 2: thinning changed route recovery by one point or more"
    for tag in ("ThinOneKm", "ThinFiveKm"):
        assert v[tag][1] <= 0 <= v[tag][2], f"{tag}: the text says that both intervals of rule 2 include zero"
    assert abs(v["Advance"][0]) >= SP_POINT and v["Advance"][1] > 0, "rule 3: the text says not met, with an interval above zero"
    for tag in ("AdvanceSeedOne", "SeedPerEdge", "SeedVec"):
        assert v[tag][1] <= 0 <= v[tag][2], f"{tag}: the text says that its interval includes zero"
    assert (v["Advance"][0] > 0 and v["AdvanceSeedOne"][0] > 0 and mean >= SP_POINT and abs(mean) > abs(v["SeedPerEdge"][0])
            and abs(mean) > abs(v["SeedVec"][0])), "the D1 check is not confirmed by its rule"
    full, pil = conf.loc["exact_per_edge"], conf.loc[SP_PILOT]
    for key, r in conf.iterrows():
        ref = pil if key.startswith("r5000_pilot") else full                 # the pilot rows run on the pilot windows only
        assert (int(r.n), int(r.n_drivers)) == (int(ref.n), int(ref.n_drivers)), f"row {key} is not on the windows of its rule"
    assert all(int(pair.loc[key].n) == int(full.n if not key.startswith("r5000_pilot") else pil.n) for _, key, _ in SP_PAIRS)
    assert int(float(pil.n_capped)) == 0, "the text says that no pilot window reached the cap"
    assert float(pil.secs_median) <= SP_MAX_MEDIAN_S, "rule 4: the median seconds per pilot window exceed the limit"
    out = [Macro("SpValN", n(float(full.n)), "row exact_per_edge: n", "AgentCohortValN",
                 meaning=f"{SP_TEXT}: number of validation windows behind every rule except the pilot rows (the validation cohort of the selection study)."),
           Macro("SpValDrivers", n(float(full.n_drivers)), "row exact_per_edge: n_drivers", "AgentCohortValDrivers",
                 meaning=f"{SP_TEXT}: number of drivers of those validation windows.")]
    for tag, key, words in SP_PAIRS:
        r = pair.loc[key]
        for stat, col, mean_text in SP_STAT:
            val = n(float(r[col])) if stat in ("Gained", "Lost") else signed(100 * float(r[col]))
            out.append(Macro(f"SpVal{tag}{stat}", val, f"paired difference {key}: {col}", meaning=f"{SP_TEXT}; {words}: {mean_text}."))
    out.append(Macro("SpValAdvanceMeanDiff", signed(100 * mean), "mean of route_ok of the rows exact_vec minus exact_per_edge and exact_vec_s1 minus exact_per_edge_s1",
                     meaning=f"{SP_TEXT}; check of deviation D1: mean of the two same-seed differences vectorised minus per-edge advance at the exact start "
                             "(filter seeds 0 and 1), in percentage points."))
    pilot = f"{SP_TEXT}; cost pilot of rule 4 at radius 5 km, spacing 5 m and thinning on, the first validation windows"
    out += [Macro("SpValPilotN", n(float(pil.n)), f"row {SP_PILOT}: n", meaning=f"{pilot}: number of pilot windows."),
            Macro("SpValPilotDrivers", n(float(pil.n_drivers)), f"row {SP_PILOT}: n_drivers", meaning=f"{pilot}: number of drivers of the pilot windows."),
            Macro("SpValPilotSecsMedian", dec(1)(pil.secs_median), f"row {SP_PILOT}: secs_median", meaning=f"{pilot}: median seconds per window."),
            Macro("SpValPilotSecsNinety", dec(1)(pil.secs_p90), f"row {SP_PILOT}: secs_p90", meaning=f"{pilot}: 90th percentile of the seconds per window."),
            Macro("SpValPilotSecsMax", dec(1)(pil.secs_max), f"row {SP_PILOT}: secs_max", meaning=f"{pilot}: largest number of seconds of a window.")]
    return out


def gnu_time_max_rss_kb(path):
    """The one "Maximum resident set size (kbytes)" value of a GNU time -v record whose exit status is 0."""
    text = open(path).read()
    rss = re.findall(r"Maximum resident set size \(kbytes\): (\d+)", text)
    status = re.findall(r"Exit status: (\d+)", text)
    assert len(rss) == 1 and status == ["0"], f"{os.path.relpath(path, paths.GPS_DIR)}: expected one GNU time record with exit status 0"
    return int(rss[0])


def start_prior_frozen_macros():
    """SpFrozen...: frozen values of E1 (start_prior_frozen.json, written by scripts/kdd_start_tables.py --write-frozen). The
    text says in words: saturation of the spacing not shown, thinning on, the vectorised advance, rule 3 not met (deviation
    D1), the D1 check confirmed, rule 4 met. The script stops if the file says otherwise, if the frozen spacing is not the
    one rule 1 gives on the validation table, or if the peak memory is not the value of the GNU time record of the pilot."""
    with open(SP_FROZEN) as f:
        fr = json.load(f)
    t = pd.read_csv(SP_TABLE)
    v, _ = sp_rule_values(t)
    rule1 = 20 if abs(v["SpacingTwentyTen"][0]) < SP_POINT else 10 if abs(v["SpacingTenFive"][0]) < SP_POINT else 5
    assert fr["spacing_m"] == rule1 and fr["saturated"] == (rule1 != 5), f"start_prior_frozen.json: spacing {fr['spacing_m']}, rule 1 gives {rule1}"
    assert fr["shrink"] == 1 and fr["vec"] == 1 and fr["rule3_met"] is False and fr["rule3_deviation"] == "D1" and fr["d1_check"] == "confirmed"
    assert fr["run"] == "kdd_dev" and fr["pilot_row"] == SP_PILOT and os.path.normpath(fr["source"]) == os.path.relpath(SP_TABLE, paths.GPS_DIR)
    pil = t[(t.kind == "configuration") & (t.key == SP_PILOT)]
    assert len(pil) == 1 and abs(float(fr["pilot_median_s"]) - float(pil.secs_median.iloc[0])) < 1e-9, "pilot median of the frozen file and of the table differ"
    rss = gnu_time_max_rss_kb(SP_PILOT_TIME)
    assert rss == int(fr["pilot_peak_rss_kb"]) and rss <= SP_MAX_RSS_KB, f"peak memory {rss} kB against {fr['pilot_peak_rss_kb']} kB in the frozen file"
    frozen = "Start-prior experiment E1, frozen value"
    return [Macro("SpFrozenSpacing", n(fr["spacing_m"]), "spacing_m",
                  meaning=f"{frozen}: spacing of the initial particles along the visible roads, in metres, chosen by rule 1 on the validation windows."),
            Macro("SpFrozenNMax", n(fr["n_max"]), "n_max", meaning=f"{frozen}: largest number of particles of a filter window at every radius (the cap)."),
            Macro("SpFrozenPilotPeakGB", f"{rss * 1024 / 1e9:.2f}",
                  f"pilot_peak_rss_kb (kB of 1024 bytes), equal to the one record of {os.path.relpath(SP_PILOT_TIME, paths.GPS_DIR)}",
                  meaning=f"{frozen}: peak resident set size of the cost pilot of rule 4 (radius 5 km, spacing 5 m, thinning on, the pilot windows), "
                          "in GB of 10^9 bytes.")]


def signed2(x):
    """signed() with two decimals: typographic minus, no sign on a value that rounds to zero."""
    body = f"{abs(x):.2f}"
    return ("$-$" if x < 0 and body.strip("0.") else "") + body


PF_ADV = os.path.join(TABLES, "pf_advance_val.csv")
PF_ADV_TEXT = "Advance step of the reference filter, validation windows (run kdd_dev)"


def pf_advance_macros():
    """PfAdv...: the per-edge advance of the benchmark v1.1 filter against the vectorised advance, in the configuration of
    the main-board filter row (speed and steering, start heading known, online read-out), on the validation windows
    (pf_advance_val.csv, amendment A11 of the E1 registration), and the seed-to-seed difference of the per-edge advance
    without the heading (lineage read-out), the only seed pair with a paired row (route and ADE) in pf_advance_val.csv.
    The same paragraph gives the rule 3 rows next to them with the SpVal macros, whose readings start_prior_val_macros
    checks. The text says: no clear evidence of a difference
    in route recovery; a median paired ADE difference below zero; seed-to-seed intervals that include zero. The script
    stops otherwise, and if the seed-to-seed route difference is not the noise floor of the start-prior table."""
    t = pd.read_csv(PF_ADV).set_index("key")
    pe, ve = t.loc["online_hp_per_edge"], t.loc["online_hp_vec"]
    dd, fl = t.loc["online_hp_vec minus online_hp_per_edge"], t.loc["lineage_hm_per_edge_s1 minus lineage_hm_per_edge"]
    assert t.complete.astype(str).eq("True").all(), "pf_advance_val.csv: a row is incomplete"
    assert pe.protocol == ve.protocol == "O-M-Hp" and int(pe.n_no_output) == int(ve.n_no_output) == 0
    assert len({int(x.n) for x in (pe, ve, dd, fl)}) == 1 and int(dd.ade_n_both_output) == int(dd.n) == int(fl.ade_n_both_output)
    assert float(dd.route_recovered_lo) <= 0 <= float(dd.route_recovered_hi), "the text says no clear evidence of a difference in route recovery"
    assert float(dd.ade_median_hi) < 0, "the text says that the median paired ADE difference has an interval below zero"
    assert float(fl.route_recovered_lo) <= 0 <= float(fl.route_recovered_hi) and float(fl.ade_median_lo) <= 0 <= float(fl.ade_median_hi)
    sp = pd.read_csv(SP_TABLE).set_index("key").loc["exact_per_edge_s1 minus exact_per_edge"]
    assert abs(float(sp.route_ok) - float(fl.route_recovered)) < 1e-9 and int(sp.n) == int(fl.n), "the seed-to-seed difference is not the noise floor of the start-prior table"
    main_row = f"{PF_ADV_TEXT}; filter with speed and steering, start heading known, online read-out (the configuration of the main-board filter row)"
    floor = f"{PF_ADV_TEXT}; filter with speed and steering, no start heading, lineage read-out, per-edge advance; filter seed 1 minus seed 0"
    out = [Macro("PfAdvN", n(float(dd.n)), "paired row online_hp_vec minus online_hp_per_edge: n", "AgentCohortValN", meaning=f"{PF_ADV_TEXT}: number of windows."),
           Macro("PfAdvDrivers", n(float(dd.n_drivers)), "paired row online_hp_vec minus online_hp_per_edge: n_drivers", "AgentCohortValDrivers",
                 meaning=f"{PF_ADV_TEXT}: number of drivers.")]
    for tag, r, words in (("PerEdge", pe, "per-edge advance of benchmark v1.1"), ("Vec", ve, "vectorised advance")):
        out.append(Macro(f"PfAdv{tag}Route", f"{100 * float(r.route_recovered):.1f}", f"row {r.name}: route_recovered",
                         meaning=f"{main_row}, {words}: route-recovered share in per cent."))
        out.append(Macro(f"PfAdv{tag}Ade", dec(1)(r.ade_median_m), f"row {r.name}: ade_median_m", meaning=f"{main_row}, {words}: median ADE in metres."))
    for tag, col, words in (("RouteDiff", "route_recovered", "paired difference of route recovery, vectorised minus per-edge, in percentage points"),
                            ("RouteLo", "route_recovered_lo", "lower bound of the driver-clustered 95 percent interval of that difference, in percentage points"),
                            ("RouteHi", "route_recovered_hi", "upper bound of the driver-clustered 95 percent interval of that difference, in percentage points")):
        out.append(Macro(f"PfAdv{tag}", signed(100 * float(dd[col])), f"paired row {dd.name}: {col}", meaning=f"{main_row}: {words}."))
    out += [Macro("PfAdvGained", n(float(dd.n_route_gained)), f"paired row {dd.name}: n_route_gained",
                  meaning=f"{main_row}: number of windows whose route the vectorised advance recovers and the per-edge advance does not."),
            Macro("PfAdvLost", n(float(dd.n_route_lost)), f"paired row {dd.name}: n_route_lost",
                  meaning=f"{main_row}: number of windows whose route the per-edge advance recovers and the vectorised advance does not.")]
    for tag, col, words in (("AdeDiff", "ade_median_m", "median over the windows of the paired ADE difference, vectorised minus per-edge, in metres"),
                            ("AdeDiffLo", "ade_median_lo", "lower bound of the driver-clustered 95 percent interval of that median, in metres"),
                            ("AdeDiffHi", "ade_median_hi", "upper bound of the driver-clustered 95 percent interval of that median, in metres")):
        out.append(Macro(f"PfAdv{tag}", signed2(float(dd[col])), f"paired row {dd.name}: {col}", meaning=f"{main_row}: {words}."))
    for tag, col, f, words in (("SeedRouteDiff", "route_recovered", lambda x: signed(100 * x), "paired difference of route recovery in percentage points"),
                               ("SeedRouteLo", "route_recovered_lo", lambda x: signed(100 * x), "lower bound of its driver-clustered 95 percent interval, in percentage points"),
                               ("SeedRouteHi", "route_recovered_hi", lambda x: signed(100 * x), "upper bound of its driver-clustered 95 percent interval, in percentage points"),
                               ("SeedAdeDiff", "ade_median_m", signed2, "median over the windows of the paired ADE difference, in metres"),
                               ("SeedAdeDiffLo", "ade_median_lo", signed2, "lower bound of the driver-clustered 95 percent interval of that median, in metres"),
                               ("SeedAdeDiffHi", "ade_median_hi", signed2, "upper bound of the driver-clustered 95 percent interval of that median, in metres")):
        out.append(Macro(f"PfAdv{tag}", f(float(fl[col])), f"paired row {fl.name}: {col}", meaning=f"{floor}: {words}."))
    return out


# ---------------------------------------------------------------- groups added on 2026-12-08 (appended after all groups above)
# Results of the start-prior experiment E1 on the held-out groups (run kdd_start; reports/kdd/prereg_E1_start_prior.md,
# sections 10 to 14 with amendments A2, A6, A7, A9 and A10). The four tables are written by scripts/kdd_start_tables.py
# and only read here.
SP_W05 = os.path.join(TABLES, "start_prior_w05.csv")
SP_W15 = os.path.join(TABLES, "start_prior_w15.csv")
SP_LOCK = os.path.join(TABLES, "start_prior_lock_curve.csv")
SP_STRATA = os.path.join(TABLES, "start_prior_strata.csv")
SP_DISCS = [(250, "TwoFiftyM", "250 m"), (1000, "OneKm", "1 km"), (2500, "TwoHalfKm", "2.5 km"), (5000, "FiveKm", "5 km")]
SP_FOLD = {"test": ("Test", "held-out group test"), "few_shot_heldout": ("FewShot", "held-out group few-shot"),
           "both": ("Both", "both held-out groups pooled")}
# window and driver counts of each cohort: the same quantity already exists in macros_numbers.tex
SP_COUNT_ALIAS = {("Five", "test"): ("AgentCohortTestN", "AgentCohortTestDrivers"),
                  ("Five", "few_shot_heldout"): ("AgentCohortFewShotN", "AgentCohortFewShotDrivers"),
                  ("Five", "both"): ("AgentCohortAllN", "AgentCohortAllDrivers"),
                  ("Fifteen", "test"): ("CohTestN", "CohTestDrivers"), ("Fifteen", "few_shot_heldout"): ("CohFewShotN", "CohFewShotDrivers"),
                  ("Fifteen", "both"): ("NCohortDrives", "NCohortDrivers")}
SP_COHORT_TEXT = {"Five": "five-minute cohort (the first eligible five-minute window on the road map of each held-out drive)",
                  "Fifteen": "fifteen-minute cohort (the fifteen-minute windows of the window-length study, one per held-out drive)"}
# decoder tag -> (decoder of the tables: its disc rows and its exact start with the per-edge advance of benchmark v1.1; decoder of
# its exact start with the vectorised advance, None for the beam, which has no particle advance; words)
SP_DECODER = {"Lin": ("pf_lineage", "pf_lineage_vec0", "filter with speed and steering, lineage read-out"),
              "Onl": ("pf_online", "pf_online_vec0", "filter with speed and steering, online read-out"),
              "Spd": ("pf_speed_lineage", "pf_speed_lineage_vec0", "filter with speed only, lineage read-out"),
              "Beam": ("beam", None, "beam with speed and steering")}
SP_EXACT_TEXT = {"Exact": "exact start decoded with the vectorised advance (the comparator of the primary comparisons, amendment A9)",
                 "ExactPerEdge": "exact start decoded with the per-edge advance of benchmark v1.1"}
SP_RES_TEXT = "Start-prior experiment E1 on the held-out groups (run kdd_start), no start heading"
SP_ONE_MINUTE_S = 60.0                       # the time of the lock curves that the text quotes
SP_TWO_MINUTES_S = 120.0                     # the description of the lock-curve figure: half of the final height by this time (exact start only)
SP_CLOSE = 0.03                              # "close": two pooled shares, or two curves, within three points of each other
pct1 = lambda v: f"{100 * float(v):.1f}"  # noqa: E731  (the shares of E1 in per cent with one decimal, as the SpVal and PfAdv shares)


def sp_result_table(path):
    """A summary table of E1 (start_prior_w05.csv or start_prior_w15.csv), checked as the text reads it: every row complete
    (amendment A7: every cohort window attempted, its reference rebuilt), the three groups present, and within a group
    every row on the same windows and drivers."""
    t = pd.read_csv(path)
    name = os.path.basename(path)
    assert set(t.fold) == set(SP_FOLD), f"{name}: groups {sorted(set(t.fold))}"
    assert t.complete.astype(str).eq("True").all() and t.partial.astype(str).eq("False").all(), f"{name}: a row is incomplete"
    assert (t[["n_not_attempted", "n_ref_missing"]].astype(float) == 0).all().all(), f"{name}: a cohort window was not attempted or has no reference"
    for fold, d in t.groupby("fold"):
        assert d.n.nunique() == 1 and d.n_drivers.nunique() == 1, f"{name}: the rows of {fold} are not on the same windows"
    return t


def sp_row(t, fold, decoder, radius):
    d = t[(t.fold == fold) & (t.decoder == decoder) & (t.radius_m == radius)]
    assert len(d) == 1, f"{len(d)} rows for {fold}, {decoder}, radius {radius}"
    return d.iloc[0]


def sp_rows(t, tag, fold):
    """[(radius tag, row, words)] of a decoder in a group: the exact start with the vectorised advance (for the beam: its
    exact start), the exact start with the per-edge advance (filter rows only), then the discs the decoder ran at, by radius."""
    dec, vec, _ = SP_DECODER[tag]
    rows = [("Exact", sp_row(t, fold, vec, 0), SP_EXACT_TEXT["Exact"])] if vec else [("Exact", sp_row(t, fold, dec, 0), "exact start")]
    if vec:
        rows.append(("ExactPerEdge", sp_row(t, fold, dec, 0), SP_EXACT_TEXT["ExactPerEdge"]))
    have = set(t[(t.fold == fold) & (t.decoder == dec)].radius_m)
    rows += [(rtag, sp_row(t, fold, dec, r), f"disc of radius {words}") for r, rtag, words in SP_DISCS if r in have]
    return rows


def sp_src(r):
    return f"fold {r.fold}, decoder {r.decoder}, radius_m {int(r.radius_m)}"


def sp_counts(t, cohort):
    """Windows and drivers of each group, as aliases of the cohort counts of macros_numbers.tex."""
    out = []
    for fold, (g, gtext) in SP_FOLD.items():
        r = t[t.fold == fold].iloc[0]
        for stat, col, alias, words in (("N", "n", SP_COUNT_ALIAS[(cohort, fold)][0], "number of windows"),
                                        ("Drivers", "n_drivers", SP_COUNT_ALIAS[(cohort, fold)][1], "number of drivers")):
            out.append(Macro(f"SpRes{cohort}{g}{stat}", n(float(r[col])), f"fold {fold}: {col} (equal in every row of the group)", alias,
                             meaning=f"{SP_RES_TEXT}; {SP_COHORT_TEXT[cohort]}; {gtext}: {words} behind every row."))
    return out


def sp_only_at(t, name, col, radius, decoders, what):
    """The count col of table `name` is zero in every row except the rows of the given decoders at the given radius,
    where it is the same positive number in every one of them (per group); returns that number for the pooled rows."""
    other = t[~((t.radius_m == radius) & t.decoder.isin(decoders))]
    assert (other[col].astype(float) == 0).all(), f"{name}: {what} outside the rows {sorted(decoders)} at radius {radius}"
    vals = {fold: set(t[(t.fold == fold) & (t.radius_m == radius) & t.decoder.isin(decoders)][col].astype(int)) for fold in SP_FOLD}
    assert all(len(v) == 1 for v in vals.values()) and min(vals["both"]) > 0, f"{name}: {what} at radius {radius} differ between the rows: {vals}"
    return vals["both"].pop()


SP_BOUND = (("", ""), ("Lo", "_lo"), ("Hi", "_hi"))


def sp_bound_words(s):
    return "" if not s else f", {'lower' if s == 'Lo' else 'upper'} bound of its driver-clustered 95 percent interval"


def sp_diffs(name, r, col, what, against, role, table, n_pairs=None, first="disc"):
    """Diff, Lo and Hi macros of one paired difference column (col with its _lo and _hi), first minus against, in
    percentage points; the difference must be paired on every window of the row (n_pairs: on that many windows instead)."""
    assert int(r[col + "_n"]) == int(r.n if n_pairs is None else n_pairs), f"{table}: {sp_src(r)}: {col} is not paired on every window"
    return [Macro(f"{name}{s}", signed(100 * float(r[col + suf])), f"{sp_src(r)}: {col}{suf}",
                  meaning=f"{what}: paired difference, {first} minus {against}, in percentage points{sp_bound_words(s)} ({role}).") for s, suf in SP_BOUND]


# (stat tag, column, words) of the shares of the five-minute rows
SP_SHARES = (("Route", "route_ok", "route-recovered share in per cent (a window without output counts as not recovered)"),
             ("Start", "start_within_100", "share of windows whose first predicted position lies within 100 m of the true start, in per cent"),
             ("EndHundred", "end_within_100", "share of windows whose last predicted position lies within 100 m of the true end, in per cent"),
             ("EndFiveHundred", "end_within_500", "share of windows whose last predicted position lies within 500 m of the true end, in per cent"))
SP_ROUTE, SP_START = SP_SHARES[0], SP_SHARES[1]
VEC_AGAINST = "the exact start decoded with the vectorised advance"
PE_AGAINST = "the exact start decoded with the per-edge advance of benchmark v1.1"


def start_prior_five_macros():
    """SpResFive...: the five-minute cohort of E1 (start_prior_w05.csv). Names: SpResFive<Lin|Onl|Spd|Beam><Test|FewShot|Both>
    <Exact|ExactPerEdge|TwoFiftyM|OneKm|TwoHalfKm|FiveKm><Stat>. Exact is the exact start decoded with the vectorised advance
    (the comparator of the registered primary comparisons, amendment A9), ExactPerEdge the exact start of benchmark v1.1
    (per-edge advance); for the beam, Exact is its exact start. Shares in per cent and paired differences (disc minus exact
    start, the mean of the per-window differences) in percentage points, both with one decimal. <Stat>Diff is against
    Exact, <Stat>DiffPerEdge against ExactPerEdge (secondary: it holds the effect of the prior and of the advance together).
    The text says, and the function stops otherwise:
      primary outcome 1 (lineage read-out): route recovered and start within 100 m fall at every step of the radius (pooled),
        and all eight paired intervals against Exact lie below zero, pooled and in each group;
        (the description of Figure 4(a) adds: the largest step of the start share is the first one, from the exact start to
        250 m, and from 1 km on the two pooled shares lie within three points of each other);
      the two exact-start rows of the lineage read-out (vectorised minus per-edge, pooled): an interval that includes zero;
      online read-out (secondary): route recovery falls at every step of the radius, every interval against Exact lies below
        zero, and its largest start-within-100-m share with a disc is the one at 250 m;
      speed-only filter (secondary): both intervals against Exact below zero; beam at 250 m against its own exact start
        (secondary): an interval that includes zero;
      windows without output only at 250 m, the same number in every row of that radius; capped windows and windows with
        absent tiles only in the two filter rows with steering at 5 km;
      A10 (sensitivity: the windows that start within 50 m of a mapped road): all eight paired intervals below zero as well."""
    table = "start_prior_w05.csv"
    t = sp_result_table(SP_W05)
    out = sp_counts(t, "Five")
    text = f"{SP_RES_TEXT}; {SP_COHORT_TEXT['Five']}"
    # primary outcome 1: lineage read-out with steering; shares and paired differences in each group
    for fold, (g, gtext) in SP_FOLD.items():
        rows = sp_rows(t, "Lin", fold)
        for rtag, r, rtext in rows:
            if rtag == "ExactPerEdge" and fold != "both":
                continue
            what = f"{text}; {SP_DECODER['Lin'][2]}; {gtext}; {rtext}"
            for stat, col, words in (SP_ROUTE, SP_START):
                out.append(Macro(f"SpResFiveLin{g}{rtag}{stat}", pct1(r[col]), f"{sp_src(r)}: {col}", meaning=f"{what}: {words}."))
                if fold == "both" and rtag != "ExactPerEdge":
                    for s, suf in SP_BOUND[1:]:
                        out.append(Macro(f"SpResFiveLin{g}{rtag}{stat}{s}", pct1(r[col + suf]), f"{sp_src(r)}: {col}{suf}",
                                         meaning=f"{what}: {'lower' if s == 'Lo' else 'upper'} bound of the 95 percent interval from resampling drivers of the "
                                                 f"{'route-recovered' if stat == 'Route' else 'start-within-100-m'} share, in per cent."))
            if rtag.startswith("Exact"):
                continue
            for stat, col, _ in (SP_ROUTE, SP_START):
                assert float(r[f"dvec_{col}_hi"]) < 0 and str(r[f"dvec_{col}_excludes_zero"]) == "True", \
                    f"{table}: {sp_src(r)}: the text says that every primary interval ({col}) lies below zero"
                share = "route-recovered share" if stat == "Route" else "start-within-100-m share"
                role = ("one of the eight registered primary comparisons, which pool both held-out groups" if fold == "both" else
                        "the same comparison within one group, reported separately as registered; the eight primary comparisons pool both groups")
                out += sp_diffs(f"SpResFiveLin{g}{rtag}{stat}Diff", r, f"dvec_{col}", f"{what}; {share}", VEC_AGAINST, role, table)
                if fold == "both":
                    out += sp_diffs(f"SpResFiveLin{g}{rtag}{stat}DiffPerEdge", r, f"d_{col}", f"{what}; {share}", PE_AGAINST,
                                    "secondary; it holds the effect of the advance as well", table)
    rows = sp_rows(t, "Lin", "both")
    pooled = {}
    for stat, col, _ in (SP_ROUTE, SP_START):
        v = pooled[stat] = [float(r[col]) for rtag, r, _ in rows if rtag != "ExactPerEdge"]
        assert all(a > b for a, b in zip(v, v[1:])), f"{table}: the text says that the pooled {col} falls at every step of the radius: {v}"
    steps = [a - b for a, b in zip(pooled["Start"], pooled["Start"][1:])]
    assert steps[0] == max(steps), f"{table}: the description of Figure 4(a) says that the start share falls most from the exact start to 250 m: {steps}"
    far = [abs(a - b) for a, b in zip(pooled["Route"][2:], pooled["Start"][2:])]          # 1 km, 2.5 km and 5 km
    assert len(far) == 3 and max(far) < SP_CLOSE, f"{table}: the description of Figure 4(a) says that the two shares are close from 1 km on: {far}"
    for rtag, r, rtext in rows:
        if rtag != "ExactPerEdge":
            for stat, col, words in SP_SHARES[2:]:
                out.append(Macro(f"SpResFiveLinBoth{rtag}{stat}", pct1(r[col]), f"{sp_src(r)}: {col}",
                                 meaning=f"{text}; {SP_DECODER['Lin'][2]}; both held-out groups pooled; {rtext}: {words} (secondary)."))
    ex = rows[0][1]
    assert float(ex.d_route_ok_lo) <= 0 <= float(ex.d_route_ok_hi), f"{table}: the text says no clear evidence of a difference between the two exact-start rows"
    out += sp_diffs("SpResFiveLinBothExactVecMinusPerEdgeRouteDiff", ex, "d_route_ok",
                    f"{text}; {SP_DECODER['Lin'][2]}; both held-out groups pooled; route-recovered share at the exact start",
                    PE_AGAINST, "secondary", table, first="the exact start decoded with the vectorised advance")
    # secondary rows, both groups pooled
    on = sp_rows(t, "Onl", "both")
    for rtag, r, rtext in on:
        what = f"{text}; {SP_DECODER['Onl'][2]}; both held-out groups pooled; {rtext}"
        out.append(Macro(f"SpResFiveOnlBoth{rtag}Route", pct1(r.route_ok), f"{sp_src(r)}: route_ok", meaning=f"{what}: {SP_ROUTE[2]} (secondary)."))
        if not rtag.startswith("Exact"):
            out.append(Macro(f"SpResFiveOnlBoth{rtag}Start", pct1(r.start_within_100), f"{sp_src(r)}: start_within_100", meaning=f"{what}: {SP_START[2]} (secondary)."))
            assert float(r.dvec_route_ok_hi) < 0, f"{table}: {sp_src(r)}: the text says that every interval of the online read-out lies below zero"
            out += sp_diffs(f"SpResFiveOnlBoth{rtag}RouteDiff", r, "dvec_route_ok", f"{what}; route-recovered share", VEC_AGAINST, "secondary", table)
    v = [float(r.route_ok) for rtag, r, _ in on if rtag != "ExactPerEdge"]
    assert all(a > b for a, b in zip(v, v[1:])), f"{table}: the text says that the online read-out falls at every step of the radius: {v}"
    starts = {rtag: float(r.start_within_100) for rtag, r, _ in on if not rtag.startswith("Exact")}
    assert max(starts, key=starts.get) == "TwoFiftyM", f"{table}: the text names 250 m as the largest start share of the online read-out: {starts}"
    for rtag, r, rtext in sp_rows(t, "Spd", "both"):
        what = f"{text}; {SP_DECODER['Spd'][2]}; both held-out groups pooled; {rtext}"
        out.append(Macro(f"SpResFiveSpdBoth{rtag}Route", pct1(r.route_ok), f"{sp_src(r)}: route_ok", meaning=f"{what}: {SP_ROUTE[2]} (secondary)."))
        if not rtag.startswith("Exact"):
            assert float(r.dvec_route_ok_hi) < 0, f"{table}: {sp_src(r)}: the text says that both intervals of the speed-only filter lie below zero"
            out += sp_diffs(f"SpResFiveSpdBoth{rtag}RouteDiff", r, "dvec_route_ok", f"{what}; route-recovered share", VEC_AGAINST, "secondary", table)
    for rtag, r, rtext in sp_rows(t, "Beam", "both"):
        what = f"{text}; {SP_DECODER['Beam'][2]}; both held-out groups pooled; {rtext}"
        out.append(Macro(f"SpResFiveBeamBoth{rtag}Route", pct1(r.route_ok), f"{sp_src(r)}: route_ok", meaning=f"{what}: {SP_ROUTE[2]} (secondary)."))
        if rtag != "Exact":
            out.append(Macro(f"SpResFiveBeamBoth{rtag}Start", pct1(r.start_within_100), f"{sp_src(r)}: start_within_100", meaning=f"{what}: {SP_START[2]} (secondary)."))
            assert float(r.d_route_ok_lo) <= 0 <= float(r.d_route_ok_hi), f"{table}: {sp_src(r)}: the text says that the beam's interval at 250 m includes zero"
            out += sp_diffs(f"SpResFiveBeamBoth{rtag}RouteDiff", r, "d_route_ok", f"{what}; route-recovered share", "the beam's exact start", "secondary", table)
    # windows without output, capped windows, windows with absent tiles (both held-out groups pooled)
    steer = [SP_DECODER["Lin"][0], SP_DECODER["Onl"][0]]
    for name, v, col, words in (
            ("FiveNoOutputTwoFiftyM", sp_only_at(t, table, "n_no_output", 250, set(t.decoder), "windows without output"), "n_no_output",
             "number of windows without any output at radius 250 m, the same in every row of that radius and none at any other radius (a disc without a visible road); they count as failures"),
            ("FiveCappedFiveKm", sp_only_at(t, table, "n_capped", 5000, steer, "capped windows"), "n_capped",
             "number of windows that reached the cap on the particle count, at radius 5 km in both filter rows with steering and nowhere else; they run with the cap and stay in every denominator"),
            ("FiveAbsentTilesFiveKm", sp_only_at(t, table, "n_absent_tiles", 5000, steer, "windows with absent tiles"), "n_absent_tiles",
             "number of windows whose visible region needed a map tile that map version 2 does not have, at radius 5 km in both filter rows with steering and nowhere else; they run with the tiles that are present and stay in every denominator")):
        out.append(Macro(f"SpRes{name}", n(v), f"fold both, every decoder: {col}", meaning=f"{text}; both held-out groups pooled: {words}."))
    # A10: the windows that start within 50 m of a mapped drivable edge (sensitivity analysis)
    assert {str(r.start_on_map_analysis) for _, r, _ in rows} == {"A10 sensitivity analysis (registered result: all windows)"}
    assert len({int(r.start_on_map_n) for _, r, _ in rows}) == 1
    a10 = f"{text}; {SP_DECODER['Lin'][2]}; both held-out groups pooled; sensitivity analysis A10 on the windows that start within 50 m of a mapped drivable edge"
    out += [Macro("SpResFiveLinOnMapN", n(float(ex.start_on_map_n)), f"{sp_src(ex)}: start_on_map_n", meaning=f"{a10}: number of windows."),
            Macro("SpResFiveLinOffMapN", n(float(ex.n) - float(ex.start_on_map_n)), f"{sp_src(ex)}: n minus start_on_map_n",
                  meaning=f"{text}; both held-out groups pooled: number of windows that start farther than 50 m from a mapped drivable edge."),
            Macro("SpResFiveLinOnMapExactRoute", pct1(ex.start_on_map_route_ok), f"{sp_src(ex)}: start_on_map_route_ok",
                  meaning=f"{a10}; {SP_EXACT_TEXT['Exact']}: route-recovered share in per cent.")]
    for rtag, r, rtext in rows[2:]:
        for col in ("route_ok", "start_within_100"):
            assert float(r[f"start_on_map_dvec_{col}_hi"]) < 0, f"{table}: {sp_src(r)}: the text says that every A10 interval ({col}) lies below zero"
        if rtag in ("OneKm", "FiveKm"):
            out.append(Macro(f"SpResFiveLinOnMap{rtag}Route", pct1(r.start_on_map_route_ok), f"{sp_src(r)}: start_on_map_route_ok",
                             meaning=f"{a10}; {rtext}: route-recovered share in per cent."))
            out += sp_diffs(f"SpResFiveLinOnMap{rtag}RouteDiff", r, "start_on_map_dvec_route_ok", f"{a10}; {rtext}; route-recovered share", VEC_AGAINST,
                            "sensitivity analysis", table, n_pairs=r.start_on_map_n)
    return out


def start_prior_fifteen_macros():
    """SpResFifteen...: the fifteen-minute cohort of E1 (start_prior_w15.csv), both groups pooled: the online read-out with
    steering (the rows of primary outcome 2) and, as a secondary row, the lineage read-out with steering; names as in
    start_prior_five_macros. Locked: share of windows locked within 100 m by the end of the window (the end point of the
    lock curve); LockedFifty: the same with 50 m; Acquired: share with 30 consecutive reference points within 100 m;
    AcqSeconds: median acquisition time in seconds; NoGap: on the windows without a reference gap above 1.5 s (amendment
    A6, sensitivity). The text says, and the function stops otherwise: fewer than half of the windows end locked in every
    row of the table (the median lock time is infinite everywhere); at the end of the window every paired difference of
    the locked share against the exact start with the vectorised advance includes zero, for the online read-out
    (exploratory) and for the lineage read-out; the route recovery of both read-outs falls at every step of the radius,
    every interval against the exact start below zero; the median acquisition time of the online read-out is finite at
    the exact start, at 250 m and at 1 km and infinite at 2.5 and 5 km; windows without output only at 250 m, capped
    windows only at 5 km, no window with an absent tile."""
    table = "start_prior_w15.csv"
    t = sp_result_table(SP_W15)
    out = sp_counts(t, "Fifteen")
    text = f"{SP_RES_TEXT}; {SP_COHORT_TEXT['Fifteen']}"
    assert (t.lock100_s_median.astype(float) == float("inf")).all() and (t.locked100.astype(float) < 0.5).all(), \
        f"{table}: the text says that fewer than half of the windows end locked in every row (median lock time infinite)"
    rows = sp_rows(t, "Onl", "both")
    discs = [(rtag, r) for rtag, r, _ in rows if not rtag.startswith("Exact")]
    for rtag, r, rtext in rows:
        what = f"{text}; {SP_DECODER['Onl'][2]}; both held-out groups pooled; {rtext}"
        out.append(Macro(f"SpResFifteenOnlBoth{rtag}Locked", pct1(r.locked100), f"{sp_src(r)}: locked100",
                         meaning=f"{what}: share of windows locked within 100 m by the end of the window (error within 100 m from some reference second to the end), in per cent."))
        if rtag == "Exact":
            for s, suf in SP_BOUND[1:]:
                out.append(Macro(f"SpResFifteenOnlBoth{rtag}Locked{s}", pct1(r["locked100" + suf]), f"{sp_src(r)}: locked100{suf}",
                                 meaning=f"{what}: {'lower' if s == 'Lo' else 'upper'} bound of the 95 percent interval from resampling drivers of the locked share, in per cent."))
        out.append(Macro(f"SpResFifteenOnlBoth{rtag}Route", pct1(r.route_ok), f"{sp_src(r)}: route_ok", meaning=f"{what}: {SP_ROUTE[2]} (secondary)."))
        out.append(Macro(f"SpResFifteenOnlBoth{rtag}Acquired", pct1(r.acquired100), f"{sp_src(r)}: acquired100",
                         meaning=f"{what}: share of windows with 30 consecutive reference points within 100 m, in per cent (secondary)."))
        finite = rtag in ("Exact", "ExactPerEdge", "TwoFiftyM", "OneKm")
        assert (float(r.acq100_s_median) < float("inf")) == finite, \
            f"{table}: {sp_src(r)}: the text says that the median acquisition time is {'finite' if finite else 'infinite'}"
        if finite:
            out.append(Macro(f"SpResFifteenOnlBoth{rtag}AcqSeconds", n(float(r.acq100_s_median)), f"{sp_src(r)}: acq100_s_median",
                             meaning=f"{what}: median acquisition time in seconds, a window without acquisition counted as infinite (secondary)."))
        if not rtag.startswith("Exact"):
            assert float(r.dvec_locked100_lo) <= 0 <= float(r.dvec_locked100_hi), f"{table}: {sp_src(r)}: the text says that the interval at the end of the window includes zero"
            out += sp_diffs(f"SpResFifteenOnlBoth{rtag}LockedDiff", r, "dvec_locked100", f"{what}; locked share at the end of the window", VEC_AGAINST,
                            "exploratory; the registered outcome is the curve", table)
            assert float(r.dvec_route_ok_hi) < 0 and int(r.dvec_route_ok_n) == int(r.n), \
                f"{table}: {sp_src(r)}: the text says that every route interval of the online read-out lies below zero on the fifteen-minute cohort"
    v = [float(r.route_ok) for rtag, r, _ in rows if rtag != "ExactPerEdge"]
    assert all(a > b for a, b in zip(v, v[1:])), f"{table}: the text says that the route recovery of the online read-out falls at every step of the radius: {v}"
    for stat, f in (("Min", min), ("Max", max)):
        rtag, r = f(discs, key=lambda x: float(x[1].locked100))
        out.append(Macro(f"SpResFifteenOnlBothDiscLocked{stat}", pct1(r.locked100), f"fold both, decoder pf_online, the four disc rows: {stat.lower()} of locked100 (radius_m {int(r.radius_m)})",
                         meaning=f"{text}; {SP_DECODER['Onl'][2]}; both held-out groups pooled; the four disc radii: {'smallest' if stat == 'Min' else 'largest'} share of windows "
                                 "locked within 100 m by the end of the window, in per cent."))
    # locked within 50 m by the end of the window (secondary; the tables hold no paired difference of this share)
    fifty = f"{text}; {SP_DECODER['Onl'][2]}; both held-out groups pooled"
    out.append(Macro("SpResFifteenOnlBothExactLockedFifty", pct1(rows[0][1].locked50), f"{sp_src(rows[0][1])}: locked50",
                     meaning=f"{fifty}; {SP_EXACT_TEXT['Exact']}: share of windows locked within 50 m by the end of the window, in per cent (secondary)."))
    for stat, f in (("Min", min), ("Max", max)):
        rtag, r = f(discs, key=lambda x: float(x[1].locked50))
        out.append(Macro(f"SpResFifteenOnlBothDiscLockedFifty{stat}", pct1(r.locked50), f"fold both, decoder pf_online, the four disc rows: {stat.lower()} of locked50 (radius_m {int(r.radius_m)})",
                         meaning=f"{fifty}; the four disc radii: {'smallest' if stat == 'Min' else 'largest'} share of windows locked within 50 m by the end of the window, "
                                 "in per cent (secondary)."))
    # the lineage read-out on the fifteen-minute cohort (a registered secondary outcome)
    lin = sp_rows(t, "Lin", "both")
    lin_discs = [(rtag, r) for rtag, r, _ in lin if not rtag.startswith("Exact")]
    for rtag, r, rtext in lin:
        if rtag == "ExactPerEdge":
            continue
        what = f"{text}; {SP_DECODER['Lin'][2]}; both held-out groups pooled; {rtext}"
        out.append(Macro(f"SpResFifteenLinBoth{rtag}Route", pct1(r.route_ok), f"{sp_src(r)}: route_ok", meaning=f"{what}: {SP_ROUTE[2]} (secondary)."))
        if rtag == "Exact":
            out.append(Macro("SpResFifteenLinBothExactLocked", pct1(r.locked100), f"{sp_src(r)}: locked100",
                             meaning=f"{what}: share of windows locked within 100 m by the end of the window, in per cent (secondary)."))
        else:
            assert float(r.dvec_route_ok_hi) < 0 and int(r.dvec_route_ok_n) == int(r.n), \
                f"{table}: {sp_src(r)}: the text says that every route interval of the lineage read-out lies below zero on the fifteen-minute cohort"
            assert float(r.dvec_locked100_lo) <= 0 <= float(r.dvec_locked100_hi) and int(r.dvec_locked100_n) == int(r.n), \
                f"{table}: {sp_src(r)}: the text says that every locked interval of the lineage read-out includes zero"
    v = [float(r.route_ok) for rtag, r, _ in lin if rtag != "ExactPerEdge"]
    assert all(a > b for a, b in zip(v, v[1:])), f"{table}: the text says that the route recovery of the lineage read-out falls at every step of the radius: {v}"
    for stat, f in (("Min", min), ("Max", max)):
        rtag, r = f(lin_discs, key=lambda x: float(x[1].locked100))
        out.append(Macro(f"SpResFifteenLinBothDiscLocked{stat}", pct1(r.locked100), f"fold both, decoder pf_lineage, the four disc rows: {stat.lower()} of locked100 (radius_m {int(r.radius_m)})",
                         meaning=f"{text}; {SP_DECODER['Lin'][2]}; both held-out groups pooled; the four disc radii: {'smallest' if stat == 'Min' else 'largest'} share of windows "
                                 "locked within 100 m by the end of the window, in per cent (secondary)."))
    # amendment A6: the windows without a reference gap above 1.5 s (sensitivity analysis)
    for fold, d in t.groupby("fold"):
        assert d.n_nogap.nunique() == 1 and int(d.n_nogap.iloc[0]) < int(d.n.iloc[0]), f"{table}: n_nogap of {fold}"
    ex = rows[0][1]
    gap = f"{text}; {SP_DECODER['Onl'][2]}; both held-out groups pooled; windows without a reference gap above 1.5 s (amendment A6, sensitivity analysis)"
    out.append(Macro("SpResFifteenBothNoGapN", n(float(ex.n_nogap)), "fold both: n_nogap (equal in every row of the group)", meaning=f"{gap}: number of windows."))
    out.append(Macro("SpResFifteenOnlBothExactLockedNoGap", pct1(ex.locked100_nogap), f"{sp_src(ex)}: locked100_nogap",
                     meaning=f"{gap}; {SP_EXACT_TEXT['Exact']}: locked share in per cent."))
    for stat, f in (("Min", min), ("Max", max)):
        rtag, r = f(discs, key=lambda x: float(x[1].locked100_nogap))
        out.append(Macro(f"SpResFifteenOnlBothDiscLockedNoGap{stat}", pct1(r.locked100_nogap),
                         f"fold both, decoder pf_online, the four disc rows: {stat.lower()} of locked100_nogap (radius_m {int(r.radius_m)})",
                         meaning=f"{gap}; the four disc radii: {'smallest' if stat == 'Min' else 'largest'} locked share in per cent."))
    steer = [SP_DECODER["Lin"][0], SP_DECODER["Onl"][0]]
    assert (t.n_absent_tiles.astype(float) == 0).all(), f"{table}: the text says that no fifteen-minute window has an absent tile"
    out += [Macro("SpResFifteenNoOutputTwoFiftyM", n(sp_only_at(t, table, "n_no_output", 250, set(t.decoder), "windows without output")), "fold both, every decoder: n_no_output",
                  meaning=f"{text}; both held-out groups pooled: number of windows without any output at radius 250 m, the same in every row of that radius and none at any other radius."),
            Macro("SpResFifteenCappedFiveKm", n(sp_only_at(t, table, "n_capped", 5000, steer, "capped windows")), "fold both, every decoder: n_capped",
                  meaning=f"{text}; both held-out groups pooled: number of windows that reached the cap on the particle count, at radius 5 km in both filter rows with steering and nowhere else.")]
    return out


def start_prior_lock_macros():
    """SpResFifteenOnlBoth<Row>LockedOneMin: the lock curves of primary outcome 2 (start_prior_lock_curve.csv; online read-out,
    fifteen-minute cohort, both groups pooled) one minute after the start of the window, and the smallest and largest value
    of the four disc curves there. The text says that the disc curves lie at or below both exact-start curves at every
    time: the function stops otherwise, and if the end point of a curve is not the locked share of start_prior_w15.csv.
    The description of the figure of these curves adds, and the function checks: the two exact-start curves stay within
    three points of each other and reach more than half of their final height within two minutes; no disc curve does;
    and every disc curve is closer to both exact-start curves at the end of the window than after one minute."""
    lc = pd.read_csv(SP_LOCK)
    lc = lc[(lc.win == "w15") & (lc.fold == "both")]
    assert lc.complete.astype(str).eq("True").all(), "start_prior_lock_curve.csv: a curve is incomplete"
    w15 = sp_result_table(SP_W15)
    curves, src = {}, {}
    for rtag, r, _ in sp_rows(w15, "Onl", "both"):
        c = lc[(lc.decoder == r.decoder) & (lc.radius_m == int(r.radius_m))].sort_values("t_s")
        assert len(c) > 1 and c.t_s.is_unique and (c.n == int(r.n)).all(), f"start_prior_lock_curve.csv: curve {r.decoder}, radius {int(r.radius_m)}"
        assert abs(float(c.share_lock100.iloc[-1]) - float(r.locked100)) < 1e-9, f"start_prior_lock_curve.csv: the end of curve {r.decoder}, {int(r.radius_m)} is not locked100 of start_prior_w15.csv"
        curves[rtag], src[rtag] = c.set_index("t_s").share_lock100, f"win w15, fold both, decoder {r.decoder}, radius_m {int(r.radius_m)}"
    assert len({tuple(c.index) for c in curves.values()}) == 1 and SP_ONE_MINUTE_S in curves["Exact"].index, "start_prior_lock_curve.csv: the curves are not on one time grid"
    floor = pd.concat([curves["Exact"], curves["ExactPerEdge"]], axis=1).min(axis=1)
    assert SP_TWO_MINUTES_S in curves["Exact"].index and float((curves["Exact"] - curves["ExactPerEdge"]).abs().max()) < SP_CLOSE, \
        "start_prior_lock_curve.csv: the description of the figure says that the two exact-start curves nearly coincide"
    for rtag, c in curves.items():
        early = float(c.loc[SP_TWO_MINUTES_S]) > float(c.iloc[-1]) / 2
        if rtag.startswith("Exact"):
            assert early, f"start_prior_lock_curve.csv: the description of the figure says that the curve of {rtag} reaches half of its final height within two minutes"
        else:
            assert (c.reindex(floor.index) <= floor + 1e-12).all(), f"start_prior_lock_curve.csv: the curve of {rtag} rises above an exact-start curve"
            assert not early, f"start_prior_lock_curve.csv: the description of the figure says that no disc curve reaches half of its final height within two minutes ({rtag})"
            for ex in ("Exact", "ExactPerEdge"):
                gap = curves[ex] - c
                assert float(gap.iloc[-1]) < float(gap.loc[SP_ONE_MINUTE_S]), \
                    f"start_prior_lock_curve.csv: the description of the figure says that {rtag} is closer to the exact-start curves at the end than after one minute"
    text = (f"{SP_RES_TEXT}; {SP_COHORT_TEXT['Fifteen']}; {SP_DECODER['Onl'][2]}; both held-out groups pooled; lock curve of primary outcome 2 one "
            "minute after the start of the window")
    out = []
    for rtag in ("Exact", "ExactPerEdge"):
        out.append(Macro(f"SpResFifteenOnlBoth{rtag}LockedOneMin", pct1(curves[rtag].loc[SP_ONE_MINUTE_S]), f"{src[rtag]}, t_s 60: share_lock100",
                         meaning=f"{text}; {SP_EXACT_TEXT[rtag]}: share of windows locked within 100 m, in per cent."))
    at = {rtag: float(c.loc[SP_ONE_MINUTE_S]) for rtag, c in curves.items() if not rtag.startswith("Exact")}
    for stat, f in (("Min", min), ("Max", max)):
        rtag = f(at, key=at.get)
        out.append(Macro(f"SpResFifteenOnlBothDiscLockedOneMin{stat}", pct1(at[rtag]), f"win w15, fold both, decoder pf_online, the four disc rows, t_s 60: {stat.lower()} of share_lock100 ({src[rtag]})",
                         meaning=f"{text}; the four disc radii: {'smallest' if stat == 'Min' else 'largest'} share of windows locked within 100 m, in per cent."))
    return out


def start_prior_strata_macros():
    """SpResFiveLinStrata...: exploratory strata of the five-minute cohort (start_prior_strata.csv; lineage read-out with
    steering, both groups pooled; at the exact start the per-edge row, the only exact-start row of the strata table).
    The text says, and the function stops otherwise: at every radius, the exact start included, route recovery falls
    from windows with at most one turn to two or three turns to four or more; at 1, 2.5 and 5 km it falls from the third
    of windows with the least road inside the disc to the third with the most; the middle third of road density around
    the start is the lowest at every radius."""
    s = pd.read_csv(SP_STRATA)
    s = s[(s.fold == "both") & (s.decoder == "pf_lineage") & (s.win == "w05")]
    assert (s.n_not_attempted.astype(float) == 0).all()

    def share(stratum, level, radius):
        d = s[(s.stratum == stratum) & (s.level == level) & (s.radius_m == radius)]
        assert len(d) == 1, f"start_prior_strata.csv: {len(d)} rows for {stratum}, {level}, radius {radius}"
        return d.iloc[0]

    turns, km, dens = "turn count", "directed road km in the disc", "road density (nodes per km2 around the start)"
    tert = ["tertile 1 (low)", "tertile 2", "tertile 3 (high)"]
    for lv in ("0 to 1", "2 to 3", "4 or more"):                # the text gives one window count per turn stratum for every radius
        assert len({int(share(turns, lv, r).n) for r in [0] + [d[0] for d in SP_DISCS]}) == 1, f"start_prior_strata.csv: turn stratum {lv} differs between radii"
    for r in [0] + [d[0] for d in SP_DISCS]:
        v = [float(share(turns, lv, r).route_ok) for lv in ("0 to 1", "2 to 3", "4 or more")]
        assert v[0] > v[1] > v[2], f"start_prior_strata.csv: the text says that route recovery falls with the turn count at every radius ({r}: {v})"
        d = [float(share(dens, lv, r).route_ok) for lv in tert]
        assert d[1] < min(d[0], d[2]), f"start_prior_strata.csv: the text says that the middle third of road density is lowest at every radius ({r}: {d})"
        if r >= 1000:
            k = [float(share(km, lv, r).route_ok) for lv in tert]
            assert k[0] > k[1] > k[2], f"start_prior_strata.csv: the text says that route recovery falls with the road length in the disc from 1 km on ({r}: {k})"
    text = f"{SP_RES_TEXT}; {SP_COHORT_TEXT['Five']}; {SP_DECODER['Lin'][2]}; both held-out groups pooled; exploratory stratum"
    out = []
    for tag, lv, words in (("TurnsLow", "0 to 1", "windows whose reference path has at most one turn"), ("TurnsHigh", "4 or more", "windows whose reference path has four or more turns")):
        out.append(Macro(f"SpResFiveLinStrata{tag}N", n(float(share(turns, lv, 0).n)), f"fold both, decoder pf_lineage, stratum {turns}, level {lv}: n", meaning=f"{text}: number of {words}."))
        for r, rtag, rwords in SP_DISCS:
            if rtag in ("OneKm", "FiveKm"):
                out.append(Macro(f"SpResFiveLinStrata{tag}{rtag}Route", pct1(share(turns, lv, r).route_ok), f"fold both, decoder pf_lineage, radius_m {r}, stratum {turns}, level {lv}: route_ok",
                                 meaning=f"{text}: {words}, disc of radius {rwords}: route-recovered share in per cent."))
    for tag, lv, words in (("RoadLow", tert[0], "the third of windows with the least directed road length inside the disc"),
                           ("RoadHigh", tert[2], "the third of windows with the most directed road length inside the disc")):
        out.append(Macro(f"SpResFiveLinStrata{tag}FiveKmRoute", pct1(share(km, lv, 5000).route_ok), f"fold both, decoder pf_lineage, radius_m 5000, stratum {km}, level {lv}: route_ok",
                         meaning=f"{text}: {words}, disc of radius 5 km: route-recovered share in per cent."))
    return out


def position_pair_pooled_macros():
    """PosPair<Beam|Pf>FirstMinusLater<Test|FewShot><PooledDiff|PooledLo|PooledHi>: the comparison fixed before the position
    table was seen (role requested in window_position_pairs.csv), with the windows pooled: route-recovered share of the
    first windows minus that of the later windows of the same drives, every window counted once (column route_diff_pooled),
    in percentage points with its driver-clustered interval. The weighting was not fixed in advance; Appendix E.1 gives it
    as a labelled sensitivity sentence and says that all four intervals lie below zero: the function stops otherwise."""
    t = pd.read_csv(os.path.join(TABLES, "window_position_pairs.csv"))
    t = t[t.block == "paired"]
    ctag, comp, cwords = POS_PAIR_REQUESTED
    out = []
    for key, (mtag, mtext) in POS_METHOD.items():
        for group, (gtag, gtext) in HELD_OUT.items():
            d = t[(t.key == key) & (t.group == group) & (t.comparison == comp)]
            assert len(d) == 1 and d.role.iloc[0] == "requested", f"window_position_pairs.csv: {len(d)} rows for {key}, {group}, {comp} (role requested expected)"
            r = d.iloc[0]
            assert float(r.route_diff_pooled_hi) < 0, f"window_position_pairs.csv: {key}, {group}, {comp}: Appendix E.1 says that every pooled interval lies below zero"
            assert abs(float(r.route_diff_pooled) - (float(r.route_a) - float(r.route_b))) < 1e-9, f"window_position_pairs.csv: {key}, {group}: route_diff_pooled is not route_a minus route_b"
            for stat, col, words in (("PooledDiff", "route_diff_pooled", "difference of route recovery in percentage points"),
                                     ("PooledLo", "route_diff_pooled_lo", "lower bound of the driver-clustered 95 percent interval of that difference, in percentage points"),
                                     ("PooledHi", "route_diff_pooled_hi", "upper bound of the driver-clustered 95 percent interval of that difference, in percentage points")):
                out.append(Macro(f"PosPair{mtag}{ctag}{gtag}{stat}", signed(100 * float(r[col])), f"block paired, role requested, key {key}, group {group}, comparison {comp}: {col}",
                                 meaning=f"{mtext[0].upper() + mtext[1:]}; {gtext}; five-minute windows of drives with two or more windows, {cwords}, every window counted "
                                         f"once (the pooled weighting of the comparison fixed before the position table was seen; sensitivity, exploratory): {words}."))
    return out


SP_VAL_MANIFEST = os.path.join(paths.MANIFESTS, "icde_agent_val.csv")


def start_prior_val_driver_macros():
    """SpValLargestDriverN: the largest number of validation windows of one driver (manifests/icde_agent_val.csv, the
    validation windows of the E1 rules). Appendix F says that one driver holds this many of the windows; the function
    stops if the manifest is not the window set of the rules (rows, drivers and fold of row exact_per_edge of
    start_prior_val_selection.csv)."""
    m = pd.read_csv(SP_VAL_MANIFEST)
    full = pd.read_csv(SP_TABLE).set_index("key").loc["exact_per_edge"]
    assert len(m) == int(full.n) and m.driver.nunique() == int(full.n_drivers) and set(m.fold) == {"val"} and m.episode_id.is_unique, \
        "icde_agent_val.csv is not the window set of the E1 validation rules"
    return [Macro("SpValLargestDriverN", n(int(m.groupby("driver").size().max())), "largest number of rows of one value of column driver",
                  meaning=f"{SP_TEXT}: largest number of validation windows of a single driver (a count, no identifier).")]


# (title, prefix, function, CSV file the macros are read from)
GROUPS = [
    ("dataset statistics (scripts/kdd_dataset_stats.py -> reports/kdd/tables/dataset_stats.csv)", "Ds", dataset_macros, os.path.join(TABLES, "dataset_stats.csv")),
    ("held-out groups (scripts/kdd_group_tables.py -> reports/kdd/tables/eval_groups.csv); platform statistics with renamed platforms merged", "Grp", group_macros,
     os.path.join(TABLES, "eval_groups.csv")),
    ("weighting and window position, five-minute windows (scripts/kdd_group_tables.py -> reports/kdd/tables/window_position.csv)", "Pos", position_macros,
     os.path.join(TABLES, "window_position.csv")),
    ("no-output shares of the rows of the trimmed main board (reports/icde/tables/main_board.csv; rows of scripts/kdd_tables_tex.py)", "Mb", board_macros,
     os.path.join(ICDE_TABLES, "main_board.csv")),
    # added on 2026-12-07, after the groups above, so that no earlier line of macros_kdd.tex moves
    ("drive-equal and first-window route shares of the other rows of the trimmed main board (scripts/kdd_group_tables.py -> reports/kdd/tables/window_position.csv)",
     "Pos", position_row_macros, os.path.join(TABLES, "window_position.csv")),
    ("share of middle windows among all five-minute windows (reports/kdd/tables/window_position.csv)", "PosBeamMiddle", position_share_macros,
     os.path.join(TABLES, "window_position.csv")),
    ("paired differences by window position, same drives, drives weighted equally (scripts/kdd_group_tables.py -> reports/kdd/tables/window_position_pairs.csv)",
     "PosPair", position_pair_macros, os.path.join(TABLES, "window_position_pairs.csv")),
    ("selection study: supervised selector minus beam (scripts/kdd_selection_pairs.py -> reports/kdd/tables/selection_pairs_w05.csv)", "SelVsBeam",
     selection_pair_macros, os.path.join(TABLES, "selection_pairs_w05.csv")),
    ("GNSS reference: time compensation and reported accuracy per receiver (scripts/kdd_gnss_reference.py -> reports/kdd/tables/gnss_reference.csv)", "Gnss",
     gnss_macros, os.path.join(TABLES, "gnss_reference.csv")),
    ("vehicle platforms with renamed platforms merged (scripts/kdd_platform_counts.py -> reports/kdd/tables/platform_counts.csv)", "Ds", platform_macros,
     os.path.join(TABLES, "platform_counts.csv")),
    # added on 2026-12-07, second round, after all groups above, so that no earlier line of macros_kdd.tex moves
    ("paired difference by window position fixed before the position table was seen, first minus later windows (role requested; "
     "scripts/kdd_group_tables.py -> reports/kdd/tables/window_position_pairs.csv)", "PosPair", position_pair_requested_macros,
     os.path.join(TABLES, "window_position_pairs.csv")),
    ("start-prior experiment E1, validation rules and the check of deviation D1 (scripts/kdd_start_tables.py --val -> reports/kdd/tables/start_prior_val_selection.csv)",
     "SpVal", start_prior_val_macros, SP_TABLE),
    ("start-prior experiment E1, frozen values (reports/kdd/start_prior_frozen.json; peak memory checked against logs/kdd_dev_pilot_sp5_shrink.time)", "SpFrozen",
     start_prior_frozen_macros, SP_FROZEN),
    ("advance step of the reference filter on validation windows (scripts/kdd_pf_advance_val.py -> reports/kdd/tables/pf_advance_val.csv)", "PfAdv",
     pf_advance_macros, PF_ADV),
    # added on 2026-12-08, after all groups above, so that no earlier line of macros_kdd.tex moves
    ("start-prior experiment E1, five-minute cohort: primary outcome 1, secondary rows, counts and sensitivity analysis A10 "
     "(scripts/kdd_start_tables.py -> reports/kdd/tables/start_prior_w05.csv)", "SpRes", start_prior_five_macros, SP_W05),
    ("start-prior experiment E1, fifteen-minute cohort: online read-out (locked, route and acquisition shares, sensitivity A6) and "
     "lineage read-out (secondary) (scripts/kdd_start_tables.py -> reports/kdd/tables/start_prior_w15.csv)", "SpRes", start_prior_fifteen_macros, SP_W15),
    ("start-prior experiment E1, lock curves of primary outcome 2 one minute into the window "
     "(scripts/kdd_start_tables.py -> reports/kdd/tables/start_prior_lock_curve.csv)", "SpRes", start_prior_lock_macros, SP_LOCK),
    ("start-prior experiment E1, exploratory strata of the five-minute cohort (scripts/kdd_start_tables.py -> reports/kdd/tables/start_prior_strata.csv)",
     "SpRes", start_prior_strata_macros, SP_STRATA),
    ("paired difference by window position fixed before the position table was seen, windows pooled (sensitivity; "
     "scripts/kdd_group_tables.py -> reports/kdd/tables/window_position_pairs.csv)", "PosPair", position_pair_pooled_macros,
     os.path.join(TABLES, "window_position_pairs.csv")),
    ("start-prior experiment E1, validation windows: largest number of windows of one driver (manifests/icde_agent_val.csv)", "SpVal",
     start_prior_val_driver_macros, SP_VAL_MANIFEST),
]


# ---------------------------------------------------------------- assembly and checks
def reference_names():
    """Macro names that must not be redefined: the owner's macros_numbers.tex and any copy next to the KDD or ICDE source."""
    files = [reference_macros_path(), os.path.join(paths.GPS_DIR, "paper_kdd", "macros_numbers.tex"),
             os.path.join(paths.GPS_DIR, "paper_icde", "macros_numbers.tex")]
    names = {}
    for p in files:
        if os.path.exists(p):
            for k in read_macros(p):
                names.setdefault(k, os.path.relpath(p, paths.GPS_DIR))
    assert names, "no macros_numbers.tex found to check against"
    return names


def check_value(m):
    """A value is a formatted number. Refused always: characters that end or break the line, unbalanced braces. Refused
    unless the macro is marked relaxed: an undefined value (nan, inf, --) and TeX (a backslash, braces other than {,})."""
    v = m.value
    assert isinstance(v, str) and v.strip() and v == v.strip(), f"empty or padded value for \\{m.name}: {v!r}"
    assert not re.search(r"[%#&_\n]", v) and v.count("{") == v.count("}"), f"unsafe value for \\{m.name}: {v!r}"
    if not m.relaxed:
        assert not UNDEFINED.search(v), f"undefined value for \\{m.name}: {v!r} (mark the macro relaxed if this is meant)"
        assert not re.search(r"[\\{}]", v.replace("{,}", "")), f"TeX in the value of \\{m.name}: {v!r} (mark the macro relaxed if this is meant)"


def collect():
    """[(title, source file, [Macro, ...]), ...] with every check applied: names, collisions, values, aliases, meanings."""
    taken, seen = reference_names(), {}
    existing = read_macros(reference_macros_path())
    groups = []
    for title, prefix, fn, src in GROUPS:
        macros = fn()
        assert macros, f"group without macros: {title}"
        assert os.path.exists(src), f"source file of the group is missing: {src}"
        for m in macros:
            assert isinstance(m.name, str) and re.fullmatch(r"[A-Za-z]+", m.name) and m.name.startswith(prefix), f"bad macro name: {m.name}"
            assert m.name not in taken, f"\\{m.name} is already defined in {taken[m.name]}"
            assert m.name not in seen, f"\\{m.name} defined twice ({seen[m.name]} and {m.source})"
            assert isinstance(m.source, str) and m.source and "\n" not in m.source
            check_value(m)
            check_meaning(m)
            seen[m.name] = m.source
            if m.alias is not None:
                assert m.alias in existing, f"\\{m.name}: \\{m.alias} is not a macro of macros_numbers.tex"
                assert existing[m.alias] == m.value, f"\\{m.name}: \\{m.alias} is {existing[m.alias]} in macros_numbers.tex, the CSV row gives {m.value}"
        groups.append((title, src, macros))
    return groups


def check_meaning(m):
    """A meaning is one line of plain text for the catalogue: no table separator, no dash character, none of the banned words."""
    t = m.meaning
    assert isinstance(t, str) and t.strip() == t and t.endswith(".") and "\n" not in t and "|" not in t, f"bad meaning for \\{m.name}: {t!r}"
    assert not re.search(r"\u2013|\u2014|--|\bdevices?\b", t, re.I), f"dash or banned word in the meaning of \\{m.name}: {t!r}"


def build(groups=None):
    """Text of macros_kdd.tex and the number of macros."""
    groups = collect() if groups is None else groups
    lines = ["% generated by scripts/kdd_macros.py from reports/kdd/tables; do not edit",
             "% \\DsRelease<Name>: release set, \\DsBench<Name>: benchmark set (no unprefixed form); the comment gives population and key of dataset_stats.csv",
             "% a body that is another macro is an alias: the same quantity already exists in macros_numbers.tex (load that file as well)"]
    k = 0
    for title, _, macros in groups:
        lines.append(f"% ---- {title}")
        for m in macros:
            k += 1
            if m.alias is not None:
                lines.append(f"\\newcommand{{\\{m.name}}}{{\\{m.alias}}} % {m.source}; alias, value {m.value}")
            else:
                lines.append(f"\\newcommand{{\\{m.name}}}{{{m.value}}} % {m.source}")
    return "\n".join(lines) + "\n", k


CATALOGUE_HEAD = """# Macros of `macros_kdd.tex`

Written by `scripts/kdd_macros.py` together with `paper_kdd/macros_kdd.tex`; do not edit. `python scripts/kdd_macros.py --check`
compares both files with the CSV tables.

How to read the table

* **Macro**: the name to type in the paper. Write `\\Name{}` when a space or a unit follows.
* **Prints**: the text the macro expands to (thousands separator shown as a comma). Shares are percentages without the
  per cent sign: write `\\Name{}\\,\\%`. Lengths in metres or km and durations in minutes or hours carry no unit either.
* **Meaning**: population or method, held-out group, window length, weighting and unit of the number. A window without
  output stays in every denominator and counts as not recovered.
* **Source**: the CSV file and the row and column the value is read from. "alias of" means that the macro expands to an
  existing macro of `macros_numbers.tex`, which holds the same quantity; the script stops if the two values differ.

Families: `Ds` dataset statistics (`DsRelease` the release set, `DsBench` the benchmark set), `Grp` composition of the two
held-out groups, `Pos` route recovery under different weightings and by window position, `Mb` no-output shares of the
rows of the trimmed main board. The held-out groups keep their fold names `test` and `few_shot_heldout` (macro tags
`Test`, `FewShot`); `Both` pools them. Platform statistics of the `Grp` family are with renamed platforms merged; the
as-logged counts of the `Ds` family (`Platforms`) are not merged, `PlatformsMerged` is.

Added on 2026-12-07 (at the end of the table, after the `Mb` family): the drive-equal and first-window route shares of
every other row of the trimmed main board (`Pos<Row>DriveEq...`, `Pos<Row>First...`), the share of middle windows
(`PosBeamMiddle...ShareOfAll`), the paired differences by window position on the same drives (`PosPair`, exploratory),
the paired difference supervised selector minus beam of the selection study (`SelVsBeam`), the time compensation and the
reported accuracy of the GNSS reference (`Gnss`) and the platform counts with renamed platforms merged
(`DsReleasePlatformsMerged`, `DsBenchPlatformsMerged`). Signed differences print a typographic minus (`$-$`).

Added later on 2026-12-07 (at the end of the table): the position comparison fixed before the position table was seen
(`PosPair...FirstMinusLater...`), the validation rules of the start-prior experiment E1 and the check of deviation D1
(`SpVal`), its frozen values (`SpFrozen`), and the per-edge against the vectorised advance of the reference filter on
validation windows (`PfAdv`).

Added on 2026-12-08 (at the end of the table): the results of the start-prior experiment E1 on the held-out groups
(`SpRes`; `Exact` is the exact start decoded with the vectorised advance, the comparator of the registered primary
comparisons, and `ExactPerEdge` the exact start of benchmark v1.1), the position comparison fixed in advance with the
windows pooled (`PosPair...FirstMinusLater...Pooled...`) and the largest number of validation windows of one driver
(`SpValLargestDriverN`).

"""


def catalogue(groups):
    """Text of MACROS_KDD.md: one table of every macro (name, printed value, meaning, source file and row)."""
    lines = [CATALOGUE_HEAD + f"{sum(len(m) for _, _, m in groups)} macros.", "", "| Macro | Prints | Meaning | Source |", "|---|---|---|---|"]
    for _, src, macros in groups:
        rel = os.path.relpath(src, paths.GPS_DIR)
        for m in macros:
            printed = m.value.replace("{,}", ",")
            source = f"`{rel}`: {m.source}" + (f"; alias of `\\{m.alias}`" if m.alias else "")
            assert "|" not in printed + source
            lines.append(f"| `\\{m.name}` | {printed} | {m.meaning} | {source} |")
    return "\n".join(lines) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true", help="compare with the files on disk and write nothing")
    a = ap.parse_args()
    groups = collect()
    text, k = build(groups)
    outputs = [(OUT, text), (CATALOGUE, catalogue(groups))]
    if a.check:
        ok = True
        for p, t in outputs:
            same = os.path.exists(p) and open(p).read() == t
            ok &= same
            print(f"{k} macros, {os.path.relpath(p, paths.GPS_DIR)} is {'up to date' if same else 'OUT OF DATE'}")
        sys.exit(0 if ok else 1)
    for p, t in outputs:
        os.makedirs(os.path.dirname(p), exist_ok=True)
        with open(p, "w") as f:
            f.write(t)
        print(f"{k} macros -> {os.path.relpath(p, paths.GPS_DIR)}")
    for title, _, macros in groups:
        print(f"  {len(macros):4d}  {title}")


if __name__ == "__main__":
    main()
