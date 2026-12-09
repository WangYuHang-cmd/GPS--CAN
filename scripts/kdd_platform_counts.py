#!/usr/bin/env python3
"""Number of vehicle platforms in the release set and in the benchmark set, with renamed platforms merged.

The counts of reports/kdd/tables/dataset_stats.csv (key n_platforms) compare platform names as logged, so a platform
that the upstream car-interface library renamed counts under both names. This script merges the names with the rename
table of the group tables (scripts/kdd_group_tables.py, PLATFORM_RENAMES: older name -> current name, the table behind
every "renamed platforms merged" statistic of the paper) and counts again.

Populations and platform names exactly as scripts/kdd_dataset_stats.py, whose load() is imported (it reads the
manifests and writes nothing): release = drives of the paired corpus (GPS manifest status "ok", set "main", Controlled
supplement dropped); benchmark = drives with at least one eligible episode. The platform of a drive is its name in
manifests/drive_platform.csv; a missing or "mock" platform is unconfirmed and not counted.

PLATFORM_RENAMES was derived on the platform names of the episode manifest. A released drive without episodes can
carry a name the manifest does not have; with --fingerprints <car/fingerprints.py of the upstream library> the script
applies the upstream migration table to every confirmed name of both populations and counts the names that table
renames but PLATFORM_RENAMES does not list. The merged counts always use PLATFORM_RENAMES.

Checks (the script stops if one fails): the as-logged platform and brand counts equal dataset_stats.csv; merging never
changes the brand (first token) of a name.

Output: reports/kdd/tables/platform_counts.csv with columns population, key, value, note. Keys: n_platforms_as_logged,
n_platforms_renames_merged, n_names_merged_away (the as-logged count minus the merged count), n_names_renamed (as-logged names that PLATFORM_RENAMES replaces), n_brands, and with --fingerprints
n_names_upstream_renames_missing. Counts only; no drive, driver or platform name is written.

    python scripts/kdd_platform_counts.py [--fingerprints PATH] [--out PATH]
"""
import argparse
import os
import sys

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "src"))
sys.path.insert(0, HERE)
from cantraj import paths  # noqa: E402
import kdd_dataset_stats as DS  # noqa: E402  (load(): the two drive tables; its main is never run)
from kdd_group_tables import PLATFORM_RENAMES, merged_platform, upstream_renames  # noqa: E402

OUT = os.path.join(paths.REPORTS, "kdd", "tables", "platform_counts.csv")
STATS = os.path.join(paths.REPORTS, "kdd", "tables", "dataset_stats.csv")


def brand(name):
    return str(name).split("_")[0]


def counts(drives, upstream=None):
    """Counts of one population (drive table of kdd_dataset_stats.load)."""
    names = set(drives.platform.dropna())
    merged = {merged_platform(x) for x in names}
    assert all(brand(merged_platform(x)) == brand(x) for x in names), "a rename changes the brand of a platform"
    out = dict(n_platforms_as_logged=len(names), n_platforms_renames_merged=len(merged),
               n_names_merged_away=len(names) - len(merged),
               n_names_renamed=sum(1 for x in names if x in PLATFORM_RENAMES), n_brands=len({brand(x) for x in names}))
    if upstream is not None:
        out["n_names_upstream_renames_missing"] = sum(1 for x in names if upstream.get(x, x) != x and x not in PLATFORM_RENAMES)
    return out


NOTE = {"n_platforms_as_logged": "distinct confirmed platform names as logged (equals n_platforms of dataset_stats.csv)",
        "n_platforms_renames_merged": "distinct confirmed platforms after an older name is replaced by its current name (PLATFORM_RENAMES of kdd_group_tables.py)",
        "n_names_merged_away": "as-logged names that merging removes: the as-logged count minus the merged count",
        "n_names_renamed": "as-logged names that PLATFORM_RENAMES replaces (merged away or renamed only)",
        "n_brands": "brands (first token of the name); merging never changes it",
        "n_names_upstream_renames_missing": "as-logged names that the upstream migration table renames but PLATFORM_RENAMES does not list"}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--fingerprints", help="car/fingerprints.py of the upstream car-interface library (checks the rename table on every name)")
    ap.add_argument("--out", default=OUT)
    args = ap.parse_args()
    upstream = upstream_renames(args.fingerprints) if args.fingerprints else None
    tables = DS.load()
    st = pd.read_csv(STATS, keep_default_na=False)
    rows = []
    for pop in ("release", "benchmark"):
        c = counts(tables[pop], upstream)
        for key, ref in (("n_platforms_as_logged", "n_platforms"), ("n_brands", "n_brands")):
            want = st[(st.population == pop) & (st.key == ref)].value.astype(float)
            assert len(want) == 1 and int(want.iloc[0]) == c[key], f"{pop} {key}: {c[key]} here, {want.tolist()} in dataset_stats.csv"
        rows += [dict(population=pop, key=k, value=v, note=NOTE[k]) for k, v in c.items()]
    t = pd.DataFrame(rows)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    t.to_csv(args.out, index=False)
    print(t[["population", "key", "value"]].to_string(index=False))
    print(f"written {os.path.relpath(args.out, paths.GPS_DIR)}")


if __name__ == "__main__":
    main()
