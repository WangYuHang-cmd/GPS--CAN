#!/usr/bin/env python3
"""Tuning list of the degradation experiment (KDD E2): one five-minute window per validation drive.

Rule (deterministic, fixed before any run of the experiment): for every drive of the validation fold, the eligible
five-minute windows that are also map_ok (start on the v2 map, every tile present) are sorted by their index k and ONE
is taken at the position

    int(sha256("<seed>|<driver>/<drive>").hexdigest(), 16) mod (number of such windows of the drive)

with the fixed seed string SEED below. Drives without such a window are left out. No error, success or output of any
method is consulted, and the test folds are never read. The file has the columns of manifests/icde_agent_val.csv
(episode_id, driver, drive, fold, k, t0_s) and carries no GPS-derived column. It differs from that list, which takes
the FIRST window of each drive: a seeded position spreads the tuning windows over the whole drive.

    python scripts/kdd_build_val_tune.py            # -> manifests/kdd_val_tune.csv, reports/kdd/tables/val_tune_counts.csv

An existing output with different content is never overwritten (pass --overwrite to replace it on purpose).
"""
import argparse
import hashlib
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
from cantraj import paths  # noqa: E402

SEED = "kdd_val_tune_v1"
FOLD = "val"
WIN = "w05"
COLUMNS = ["episode_id", "driver", "drive", "fold", "k", "t0_s"]


def seeded_index(seed, driver, drive, n):
    """Position of the chosen window among the n candidate windows of a drive."""
    return int(hashlib.sha256(f"{seed}|{driver}/{drive}".encode()).hexdigest(), 16) % n


def build(man, map_ok, seed=SEED, fold=FOLD, win=WIN):
    """man: episode manifest rows; map_ok: frame with episode_id, map_ok. Returns the tuning list."""
    m = man[(man.win == win) & man.eligible_main & (man.fold == fold)].merge(map_ok[["episode_id", "map_ok"]], on="episode_id", how="left")
    m = m[m.map_ok.fillna(False).astype(bool)].sort_values(["driver", "drive", "k"], kind="stable")
    rows = []
    for (driver, drive), g in m.groupby(["driver", "drive"], sort=True):
        rows.append(g.iloc[seeded_index(seed, driver, drive, len(g))])
    out = pd.DataFrame(rows, columns=m.columns)[COLUMNS].reset_index(drop=True)
    return out, m


def counts(sel, cand, seed):
    per_drive = cand.groupby(["driver", "drive"]).size()
    first = int((sel.set_index(["driver", "drive"]).k == cand.groupby(["driver", "drive"]).k.min()).sum())
    return pd.DataFrame([dict(seed=seed, fold=FOLD, win=WIN, n_windows=len(sel), n_drives=sel[["driver", "drive"]].drop_duplicates().shape[0],
                              n_drivers=sel.driver.nunique(), n_candidate_windows=len(cand), candidates_per_drive_median=float(per_drive.median()),
                              candidates_per_drive_max=int(per_drive.max()), n_first_window_chosen=first)])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seed", default=SEED)
    ap.add_argument("--out", default=os.path.join(paths.MANIFESTS, "kdd_val_tune.csv"))
    ap.add_argument("--counts-out", default=os.path.join(paths.REPORTS, "kdd", "tables", "val_tune_counts.csv"))
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()
    man = pd.read_parquet(os.path.join(paths.MANIFESTS, "episode_manifest_v1.parquet"),
                          columns=["episode_id", "driver", "drive", "win", "k", "t0_s", "fold", "eligible_main"])
    me = pd.read_parquet(os.path.join(paths.MANIFESTS, "episode_map_v11.parquet"), columns=["episode_id", "map_ok"])
    sel, cand = build(man, me, args.seed)
    assert set(sel.fold) == {FOLD} and sel.episode_id.is_unique and not sel[["driver", "drive"]].duplicated().any()
    text = sel.to_csv(index=False)
    if os.path.exists(args.out) and open(args.out).read() != text and not args.overwrite:
        raise SystemExit(f"{args.out} exists with different content; not overwritten (pass --overwrite to replace it)")
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as f:
        f.write(text)
    cnt = counts(sel, cand, args.seed)
    cnt["sha256"] = hashlib.sha256(text.encode()).hexdigest()
    os.makedirs(os.path.dirname(args.counts_out), exist_ok=True)
    cnt.to_csv(args.counts_out, index=False)
    print(cnt.drop(columns="sha256").to_string(index=False))
    print(f"{args.out}: {len(sel)} windows, sha256 {cnt.sha256.iloc[0]}")


if __name__ == "__main__":
    main()
