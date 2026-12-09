#!/usr/bin/env python3
"""kdd_identity_check.py: bit-identity of the default code path after the start-prior branches were added (KDD E1).

    python scripts/kdd_identity_check.py [--run kdd_identity] [--ref kdd_identity_ref] [--main-run icde_v11]

Compares every prediction file of --run with the file of the same protocol and stem in --ref (written by the unchanged
code on the same windows, manifests/kdd_identity_episodes.csv): same rows (episode, candidate, reference time) and a
maximum absolute difference of exactly 0.0 in every numeric column. Exit code 0 only if every file is identical.
With --main-run the reference is also compared, on the same windows, with the frozen main run (information only: it
tells whether the reference reproduces the published predictions; it does not change the exit code).
Only file names, row counts and differences are printed; no coordinates and no episode identifiers.
"""
import argparse
import glob
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
from cantraj import paths  # noqa: E402

KEYS = ["episode_id", "candidate_id", "t"]
NUM = ["pred_x_m", "pred_y_m", "pred_theta_rad", "prob"]


def load(run, proto, stem, episodes=None):
    files = sorted(glob.glob(os.path.join(paths.PREDS, run, proto, f"{stem}.part*.parquet")))
    if not files:
        return None
    df = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    if episodes is not None:
        df = df[df.episode_id.isin(episodes)]
    return df.sort_values(KEYS, kind="stable").reset_index(drop=True)


def compare(a, b):
    """(same_rows, {column: max abs diff}, n_rows). NaN equals NaN (a missing heading on both sides)."""
    if len(a) != len(b) or not all(np.array_equal(a[k].to_numpy(), b[k].to_numpy()) for k in KEYS):
        return False, {}, (len(a), len(b))
    diffs = {}
    for c in NUM:
        if (c in a.columns) != (c in b.columns):
            return False, {}, (len(a), len(b))
        if c not in a.columns:
            continue
        x, y = a[c].to_numpy(dtype=float), b[c].to_numpy(dtype=float)
        if not np.array_equal(np.isnan(x), np.isnan(y)):
            diffs[c] = float("inf")
            continue
        ok = ~np.isnan(x)
        diffs[c] = float(np.max(np.abs(x[ok] - y[ok]))) if ok.any() else 0.0
    return True, diffs, (len(a), len(b))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", default="kdd_identity")
    ap.add_argument("--ref", default="kdd_identity_ref")
    ap.add_argument("--main-run", default=None, help="also compare the reference with this run on the same windows (information only)")
    args = ap.parse_args()
    ref_files = sorted(glob.glob(os.path.join(paths.PREDS, args.ref, "*", "*.part*.parquet")))
    groups = sorted({(os.path.basename(os.path.dirname(f)), os.path.basename(f).split(".part")[0]) for f in ref_files})
    if not groups:
        raise SystemExit(f"no prediction files in run {args.ref}")
    worst, bad = 0.0, 0
    for proto, stem in groups:
        ref = load(args.ref, proto, stem)
        new = load(args.run, proto, stem)
        if new is None:
            print(f"{proto} {stem}: MISSING in {args.run}")
            bad += 1
            continue
        same, diffs, n = compare(new, ref)
        m = max(diffs.values()) if diffs else float("nan")
        ok = same and m == 0.0
        worst = max(worst, m) if same else float("inf")
        bad += not ok
        print(f"{proto} {stem}: windows {ref.episode_id.nunique()}, rows {n[0]} vs {n[1]}, same rows {same}, "
              f"max abs diff {m!r} ({', '.join(f'{c} {v!r}' for c, v in diffs.items())}) -> {'IDENTICAL' if ok else 'DIFFERENT'}")
        if args.main_run:
            main_df = load(args.main_run, proto, stem, set(ref.episode_id))
            if main_df is None or main_df.empty:
                print(f"  {args.main_run}: no rows for these windows")
            else:
                s2, d2, n2 = compare(ref, main_df)
                print(f"  reference vs {args.main_run}: rows {n2[0]} vs {n2[1]}, same rows {s2}, max abs diff {(max(d2.values()) if d2 else float('nan'))!r}")
    extra = sorted({(os.path.basename(os.path.dirname(f)), os.path.basename(f).split(".part")[0])
                    for f in glob.glob(os.path.join(paths.PREDS, args.run, "*", "*.part*.parquet"))} - set(groups))
    if extra:
        print(f"files only in {args.run}: {extra}")
        bad += len(extra)
    print(f"overall: {len(groups)} files, maximum absolute difference {worst!r}, {'ALL IDENTICAL' if bad == 0 else f'{bad} NOT IDENTICAL'}")
    sys.exit(0 if bad == 0 else 1)


if __name__ == "__main__":
    main()
