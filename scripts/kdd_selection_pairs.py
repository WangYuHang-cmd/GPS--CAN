#!/usr/bin/env python3
"""Paired selector minus beam on the selection cohort of the KDD paper (Table 3: the first eligible five-minute window
of each held-out drive, manifests/icde_agent_cohort.csv). reports/icde/tables/agent_pairs_w05.csv holds only the pairs
of the LLM agent (agent minus selector, agent minus beam); this script adds the supervised selector against the beam.

Method, the one of the other pairs (scripts/icde_agent_tables.py; its functions are imported, its main is never run):
  route  per window the route-recovered flag of each side, failure-aware (a window without output counts as not
         recovered); difference = mean over the cohort windows of (selector minus beam), in percentage points, with a
         95 percent interval from resampling drivers (cantraj.stats.mean_ci, the seed of the published tables). This is
         the call icde_agent_tables makes for a single-candidate system against the beam (d = rx - rA; mean_ci(d[0])).
  ADE    paired median and mean of (selector minus beam) in metres on the windows where both have an output
         (cantraj.stats.paired), with driver-clustered intervals.
Inputs: the selector of the frozen agent study (run icde_agent, stem selector__G3) and the beam of benchmark v1.1 (run
icde_v11, map_beam_steer__G3, protocol F-M-Hp), the same inputs as Table 3.

Checks before anything is written (the script stops if one fails):
  1  every row of reports/icde/tables/agent_pairs_w05.csv (agent minus selector and agent minus beam, both groups) is
     computed again with icde_agent_tables.pair_row from the same inputs; every route and ADE column must agree
     exactly (bit for bit; the CSV files are parsed with float_precision="round_trip", because the default parser of
     pandas can be one unit in the last place off; the largest difference, 0, is written to the output);
  2  the selector and beam route shares on the cohort equal the rows of reports/icde/tables/agent_w05.csv exactly;
  3  the route difference computed here equals the one pair_row gives for a one-row system (identical floats).

Output: reports/kdd/tables/selection_pairs_w05.csv, one row per held-out group: pair, fold, n, n_drivers, route_a_pct
(selector), route_b_pct (beam), route_diff_pp, route_lo_pp, route_hi_pp, n_out, ade_med_diff, ade_lo, ade_hi,
ade_mean_diff, ade_mean_lo, ade_mean_hi, n_boot, check_max_abs_diff. No per-window or per-driver value is written.

    python scripts/kdd_selection_pairs.py [--n-boot 1000] [--out PATH]
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "src"))
sys.path.insert(0, HERE)
from cantraj import paths, stats  # noqa: E402
import icde_agent_tables as A  # noqa: E402  (values, pair_row, A_STEM, A_RUN, PROTO; main is never called)

COHORT = os.path.join(paths.MANIFESTS, "icde_agent_cohort.csv")
AGENT_RUN, AGENT_TAG, SEL_STEM, SEEDS = "icde_agent", "agent_qwen3", "selector__G3", [0, 1, 2]
ICDE_TABLES = os.path.join(paths.REPORTS, "icde", "tables")
PUBLISHED_PAIRS = os.path.join(ICDE_TABLES, "agent_pairs_w05.csv")
PUBLISHED_ROWS = os.path.join(ICDE_TABLES, "agent_w05.csv")
OUT = os.path.join(paths.REPORTS, "kdd", "tables", "selection_pairs_w05.csv")
FOLDS = ["test", "few_shot_heldout"]
TOL = 0.0                                                    # exact: see check 1


def load():
    """Cohort, the agent-study scores and the beam rows of the cohort (as icde_agent_tables.main reads them)."""
    cohort = pd.read_csv(COHORT)
    cols = ["episode_id", "method", "protocol", "ade", "route_ok"]
    ep = pd.read_parquet(os.path.join(paths.SCORES, AGENT_RUN, "episodes_all.parquet"), columns=cols)
    ep_a = pd.read_parquet(os.path.join(paths.SCORES, A.A_RUN, "episodes_all.parquet"), columns=cols, filters=[("method", "==", A.A_STEM)])
    ep_a = ep_a[(ep_a.method == A.A_STEM) & (ep_a.protocol == A.PROTO) & ep_a.episode_id.isin(set(cohort.episode_id))]
    return cohort, ep, ep_a


def matrices(cohort, ep, ep_a, fold):
    """Window ids, drivers and the failure-aware route and ADE matrices of beam (1 x N), selector (1 x N), agent (S x N)."""
    c = cohort[cohort.fold == fold]
    ids, drivers = list(c.episode_id), c.driver.to_numpy()
    r_a, a_a = A.values(ep_a, A.A_STEM, ids, "route_ok")[None], A.values(ep_a, A.A_STEM, ids, "ade")[None]
    r_b, a_b = A.values(ep, SEL_STEM, ids, "route_ok")[None], A.values(ep, SEL_STEM, ids, "ade")[None]
    r_c = np.stack([A.values(ep, f"{AGENT_TAG}_s{s}__G3", ids, "route_ok") for s in SEEDS])
    a_c = np.stack([A.values(ep, f"{AGENT_TAG}_s{s}__G3", ids, "ade") for s in SEEDS])
    return ids, drivers, (r_a, a_a), (r_b, a_b), (r_c, a_c)


def reproduction_check(cohort, ep, ep_a, n_boot):
    """Check 1: the published agent pairs computed again; returns (largest absolute difference, number of values compared)."""
    pub = pd.read_csv(PUBLISHED_PAIRS, float_precision="round_trip")
    worst, n = 0.0, 0
    for fold in FOLDS:
        _, drivers, beam, sel, agent = matrices(cohort, ep, ep_a, fold)
        for other, (r_o, a_o) in (("selector", sel), ("beam", beam)):
            row = A.pair_row(f"agent_vs_{other}", fold, agent[0], agent[1], r_o, a_o, drivers, SEEDS, n_boot)
            p = pub[(pub.pair == row["pair"]) & (pub.fold == fold)]
            assert len(p) == 1, f"{PUBLISHED_PAIRS}: {len(p)} rows for {row['pair']} {fold}"
            p = p.iloc[0]
            for col in pub.columns:
                if col in ("pair", "fold"):
                    continue
                here, there = float(row[col]), float(p[col])
                d = 0.0 if (np.isnan(here) and np.isnan(there)) else abs(here - there)
                assert d <= TOL, f"reproduction of {row['pair']} {fold}, column {col}: published {there}, here {here}"
                worst, n = max(worst, d), n + 1
    return worst, n


def selector_vs_beam(cohort, ep, ep_a, fold, n_boot):
    ids, drivers, (r_a, a_a), (r_b, a_b), _ = matrices(cohort, ep, ep_a, fold)
    d = r_b - r_a
    m, (lo, hi) = stats.mean_ci(d[0], drivers, n_boot=n_boot)
    ref = A.pair_row("selector_vs_beam", fold, r_b, a_b, r_a, a_a, drivers, [0], n_boot)        # check 3
    assert (100 * m, 100 * lo, 100 * hi) == (ref["route_diff_pp"], ref["route_lo_pp"], ref["route_hi_pp"]), "route difference differs from pair_row"
    p = stats.paired(a_b[0], a_a[0], drivers, n_boot=n_boot)
    return dict(pair="selector_vs_beam", fold=fold, n=len(ids), n_drivers=int(len(np.unique(drivers))),
                route_a_pct=100 * float(r_b.mean()), route_b_pct=100 * float(r_a.mean()),
                route_diff_pp=100 * m, route_lo_pp=100 * lo, route_hi_pp=100 * hi, n_out=int(p.get("n", 0)),
                ade_med_diff=p.get("median", np.nan), ade_lo=p.get("median_lo", np.nan), ade_hi=p.get("median_hi", np.nan),
                ade_mean_diff=p.get("mean", np.nan), ade_mean_lo=p.get("mean_lo", np.nan), ade_mean_hi=p.get("mean_hi", np.nan))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n-boot", type=int, default=1000, help="driver resamples (the published agent tables use 1000)")
    ap.add_argument("--out", default=OUT)
    args = ap.parse_args()
    cohort, ep, ep_a = load()
    worst, n_cmp = reproduction_check(cohort, ep, ep_a, args.n_boot)
    print(f"check 1: {n_cmp} values of {os.path.relpath(PUBLISHED_PAIRS, paths.GPS_DIR)} reproduced, largest absolute difference {worst:.3g}")
    rows_pub = pd.read_csv(PUBLISHED_ROWS, float_precision="round_trip")
    rows = []
    for fold in FOLDS:
        r = selector_vs_beam(cohort, ep, ep_a, fold, args.n_boot)
        for name, col in (("selector", "route_a_pct"), ("beam", "route_b_pct")):          # check 2
            p = rows_pub[(rows_pub.row == name) & (rows_pub.fold == fold)]
            assert len(p) == 1 and abs(float(p.route_pct.iloc[0]) - r[col]) <= TOL, f"check 2: {name} {fold}: {p.route_pct.tolist()} against {r[col]}"
        rows.append(dict(r, n_boot=args.n_boot, check_max_abs_diff=worst))
    print("check 2: selector and beam route shares equal agent_w05.csv; check 3: route difference equals pair_row")
    t = pd.DataFrame(rows)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    t.to_csv(args.out, index=False, float_format="%.10g")
    pd.set_option("display.width", 200)
    print(t[["pair", "fold", "n", "n_drivers", "route_a_pct", "route_b_pct", "route_diff_pp", "route_lo_pp", "route_hi_pp", "n_out", "ade_med_diff", "ade_lo", "ade_hi"]]
          .round(3).to_string(index=False))
    print(f"written {os.path.relpath(args.out, paths.GPS_DIR)}")


if __name__ == "__main__":
    main()
