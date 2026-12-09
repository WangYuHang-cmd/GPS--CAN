#!/usr/bin/env python3
"""kdd_pf_advance_val.py: effect of the advance step of the exact-start map particle filter, VALIDATION fold only.

Pre-registration reports/kdd/prereg_E1_start_prior.md, amendment A11 (not an outcome of E1). The per-edge advance of the
frozen benchmark v1.1 filter re-processes a particle that hops onto an edge handled later in the same round (amendment
A2); the vectorised advance does not. This script sizes the difference on the validation windows of run kdd_dev, from
the official scores (scripts/score.py must have scored the run for fold val first):

    PYTHON scripts/score.py --run kdd_dev --manifest manifests/episode_manifest_v1.parquet --eligible-only --folds val --workers 2 --resume
    PYTHON scripts/kdd_pf_advance_val.py [--run kdd_dev]

Rows compared on the same windows (manifests/icde_agent_val.csv, eligible, map-ok, five-minute):
  heading known, online read-out (the configuration of the main-board filter row): map_pf_steer against map_pf_steer_vec
  heading unknown, lineage read-out: map_pf_steer_lineage against map_pf_steer_lineage_vec
  noise floor: map_pf_steer_lineage_s1 (per-edge advance, filter seed 1) against map_pf_steer_lineage (seed 0)
  heading unknown, lineage read-out, filter seed 1 (deviation D1, written by scripts/run_kdd_start_val2.sh):
    map_pf_steer_lineage_s1_vec (vectorised advance) against map_pf_steer_lineage_s1 (per-edge advance)
A window the runner attempted without writing a prediction is a failure (route not recovered, infinite error) and stays
in the denominator; a window that was never attempted makes the row incomplete, and the table is then written only with
--allow-incomplete. Intervals resample drivers (cantraj.stats). Output: reports/kdd/tables/pf_advance_val.csv.
Nothing here reads the test or few-shot folds, and no identifier or coordinate is printed.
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
import kdd_start_tables as KS  # noqa: E402  (imported for read_attempts; never run as a program here)

ROWS = [  # key, protocol, stem, description
    ("online_hp_per_edge", "O-M-Hp", "map_pf_steer__G3", "heading known, online read-out, per-edge advance (v1.1)"),
    ("online_hp_vec", "O-M-Hp", "map_pf_steer_vec__G3", "heading known, online read-out, vectorised advance"),
    ("lineage_hm_per_edge", "F-M-Hm", "map_pf_steer_lineage__G3", "heading unknown, lineage read-out, per-edge advance (v1.1)"),
    ("lineage_hm_vec", "F-M-Hm", "map_pf_steer_lineage_vec__G3", "heading unknown, lineage read-out, vectorised advance"),
    ("lineage_hm_per_edge_s1", "F-M-Hm", "map_pf_steer_lineage_s1__G3", "heading unknown, lineage read-out, per-edge advance, filter seed 1"),
    ("lineage_hm_vec_s1", "F-M-Hm", "map_pf_steer_lineage_s1_vec__G3", "heading unknown, lineage read-out, vectorised advance, filter seed 1"),
]
PAIRS = [  # label, a, b  (a minus b)
    ("vectorised minus per-edge (heading known, online)", "online_hp_vec", "online_hp_per_edge"),
    ("vectorised minus per-edge (heading unknown, lineage)", "lineage_hm_vec", "lineage_hm_per_edge"),
    ("noise floor: seed 1 minus seed 0 (heading unknown, lineage, per-edge)", "lineage_hm_per_edge_s1", "lineage_hm_per_edge"),
    ("vectorised minus per-edge (heading unknown, lineage, filter seed 1)", "lineage_hm_vec_s1", "lineage_hm_per_edge_s1"),
]


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--run", default="kdd_dev")
    ap.add_argument("--manifest", default=os.path.join(paths.MANIFESTS, "episode_manifest_v1.parquet"))
    ap.add_argument("--map-episodes", default=os.path.join(paths.MANIFESTS, "episode_map_v11.parquet"))
    ap.add_argument("--cohort", default=os.path.join(paths.MANIFESTS, "icde_agent_val.csv"))
    ap.add_argument("--out", default=os.path.join(paths.REPORTS, "kdd", "tables"))
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--allow-incomplete", action="store_true")
    args = ap.parse_args()

    man = pd.read_parquet(args.manifest, columns=["episode_id", "driver", "drive", "fold", "win", "eligible_main"])
    man = man[man.eligible_main & (man.fold == "val") & (man.win == "w05")]
    if set(man.fold.unique()) - {"val"}:
        raise SystemExit("this script reads the validation fold only")
    ok = set(pd.read_parquet(args.map_episodes, columns=["episode_id", "map_ok"]).query("map_ok").episode_id)
    listed = pd.read_csv(args.cohort)
    coh = man[man.episode_id.isin(set(listed.episode_id) & ok)][["episode_id", "driver"]].drop_duplicates("episode_id").reset_index(drop=True)
    ids, drv = coh.episode_id.to_numpy(), coh.driver.to_numpy()
    print(f"validation cohort: {len(listed)} listed, {len(coh)} eligible and map-ok, {coh.driver.nunique()} drivers", flush=True)

    sc_path = os.path.join(paths.SCORES, args.run, "episodes_all.parquet")
    if not os.path.exists(sc_path):
        raise SystemExit(f"{sc_path} is missing: score the run for fold val first (see the module text)")
    ep = pd.read_parquet(sc_path, columns=["episode_id", "method", "protocol", "win", "ade", "route_ok"],
                         filters=[("method", "in", sorted({st for _, _, st, _ in ROWS}))])
    ep = ep[ep.win == "w05"]

    W, rows, complete = {}, [], {}
    for key, proto, st, desc in ROWS:
        g = ep[(ep.method == st) & (ep.protocol == proto)].drop_duplicates("episode_id").set_index("episode_id")
        att, partial = KS.read_attempts(args.run, proto, st)
        if g.empty and not att:
            print(f"{st} ({proto}): no score and no attempt record (the chain step did not run)", flush=True)
            continue
        ade = g.ade.reindex(ids).to_numpy(dtype=float)
        scored = ~np.isnan(ade)
        ade = np.where(scored, ade, np.inf)                       # no output: infinite error
        route = g.route_ok.reindex(ids).astype(float).fillna(0.0).to_numpy()
        attempted = scored | np.isin(ids, list(att))
        n_na = int((~attempted).sum())
        complete[key] = bool(n_na == 0 and not partial)
        W[key] = pd.DataFrame(dict(episode_id=ids, driver=drv, ade=ade, route=route))
        r, (rlo, rhi) = stats.mean_ci(route, drv, args.n_boot)
        med, (mlo, mhi) = stats.seed_median(ade[None, :], drv, args.n_boot)      # nearest-rank bounds: never undefined
        rows.append(dict(kind="configuration", key=key, protocol=proto, method=st, description=desc, n=len(ids), n_drivers=int(len(np.unique(drv))),
                         n_no_output=int((~scored & attempted).sum()), n_not_attempted=n_na, partial=bool(partial), complete=complete[key],
                         route_recovered=r, route_recovered_lo=rlo, route_recovered_hi=rhi, ade_median_m=med, ade_median_lo=mlo, ade_median_hi=mhi))
        if not complete[key]:
            print(f"{st} ({proto}): INCOMPLETE ({n_na} windows never attempted, partial flush {bool(partial)})", flush=True)
    for label, a, b in PAIRS:
        if a not in W or b not in W:
            continue
        j = W[a].merge(W[b], on=["episode_id", "driver"], suffixes=("_a", "_b"))
        d = j.route_a.to_numpy() - j.route_b.to_numpy()
        m, (lo, hi) = stats.mean_ci(d, j.driver.to_numpy(), args.n_boot)
        p = stats.paired(j.ade_a.to_numpy(), j.ade_b.to_numpy(), j.driver.to_numpy(), args.n_boot)   # windows where both have an output
        rows.append(dict(kind="paired difference", key=f"{a} minus {b}", description=label, n=len(j), n_drivers=int(j.driver.nunique()),
                         complete=bool(complete[a] and complete[b]),
                         route_recovered=m, route_recovered_lo=lo, route_recovered_hi=hi,
                         route_excludes_zero=bool(lo > 0 or hi < 0),
                         n_route_changed=int((d != 0).sum()), n_route_gained=int((d > 0).sum()), n_route_lost=int((d < 0).sum()),
                         ade_n_both_output=p.get("n", 0), ade_median_m=p.get("median", np.nan), ade_median_lo=p.get("median_lo", np.nan),
                         ade_median_hi=p.get("median_hi", np.nan), ade_mean_m=p.get("mean", np.nan), ade_mean_lo=p.get("mean_lo", np.nan),
                         ade_mean_hi=p.get("mean_hi", np.nan), share_a_closer=p.get("win_a", np.nan)))
    if not rows:
        raise SystemExit(f"no row found in run {args.run}")
    df = pd.DataFrame(rows)
    if not df.complete.all() and not args.allow_incomplete:
        raise SystemExit("at least one row is incomplete: nothing written (pass --allow-incomplete to write the table with its completeness columns)")
    os.makedirs(args.out, exist_ok=True)
    out = os.path.join(args.out, "pf_advance_val.csv")
    df.to_csv(out, index=False, float_format="%.10g")
    print(f"wrote {out} ({len(df)} rows)")
    show = df[["kind", "description", "n", "complete", "route_recovered", "route_recovered_lo", "route_recovered_hi", "ade_median_m", "ade_median_lo", "ade_median_hi"]].copy()
    for c in ("route_recovered", "route_recovered_lo", "route_recovered_hi"):
        show[c] = (100 * show[c]).round(1)
    for c in ("ade_median_m", "ade_median_lo", "ade_median_hi"):
        show[c] = show[c].round(1)
    print(show.to_string(index=False))
    pr = df[df.kind == "paired difference"]
    for r in pr.itertuples(index=False):
        reading = "interval excludes zero" if r.route_excludes_zero else "interval includes zero: no clear evidence of a difference"
        print(f"{r.description}: route recovered {100 * r.route_recovered:+.1f} points [{100 * r.route_recovered_lo:+.1f}, {100 * r.route_recovered_hi:+.1f}] ({reading}); "
              f"{r.n_route_gained} windows gained, {r.n_route_lost} lost")


if __name__ == "__main__":
    main()
