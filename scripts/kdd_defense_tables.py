#!/usr/bin/env python3
"""kdd_defense_tables.py: selection, checks and tables of the adapted-attacker experiment (KDD E2).

Specification: reports/kdd/prereg_E2_defense.md (sections 2, 3, 5, 7 and 8 and the operational addendum of part 1).
Chains: scripts/run_kdd_defense_val.sh (run kdd_defense_val, validation fold, the windows of manifests/kdd_val_tune.csv)
and scripts/run_kdd_defense.sh (run kdd_defense, folds test and few_shot_heldout, all eligible five-minute windows).
Both chains take their list of passes from this script (--print-passes), so the stems they write are the stems read
here: <baseline>_<tag>__<group>, tag = a level of adapted.LEVELS / adapted.RESERVE_LEVELS or `clean` (nothing degraded).

    python scripts/kdd_defense_tables.py --val [--run kdd_defense_val] [--write-frozen]

Validation selection (fold val only). The scores of the run are restricted, episode by episode, to the windows of the
tuning list; the expected windows are the listed windows that are eligible, pass the unchanged map rule and have speed
and steering valid. For every level: the key of section 5 (route recovery, then path recall at 50 m, then median ADE;
an expected window without output is not recovered and has an infinite error) for every variant of the level's family
and for the five candidates, the adapted variant, the attacker shown, the break criterion of section 3 and the reserve
rule of section 2, each with driver-clustered paired intervals. Ties keep the registered order: the variant table of
section 4 for the variants (its first row is the fixed beam), the list of section 5 for the candidates.
Output: defense_val_selection.csv (kind = reference, variant, candidate, break or reserve). --write-frozen also writes
reports/kdd/defense_frozen.json; an existing file is never overwritten, and nothing is frozen from an incomplete row,
from a subset of the levels, from another run than kdd_defense_val or from another list than the registered one. The
file records the run, the sha256 of the tuning list and of the selection table it was written with; a frozen file that
names another run or another tuning list is refused wherever it is read.

    python scripts/kdd_defense_tables.py [--run kdd_defense] [--frozen reports/kdd/defense_frozen.json]

Evaluation tables (folds test and few_shot_heldout, each on its own), with the frozen choice of every level:
  defense_identity.csv   the fixed beam of this run (adp_beam_r0_h15_g03_l02_<tag>) against the published row
                         map_beam_steer_<tag> of run icde_probe on the same windows, for the 13 existing levels: same
                         rows and a maximum absolute difference of exactly 0.0 (also the speed-only beam on the existing
                         speed levels, and the filter where this run holds it). status: identical; different (also when
                         a pass that is not finished differs on the predictions it has written, column compared_on);
                         incomplete (the pass of this run is not finished and the predictions it has written are the
                         published rows, so nothing can be said yet about the others); not run. The comparison is made
                         every time the tables are written: there is no option to leave it out
  defense_w05.csv        one row per population (all eligible five-minute windows; the one-window-per-drive cohort),
                         level, fold and row: fixed filter, fixed beam, adapted beam (frozen variant), shown attacker,
                         speed-only beam clean, speed-only beam released, steering beam clean. The fixed filter of the
                         13 existing levels is the published row of run icde_probe (read only). Column
                         published_identity: the outcome of the comparisons above for the level
  privacy_utility.csv    defense_w05.csv joined with utility_levels.csv (scripts/kdd_utility.py --evaluation) on the
                         primary proxy of the level's panel (section 7); the join stops with a message when that file
                         is missing (--join-only repeats the join alone)
--identity-only makes the comparison alone, from the prediction files (the evaluation chain calls it). Exit code 0:
every comparison identical; 1: a comparison is different; 2: none is different, but a pass is missing or not finished.

Denominators and completeness (model: scripts/kdd_start_tables.py). A window is attempted for a stem when the runner
wrote a prediction for it or recorded it in its timing or skipped file. An attempted window without a prediction is a
failure of the method and stays in every denominator. Not failures, and never counted as such in silence: a window the
runner never attempted, a prediction that was not scored, a part that is still a partial flush, a row without any file,
a part that was not written from a release or with another spec than its level. They are listed and nothing is written;
--allow-incomplete writes flagged tables anyway (such a window then counts as no output, visibly). Flagged tables and
tables of a subset of the levels (--levels) are for inspection only and need their own --out: the report directory
holds tables from complete rows only.
Interval of the median ADE: the interpolated percentile bounds of the published tables (stats.median_inf through
icde_tables.summarise). Such a bound is undefined (NaN) when it falls between infinite resampled medians, which happens
when close to half of the windows have no output; it is then the nearest-rank bound of the same resamples
(stats.seed_median), a resampled median or +inf.
No coordinate, no episode identifier and no drive name is printed or written.
"""
import argparse
import datetime
import glob
import hashlib
import json
import os
import sys

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import icde_tables as T  # noqa: E402  (functions only: expected windows and the failure-aware summary)
from cantraj import paths, stats  # noqa: E402
from cantraj.baselines import adapted  # noqa: E402
from kdd_identity_check import KEYS, compare  # noqa: E402  (same rows and maximum absolute difference of two prediction frames)

VAL_RUN, EVAL_RUN, PROBE_RUN = "kdd_defense_val", "kdd_defense", "icde_probe"
EVAL_FOLDS = ("test", "few_shot_heldout")
WIN = "w05"
CLEAN = "clean"
FILTER, FILTER_PROTO = "map_pf_steer", "O-M-Hp"
BEAM_PROTO = "F-M-Hp"
FIXED_BEAM = adapted.DEFAULT_VARIANT                           # adp_beam_r0_h15_g03_l02 = map_beam_steer, bit for bit
SPEED_ONLY, SPEED_ONLY_ADAPTED = adapted.SPEED_ONLY_VARIANTS   # adp_beam_none_r0 (= map_beam_none), adp_beam_none_r1
PUBLISHED = {FIXED_BEAM: "map_beam_steer", SPEED_ONLY: "map_beam_none", FILTER: FILTER}   # baseline names of run icde_probe
# the five candidates of section 5 in the registered order (ties keep it); the first three are the steering attackers
CANDIDATES = ("fixed_filter", "fixed_beam", "adapted_beam", "speed_only_beam", "adapted_speed_only_beam")
STEERING_CANDIDATES = CANDIDATES[:3]
CANDIDATE_LABEL = {"fixed_filter": "fixed filter", "fixed_beam": "fixed beam", "adapted_beam": "adapted beam",
                   "speed_only_beam": "speed-only beam", "adapted_speed_only_beam": "adapted speed-only beam"}
KEY = ("route_ok", "path_recall50", "ade_median")              # selection key of section 5
VARIANT_ORDER = {name: i for i, name in enumerate(adapted.variant_params())}   # order of the variant table of section 4
# section 2: reserve level -> the strongest registered level of its operation
RESERVE_OF = {"sn50": "sn20", "pq20": "pq10", "s002hz": "s005hz"}
# section 7: primary proxy of a panel (the joint level is shown with both)
PRIMARY_PROXY = {"steer": ("steer_reversal_rate",), "speed": ("harsh_brake_3.0_f1",), "joint": ("steer_reversal_rate", "harsh_brake_3.0_f1")}
REGISTERED_TUNE_SHA12 = "ff6b51406d37"                         # section 6: first 12 digits of the sha256 of the tuning list
GRIDS = (("existing", adapted.EXISTING_LEVELS), ("new", adapted.NEW_LEVELS), ("reserve", adapted.RESERVE_LEVELS))
OPERATION = {"quant": "quantisation", "hold": "sample and hold", "noise": "offset noise", "delay": "time delay",
             "sign": "direction only", "joint": "joint", "none": "none"}
ROWS = ("fixed filter", "fixed beam", "adapted beam (frozen variant)", "shown attacker", "speed-only beam clean",
        "speed-only beam released", "steering beam clean")
STAT_COLS = ["n_expected", "n_output", "n_no_output", "n_failed", "n_not_attempted", "n_unscored", "partial", "complete", "n_drivers",
             "route_ok", "route_ok_lo", "route_ok_hi", "path_recall50", "ade_median", "ade_lo", "ade_hi"]
IDENTITY_CHUNK_ROWS = 1_500_000
IDENTITY_STATUS = ("identical", "not run", "incomplete", "different")   # outcomes of a comparison with the published sweep, the worst last
NO_PUBLISHED_ROW = "no published row"                                  # a level outside the published sweep: nothing to compare
_EMPTY = pd.DataFrame(columns=["episode_id", "protocol", "method", "ade", "route_ok", "path_recall50"])

assert set(RESERVE_OF) == set(adapted.RESERVE_LEVELS) and all(
    s in adapted.LEVELS and adapted.LEVELS[s][1:] == adapted.RESERVE_LEVELS[r][1:] for r, s in RESERVE_OF.items()), "reserve levels changed"
assert VARIANT_ORDER[FIXED_BEAM] == 0, "the fixed beam must be the first row of the variant table"


# ---------------------------------------------------------------------------------------------------------------------
# Grid, stems and passes
def level_info(tag):
    """level, spec, family (steer, speed, joint), operation and status (existing, new, reserve) of a level tag."""
    if tag == CLEAN:
        return dict(level=CLEAN, spec="", family="none", operation=OPERATION["none"], status=CLEAN)
    for status, grid in GRIDS:
        if tag in grid:
            spec, family, operation = grid[tag]
            return dict(level=tag, spec=spec, family=family, operation=OPERATION[operation], status=status)
    raise SystemExit(f"unknown level {tag!r}")


def all_levels():
    """The 26 level tags in the order of the table of section 2: existing, new, reserve."""
    return [tag for _, grid in GRIDS for tag in grid]


def speed_tag(tag):
    """Tag of the stems of the speed-only beam on a level: the level itself when it degrades the speed, `clean`
    otherwise (a steering level leaves the speed-only beam unchanged, section 5)."""
    return tag if "G1" in adapted.variants_for_level(tag) else CLEAN


def family_variants(tag):
    """G3 variants of the level's family in the order of the variant table of section 4 (the fixed beam first)."""
    return sorted(adapted.variants_for_level(tag)["G3"], key=VARIANT_ORDER.__getitem__)


def stem(baseline, tag, group):
    return f"{baseline}_{tag}__{group}"


def candidate_rows(tag, variant):
    """The five candidates of section 5 for a level, in the registered order:
    (candidate, baseline, group, protocol, tag of the stem)."""
    sp = speed_tag(tag)
    return [("fixed_filter", FILTER, "G3", FILTER_PROTO, tag), ("fixed_beam", FIXED_BEAM, "G3", BEAM_PROTO, tag),
            ("adapted_beam", variant, "G3", BEAM_PROTO, tag), ("speed_only_beam", SPEED_ONLY, "G1", BEAM_PROTO, sp),
            ("adapted_speed_only_beam", SPEED_ONLY_ADAPTED, "G1", BEAM_PROTO, sp)]


def clean_passes():
    return [(CLEAN, CLEAN, "G3", BEAM_PROTO, "", [FIXED_BEAM]), (CLEAN, CLEAN, "G1", BEAM_PROTO, "", [SPEED_ONLY, SPEED_ONLY_ADAPTED]),
            (CLEAN, CLEAN, "G3", FILTER_PROTO, "", [FILTER])]


def val_passes():
    """Passes of the validation chain: (phase, tag, group, protocol, spec, baselines). Phases in run order: clean, new,
    reserve, existing. Every pass is run with --release-only."""
    out = clean_passes()
    for phase, grid in (("new", adapted.NEW_LEVELS), ("reserve", adapted.RESERVE_LEVELS), ("existing", adapted.EXISTING_LEVELS)):
        for tag in grid:
            v, spec = adapted.variants_for_level(tag), grid[tag][0]
            out.append((phase, tag, "G3", BEAM_PROTO, spec, list(v["G3"])))
            out.append((phase, tag, "G3", FILTER_PROTO, spec, [FILTER]))
            if "G1" in v:
                out.append((phase, tag, "G1", BEAM_PROTO, spec, list(v["G1"])))
    return out


def eval_passes(frozen, filter_check=()):
    """Passes of the evaluation chain from the frozen file. Phases in run order: clean, identity (the first existing
    level, after which the chain compares the fixed beam with the published sweep), existing, new, reserve (promoted
    levels), check (optional: the filter on existing levels, only to compare it with the published sweep).
    Per level: one G3 pass with the fixed beam and the frozen adapted variant (one baseline when they coincide); the
    filter on new and promoted levels (the published rows are used on existing levels); the two speed-only variants
    on speed and joint levels."""
    out, first = clean_passes(), True
    for tag in frozen["evaluation_levels"]:
        info, variant = level_info(tag), frozen["levels"][tag]["adapted_variant"]
        phase = info["status"]
        if phase == "existing" and first:
            phase, first = "identity", False
        out.append((phase, tag, "G3", BEAM_PROTO, info["spec"], [FIXED_BEAM] + ([variant] if variant != FIXED_BEAM else [])))
        if info["status"] != "existing":
            out.append((phase, tag, "G3", FILTER_PROTO, info["spec"], [FILTER]))
        if speed_tag(tag) == tag:
            out.append((phase, tag, "G1", BEAM_PROTO, info["spec"], [SPEED_ONLY, SPEED_ONLY_ADAPTED]))
    for tag in filter_check:
        if tag not in adapted.EXISTING_LEVELS:
            raise SystemExit(f"--filter-check {tag}: only an existing level has a published filter row to compare with")
        out.append(("check", tag, "G3", FILTER_PROTO, level_info(tag)["spec"], [FILTER]))
    return out


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def check_tune_list(path):
    """The tuning list must be the registered one (section 6)."""
    sha = sha256_file(path)
    if not sha.startswith(REGISTERED_TUNE_SHA12):
        raise SystemExit(f"{path}: sha256 {sha[:12]} is not the registered tuning list ({REGISTERED_TUNE_SHA12}, pre-registration section 6)")
    return sha


# ---------------------------------------------------------------------------------------------------------------------
# Runs: scores, attempts, row statistics
def parquet_episode_ids(path):
    """Episode ids of a prediction file, from the dictionary of the episode_id column only."""
    ids = set()
    pf = pq.ParquetFile(path, read_dictionary=["episode_id"])
    for rg in range(pf.num_row_groups):
        for ch in pf.read_row_group(rg, columns=["episode_id"]).column("episode_id").chunks:
            d = ch.dictionary.to_pylist()
            ids.update(d[i] for i in np.unique(ch.indices.to_numpy(zero_copy_only=False)))
    return ids


class Run:
    """Scores (per protocol and stem), skip reasons and attempt records of one run. release: the parts of the run must
    have been written from a release (--release-only); False for the published sweep."""

    def __init__(self, name, ep, skipped, preds_dir, release=True):
        self.name, self.skipped, self.preds_dir, self.release = name, skipped or {}, preds_dir, release
        self.by = {k: g for k, g in ep.groupby(["protocol", "method"], sort=False)} if len(ep) else {}
        self._att, self._rows = {}, {}

    def scores(self, proto, st):
        return self.by.get((proto, st), _EMPTY)

    def files(self, proto, st):
        return sorted(glob.glob(os.path.join(self.preds_dir, proto, f"{st}.part*.parquet")))

    def attempts(self, proto, st):
        """What the runner left for a stem (model: read_attempts of scripts/kdd_start_tables.py): the windows with a
        prediction, the windows it attempted (a prediction, a timing row of the protocol, output or failure, or a
        skipped row with its reason), the drives it could not load, whether a part meta is still a partial flush, and
        the part metas."""
        if (proto, st) in self._att:
            return self._att[(proto, st)]
        d = os.path.join(self.preds_dir, proto)
        pred, att, metas = set(), set(), []
        files = self.files(proto, st)
        for f in files:
            pred |= parquet_episode_ids(f)
        for f in sorted(glob.glob(os.path.join(d, f"{st}.part*.timing.csv"))):
            t = pd.read_csv(f)
            att |= set(t.key[t.protocol == proto].astype(str))
        for f in sorted(glob.glob(os.path.join(d, f"{st}.part*.skipped.csv"))):
            att |= set(pd.read_csv(f).episode_id.astype(str))
        for f in sorted(glob.glob(os.path.join(d, f"{st}.part*.meta.json"))):
            with open(f) as fh:
                metas.append(json.load(fh))
        out = dict(pred=pred, att=att | pred, drives_failed={a for a in att if a.count("/") == 1},   # a drive that failed to load is recorded by its key
                   partial=any(bool(m.get("partial")) for m in metas), metas=metas, found=bool(files or att or metas))
        self._att[(proto, st)] = out
        return out


def load_run(name, folds, release=True):
    """(Run, manifest rows) of a scored run: icde_tables.load with its fold list set for the call. The manifest rows
    are the eligible windows of the folds with the map rule and the signal availability."""
    old = T.FOLDS
    T.FOLDS = {f: f for f in folds}
    try:
        ep, man, skipped = T.load(name)
    except FileNotFoundError as e:
        raise SystemExit(f"run {name}: {os.path.basename(str(getattr(e, 'filename', None) or e))} not found (run scripts/score.py on the run first)")
    finally:
        T.FOLDS = old
    return Run(name, ep, skipped, os.path.join(paths.PREDS, name), release), man


def common_windows(man):
    """Manifest rows on which both signal groups of the experiment are valid (G3 for the steering attackers, G1 for the
    speed-only beam), so that every row of a level has the same expected windows. Returns (rows, number left out)."""
    ok = man["G1"].fillna(False).astype(bool) & man["G3"].fillna(False).astype(bool)
    return man[ok], int((~ok & (man.win == WIN)).sum())


def meta_problem(metas, tag, release):
    """Why the parts of a stem are not what the level needs ('' when they are)."""
    spec = level_info(tag)["spec"] or None
    bad = []
    if release and not all(m.get("release_only") is True for m in metas):
        bad.append("a part was not written with --release-only")
    if any((m.get("perturb") or None) != spec for m in metas):
        bad.append("the spec of a part is not the spec of the level")
    return "; ".join(bad)


def row_stats(run, man, pop, baseline, tag, group, proto, fold, n_boot):
    """Failure-aware statistics of one row (icde_tables.summarise on the expected windows of `man`), the route share
    with a driver-clustered interval, the completeness counts, and the per-window vectors for paired differences."""
    st = stem(baseline, tag, group)
    key = (pop, st, proto, fold)
    if key in run._rows:
        return run._rows[key]
    exp = T.expected(man, WIN, fold, proto, group, False)
    if not len(exp):
        raise SystemExit(f"no expected windows for {st} ({proto}, fold {fold}, {pop})")
    sc = run.scores(proto, st)
    with np.errstate(invalid="ignore"):                # an interpolated bound between infinite resampled medians is NaN: filled below
        s = T.summarise(sc, man, run.skipped, st, proto, WIN, fold, group, False, n_boot)
    ids, drv = exp.episode_id.to_numpy(), exp.driver.to_numpy()
    got = sc.drop_duplicates("episode_id").set_index("episode_id")
    scored = pd.Index(ids).isin(got.index)
    route = np.zeros(len(ids))
    if scored.any():
        route[scored] = np.nan_to_num(got.loc[ids[scored], "route_ok"].astype(float).to_numpy(), nan=0.0)
    if abs(route.mean() - s["route_ok"]) > 1e-12:
        raise AssertionError(f"{st}: the per-window route vector does not give the share of icde_tables.summarise")
    ade_lo, ade_hi = float(s["ade_lo"]), float(s["ade_hi"])
    if np.isnan(ade_lo) or np.isnan(ade_hi):
        # the interpolated bound of the published tables is undefined between infinite resampled medians; the same
        # resamples (same seed, same drivers) with nearest-rank bounds give a resampled median or +inf (stats.seed_median,
        # as scripts/kdd_start_tables.median_ci). Every bound that is defined keeps its published value
        ade = np.full(len(ids), np.inf)
        if scored.any():
            ade[scored] = got.loc[ids[scored], "ade"].astype(float).to_numpy()
        med, (n_lo, n_hi) = stats.seed_median(np.where(np.isnan(ade), np.inf, ade)[None, :], drv, n_boot)
        if med != s["ade_median"]:
            raise AssertionError(f"{st}: the per-window error vector does not give the median of icde_tables.summarise")
        ade_lo, ade_hi = (n_lo if np.isnan(ade_lo) else ade_lo), (n_hi if np.isnan(ade_hi) else ade_hi)
    _, (r_lo, r_hi) = stats.mean_ci(route, drv, n_boot) if len(np.unique(drv)) > 1 else (None, (np.nan, np.nan))   # no interval from one driver
    a = run.attempts(proto, st)
    has_pred = np.fromiter((e in a["pred"] for e in ids), dtype=bool, count=len(ids))
    attempted = np.fromiter((e in a["att"] for e in ids), dtype=bool, count=len(ids)) | scored
    drive_failed = np.fromiter((e.rsplit("/", 2)[0] in a["drives_failed"] for e in ids), dtype=bool, count=len(ids)) & ~attempted
    issue = meta_problem(a["metas"], tag, run.release)
    missing = bool(not a["found"] and not scored.any())
    n_na, n_unscored = int((~attempted).sum()), int((has_pred & ~scored).sum())
    out = dict(stem=st, baseline=baseline, group=group, protocol=proto, run=run.name, source_level=tag, fold=fold,
               n_expected=int(len(ids)), n_output=int(scored.sum()), n_no_output=int((~scored).sum()),
               n_failed=int((attempted & ~scored & ~has_pred).sum()), n_not_attempted=n_na, n_unscored=n_unscored,
               n_drive_load_failed=int(drive_failed.sum()), partial=bool(a["partial"]), missing=missing, meta_issue=issue,
               complete=bool(not missing and n_na == 0 and n_unscored == 0 and not a["partial"] and not issue),
               n_drivers=int(s["n_drivers"]), route_ok=float(s["route_ok"]), route_ok_lo=r_lo, route_ok_hi=r_hi,
               path_recall50=float(s["path_recall50"]), ade_median=float(s["ade_median"]), ade_lo=ade_lo, ade_hi=ade_hi,
               _ids=ids, _drv=drv, _route=route)
    run._rows[key] = out
    return out


def incomplete_reason(r):
    """One line for a row that is missing or incomplete (counts only)."""
    if r["missing"]:
        return "no prediction, timing or skipped file and no score (the chain step did not run)"
    bits = []
    if r["n_not_attempted"]:
        bits.append(f"{r['n_not_attempted']} windows never attempted" + (f" ({r['n_drive_load_failed']} of them on drives that failed to load)" if r["n_drive_load_failed"] else ""))
    if r["n_unscored"]:
        bits.append(f"{r['n_unscored']} predictions not scored (run scripts/score.py again, without --resume if the drives of the run changed)")
    if r["partial"]:
        bits.append("a part is a partial flush")
    if r["meta_issue"]:
        bits.append(r["meta_issue"])
    return "; ".join(bits)


class Problems:
    """Rows that are missing or incomplete, each reported once; rows without any file are grouped by run and level."""

    def __init__(self):
        self.lines, self.missing, self.seen = [], {}, set()

    def add(self, r, where=""):
        key = (r["run"], r["protocol"], r["stem"]) + (() if r["missing"] else (where,))
        if key in self.seen:
            return
        self.seen.add(key)
        if r["missing"]:
            self.missing.setdefault((r["run"], r["source_level"]), []).append(f"{r['protocol']} {r['stem']}")
        else:
            self.lines.append(f"{where + ', ' if where else ''}run {r['run']}, level {r['source_level']}, {r['protocol']} {r['stem']}: {incomplete_reason(r)}")

    def text(self):
        out = list(self.lines)
        for (run, level), stems in self.missing.items():
            out.append(f"run {run}, level {level}: {len(stems)} rows without any prediction, timing or skipped file and without a score "
                       f"(the chain step did not run): {', '.join(stems[:3])}{' ...' if len(stems) > 3 else ''}")
        return out

    def __bool__(self):
        return bool(self.lines or self.missing)


def paired_route(a, b, n_boot):
    """Route recovered, row a minus row b, on the windows both rows expect (failures count as not recovered): mean
    difference with a driver-clustered interval (cantraj.stats.mean_ci on the differences, as the published sweep
    table icde_tables.robust_map_table). `clear` is False when the interval includes zero (no clear evidence of a
    difference) or when there is no interval."""
    none = dict(d=np.nan, lo=np.nan, hi=np.nan, n=0, clear=False)
    if a is None or b is None:
        return none
    rb = pd.Series(b["_route"], index=b["_ids"])
    m = pd.Index(a["_ids"]).isin(rb.index)
    if not m.any():
        return none
    d = a["_route"][m] - rb.reindex(a["_ids"][m]).to_numpy()
    if len(np.unique(a["_drv"][m])) < 2:               # no interval from one driver
        return dict(d=float(d.mean()), lo=np.nan, hi=np.nan, n=int(m.sum()), clear=False)
    mean, (lo, hi) = stats.mean_ci(d, a["_drv"][m], n_boot)
    return dict(d=mean, lo=lo, hi=hi, n=int(m.sum()), clear=bool(lo > 0 or hi < 0))


def paired_cols(prefix, p):
    return {f"{prefix}": p["d"], f"{prefix}_lo": p["lo"], f"{prefix}_hi": p["hi"], f"{prefix}_n": p["n"], f"{prefix}_excludes_zero": p["clear"]}


def show_paired(p):
    if not p["n"] or not np.isfinite(p["d"]):
        return "not available"
    if not np.isfinite(p["lo"]):
        return f"{100 * p['d']:+.2f} points on {p['n']} windows (fewer than two drivers: no interval)"
    return (f"{100 * p['d']:+.2f} points [{100 * p['lo']:+.2f}, {100 * p['hi']:+.2f}] on {p['n']} windows"
            + (" (interval excludes zero)" if p["clear"] else " (no clear evidence of a difference)"))


# ---------------------------------------------------------------------------------------------------------------------
# Selection (section 5), break criterion (section 3), reserve rule (section 2)
def rank_by_key(rows):
    """Indices of `rows`, best first, by the key of section 5 (as scripts/icde_val_select.py): route recovery, then path
    recall at 50 m (both descending), then median ADE (ascending; +inf when the median window has no output). Rows that
    tie on the whole key keep their listed order."""
    for r in rows:
        if any(np.isnan(r[k]) for k in KEY):
            raise ValueError("a selection key is not a number")
    return sorted(range(len(rows)), key=lambda i: (-rows[i]["route_ok"], -rows[i]["path_recall50"], rows[i]["ade_median"], i))


def same_key(a, b):
    return all(a[k] == b[k] for k in KEY)


def select_level(tag, get):
    """Section 5 for one level. get(baseline, tag, group, protocol) gives the row statistics. A row without any file is
    left out of the ranking and makes the level incomplete. Returns dict(variants=[(name, row, rank)], candidates=
    [(candidate, row, rank)], adapted_variant, shown, best_steering, complete, incomplete={stem: row})."""
    vrows = [(n, get(n, tag, "G3", BEAM_PROTO)) for n in family_variants(tag)]
    others = {c: get(b, t, g, p) for c, b, g, p, t in candidate_rows(tag, FIXED_BEAM) if c != "adapted_beam"}
    bad = {r["stem"]: r for r in [r for _, r in vrows] + list(others.values()) if not r["complete"]}
    out = dict(variants=[], candidates=[], adapted_variant=None, shown=None, best_steering=None, complete=False, incomplete=bad)
    have = [(n, r) for n, r in vrows if not r["missing"]]
    if not have:
        return out
    order = rank_by_key([r for _, r in have])
    rank = {i: k + 1 for k, i in enumerate(order)}
    out["variants"] = [(n, r, rank[i]) for i, (n, r) in enumerate(have)]
    out["adapted_variant"], adapted_row = have[order[0]]
    crows = [(c, adapted_row if c == "adapted_beam" else others[c]) for c in CANDIDATES]
    chave = [(c, r) for c, r in crows if not r["missing"]]
    corder = rank_by_key([r for _, r in chave])
    crank = {i: k + 1 for k, i in enumerate(corder)}
    out["candidates"] = [(c, r, crank[i]) for i, (c, r) in enumerate(chave)]
    out["shown"] = chave[corder[0]][0]
    steering = [chave[i][0] for i in corder if chave[i][0] in STEERING_CANDIDATES]
    out["best_steering"] = steering[0] if steering else None
    out["complete"] = not bad
    return out


def break_criterion(best_steering, speed_only_clean):
    """Section 3: an operation breaks the steering attacks at a level when the route recovery of the best steering
    attacker is no higher than that of the speed-only beam on the clean signals, on the same windows."""
    if not np.array_equal(best_steering["_ids"], speed_only_clean["_ids"]):
        raise AssertionError("the break criterion needs the same expected windows on both rows")
    return bool(best_steering["route_ok"] <= speed_only_clean["route_ok"])


def reserve_rule(break_met):
    """Section 2: a reserve level is added to the evaluation grid only if the strongest registered level of its
    operation does not meet the break criterion on the validation list. break_met: level -> True, False or None
    (undecided). Returns reserve level -> True (added), False (not added) or None (undecided)."""
    return {r: (None if break_met.get(s) is None else (not break_met[s])) for r, s in RESERVE_OF.items()}


def candidate_ref(tag, candidate, variant):
    """dict(candidate, baseline, protocol, group, level) of a candidate on a level; `level` is the tag of its stem."""
    for c, b, g, p, t in candidate_rows(tag, variant):
        if c == candidate:
            return dict(candidate=c, baseline=b, protocol=p, group=g, level=t)
    raise SystemExit(f"unknown candidate {candidate!r}")


# ---------------------------------------------------------------------------------------------------------------------
# Validation selection
def val_selection(args):
    out_default = os.path.join(paths.REPORTS, "kdd", "tables")
    partial_run = bool(args.levels) or args.allow_incomplete
    if args.write_frozen and partial_run:
        raise SystemExit("not frozen: --write-frozen cannot be combined with --levels or --allow-incomplete")
    if args.levels and os.path.abspath(args.out) == os.path.abspath(out_default):
        raise SystemExit("--levels gives a partial selection table: give it its own --out")
    if args.allow_incomplete and os.path.abspath(args.out) == os.path.abspath(out_default):
        raise SystemExit("--allow-incomplete gives a flagged selection table, for inspection only: give it its own --out "
                         "(the report directory holds tables from complete rows only)")
    if args.write_frozen:
        if args.run != VAL_RUN:
            raise SystemExit(f"not frozen: the frozen file is written from run {VAL_RUN} only (this is run {args.run})")
        if os.path.exists(args.frozen):
            raise SystemExit(f"{args.frozen} exists: frozen values are not overwritten")
        check_tune_list(args.tune_list)
    listed = pd.read_csv(args.tune_list)
    run, man = load_run(args.run, ["val"])
    man = man[man.episode_id.isin(set(listed.episode_id))]          # episode-level restriction to the tuning list
    man, n_left_out = common_windows(man)
    exp = T.expected(man, WIN, "val", BEAM_PROTO, "G3", False)
    if not len(exp):
        raise SystemExit("no expected validation windows")
    print(f"validation list: {len(listed)} listed, {len(exp)} expected (eligible, map rule, speed and steering valid), "
          f"{exp.driver.nunique()} drivers" + (f"; {n_left_out} listed windows without both signals left out" if n_left_out else ""), flush=True)
    levels = args.levels or all_levels()
    for tag in levels:
        if level_info(tag)["status"] == CLEAN:
            raise SystemExit("--levels takes level tags; the clean rows are always read")

    def get(baseline, tag, group, proto):
        return row_stats(run, man, "validation list", baseline, tag, group, proto, "val", args.n_boot)

    rows, problems, decisions, break_met = [], Problems(), {}, {}
    ref = {c: get(b, CLEAN, g, p) for c, b, g, p in (("fixed_filter", FILTER, "G3", FILTER_PROTO), ("fixed_beam", FIXED_BEAM, "G3", BEAM_PROTO),
                                                   ("speed_only_beam", SPEED_ONLY, "G1", BEAM_PROTO), ("adapted_speed_only_beam", SPEED_ONLY_ADAPTED, "G1", BEAM_PROTO))}
    for c, r in ref.items():
        if not r["complete"]:
            problems.add(r)
        if not r["missing"]:
            rows.append(dict(kind="reference", **level_info(CLEAN), name=CANDIDATE_LABEL[c], **{k: r[k] for k in ["stem", "protocol", "group", "source_level"] + STAT_COLS}))
    clean_speed = None if ref["speed_only_beam"]["missing"] else ref["speed_only_beam"]
    clean_ok = all(r["complete"] for r in ref.values())
    for tag in levels:
        info = level_info(tag)
        sel = select_level(tag, get)
        for r in sel["incomplete"].values():
            problems.add(r)
        if sel["adapted_variant"] is None:
            decisions[tag] = dict(info, decided=False, complete=False)
            break_met[tag] = None
            continue
        fixed = next((r for c, r, _ in sel["candidates"] if c == "fixed_beam"), None)
        chosen_v = next(r for n, r, _ in sel["variants"] if n == sel["adapted_variant"])
        for order, (name, r, rank) in enumerate(sel["variants"], 1):
            rows.append(dict(kind="variant", **info, name=name, **{k: r[k] for k in ["stem", "protocol", "group", "source_level"] + STAT_COLS},
                             order=order, rank=rank, chosen=bool(name == sel["adapted_variant"]), key_tied_with_chosen=same_key(r, chosen_v),
                             **paired_cols("d_route_minus_fixed_beam", paired_route(r, fixed, args.n_boot))))
        shown_r = next(r for c, r, _ in sel["candidates"] if c == sel["shown"])
        for c, r, rank in sel["candidates"]:
            rows.append(dict(kind="candidate", **info, name=CANDIDATE_LABEL[c], **{k: r[k] for k in ["stem", "protocol", "group", "source_level"] + STAT_COLS},
                             order=CANDIDATES.index(c) + 1, rank=rank, chosen=bool(c == sel["shown"]), key_tied_with_chosen=same_key(r, shown_r),
                             **paired_cols("d_route_minus_fixed_beam", paired_route(r, fixed, args.n_boot)),
                             **paired_cols("d_route_minus_speed_only_clean", paired_route(r, clean_speed, args.n_boot))))
        best_r = next((r for c, r, _ in sel["candidates"] if c == sel["best_steering"]), None)
        met = break_criterion(best_r, clean_speed) if best_r is not None and clean_speed is not None else None
        complete = bool(sel["complete"] and clean_ok)
        break_met[tag] = met if complete or args.allow_incomplete else None
        d_adapted = paired_route(chosen_v, fixed, args.n_boot)
        d_shown = paired_route(shown_r, clean_speed, args.n_boot)
        d_best = paired_route(best_r, clean_speed, args.n_boot)
        decisions[tag] = dict(info, decided=True, complete=complete, adapted_variant=sel["adapted_variant"], shown=sel["shown"],
                              best_steering=sel["best_steering"], break_met=met, n_variants=len(sel["variants"]),
                              variant_tied_with_fixed=bool(fixed is not None and same_key(chosen_v, fixed)), fixed=fixed, chosen=chosen_v, shown_row=shown_r,
                              best_row=best_r, d_adapted=d_adapted, d_shown=d_shown, d_best=d_best)
        if best_r is not None and met is not None:
            rows.append(dict(kind="break", **info, name="break criterion: best steering attacker against the speed-only beam on the clean signals",
                             stem=best_r["stem"], protocol=best_r["protocol"], group=best_r["group"], source_level=best_r["source_level"],
                             n_expected=best_r["n_expected"], n_drivers=best_r["n_drivers"], complete=complete, route_ok=best_r["route_ok"],
                             route_ok_lo=best_r["route_ok_lo"], route_ok_hi=best_r["route_ok_hi"], reference_route_ok=clean_speed["route_ok"],
                             break_met=met, **paired_cols("d_route_minus_speed_only_clean", d_best)))
    promoted = reserve_rule(break_met)
    for r_tag, s_tag in RESERVE_OF.items():
        if r_tag in levels or s_tag in levels:
            rows.append(dict(kind="reserve", **level_info(r_tag), name="reserve rule", strongest_registered=s_tag,
                             break_met=break_met.get(s_tag), promoted=promoted[r_tag],
                             complete=bool(decisions.get(s_tag, {}).get("complete", False))))

    if problems:
        print("INCOMPLETE rows (not failures of a method):", flush=True)
        for p in problems.text():
            print(f"  {p}", flush=True)
        if not args.allow_incomplete:
            raise SystemExit("nothing was written: finish the chain steps listed above (they resume) and score the run, or pass --allow-incomplete "
                             "with its own --out to write a flagged table for inspection")
    if not rows:
        raise SystemExit(f"no validation rows found in run {args.run}")
    os.makedirs(args.out, exist_ok=True)
    p_out = os.path.join(args.out, "defense_val_selection.csv")
    pd.DataFrame(rows).round(6).to_csv(p_out, index=False)          # 6 decimals in the file; the choices above use the unrounded values
    print(f"wrote {p_out} ({len(rows)} rows)", flush=True)

    # ---- the decisions, level by level (shares in points; intervals from resamples of drivers)
    def pct(r):
        if r is None or r["missing"]:
            return "not available"
        return f"{100 * r['route_ok']:.2f}" + (f" [{100 * r['route_ok_lo']:.2f}, {100 * r['route_ok_hi']:.2f}]" if np.isfinite(r["route_ok_lo"]) else "")
    print(f"clean signals, route recovered in points: fixed filter {pct(ref['fixed_filter'])}, fixed beam {pct(ref['fixed_beam'])}, "
          f"speed-only beam {pct(ref['speed_only_beam'])}, adapted speed-only beam {pct(ref['adapted_speed_only_beam'])}")
    for tag in levels:
        d = decisions[tag]
        head = f"{tag} ({d['family']}, {d['operation']}, {d['status']})"
        if not d["decided"]:
            print(f"{head}: undecided (no variant row)")
            continue
        flag = "" if d["complete"] else " (INCOMPLETE rows)"
        tie = "; its key ties with the fixed beam" if d["variant_tied_with_fixed"] and d["adapted_variant"] != FIXED_BEAM else ""
        print(f"{head}{flag}: adapted variant {d['adapted_variant']} (first of {d['n_variants']} by the key{tie}), route recovered {pct(d['chosen'])}, "
              f"fixed beam {pct(d['fixed'])}; adapted minus fixed beam {show_paired(d['d_adapted'])}")
        print(f"    shown attacker: {CANDIDATE_LABEL[d['shown']]} ({d['shown_row']['stem']}), route recovered {pct(d['shown_row'])}; "
              f"shown minus clean speed-only beam {show_paired(d['d_shown'])}")
        if d["break_met"] is None:
            print("    break criterion: undecided (rows missing)")
        else:
            print(f"    break criterion: best steering attacker {CANDIDATE_LABEL[d['best_steering']]} {100 * d['best_row']['route_ok']:.2f} against the clean "
                  f"speed-only beam {100 * clean_speed['route_ok']:.2f}: {'met' if d['break_met'] else 'not met'}; best steering minus clean speed-only beam {show_paired(d['d_best'])}")
    for r_tag, s_tag in RESERVE_OF.items():
        if r_tag in levels or s_tag in levels:
            pr = promoted[r_tag]
            print(f"reserve rule, {r_tag}: the strongest registered level {s_tag} "
                  + ("is undecided (rows missing or incomplete)" if pr is None else
                     f"{'does not meet' if pr else 'meets'} the break criterion on the validation list: {r_tag} is {'ADDED to' if pr else 'not added to'} the evaluation grid"))
    if args.write_frozen:
        write_frozen(args, run, decisions, promoted, exp, p_out)


def write_frozen(args, run, decisions, promoted, exp, selection_csv):
    """reports/kdd/defense_frozen.json from complete rows of the whole grid; never overwritten."""
    bad = [t for t in all_levels() if not decisions.get(t, {}).get("complete") or decisions[t].get("break_met") is None]
    if bad:
        raise SystemExit(f"not frozen: levels with missing or incomplete rows {bad}")
    if any(v is None for v in promoted.values()):
        raise SystemExit("not frozen: the reserve rule is undecided")
    if os.path.exists(args.frozen):
        raise SystemExit(f"{args.frozen} exists: frozen values are not overwritten")
    sign_runner = sorted({str(m.get("sign_table_sha")) for (proto, st), a in run._att.items() if st.startswith("adp_beam_") for m in a["metas"]})
    if len(sign_runner) != 1 or sign_runner == ["None"]:
        raise SystemExit(f"not frozen: the parts of the adapted variants do not record one direction table ({sign_runner})")
    lv = {}
    for tag in all_levels():
        d = decisions[tag]
        lv[tag] = dict(spec=d["spec"], family=d["family"], operation=d["operation"], status=d["status"],
                       evaluation=bool(d["status"] != "reserve" or promoted[tag]), adapted_variant=d["adapted_variant"],
                       shown=candidate_ref(tag, d["shown"], d["adapted_variant"]),
                       best_steering=candidate_ref(tag, d["best_steering"], d["adapted_variant"]),
                       break_met_validation=bool(d["break_met"]))
        if d["status"] == "reserve":
            lv[tag].update(promoted=bool(promoted[tag]), strongest_registered=RESERVE_OF[tag])
    fz = dict(experiment="KDD E2, reports/kdd/prereg_E2_defense.md", run=args.run,
              source=os.path.relpath(selection_csv, paths.GPS_DIR), selection_sha256=sha256_file(selection_csv),
              written=datetime.datetime.now().astimezone().isoformat(timespec="seconds"),
              tune_list=os.path.basename(args.tune_list), tune_list_sha256=sha256_file(args.tune_list),
              n_expected=int(len(exp)), n_drivers=int(exp.driver.nunique()),
              sign_table_sha256=sha256_file(adapted.SIGN_TABLE_FILE), sign_table_sha_runner=sign_runner[0], fixed_beam=FIXED_BEAM,
              promoted_reserve=[t for t in adapted.RESERVE_LEVELS if promoted[t]],
              evaluation_levels=[t for t in all_levels() if lv[t]["evaluation"]], levels=lv)
    check_frozen(fz)
    os.makedirs(os.path.dirname(args.frozen), exist_ok=True)
    with open(args.frozen, "x") as fh:
        json.dump(fz, fh, indent=1)
    print(f"wrote {args.frozen}", flush=True)


def check_frozen(fz):
    """Stop with every problem of a frozen file: it must come from the validation run and from the registered tuning
    list, and the grid, the specs, the variants and the names must be those of the registration."""
    err = []
    if not isinstance(fz, dict) or not isinstance(fz.get("levels"), dict):
        raise SystemExit("the frozen file is not a JSON object with a `levels` table")
    if fz.get("run") != VAL_RUN:
        err.append(f"run {fz.get('run')!r} is not the validation run {VAL_RUN}")
    sha = fz.get("tune_list_sha256")
    if not isinstance(sha, str) or len(sha) != 64 or not sha.startswith(REGISTERED_TUNE_SHA12):
        err.append(f"tune_list_sha256 {str(sha)[:12]!r} is not the registered tuning list ({REGISTERED_TUNE_SHA12}, pre-registration section 6)")
    lv = fz["levels"]
    for tag in all_levels():
        if tag not in lv:
            err.append(f"{tag}: level missing")
            continue
        d, info = lv[tag], level_info(tag)
        if d.get("spec") != info["spec"]:
            err.append(f"{tag}: spec {d.get('spec')!r} is not the registered {info['spec']!r}")
        if d.get("adapted_variant") not in adapted.variants_for_level(tag)["G3"]:
            err.append(f"{tag}: {d.get('adapted_variant')!r} is not a variant of the level's family")
            continue
        for what, allowed in (("shown", CANDIDATES), ("best_steering", STEERING_CANDIDATES)):
            c = (d.get(what) or {}).get("candidate")
            if c not in allowed:
                err.append(f"{tag}: {what} candidate {c!r} is not one of {allowed}")
            elif d[what] != candidate_ref(tag, c, d["adapted_variant"]):
                err.append(f"{tag}: the names of {what} are not those of candidate {c}")
        want = bool(info["status"] != "reserve" or d.get("promoted") is True)
        if info["status"] == "reserve" and not isinstance(d.get("promoted"), bool):
            err.append(f"{tag}: a reserve level needs promoted true or false")
        if d.get("evaluation") is not want:
            err.append(f"{tag}: evaluation must be {want}")
    extra = sorted(set(lv) - set(all_levels()))
    if extra:
        err.append(f"levels outside the registered grid: {extra}")
    ev = [t for t in all_levels() if lv.get(t, {}).get("evaluation") is True]
    if fz.get("evaluation_levels") != ev:
        err.append("evaluation_levels is not the list of the levels with evaluation true, in grid order")
    if fz.get("promoted_reserve") != [t for t in adapted.RESERVE_LEVELS if lv.get(t, {}).get("promoted") is True]:
        err.append("promoted_reserve is not the list of the promoted reserve levels")
    if not isinstance(fz.get("sign_table_sha256"), str) or len(fz["sign_table_sha256"]) != 64:
        err.append("sign_table_sha256 missing")
    if err:
        raise SystemExit("invalid frozen file: " + "; ".join(err))


def load_frozen(path, check_sign_table=True):
    if not os.path.exists(path):
        raise SystemExit(f"missing {path}: run the validation chain (scripts/run_kdd_defense_val.sh), then scripts/kdd_defense_tables.py --val --write-frozen")
    with open(path) as fh:
        fz = json.load(fh)
    check_frozen(fz)
    if check_sign_table:
        now = sha256_file(adapted.SIGN_TABLE_FILE) if os.path.exists(adapted.SIGN_TABLE_FILE) else None
        if now != fz["sign_table_sha256"]:
            raise SystemExit(f"{adapted.SIGN_TABLE_FILE}: the direction table is not the one of the validation run (sha256 {str(now)[:12]} against {fz['sign_table_sha256'][:12]})")
    note = selection_note(fz)
    if note:
        print(note, file=sys.stderr, flush=True)         # not on stdout: the chains read the list of passes from there
    return fz


def selection_note(fz):
    """One line when the selection table a frozen file names is not the file it was written with (the frozen file
    records its sha256); None when it is, or when the frozen file records none. The frozen choice stays what counts."""
    src, sha = fz.get("source"), fz.get("selection_sha256")
    if not src or not sha:
        return None
    path = os.path.join(paths.GPS_DIR, src)
    if not os.path.exists(path):
        return f"NOTE: the selection table of the frozen file ({src}) is not on disk; the frozen file records its sha256 {sha[:12]}"
    now = sha256_file(path)
    if now != sha:
        return (f"NOTE: {src} (sha256 {now[:12]}) is not the selection table the frozen file was written with (sha256 {sha[:12]}): "
                "it was written again since; compare its choices with the frozen file before reporting it")
    return None


# ---------------------------------------------------------------------------------------------------------------------
# Identity with the published sweep
def rowgroup_index(files):
    """[(file, row group, {episode id: rows})] of prediction files, from the episode_id column only."""
    out = []
    for f in files:
        pf = pq.ParquetFile(f, read_dictionary=["episode_id"])
        for rg in range(pf.num_row_groups):
            n = {}
            for ch in pf.read_row_group(rg, columns=["episode_id"]).column("episode_id").chunks:
                d = ch.dictionary.to_pylist()
                cnt = np.bincount(ch.indices.to_numpy(zero_copy_only=False), minlength=len(d))
                for i in np.flatnonzero(cnt):
                    n[d[i]] = n.get(d[i], 0) + int(cnt[i])
            out.append((f, rg, n))
    return out


def read_rows(index, ids):
    """Prediction rows of the given episodes, sorted by (episode, candidate, time); only the row groups that hold one
    of them are read."""
    tabs = []
    for f, rg, n in index:
        if ids.isdisjoint(n):
            continue
        df = pq.ParquetFile(f, read_dictionary=["episode_id"]).read_row_group(rg).to_pandas()
        df = df[df.episode_id.isin(ids)]
        tabs.append(df.assign(episode_id=df.episode_id.astype(str)))
    if not tabs:
        return pd.DataFrame(columns=KEYS)
    df = pd.concat(tabs, ignore_index=True)
    rank = {e: i for i, e in enumerate(sorted(ids))}   # the order of sort_values(KEYS), without sorting strings
    order = np.lexsort((df.t.to_numpy(), df.candidate_id.to_numpy(), df.episode_id.map(rank).to_numpy()))
    return df.iloc[order].reset_index(drop=True)


def compare_predictions(files_a, files_b, ids, chunk_rows=IDENTITY_CHUNK_ROWS):
    """Prediction files a against b on the windows `ids`: dict(n_windows_a, n_windows_b, n_rows_a, n_rows_b, same_rows,
    max_abs_diff, identical). identical = same windows, same rows (episode, candidate, time) and a maximum absolute
    difference of exactly 0.0 in every numeric column (kdd_identity_check.compare; NaN equals NaN). The files are read
    in chunks of windows, so a whole file is never held in memory."""
    ids = set(ids)
    ia, ib = rowgroup_index(files_a), rowgroup_index(files_b)
    na, nb = {}, {}
    for idx, tot in ((ia, na), (ib, nb)):
        for _, _, n in idx:
            for e, k in n.items():
                if e in ids:
                    tot[e] = tot.get(e, 0) + k
    out = dict(n_windows_a=len(na), n_windows_b=len(nb), n_rows_a=int(sum(na.values())), n_rows_b=int(sum(nb.values())),
               same_rows=bool(set(na) == set(nb) and len(na) > 0), max_abs_diff=float("nan"))
    if out["same_rows"]:
        chunks, cur, rows = [], set(), 0
        for e, k in na.items():                      # file order of a: neighbouring windows share row groups
            cur.add(e)
            rows += k
            if rows >= chunk_rows:
                chunks.append(cur)
                cur, rows = set(), 0
        if cur:
            chunks.append(cur)
        worst = 0.0
        for c in chunks:
            same, diffs, _ = compare(read_rows(ia, c), read_rows(ib, c))
            if not same:
                out["same_rows"] = False
                break
            worst = max([worst] + list(diffs.values()))
        out["max_abs_diff"] = worst if out["same_rows"] else float("nan")
    out["identical"] = bool(out["same_rows"] and out["max_abs_diff"] == 0.0)
    return out


def identity_pairs(levels):
    """(level, what, protocol, stem of this run, published stem, required) for the existing levels among `levels`."""
    out = []
    for tag in levels:
        if tag not in adapted.EXISTING_LEVELS:
            continue
        out.append((tag, "fixed beam", BEAM_PROTO, stem(FIXED_BEAM, tag, "G3"), stem(PUBLISHED[FIXED_BEAM], tag, "G3"), True))
        if speed_tag(tag) == tag:
            out.append((tag, "speed-only beam", BEAM_PROTO, stem(SPEED_ONLY, tag, "G1"), stem(PUBLISHED[SPEED_ONLY], tag, "G1"), True))
        out.append((tag, "fixed filter", FILTER_PROTO, stem(FILTER, tag, "G3"), stem(PUBLISHED[FILTER], tag, "G3"), False))
    return out


def identity_table(run, probe, ids, levels):
    """One row per comparison with the published sweep. status: identical; different (compared, and not the published
    row); incomplete (the pass of this run is not finished: a part is a partial flush, or windows for which the
    published row has a prediction were never attempted here, so nothing can be said yet about those windows; in a
    finished pass a window that was attempted and has no prediction is a difference); not run (no prediction file on one
    side). A pass that is not finished is still compared on the predictions it has written: a difference there is a
    difference (column compared_on); the windows it has no prediction for are retried when it resumes. Every comparison
    that is not identical is a problem; the filter is compared only where this run holds it (the evaluation chain reads
    the published filter rows of the existing levels)."""
    ids = set(ids)
    rows, problems = [], []
    for tag, what, proto, st, st_pub, required in identity_pairs(levels):
        fa, fb = run.files(proto, st), probe.files(proto, st_pub)
        row = dict(level=tag, row=what, protocol=proto, method=st, published_method=st_pub, run=run.name, published_run=probe.name, required=required)
        if not fa or not fb:
            row.update(status="not run", identical=False)
            if required:
                problems.append(f"identity {tag} {what}: no prediction file in run {probe.name if fa else run.name}")
            elif not fa:
                continue                           # optional comparison that was not requested
        else:
            c = compare_predictions(fa, fb, ids)
            row.update(c, status="identical", n_not_attempted=0, partial=False, compared_on="all windows")
            if not c["identical"]:
                a = run.attempts(proto, st)
                never = (probe.attempts(proto, st_pub)["pred"] & ids) - a["att"]
                row.update(n_not_attempted=len(never), partial=bool(a["partial"]))
                # an unfinished pass (killed, or a step that failed) resumes later and retries the windows it has no
                # prediction for; the predictions it has written must already be the published rows
                written = ids & a["pred"]
                d = compare_predictions(fa, fb, written) if (never or a["partial"]) and written else None
                if d is not None and not d["identical"]:
                    row.update(d, status="different", compared_on="windows the unfinished pass has written")
                    problems.append(f"identity {tag} {what}: {st} is NOT identical to the published {st_pub} on the windows its unfinished pass has written "
                                    f"(windows {d['n_windows_a']} against {d['n_windows_b']}, same rows {d['same_rows']}, maximum absolute difference {d['max_abs_diff']!r}; "
                                    f"{len(never)} windows of the published row never attempted{', a part is a partial flush' if a['partial'] else ''})")
                elif never or a["partial"]:
                    row["status"] = "incomplete"
                    problems.append(f"identity {tag} {what}: the pass of {st} is not finished ({len(never)} windows of the published row never attempted"
                                    f"{', a part is a partial flush' if a['partial'] else ''}): "
                                    + (f"the {len(written)} windows it has written are identical, " if written else "it has written no window yet, ")
                                    + f"the others are not compared with the published {st_pub} yet")
                else:
                    row["status"] = "different"
                    problems.append(f"identity {tag} {what}: {st} is NOT identical to the published {st_pub} "
                                    f"(windows {c['n_windows_a']} against {c['n_windows_b']}, same rows {c['same_rows']}, maximum absolute difference {c['max_abs_diff']!r})")
        rows.append(row)
        print(f"identity {tag} {what}: {row['status']}" + (f", {row['n_windows_a']} windows, {row['n_rows_a']} rows, maximum absolute difference {row['max_abs_diff']!r}"
                                                             if "n_rows_a" in row else ""), flush=True)
    return pd.DataFrame(rows), problems


def identity_by_level(ident, levels):
    """Level -> the outcome of its comparisons with the published sweep, the worst of them (IDENTITY_STATUS); a level
    outside the published sweep has no published row to compare with."""
    out = {}
    for tag in levels:
        if tag not in adapted.EXISTING_LEVELS:
            out[tag] = NO_PUBLISHED_ROW
            continue
        st = list(ident.status[ident.level == tag]) if len(ident) else []
        out[tag] = max(st, key=IDENTITY_STATUS.index) if st else "not run"
    return out


# ---------------------------------------------------------------------------------------------------------------------
# Evaluation tables
def level_rows(tag, lv):
    """Rows of defense_w05.csv for a level: (row, source, baseline, group, protocol, tag of the stem). source `probe`:
    the published sweep, used for the fixed filter of the existing levels."""
    existing = level_info(tag)["status"] == "existing"

    def src(ref):
        return "probe" if existing and ref["candidate"] == "fixed_filter" else "run"
    sh = lv["shown"]
    return [("fixed filter", "probe" if existing else "run", FILTER, "G3", FILTER_PROTO, tag),
            ("fixed beam", "run", FIXED_BEAM, "G3", BEAM_PROTO, tag),
            ("adapted beam (frozen variant)", "run", lv["adapted_variant"], "G3", BEAM_PROTO, tag),
            ("shown attacker", src(sh), sh["baseline"], sh["group"], sh["protocol"], sh["level"]),
            ("speed-only beam clean", "run", SPEED_ONLY, "G1", BEAM_PROTO, CLEAN),
            ("speed-only beam released", "run", SPEED_ONLY, "G1", BEAM_PROTO, speed_tag(tag)),
            ("steering beam clean", "run", FIXED_BEAM, "G3", BEAM_PROTO, CLEAN)], src(lv["best_steering"])


def defense_table(frozen, run, probe, populations, levels, n_boot):
    """defense_w05.csv rows and the incomplete rows."""
    rows, problems = [], Problems()
    for pop, man in populations:
        for tag in levels:
            info, lv = level_info(tag), frozen["levels"][tag]
            specs, best_src = level_rows(tag, lv)
            bs = lv["best_steering"]
            for fold in EVAL_FOLDS:
                def get(source, baseline, group, proto, t):
                    r = row_stats(probe if source == "probe" else run, man, pop, baseline, t, group, proto, fold, n_boot)
                    if not r["complete"]:
                        problems.add(r, f"{pop}, {fold}")
                    return r
                got = {row: get(source, b, g, p, t) for row, source, b, g, p, t in specs}
                best = get(best_src, bs["baseline"], bs["group"], bs["protocol"], bs["level"])
                clean = got["speed-only beam clean"]
                met = break_criterion(best, clean)
                for row in ROWS:
                    r = got[row]
                    rows.append(dict(population=pop, **info, fold=fold, row=row, method=r["stem"], source_run=r["run"], protocol=r["protocol"], group=r["group"],
                                     **{k: r[k] for k in STAT_COLS},
                                     **paired_cols("d_route_minus_fixed_beam", paired_route(r, got["fixed beam"], n_boot)),
                                     **paired_cols("d_route_minus_speed_only_clean", paired_route(r, clean, n_boot)),
                                     shown_candidate=lv["shown"]["candidate"], adapted_variant=lv["adapted_variant"],
                                     best_steering_candidate=bs["candidate"], best_steering_route_ok=best["route_ok"], break_met=met))
    return pd.DataFrame(rows), problems


def privacy_utility(defense, utility_path, levels):
    """defense_w05.csv joined with the utility table on the primary proxy of the level's panel: one row per population,
    level, fold, attacker row and primary proxy, with the retention of the released stream and of its
    reconstructions."""
    if not os.path.exists(utility_path):
        raise SystemExit(f"{utility_path} is missing: it is written by scripts/kdd_utility.py --evaluation (with --promoted-reserve <tag> "
                         "for a promoted reserve level). privacy_utility.csv was not written; repeat the join with --join-only")
    u = pd.read_csv(utility_path)
    need = {"level", "spec", "family", "proxy", "statistic", "variant", "fold", "value", "ci_lo", "ci_hi", "n_drives", "n_drivers", "primary"}
    if need - set(u.columns):
        raise SystemExit(f"{utility_path}: columns missing {sorted(need - set(u.columns))}")
    keep = ["population", "level", "status", "family", "operation", "spec", "fold", "row", "method", "n_expected", "n_no_output", "complete",
            "published_identity", "route_ok", "route_ok_lo", "route_ok_hi", "shown_candidate", "adapted_variant", "break_met"]
    if set(keep) - set(defense.columns):
        raise SystemExit(f"defense_w05.csv: columns missing {sorted(set(keep) - set(defense.columns))} (write the evaluation tables again). privacy_utility.csv was not written")
    rows, err = [], []
    for tag in levels:
        info = level_info(tag)
        d = defense[defense.level == tag]
        for proxy in PRIMARY_PROXY[info["family"]]:
            for fold in EVAL_FOLDS:
                g = u[(u.level == tag) & (u.proxy == proxy) & (u.fold == fold)]
                rel = g[g.variant == "released"]
                if len(rel) != 1:
                    err.append(f"{tag} / {proxy} / {fold}: {len(rel)} released rows")
                    continue
                if str(rel.iloc[0]["spec"]) != info["spec"] or not bool(rel.iloc[0]["primary"]):
                    err.append(f"{tag} / {proxy} / {fold}: the utility row has another spec or is not marked primary")
                    continue
                cols = dict(proxy=proxy, statistic=rel.iloc[0]["statistic"], utility_n_drives=int(rel.iloc[0]["n_drives"]), utility_n_drivers=int(rel.iloc[0]["n_drivers"]))
                for variant in ("released", "reconstructed", "reconstructed_jump_removal"):
                    v = g[g.variant == variant]
                    cols[f"utility_{variant}"] = float(v.iloc[0]["value"]) if len(v) == 1 else np.nan
                    cols[f"utility_{variant}_lo"] = float(v.iloc[0]["ci_lo"]) if len(v) == 1 else np.nan
                    cols[f"utility_{variant}_hi"] = float(v.iloc[0]["ci_hi"]) if len(v) == 1 else np.nan
                for r in d[d.fold == fold][keep].to_dict("records"):
                    rows.append(dict(r, **cols))
    if err:
        raise SystemExit(f"{utility_path} does not hold the primary proxy of every evaluation level and fold: " + "; ".join(err)
                         + ". privacy_utility.csv was not written")
    return pd.DataFrame(rows)


def evaluation(args):
    out_default = os.path.join(paths.REPORTS, "kdd", "tables")
    if args.levels and not args.identity_only and os.path.abspath(args.out) == os.path.abspath(out_default):
        raise SystemExit("--levels gives partial tables: give them their own --out")
    if args.allow_incomplete and not args.identity_only and os.path.abspath(args.out) == os.path.abspath(out_default):
        raise SystemExit("--allow-incomplete gives flagged tables, for inspection only: give them their own --out "
                         "(the report directory holds tables from complete rows only)")
    frozen = load_frozen(args.frozen)
    levels = args.levels or frozen["evaluation_levels"]
    for tag in levels:
        if tag not in frozen["evaluation_levels"]:
            raise SystemExit(f"{tag} is not a level of the evaluation grid of {args.frozen}")
    p_def = os.path.join(args.out, "defense_w05.csv")
    p_join = os.path.join(args.out, "privacy_utility.csv")
    if args.join_only:
        if not os.path.exists(p_def):
            raise SystemExit(f"{p_def} is missing: run the evaluation tables first")
        pu = privacy_utility(pd.read_csv(p_def, keep_default_na=False, na_values=[""]), args.utility, levels)
        pu.round(6).to_csv(p_join, index=False)
        print(f"wrote {p_join} ({len(pu)} rows)", flush=True)
        return
    problems = []
    if args.identity_only:                             # predictions only: no score is needed (the chain calls this after its first existing level and after all of them)
        man = pd.read_parquet(os.path.join(paths.MANIFESTS, "episode_manifest_v1.parquet"), columns=["episode_id", "fold", "win", "eligible_main"])
        ids = set(man.episode_id[man.eligible_main & man.fold.isin(EVAL_FOLDS) & (man.win == WIN)])
        run = Run(args.run, _EMPTY, {}, os.path.join(paths.PREDS, args.run))
        probe = Run(args.probe_run, _EMPTY, {}, os.path.join(paths.PREDS, args.probe_run), release=False)
        ident, problems = identity_table(run, probe, ids, levels)
        if problems:
            for p in problems:
                print(f"  {p}", flush=True)
            if len(ident) and (ident.status == "different").any():
                raise SystemExit("identity check FAILED: the fixed attack of this run is not the published one on the levels above")
            print("identity check NOT COMPLETE: no comparison is different, but the passes above are missing or not finished (exit code 2)", flush=True)
            sys.exit(2)
        if not len(ident):
            raise SystemExit("identity check: no existing level among the requested levels, nothing was compared")
        print(f"identity check passed on {len(ident)} comparisons (maximum absolute difference 0.0)", flush=True)
        return
    run, man = load_run(args.run, EVAL_FOLDS)
    probe, _ = load_run(args.probe_run, EVAL_FOLDS, release=False)
    man, n_left_out = common_windows(man)
    cohort = set(pd.read_csv(args.cohort).episode_id)
    populations = [("all eligible five-minute windows", man), ("one window per drive", man[man.episode_id.isin(cohort)])]
    for pop, m in populations:
        e = T.expected(m, WIN, EVAL_FOLDS[0], BEAM_PROTO, "G3", False), T.expected(m, WIN, EVAL_FOLDS[1], BEAM_PROTO, "G3", False)
        print(f"{pop}: {len(e[0])} expected windows of {e[0].driver.nunique()} drivers ({EVAL_FOLDS[0]}), {len(e[1])} of {e[1].driver.nunique()} ({EVAL_FOLDS[1]})"
              + (f"; {n_left_out} windows without both signals left out" if n_left_out else ""), flush=True)
    # the comparison with the published sweep is part of the tables (pre-registration 13.9): it is always made
    ids = set(pd.concat([T.expected(man, WIN, f, BEAM_PROTO, "G3", False) for f in EVAL_FOLDS]).episode_id)
    ident, problems = identity_table(run, probe, ids, levels)
    table, incomplete = defense_table(frozen, run, probe, populations, levels, args.n_boot)
    table["published_identity"] = table.level.map(identity_by_level(ident, levels))
    problems += incomplete.text()
    sign = sorted({str(m.get("sign_table_sha")) for (proto, st), a in run._att.items() if st.startswith("adp_beam_") for m in a["metas"]})
    if frozen.get("sign_table_sha_runner") and sign != [frozen["sign_table_sha_runner"]]:
        problems.append(f"the parts of run {run.name} record direction table {sign}, the validation run recorded {frozen['sign_table_sha_runner']}")
    if problems:
        print("PROBLEMS (not failures of a method):", flush=True)
        for p in problems:
            print(f"  {p}", flush=True)
        if not args.allow_incomplete:
            raise SystemExit("the tables were not written: finish the chain steps listed above (they resume) and score the run, or pass --allow-incomplete "
                             "with its own --out to write flagged tables for inspection")
    os.makedirs(args.out, exist_ok=True)
    p = os.path.join(args.out, "defense_identity.csv")
    ident.to_csv(p, index=False)
    print(f"wrote {p} ({len(ident)} rows)", flush=True)
    table.round(6).to_csv(p_def, index=False)
    print(f"wrote {p_def} ({len(table)} rows)", flush=True)
    pu = privacy_utility(table, args.utility, levels)
    pu.round(6).to_csv(p_join, index=False)
    print(f"wrote {p_join} ({len(pu)} rows)", flush=True)


def print_passes(args):
    """The list of passes of a chain, one line per pass: phase|tag|group|protocol|spec|baselines (space separated)."""
    if args.print_passes == "val":
        check_tune_list(args.tune_list)
        passes = val_passes()
    else:
        passes = eval_passes(load_frozen(args.frozen), args.filter_check)
    for phase, tag, group, proto, spec, baselines in passes:
        print("|".join([phase, tag, group, proto, spec, " ".join(baselines)]))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--val", action="store_true", help="validation selection table of run kdd_defense_val (fold val only)")
    ap.add_argument("--run", default=None, help=f"run id (default: {VAL_RUN} with --val, otherwise {EVAL_RUN})")
    ap.add_argument("--probe-run", default=PROBE_RUN, help="the published sweep of the fixed attacks (read only)")
    ap.add_argument("--tune-list", default=os.path.join(paths.MANIFESTS, "kdd_val_tune.csv"))
    ap.add_argument("--cohort", default=os.path.join(paths.MANIFESTS, "icde_agent_cohort.csv"), help="second population: one window per drive")
    ap.add_argument("--frozen", default=os.path.join(paths.REPORTS, "kdd", "defense_frozen.json"))
    ap.add_argument("--utility", default=os.path.join(paths.REPORTS, "kdd", "tables", "utility_levels.csv"))
    ap.add_argument("--out", default=os.path.join(paths.REPORTS, "kdd", "tables"))
    ap.add_argument("--levels", nargs="+", default=None, help="only these levels (a partial table: needs its own --out; nothing is frozen from it)")
    ap.add_argument("--allow-incomplete", action="store_true", help="write the tables although rows are missing or incomplete or a comparison with the published sweep is not identical "
                    "(flagged in the columns n_not_attempted, n_unscored, partial, complete, published_identity; for inspection only: needs its own --out)")
    ap.add_argument("--write-frozen", action="store_true", help="with --val: write the frozen file from the pre-registered rules")
    ap.add_argument("--identity-only", action="store_true", help="evaluation: only compare this run with the published sweep (from the prediction files; exit code 1 when a comparison is different, "
                    "2 when none is different but a pass is missing or not finished)")
    ap.add_argument("--join-only", action="store_true", help="evaluation: only join the written defense_w05.csv with the utility table")
    ap.add_argument("--print-passes", choices=["val", "eval"], default=None, help="print the list of passes of a chain and stop")
    ap.add_argument("--filter-check", nargs="*", default=[], metavar="TAG", help="with --print-passes eval: existing levels on which the filter is also run, to compare it with the published sweep")
    ap.add_argument("--n-boot", type=int, default=1000)
    args = ap.parse_args(argv)
    if args.print_passes:
        return print_passes(args)
    if args.run is None:
        args.run = VAL_RUN if args.val else EVAL_RUN
    if args.val:
        if args.identity_only or args.join_only:
            raise SystemExit("--identity-only and --join-only belong to the evaluation tables")
        return val_selection(args)
    if args.write_frozen:
        raise SystemExit("--write-frozen belongs to the validation selection (--val)")
    return evaluation(args)


if __name__ == "__main__":
    main()
