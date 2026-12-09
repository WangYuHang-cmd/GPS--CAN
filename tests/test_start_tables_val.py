"""Validation rules, frozen writer and A10 stratum of scripts/kdd_start_tables.py (KDD experiment E1, pre-registration
reports/kdd/prereg_E1_start_prior.md: section 8, amendments A3, A5 and A10, deviation D1), on synthetic inputs.

Covered: the spacing and shrink rules (also on numpy floats, and read in their order: without the 20 m comparison no
spacing is decided); the check of D1 as D1 states it, with its borderline cases (zero, exactly 1 point, a floor equal in
absolute value, exact fractions where floating point rounds below 1 point), and the rows it reads (the exact-start rows
D1 names, never the 1 km noise floor); the choice of the pilot row of rule 4 and both of its limits; the GNU time -v
parser (including real GNU time output when /usr/bin/time exists); the guards of --write-frozen (no deviation option,
deviation paragraph missing or only before the Deviations heading, D1 rows missing or incomplete, rule 4 not met or
undecided, no GNU time file, existing output file, incomplete validation rows) and the extended frozen file against
the validation snippet of scripts/run_kdd_start.sh; the validation selection end to end on a synthetic run; the A10
flag and cohorts on a synthetic manifest, the A10 columns of the summary table, and the evaluation mode (main) end to
end on an invented bench: the A10 flag in the per-window cache, the labelled A10 columns of the summary tables and the
lock curve, and the A10 rows of the strata table; and the expansion of scripts/run_kdd_start_val2.sh with a stand-in
interpreter that only echoes its arguments, compared with the expansion of scripts/run_kdd_start_val.sh, with the
window lists every step reads, the memory gate and the hash check before every step, and the time file appended on a
resumed chain. Every window, driver and score below is invented; nothing reads a prediction of a real run.
"""
import hashlib
import importlib.util
import json
import os
import pathlib
import re
import shutil
import subprocess
import sys
import zlib
from fractions import Fraction
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]


def _load_tables():
    spec = importlib.util.spec_from_file_location("_script_kdd_start_tables_val", ROOT / "scripts" / "kdd_start_tables.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


K = _load_tables()
from cantraj import paths, stats  # noqa: E402  (the same module objects the script uses)

DEV_HEAD = "## Deviations (append only)"
SP5 = ("r5000_pilot_sp5_shrink", "_r5000_pilot_sp5_shrink")


def pair(n, gained, lost, complete=True):
    """One paired difference of route recovered on n windows, as val_selection stores it."""
    return dict(mean=(gained - lost) / n, lo=np.nan, hi=np.nan, complete=complete, n=n, n_changed=gained + lost, n_gained=gained, n_lost=lost)


def d1_diff(n, s0, s1, floor_pe, floor_vec, complete=True):
    """The four comparisons of the D1 check as (gained, lost) window counts on n windows."""
    P = K.D1_PAIRS
    return {P["s0"]: pair(n, *s0), P["s1"]: pair(n, *s1, complete=complete), P["floor_per_edge"]: pair(n, *floor_pe),
            P["floor_vec"]: pair(n, *floor_vec, complete=complete)}


def first_chain_diff(with_d1=True, s1=(20, 12), floor_vec=(18, 13)):
    """Paired differences shaped like the first validation chain (counts consistent with its rule read-out: 20 m minus
    10 m -2.62 points, 10 m minus 5 m -2.30, shrink +0.66 at 1 km and 0.00 at 5 km, vectorised minus per-edge +1.48 with
    25 gained and 16 lost, per-edge seed floor +0.33 with 17 / 15), plus invented seed-1 rows of the D1 check."""
    d = {("r1000_sp20", "r1000_sp10"): pair(610, 30, 46), ("r1000_sp10", "r1000_sp5"): pair(610, 30, 44),
         ("r1000_sp10_shrink", "r1000_sp10"): pair(610, 30, 26), ("r5000_pilot_shrink", "r5000_pilot"): pair(120, 6, 6),
         ("exact_vec", "exact_per_edge"): pair(610, 25, 16), ("exact_per_edge_s1", "exact_per_edge"): pair(610, 17, 15),
         ("r1000_sp10_s1", "r1000_sp10"): pair(610, 24, 25)}
    if with_d1:
        d[("exact_vec_s1", "exact_per_edge_s1")] = pair(610, *s1)
        d[("exact_vec_s1", "exact_vec")] = pair(610, *floor_vec)
    return d


def time_record(suffix, rss_kb, run="kdd_dev", baseline="map_pf_steer_lineage", status=0, abnormal=None):
    """A GNU time -v record of one runner command, in the layout GNU time writes."""
    head = f"{abnormal}\n" if abnormal else ""
    return (head + f'\tCommand being timed: "/venv/bin/python3 scripts/run_baseline.py --baselines {baseline} --group G3 --protocols F-M-Hm '
            f'--start-prior radius_m=5000 --set ppm=0.2,vec=1,shrink=1 --stem-suffix {suffix} --run {run} --version v1.1 --workers 2"\n'
            "\tUser time (seconds): 10.00\n\tElapsed (wall clock) time (h:mm:ss or m:ss): 1:02.03\n"
            f"\tMaximum resident set size (kbytes): {rss_kb}\n\tAverage resident set size (kbytes): 0\n\tExit status: {status}\n")


# ---------------------------------------------------------------------------------------------------------------------
# rules 1 to 4 and the check of D1

def test_spacing_rule_takes_the_coarsest_saturated_spacing():
    assert K.rule_spacing(0.009, 0.5) == (20, True)
    assert K.rule_spacing(-0.0099, None) == (20, True)
    assert K.rule_spacing(0.01, 0.0) == (10, True)                 # exactly 1 point is not below 1 point
    assert K.rule_spacing(0.02, -0.0099) == (10, True)
    assert K.rule_spacing(-16 / 610, -14 / 610) == (5, False)      # the first chain: 5 m, saturation not shown
    assert K.rule_spacing(0.02, 0.01) == (5, False)
    assert K.rule_spacing(0.02, None) == (None, None) and K.rule_spacing(None, None) == (None, None)
    assert K.rule_spacing(float("nan"), 0.02) == (None, None)
    # the rule is read in its order: without 20 m minus 10 m, 20 m can be neither chosen nor ruled out
    assert K.rule_spacing(None, 0.005) == (None, None) and K.rule_spacing(float("nan"), -0.005) == (None, None)
    assert K.rule_spacing(None, 0.02) == (None, None)
    # numpy floats give the outcomes of Python floats (a numpy comparison gives numpy.bool_, which `is False` does not match)
    f = np.float64
    assert K.rule_spacing(f(-16 / 610), f(-14 / 610)) == (5, False)
    assert K.rule_spacing(f(0.02), f(0.001)) == (10, True) and K.rule_spacing(f(0.005), f(0.02)) == (20, True)
    assert type(K.within_point(f(0.02))) is bool and type(K.within_point(f(0.0))) is bool and K.within_point(None) is None


def test_shrink_rule_needs_both_radii():
    assert K.rule_shrink(4 / 610, 0.0) is True                     # the first chain: on
    assert K.rule_shrink(4 / 610, 0.01) is False                   # 1 point at 5 km is not below 1 point
    assert K.rule_shrink(-0.011, 0.0) is False
    assert K.rule_shrink(None, 0.0) is None and K.rule_shrink(0.0, None) is None and K.rule_shrink(float("nan"), 0.0) is None
    assert K.rule_shrink(np.float64(4 / 610), np.float64(0.0)) is True and K.rule_shrink(np.float64(-0.011), np.float64(0.0)) is False


def test_d1_check_as_stated_with_its_borderline_cases():
    st, info = K.d1_check(d1_diff(100, (3, 1), (2, 1), (1, 1), (0, 1)))       # +2 and +1 points; floors 0 and -1
    assert st == "confirmed" and info["mean"] == Fraction(3, 200) and info["values"]["floor_vec"] == Fraction(-1, 100)
    st, info = K.d1_check(d1_diff(100, (4, 1), (1, 1), (0, 0), (0, 0)))       # seed 1 zero: not positive
    assert st == "not confirmed" and not info["positive"] and info["at_least_1_point"] and info["above_floors"]
    assert K.d1_check(d1_diff(100, (6, 1), (1, 2), (0, 0), (0, 0)))[0] == "not confirmed"     # seed 1 negative
    st, info = K.d1_check(d1_diff(100, (0, 1), (4, 0), (0, 0), (0, 0)))       # mean 1.5 points, but seed 0 is negative
    assert st == "not confirmed" and not info["positive"] and info["at_least_1_point"]
    st, info = K.d1_check(d1_diff(100, (1, 0), (1, 0), (0, 0), (0, 0)))       # mean exactly 1 point: at least 1 point
    assert st == "confirmed" and info["mean"] == Fraction(1, 100)
    st, info = K.d1_check(d1_diff(200, (2, 0), (1, 0), (0, 0), (0, 0)))       # mean 0.75 points
    assert st == "not confirmed" and not info["at_least_1_point"]
    st, info = K.d1_check(d1_diff(100, (2, 0), (2, 0), (2, 0), (0, 0)))       # mean 2 points = per-edge floor: not larger
    assert st == "not confirmed" and not info["above_floors"]
    assert K.d1_check(d1_diff(100, (2, 0), (2, 0), (0, 0), (0, 2)))[0] == "not confirmed"     # vectorised floor -2: absolute value
    assert K.d1_check(d1_diff(100, (2, 0), (2, 0), (0, 0), (0, 3)))[0] == "not confirmed"
    assert K.d1_check(d1_diff(100, (2, 0), (2, 0), (0, 1), (1, 0)))[0] == "confirmed"         # floors -1 and +1 point
    # exactly 1 point where floating point gives 0.009999999999999998: decided on exact fractions
    assert (1 / 500 + 9 / 500) / 2 < 0.01
    st, info = K.d1_check(d1_diff(500, (1, 0), (9, 0), (0, 0), (0, 0)))
    assert st == "confirmed" and info["mean"] == Fraction(1, 100)


def test_d1_check_reads_the_exact_start_rows():
    """D1 names the exact-start rows: its two same-seed differences and both seed-to-seed differences (per-edge and
    vectorised advance) are taken at the exact start, never from the 1 km noise floor of amendment A5."""
    assert K.D1_PAIRS == dict(s0=("exact_vec", "exact_per_edge"), s1=("exact_vec_s1", "exact_per_edge_s1"),
                              floor_per_edge=("exact_per_edge_s1", "exact_per_edge"), floor_vec=("exact_vec_s1", "exact_vec"))
    stems = dict(K.VAL_ROWS)
    assert [stems[k] for k in ("exact_per_edge", "exact_vec", "exact_per_edge_s1", "exact_vec_s1")] == [
        "map_pf_steer_lineage__G3", "map_pf_steer_lineage_vec__G3", "map_pf_steer_lineage_s1__G3", "map_pf_steer_lineage_s1_vec__G3"]
    d = first_chain_diff()                       # mean +1.39 points against seed-to-seed differences of +0.33 and +0.82 points
    st, info = K.d1_check(d)
    assert st == "confirmed"
    big_1km = dict(d)
    big_1km[("r1000_sp10_s1", "r1000_sp10")] = pair(610, 5, 40)              # a 1 km floor of -5.74 points does not enter the check
    assert K.d1_check(big_1km) == (st, info)
    for floor in (("exact_per_edge_s1", "exact_per_edge"), ("exact_vec_s1", "exact_vec")):   # an exact-start floor of +5.74 points does
        big = dict(d)
        big[floor] = pair(610, 40, 5)
        assert K.d1_check(big)[0] == "not confirmed"


def test_d1_check_is_undecided_without_complete_rows():
    st, info = K.d1_check(first_chain_diff(with_d1=False))                    # today: the seed-1 vectorised row does not exist
    assert st == "undecided"
    assert info["missing"] == ["exact_vec_s1 minus exact_per_edge_s1", "exact_vec_s1 minus exact_vec"]
    assert K.d1_check(d1_diff(100, (3, 0), (3, 0), (0, 0), (0, 0), complete=False))[0] == "undecided"
    d = d1_diff(100, (3, 0), (3, 0), (0, 0), (0, 0))
    d[K.D1_PAIRS["s1"]] = pair(99, 3, 0)                                        # not on the same windows
    assert K.d1_check(d)[0] == "undecided"
    d[K.D1_PAIRS["s1"]] = pair(100, 3, 0) | dict(n=0)
    assert K.d1_check(d)[0] == "undecided"


def test_d1_inputs_reproduce_the_counts_quoted_in_d1():
    d = first_chain_diff()
    assert (d[("exact_vec", "exact_per_edge")]["n_changed"], d[("exact_vec", "exact_per_edge")]["n_gained"], d[("exact_vec", "exact_per_edge")]["n_lost"]) == (41, 25, 16)
    assert round(100 * d[("exact_vec", "exact_per_edge")]["mean"], 2) == 1.48 and round(100 * d[("exact_per_edge_s1", "exact_per_edge")]["mean"], 2) == 0.33
    assert K.route_changes([1, 1, 0, 0, 1], [1, 0, 1, 0, 0]) == dict(n_changed=3, n_gained=2, n_lost=1)
    assert K.route_changes(np.zeros(4), np.zeros(4)) == dict(n_changed=0, n_gained=0, n_lost=0)


def test_rule4_is_judged_on_the_row_of_the_chosen_spacing_and_shrink():
    assert K.pilot_row_for(10, False) == ("r5000_pilot", "_r5000_pilot")
    assert K.pilot_row_for(10, True) == ("r5000_pilot_shrink", "_r5000_pilot_shrink")
    assert K.pilot_row_for(5, True) == SP5
    for sp, sh in ((5, False), (20, True), (20, False), (None, True), (5, None), (None, None)):
        assert K.pilot_row_for(sp, sh) is None
    stems = dict(K.VAL_ROWS)
    for key, suffix in K.PILOT_ROW_OF.values():                  # every planned pilot row is a pilot-window row of its own stem
        assert key in K.VAL_PILOT_KEYS and stems[key] == f"{K.PILOT_BASELINE}{suffix}__G3"
    assert stems["exact_vec_s1"] == "map_pf_steer_lineage_s1_vec__G3"
    pairs = {(a, b) for _, a, b in K.VAL_PAIRS}
    assert set(K.D1_PAIRS.values()) <= pairs


def test_rule4_limits():
    assert K.PILOT_MAX_RSS_KB == 3.5e9 / 1024 and int(K.PILOT_MAX_RSS_KB) == 3417968
    assert K.rule4_outcome(60.0, 3417968) == (True, True, True)          # both at their limit
    assert K.rule4_outcome(60.0, 3417969) == (False, True, False)        # 1 kB of 1024 bytes above 3.5e9 bytes
    assert K.rule4_outcome(60.001, 1000) == (False, False, True)
    assert K.rule4_outcome(1.7, None) == (None, True, None)              # no time file: undecided
    assert K.rule4_outcome(None, 1000) == (None, None, True)
    assert K.rule4_outcome(61.0, None) == (False, False, None)           # one limit not met: not met
    assert K.rule4_outcome(float("nan"), 1000)[0] is None


def test_outcomes_of_the_first_chain_and_rule4_row():
    med = {"r5000_pilot": 9.7, "r5000_pilot_shrink": 1.7, "r5000_pilot_sp5_shrink": None}
    o = K.val_outcomes(first_chain_diff(with_d1=False), med, None, "kdd_dev")
    assert (o["spacing"], o["saturated"], o["shrink"], o["vec_ok"], o["within_floor"]) == (5, False, True, False, False)
    assert o["pilot"] == SP5 and o["rule4"] is None and o["d1"] == "undecided"          # the 5 m row does not exist yet
    d_np = {k: dict(v, mean=np.float64(v["mean"])) for k, v in first_chain_diff(with_d1=False).items()}      # numpy means: same outcomes
    o_np = K.val_outcomes(d_np, med, None, "kdd_dev")
    assert all(o_np[k] == o[k] and type(o_np[k]) is type(o[k]) for k in ("spacing", "saturated", "shrink", "vec_ok", "within_floor", "pilot"))
    rec = K.parse_gnu_time(time_record("_r5000_pilot_sp5_shrink", 1700000))
    o = K.val_outcomes(first_chain_diff(), dict(med, r5000_pilot_sp5_shrink=2.5), rec, "kdd_dev")
    assert (o["rule4"], o["time_ok"], o["mem_ok"], o["pilot_peak_kb"], o["pilot_n_records"]) == (True, True, True, 1700000, 1)
    assert K.val_outcomes(first_chain_diff(), dict(med, r5000_pilot_sp5_shrink=2.5), None, "kdd_dev")["rule4"] is None
    # the records of the 10 m pilot rows do not judge the 5 m row
    rec10 = K.parse_gnu_time(time_record("_r5000_pilot", 1694284) + time_record("_r5000_pilot_shrink", 1672872))
    o = K.val_outcomes(first_chain_diff(), dict(med, r5000_pilot_sp5_shrink=2.5), rec10, "kdd_dev")
    assert o["pilot_peak_kb"] is None and o["rule4"] is None
    lines = K.rule_lines(o, first_chain_diff(), med, "x.time", True)
    assert any(ln.startswith("rule 4 (pilot at R = 5 km, judged on") and ": undecided;" in ln for ln in lines)


def test_gnu_time_parser():
    text = ("chain log line\n" + time_record("_r5000_pilot_shrink", 1672872) + "\nother output\n"
            + time_record("_r5000_pilot_sp5_shrink", 2100000, status=1, abnormal="Command exited with non-zero status 1")
            + time_record("_r5000_pilot_sp5_shrink", 1800000)
            + time_record("_r5000_pilot_sp5_shrink", 9000000, run="kdd_smoke")
            + time_record("_r5000_pilot_sp5_shrink", 9000000, baseline="map_pf_steer")
            + '\tCommand being timed: "/venv/bin/python3 scripts/run_baseline.py --stem-suffix _r5000_pilot_sp5_shrink --run kdd_dev"\n')
    rec = K.parse_gnu_time(text)
    assert len(rec) == 6 and rec[0]["max_rss_kb"] == 1672872 and rec[0]["exit_status"] == 0 and rec[0]["abnormal"] is None
    assert rec[1]["abnormal"] == "Command exited with non-zero status 1" and rec[1]["exit_status"] == 1
    assert rec[5]["max_rss_kb"] is None and rec[5]["exit_status"] is None
    assert K.pilot_peak_rss(rec, "_r5000_pilot_sp5_shrink", "kdd_dev") == (2100000, 2)     # the largest of the resumed attempts
    assert K.pilot_peak_rss(rec, "_r5000_pilot_shrink", "kdd_dev") == (1672872, 1)
    assert K.pilot_peak_rss(rec, "_r5000_pilot", "kdd_dev") == (None, 0)                  # a prefix of another suffix is not a match
    assert K.pilot_peak_rss(rec, "_r5000_pilot_sp5_shrink", "kdd_other") == (None, 0)
    assert K.pilot_peak_rss(None, "_r5000_pilot", "kdd_dev") == (None, 0)
    assert K.parse_gnu_time("") == [] and K.parse_gnu_time("Maximum resident set size (kbytes): 5\n") == []


@pytest.mark.skipif(not os.path.exists("/usr/bin/time"), reason="GNU time is not installed")
def test_gnu_time_parser_reads_real_gnu_time_output(tmp_path):
    out = tmp_path / "t.time"
    subprocess.run(["/usr/bin/time", "-v", "-a", "-o", str(out), sys.executable, "-c", "pass"], check=True)
    subprocess.run(["/usr/bin/time", "-v", "-a", "-o", str(out), sys.executable, "-c", "import sys; sys.exit(3)"], check=False)
    rec = K.parse_gnu_time(out.read_text())
    assert len(rec) == 2 and all(isinstance(r["max_rss_kb"], int) and r["max_rss_kb"] > 1000 for r in rec)
    assert rec[0]["exit_status"] == 0 and rec[0]["abnormal"] is None and sys.executable in rec[0]["command"]
    assert rec[1]["exit_status"] == 3 and rec[1]["abnormal"] == "Command exited with non-zero status 3"


def test_deviation_paragraph_must_follow_the_deviations_heading():
    assert K.deviation_declared(f"# T\n\n## Validation\n\n{DEV_HEAD}\n\n**D1. Rule 3 is not met (written ...).**\n", "D1")
    assert K.deviation_declared(f"{DEV_HEAD}   \n**D1. x\n", "D1")                     # trailing blanks after the heading
    assert not K.deviation_declared(f"**D1. before\n\n{DEV_HEAD}\n\nnothing yet\n", "D1")  # only before the heading
    assert not K.deviation_declared("# T\n\n**D1. x\n", "D1")                           # no Deviations heading
    assert not K.deviation_declared(f"{DEV_HEAD}\n**D12. x\n", "D1")
    assert not K.deviation_declared(f"{DEV_HEAD}\n **D1. x\n", "D1")                   # not at the start of the line
    assert not K.deviation_declared(f"{DEV_HEAD}\n**D1 x\n", "D1")
    assert not K.deviation_declared("## Deviations\n**D1. x\n", "D1")
    # the registered pre-registration holds D1 under its Deviations heading (read only)
    assert K.deviation_declared((ROOT / "reports" / "kdd" / "prereg_E1_start_prior.md").read_text(), "D1")


# ---------------------------------------------------------------------------------------------------------------------
# the frozen writer

def _prereg(tmp_path, text=f"# E1\n\n{DEV_HEAD}\n\n**D1. Rule 3 is not met.**\n"):
    p = tmp_path / "prereg.md"
    p.write_text(text)
    return str(p)


def _ok_outcomes(**diff_kw):
    rec = K.parse_gnu_time(time_record("_r5000_pilot_sp5_shrink", 1700000))
    med = {"r5000_pilot": 9.7, "r5000_pilot_shrink": 1.7, "r5000_pilot_sp5_shrink": 2.5}
    return K.val_outcomes(first_chain_diff(**diff_kw), med, rec, "kdd_dev")


COMPLETE = {k: True for k, _ in K.VAL_ROWS}


def _refused(o, tmp_path, match, complete=COMPLETE, deviation="D1", prereg=None):
    out = tmp_path / "frozen.json"
    with pytest.raises(SystemExit, match=match):
        K.write_frozen(o, complete, "kdd_dev", "tables/sel.csv", str(out), prereg or _prereg(tmp_path), deviation)
    assert not out.exists() and not list(tmp_path.glob(".tmp_frozen_*"))


def test_frozen_guards(tmp_path):
    o = _ok_outcomes()
    assert o["vec_ok"] is False and o["d1"] in ("confirmed", "not confirmed") and o["rule4"] is True
    original = "not frozen: a rule is undecided or the vectorised advance check is not met"
    _refused(o, tmp_path, re.escape(original), deviation=None)                                   # no deviation option
    _refused(o, tmp_path, "holds no line starting with", prereg=_prereg(tmp_path, "# E1\n\n**D1. x\n"))    # no Deviations heading
    _refused(o, tmp_path, "holds no line starting with", prereg=_prereg(tmp_path, f"**D1. early\n\n{DEV_HEAD}\n"))  # only before it
    _refused(o, tmp_path, "holds no line starting with", prereg=_prereg(tmp_path, f"{DEV_HEAD}\n\n**D2. other\n"))
    _refused(o, tmp_path, "holds no line starting with", prereg=str(tmp_path / "missing.md"))
    _refused(_ok_outcomes(with_d1=False), tmp_path, "rows of the D1 check are missing or incomplete")
    d = first_chain_diff()
    d[("exact_vec_s1", "exact_per_edge_s1")]["complete"] = False
    o_inc = K.val_outcomes(d, {"r5000_pilot_sp5_shrink": 2.5}, K.parse_gnu_time(time_record("_r5000_pilot_sp5_shrink", 1)), "kdd_dev")
    _refused(o_inc, tmp_path, "rows of the D1 check are missing or incomplete")
    _refused(o, tmp_path, "incomplete validation rows", complete=dict(COMPLETE, r1000_sp5=False))
    for kw in (dict(rule4=False, time_ok=False), dict(rule4=False, mem_ok=False), dict(rule4=None, mem_ok=None, pilot_peak_kb=None),
               dict(rule4=None, pilot=None)):
        _refused(dict(o, **kw), tmp_path, "rule 4 is not met on both limits")
    for kw in (dict(spacing=None), dict(shrink=None), dict(vec_ok=None)):
        _refused(dict(o, **kw), tmp_path, re.escape(original))
    out = tmp_path / "frozen.json"
    out.write_text("{}")
    with pytest.raises(SystemExit, match="exists: frozen values are not overwritten"):
        K.write_frozen(o, COMPLETE, "kdd_dev", "tables/sel.csv", str(out), _prereg(tmp_path), "D1")
    assert out.read_text() == "{}"


def test_frozen_file_keeps_its_keys_and_passes_the_evaluation_chain_check(tmp_path):
    for s1, floor_vec, want in (((20, 12), (18, 13), "confirmed"), ((10, 12), (18, 13), "not confirmed")):   # any outcome of the check
        out = tmp_path / f"frozen_{want.replace(' ', '_')}.json"
        o = _ok_outcomes(s1=s1, floor_vec=floor_vec)
        assert o["d1"] == want
        fz = K.write_frozen(o, COMPLETE, "kdd_dev", "reports/kdd/tables/start_prior_val_selection.csv", str(out), _prereg(tmp_path), "D1")
        got = json.loads(out.read_text())
        assert got == fz and list(got)[:8] == ["spacing_m", "saturated", "shrink", "vec", "n_max", "source", "run", "written"]
        assert {k: got[k] for k in ("spacing_m", "saturated", "shrink", "vec", "n_max", "source", "run")} == dict(
            spacing_m=5, saturated=False, shrink=1, vec=1, n_max=400000, source="reports/kdd/tables/start_prior_val_selection.csv", run="kdd_dev")
        assert {k: got[k] for k in ("rule3_met", "rule3_deviation", "d1_check", "pilot_row", "pilot_median_s", "pilot_peak_rss_kb")} == dict(
            rule3_met=False, rule3_deviation="D1", d1_check=want, pilot_row="r5000_pilot_sp5_shrink", pilot_median_s=2.5, pilot_peak_rss_kb=1700000)
        assert _evaluation_chain_check(out).returncode == 0
    # rule 3 met: no deviation is needed or recorded
    d = first_chain_diff()
    d[("exact_vec", "exact_per_edge")] = pair(610, 20, 16)
    o = K.val_outcomes(d, {"r5000_pilot_sp5_shrink": 2.5}, K.parse_gnu_time(time_record("_r5000_pilot_sp5_shrink", 1700000)), "kdd_dev")
    out = tmp_path / "frozen_met.json"
    fz = K.write_frozen(o, COMPLETE, "kdd_dev", "x.csv", str(out), str(tmp_path / "missing.md"), "D1")
    assert fz["rule3_met"] is True and fz["rule3_deviation"] is None
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps(dict(spacing_m=0, shrink=2)))
    assert _evaluation_chain_check(bad).returncode != 0          # the snippet does reject a malformed file


def _evaluation_chain_check(frozen):
    """The validation snippet of scripts/run_kdd_start.sh (the heredoc it runs before its first step), run on a file."""
    sh = (ROOT / "scripts" / "run_kdd_start.sh").read_text()
    code = sh.split("<<'PYEOF'", 1)[1].split("\n", 1)[1].split("\nPYEOF\n", 1)[0]       # the lines after the marker line
    return subprocess.run([sys.executable, "-"], input=code, text=True, capture_output=True, env=dict(os.environ, FROZEN_FILE=str(frozen)))


# ---------------------------------------------------------------------------------------------------------------------
# the validation selection end to end on a synthetic run

def _synthetic_run(tmp_path, monkeypatch, with_new_rows=True):
    """A synthetic run_x with every validation row (invented windows): 6 drivers x 25 windows, the first 120 are the
    pilot windows. Route outcomes are written into pred_x_m (1 = recovered) and read back by a stand-in window_metrics.
    The 1 km seed-to-seed difference (-4 of 150 windows) is set apart from the two exact-start ones (+1 of 150 each), so
    a D1 check that read it would come out differently."""
    preds = tmp_path / "preds"
    monkeypatch.setattr(paths, "PREDS", str(preds))
    ids = [f"person{d}/trip{t}/w05/0" for d in range(6) for t in range(25)]
    man = pd.DataFrame(dict(episode_id=ids, driver=[e.split("/")[0] for e in ids], drive=[e.split("/")[1] for e in ids], fold="val", win="w05", eligible_main=True))
    man.to_parquet(tmp_path / "manifest.parquet", index=False)
    man[["episode_id"]].assign(map_ok=True).to_parquet(tmp_path / "map.parquet", index=False)
    man[["episode_id", "driver", "drive", "fold"]].assign(k=0, t0_s=0.0).to_csv(tmp_path / "val.csv", index=False)
    idx = np.arange(len(ids))
    base = (idx % 2 == 0).astype(int)                          # 75 of 150 recovered

    def flip_up(v, which):
        v = v.copy()
        v[which] = 1
        return v
    odd = idx[idx % 2 == 1]
    out = {"exact_per_edge": base, "exact_vec": flip_up(base, odd[:3]), "exact_per_edge_s1": flip_up(base, odd[10:11]),
           "r1000_sp20": (idx < 40).astype(int), "r1000_sp10": (idx < 43).astype(int), "r1000_sp5": (idx < 46).astype(int),
           "r1000_sp10_shrink": (idx < 43).astype(int), "r1000_sp10_s1": (idx < 39).astype(int),
           "r5000_pilot": (idx < 30).astype(int), "r5000_pilot_shrink": (idx < 30).astype(int)}
    if with_new_rows:
        out["exact_vec_s1"] = flip_up(out["exact_per_edge_s1"], odd[20:23])
        out["r5000_pilot_sp5_shrink"] = (idx < 31).astype(int)
    stems = dict(K.VAL_ROWS)
    d = preds / "run_x" / "F-M-Hm"
    d.mkdir(parents=True)
    for key, v in out.items():
        win = ids[:120] if key in K.VAL_PILOT_KEYS else ids
        st = stems[key]
        pd.DataFrame(dict(episode_id=win, t=0.0, candidate_id=0, pred_x_m=[float(v[ids.index(e)]) for e in win])).to_parquet(d / f"{st}.part0.parquet", index=False)
        pd.DataFrame(dict(protocol="F-M-Hm", baseline="b", key=win, secs=2.5 if key == "r5000_pilot_sp5_shrink" else 1.0, ok=1)).to_csv(d / f"{st}.part0.timing.csv", index=False)
        (d / f"{st}.part0.meta.json").write_text(json.dumps(dict(partial=False)))
    monkeypatch.setattr(K, "load_references", lambda man_: {e: object() for e in man_.episode_id})

    def metrics(ep, pred):
        if pred is None or len(pred) == 0:
            return dict(no_output=True, route_ok=False, start_within_100=False)
        ok = bool(pred.pred_x_m.iloc[0] > 0.5)
        return dict(no_output=False, route_ok=ok, start_within_100=ok)
    monkeypatch.setattr(K, "window_metrics", metrics)
    (tmp_path / "pilot.time").write_text(time_record("_r5000_pilot_sp5_shrink", 1700000, run="run_x"))
    return SimpleNamespace(val=True, folds=["val"], run="run_x", manifest=str(tmp_path / "manifest.parquet"), map_episodes=str(tmp_path / "map.parquet"),
                           val_cohort=str(tmp_path / "val.csv"), out=str(tmp_path / "tables"), pilot_time_log=str(tmp_path / "pilot.time"),
                           write_frozen=True, rule3_deviation="D1", prereg=_prereg(tmp_path), frozen_out=str(tmp_path / "frozen.json"))


def test_validation_selection_end_to_end(tmp_path, monkeypatch, capsys):
    args = _synthetic_run(tmp_path, monkeypatch)
    # without the GNU time file of the pilot, the peak memory and rule 4 are undecided and nothing is frozen
    args.pilot_time_log = None
    with pytest.raises(SystemExit, match=re.escape("rule 4 is not met on both limits on the pilot row chosen by rules 1 and 2 "
                                                   "(r5000_pilot_sp5_shrink: median seconds per window met, peak memory undecided)")):
        K.val_selection(args)
    assert "peak memory undecided (no --pilot-time-log)" in capsys.readouterr().out and not (tmp_path / "frozen.json").exists()
    args.pilot_time_log = str(tmp_path / "pilot.time")
    K.val_selection(args)
    printed = capsys.readouterr().out
    t = pd.read_csv(tmp_path / "tables" / "start_prior_val_selection.csv")
    assert (t.kind == "configuration").sum() == 12 and (t.kind == "paired difference").sum() == 9 and t.complete.all()
    pr = t[t.kind == "paired difference"].set_index("key")
    assert pr.loc["exact_vec minus exact_per_edge", ["n_changed", "n_gained", "n_lost"]].tolist() == [3, 3, 0]
    assert pr.loc["exact_vec_s1 minus exact_per_edge_s1", ["n_changed", "n_gained", "n_lost"]].tolist() == [3, 3, 0]
    assert pr.loc["exact_vec_s1 minus exact_vec", ["n_changed", "n_gained", "n_lost"]].tolist() == [7, 4, 3]
    assert pr.loc["exact_per_edge_s1 minus exact_per_edge", ["n_changed", "n_gained", "n_lost"]].tolist() == [1, 1, 0]
    assert pr.loc["r1000_sp10_s1 minus r1000_sp10", ["n_changed", "n_gained", "n_lost"]].tolist() == [4, 0, 4]
    for k, r in pr.iterrows():                                      # the mean is (gained - lost) / n on every paired row
        assert r.route_ok == pytest.approx((r.n_gained - r.n_lost) / r.n)
    assert t[t.kind == "configuration"][["n_changed", "n_gained", "n_lost"]].isna().all().all()
    assert "rule 1 (spacing): 5 m, saturation NOT shown" in printed and "rule 2 (shrink, on only if within 1 point at 1 km and at 5 km): on" in printed
    assert "rule 3 (vectorised advance within 1 point of the per-edge advance): NOT met" in printed
    assert re.search(r"^noise floor, seed 1 minus seed 0, R = 1 km at 10 m: -2\.67 points", printed, re.M)
    # the D1 check: confirmed on the exact-start rows (with the 1 km floor of -2.67 points it would not be)
    assert re.search(r"^D1 check .*: confirmed; mean of the two same-seed differences \+2\.00 points", printed, re.M)
    assert re.search(r"; seed 1 minus seed 0, per-edge advance: \+0\.67 points \[[^\]]*\] \(1 windows change, 1 gained, 0 lost, of 150\)"
                     r"; seed 1 minus seed 0, vectorised advance: \+0\.67 points \[[^\]]*\] \(7 windows change, 4 gained, 3 lost, of 150\)$", printed, re.M)
    assert re.search(r"^rule 4 \(pilot at R = 5 km, judged on .*r5000_pilot_sp5_shrink.*\): met; median 2\.5 s \(met\); peak memory 1700000 kB", printed, re.M)
    fz = json.loads((tmp_path / "frozen.json").read_text())
    assert (fz["spacing_m"], fz["shrink"], fz["rule3_met"], fz["rule3_deviation"], fz["d1_check"], fz["pilot_row"], fz["pilot_median_s"], fz["pilot_peak_rss_kb"]) == (
        5, 1, False, "D1", "confirmed", "r5000_pilot_sp5_shrink", 2.5, 1700000)
    with pytest.raises(SystemExit, match="exists: frozen values are not overwritten"):         # a second freeze never overwrites
        K.val_selection(args)


def test_validation_selection_before_the_second_chain(tmp_path, monkeypatch, capsys):
    args = _synthetic_run(tmp_path, monkeypatch, with_new_rows=False)
    args.pilot_time_log = None
    with pytest.raises(SystemExit, match="rows of the D1 check are missing or incomplete"):
        K.val_selection(args)
    printed = capsys.readouterr().out
    assert re.search(r"^D1 check .*: undecided \(missing or incomplete: exact_vec_s1 minus exact_per_edge_s1, exact_vec_s1 minus exact_vec\)", printed, re.M)
    assert re.search(r"^rule 4 .*r5000_pilot_sp5_shrink.*: undecided; median not available .*; peak memory undecided \(no --pilot-time-log\)", printed, re.M)
    assert not (tmp_path / "frozen.json").exists()
    t = pd.read_csv(tmp_path / "tables" / "start_prior_val_selection.csv")
    assert len(t) == 17                                              # the rows of the first chain


# ---------------------------------------------------------------------------------------------------------------------
# amendment A10: windows that start on a mapped road

A10_LABEL = "A10 sensitivity analysis (registered result: all windows)"          # the value of the column start_on_map_analysis
A10_STRATUM = "start within 50 m of a mapped drivable edge (A10, sensitivity analysis)"
A10_LEVELS = {True: "within 50 m (start_on_map)", False: "beyond 50 m"}


def test_start_on_map_flag_and_cohorts(tmp_path, capsys):
    tab = pd.DataFrame(dict(episode_id=list("abcde"), start_edge_dist_m=[0.0, 50.0, 50.000001, np.inf, np.nan]))
    assert K.start_on_map_flags(list("abcdez"), tab).tolist() == [True, True, False, False, False, False]
    rows = []
    for i in range(12):
        fold = "test" if i < 6 else "few_shot_heldout"
        rows.append(dict(episode_id=f"q{i}/r{i}/w05/0", driver=f"q{i}", drive=f"r{i}", win="w05", fold=fold, max_gap_s=1.0, eligible_main=True, set="main"))
        rows.append(dict(episode_id=f"q{i}/r{i}/w15/0", driver=f"q{i}", drive=f"r{i}", win="w15", fold=fold, max_gap_s=1.0, eligible_main=True, set="main"))
    rows += [dict(episode_id="c0/r0/w05/0", driver="c0", drive="r0", win="w05", fold="test", max_gap_s=1.0, eligible_main=True, set="controlled"),
             dict(episode_id="v0/r0/w05/0", driver="v0", drive="r0", win="w05", fold="val", max_gap_s=1.0, eligible_main=True, set="main")]
    man = pd.DataFrame(rows)
    man.to_parquet(tmp_path / "m.parquet", index=False)
    dist = {e: (10.0 if k % 3 else 120.0) for k, e in enumerate(man.episode_id)}
    mp = pd.DataFrame(dict(episode_id=list(dist), start_edge_dist_m=list(dist.values()), map_ok=True))
    mp.loc[mp.episode_id == "q11/r11/w15/0", "map_ok"] = False                     # fails the v1.1 map rule: not in the cohort
    mp.to_parquet(tmp_path / "map.parquet", index=False)
    pd.DataFrame(dict(episode_id=[e for e in man.episode_id if "/w05/" in e])).to_csv(tmp_path / "c05.csv", index=False)
    pd.DataFrame(dict(episode_id=[e for e in man.episode_id if "/w15/" in e])).to_csv(tmp_path / "c15.csv", index=False)
    args = SimpleNamespace(manifest=str(tmp_path / "m.parquet"), map_episodes=str(tmp_path / "map.parquet"), w05_cohort=str(tmp_path / "c05.csv"),
                           w15_cohort=str(tmp_path / "c15.csv"), folds=["test", "few_shot_heldout"])
    coh = K.eval_cohorts(args)
    printed = capsys.readouterr().out
    want05 = [dist[e] <= 50 for e in coh["w05"].episode_id]
    assert len(coh["w05"]) == 12 and coh["w05"].start_on_map.tolist() == want05 and sum(want05) == 8
    assert len(coh["w15"]) == 11 and int(coh["w15"].start_on_map.sum()) == sum(dist[e] <= 50 for e in coh["w15"].episode_id)
    assert f"w05 cohort: 8 of 12 windows start within 50 m of a mapped drivable edge, 4 do not" in printed


def _windows(n_drivers=5, per_driver=6, seed=0):
    """Per-window rows of the evaluation mode for pf_lineage (R = 0 and 1000) and its vec0 row, both folds."""
    rng = np.random.default_rng(seed)
    rows = []
    for dec, R in (("pf_lineage", 0), ("pf_lineage", 1000), ("pf_lineage_vec0", 0)):
        for d in range(n_drivers):
            for k in range(per_driver):
                eid = f"u{d}/s{k}/w05/0"
                ok = bool(rng.random() < (0.7 if R == 0 else 0.4))
                lock = float(rng.uniform(5, 200)) if ok else np.inf
                rows.append(dict(episode_id=eid, driver=f"u{d}", fold="test" if d < 3 else "few_shot_heldout", win="w05", decoder=dec, radius_m=R,
                                 method="m", protocol="F-M-Hm", attempted=True, partial=False, no_output=not ok, route_ok=ok, start_within_100=ok,
                                 end_within_100=ok, end_within_500=ok, locked100=np.isfinite(lock), locked50=np.isfinite(lock), acquired100=np.isfinite(lock),
                                 lock100_s=lock, lock50_s=lock, acq100_s=lock, start_err_m=10.0 if ok else np.inf, max_gap_s=1.0, capped=False,
                                 road_m=np.nan if R == 0 else 5000.0, n_init=np.nan, n_absent_tiles=0.0, start_on_map=(k % 3 != 0)))
    return pd.DataFrame(rows)


def test_summary_table_adds_start_on_map_after_the_registered_columns():
    W = _windows()
    folds = [("test", ["test"]), ("few_shot_heldout", ["few_shot_heldout"]), ("both", ["test", "few_shot_heldout"])]
    tab = K.summary_table(W, "w05", folds, lambda *a: 0)
    som = [c for c in tab.columns if c.startswith(K.SOM)]
    assert som and tab.columns.tolist()[-len(som):] == som                      # every A10 column after every registered one
    assert (tab[f"{K.SOM}analysis"] == A10_LABEL).all() and K.SOM_LABEL == A10_LABEL
    reg = [c for c in tab.columns if c not in som]
    flagged_all = K.summary_table(W.assign(start_on_map=True), "w05", folds, lambda *a: 0)
    pd.testing.assert_frame_equal(tab[reg], flagged_all[reg])                    # the registered columns do not depend on the flag
    for c in ("route_ok", "start_within_100", "locked100", "lock100_s_median", "d_route_ok", "dvec_route_ok", "d_start_within_100_lo"):
        both = flagged_all[c].notna()
        assert np.allclose(flagged_all.loc[both, c], flagged_all.loc[both, f"{K.SOM}{c}"], equal_nan=True)   # all windows on the map: same values
    r = tab[(tab.fold == "both") & (tab.decoder == "pf_lineage") & (tab.radius_m == 1000)].iloc[0]
    sub = W[(W.decoder == "pf_lineage") & (W.radius_m == 1000) & W.start_on_map]
    assert r[f"{K.SOM}n"] == len(sub) == 20 and r[f"{K.SOM}route_ok"] == pytest.approx(sub.route_ok.mean())
    s0 = W[(W.decoder == "pf_lineage_vec0") & W.start_on_map].set_index("episode_id").route_ok.astype(float)
    assert r[f"{K.SOM}dvec_route_ok"] == pytest.approx((sub.set_index("episode_id").route_ok.astype(float) - s0).mean())
    assert r["route_ok"] == pytest.approx(W[(W.decoder == "pf_lineage") & (W.radius_m == 1000)].route_ok.mean())
    grid = np.arange(0.0, 300.0 + 1e-9, 5.0)
    cur = K.start_on_map_curve(W[(W.decoder == "pf_lineage") & (W.radius_m == 1000)], grid)
    assert cur[f"{K.SOM}n"] == 20 and np.allclose(cur[f"{K.SOM}share_lock100"], [(sub.lock100_s <= t).mean() for t in grid])
    empty = K.start_on_map_curve(W.assign(start_on_map=False), grid)
    assert empty[f"{K.SOM}n"] == 0 and np.isnan(empty[f"{K.SOM}share_lock100"]).all()


DIST_CYCLE = (0.0, 12.0, 50.0, 50.5, 130.0, np.nan)        # start_edge_dist_m of the invented bench: the first three are within 50 m


def _eval_bench(tmp_path, monkeypatch):
    """An invented evaluation bench for main(): manifest, map table, density table, cohort lists, and the predictions,
    timing and side files of every expected row, under tmp_path (paths.PREDS and paths.SCORES redirected). References,
    window metrics and turn counts are stand-ins; a window's outcome is a function of a code written into its prediction,
    and one window in nine of every row is attempted without output (a failure). Returns {episode id: distance}."""
    monkeypatch.setattr(paths, "PREDS", str(tmp_path / "preds"))
    monkeypatch.setattr(paths, "SCORES", str(tmp_path / "scores"))
    rows = []
    for win, n_drivers, per in (("w05", 6, 3), ("w15", 4, 2)):
        for d in range(n_drivers):
            for k in range(per):
                rows.append(dict(episode_id=f"h{d}/j{k}/{win}/0", driver=f"h{d}", drive=f"j{k}", win=win, fold="test" if d % 2 else "few_shot_heldout",
                                 max_gap_s=1.0 + 2.0 * (k % 2), eligible_main=True, set="main"))
    rows.append(dict(episode_id="h9/j0/w05/0", driver="h9", drive="j0", win="w05", fold="val", max_gap_s=1.0, eligible_main=True, set="main"))
    man = pd.DataFrame(rows)
    m = tmp_path / "m"
    m.mkdir()
    man.to_parquet(m / "man.parquet", index=False)
    dist = {e: DIST_CYCLE[(i + i // 3) % len(DIST_CYCLE)] for i, e in enumerate(man.episode_id)}      # both levels in every fold
    mp = pd.DataFrame(dict(episode_id=list(dist), map_ok=True, start_edge_dist_m=list(dist.values())))
    mp.loc[mp.episode_id == "h0/j1/w05/0", "map_ok"] = False          # fails the v1.1 map rule: not in the cohort
    mp.to_parquet(m / "map.parquet", index=False)
    man[["episode_id"]].assign(nodes_per_km2=np.linspace(10.0, 900.0, len(man))).to_parquet(m / "dens.parquet", index=False)
    man[man.win == "w05"][["episode_id"]].to_csv(m / "c05.csv", index=False)
    man[man.win == "w15"][["episode_id"]].to_csv(m / "c15.csv", index=False)
    files = {}
    for win, key, base, group, proto, R, st in K.expected_rows(["w05", "w15"]):
        f = files.setdefault((proto, st, R), dict(pred=[], timing=[], side=[]))
        for e in man.episode_id[(man.win == win) & (man.fold != "val")]:
            code = zlib.crc32(f"{st}|{e}".encode()) % 10007
            f["timing"].append(dict(protocol=proto, baseline=base, key=e, secs=1.0, ok=int(code % 9 != 0)))
            if code % 9:
                f["pred"].append(dict(episode_id=e, t=0.0, candidate_id=0, pred_x_m=float(code)))
            if R:
                f["side"].append(dict(episode_id=e, n_init=2000 + code, capped=bool(code % 11 == 0), road_m=1000.0 + 7.0 * code, n_final=2000,
                                      n_absent_tiles=int(code % 13 == 0)))
    for (proto, st, R), f in files.items():
        d = tmp_path / "preds" / "bench" / proto
        d.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(f["pred"]).to_parquet(d / f"{st}.part0.parquet", index=False)
        pd.DataFrame(f["timing"]).to_csv(d / f"{st}.part0.timing.csv", index=False)
        (d / f"{st}.part0.meta.json").write_text(json.dumps(dict(partial=False)))
        if R:
            pd.DataFrame(f["side"]).to_csv(d / f"{st}.part0.startprior.csv", index=False)

    def metrics(ep, pred):
        if pred is None or len(pred) == 0:
            out = dict(no_output=True, route_ok=False, end_within_100=False, end_within_500=False, start_within_100=False,
                       lock100_s=np.inf, lock50_s=np.inf, acq100_s=np.inf, start_err_m=np.inf)
        else:
            c = int(pred.pred_x_m.iloc[0])
            lock = float(5 * (c % 50)) if c % 3 else np.inf
            out = dict(no_output=False, route_ok=bool(c % 2), end_within_100=bool(c % 5 == 0), end_within_500=bool(c % 5 < 3),
                       start_within_100=bool(c % 7 < 4), lock100_s=lock, lock50_s=lock + 5.0, acq100_s=lock, start_err_m=float(c % 300))
        out["locked100"], out["locked50"], out["acquired100"] = (bool(np.isfinite(out[k])) for k in ("lock100_s", "lock50_s", "acq100_s"))
        return out
    monkeypatch.setattr(K, "load_references", lambda man_: {e: e for e in man_.episode_id})
    monkeypatch.setattr(K, "window_metrics", metrics)
    monkeypatch.setattr(K, "turn_times", lambda ep: list(range(sum(map(ord, ep)) % 6)))      # 0 to 5 turns, not tied to the A10 flag
    # for speed: 20 driver resamples instead of 1000 and a 50 s grid of the lock curve (the checks read point estimates and
    # counts, which neither changes)
    orig = {f: getattr(stats, f) for f in ("mean_ci", "median_inf", "seed_median", "paired")}
    monkeypatch.setattr(stats, "mean_ci", lambda v, c, n_boot=20, *a, **kw: orig["mean_ci"](v, c, n_boot, *a, **kw))
    monkeypatch.setattr(stats, "median_inf", lambda v, c, n_boot=20, *a, **kw: orig["median_inf"](v, c, n_boot, *a, **kw))
    monkeypatch.setattr(stats, "seed_median", lambda v, c, n_boot=20, *a, **kw: orig["seed_median"](v, c, n_boot, *a, **kw))
    monkeypatch.setattr(stats, "paired", lambda x, y, c, n_boot=20, *a, **kw: orig["paired"](x, y, c, n_boot, *a, **kw))
    monkeypatch.setattr(K, "CURVE_STEP_S", 50.0)
    monkeypatch.setattr(sys, "argv", ["kdd_start_tables.py", "--run", "bench", "--manifest", str(m / "man.parquet"), "--map-episodes", str(m / "map.parquet"),
                                      "--density", str(m / "dens.parquet"), "--w05-cohort", str(m / "c05.csv"), "--w15-cohort", str(m / "c15.csv"),
                                      "--out", str(tmp_path / "out"), "--frozen", str(m / "none.json")])
    return dist


def test_evaluation_mode_writes_the_a10_stratum_next_to_the_registered_result(tmp_path, monkeypatch, capsys):
    dist = _eval_bench(tmp_path, monkeypatch)
    K.main()
    printed = capsys.readouterr().out
    out = tmp_path / "out"
    W = pd.read_parquet(tmp_path / "scores" / "bench" / "start_prior_windows.parquet")
    # the per-window cache: the A10 flag of every window follows the map table (50 m itself is within; no distance: off the map)
    want = W.episode_id.map(lambda e: bool(np.isfinite(dist[e]) and dist[e] <= 50.0))
    assert W.start_on_map.tolist() == want.tolist() and want.any() and not want.all()
    assert "h0/j1/w05/0" not in set(W.episode_id) and set(W.fold) == {"test", "few_shot_heldout"}
    for win in ("w05", "w15"):
        c = W[(W.win == win) & (W.decoder == "pf_lineage") & (W.radius_m == 0)]
        assert f"{win} cohort: {int(c.start_on_map.sum())} of {len(c)} windows start within 50 m of a mapped drivable edge, {int((~c.start_on_map).sum())} do not" in printed
    folds = {"test": ["test"], "few_shot_heldout": ["few_shot_heldout"], "both": ["test", "few_shot_heldout"]}

    def sel(win, fold, decoder, R):
        return W[(W.win == win) & (W.decoder == decoder) & (W.radius_m == R) & W.fold.isin(folds[fold])]
    # summary tables: the registered columns on all windows; the A10 columns, labelled, on the windows that start on the map
    for win in ("w05", "w15"):
        tab = pd.read_csv(out / f"start_prior_{win}.csv")
        assert len(tab) and (tab["start_on_map_analysis"] == A10_LABEL).all()
        for r in tab.itertuples(index=False):
            d = sel(win, r.fold, r.decoder, r.radius_m)
            s = d[d.start_on_map]
            assert (r.n, r.start_on_map_n) == (len(d), len(s)) and 0 < len(s) < len(d)
            assert r.route_ok == pytest.approx(d.route_ok.mean()) and r.start_on_map_route_ok == pytest.approx(s.route_ok.mean())
            assert r.start_on_map_locked100 == pytest.approx(s.locked100.mean()) and r.start_on_map_n_no_output == int(s.no_output.sum())
    # lock curve: the registered curve on all windows; the A10 curve, labelled, on the windows that start on the map
    lc = pd.read_csv(out / "start_prior_lock_curve.csv")
    assert {"start_on_map_n", "start_on_map_share_lock100", "start_on_map_share_lock100_lo", "start_on_map_share_lock100_hi"} <= set(lc.columns)
    assert (lc["start_on_map_analysis"] == A10_LABEL).all()
    for (win, fold, dec, R), f in lc.groupby(["win", "fold", "decoder", "radius_m"]):
        d = sel(win, fold, dec, R)
        s = d[d.start_on_map]
        assert (int(f.n.iloc[0]), int(f.start_on_map_n.iloc[0])) == (len(d), len(s))
        assert np.allclose(f.share_lock100, [(d.lock100_s <= t).mean() for t in f.t_s])
        assert np.allclose(f.start_on_map_share_lock100, [(s.lock100_s <= t).mean() for t in f.t_s])
    # strata: after every row of section 13, the A10 stratum with its two levels, on the five-minute cohort
    st = pd.read_csv(out / "start_prior_strata.csv")
    a10 = st.stratum == A10_STRATUM
    assert a10.any() and (~a10).any() and st.index[a10].min() > st.index[~a10].max()
    assert set(st.level[a10]) == set(A10_LEVELS.values())
    assert a10.sum() == 2 * len(folds) * sum(len(radii) for _, _, _, _, radii in K.DECODERS)   # both levels of every decoder, radius and fold
    for r in st[a10].itertuples(index=False):
        d = sel("w05", r.fold, r.decoder, r.radius_m)
        g = d[d.start_on_map == (r.level == A10_LEVELS[True])]
        assert r.n == len(g) and r.route_ok == pytest.approx(g.route_ok.mean()) and r.locked100 == pytest.approx(g.locked100.mean())


# ---------------------------------------------------------------------------------------------------------------------
# the second validation chain, expanded with a stand-in interpreter that only echoes its arguments

CHAIN_CODE = ["scripts/run_baseline.py", "scripts/score.py", "scripts/kdd_start_tables.py", "scripts/kdd_pf_advance_val.py", "scripts/paper_curves.py",
              "pytest.ini", "tests/conftest.py", "tests/test_start_prior.py", "tests/test_map_beam.py", "tests/test_map_pf.py", "tests/data/golden_default_path.npz"]
N_VAL = 610
STEP_SCRIPTS = ("scripts/run_baseline.py", "scripts/score.py", "scripts/kdd_start_tables.py", "scripts/kdd_pf_advance_val.py")


def _chain_tree(tmp_path, fail_on=None, touch_on=None):
    """A copy of the files the chains hash and read, a synthetic validation list, a stand-in interpreter and stand-ins for
    the memory gate. The stand-in interpreter echoes its arguments and appends them to the trace file $CHAIN_TRACE (a line
    RUN ...), followed by the line count and sha256 of the file every --episodes-file names (EPFILE ...; the pilot list
    is a temporary file that is gone when the chain ends). The stand-ins for awk and sleep make every call of the memory
    gate wait exactly once (the first poll of a call reads below the gate, the next one above it); each wait is a line
    SLEEP in the trace."""
    tree = tmp_path / "GPS"
    for f in CHAIN_CODE + ["scripts/run_kdd_start_val2.sh", "scripts/run_kdd_start_val.sh"]:
        (tree / f).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / f, tree / f)
    shutil.copytree(ROOT / "src" / "cantraj", tree / "src" / "cantraj", ignore=shutil.ignore_patterns("__pycache__"))
    (tree / "manifests").mkdir()
    (tree / "manifests" / "icde_agent_val.csv").write_text("episode_id,driver,drive\n" + "".join(f"a{i}/b{i}/w05/0,a{i},b{i}\n" for i in range(N_VAL)))
    py = tmp_path / "standin.sh"
    body = ('echo "$@"\n'
            '{ printf RUN; for a in "$@"; do printf " %s" "$a"; done; echo; } >> "$CHAIN_TRACE"\n'
            'prev=""\n'
            'for a in "$@"; do\n'
            '  if [ "$prev" = "--episodes-file" ]; then\n'
            '    echo "EPFILE lines=$(wc -l < "$a") sha256=$(sha256sum < "$a" | cut -d " " -f 1)" >> "$CHAIN_TRACE"\n'
            '  fi\n'
            '  prev=$a\n'
            'done\n')
    if fail_on:
        body += f'case "$*" in *"{fail_on}"*) exit 3;; esac\n'
    if touch_on:
        body += f'case "$*" in *"{touch_on}"*) echo "# changed" >> "{tree}/tests/conftest.py";; esac\n'
    py.write_text("#!/bin/sh\n" + body + "exit 0\n")
    fake = tmp_path / "fakebin"
    fake.mkdir()
    (fake / "awk").write_text('#!/bin/sh\nn=$(cat "$CHAIN_GATE_POLLS" 2>/dev/null || echo 0)\nn=$((n + 1))\necho "$n" > "$CHAIN_GATE_POLLS"\n'
                              'if [ $((n % 2)) -eq 1 ]; then echo 0; else echo 999999; fi\n')
    (fake / "sleep").write_text('#!/bin/sh\necho "SLEEP $*" >> "$CHAIN_TRACE"\n')
    for f in (py, fake / "awk", fake / "sleep"):
        f.chmod(0o755)
    (tmp_path / "tmp").mkdir()
    return tree, py


def _expand(tree, py, script, tmp_path, tag="run"):
    """Run a chain script of the copied tree with the stand-ins (memory gate 1000 MB); returns (rc, output, trace lines)."""
    trace = tmp_path / f"trace_{tag}.txt"
    env = dict(os.environ, PYTHON=str(py), GATE_MB="1000", TMPDIR=str(tmp_path / "tmp"), CHAIN_TRACE=str(trace),
               CHAIN_GATE_POLLS=str(tmp_path / f"polls_{tag}.txt"), PATH=f"{tmp_path / 'fakebin'}{os.pathsep}{os.environ.get('PATH', '')}")
    r = subprocess.run(["bash", str(tree / "scripts" / script)], env=env, capture_output=True, text=True, timeout=120)
    return r.returncode, r.stdout + r.stderr, (trace.read_text().splitlines() if trace.exists() else [])


def _starts(out):
    """The START lines of the runner steps ('(timed)|<flags>' or '|<flags>')."""
    return [(m.group(1) or "").strip() + "|" + m.group(2) for m in re.finditer(r"^\d{4}-\d\d-\d\d \d\d:\d\d:\d\d START (\(timed\) )?(--baselines .*)$", out, re.M)]


def _step_calls(trace):
    """The trace without its EPFILE lines (ev), and (position in ev, RUN line, the EPFILE line written by the same call or
    None) of every call of a step script."""
    ev, calls = [], []
    for ln in trace:
        if ln.startswith("EPFILE "):
            if calls and calls[-1][0] == len(ev) - 1:
                calls[-1] = (calls[-1][0], calls[-1][1], ln)
            continue
        if ln.startswith("RUN ") and len(ln.split()) > 1 and ln.split()[1] in STEP_SCRIPTS:
            calls.append((len(ev), ln, None))
        ev.append(ln)
    return calls, ev


def _lists(tree):
    """The EPFILE lines of the full validation list and of its first 120 windows (head -n 121, with the header)."""
    full = (tree / "manifests" / "icde_agent_val.csv").read_bytes()
    head = b"".join(full.splitlines(keepends=True)[:121])
    return (f"EPFILE lines={N_VAL + 1} sha256={hashlib.sha256(full).hexdigest()}", f"EPFILE lines=121 sha256={hashlib.sha256(head).hexdigest()}")


_TOOLS = all(shutil.which(t) for t in ("bash", "nice", "ionice", "sha256sum", "mktemp", "wc", "cut")) and os.path.exists("/usr/bin/time") and os.path.exists("/bin/sh")


@pytest.mark.skipif(not _TOOLS, reason="bash, coreutils, ionice or GNU time missing")
def test_second_chain_expands_to_the_first_chain_commands(tmp_path):
    tree, py = _chain_tree(tmp_path)
    rc2, out2, trace2 = _expand(tree, py, "run_kdd_start_val2.sh", tmp_path, "val2")
    rc1, out1, trace1 = _expand(tree, py, "run_kdd_start_val.sh", tmp_path, "val1")
    assert rc2 == 0 and rc1 == 0 and "CHAIN DONE" in out2
    s1, s2 = _starts(out1), _starts(out2)

    def tmpfile(c):                 # the pilot list is a fresh temporary file in each chain
        return re.sub(r"--episodes-file \S*tmp\.\w+\.csv", "--episodes-file <PILOT>", c)

    def ppm(c):                     # the first chain computes ppm with the interpreter, which here only echoes
        return re.sub(r"ppm=.*?,vec=", "ppm=<PPM>,vec=", c)
    vec = [c for c in s1 if c.startswith("|--baselines map_pf_steer_lineage --group G3 --protocols F-M-Hm --set vec=1 --stem-suffix _vec --run")]
    seed1 = [c for c in s1 if c.startswith("|--baselines map_pf_steer_lineage_s1 --group G3 --protocols F-M-Hm --run")]
    pilot = [c for c in s1 if c.startswith("(timed)|") and "--stem-suffix _r5000_pilot_shrink " in c]
    assert len(vec) == len(seed1) == len(pilot) == 1
    assert [tmpfile(c) for c in s2] == [
        vec[0].replace("--baselines map_pf_steer_lineage ", "--baselines map_pf_steer_lineage_s1 ", 1),
        tmpfile(ppm(pilot[0])).replace("ppm=<PPM>", "ppm=0.2").replace("--stem-suffix _r5000_pilot_shrink ", "--stem-suffix _r5000_pilot_sp5_shrink ")]
    assert s2[0] == seed1[0].replace("--protocols F-M-Hm --run", "--protocols F-M-Hm --set vec=1 --stem-suffix _vec --run", 1)
    assert "--set ppm=0.2,vec=1,shrink=1 --stem-suffix _r5000_pilot_sp5_shrink " in s2[1]
    # the later steps, in order, and nothing that writes a frozen file or starts the evaluation chain
    for want in ("START score --run kdd_dev --folds val", "scripts/score.py --run kdd_dev --manifest manifests/episode_manifest_v1.parquet --eligible-only --folds val --workers 2 --resume",
                 "scripts/kdd_start_tables.py --val --run kdd_dev --folds val --pilot-time-log logs/kdd_dev_pilot_sp5_shrink.time", "scripts/kdd_pf_advance_val.py --run kdd_dev"):
        assert want in out2
    assert out2.index("scripts/score.py") < out2.index("scripts/kdd_start_tables.py") < out2.index("scripts/kdd_pf_advance_val.py")
    assert "write-frozen" not in out2 and "run_kdd_start.sh" not in out2
    # the windows every step reads: the exact-start row the whole validation list, the pilot the first 120 windows of it
    # (head -n 121 with the header), the same list as the pilots of the first chain
    full, head = _lists(tree)
    calls2, ev2 = _step_calls(trace2)
    assert [ln.split()[1] for _, ln, _ in calls2] == ["scripts/run_baseline.py", "scripts/run_baseline.py", "scripts/score.py",
                                                       "scripts/kdd_start_tables.py", "scripts/kdd_pf_advance_val.py"]
    assert [e for _, _, e in calls2] == [full, head, None, None, None]
    calls1, _ = _step_calls(trace1)
    assert [e for _, ln, e in calls1 if "--stem-suffix _r5000_pilot" in ln] == [head, head]
    assert all(e == full for _, ln, e in calls1 if ln.split()[1] == "scripts/run_baseline.py" and "--stem-suffix _r5000_pilot" not in ln)
    # the memory gate waits once right before every step (and only there)
    assert sum(ln.startswith("SLEEP ") for ln in ev2) == len(calls2) == 5
    assert all(k > 0 and ev2[k - 1] == "SLEEP 60" for k, _, _ in calls2)
    # the time record is appended to the time file and printed in the log; the code hashes are recorded; no temp file is left
    tl = (tree / "logs" / "kdd_dev_pilot_sp5_shrink.time").read_text()
    rec = K.parse_gnu_time(tl)
    assert len(rec) == 1 and "--stem-suffix _r5000_pilot_sp5_shrink" in rec[0]["command"] and "Maximum resident set size" in out2
    sha = (tree / "logs" / "kdd_dev_val2.sha256").read_text().splitlines()
    assert any(ln.endswith(" scripts/run_kdd_start_val2.sh") for ln in sha) and any(ln.endswith(" src/cantraj/baselines/map_pf.py") for ln in sha)
    assert not list((tmp_path / "tmp").iterdir())
    for k in ("START", "END rc="):
        assert out2.count(k) == 5
    # a resumed chain appends a second record of the pilot to the time file; the table script takes the largest of them
    rc3, out3, _ = _expand(tree, py, "run_kdd_start_val2.sh", tmp_path, "again")
    assert rc3 == 0 and "CHAIN DONE" in out3 and "note: logs/kdd_dev_pilot_sp5_shrink.time already holds" in out3
    rec = K.parse_gnu_time((tree / "logs" / "kdd_dev_pilot_sp5_shrink.time").read_text())
    assert len(rec) == 2 and K.pilot_peak_rss(rec, "_r5000_pilot_sp5_shrink", "kdd_dev") == (max(r["max_rss_kb"] for r in rec), 2)


@pytest.mark.skipif(not _TOOLS, reason="bash, coreutils, ionice or GNU time missing")
def test_second_chain_stops_at_the_first_failing_step(tmp_path):
    tree, py = _chain_tree(tmp_path, fail_on="_r5000_pilot_sp5_shrink")
    rc, out, trace = _expand(tree, py, "run_kdd_start_val2.sh", tmp_path)
    assert rc != 0 and "END rc=3 (timed)" in out and "step failed (rc=3): chain stopped" in out
    assert "scripts/score.py" not in out and "CHAIN DONE" not in out and not any("scripts/score.py" in ln for ln in trace)
    assert not list((tmp_path / "tmp").iterdir())                                 # the pilot list is removed on the way out


@pytest.mark.skipif(not _TOOLS, reason="bash, coreutils, ionice or GNU time missing")
@pytest.mark.parametrize("touch_on, next_step, n_started", [("--stem-suffix _vec", "--stem-suffix _r5000_pilot_sp5_shrink", 1),
                                                            ("--stem-suffix _r5000_pilot_sp5_shrink", "scripts/score.py", 2),
                                                            ("scripts/score.py", "scripts/kdd_start_tables.py", 3),
                                                            ("scripts/kdd_start_tables.py", "scripts/kdd_pf_advance_val.py", 4)])
def test_second_chain_stops_when_a_hashed_file_changes(tmp_path, touch_on, next_step, n_started):
    """A hashed file that changes during a step stops the chain before the next step starts: the hash check precedes
    every step."""
    tree, py = _chain_tree(tmp_path, touch_on=touch_on)
    rc, out, trace = _expand(tree, py, "run_kdd_start_val2.sh", tmp_path)
    assert rc != 0 and "changed since the chain started: chain stopped" in out and "tests/conftest.py: FAILED" in out
    runs = [ln for ln in trace if ln.startswith("RUN ")]
    assert any(touch_on in ln for ln in runs) and not any(next_step in ln for ln in runs) and "CHAIN DONE" not in out
    assert len(re.findall(r"^\d{4}-\d\d-\d\d \d\d:\d\d:\d\d START ", out, re.M)) == n_started      # the next step never printed its START line
