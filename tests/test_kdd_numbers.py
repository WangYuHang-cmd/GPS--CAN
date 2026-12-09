"""Tests of the KDD number scripts (added 2026-12-07): the macro groups added to scripts/kdd_macros.py, the appendix part
of scripts/kdd_check_numbers.py, the seed mean of scripts/kdd_group_tables.py, the counts of scripts/kdd_platform_counts.py
and the accuracy statistics of scripts/kdd_gnss_reference.py. The tests read the project's CSV tables and paper files
and write nothing."""
import os
import re
import sys

import numpy as np
import pandas as pd
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))

import kdd_check_numbers as C  # noqa: E402
import kdd_gnss_reference as G  # noqa: E402
import kdd_group_tables as GT  # noqa: E402
import kdd_macros as M  # noqa: E402
import kdd_platform_counts as P  # noqa: E402


def as_number(v):
    """A printed macro value as a float ($-$ is a minus, {,} a thousands separator)."""
    return float(v.replace("$-$", "-").replace("{,}", ""))


# ---------------------------------------------------------------- kdd_group_tables.seed_mean
def test_seed_mean_keeps_equal_counts_and_averages_the_rest():
    per_seed = [dict(weighting="w", n_windows=10, n_fail=0, route_share=0.5, route_lo=0.4),
                dict(weighting="w", n_windows=10, n_fail=2, route_share=0.7, route_lo=0.6)]
    out = GT.seed_mean(per_seed)
    assert out["weighting"] == "w"
    assert out["n_windows"] == 10 and isinstance(out["n_windows"], int)        # the same whole number for every seed
    assert out["n_fail"] == pytest.approx(1.0)                                  # differs across seeds: mean
    assert out["route_share"] == pytest.approx(0.6) and out["route_lo"] == pytest.approx(0.5)


# ---------------------------------------------------------------- kdd_platform_counts.counts
def test_platform_counts_merge_renamed_names():
    old, new = next(iter(GT.PLATFORM_RENAMES.items()))                     # an older name and its current name
    other = next(k for k in GT.PLATFORM_RENAMES if k.split("_")[0] != old.split("_")[0])
    drives = pd.DataFrame(dict(platform=[old, new, new, other, None]))
    c = P.counts(drives)
    assert c["n_platforms_as_logged"] == 3
    assert c["n_platforms_renames_merged"] == 2                             # old and new are one platform
    assert c["n_names_merged_away"] == 1
    assert c["n_names_renamed"] == 2                                        # old and other are both renamed
    assert c["n_brands"] == len({old.split("_")[0], other.split("_")[0]})


# ---------------------------------------------------------------- kdd_gnss_reference
def test_accuracy_stats_count_missing_and_zero_values():
    s = G.accuracy_stats([0.0, 0.0, np.nan, 1.0, 2.0, 3.0])
    assert (s["n_fixes"], s["n_valid"], s["n_missing"], s["n_zero"]) == (6, 3, 1, 2)
    assert s["median"] == pytest.approx(2.0) and s["share_valid"] == pytest.approx(0.5)
    empty = G.accuracy_stats([0.0, 0.0])
    assert empty["n_valid"] == 0 and np.isnan(empty["median"])


def test_receiver_of_a_source():
    assert G.receiver("qcomdiag") == "modem"
    assert G.receiver("ublox") == "ublox" and G.receiver("android;ublox") == "ublox"
    assert G.receiver("android") == "other"


# ---------------------------------------------------------------- kdd_macros: groups added on 2026-12-07
@pytest.fixture(scope="module")
def macros():
    groups = M.collect()
    return groups, {m.name: m for _, _, ms in groups for m in ms}


def test_new_groups_follow_the_old_ones(macros):
    groups, _ = macros
    prefixes = [p for _, p, _, _ in M.GROUPS]
    assert prefixes[:4] == ["Ds", "Grp", "Pos", "Mb"]                       # the earlier groups keep their place
    assert len(groups) == len(M.GROUPS) > 4


def test_every_other_row_of_table_two_has_drive_equal_and_first_window_shares(macros):
    import kdd_tables_tex as K
    _, by_name = macros
    keys = [k for _, k, _, _ in K.BOARD if k not in M.POS_METHOD]
    assert "ep" in keys and len(keys) == len(K.BOARD) - len(M.POS_METHOD)
    for key in keys:
        for sub in ("DriveEq", "First"):
            for g in ("Test", "FewShot"):
                base = f"Pos{M.camel(key)}{sub}{g}Route"
                v, lo, hi = (as_number(by_name[base + s].value) for s in ("", "Lo", "Hi"))
                assert 0 <= lo <= v <= hi <= 100, base


def test_selection_pair_and_position_pairs_lie_in_their_intervals(macros):
    _, by_name = macros
    for g in ("Test", "FewShot"):
        v, lo, hi = (as_number(by_name[f"SelVsBeam{g}Route{s}"].value) for s in ("Diff", "Lo", "Hi"))
        assert lo <= v <= hi
        assert by_name[f"SelVsBeam{g}N"].alias == f"AgentCohort{g}N"
    for m in ("Beam", "Pf"):
        for comp in ("FirstMinusMiddle", "LastMinusMiddle", "FirstMinusLast"):
            for g in ("Test", "FewShot"):
                v, lo, hi = (as_number(by_name[f"PosPair{m}{comp}{g}Route{s}"].value) for s in ("Diff", "Lo", "Hi"))
                assert lo <= v <= hi


def test_gnss_and_platform_macros(macros):
    _, by_name = macros
    for name in ("GnssDelayModem", "GnssDelayUblox", "GnssDelayMixedSource"):
        assert 0 < as_number(by_name[name].value) < 2                      # the estimation grid spans 2 s either way
    assert as_number(by_name["GnssAccModemFixesWithValue"].value) == 0
    assert as_number(by_name["GnssAccUbloxMedian"].value) <= as_number(by_name["GnssAccUbloxQNinety"].value)
    for pop in ("Release", "Bench"):
        merged, logged = by_name[f"Ds{pop}PlatformsMerged"].value, by_name[f"Ds{pop}Platforms"].value
        assert 0 < as_number(merged) < as_number(logged)


def test_middle_share_is_the_ratio_of_the_counts(macros):
    _, by_name = macros
    t = pd.read_csv(os.path.join(M.TABLES, "window_position.csv"))
    d = t[(t.key == "beam") & (t.group == "test") & (t.weighting == M.W_WINDOW)]
    mid = float(d[(d.subset == M.S_ENDS) & (d.level == "middle")].n_windows.iloc[0])
    allw = float(d[d.subset == "all windows"].n_windows.iloc[0])
    assert by_name["PosBeamMiddleTestShareOfAll"].value == f"{100 * mid / allw:.0f}"


# ---------------------------------------------------------------- kdd_check_numbers: appendix
def test_literal_listing_covers_the_appendix():
    total, lines = C.literal_numbers(False)
    assert {"sections", "tables", "appendix", os.path.join("appendix", "tables")} <= set(total)
    assert any("appendix/tables/" in x and "(generated; checked in (a))" in x for x in lines)


def test_appendix_tables_check_finds_a_changed_number(monkeypatch):
    fresh = C.supplement_tables()
    rep = C.Report()
    C.check_appendix_tables(rep)
    assert rep.failures == []                                               # the files hold the generator's numbers
    name = "main_w05.tex"
    text = fresh[name]
    m = re.search(r"\d", text.split("\\midrule", 1)[1])
    i = len(text.split("\\midrule", 1)[0]) + len("\\midrule") + m.start()
    changed = dict(fresh)
    changed[name] = text[:i] + str((int(text[i]) + 1) % 10) + text[i + 1:]  # one digit of the first data row
    monkeypatch.setattr(C, "supplement_tables", lambda: changed)
    rep = C.Report()
    C.check_appendix_tables(rep)
    assert len(rep.failures) == 1 and name in rep.failures[0]


# ---------------------------------------------------------------- kdd_macros: groups added on 2026-12-07, second round
def planted_read_csv(name, change):
    """pd.read_csv that applies change(frame) to the CSV file `name` only."""
    real = pd.read_csv

    def read(path, *a, **k):
        t = real(path, *a, **k)
        return change(t) if os.path.basename(str(path)) == name else t
    return read


def test_requested_pair_generator_accepts_role_requested_only(monkeypatch):
    assert len(M.position_pair_requested_macros()) == 2 * 2 * 4               # beam and filter, two groups, four statistics

    def relabel(t):
        t.loc[t.comparison == M.POS_PAIR_REQUESTED[1], "role"] = "exploratory"
        return t
    monkeypatch.setattr(M.pd, "read_csv", planted_read_csv("window_position_pairs.csv", relabel))
    with pytest.raises(AssertionError):
        M.position_pair_requested_macros()


@pytest.mark.parametrize("key,group,col,value", [
    ("beam", "few_shot_heldout", "route_diff_drive_equal_hi", 0.001),        # E.1: an interval just below zero
    ("beam", "test", "route_diff_drive_equal_hi", -0.001),                   # E.1: an interval that includes zero
    ("pf", "test", "route_diff_drive_equal_hi", 0.001),                      # E.1: intervals below zero in both groups
    ("pf", "few_shot_heldout", "ade_diff_lo", 0.001),                        # E.1: every ADE interval includes zero
])
def test_requested_pair_generator_stops_when_the_words_of_e1_fail(monkeypatch, key, group, col, value):
    assert len(M.position_pair_requested_macros()) == 16

    def plant(t):
        t.loc[(t.comparison == M.POS_PAIR_REQUESTED[1]) & (t.key == key) & (t.group == group), col] = value
        return t
    monkeypatch.setattr(M.pd, "read_csv", planted_read_csv("window_position_pairs.csv", plant))
    with pytest.raises(AssertionError, match="Appendix E.1"):
        M.position_pair_requested_macros()


@pytest.mark.parametrize("key,col,value", [
    ("r1000_sp10_shrink minus r1000_sp10", "route_ok", 0.02),                # rule 2 would not be met at 1 km
    ("r1000_sp10 minus r1000_sp5", "route_ok", 0.005),                       # rule 1 would choose 10 m
    ("r1000_sp20 minus r1000_sp10", "route_ok_hi", 0.002),                   # the interval of the first step of rule 1 would not reach zero
    ("r1000_sp10_shrink minus r1000_sp10", "route_ok_lo", 0.001),            # an interval of rule 2 would exclude zero (1 km)
    ("r5000_pilot_shrink minus r5000_pilot", "route_ok_hi", -0.001),         # an interval of rule 2 would exclude zero (5 km)
    ("exact_vec minus exact_per_edge", "route_ok_lo", -0.001),               # the interval of rule 3 would include zero
    ("exact_vec_s1 minus exact_per_edge_s1", "route_ok", -0.001),            # the D1 check would not be confirmed
    ("exact_per_edge_s1 minus exact_per_edge", "route_ok_lo", 0.001),        # a seed-to-seed interval would exclude zero
    ("r5000_pilot_sp5_shrink", "n_capped", 1.0),                             # a pilot window would be capped
])
def test_start_prior_macros_stop_when_the_words_of_the_text_fail(monkeypatch, key, col, value):
    assert len(M.start_prior_val_macros()) > 0

    def plant(t):
        t.loc[t.key == key, col] = value
        return t
    monkeypatch.setattr(M.pd, "read_csv", planted_read_csv("start_prior_val_selection.csv", plant))
    with pytest.raises(AssertionError):
        M.start_prior_val_macros()


def test_frozen_macros_stop_on_a_spacing_that_rule_one_does_not_give(monkeypatch, tmp_path):
    import json
    assert [m.name for m in M.start_prior_frozen_macros()] == ["SpFrozenSpacing", "SpFrozenNMax", "SpFrozenPilotPeakGB"]
    fr = json.load(open(M.SP_FROZEN))
    for change in (dict(spacing_m=10), dict(shrink=0), dict(d1_check="not confirmed"), dict(pilot_peak_rss_kb=fr["pilot_peak_rss_kb"] + 1)):
        p = tmp_path / "frozen.json"
        p.write_text(json.dumps(dict(fr, **change)))
        monkeypatch.setattr(M, "SP_FROZEN", str(p))
        with pytest.raises(AssertionError):
            M.start_prior_frozen_macros()


def test_pf_advance_macros_stop_when_the_route_interval_excludes_zero(monkeypatch):
    names = [m.name for m in M.pf_advance_macros()]
    assert len(names) == len(set(names)) == 20 and "PfAdvAdeDiff" in names

    def plant(t):
        t.loc[t.key == "online_hp_vec minus online_hp_per_edge", "route_recovered_lo"] = 0.001
        return t
    monkeypatch.setattr(M.pd, "read_csv", planted_read_csv("pf_advance_val.csv", plant))
    with pytest.raises(AssertionError):
        M.pf_advance_macros()


def test_signed2_format():
    assert M.signed2(-0.1507) == "$-$0.15" and M.signed2(0.0624) == "0.06"
    assert M.signed2(-0.004) == "0.00" and M.signed2(0.0) == "0.00"           # no sign on a value that rounds to zero


def test_new_groups_only_append_to_the_macro_file(macros):
    """The groups of the second round come after the earlier ones, so the earlier lines of macros_kdd.tex do not move.
    (Since 2026-12-08 the groups of the E1 results follow them: tests/test_kdd_start_results.py checks their place.)"""
    prefixes = [p for _, p, _, _ in M.GROUPS]
    assert prefixes[10:14] == ["PosPair", "SpVal", "SpFrozen", "PfAdv"]
    assert prefixes[:10] == ["Ds", "Grp", "Pos", "Mb", "Pos", "PosBeamMiddle", "PosPair", "SelVsBeam", "Gnss", "Ds"]


# ---------------------------------------------------------------- kdd_check_numbers: licence cells of Table 1
def test_licence_check_of_the_dataset_rows(monkeypatch, tmp_path):
    text = open(os.path.join(C.GEN, "datasets_rows.tex")).read()
    rep = C.Report()
    C.check_datasets(rep, False)
    assert rep.failures == []
    bad = (text.replace(r"GPS & yes (licence \kddns) \\ % io_vnbd", r"GPS & yes \\ % io_vnbd", 1)        # licence file missing, cell says nothing
               .replace(r"& yes (MIT) \\ % comma2k19", r"& yes (licence \kddns) \\ % comma2k19", 1))   # MIT licence printed as not stated
    assert bad != text and bad.count(r"licence \kddns") == 2
    (tmp_path / "datasets_rows.tex").write_text(bad)
    monkeypatch.setattr(C, "GEN", str(tmp_path))
    rep = C.Report()
    C.check_datasets(rep, False)
    assert len(rep.failures) == 2 and all("licence" in f for f in rep.failures)
