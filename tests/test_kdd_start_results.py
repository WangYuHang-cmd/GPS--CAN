"""Tests of the write-up of the start-prior experiment E1 (added 2026-12-08): the macro groups that scripts/kdd_macros.py
reads from the registered result tables (SpRes), the pooled weighting of the position comparison fixed in advance and the
largest number of validation windows of one driver; the two E1 row files of scripts/kdd_tables_tex.py with their check in
scripts/kdd_check_numbers.py; and the two E1 figure functions of scripts/kdd_figures.py.

Part 1 looks every new macro up again in its source table, with a mapping written out here and not taken from the
generator, so a generator that reads the wrong row, column, group or advance fails. Part 2 plants values that would break
a sentence of the paper and requires the generator to stop. Part 3 plants errors in the generated rows. Part 4 feeds
faulty tables to the figure functions and draws both figures. The tests read the project's tables (aggregates only) and
write only below tmp_path."""
import os
import re
import sys

import numpy as np
import pandas as pd
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
TABLES = os.path.join(ROOT, "reports", "kdd", "tables")
PAPER = os.path.join(ROOT, "paper_kdd")
W05, W15 = os.path.join(TABLES, "start_prior_w05.csv"), os.path.join(TABLES, "start_prior_w15.csv")
LOCK, STRATA = os.path.join(TABLES, "start_prior_lock_curve.csv"), os.path.join(TABLES, "start_prior_strata.csv")
FOLDS = {"Test": "test", "FewShot": "few_shot_heldout", "Both": "both"}
RADII = {"TwoFiftyM": 250, "OneKm": 1000, "TwoHalfKm": 2500, "FiveKm": 5000}          # the registered radii in m
SHARES = {"Route": "route_ok", "Start": "start_within_100"}                             # the two shares of primary outcome 1
BOUNDS = (("", ""), ("Lo", "_lo"), ("Hi", "_hi"))
N_NEW_MACROS = 305                                                                      # the macros added on 2026-12-08


# ---------------------------------------------------------------- formats of the paper, written out again
def pct1(v):
    """A share in per cent with one decimal."""
    return f"{100 * float(v):.1f}"


def points(v):
    """A difference of two shares in percentage points: one decimal, a typographic minus, no sign on zero."""
    s = f"{100 * float(v):.1f}"
    if s.startswith("-"):
        return s[1:] if float(s) == 0 else "$-$" + s[1:]
    return s


def whole(v):
    return f"{int(round(float(v))):,}".replace(",", "{,}")


def one(t, **where):
    """The single row of t with the given column values."""
    d = t
    for k, v in where.items():
        d = d[d[k] == v]
    assert len(d) == 1, (where, len(d))
    return d.iloc[0]


@pytest.fixture(scope="module")
def macros():
    """{name: printed value} of both macro files, aliases resolved."""
    pat = re.compile(r"^\\newcommand\{\\([A-Za-z]+)\}\{(.*?)\}\s*(?:%.*)?$")
    out = {}
    for f in ("macros_numbers.tex", "macros_kdd.tex"):
        for line in open(os.path.join(PAPER, f)):
            m = pat.match(line.strip())
            if m:
                out[m.group(1)] = m.group(2)
    for _ in range(3):                                                          # aliases are at most one level deep
        out = {k: (out[v[1:]] if v.startswith("\\") and v[1:] in out else v) for k, v in out.items()}
    return out


# ---------------------------------------------------------------- part 1: every new macro is its cell of the registered tables
def expected_five():
    """Macros of the five-minute cohort. Exact is the exact start decoded with the vectorised advance (rows *_vec0),
    ExactPerEdge the exact start of benchmark v1.1 (the radius 0 row of the decoder itself). Differences against Exact are
    the columns dvec_*, differences against ExactPerEdge the columns d_*."""
    t = pd.read_csv(W05)
    e = {}
    for g, fold in FOLDS.items():
        first = t[t.fold == fold].iloc[0]
        e[f"SpResFive{g}N"], e[f"SpResFive{g}Drivers"] = whole(first.n), whole(first.n_drivers)
        ex = one(t, fold=fold, decoder="pf_lineage_vec0", radius_m=0)
        assert ex.advance == "vectorised"
        for stat, col in SHARES.items():
            e[f"SpResFiveLin{g}Exact{stat}"] = pct1(ex[col])
        for tag, radius in RADII.items():
            r = one(t, fold=fold, decoder="pf_lineage", radius_m=radius)
            assert r.advance == "vectorised" and int(r.dvec_route_ok_n) == int(r.n)
            for stat, col in SHARES.items():
                e[f"SpResFiveLin{g}{tag}{stat}"] = pct1(r[col])
                for s, suf in BOUNDS:
                    e[f"SpResFiveLin{g}{tag}{stat}Diff{s}"] = points(r[f"dvec_{col}{suf}"])

    def b(decoder, radius):
        return one(t, fold="both", decoder=decoder, radius_m=radius)
    ex, pe = b("pf_lineage_vec0", 0), b("pf_lineage", 0)
    assert pe.advance == "per_edge"
    for stat, col in SHARES.items():
        e[f"SpResFiveLinBothExactPerEdge{stat}"] = pct1(pe[col])
    for tag, r in [("Exact", ex)] + [(tag, b("pf_lineage", radius)) for tag, radius in RADII.items()]:
        for stat, col in SHARES.items():
            e[f"SpResFiveLinBoth{tag}{stat}Lo"], e[f"SpResFiveLinBoth{tag}{stat}Hi"] = pct1(r[col + "_lo"]), pct1(r[col + "_hi"])
            if tag != "Exact":
                for s, suf in BOUNDS:
                    e[f"SpResFiveLinBoth{tag}{stat}DiffPerEdge{s}"] = points(r[f"d_{col}{suf}"])
        e[f"SpResFiveLinBoth{tag}EndHundred"], e[f"SpResFiveLinBoth{tag}EndFiveHundred"] = pct1(r.end_within_100), pct1(r.end_within_500)
    for s, suf in BOUNDS:                                                       # the d_ columns of a *_vec0 row: vectorised minus per-edge
        e[f"SpResFiveLinBothExactVecMinusPerEdgeRouteDiff{s}"] = points(ex[f"d_route_ok{suf}"])
    # secondary rows
    e["SpResFiveOnlBothExactRoute"], e["SpResFiveOnlBothExactPerEdgeRoute"] = pct1(b("pf_online_vec0", 0).route_ok), pct1(b("pf_online", 0).route_ok)
    for tag, radius in RADII.items():
        r = b("pf_online", radius)
        e[f"SpResFiveOnlBoth{tag}Route"], e[f"SpResFiveOnlBoth{tag}Start"] = pct1(r.route_ok), pct1(r.start_within_100)
        for s, suf in BOUNDS:
            e[f"SpResFiveOnlBoth{tag}RouteDiff{s}"] = points(r[f"dvec_route_ok{suf}"])
    e["SpResFiveSpdBothExactRoute"] = pct1(b("pf_speed_lineage_vec0", 0).route_ok)
    e["SpResFiveSpdBothExactPerEdgeRoute"] = pct1(b("pf_speed_lineage", 0).route_ok)
    for tag in ("TwoFiftyM", "OneKm"):                                          # the speed-only filter ran up to 1 km
        r = b("pf_speed_lineage", RADII[tag])
        e[f"SpResFiveSpdBoth{tag}Route"] = pct1(r.route_ok)
        for s, suf in BOUNDS:
            e[f"SpResFiveSpdBoth{tag}RouteDiff{s}"] = points(r[f"dvec_route_ok{suf}"])
    assert set(t[t.decoder == "pf_speed_lineage"].radius_m) == {0, 250, 1000} and set(t[t.decoder == "beam"].radius_m) == {0, 250}
    r = b("beam", 250)
    e["SpResFiveBeamBothExactRoute"] = pct1(b("beam", 0).route_ok)
    e["SpResFiveBeamBothTwoFiftyMRoute"], e["SpResFiveBeamBothTwoFiftyMStart"] = pct1(r.route_ok), pct1(r.start_within_100)
    for s, suf in BOUNDS:                                                       # the beam has one exact start: the d_ columns
        e[f"SpResFiveBeamBothTwoFiftyMRouteDiff{s}"] = points(r[f"d_route_ok{suf}"])
    # counts
    e["SpResFiveNoOutputTwoFiftyM"] = whole(b("pf_lineage", 250).n_no_output)
    e["SpResFiveCappedFiveKm"], e["SpResFiveAbsentTilesFiveKm"] = whole(b("pf_lineage", 5000).n_capped), whole(b("pf_lineage", 5000).n_absent_tiles)
    # sensitivity analysis A10
    e["SpResFiveLinOnMapN"], e["SpResFiveLinOffMapN"] = whole(ex.start_on_map_n), whole(ex.n - ex.start_on_map_n)
    e["SpResFiveLinOnMapExactRoute"] = pct1(ex.start_on_map_route_ok)
    for tag in ("OneKm", "FiveKm"):
        r = b("pf_lineage", RADII[tag])
        e[f"SpResFiveLinOnMap{tag}Route"] = pct1(r.start_on_map_route_ok)
        for s, suf in BOUNDS:
            e[f"SpResFiveLinOnMap{tag}RouteDiff{s}"] = points(r[f"start_on_map_dvec_route_ok{suf}"])
    return e


def expected_fifteen():
    t = pd.read_csv(W15)
    e = {}
    for g, fold in FOLDS.items():
        first = t[t.fold == fold].iloc[0]
        e[f"SpResFifteen{g}N"], e[f"SpResFifteen{g}Drivers"] = whole(first.n), whole(first.n_drivers)

    def b(decoder, radius):
        return one(t, fold="both", decoder=decoder, radius_m=radius)
    rows = [("Exact", b("pf_online_vec0", 0)), ("ExactPerEdge", b("pf_online", 0))] + [(tag, b("pf_online", radius)) for tag, radius in RADII.items()]
    for tag, r in rows:
        e[f"SpResFifteenOnlBoth{tag}Locked"], e[f"SpResFifteenOnlBoth{tag}Route"] = pct1(r.locked100), pct1(r.route_ok)
        e[f"SpResFifteenOnlBoth{tag}Acquired"] = pct1(r.acquired100)
        if np.isfinite(float(r.acq100_s_median)):
            e[f"SpResFifteenOnlBoth{tag}AcqSeconds"] = whole(r.acq100_s_median)
        if tag == "Exact":
            e["SpResFifteenOnlBothExactLockedLo"], e["SpResFifteenOnlBothExactLockedHi"] = pct1(r.locked100_lo), pct1(r.locked100_hi)
        if tag in RADII:
            for s, suf in BOUNDS:
                e[f"SpResFifteenOnlBoth{tag}LockedDiff{s}"] = points(r[f"dvec_locked100{suf}"])
    discs = [r for tag, r in rows if tag in RADII]
    for name, col in (("Locked", "locked100"), ("LockedFifty", "locked50"), ("LockedNoGap", "locked100_nogap")):
        e[f"SpResFifteenOnlBothDisc{name}Min"], e[f"SpResFifteenOnlBothDisc{name}Max"] = pct1(min(r[col] for r in discs)), pct1(max(r[col] for r in discs))
    ex = rows[0][1]
    e["SpResFifteenOnlBothExactLockedFifty"], e["SpResFifteenOnlBothExactLockedNoGap"] = pct1(ex.locked50), pct1(ex.locked100_nogap)
    e["SpResFifteenBothNoGapN"] = whole(ex.n_nogap)
    lin_ex = b("pf_lineage_vec0", 0)
    e["SpResFifteenLinBothExactRoute"], e["SpResFifteenLinBothExactLocked"] = pct1(lin_ex.route_ok), pct1(lin_ex.locked100)
    lin = {tag: b("pf_lineage", radius) for tag, radius in RADII.items()}
    for tag, r in lin.items():
        e[f"SpResFifteenLinBoth{tag}Route"] = pct1(r.route_ok)
    e["SpResFifteenLinBothDiscLockedMin"] = pct1(min(r.locked100 for r in lin.values()))
    e["SpResFifteenLinBothDiscLockedMax"] = pct1(max(r.locked100 for r in lin.values()))
    e["SpResFifteenNoOutputTwoFiftyM"], e["SpResFifteenCappedFiveKm"] = whole(b("pf_online", 250).n_no_output), whole(b("pf_online", 5000).n_capped)
    return e


def expected_lock():
    lc = pd.read_csv(LOCK)
    c = lc[(lc.win == "w15") & (lc.fold == "both") & (lc.t_s == 60)]
    discs = [float(one(c, decoder="pf_online", radius_m=radius).share_lock100) for radius in RADII.values()]
    return {"SpResFifteenOnlBothExactLockedOneMin": pct1(one(c, decoder="pf_online_vec0", radius_m=0).share_lock100),
            "SpResFifteenOnlBothExactPerEdgeLockedOneMin": pct1(one(c, decoder="pf_online", radius_m=0).share_lock100),
            "SpResFifteenOnlBothDiscLockedOneMinMin": pct1(min(discs)), "SpResFifteenOnlBothDiscLockedOneMinMax": pct1(max(discs))}


def expected_strata():
    s = pd.read_csv(STRATA)
    s = s[(s.win == "w05") & (s.fold == "both") & (s.decoder == "pf_lineage")]
    e = {}
    for tag, level in (("TurnsLow", "0 to 1"), ("TurnsHigh", "4 or more")):
        e[f"SpResFiveLinStrata{tag}N"] = whole(one(s, stratum="turn count", level=level, radius_m=1000).n)
        for rtag in ("OneKm", "FiveKm"):
            e[f"SpResFiveLinStrata{tag}{rtag}Route"] = pct1(one(s, stratum="turn count", level=level, radius_m=RADII[rtag]).route_ok)
    for tag, level in (("RoadLow", "tertile 1 (low)"), ("RoadHigh", "tertile 3 (high)")):
        e[f"SpResFiveLinStrata{tag}FiveKmRoute"] = pct1(one(s, stratum="directed road km in the disc", level=level, radius_m=5000).route_ok)
    return e


def expected_pooled_pairs():
    t = pd.read_csv(os.path.join(TABLES, "window_position_pairs.csv"))
    t = t[(t.block == "paired") & (t.comparison == "first minus later windows, same drives")]
    e = {}
    for mtag, key in (("Beam", "beam"), ("Pf", "pf")):
        for g, group in (("Test", "test"), ("FewShot", "few_shot_heldout")):
            r = one(t, key=key, group=group)
            assert r.role == "requested"
            for s, suf in (("PooledDiff", ""), ("PooledLo", "_lo"), ("PooledHi", "_hi")):
                e[f"PosPair{mtag}FirstMinusLater{g}{s}"] = points(r[f"route_diff_pooled{suf}"])
    return e


def expected_val_driver():
    m = pd.read_csv(os.path.join(ROOT, "manifests", "icde_agent_val.csv"), usecols=["driver"])
    return {"SpValLargestDriverN": whole(m.driver.value_counts().max())}


def test_every_macro_of_the_e1_results_is_its_cell_of_the_registered_tables(macros):
    exp = {}
    for part in (expected_five(), expected_fifteen(), expected_lock(), expected_strata(), expected_pooled_pairs(), expected_val_driver()):
        assert not set(part) & set(exp)
        exp.update(part)
    new = {k for k in macros if k.startswith("SpRes") or re.fullmatch(r"PosPair(Beam|Pf)FirstMinusLater(Test|FewShot)Pooled(Diff|Lo|Hi)", k)
           or k == "SpValLargestDriverN"}
    assert new == set(exp) and len(exp) == N_NEW_MACROS                         # no macro without a look-up, no look-up without a macro
    wrong = {k: (macros[k], v) for k, v in exp.items() if macros[k] != v}
    assert not wrong, wrong


def test_the_headline_values_of_the_body_are_the_pooled_rows_with_the_vectorised_exact_start(macros):
    """The body quotes the pooled lineage shares and, as the exact start, the row decoded with the vectorised advance
    (the comparator of the registered primary comparisons), not the exact start of benchmark v1.1."""
    t = pd.read_csv(W05)
    vec, pe = one(t, fold="both", decoder="pf_lineage_vec0", radius_m=0), one(t, fold="both", decoder="pf_lineage", radius_m=0)
    assert macros["SpResFiveLinBothExactRoute"] == pct1(vec.route_ok) != pct1(pe.route_ok) == macros["SpResFiveLinBothExactPerEdgeRoute"]
    five = one(t, fold="both", decoder="pf_lineage", radius_m=5000)
    assert macros["SpResFiveLinBothFiveKmRoute"] == pct1(five.route_ok)
    diff = float(macros["SpResFiveLinBothFiveKmRouteDiff"].replace("$-$", "-"))
    assert diff == pytest.approx(100 * (five.route_ok - vec.route_ok), abs=0.051)                 # paired on every window: the difference of the shares
    assert macros["SpResFiveBothN"] == "659" and macros["SpResFifteenBothN"] == "426"             # the registered cohort sizes (section 10)


# ---------------------------------------------------------------- part 2: the generator stops when a sentence would no longer hold
import kdd_macros as M  # noqa: E402


def planted_read_csv(name, change):
    """pd.read_csv that applies change(frame) to the CSV file `name` only."""
    real = pd.read_csv

    def read(path, *a, **k):
        t = real(path, *a, **k)
        return change(t) if os.path.basename(str(path)) == name else t
    return read


def plant(monkeypatch, name, where, col, value):
    def change(t):
        mask = pd.Series(True, index=t.index)
        for k, v in where.items():
            mask &= t[k] == v
        assert mask.any(), (name, where)
        if pd.api.types.is_integer_dtype(t[col]) and isinstance(value, float):
            t[col] = t[col].astype(float)
        t.loc[mask, col] = value
        return t
    monkeypatch.setattr(M.pd, "read_csv", planted_read_csv(name, change))


LIN, ONL = "pf_lineage", "pf_online"


@pytest.mark.parametrize("where,col,value,words", [
    (dict(fold="both", decoder=LIN, radius_m=250), "dvec_route_ok_hi", 0.001, "every primary interval"),              # one of the eight primary intervals
    (dict(fold="test", decoder=LIN, radius_m=5000), "dvec_start_within_100_hi", 0.001, "every primary interval"),     # "and in each group"
    (dict(fold="both", decoder=LIN, radius_m=5000), "route_ok", 0.45, "falls at every step of the radius"),
    (dict(fold="both", decoder=LIN, radius_m=1000), "start_within_100", 0.60, "close from 1 km on"),                  # Description of Figure 4(a)
    (dict(fold="both", decoder=LIN, radius_m=1000), "dvec_route_ok_n", 600, "not paired on every window"),
    (dict(fold="both", decoder="pf_lineage_vec0", radius_m=0), "d_route_ok_lo", 0.001, "two exact-start rows"),
    (dict(fold="both", decoder=ONL, radius_m=1000), "dvec_route_ok_hi", 0.001, "every interval of the online read-out"),
    (dict(fold="both", decoder=ONL, radius_m=1000), "start_within_100", 0.5, "250 m as the largest start share"),
    (dict(fold="both", decoder="pf_speed_lineage", radius_m=250), "dvec_route_ok_hi", 0.001, "speed-only filter"),
    (dict(fold="both", decoder="beam", radius_m=250), "d_route_ok_hi", -0.001, "beam's interval at 250 m includes zero"),
    (dict(decoder=LIN, radius_m=1000), "n_no_output", 1, "windows without output"),                                    # only at 250 m
    (dict(fold="both", decoder="pf_speed_lineage", radius_m=250), "n_no_output", 3, "differ between the rows"),        # the same number in every row
    (dict(decoder=LIN, radius_m=2500), "n_capped", 1, "capped windows"),                                               # only at 5 km
    (dict(decoder="beam", radius_m=250), "n_absent_tiles", 1, "windows with absent tiles"),
    (dict(fold="both", decoder=LIN, radius_m=1000), "complete", False, "a row is incomplete"),
    (dict(fold="test", decoder=ONL, radius_m=250), "n_not_attempted", 1, "not attempted"),
    (dict(fold="both", decoder=LIN, radius_m=5000), "start_on_map_dvec_route_ok_hi", 0.001, "every A10 interval"),
])
def test_five_minute_macros_stop_when_the_words_of_the_text_fail(monkeypatch, where, col, value, words):
    assert len(M.start_prior_five_macros()) > 0
    plant(monkeypatch, "start_prior_w05.csv", where, col, value)
    with pytest.raises(AssertionError, match=words):
        M.start_prior_five_macros()


@pytest.mark.parametrize("where,col,value,words", [
    (dict(fold="both", decoder="beam", radius_m=250), "locked100", 0.6, "fewer than half of the windows end locked"),
    (dict(fold="both", decoder=ONL, radius_m=2500), "acq100_s_median", 400.0, "median acquisition time is infinite"),
    (dict(fold="both", decoder=ONL, radius_m=1000), "acq100_s_median", float("inf"), "median acquisition time is finite"),
    (dict(fold="both", decoder=ONL, radius_m=1000), "dvec_locked100_hi", -0.001, "interval at the end of the window includes zero"),
    (dict(fold="both", decoder=ONL, radius_m=250), "dvec_route_ok_hi", 0.001, "every route interval of the online read-out"),
    (dict(fold="both", decoder=LIN, radius_m=5000), "dvec_locked100_lo", 0.001, "every locked interval of the lineage read-out"),
    (dict(fold="both", decoder=LIN, radius_m=2500), "dvec_route_ok_hi", 0.001, "every route interval of the lineage read-out"),
    (dict(fold="both", decoder=LIN, radius_m=250), "n_absent_tiles", 1, "no fifteen-minute window has an absent tile"),
    (dict(fold="test", decoder=ONL, radius_m=1000), "n_no_output", 1, "windows without output"),
])
def test_fifteen_minute_macros_stop_when_the_words_of_the_text_fail(monkeypatch, where, col, value, words):
    assert len(M.start_prior_fifteen_macros()) > 0
    plant(monkeypatch, "start_prior_w15.csv", where, col, value)
    with pytest.raises(AssertionError, match=words):
        M.start_prior_fifteen_macros()


@pytest.mark.parametrize("where,value,words", [
    (dict(decoder=ONL, radius_m=5000, t_s=300.0), 0.9, "rises above an exact-start curve"),
    (dict(decoder=ONL, radius_m=1000, t_s=900.0), 0.5, "is not locked100"),                       # the end of a curve is the locked share of the summary table
    (dict(decoder=ONL, radius_m=0, t_s=300.0), 0.01, "nearly coincide"),                          # Description of the lock-curve figure
    (dict(decoder=ONL, radius_m=250, t_s=120.0), 0.10, "no disc curve reaches half"),
    (dict(radius_m=0, t_s=120.0), 0.05, "reaches half of its final height within two minutes"),      # both exact-start curves
])
def test_lock_curve_macros_stop_when_the_words_of_the_text_fail(monkeypatch, where, value, words):
    assert [m.name for m in M.start_prior_lock_macros()] == list(expected_lock())
    plant(monkeypatch, "start_prior_lock_curve.csv", dict(win="w15", fold="both", **where), "share_lock100", value)
    with pytest.raises(AssertionError, match=words):
        M.start_prior_lock_macros()


@pytest.mark.parametrize("where,value,words", [
    (dict(stratum="turn count", level="4 or more", radius_m=2500), 0.5, "falls with the turn count"),
    (dict(stratum="road density (nodes per km2 around the start)", level="tertile 2", radius_m=250), 0.7, "middle third of road density"),
    (dict(stratum="directed road km in the disc", level="tertile 3 (high)", radius_m=5000), 0.5, "falls with the road length"),
])
def test_strata_macros_stop_when_the_words_of_the_text_fail(monkeypatch, where, value, words):
    assert [m.name for m in M.start_prior_strata_macros()] == list(expected_strata())
    plant(monkeypatch, "start_prior_strata.csv", dict(win="w05", fold="both", decoder=LIN, **where), "route_ok", value)
    with pytest.raises(AssertionError, match=words):
        M.start_prior_strata_macros()


def test_pooled_pair_macros_stop_when_an_interval_reaches_zero(monkeypatch):
    assert len(M.position_pair_pooled_macros()) == 2 * 2 * 3                    # beam and filter, two groups, three statistics
    plant(monkeypatch, "window_position_pairs.csv", dict(comparison="first minus later windows, same drives", key="beam", group="test"),
          "route_diff_pooled_hi", 0.001)
    with pytest.raises(AssertionError, match="Appendix E.1"):
        M.position_pair_pooled_macros()


def test_largest_driver_macro_stops_on_another_window_set(monkeypatch):
    (m,) = M.start_prior_val_driver_macros()
    assert m.name == "SpValLargestDriverN" and not re.search(r"[a-f0-9]{8}", m.source + m.meaning)      # a count, no identifier
    monkeypatch.setattr(M.pd, "read_csv", planted_read_csv("icde_agent_val.csv", lambda t: t.iloc[1:]))
    with pytest.raises(AssertionError, match="not the window set"):
        M.start_prior_val_driver_macros()


def test_the_groups_of_e1_come_after_every_earlier_group():
    """Only additions: the groups of 2026-12-08 follow the groups of 2026-12-07, so no earlier line of the macro file moves."""
    prefixes = [p for _, p, _, _ in M.GROUPS]
    assert prefixes[10:14] == ["PosPair", "SpVal", "SpFrozen", "PfAdv"]
    assert prefixes[14:] == ["SpRes", "SpRes", "SpRes", "SpRes", "PosPair", "SpVal"]
    text, k = M.build()
    names = re.findall(r"^\\newcommand\{\\([A-Za-z]+)\}", text, re.M)
    first_new = names.index("SpResFiveTestN")
    assert k == len(names) and len(names) - first_new == N_NEW_MACROS
    assert not any(n.startswith("SpRes") or n.endswith(("PooledDiff", "PooledLo", "PooledHi")) or n == "SpValLargestDriverN" for n in names[:first_new])


def test_only_the_registered_outcomes_are_called_primary_in_the_e1_text():
    """Section 12 of the registration names two primary outcomes. In the body paragraph, the appendix and the generated
    rows of E1, the word primary is always followed by outcome(s), comparisons or intervals of those two outcomes."""
    body = open(os.path.join(PAPER, "sections", "results.tex")).read()
    start = body.index(r"\paragraph{Start position}")
    texts = [body[start:body.index(r"\subsection{RQ3", start)], open(os.path.join(PAPER, "appendix", "start_prior.tex")).read()]
    texts += [open(os.path.join(PAPER, "tables", "gen", f)).read() for f in ("start_prior_w05_rows.tex", "start_prior_w15_rows.tex")]
    found = [m.group(0) for t in texts for m in re.finditer(r"[Pp]rimary\W+\w+(?:\W+\w+)?", t)]
    assert len(found) >= 10
    bad = [f for f in found if not re.match(r"[Pp]rimary(:| outcomes?\b| comparisons\b|\s+intervals\b)", f)]
    assert not bad, bad
    assert all("designed after the main results" in t.replace("\n", " ") for t in texts[:2])
    assert not re.search(r"identical advance|advances are identical|equivalent advance", " ".join(texts))


# ---------------------------------------------------------------- part 3: the generated rows and their check
import kdd_check_numbers as C  # noqa: E402
import kdd_tables_tex as X  # noqa: E402

GEN = C.GEN                                                                     # the row files of the paper (C.GEN is replaced in the planted cases)


def test_the_row_files_of_e1_are_what_the_generator_writes_and_pass_the_check():
    for name, fn, n_rows in (("start_prior_w05_rows.tex", X.start_prior_w05_rows, 18), ("start_prior_w15_rows.tex", X.start_prior_w15_rows, 12)):
        text, info = fn()
        assert text == open(os.path.join(GEN, name)).read() and info["rows"] == n_rows
        assert not X.FORBIDDEN.search(text)
    rep = C.Report()
    C.check_start_prior(rep)
    assert rep.failures == []


def checked_copy(monkeypatch, tmp_path, name, old, new):
    """Failures of check_start_prior() with one row file changed (the other is copied as it is)."""
    for f in ("start_prior_w05_rows.tex", "start_prior_w15_rows.tex"):
        text = open(os.path.join(GEN, f)).read()
        if f == name:
            assert text.count(old) >= 1
            text = text.replace(old, new, 1)
        (tmp_path / f).write_text(text)
    monkeypatch.setattr(C, "GEN", str(tmp_path))
    rep = C.Report()
    C.check_start_prior(rep)
    return rep.failures


def test_row_check_finds_a_changed_share(monkeypatch, tmp_path):
    t = pd.read_csv(W05)
    cell = pct1(one(t, fold="both", decoder="pf_lineage", radius_m=5000).route_ok)
    row = next(x for x in open(os.path.join(GEN, "start_prior_w05_rows.tex")).read().splitlines() if x.endswith("decoder=pf_lineage radius_m=5000"))
    cells = row.split(" & ")
    assert cells[9] == cell                                                      # the pooled route share is the tenth cell
    cells[9] = f"{float(cell) + 0.1:.1f}"
    failures = checked_copy(monkeypatch, tmp_path, "start_prior_w05_rows.tex", row, " & ".join(cells))
    assert len(failures) == 1 and "pf_lineage 5000 both route_ok" in failures[0]


def test_row_check_finds_swapped_exact_start_labels(monkeypatch, tmp_path):
    """The two exact-start rows differ in the advance: a label that names the other advance must fail."""
    failures = checked_copy(monkeypatch, tmp_path, "start_prior_w05_rows.tex", "exact, vectorised & 63.1", "exact, per-edge (v1.1) & 63.1")
    assert failures and all("advance" in f for f in failures)


def test_row_check_finds_a_changed_interval_and_a_wrong_radius_label(monkeypatch, tmp_path):
    text = open(os.path.join(GEN, "start_prior_w15_rows.tex")).read()
    row = next(x for x in text.splitlines() if x.endswith("decoder=pf_online radius_m=1000"))
    ci = re.search(r"\\ci\{\[(\d+\.\d), (\d+\.\d)\]\}", row)
    changed = row.replace(ci.group(0), ci.group(0).replace(ci.group(2), f"{float(ci.group(2)) + 1:.1f}"))
    failures = checked_copy(monkeypatch, tmp_path, "start_prior_w15_rows.tex", row, changed)
    assert len(failures) == 1 and "pf_online 1000" in failures[0]
    failures = checked_copy(monkeypatch, tmp_path, "start_prior_w15_rows.tex", row, row.replace(r"1\,km", r"2.5\,km", 1))
    assert len(failures) == 1 and "label" in failures[0]


def test_the_macros_of_the_difference_table_fit_their_row_and_block():
    """Table tab:startdiff is written by hand from macros: every cell must use the macros of its radius, of its share
    and of its block (pooled, test, few-shot against the exact start with the vectorised advance; pooled against v1.1)."""
    text = open(os.path.join(PAPER, "appendix", "start_prior.tex")).read()
    a = text.index(r"\label{tab:startdiff}")
    tags = {"250 m": "TwoFiftyM", "1 km": "OneKm", "2.5 km": "TwoHalfKm", "5 km": "FiveKm"}
    block, seen = None, []
    for line in text[a:text.index(r"\end{table}", a)].splitlines():
        m = re.match(r"\\multicolumn\{3\}\{@\{\}l\}\{\\textit\{(.*)\}\} \\\\", line)
        if m:
            title = m.group(1)
            block = (("Both", "DiffPerEdge") if "v1.1" in title else ("Both", "Diff") if title.startswith("Both groups pooled") else
                     ("Test", "Diff") if title.startswith("Test") else ("FewShot", "Diff") if title.startswith("Few-shot") else None)
            assert block is not None, title
            assert ("secondary" in title) == (block[1] == "DiffPerEdge")           # only the block against v1.1 is called secondary
            continue
        m = re.match(r"([\d.]+)\\,(m|km) & (.*) \\\\$", line)
        if not m:
            continue
        radius, cells = tags[f"{m.group(1)} {m.group(2)}"], m.group(3).split(" & ")
        assert block is not None and len(cells) == 2
        for stat, cell in zip(("Route", "Start"), cells):
            base = f"SpResFiveLin{block[0]}{radius}{stat}{block[1]}"
            assert cell == "\\spdi{\\%s}{\\%sLo}{\\%sHi}" % (base, base, base), (block, radius, stat)
            seen.append((block, radius, stat))
    assert len(seen) == len(set(seen)) == 4 * 4 * 2                                # four blocks, four radii, two shares


E1_CONSTANTS = {"0", "1", "2", "2.5", "5", "250", "1.5", "30", "50", "95", "100", "500"}   # radii, thresholds, the gap rule, outcome numbers
LAYOUT = r"\s*\\(begin|end|setlength|cmidrule|toprule|midrule|bottomrule|providecommand|newcommand|makeatletter|makeatother|kddrows|label|footnotesize|includegraphics|centering)\b"


def typed_numbers(text):
    """Numbers typed in the prose and captions of a piece of LaTeX: comments, layout lines, references, file names,
    macro names, amendment labels (A10, D1) and the benchmark version are left out."""
    out = []
    for line in text.splitlines():
        s = C.strip_comment(line)
        if re.match(LAYOUT, s):
            continue
        s = re.sub(r"\\(ref|label|cite|texttt)\{[^}]*\}", " ", s)
        s = re.sub(r"\\multicolumn\{\d+\}", " ", s)
        s = re.sub(r"\\[A-Za-z@]+", " ", s)
        s = re.sub(r"\b(v\d+\.\d+|[AD]\d+)\b", " ", s)
        out += re.findall(r"\d+(?:[.,]\d+)*", s)
    return out


def test_no_result_number_is_typed_in_the_e1_text():
    """Every result of E1 in the paper is a macro or a generated row: the text types only registered constants (the radii,
    the 100 m, 500 m and 50 m thresholds, the 95 % level, the 1.5 s gap rule, the 30 reference points of acquisition)."""
    assert typed_numbers("recovers 33.2\\,\\% of 659 windows (A10, benchmark v1.1, \\SpResFiveBothN{}) at 2.5\\,km") == ["33.2", "659", "2.5"]
    body = open(os.path.join(PAPER, "sections", "results.tex")).read()
    para = body[body.index(r"\paragraph{Start position}"):body.index(r"\subsection{RQ3")]
    caption = body[body.index(r"\includegraphics{figures/kdd/fig_start_horizon.pdf}"):body.index(r"\label{fig:start}")]
    app = open(os.path.join(PAPER, "appendix", "start_prior.tex")).read()
    results = app[app.index(r"\paragraph{Results}"):]
    lines = [x for f in ("introduction.tex", "discussion.tex") for x in open(os.path.join(PAPER, "sections", f)).read().split("\n\n") if "SpRes" in x]
    assert len(lines) == 2 and results.count("SpRes") > 100 and para.count("SpRes") > 15
    for name, text in (("body paragraph", para), ("caption of Figure 4", caption), ("appendix results", results), ("introduction and discussion", "\n".join(lines))):
        typed = [x for x in typed_numbers(text) if x not in E1_CONSTANTS]
        if name == "introduction and discussion":                                  # these paragraphs hold other sentences as well: E1 numbers only
            typed = [x for x in typed if "." in x]
        assert not typed, (name, typed)


# ---------------------------------------------------------------- part 4: the two figure functions
@pytest.fixture(scope="module")
def K():
    import kdd_figures
    return kdd_figures


def test_figure_four_a_draws_the_registered_rows(K):
    d = K.start_prior_points()
    t = pd.read_csv(W05)
    assert list(d.radius_m) == [0, 250, 1000, 2500, 5000] and list(d.decoder) == ["pf_lineage_vec0"] + ["pf_lineage"] * 4
    assert (d.advance == "vectorised").all() and (d.n == 659).all()             # the exact start of the panel is the comparator of A9
    for r in d.itertuples():
        src = one(t, fold="both", decoder=r.decoder, radius_m=r.radius_m)
        assert (r.route_ok, r.start_within_100, r.route_ok_lo, r.start_within_100_hi) == (src.route_ok, src.start_within_100, src.route_ok_lo, src.start_within_100_hi)
    K.rc()
    fig = K.new_fig(120.0, 120.0)
    ax = K.add_axes(fig, 28.0, 30.0, 86.0, 80.0)
    K.draw_start_prior(ax, d)
    drawn = sorted((ln.get_marker(), tuple(np.round(ln.get_ydata(), 6))) for ln in ax.lines if ln.get_marker() not in ("None", None, ""))
    want = sorted((mk, tuple(np.round(100 * d[col].to_numpy(dtype=float), 6))) for col, _, mk in K.SP_SHARES)
    assert drawn == want                                                        # one series of markers per share, at the table's values
    bars = [seg for co in ax.collections for seg in co.get_segments()]
    assert len(bars) == 2 * len(d)                                              # one interval bar per share and radius
    assert ax.get_ylim()[0] == 0 and [x.get_text() for x in ax.get_xticklabels()] == ["0", "0.25", "1", "2.5", "5"]
    K.plt.close(fig)


def planted_table(tmp_path, src, change, name="planted.csv", keep=None):
    t = pd.read_csv(src)
    if keep is not None:
        t = t[keep(t)].copy()
    t = change(t)
    p = tmp_path / name
    t.to_csv(p, index=False)
    return str(p)


def set_cell(where, col, value):
    def change(t):
        mask = pd.Series(True, index=t.index)
        for k, v in where.items():
            mask &= t[k] == v
        assert mask.any(), where
        t.loc[mask, col] = value
        return t
    return change


@pytest.mark.parametrize("change,words", [
    (lambda t: t.drop(columns=["route_ok_lo"]), "columns missing"),
    (lambda t: t[~((t.decoder == "pf_lineage") & (t.radius_m == 2500))], "radii"),                 # a registered radius is missing
    (lambda t: pd.concat([t, t[(t.fold == "both") & (t.decoder == "pf_lineage") & (t.radius_m == 250)]]), "radii"),      # a row twice
    (set_cell(dict(fold="both", decoder="pf_lineage", radius_m=1000), "complete", False), "incomplete"),
    (set_cell(dict(fold="both", decoder="pf_lineage", radius_m=1000), "n", 600), "same windows"),
    (set_cell(dict(fold="both", decoder="pf_lineage_vec0", radius_m=0), "advance", "per_edge"), "vectorised advance"),
    (set_cell(dict(fold="both", decoder="pf_lineage", radius_m=5000), "route_ok", 0.9), "outside its interval"),
    (set_cell(dict(fold="both", decoder="pf_lineage", radius_m=5000), "start_within_100_hi", 1.2), "outside its interval"),
    (set_cell(dict(fold="both", decoder="pf_lineage", radius_m=250), "route_ok", float("nan")), "outside its interval"),
])
def test_figure_four_a_stops_on_a_faulty_table(K, tmp_path, change, words):
    with pytest.raises(AssertionError, match=words):
        K.start_prior_points(planted_table(tmp_path, W05, change))


def test_lock_curves_are_the_registered_curves_in_the_order_of_the_key(K):
    curves = K.lock_curves()
    lc = pd.read_csv(LOCK)
    lc = lc[(lc.win == "w15") & (lc.fold == "both")]
    assert [(name, r, pe) for name, r, pe, _, _ in curves] == [("exact start, v1.1 advance", 0, True), ("exact start", 0, False), ("250 m", 250, False),
                                                                ("1 km", 1000, False), ("2.5 km", 2500, False), ("5 km", 5000, False)]
    for (_, r, per_edge, x, y), dec in zip(curves, ["pf_online", "pf_online_vec0"] + ["pf_online"] * 4):
        c = lc[(lc.decoder == dec) & (lc.radius_m == r)].sort_values("t_s")
        assert np.array_equal(y, c.share_lock100.to_numpy()) and np.allclose(x * 60.0, c.t_s.to_numpy()) and x[0] == 0 and x[-1] == 15


def online_curves(t):
    return (t.win == "w15") & (t.fold == "both") & t.decoder.isin(["pf_online", "pf_online_vec0"])


@pytest.mark.parametrize("change,words", [
    (lambda t: t.drop(columns=["share_lock100"]), "columns missing"),
    (lambda t: t[~((t.decoder == "pf_online") & (t.radius_m == 1000))], "curves of the online read-out"),          # a curve is missing
    (lambda t: t[~((t.decoder == "pf_online") & (t.radius_m == 250) & (t.t_s == 450))], "another time grid"),
    (set_cell(dict(decoder="pf_online", radius_m=2500, t_s=450.0), "share_lock100", 0.0), "never falls"),
    (set_cell(dict(decoder="pf_online", radius_m=2500, t_s=450.0), "share_lock100", 1.5), "never falls"),
    (set_cell(dict(decoder="pf_online", radius_m=5000, t_s=900.0), "share_lock100", 0.5), "is not locked100"),      # end point against the summary table
    (set_cell(dict(decoder="pf_online_vec0", radius_m=0, t_s=300.0), "complete", False), "incomplete or doubled"),
    (set_cell(dict(decoder="pf_online", radius_m=250, t_s=300.0), "n", 400), "another time grid or other windows"),
])
def test_lock_curves_stop_on_a_faulty_table(K, tmp_path, change, words):
    with pytest.raises(AssertionError, match=words):
        K.lock_curves(planted_table(tmp_path, LOCK, change, keep=online_curves))


def pdf_facts(path):
    raw = open(path, "rb").read()
    box = re.search(rb"/MediaBox\s*\[\s*0\s+0\s+([\d.]+)\s+([\d.]+)\s*\]", raw)
    return (float(box.group(1)), float(box.group(2))), b"/Type3" in raw.replace(b" ", b""), b"TrueType" in raw or b"/FontFile2" in raw


def test_both_e1_figures_pass_the_layout_check_at_their_size(K, tmp_path, capsys):
    """save() runs check_layout() (no text on a line or outside the canvas, fonts of 6.5 pt or more) and refuses a Type 3
    font; Figure 4 keeps the size of the placeholder it replaces, and the files in the paper have the same size."""
    K.fig_start_horizon("test", str(tmp_path))
    K.fig_start_lock(str(tmp_path))
    out = capsys.readouterr().out
    for name, size in (("fig_start_horizon", (241.0, 132.0)), ("fig_start_lock", (241.0, 130.0))):
        box, type3, truetype = pdf_facts(str(tmp_path / f"{name}.pdf"))
        assert box == size and not type3 and truetype and (tmp_path / f"{name}.png").exists()
        assert pdf_facts(os.path.join(K.OUT, f"{name}.pdf"))[0] == size
        sizes = [float(x) for x in re.search(name + r": .*font sizes \[([\d., ]+)\] pt", out).group(1).split(",")]
        assert min(sizes) >= 6.5 and max(sizes) <= 7.5
    assert "659 windows per radius" in out
