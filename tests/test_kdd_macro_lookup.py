"""Independent look-ups of the macros added on 2026-12-07 (workflow wf2a), and planted errors for the appendix part of
scripts/kdd_check_numbers.py. The macro values are read from paper_kdd/macros_kdd.tex (aliases resolved through
paper_kdd/macros_numbers.tex); each is compared with its cell of the source CSV, found with a mapping written out here
and not taken from scripts/kdd_macros.py, so a generator that reads the wrong weighting, column or row fails. The tests
read the project's files and write nothing."""
import os
import re
import sys

import pandas as pd
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
TABLES = os.path.join(ROOT, "reports", "kdd", "tables")
PAPER = os.path.join(ROOT, "paper_kdd")
GROUPS = {"Test": "test", "FewShot": "few_shot_heldout"}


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


def pct0(v):
    return f"{100 * float(v):.0f}"


def signed1(v):
    """One decimal, a typographic minus for a negative value, no sign for a positive one (the format of the paper)."""
    s = f"{float(v):.1f}"
    return "$-$" + s[1:] if s.startswith("-") else s


def thousands(v):
    return f"{int(round(float(v))):,}".replace(",", "{,}")


# Pos<Row>: camel-case tag of the paper -> row key of window_position.csv (the rows of Table 2 other than beam and filter)
POS_ROWS = {"BeamHm": "beam_hm", "BeamNone": "beam_none", "OpdTwo": "opd2", "Dewri": "dewri", "Ep": "ep", "CtArea": "ct_area",
            "SpyArea": "spy_area", "Macro": "macro", "Dr": "dr", "PfNone": "pf_none", "PfHm": "pf_hm", "Lineage": "lineage",
            "PfGru": "pf_gru"}
# weighting tag -> (subset, level, weighting) of window_position.csv
POS_SUBSETS = {"DriveEq": ("all windows", "all", "drives weighted equally"),
               "First": ("first eligible window of each drive", "first", "windows weighted equally")}
POS_STATS = {"Route": "route_share", "RouteLo": "route_lo", "RouteHi": "route_hi"}


def test_pos_row_macros_are_their_cells_of_window_position(macros):
    t = pd.read_csv(os.path.join(TABLES, "window_position.csv"))
    n = 0
    for tag, key in POS_ROWS.items():
        for sub, (subset, level, weighting) in POS_SUBSETS.items():
            for g, group in GROUPS.items():
                d = t[(t.key == key) & (t.group == group) & (t.subset == subset) & (t.level == level) & (t.weighting == weighting)]
                assert len(d) == 1, (key, sub, group)
                for stat, col in POS_STATS.items():
                    name = f"Pos{tag}{sub}{g}{stat}"
                    assert macros[name] == pct0(d[col].iloc[0]), name
                    n += 1
    assert n == len(POS_ROWS) * 2 * 2 * 3


def test_drive_equal_differs_from_window_weighting_where_the_paper_quotes_it(macros):
    """The discussion quotes Elastic Pathing with each weighting: the two macros must come from different rows."""
    assert macros["PosEpDriveEqTestRoute"] != macros["ResEpFiveTestRoute"]


POS_PAIRS = {"FirstMinusMiddle": "first minus middle windows, same drives", "LastMinusMiddle": "last minus middle windows, same drives",
             "FirstMinusLast": "first minus last window, same drives"}
POS_PAIR_METHODS = {"Beam": "beam", "Pf": "pf"}


def test_pos_pair_macros_are_their_cells_of_window_position_pairs(macros):
    t = pd.read_csv(os.path.join(TABLES, "window_position_pairs.csv"))
    t = t[t.block == "paired"]
    for mtag, key in POS_PAIR_METHODS.items():
        for ctag, comp in POS_PAIRS.items():
            for g, group in GROUPS.items():
                d = t[(t.key == key) & (t.group == group) & (t.comparison == comp)]
                assert len(d) == 1 and d.role.iloc[0] == "exploratory", (key, comp, group)
                base = f"PosPair{mtag}{ctag}{g}"
                assert macros[base + "RouteDiff"] == signed1(100 * d.route_diff_drive_equal.iloc[0]), base
                assert macros[base + "RouteLo"] == signed1(100 * d.route_diff_drive_equal_lo.iloc[0]), base
                assert macros[base + "RouteHi"] == signed1(100 * d.route_diff_drive_equal_hi.iloc[0]), base
                assert macros[base + "Drives"] == thousands(d.n_drives.iloc[0]), base


def test_selection_pair_macros_are_their_cells_of_selection_pairs(macros):
    t = pd.read_csv(os.path.join(TABLES, "selection_pairs_w05.csv"))
    for g, fold in GROUPS.items():
        d = t[(t.pair == "selector_vs_beam") & (t.fold == fold)]
        assert len(d) == 1
        assert macros[f"SelVsBeam{g}RouteDiff"] == signed1(d.route_diff_pp.iloc[0])
        assert macros[f"SelVsBeam{g}RouteLo"] == signed1(d.route_lo_pp.iloc[0])
        assert macros[f"SelVsBeam{g}RouteHi"] == signed1(d.route_hi_pp.iloc[0])
        assert macros[f"SelVsBeam{g}N"] == thousands(d.n.iloc[0])
        assert macros[f"SelVsBeam{g}Drivers"] == thousands(d.n_drivers.iloc[0])


def test_gnss_macros_are_their_cells_of_gnss_reference(macros):
    t = pd.read_csv(os.path.join(TABLES, "gnss_reference.csv"), dtype=str)

    def cell(block, population, receiver, source, key):
        d = t[(t.block == block) & (t.population == population) & (t.receiver == receiver) & (t.source == source) & (t.key == key)]
        assert len(d) == 1, (block, population, receiver, source, key)
        return d.value.iloc[0]

    assert macros["GnssDelayModem"] == f"{float(cell('delay', 'strata', 'modem', 'qcomdiag_lowrate', 'delta_s')):.1f}"
    hi, lo = (float(cell("delay", "strata", "ublox", s, "delta_s")) for s in ("ublox_hires", "ublox_lowrate"))
    assert hi == lo and macros["GnssDelayUblox"] == f"{hi:.1f}"
    assert macros["GnssDelayMixedSource"] == f"{float(cell('delay', 'strata', 'ublox', 'android;ublox_hires', 'delta_s')):.1f}"
    for name, population, key in (("GnssAccUbloxMedian", "ref_bench", "median"), ("GnssAccUbloxQNinety", "ref_bench", "q90"),
                                  ("GnssAccUbloxWindowsMedian", "ref_w05", "median"), ("GnssAccUbloxWindowsQNinety", "ref_w05", "q90"),
                                  ("GnssAccUbloxAnchorMedian", "anchor_w05", "median"), ("GnssAccUbloxAnchorQNinety", "anchor_w05", "q90")):
        assert macros[name] == f"{float(cell('accuracy', population, 'ublox', 'all', key)):.1f}", name
    assert macros["GnssAccModemFixes"] == thousands(cell("accuracy", "ref_bench", "modem", "all", "n_fixes"))
    assert macros["GnssAccModemFixesWithValue"] == thousands(cell("accuracy", "ref_bench", "modem", "all", "n_valid"))
    # the text says the modem field is zero on every fix (no usable value, none missing)
    assert cell("accuracy", "ref_bench", "modem", "all", "n_zero") == cell("accuracy", "ref_bench", "modem", "all", "n_fixes")
    assert int(cell("accuracy", "ref_bench", "modem", "all", "n_missing")) == 0


def test_merged_platform_macros_are_their_cells_of_platform_counts(macros):
    t = pd.read_csv(os.path.join(TABLES, "platform_counts.csv"))
    v = {(r.population, r.key): r.value for r in t.itertuples()}
    assert macros["DsReleasePlatformsMerged"] == thousands(v[("release", "n_platforms_renames_merged")])
    assert macros["DsBenchPlatformsMerged"] == thousands(v[("benchmark", "n_platforms_renames_merged")])


# ---------------------------------------------------------------- kdd_check_numbers: planted errors in appendix tables
@pytest.fixture(scope="module")
def checker():
    import kdd_check_numbers as C
    return C, C.supplement_tables()


def run_with(C, monkeypatch, fresh):
    monkeypatch.setattr(C, "supplement_tables", lambda: fresh)
    rep = C.Report()
    C.check_appendix_tables(rep)
    return rep.failures


def test_appendix_tables_pass_with_the_known_differences_only(checker, monkeypatch):
    C, fresh = checker
    assert run_with(C, monkeypatch, dict(fresh)) == []
    assert set(C.KNOWN_WORDING) <= set(fresh)                                   # every whitelisted file is a generated table


def test_appendix_check_fails_on_a_flipped_sign(checker, monkeypatch):
    C, fresh = checker
    name = "agent_pairs.tex"
    text = fresh[name]
    assert "[+1.6, +8.5]" in text                                               # agent minus beam on test
    changed = dict(fresh, **{name: text.replace("[+1.6, +8.5]", "[-1.6, +8.5]", 1)})
    failures = run_with(C, monkeypatch, changed)
    assert len(failures) == 1 and name in failures[0]


def test_appendix_check_fails_on_swapped_group_labels(checker, monkeypatch):
    C, fresh = checker
    name = "robustness_map.tex"
    lines = fresh[name].splitlines(keepends=True)
    i = next(k for k, s in enumerate(lines) if "& test &" in s and "& few-shot &" in lines[k + 1])
    a, b = lines[i].replace("& test &", "& few-shot &", 1), lines[i + 1].replace("& few-shot &", "& test &", 1)
    changed = dict(fresh, **{name: "".join(lines[:i] + [a, b] + lines[i + 2:])})
    failures = run_with(C, monkeypatch, changed)
    assert len(failures) == 1 and name in failures[0]


def test_appendix_check_fails_on_an_edited_word_outside_the_whitelist(checker, monkeypatch):
    C, fresh = checker
    name = "agent_rows.tex"                                                     # a file with a whitelisted caption word
    changed = dict(fresh, **{name: fresh[name].replace("pool oracle", "pool selector", 1)})
    assert changed[name] != fresh[name]
    failures = run_with(C, monkeypatch, changed)
    assert len(failures) == 1 and name in failures[0]


def test_table_numbers_keep_their_sign():
    import kdd_check_numbers as C
    assert C.TABLE_NUMBER.findall("$-$1{,}184 and +0.2 [-0.6, $+$3.4] 12") == ["$-$1{,}184", "+0.2", "-0.6", "$+$3.4", "12"]


# ---------------------------------------------------------------- macros added on 2026-12-07, second round (workflow wf2b)
def test_requested_pos_pair_macros_are_their_cells_of_window_position_pairs(macros):
    """The comparison fixed before the position table was seen (role requested), first minus later windows."""
    t = pd.read_csv(os.path.join(TABLES, "window_position_pairs.csv"))
    t = t[t.block == "paired"]
    for mtag, key in POS_PAIR_METHODS.items():
        for g, group in GROUPS.items():
            d = t[(t.key == key) & (t.group == group) & (t.comparison == "first minus later windows, same drives")]
            assert len(d) == 1 and d.role.iloc[0] == "requested", (key, group)
            base = f"PosPair{mtag}FirstMinusLater{g}"
            assert macros[base + "RouteDiff"] == signed1(100 * d.route_diff_drive_equal.iloc[0]), base
            assert macros[base + "RouteLo"] == signed1(100 * d.route_diff_drive_equal_lo.iloc[0]), base
            assert macros[base + "RouteHi"] == signed1(100 * d.route_diff_drive_equal_hi.iloc[0]), base
            assert macros[base + "Drives"] == thousands(d.n_drives.iloc[0]), base


# tag of the paper -> key of the paired-difference row of start_prior_val_selection.csv (first named run minus second)
SP_PAIRS = {"SpacingTwentyTen": "r1000_sp20 minus r1000_sp10", "SpacingTenFive": "r1000_sp10 minus r1000_sp5",
            "ThinOneKm": "r1000_sp10_shrink minus r1000_sp10", "ThinFiveKm": "r5000_pilot_shrink minus r5000_pilot",
            "Advance": "exact_vec minus exact_per_edge", "AdvanceSeedOne": "exact_vec_s1 minus exact_per_edge_s1",
            "SeedPerEdge": "exact_per_edge_s1 minus exact_per_edge", "SeedVec": "exact_vec_s1 minus exact_vec",
            "SeedOneKm": "r1000_sp10_s1 minus r1000_sp10"}


def test_start_prior_validation_macros_are_their_cells(macros):
    t = pd.read_csv(os.path.join(TABLES, "start_prior_val_selection.csv")).set_index("key")
    for tag, key in SP_PAIRS.items():
        r = t.loc[key]
        assert r.kind == "paired difference", key
        assert macros[f"SpVal{tag}RouteDiff"] == signed1(100 * r.route_ok), tag
        assert macros[f"SpVal{tag}RouteLo"] == signed1(100 * r.route_ok_lo), tag
        assert macros[f"SpVal{tag}RouteHi"] == signed1(100 * r.route_ok_hi), tag
        assert macros[f"SpVal{tag}Gained"] == thousands(r.n_gained) and macros[f"SpVal{tag}Lost"] == thousands(r.n_lost), tag
    mean = (t.loc[SP_PAIRS["Advance"]].route_ok + t.loc[SP_PAIRS["AdvanceSeedOne"]].route_ok) / 2
    assert macros["SpValAdvanceMeanDiff"] == signed1(100 * mean)
    assert (macros["SpValN"], macros["SpValDrivers"]) == (thousands(t.loc["exact_per_edge"].n), thousands(t.loc["exact_per_edge"].n_drivers))
    pil = t.loc["r5000_pilot_sp5_shrink"]
    assert (macros["SpValPilotN"], macros["SpValPilotDrivers"]) == (thousands(pil.n), thousands(pil.n_drivers))
    assert macros["SpValPilotSecsMedian"] == f"{pil.secs_median:.1f}" and macros["SpValPilotSecsNinety"] == f"{pil.secs_p90:.1f}"
    assert macros["SpValPilotSecsMax"] == f"{pil.secs_max:.1f}" and int(pil.n_capped) == 0


def test_start_prior_frozen_macros_are_the_frozen_file_and_the_time_record(macros):
    import json
    fr = json.load(open(os.path.join(ROOT, "reports", "kdd", "start_prior_frozen.json")))
    assert macros["SpFrozenSpacing"] == thousands(fr["spacing_m"]) and macros["SpFrozenNMax"] == thousands(fr["n_max"])
    rec = open(os.path.join(ROOT, "logs", "kdd_dev_pilot_sp5_shrink.time")).read()
    kb = [int(x) for x in re.findall(r"Maximum resident set size \(kbytes\): (\d+)", rec)]
    assert kb == [fr["pilot_peak_rss_kb"]]
    assert macros["SpFrozenPilotPeakGB"] == f"{kb[0] * 1024 / 1e9:.2f}"
    assert kb[0] * 1024 <= 3.5e9                                                 # rule 4 as read in note N1 of the registration


def signed2(v):
    s = f"{float(v):.2f}"
    return "$-$" + s[1:] if s.startswith("-") and s != "-0.00" else s.lstrip("-")


def test_pf_advance_macros_are_their_cells(macros):
    t = pd.read_csv(os.path.join(TABLES, "pf_advance_val.csv")).set_index("key")
    pe, ve = t.loc["online_hp_per_edge"], t.loc["online_hp_vec"]
    assert pe.protocol == ve.protocol == "O-M-Hp"                                # the configuration of the main-board filter row
    assert macros["PfAdvPerEdgeRoute"] == f"{100 * pe.route_recovered:.1f}" and macros["PfAdvVecRoute"] == f"{100 * ve.route_recovered:.1f}"
    assert macros["PfAdvPerEdgeAde"] == f"{pe.ade_median_m:.1f}" and macros["PfAdvVecAde"] == f"{ve.ade_median_m:.1f}"
    d = t.loc["online_hp_vec minus online_hp_per_edge"]
    assert [macros[f"PfAdvRoute{s}"] for s in ("Diff", "Lo", "Hi")] == [signed1(100 * d[c]) for c in ("route_recovered", "route_recovered_lo", "route_recovered_hi")]
    assert (macros["PfAdvGained"], macros["PfAdvLost"]) == (thousands(d.n_route_gained), thousands(d.n_route_lost))
    assert [macros[f"PfAdvAdeDiff{s}"] for s in ("", "Lo", "Hi")] == [signed2(d[c]) for c in ("ade_median_m", "ade_median_lo", "ade_median_hi")]
    f = t.loc["lineage_hm_per_edge_s1 minus lineage_hm_per_edge"]
    assert [macros[f"PfAdvSeedRoute{s}"] for s in ("Diff", "Lo", "Hi")] == [signed1(100 * f[c]) for c in ("route_recovered", "route_recovered_lo", "route_recovered_hi")]
    assert [macros[f"PfAdvSeedAdeDiff{s}"] for s in ("", "Lo", "Hi")] == [signed2(f[c]) for c in ("ade_median_m", "ade_median_lo", "ade_median_hi")]
    assert (macros["PfAdvN"], macros["PfAdvDrivers"]) == (macros["SpValN"], macros["SpValDrivers"])    # the same validation windows


def test_first_window_heading_shares_of_e1_are_their_cells(macros):
    """Appendix E.1 prints the beam's route shares with and without the start heading on the first windows of each
    held-out group and over all windows of the group (two runs, no paired difference): every printed share must be its
    cell of window_position.csv, and the two runs of a pair must cover the same number of windows."""
    t = pd.read_csv(os.path.join(TABLES, "window_position.csv"))
    w = t[t.weighting == "windows weighted equally"]
    for g, group in GROUPS.items():
        for level, subset, names in (("first", "first eligible window of each drive", (f"PosBeamFirst{g}Route", f"PosBeamHmFirst{g}Route")),
                                     ("all", "all windows", (f"ResBeamFive{g}Route", f"ResBeamHmFive{g}Route"))):
            d = w[(w.group == group) & (w.subset == subset) & (w.level == level)]
            a, b = d[d.key == "beam"], d[d.key == "beam_hm"]
            assert len(a) == len(b) == 1 and int(a.n_windows.iloc[0]) == int(b.n_windows.iloc[0]), (group, subset)
            assert (macros[names[0]], macros[names[1]]) == (pct0(a.route_share.iloc[0]), pct0(b.route_share.iloc[0])), (group, subset)


def test_repositories_without_licence_print_licence_not_stated():
    """Table 1: OPD-II and IO-VNBD are public repositories without a licence file; their cell prints the legend n/s."""
    rows = open(os.path.join(PAPER, "tables", "gen", "datasets_rows.tex")).read().splitlines()
    for label in ("OPD-II~", "IO-VNBD, bus data~"):
        row = next(x for x in rows if x.startswith(label))
        assert row.split(" \\\\ %")[0].split(" & ")[-1] == r"yes (licence \kddns)", label
    assert sum(r"licence \kddns" in x for x in rows) == 2
