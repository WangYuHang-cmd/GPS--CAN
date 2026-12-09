#!/usr/bin/env python3
"""Data rows of the three body tables of the KDD paper, written to paper_kdd/tables/gen/. Only rows are written: no
tabular environment, no caption, no rule. The layout lives in the hand-written shells paper_kdd/tables/datasets.tex,
main_board_kdd.tex and selection_kdd.tex, which \\input these files and contain no result number.

  main_board_rows.tex   the trimmed main board (five-minute windows, run icde_v11, benchmark v1.1): one row per published
                        attack under the protocol that matches its own assumptions, and the benchmark baselines.
                        Numbers from reports/icde/tables/main_board.csv; nothing is recomputed.
  selection_rows.tex    per-window selection on the one-window-per-drive cohort: beam, supervised selector, LLM agent
                        under the frozen protocol, oracle over the candidates. Numbers from
                        reports/icde/tables/agent_w05.csv (the frozen study, not the appendix-only variants).
  datasets_rows.tex     dataset comparison: evaluation data of the published attacks and public driving data sets with
                        vehicle-bus signals, every cell taken from reports/kdd/dataset_comparison.yaml, and one last row
                        for this paper whose cells are macros. No row is written for any other data set of the authors.
  start_prior_w05_rows.tex, start_prior_w15_rows.tex  (added 2026-12-08; the shells are the two result tables of the
                        start-prior experiment in paper_kdd/appendix/start_prior.tex) every row of
                        reports/kdd/tables/start_prior_w05.csv (route recovered, start within 100 m, end within 100 m and
                        500 m per decoder and radius, each group and pooled) and the rows of the filter with steering of
                        start_prior_w15.csv (online read-out, which carries primary outcome 2, and lineage read-out, which
                        is secondary: locked within 100 m by the end, route recovered, acquisition), both written by
                        scripts/kdd_start_tables.py for run kdd_start.

Rules built in
  * a number in a row is formatted from a CSV value (or copied from the YAML value of its cell) at run time; the script
    holds no result number;
  * expected windows without an output stay in every denominator: the route share and the no-output share are taken
    over the expected windows, and a median ADE whose middle window has no output prints as infinite;
  * the row that stands for the learned motion sources is fixed by the validation loss of the two learned models
    (model metadata under the benchmark cache); when that metadata can be read the script checks the choice and stops
    if it does not hold. No test or few-shot number takes part in any choice;
  * a third-party cell whose YAML value is unknown (or "not stated") prints \\kddns ("n/s", not stated); a public
    repository without a licence file prints "yes (licence \\kddns)" (YES_LICENCE_NS); a cell for which the YAML
    has no fact, or whose YAML value does not agree with another report of this project, prints a visible pending
    mark and is named in the run report; a public data set without any vehicle-bus signal is left
    out and named in the run report; a YAML row that is neither printed, merged nor left out by such a rule stops
    the script;
  * the output is deterministic: a second run gives identical bytes.

Macros the rows use and the shells define: \\kddtabgroup{columns}{title} (a group title line), \\kddtabsep (the
separation before the row of this paper), \\kddchecked (the mark of the column "checked"), \\kddns (not stated),
\\kddpendingcell{what} (a cell that waits for a fact in the YAML), \\owneraccesscell (the access cell of this
paper's row, which only the owner of the paper fills).

    python scripts/kdd_tables_tex.py            write the three files and print rows and column sources
    python scripts/kdd_tables_tex.py --check    compare with the files on disk, write nothing (exit status 1 on a difference)
"""
import argparse
import glob
import json
import os
import re
import sys

import numpy as np
import pandas as pd
import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "src"))
sys.path.insert(0, HERE)
from cantraj import paths  # noqa: E402
from icde_macros import n  # noqa: E402  (count format of the existing macros; icde_macros.main is never called)
from kdd_dataset_stats import read_macros  # noqa: E402

PAPER = os.path.join(paths.GPS_DIR, "paper_kdd")
GEN = os.path.join(PAPER, "tables", "gen")
ICDE = os.path.join(paths.REPORTS, "icde")
ICDE_TABLES = os.path.join(ICDE, "tables")
MAIN_CSV = os.path.join(ICDE_TABLES, "main_board.csv")
AGENT_CSV = os.path.join(ICDE_TABLES, "agent_w05.csv")
DATASETS_YAML = os.path.join(paths.REPORTS, "kdd", "dataset_comparison.yaml")
FOLDS = (("test", "test"), ("few_shot_heldout", "few-shot"))
WIN = "w05"


def rel(p):
    return os.path.relpath(p, paths.GPS_DIR)


# ---------------------------------------------------------------- number formats (shared with kdd_check_numbers.py only by result)
def fmt_route(share):
    """Route-recovered share in per cent, no decimals (the format of the \\Res...Route macros)."""
    return f"{100 * float(share):.0f}"


def fmt_metres(x):
    """Median ADE in metres, no decimals; a median that falls on a window without output is infinite."""
    return r"$\infty$" if not np.isfinite(x) else n(x)


def fmt_noout(n_fail, n_expected):
    """Share of expected windows without an output, per cent with one decimal; exactly none prints 0."""
    n_fail, n_expected = int(round(n_fail)), int(round(n_expected))
    assert 0 <= n_fail <= n_expected and n_expected > 0
    if n_fail == 0:
        return "0"
    s = f"{100 * n_fail / n_expected:.1f}"
    return "$<$0.1" if float(s) == 0 else s


# ---------------------------------------------------------------- main board
# Row set: taken from the old hand-edited board (paper_kdd/tables/main_board.tex, keys of reports/icde/tables/main_board.csv).
# (group, key, method label, signals in words). Access, map and start heading are read from the protocol code of the CSV row.
ATTACKS = "Published attacks, re-implemented, each under its own assumptions"
BASELINES = "Benchmark baselines"
LEARNED_KEYS = {"gru": "pf_gru", "resid": "pf_resid"}     # learned model kind -> its map particle filter row
LEARNED_KIND = "gru"                                       # the kind with the lower validation loss (checked by learned_choice)
N_SEEDS = 3                                                # seeds behind a learned row and behind the agent row (stated in words in the shells)
BOARD = [
    (ATTACKS, "dewri", r"Dewri et al.~\cite{dewri2013inferring}", "speed"),
    (ATTACKS, "ep", r"Elastic Pathing~\cite{gao2017elastic}", "speed"),
    (ATTACKS, "ct_area", r"CAN-Trace~\cite{lin2025cantrace}, area prior", "speed + pedal"),
    (ATTACKS, "spy_area", r"SPy~\cite{pese2020spy}, area prior", "steering"),
    (ATTACKS, "macro", r"MacroTracking~\cite{gazdag2023privacy}", "speed + steering"),
    (ATTACKS, "opd2", r"OPD-II~\cite{bianchi2025opd}", "speed + steering"),
    (BASELINES, "dr", "Steering dead reckoning", "speed + steering"),
    (BASELINES, "pf_none", "Map particle filter", "speed"),
    (BASELINES, "pf", "Map particle filter", "speed + steering"),
    (BASELINES, "pf_hm", "Map particle filter", "speed + steering"),
    (BASELINES, "lineage", r"\quad lineage read-out", "speed + steering"),
    (BASELINES, LEARNED_KEYS[LEARNED_KIND], r"\quad learned GRU motion", "speed + steering"),
    (BASELINES, "beam_none", "Map beam", "speed"),
    (BASELINES, "beam", "Map beam", "speed + steering"),
    (BASELINES, "beam_hm", "Map beam", "speed + steering"),
]
MAX_BOARD_ROWS = 15
ACCESS = {"O": "online", "F": "offline"}
ACCESS_OVERRIDE = {"opd2": "delayed"}                      # fixes each position a few seconds later; scored under the offline protocol
MAP = {"M": "yes", "N": "no"}
HEADING = {"Hp": "known", "Hm": "unknown"}
# signal requirement of the row in scripts/icde_tables.py (MAIN) that each wording may stand for
SIGNAL_REQ = {"speed": {"G1"}, "speed + steering": {"G3"}, "speed + pedal": {"pedal"}, "steering": {"G3"}}
# "checked": the re-implementation was run against the authors' released code on the authors' own sample data.
# One entry per row with such a check: the table the check wrote (under reports/icde/). No file, no mark.
CHECKED = {"macro": "macrotracking_author_sample.csv", "opd2": "opd2_author_samples.csv"}
BOARD_COLUMNS = [
    ("method", "label in this script (BOARD); the row is the key of main_board.csv given in the row comment"),
    ("signals", "wording in this script (BOARD), checked against the signal requirement of the row in scripts/icde_tables.py (MAIN)"),
    ("access", "main_board.csv, column protocol (first letter: O online, F offline; OPD-II prints 'delayed', see ACCESS_OVERRIDE)"),
    ("map", "main_board.csv, column protocol (second letter: M with a road map, N without)"),
    ("start heading", "main_board.csv, column protocol (third part: Hp known, Hm unknown)"),
    ("checked", "a mark when the author-sample table of the row exists under reports/icde/ with at least one row (CHECKED)"),
    ("windows expected (test, few-shot)", "main_board.csv, column n_expected"),
    ("route recovered % (test, few-shot)", "main_board.csv, column route_ok times 100, no decimals"),
    ("median ADE m (test, few-shot)", "main_board.csv, column ade_median, no decimals (infinite when the middle window has no output)"),
    ("no output % (test, few-shot)", "main_board.csv, columns n_fail / n_expected times 100, one decimal (0 when n_fail is 0)"),
]


def learned_choice():
    """Evidence for LEARNED_KIND: mean over seeds of the best validation loss of each learned model, read from the model
    metadata of the benchmark cache. Returns a line for the run report; stops when the metadata contradicts the choice."""
    base = os.path.join(paths.BENCH, "models", "learn")
    loss = {}
    for kind in LEARNED_KEYS:
        vals = []
        for f in sorted(glob.glob(os.path.join(base, kind, "seed*", "meta.json"))):
            with open(f) as fh:
                vals.append(float(json.load(fh)["best_val_loss"]))
        if vals:
            loss[kind] = (float(np.mean(vals)), len(vals))
    if len(loss) < len(LEARNED_KEYS):
        return (f"learned row: {LEARNED_KEYS[LEARNED_KIND]} (kind {LEARNED_KIND}); model metadata not found under the benchmark cache, "
                "so the validation-loss check was NOT run")
    best = min(loss, key=lambda k: loss[k][0])
    assert best == LEARNED_KIND, f"validation loss prefers {best}: {loss}; LEARNED_KIND is {LEARNED_KIND}"
    return ("learned row: " + LEARNED_KEYS[LEARNED_KIND] + ", chosen on validation loss only (mean best validation loss over seeds: "
            + ", ".join(f"{k} {v:.0f} over {s} seeds" for k, (v, s) in sorted(loss.items())) + ")")


def checked_mark(key):
    """The mark of the column 'checked' and its source."""
    f = CHECKED.get(key)
    if f is None:
        return "", None
    p = os.path.join(ICDE, f)
    assert os.path.exists(p), f"author-sample table missing: {rel(p)} (no mark without a source)"
    assert len(pd.read_csv(p)) > 0, f"author-sample table is empty: {rel(p)}"
    return r"\kddchecked", rel(p)


def board_frame():
    t = pd.read_csv(MAIN_CSV)
    return t[t.win == WIN]


def board_cells(t, key):
    """The eight numeric cells of one row (test then few-shot) and the protocol code."""
    cells, proto = [], None
    for fold, _ in FOLDS:
        d = t[(t.key == key) & (t.fold == fold)]
        assert len(d) == 1, f"main_board.csv: {len(d)} rows for key {key}, window {WIN}, fold {fold}"
        r = d.iloc[0]
        assert proto in (None, r.protocol)
        proto = r.protocol
        assert r.n_expected > 0 and abs(r.n_expected - round(r.n_expected)) < 1e-9
        assert abs(r.n_output + r.n_fail - r.n_expected) < 1e-9, f"{key} {fold}: outputs and failures do not add up to the expected windows"
        cells += [n(r.n_expected), fmt_route(r.route_ok), fmt_metres(r.ade_median), fmt_noout(r.n_fail, r.n_expected)]
        if key in LEARNED_KEYS.values():                    # a learned row is the mean of the per-seed statistics; the shell names the count
            assert r.n_seeds == N_SEEDS, f"{key} {fold}: {r.n_seeds} seeds in main_board.csv, the table note says {N_SEEDS}"
    return cells, proto


def board_plain(t):
    """key -> description of each board row in plain words (for the macro catalogue)."""
    out, parent = {}, {"lineage": "Map particle filter, ", "pf_gru": "Map particle filter, ", "pf_resid": "Map particle filter, "}
    for _, key, label, signals in BOARD:
        _, proto = board_cells(t, key)
        a, m, h = proto.split("-")
        name = re.sub(r"~?\\cite\{[^}]*\}", "", label).replace(r"\quad ", "")
        access = {"delayed": "positions fixed a few seconds later (scored as offline)"}.get(ACCESS_OVERRIDE.get(key), ACCESS[a])
        out[key] = (f"Main-board row {parent.get(key, '')}{name} ({signals}, {access}, "
                    f"{'with a road map' if m == 'M' else 'without a map'}, start heading {HEADING[h]})")
    return out


def main_board_rows():
    import icde_tables as T  # noqa: E402  (imported for MAIN only; never run as a program)
    req = {k: r for k, _, _, _, _, r, _ in T.MAIN}
    t = board_frame()
    assert len(BOARD) <= MAX_BOARD_ROWS and len({k for _, k, _, _ in BOARD}) == len(BOARD)
    ncol = 6 + 4 * len(FOLDS)
    lines = [f"% generated by scripts/kdd_tables_tex.py from {rel(MAIN_CSV)} (window {WIN}); do not edit",
             "% columns: method & signals & access & map & start heading & checked & then for test and for few-shot:"
             " windows expected & route recovered % & median ADE m & no output %"]
    marks, last = {}, None
    for group, key, label, signals in BOARD:
        assert req[key] in SIGNAL_REQ[signals], f"{key}: wording '{signals}' does not fit requirement {req[key]}"
        cells, proto = board_cells(t, key)
        a, m, h = proto.split("-")
        mark, src = checked_mark(key)
        if src:
            marks[key] = src
        if group != last:
            lines.append(rf"\kddtabgroup{{{ncol}}}{{{group}}}")
            last = group
        head = [label, signals, ACCESS_OVERRIDE.get(key, ACCESS[a]), MAP[m], HEADING[h], mark]
        lines.append(" & ".join(head + cells) + rf" \\ % key={key} protocol={proto}")
    notes = [learned_choice(), f"learned row: mean of the per-seed statistics of {N_SEEDS} training seeds (column n_seeds of main_board.csv)"]
    info = dict(rows=len(BOARD), columns=BOARD_COLUMNS, notes=notes + [f"checked mark, row {k}: {v}" for k, v in marks.items()])
    return "\n".join(lines) + "\n", info


# ---------------------------------------------------------------- selection table
SELECTION = [
    ("beam", "Offline beam"),
    ("selector", "Supervised selector"),
    ("agent", "LLM agent"),
    ("oracle", "Oracle"),
]
SELECTION_COLUMNS = [
    ("method", "label in this script (SELECTION); the row is the value of column row of agent_w05.csv given in the row comment"),
    ("route recovered % (test, few-shot)", "agent_w05.csv, column route_pct, no decimals"),
    ("interval of the route share (test, few-shot)", "agent_w05.csv, columns route_lo and route_hi, no decimals"),
    ("median ADE m (test, few-shot)", "agent_w05.csv, column ade_median, no decimals"),
    ("interval of the median ADE (test, few-shot)", "agent_w05.csv, columns ade_lo and ade_hi, no decimals"),
]


def selection_rows():
    t = pd.read_csv(AGENT_CSV)
    lines = [f"% generated by scripts/kdd_tables_tex.py from {rel(AGENT_CSV)} (the frozen study); do not edit",
             "% columns: method & then for test and for few-shot: route recovered % & its interval & median ADE m & its interval"]
    sizes = {}
    for key, label in SELECTION:
        cells = []
        for fold, _ in FOLDS:
            d = t[(t.row == key) & (t.fold == fold)]
            assert len(d) == 1, f"agent_w05.csv: {len(d)} rows for {key}, {fold}"
            r = d.iloc[0]
            sizes.setdefault(fold, set()).add(int(r.n))
            assert int(r.n_seeds) == (N_SEEDS if key == "agent" else 1), f"agent_w05.csv: {r.n_seeds} seeds behind row {key}, {fold}"
            cells += [f"{r.route_pct:.0f}", f"[{r.route_lo:.0f}, {r.route_hi:.0f}]", fmt_metres(r.ade_median), f"[{fmt_metres(r.ade_lo)}, {fmt_metres(r.ade_hi)}]"]
        lines.append(" & ".join([label] + cells) + rf" \\ % row={key}")
    assert all(len(v) == 1 for v in sizes.values()), f"the rows do not share one cohort: {sizes}"
    cohort = ", ".join(f"{lab} {next(iter(sizes[fold]))}" for fold, lab in FOLDS)
    info = dict(rows=len(SELECTION), columns=SELECTION_COLUMNS, notes=[f"windows behind every row (column n of agent_w05.csv): {cohort}",
                                                                      f"seeds pooled in the agent row (column n_seeds): {N_SEEDS}; one run for the other rows"])
    return "\n".join(lines) + "\n", info


# ---------------------------------------------------------------- dataset comparison
NS = r"\kddns"
HELD = "<held>"            # template of a cell whose YAML value is not printed, see HELD_REASON; prints \kddpendingcell
# (row id, YAML cell) -> why the value is held back. The value is kept out of the table until the YAML is revised.
# Empty since 2026-12-07: the OPD-II cell data_public was revised in the YAML from the authors' repository.
HELD_REASON = {}
# template of a public repository that carries no licence file (YAML value "... no licence file ..."; GitHub API: license
# null): available, licence not stated, printed with the legend of the table (n/s: not stated). Since 2026-12-07.
YES_LICENCE_NS = r"yes (licence \kddns)"
ATT, PUB = "attack_paper_evaluation_data", "public_datasets"
DATASET_GROUPS = {ATT: "Evaluation data of published attacks", PUB: "Public driving data with vehicle-bus signals"}
UNKNOWN = re.compile(r"^(unknown|not stated)\b", re.I)
DATASET_HEAD = ["data set or study", "traces or drives", "drivers", "vehicles", "extent", "bus signals", "position reference", "publicly available"]
# One entry per printed row: (section, id, subset name or None, label, citation keys, cells). A cell is
# (YAML cell, pattern, template): the pattern must match the YAML value and the template is filled with its groups
# (<1>, <2>, ...; <1:r0> rounds a number to no decimals), so every number in a cell is copied from the YAML value.
# pattern None prints the value as it stands. A value that starts with "unknown" or "not stated" prints \kddns whatever
# the pattern; the template \kddns is for a value that says so in other words (the pattern then holds those words).
# A cell given as None has no fact in the YAML and prints \kddpendingcell; so does a cell with the template HELD.
DATASETS = [
    (ATT, "dewri2013", None, "Dewri et al.", ["dewri2013inferring"], [
        ("n_traces", None, None),
        ("drivers", None, None),
        ("vehicles", None, None),
        ("extent", r"^(\d+) to (\d+) miles per trip$", "<1> to <2> mi per trip"),
        ("signals", r"speed .* logged by a commodity GPS tracker \(not read from the vehicle bus\)$", "none (speed from GPS tracker)"),
        ("reference_position", r"^GPS positions from the same tracker$", "GPS"),
        ("data_public", None, None)]),
    (ATT, "elastic_pathing_2017", "central New Jersey", "Elastic Pathing", ["gao2014elastic", "gao2017elastic"], [
        ("n_traces", r"^(\d+) traces$", "<1> traces (New Jersey)"),
        ("drivers", r"^(\d+) volunteers", "<1>"),
        ("vehicles", None, None),
        ("extent", r"^nearly (\d+) miles, about (\d+) hours$", "about <2> h and <1> mi"),
        ("signals", r"^speed at 1 Hz; OBD speedometer for two volunteers, speed derived from GPS positions for the others$", "speed (OBD or from GPS)"),
        ("reference_position", None, None),
        ("data_public", None, None)]),
    (ATT, "elastic_pathing_2017", "Seattle", "Elastic Pathing", ["gao2014elastic", "gao2017elastic"], [
        ("n_traces", r"^(\d+) traces$", "<1> traces (Seattle)"),
        ("drivers", r"^(\d+) volunteers", "<1>"),
        ("vehicles", None, None),
        ("extent", r"^(\d+) miles$", "<1> mi"),
        ("signals", r"^speed derived from GPS positions \(no vehicle bus signal\)$", "none (speed from GPS)"),
        ("reference_position", r"^GPS \(", "GPS"),
        ("data_public", r"^third-party GPS dataset .* the extracted driving traces are not stated to be released$", NS)]),
    (ATT, "elastic_pathing_2017", "identical route (new in the 2017 paper)", "Elastic Pathing", ["gao2017elastic"], [
        ("n_traces", r"^(\d+) traces on route A \(\d+ valid\) and (\d+) traces on route B$", "<1> and <2> traces (two routes)"),
        ("drivers", r"^(\d+) participants$", "<1>"),
        ("vehicles", r"^(\d+) \(", "<1>"),
        ("extent", r"^route A ([\d.]+) miles, route B ([\d.]+) miles$", "routes of <1> and <2> mi"),
        ("signals", r"^speed at 1 Hz through an OBD-II connector and a smartphone$", "speed (OBD-II)"),
        ("reference_position", None, None),
        ("data_public", None, None)]),
    (ATT, "spy2020", None, "SPy", ["pese2020spy"], [
        ("n_traces", None, None),
        ("drivers", None, None),
        ("vehicles", r"^(\d+) vehicle models", "<1> models"),
        ("extent", r"median ([\d.]+) mi,", "median <1> mi per trip"),
        ("signals", r"^steering wheel angle at 10 Hz is the attack input; the OpenXC logs also hold vehicle speed and accelerator pedal", "steering, speed, accelerator"),
        ("reference_position", r"^GPS at 1 Hz from the same logs$", "GPS"),
        ("data_public", None, None)]),
    (ATT, "opd2", None, "OPD-II", ["bianchi2025opd"], [
        ("n_traces", r"^(\d+) tracks in the published version", "<1> tracks"),
        ("drivers", None, None),
        ("vehicles", r"^(\d+) cars", "<1>"),
        ("extent", r"^([\d.]+) km for the (\d+) trips of the arXiv version", "<1> km (<2> trips)"),
        ("signals", r"^steering wheel angle from reverse-engineered CAN frames and vehicle speed from OBD-II requests$", "steering, speed (OBD-II)"),
        ("reference_position", r"^smartphone GPS track$", "smartphone GPS"),
        ("data_public", r"^yes: code, \d+ CAN logs and \d+ GPX ground-truth tracks in the authors' public GitHub repository \(no licence file\);", YES_LICENCE_NS)]),
    (ATT, "can_trace", None, "CAN-Trace", ["lin2025cantrace"], [
        ("n_traces", r"^(\d+) driving trajectories$", "<1> trajectories"),
        ("drivers", None, None),
        ("vehicles", r"^(\d+) cars", "<1>"),
        ("extent", r"^(\d+) to (\d+) graph nodes per trajectory, .* total distance unknown$", "<1> to <2> graph nodes each"),
        ("signals", r"^vehicle speed and accelerator pedal position at 10 Hz through the OBD-II port$", "speed, accelerator (OBD-II)"),
        ("reference_position", None, None),
        ("data_public", None, None)]),
    (ATT, "macrotracking", None, "MacroTracking", ["gazdag2023privacy"], [
        ("n_traces", r"^(\d+) macrotracking test cases", "<1> test cases"),
        ("drivers", None, None),
        ("vehicles", r"^(\d+) \(", "<1>"),
        ("extent", r"^([\d.]+) to ([\d.]+) m travelled per macrotracking test case", "<1:r0> to <2:r0> m per case"),
        ("signals", r"^speed and steering wheel position, extracted from raw CAN messages", "speed, steering position"),
        ("reference_position", None, None),
        ("data_public", r"^code public in two repositories \(GPL-3\.0\) with sample traces only", "code, samples")]),
    (PUB, "comma2k19", None, "comma2k19", ["schafer2018commute"], [
        ("size", r"; (\d+) one-minute segments$", "<1> one-minute segments"),
        ("drivers", None, None),
        ("vehicles", r"^(\d+) \(", "<1>"),
        ("size", r"^over (\d+) hours;", "over <1> h"),
        ("bus_signals", r"^all CAN messages logged raw; steering angle, wheel speeds, vehicle speed and radar parsed$", "raw CAN; steering, speeds parsed"),
        ("gnss", r"^yes: raw GNSS measurements and receiver fixes", "GNSS"),
        ("access_terms", r"^open download, MIT licence in the repository$", "yes (MIT)")]),
    (PUB, "io_vnbd", None, "IO-VNBD, bus data", ["onyekpe2021iovnbd"], [
        ("n_sets", r"^(\d+) vehicle bus \(V-\) data sets listed in the appendix tables; .*the count is of sets, not drives$", "<1> bus sets"),
        ("drivers", r"the vehicle bus \(V-\) sets come from (\d+) drivers", "<1>"),
        ("vehicles", r"^(\d+) with bus data", "<1>"),
        ("size", r"^about (\d+) h and ([\d,]+) km of vehicle bus data;", "about <1> h, <2> km"),
        ("bus_signals", r"including steering angle, four wheel speeds, yaw rate, indicated vehicle speed, brake pressure and accelerator pedal position$",
         "speed, steering, yaw rate, pedals"),
        ("gnss", r"^yes: GPS latitude, longitude, velocity and heading", "GPS"),
        ("access_terms", r"^open download from a public repository; .* the repository has no licence file$", YES_LICENCE_NS)]),
    (PUB, "a2d2", None, "A2D2", ["geyer2020a2d2"], [
        ("size", r"in three recordings;", "three recordings"),
        ("drivers", None, None),
        ("vehicles", r"^(\d+) \(", "<1>"),
        ("size", r"; hours unknown$", NS),
        ("bus_signals", r"^speed, acceleration, angular velocity, steering wheel angle, throttle, brake pressure, pitch and roll$",
         "speed, steering, throttle, brake"),
        ("gnss", r"^yes: GPS coordinates are part of the bus data$", "GPS"),
        ("access_terms", r"^open download, (CC BY-ND) [\d.]+$", "yes (<1>)")]),
    (PUB, "nuscenes_can", None, "nuScenes, CAN bus", ["caesar2020nuscenes"], [
        ("size", r"^(\d+) scenes of (\d+) s each,", "<1> scenes of <2> s"),
        ("drivers", None, None),
        ("vehicles", r"^(\d+) \(", "<1>"),
        ("size", r"selected from \d+ logs with (\d+) h of driving$", "selected from <1> h"),
        ("bus_signals", r"^steering angle \(100 Hz\), wheel speeds \(100 Hz\), vehicle speed, yaw rate, throttle and brake \(2 Hz\)",
         "speed, steering, yaw rate, pedals"),
        ("gnss", r"^no GNSS positions in the two sources; the vehicle position is a lidar and map based pose", "lidar, map pose"),
        ("access_terms", r"^CC BY-NC-SA [\d.]+ \(non-commercial research use\)", "non-commercial")]),
    (PUB, "honda_hdd", None, "Honda HDD", ["ramanishka2018hdd"], [
        ("size", r"; (\d+) sessions of", "<1> sessions"),
        ("drivers", None, None),
        ("vehicles", r"^(\d+) instrumented vehicle", "<1>"),
        ("size", r"^(\d+) hours;", "<1> h"),
        ("bus_signals", r"^throttle angle, brake pressure, steering angle, yaw rate and speed at 100 Hz$", "speed, steering, yaw rate, pedals"),
        ("gnss", r"^yes: differential GPS with an inertial unit", "differential GPS"),
        ("access_terms", r"^individual request; university affiliation required; non-commercial use$", "on request")]),
]
# YAML rows that are not printed as a row of their own, and why
MERGED = {"elastic_pathing_2014": "the same New Jersey and Seattle data as elastic_pathing_2017 (YAML cell same_data_as_2017); cited in those two rows"}
# the last row: this paper. Every count is a macro; no number is typed. The last cell is the owner's (access terms).
CANTRAJ_ROW = [r"\textbf{CANTraj} (this paper)", r"\NReleaseDrives{} drives", r"\NReleaseDrivers{}", r"\DsReleaseBrands{} brands",
               r"\NReleaseHours{}\,h, \DsReleaseTrackKm{}\,km", "speed, steering, pedal flags", "GNSS", r"\owneraccesscell"]
CANTRAJ_SOURCES = ["label", r"\NReleaseDrives (macros_numbers.tex)", r"\NReleaseDrivers (macros_numbers.tex)",
                   r"\DsReleaseBrands (macros_kdd.tex: release, n_brands)", r"\NReleaseHours (macros_numbers.tex), \DsReleaseTrackKm (macros_kdd.tex: release, km_track)",
                   r"wording in this script; the signals whose share of valid drives is given by \DsReleaseShareValidSpeed, ...Steer and ...PedalFlags",
                   "wording in this script", "owner cell: access terms are written by the owner (\\owneraccesscell)"]


def load_datasets():
    with open(DATASETS_YAML) as f:
        return yaml.safe_load(f)


def yaml_cell(y, section, rid, subset, cell):
    """The 'value' string of one YAML cell."""
    row = next(r for r in y[section] if r["id"] == rid)
    cells = row["cells"] if subset is None else next(s for s in row["subsets"] if s["name"] == subset)["cells"]
    assert cell in cells, f"{rid}{'/' + subset if subset else ''}: no cell '{cell}' in the YAML"
    v = cells[cell]["value"]
    assert isinstance(v, str) and v.strip(), f"{rid}: empty value in cell {cell}"
    return v


def fill(template, m):
    """Template with <k> or <k:r0> replaced by group k of the match."""
    def sub(mm):
        g = m.group(int(mm.group(1)))
        assert g is not None
        return f"{float(g.replace(',', '')):.0f}" if mm.group(2) else g
    return re.sub(r"<(\d+)(:r0)?>", sub, template)


def tex(s):
    """Plain text of a third-party cell as LaTeX: a number and its unit stay together."""
    assert not re.search(r"[\\{}$&#_%^~]", s.replace(NS, "")), f"character that needs escaping in a cell: {s!r}"
    return re.sub(r"(?<=\d) (?=(h|km|mi|m|s)\b)", r"\\,", s)


def dataset_cell(y, section, rid, subset, spec):
    """(LaTeX cell, YAML cell name, YAML value) of one third-party cell."""
    if spec is None:
        return r"\kddpendingcell{count}", None, None
    cell, pattern, template = spec
    v = yaml_cell(y, section, rid, subset, cell)
    if UNKNOWN.match(v):
        return NS, cell, v
    if pattern is None:
        return tex(v), cell, v
    m = re.search(pattern, v)
    assert m, f"{rid}{'/' + subset if subset else ''}, cell {cell}: the YAML value no longer matches the pattern of this script\n  value:   {v}\n  pattern: {pattern}"
    if template == HELD:
        assert (rid, cell) in HELD_REASON, f"{rid}, cell {cell}: held back without a reason"
        return r"\kddpendingcell{?}", cell + " (held)", v
    return tex(fill(template, m)), cell, v


def no_bus_signal(row):
    """A public data set whose bus-signal cell says there is none."""
    return row["cells"]["bus_signals"]["value"].lower().startswith("none")


def datasets_rows():
    y = load_datasets()
    printed = {rid for _, rid, _, _, _, _ in DATASETS}
    left_out = {r["id"]: "no vehicle-bus signal (YAML cell bus_signals starts with 'none')" for r in y[PUB] if no_bus_signal(r)}
    assert not (printed & set(left_out)), f"a row without bus signal is printed: {printed & set(left_out)}"
    for section in (ATT, PUB):
        for r in y[section]:
            assert r["id"] in printed or r["id"] in MERGED or r["id"] in left_out, f"YAML row {r['id']} is neither printed, merged nor left out by a rule"
    bib = {r["id"]: r["bibkey"] for s in (ATT, PUB) for r in y[s]}
    lines = [f"% generated by scripts/kdd_tables_tex.py from {rel(DATASETS_YAML)}; do not edit",
             "% columns: " + " & ".join(DATASET_HEAD),
             r"% \kddns: the YAML value of the cell is unknown or not stated; \kddpendingcell: the YAML holds no fact for the cell;"
             r" \owneraccesscell: written by the owner"]
    last, pending, held, n_ns = None, [], [], 0
    for section, rid, subset, label, keys, cells in DATASETS:
        assert bib[rid] in keys, f"{rid}: the YAML citation key {bib[rid]} is not among the keys of the row"
        assert len(cells) == len(DATASET_HEAD) - 1
        if section != last:
            lines.append(rf"\kddtabgroup{{{len(DATASET_HEAD)}}}{{{DATASET_GROUPS[section]}}}")
            last = section
        out, src = [], []
        for head, spec in zip(DATASET_HEAD[1:], cells):
            c, name, _ = dataset_cell(y, section, rid, subset, spec)
            out.append(c)
            src.append(name or "none")
            n_ns += c == NS
            if name is None:
                pending.append(f"{label}, column '{head}'")
            elif name.endswith(" (held)"):
                held.append(f"{label}, column '{head}': {HELD_REASON[(rid, name[:-len(' (held)')])]}")
        lines.append(" & ".join([rf"{label}~\cite{{{','.join(keys)}}}"] + out) + rf" \\ % {rid}{' / ' + subset if subset else ''}: {', '.join(src)}")
    lines.append(r"\kddtabsep")
    assert not any(re.search(r"\d", re.sub(r"\\[A-Za-z]+", "", c)) for c in CANTRAJ_ROW), "a typed number in the row of this paper"
    lines.append(" & ".join(CANTRAJ_ROW) + r" \\ % this paper: macros only")
    columns = [(DATASET_HEAD[0], "label in this script and the citation key(s) of the YAML row (field bibkey; Elastic Pathing rows also cite the 2014 paper)")]
    yaml_cells = {ATT: ["n_traces", "drivers", "vehicles", "extent", "signals", "reference_position", "data_public"],
                  PUB: ["size (count part; IO-VNBD: n_sets)", "drivers", "vehicles", "size (extent part)", "bus_signals", "gnss", "access_terms"]}
    for i, head in enumerate(DATASET_HEAD[1:]):
        columns.append((head, f"YAML cell {yaml_cells[ATT][i]} (attack rows), {yaml_cells[PUB][i]} (public data sets); this paper: {CANTRAJ_SOURCES[i + 1]}"))
    notes = [f"third-party rows {len(DATASETS)}, rows of this paper 1; cells printed as not stated: {n_ns}"]
    notes += [f"YAML row not printed: {k}: {v}" for k, v in {**MERGED, **left_out}.items()]
    notes += [f"cell without a fact in the YAML (prints a pending mark): {p}" for p in pending]
    notes += [f"cell held back (prints a pending mark): {h}" for h in held]
    info = dict(rows=len(DATASETS) + 1, columns=columns, notes=notes)
    return "\n".join(lines) + "\n", info


# ---------------------------------------------------------------- start-prior experiment E1 (Appendix F; added 2026-12-08)
# Rows of the two result tables of E1, from the summary tables that scripts/kdd_start_tables.py wrote for run kdd_start
# (read only here). Shares in per cent with one decimal; a window without output counts as not recovered and never locked.
SP_TABLES = os.path.join(paths.REPORTS, "kdd", "tables")
SP_W05_CSV = os.path.join(SP_TABLES, "start_prior_w05.csv")
SP_W15_CSV = os.path.join(SP_TABLES, "start_prior_w15.csv")
SP_FOLDS = (("test", "test"), ("few_shot_heldout", "few-shot"), ("both", "pooled"))
SP_RADIUS_LABEL = {250: r"250\,m", 1000: r"1\,km", 2500: r"2.5\,km", 5000: r"5\,km"}      # the registered radii (labels, not results)
SP_EXACT_LABEL = {"per_edge": "exact, per-edge (v1.1)", "vectorised": "exact, vectorised", "beam": "exact"}
# (group title, decoder of the exact start with the vectorised advance or None, decoder of the disc rows and of the exact start
# with the per-edge advance of benchmark v1.1)
SP_W05_GROUPS = [("Filter, lineage read-out, speed and steering (Route and Start: primary outcome 1)", "pf_lineage_vec0", "pf_lineage"),
                 ("Filter, online read-out, speed and steering", "pf_online_vec0", "pf_online"),
                 ("Filter, lineage read-out, speed only", "pf_speed_lineage_vec0", "pf_speed_lineage"),
                 ("Beam, speed and steering", None, "beam")]
SP_W05_COLS = ("route_ok", "start_within_100", "end_within_100", "end_within_500")
# fifteen-minute cohort, filter with speed and steering: the online read-out carries primary outcome 2 (the lock curve, whose
# end point is the column Locked); the lineage read-out on this cohort is a registered secondary outcome
SP_W15_GROUPS = [("Online read-out (Locked: primary outcome 2 at the end)", "pf_online_vec0", "pf_online"),
                 ("Lineage read-out (secondary)", "pf_lineage_vec0", "pf_lineage")]
SP_W15_NCOL = 7


def fmt_share1(v):
    """A share of E1 in per cent with one decimal (the format of the SpRes macros)."""
    return f"{100 * float(v):.1f}"


def sp_table(path):
    """A summary table of E1, every row complete (amendment A7 of the registration) and, within a group, on the same windows."""
    t = pd.read_csv(path)
    assert t.complete.astype(str).eq("True").all() and t.partial.astype(str).eq("False").all(), f"{rel(path)}: a row is incomplete"
    assert (t[["n_not_attempted", "n_ref_missing"]].astype(float) == 0).all().all(), f"{rel(path)}: a cohort window was not attempted"
    for fold, d in t.groupby("fold"):
        assert d.n.nunique() == 1, f"{rel(path)}: the rows of {fold} are not on the same windows"
    return t


def sp_cell_row(t, fold, decoder, radius):
    d = t[(t.fold == fold) & (t.decoder == decoder) & (t.radius_m == radius)]
    assert len(d) == 1, f"{len(d)} rows for {fold}, {decoder}, radius {radius}"
    return d.iloc[0]


def sp_decoder_rows(t, vec, dec):
    """(label, decoder, radius) of one decoder: the exact start with the per-edge advance and with the vectorised advance
    (the beam: its exact start), then every radius the decoder ran at, ascending."""
    rows = [(SP_EXACT_LABEL["per_edge"], dec, 0), (SP_EXACT_LABEL["vectorised"], vec, 0)] if vec else [(SP_EXACT_LABEL["beam"], dec, 0)]
    for r in sorted(set(t[(t.decoder == dec) & (t.radius_m > 0)].radius_m)):
        assert r in SP_RADIUS_LABEL, f"radius {r} is not a registered radius"
        rows.append((SP_RADIUS_LABEL[r], dec, int(r)))
    if vec:
        assert sp_cell_row(t, "both", vec, 0).advance == "vectorised" and sp_cell_row(t, "both", dec, 0).advance == "per_edge"
    return rows


def start_prior_w05_rows():
    t = sp_table(SP_W05_CSV)
    ncol = 1 + len(SP_FOLDS) * len(SP_W05_COLS)
    lines = [f"% generated by scripts/kdd_tables_tex.py from {rel(SP_W05_CSV)} (run kdd_start); do not edit",
             "% columns: radius & then for test, few-shot and pooled: route recovered % & start within 100 m % & end within 100 m % & end within 500 m %"]
    printed = set()
    for title, vec, dec in SP_W05_GROUPS:
        lines.append(rf"\kddtabgroup{{{ncol}}}{{{title}}}")
        for label, decoder, radius in sp_decoder_rows(t, vec, dec):
            cells = [fmt_share1(sp_cell_row(t, fold, decoder, radius)[col]) for fold, _ in SP_FOLDS for col in SP_W05_COLS]
            lines.append(" & ".join([label] + cells) + rf" \\ % decoder={decoder} radius_m={radius}")
            printed.add((decoder, radius))
    missing = {(d, int(r)) for d, r in zip(t.decoder, t.radius_m)} - printed
    assert not missing, f"rows of {rel(SP_W05_CSV)} that the table does not print: {sorted(missing)}"
    columns = [("radius", "label in this script (the registered radius, or the exact start with its advance)")]
    columns += [(f"{col} ({lab})", f"{rel(SP_W05_CSV)}, column {col} of fold {fold}, times 100, one decimal") for fold, lab in SP_FOLDS for col in SP_W05_COLS]
    info = dict(rows=len(printed), columns=columns, notes=["windows per row (column n): " + ", ".join(f"{lab} {int(t[t.fold == fold].n.iloc[0])}" for fold, lab in SP_FOLDS)])
    return "\n".join(lines) + "\n", info


def fmt_seconds(x):
    """A median time in whole seconds; infinite when more than half of the windows never reach the event."""
    return r"$\infty$" if not np.isfinite(float(x)) else n(float(x))


def start_prior_w15_rows():
    t = sp_table(SP_W15_CSV)
    lines = [f"% generated by scripts/kdd_tables_tex.py from {rel(SP_W15_CSV)} (run kdd_start); do not edit",
             "% columns: radius & locked within 100 m by the end % (test, few-shot, pooled with its 95 % interval)"
             " & pooled: route recovered % & acquired within 100 m % & median acquisition time s"]
    n_rows = 0
    for title, vec, dec in SP_W15_GROUPS:
        lines.append(rf"\kddtabgroup{{{SP_W15_NCOL}}}{{{title}}}")
        for label, decoder, radius in sp_decoder_rows(t, vec, dec):
            r = {fold: sp_cell_row(t, fold, decoder, radius) for fold, _ in SP_FOLDS}
            b = r["both"]
            cells = [fmt_share1(r["test"].locked100), fmt_share1(r["few_shot_heldout"].locked100),
                     rf"{fmt_share1(b.locked100)} \ci{{[{fmt_share1(b.locked100_lo)}, {fmt_share1(b.locked100_hi)}]}}",
                     fmt_share1(b.route_ok), fmt_share1(b.acquired100), fmt_seconds(b.acq100_s_median)]
            assert len(cells) == SP_W15_NCOL - 1
            lines.append(" & ".join([label] + cells) + rf" \\ % decoder={decoder} radius_m={radius}")
            n_rows += 1
    columns = [("radius", "label in this script"),
               ("locked within 100 m (test, few-shot, pooled)", f"{rel(SP_W15_CSV)}, column locked100 (pooled: with locked100_lo and locked100_hi), times 100"),
               ("route recovered (pooled)", "column route_ok of fold both, times 100"), ("acquired within 100 m (pooled)", "column acquired100 of fold both, times 100"),
               ("median acquisition time (pooled)", "column acq100_s_median of fold both, whole seconds, infinite when more than half never acquire")]
    notes = ["decoders: " + "; ".join(f"{vec} (exact start, vectorised advance) and {dec}" for _, vec, dec in SP_W15_GROUPS)
             + "; filter with speed and steering only (the speed-only filter and the beam of this cohort are in the CSV)"]
    return "\n".join(lines) + "\n", dict(rows=n_rows, columns=columns, notes=notes)


# ---------------------------------------------------------------- assembly
FILES = [("main_board_rows.tex", main_board_rows), ("selection_rows.tex", selection_rows), ("datasets_rows.tex", datasets_rows),
         ("start_prior_w05_rows.tex", start_prior_w05_rows), ("start_prior_w15_rows.tex", start_prior_w15_rows)]
FORBIDDEN = re.compile(r"driver_\d|drive_\d|\b[0-9a-f]{16}\b|/(?:home|data)/|\bdevice\b|–|—", re.I)


def build():
    """name -> (text, info) of every generated file."""
    out = {}
    for name, fn in FILES:
        text, info = fn()
        bad = FORBIDDEN.search(text)
        assert not bad, f"{name}: forbidden token {bad.group(0)!r}"
        out[name] = (text, info)
    macros = set(read_macros(os.path.join(PAPER, "macros_numbers.tex")))
    kdd = os.path.join(PAPER, "macros_kdd.tex")
    if os.path.exists(kdd):
        macros |= set(read_macros(kdd))
    for name in re.findall(r"\\((?:N|Ds)[A-Za-z]+)", out["datasets_rows.tex"][0]):
        assert name in macros, (f"datasets_rows.tex uses \\{name}, which neither macros_numbers.tex nor macros_kdd.tex defines "
                                "(run scripts/kdd_macros.py first when macros_kdd.tex is missing)")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true", help="compare with the files on disk and write nothing")
    a = ap.parse_args()
    out = build()
    stale = []
    if not a.check:
        os.makedirs(GEN, exist_ok=True)
    for name, (text, info) in out.items():
        p = os.path.join(GEN, name)
        if a.check:
            same = os.path.exists(p) and open(p).read() == text
            stale += [] if same else [name]
            print(f"{rel(p)}: {info['rows']} rows, {'up to date' if same else 'OUT OF DATE'}")
        else:
            with open(p, "w") as f:
                f.write(text)
            print(f"{rel(p)}: {info['rows']} rows")
        for head, src in info["columns"]:
            print(f"    {head}: {src}")
        for note in info["notes"]:
            print(f"    note: {note}")
    if a.check and stale:
        sys.exit(1)


if __name__ == "__main__":
    main()
