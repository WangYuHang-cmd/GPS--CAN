#!/usr/bin/env python3
"""Number checks of the KDD paper. Reads only; writes nothing.

  (a) every number of paper_kdd/tables/gen/*.tex is derived again from its source and compared:
        start_prior_w05_rows.tex, start_prior_w15_rows.tex (added 2026-12-08)  against reports/kdd/tables/start_prior_w05.csv
                             and start_prior_w15.csv (the tables of the start-prior experiment E1): every share, the pooled
                             interval of the locked share and the median acquisition time; the row label against the radius
                             and the advance of its CSV row, the group title against the decoder (and which group it calls
                             primary), every CSV row printed once (fifteen-minute table: every row of the filter with steering);
        main_board_rows.tex  against reports/icde/tables/main_board.csv (five-minute rows): windows expected, route
                             share, median ADE, no-output share, and the words for access, map, start heading and the
                             method against the protocol and label columns of the CSV; the mark "checked" against the
                             author-sample tables under reports/icde/;
        selection_rows.tex   against reports/icde/tables/agent_w05.csv: route share and median ADE with their intervals;
        datasets_rows.tex    against reports/kdd/dataset_comparison.yaml: every number of a third-party cell must stand
                             in the YAML value of that cell, a cell printed as not stated must be unknown in the YAML,
                             a cell prints "licence \\kddns" exactly when its YAML value says there is no licence,
                             the citation key must be the key of the YAML row; the row of this paper must hold macros
                             only, each defined in macros_numbers.tex or macros_kdd.tex.
      The parsing and the comparison below do not use the formatting code of scripts/kdd_tables_tex.py: a printed
      number passes when it is the source value rounded to the printed precision. In addition the three files are
      generated again in memory and compared byte for byte with the files on disk.
      Appendix tables (added 2026-12-07): every file of paper_kdd/appendix/tables/*.tex is generated again in memory
      by the table functions of scripts/build_supplementary.py (from reports/icde/tables/*.csv; its write() is replaced
      by a capture for the call, so nothing is written and its main block is never run). Every number of the file
      (cells, caption, notes, in reading order, with its sign) must equal the number of the fresh text, and the whole
      text must equal the fresh text once the known differences of KNOWN_WORDING (float placement and two caption
      words of the copied files) are applied to the file: a flipped sign, a swapped label or any other edited word
      fails. A file without a generator, or a generated table without a file, is a failure too.
  (b) paper_kdd/macros_kdd.tex and paper_kdd/MACROS_KDD.md are generated again in memory (scripts/kdd_macros.py) and
      compared byte for byte with the files on disk.
  (c) a listing for the writer, never a failure: literal numbers that look like results (a number followed by a per cent
      sign, m, km, m/s, km/h, s or points, outside comments) in paper_kdd/sections/*.tex, paper_kdd/tables/*.tex (not
      tables/gen/), paper_kdd/appendix/*.tex and paper_kdd/appendix/tables/*.tex (generated, checked in (a)), with file
      and line, and per table file the count of cells that hold nothing but a typed number. Most hits in the appendix
      prose are definitions (thresholds, radii, levels); a hit that is a result belongs in a macro. The prose of the
      body and of the appendix is listed only: a typed result number there never fails the run, so read the listing
      (--list) after an edit of the prose.

Exit status: 1 when a check of (a) or (b) fails, 0 otherwise (the listing (c) never changes it).

    python scripts/kdd_check_numbers.py              all three parts; (c) as counts per file
    python scripts/kdd_check_numbers.py --list       (c) with every line
    python scripts/kdd_check_numbers.py --cells      also print every third-party cell of the dataset table next to its YAML value
"""
import argparse
import glob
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

PAPER = os.path.join(paths.GPS_DIR, "paper_kdd")
GEN = os.path.join(PAPER, "tables", "gen")
APPENDIX_TABLES = os.path.join(PAPER, "appendix", "tables")
# the table functions of scripts/build_supplementary.py, in the order of its main block (each writes one or more files)
SUPP_FUNCTIONS = ("main_board", "cohort", "signal", "topk", "robustness", "cost", "confidence", "complementarity", "strata", "agent", "prompt_listing")
ICDE = os.path.join(paths.REPORTS, "icde")
MAIN_CSV = os.path.join(ICDE, "tables", "main_board.csv")
AGENT_CSV = os.path.join(ICDE, "tables", "agent_w05.csv")
DATASETS_YAML = os.path.join(paths.REPORTS, "kdd", "dataset_comparison.yaml")
FOLDS = ("test", "few_shot_heldout")
EPS = 1e-9
# rows of the main board whose re-implementation was run against the authors' code: stem prefix -> table of that check
AUTHOR_SAMPLES = {"macrotracking": "macrotracking_author_sample.csv", "opd2": "opd2_author_samples.csv"}
MAX_BOARD_ROWS = 15


def rel(p):
    return os.path.relpath(p, paths.GPS_DIR)


class Report:
    def __init__(self):
        self.failures, self.n = [], 0

    def check(self, ok, what):
        self.n += 1
        if not ok:
            self.failures.append(what)

    def close(self, x, target, half, what):
        """x is target rounded to a precision with half-unit `half`."""
        self.check(np.isfinite(target) and abs(x - target) <= half + EPS, f"{what}: printed {x}, source {target}")


def rows_of(path):
    """[(cells, comment)] of the data rows of a generated file (comment lines and group or rule macros skipped)."""
    out = []
    with open(path) as f:
        for line in f.read().splitlines():
            if not line.strip() or line.startswith("%") or re.match(r"\\kddtab(group|sep)\b", line):
                continue
            m = re.fullmatch(r"(.*) \\\\ % (.*)", line)
            assert m, f"{rel(path)}: not a data row: {line[:80]}"
            out.append(([c.strip() for c in m.group(1).split(" & ")], m.group(2)))
    return out


def number(s):
    """A printed number: thousands separators removed."""
    return float(s.replace("{,}", "").replace(",", ""))


# ---------------------------------------------------------------- (a) main board
def check_main_board(rep):
    path = os.path.join(GEN, "main_board_rows.tex")
    t = pd.read_csv(MAIN_CSV)
    t = t[t.win == "w05"]
    rows = rows_of(path)
    rep.check(0 < len(rows) <= MAX_BOARD_ROWS, f"main board: {len(rows)} rows (at most {MAX_BOARD_ROWS})")
    keys, cells_checked = [], 0
    for cells, comment in rows:
        m = re.fullmatch(r"key=(\w+) protocol=([\w-]+)", comment)
        assert m and len(cells) == 14, f"main board: unexpected row: {comment}"
        key, proto = m.groups()
        keys.append(key)
        label, signals, access, has_map, heading, mark = cells[:6]
        for i, fold in enumerate(FOLDS):
            d = t[(t.key == key) & (t.fold == fold)]
            rep.check(len(d) == 1, f"main board {key} {fold}: {len(d)} rows in main_board.csv")
            if len(d) != 1:
                continue
            r = d.iloc[0]
            n_txt, route, ade, noout = cells[6 + 4 * i: 10 + 4 * i]
            what = f"main board {key} {fold}"
            rep.check(r.protocol == proto, f"{what}: protocol {proto} in the row comment, {r.protocol} in the CSV")
            rep.check(abs(r.n_output + r.n_fail - r.n_expected) < EPS, f"{what}: outputs and failures do not add up to the expected windows")
            rep.check(number(n_txt) == r.n_expected, f"{what}: windows printed {n_txt}, source {r.n_expected}")
            rep.close(number(route), 100 * r.route_ok, 0.5, f"{what}: route share")
            if ade == r"$\infty$":
                rep.check(not np.isfinite(r.ade_median), f"{what}: ADE printed infinite, source {r.ade_median}")
            else:
                rep.close(number(ade), r.ade_median, 0.5, f"{what}: median ADE")
            if noout == "0":
                rep.check(r.n_fail == 0, f"{what}: no output printed 0, source has {r.n_fail} failures")
            else:
                rep.check(r.n_fail > 0, f"{what}: no output printed {noout}, source has no failure")
                rep.close(number(noout), 100 * r.n_fail / r.n_expected, 0.05, f"{what}: no-output share")
            cells_checked += 4
        d = t[t.key == key]
        if not len(d):
            continue
        r = d.iloc[0]
        a, mp, h = r.protocol.split("-")
        stem, csv_label = str(r.stem), str(r.label).lower()
        delayed = stem.startswith("opd2") and "online" not in stem
        rep.check(access == ("delayed" if delayed else {"O": "online", "F": "offline"}[a]), f"main board {key}: access '{access}' against protocol {r.protocol}")
        rep.check(has_map == {"M": "yes", "N": "no"}[mp], f"main board {key}: map '{has_map}' against protocol {r.protocol}")
        rep.check(heading == {"Hp": "known", "Hm": "unknown"}[h], f"main board {key}: start heading '{heading}' against protocol {r.protocol}")
        want = [f for p, f in AUTHOR_SAMPLES.items() if stem.startswith(p)]
        has = bool(want) and os.path.exists(os.path.join(ICDE, want[0])) and len(pd.read_csv(os.path.join(ICDE, want[0]))) > 0
        rep.check((mark == r"\kddchecked") == has and mark in ("", r"\kddchecked"), f"main board {key}: mark '{mark}', author-sample table {'found' if has else 'not found'}")
        # the words of the row against the label of the CSV row
        name = re.sub(r"~?\\cite\{[^}]*\}", "", label).replace(r"\quad", "").strip().lower()
        if r"\cite" in label:
            rep.check(csv_label.startswith(name.split(",")[0]), f"main board {key}: label '{name}' against CSV label '{csv_label}'")
            rep.check(("area" in csv_label) == ("area prior" in name), f"main board {key}: area prior in '{name}' against CSV label '{csv_label}'")
        else:
            family = "dr" if " dr" in " " + csv_label else "pf" if "pf" in csv_label else "beam" if "beam" in csv_label else None
            said = ("dr" if "dead reckoning" in name else "beam" if "beam" in name else "pf" if "particle filter" in name or label.startswith(r"\quad") else None)
            rep.check(family is not None and family == said, f"main board {key}: label '{name}' against CSV label '{csv_label}'")
            rep.check(("lineage" in csv_label) == ("lineage" in name) and ("learned" in csv_label) == ("learned" in name),
                      f"main board {key}: variant in '{name}' against CSV label '{csv_label}'")
        sig = {"speed": lambda: "speed only" in csv_label or stem.endswith("__G1"), "speed + steering": lambda: stem.endswith("__G3") and not stem.startswith("spy"),
               "speed + pedal": lambda: stem.startswith("can_trace"), "steering": lambda: stem.startswith("spy")}
        rep.check(signals in sig and sig[signals](), f"main board {key}: signals '{signals}' against stem {stem}")
        cells_checked += 6
    rep.check(len(set(keys)) == len(keys), "main board: a key is printed twice")
    return f"{rel(path)}: {len(rows)} rows, {cells_checked} cells compared with {rel(MAIN_CSV)}"


# ---------------------------------------------------------------- (a) selection
def check_selection(rep):
    path = os.path.join(GEN, "selection_rows.tex")
    t = pd.read_csv(AGENT_CSV)
    rows = rows_of(path)
    rep.check([c.split("=")[1] for _, c in rows] == ["beam", "selector", "agent", "oracle"], f"selection: rows {[c for _, c in rows]}")
    n_cells = 0
    for cells, comment in rows:
        key = comment.split("=")[1]
        assert len(cells) == 9, f"selection: unexpected row {comment}"
        for i, fold in enumerate(FOLDS):
            d = t[(t.row == key) & (t.fold == fold)]
            rep.check(len(d) == 1, f"selection {key} {fold}: {len(d)} rows in agent_w05.csv")
            if len(d) != 1:
                continue
            r = d.iloc[0]
            route, route_ci, ade, ade_ci = cells[1 + 4 * i: 5 + 4 * i]
            what = f"selection {key} {fold}"
            rep.close(number(route), r.route_pct, 0.5, f"{what}: route share")
            rep.close(number(ade), r.ade_median, 0.5, f"{what}: median ADE")
            for txt, lo, hi, name in ((route_ci, r.route_lo, r.route_hi, "route interval"), (ade_ci, r.ade_lo, r.ade_hi, "ADE interval")):
                m = re.fullmatch(r"\[([\d{},]+), ([\d{},]+)\]", txt)
                rep.check(bool(m), f"{what}: {name} '{txt}' is not an interval")
                if m:
                    rep.close(number(m.group(1)), lo, 0.5, f"{what}: {name}, lower bound")
                    rep.close(number(m.group(2)), hi, 0.5, f"{what}: {name}, upper bound")
            n_cells += 4
    return f"{rel(path)}: {len(rows)} rows, {n_cells} cells compared with {rel(AGENT_CSV)}"


# ---------------------------------------------------------------- (a) dataset comparison
def yaml_values(y):
    """(row id, subset or None) -> {cell: value}, and row id -> citation key."""
    cells, bib = {}, {}
    for section in ("attack_paper_evaluation_data", "public_datasets"):
        for row in y[section]:
            bib[row["id"]] = row["bibkey"]
            if "cells" in row:
                cells[(row["id"], None)] = {k: v["value"] for k, v in row["cells"].items()}
            for sub in row.get("subsets", []):
                cells[(row["id"], sub["name"])] = {k: v["value"] for k, v in sub["cells"].items()}
    return cells, bib


def numbers_in(text):
    return [float(x.replace(",", "")) for x in re.findall(r"\d[\d,]*(?:\.\d+)?", text)]


def check_datasets(rep, show):
    path = os.path.join(GEN, "datasets_rows.tex")
    with open(DATASETS_YAML) as f:
        cells_of, bib = yaml_values(yaml.safe_load(f))
    macros = set()
    for name in ("macros_numbers.tex", "macros_kdd.tex"):
        with open(os.path.join(PAPER, name)) as f:
            macros |= set(re.findall(r"^\\newcommand\{\\([A-Za-z]+)\}", f.read(), re.M))
    rows = rows_of(path)
    n_cells = n_ns = n_num = n_pending = 0
    listing = []
    for cells, comment in rows:
        assert len(cells) == 8, f"datasets: unexpected row {comment}"
        if comment.startswith("this paper"):
            for c in cells:
                rep.check(not re.search(r"\d", re.sub(r"\\[A-Za-z]+", "", c)), f"datasets, row of this paper: typed number in '{c}'")
                for name in re.findall(r"\\((?:N|Ds|Grp|Pos|Mb)[A-Za-z]+)", c):
                    rep.check(name in macros, f"datasets, row of this paper: \\{name} is not defined")
            continue
        m = re.fullmatch(r"(\w+)(?: / (.*?))?: (.*)", comment)
        assert m, f"datasets: unexpected row comment: {comment}"
        rid, subset, names = m.group(1), m.group(2), m.group(3).split(", ")
        vals = cells_of.get((rid, subset))
        rep.check(vals is not None, f"datasets {rid} / {subset}: no such row in the YAML")
        if vals is None:
            continue
        keys = re.search(r"\\cite\{([^}]*)\}", cells[0])
        rep.check(bool(keys) and bib[rid] in keys.group(1).split(","), f"datasets {rid}: citation key of the YAML ({bib[rid]}) is not cited in '{cells[0]}'")
        for cell, name in zip(cells[1:], names):
            n_cells += 1
            what = f"datasets {rid}{' / ' + subset if subset else ''}, cell {name}"
            if cell.startswith(r"\kddpendingcell"):
                # no YAML fact (name "none"), or a YAML value that the generator holds back and names in its run report
                rep.check(name == "none" or (name.endswith(" (held)") and name[:-len(" (held)")] in vals), f"{what}: pending mark without a reason")
                n_pending += 1
                continue
            rep.check(not name.endswith(" (held)"), f"{what}: marked as held back but printed")
            v = vals.get(name)
            rep.check(v is not None, f"{what}: no such cell in the YAML")
            if v is None:
                continue
            listing.append(f"    {rid}{' / ' + subset if subset else ''} | {name} | {cell} | {v}")
            if cell == r"\kddns":
                rep.check(bool(re.search(r"\b(unknown|not stated)\b", v, re.I)), f"{what}: printed as not stated, YAML value: {v}")
                n_ns += 1
                continue
            rep.check(not re.match(r"(unknown|not stated)\b", v, re.I), f"{what}: the YAML value is unknown but the cell prints '{cell}'")
            # a public repository without a licence file prints its licence as not stated, and only such a repository does
            no_licence = bool(re.search(r"\bno licen[cs]e\b", v, re.I))
            rep.check(no_licence == (r"licence \kddns" in cell), f"{what}: the cell '{cell}' and the YAML value disagree on the licence: {v}")
            have = numbers_in(v)
            for x in numbers_in(cell.replace(r"\,", " ")):
                n_num += 1
                rep.check(any(abs(x - h) < EPS or (x == round(x) and abs(x - h) <= 0.5 + EPS and h != round(h)) for h in have),
                          f"{what}: the number {x:g} is not in the YAML value: {v}")
    if show:
        print("  third-party cells: row | YAML cell | printed | YAML value")
        print("\n".join(listing))
    return (f"{rel(path)}: {len(rows)} rows, {n_cells} third-party cells compared with {rel(DATASETS_YAML)} "
            f"({n_num} numbers found in the YAML values, {n_ns} cells not stated, {n_pending} pending)")


# ---------------------------------------------------------------- (a) start-prior experiment E1 (added 2026-12-08)
SP_W05_CSV = os.path.join(paths.REPORTS, "kdd", "tables", "start_prior_w05.csv")
SP_W15_CSV = os.path.join(paths.REPORTS, "kdd", "tables", "start_prior_w15.csv")
SP_FOLDS = ("test", "few_shot_heldout", "both")


def sp_label_radius(label):
    """Radius in m named by a row label of the E1 tables: 0 for an exact start, otherwise the number and unit of the label."""
    if label.startswith("exact"):
        return 0
    m = re.fullmatch(r"([\d.]+)\\,(m|km)", label)
    assert m, f"E1 table: unexpected row label {label!r}"
    return round(float(m.group(1)) * (1000 if m.group(2) == "km" else 1))


def sp_label_fits(label, decoder, advance):
    """The words of an exact-start label against the decoder and the advance column of its CSV row."""
    if not label.startswith("exact"):
        return True
    if decoder == "beam":
        return label == "exact"
    return ("vectorised" in label) == (advance == "vectorised") and ("per-edge" in label) == (advance == "per_edge")


def sp_group_fits(title, decoder):
    """The group title of a row of the five-minute table against its decoder: the lineage read-out with steering is the
    only group that names primary outcome 1, and no group names primary outcome 2."""
    return (("lineage" in title) == ("lineage" in decoder) and ("online" in title) == ("online" in decoder)
            and ("speed only" in title) == ("speed" in decoder) and title.startswith("Beam") == (decoder == "beam")
            and ("primary outcome 1" in title) == decoder.startswith("pf_lineage") and "primary outcome 2" not in title)


SP_W15_DECODERS = ("pf_online", "pf_lineage")    # the fifteen-minute table prints the filter with steering, both read-outs


def sp_w15_group_fits(title, decoder):
    """The group title of a row of the fifteen-minute table against its decoder: the online read-out carries primary
    outcome 2 and is the only group that says so; the lineage read-out is called secondary; no group names outcome 1."""
    t = title.lower()
    online = decoder.startswith("pf_online")
    return (decoder.startswith(SP_W15_DECODERS) and ("online" in t) == online and ("lineage" in t) == (not online)
            and ("primary outcome 2" in t) == online and ("secondary" in t) == (not online) and "primary outcome 1" not in t)


def check_start_prior(rep):
    """start_prior_w05_rows.tex and start_prior_w15_rows.tex against the summary tables of E1: every share printed is the
    CSV value times 100 at one decimal, the row comment names the CSV row, the label names its radius (and, at the exact
    start, its advance), every row of the five-minute CSV is printed once, and the group title fits the decoder."""
    lines = []
    t = pd.read_csv(SP_W05_CSV)
    path = os.path.join(GEN, "start_prior_w05_rows.tex")
    title, seen, n_cells = None, [], 0
    for line in open(path).read().splitlines():
        g = re.fullmatch(r"\\kddtabgroup\{(\d+)\}\{(.*)\}", line)
        if g:
            title = g.group(2)
            rep.check(int(g.group(1)) == 13, f"{rel(path)}: group title spans {g.group(1)} columns")
            continue
        if not line.strip() or line.startswith("%"):
            continue
        m = re.fullmatch(r"(.*) \\\\ % decoder=(\w+) radius_m=(\d+)", line)
        rep.check(bool(m), f"{rel(path)}: not a data row: {line[:60]}")
        if not m:
            continue
        cells, dec, radius = [c.strip() for c in m.group(1).split(" & ")], m.group(2), int(m.group(3))
        seen.append((dec, radius))
        rep.check(len(cells) == 13, f"{rel(path)} {dec} {radius}: {len(cells)} cells")
        rep.check(title is not None and sp_group_fits(title, dec), f"{rel(path)} {dec} {radius}: group title '{title}'")
        rep.check(sp_label_radius(cells[0]) == radius, f"{rel(path)} {dec} {radius}: label '{cells[0]}'")
        for i, fold in enumerate(SP_FOLDS):
            d = t[(t.fold == fold) & (t.decoder == dec) & (t.radius_m == radius)]
            rep.check(len(d) == 1, f"{rel(path)}: {len(d)} rows of {dec}, {radius}, {fold} in the CSV")
            if len(d) != 1:
                continue
            r = d.iloc[0]
            rep.check(str(r.complete) == "True", f"{rel(path)} {dec} {radius} {fold}: incomplete CSV row")
            rep.check(sp_label_fits(cells[0], dec, str(r.advance)), f"{rel(path)} {dec} {radius}: label '{cells[0]}' against advance {r.advance}")
            for j, col in enumerate(("route_ok", "start_within_100", "end_within_100", "end_within_500")):
                txt = cells[1 + 4 * i + j] if len(cells) == 13 else "nan"
                rep.check(bool(re.fullmatch(r"\d+\.\d", txt)), f"{rel(path)} {dec} {radius} {fold} {col}: '{txt}' is not a share with one decimal")
                if re.fullmatch(r"\d+\.\d", txt):
                    rep.close(float(txt), 100 * float(r[col]), 0.05, f"{rel(path)} {dec} {radius} {fold} {col}")
                    n_cells += 1
    csv_rows = sorted({(d, int(x)) for d, x in zip(t.decoder, t.radius_m)})
    rep.check(sorted(seen) == csv_rows and len(seen) == len(set(seen)), f"{rel(path)}: printed rows {sorted(seen)} against the CSV rows {csv_rows}")
    lines.append(f"{rel(path)}: {len(seen)} rows, {n_cells} cells compared with {rel(SP_W05_CSV)}")
    t = pd.read_csv(SP_W15_CSV)
    path = os.path.join(GEN, "start_prior_w15_rows.tex")
    title, seen, n_cells = None, [], 0
    for line in open(path).read().splitlines():
        g = re.fullmatch(r"\\kddtabgroup\{(\d+)\}\{(.*)\}", line)
        if g:
            title = g.group(2)
            rep.check(int(g.group(1)) == 7, f"{rel(path)}: group title spans {g.group(1)} columns")
            continue
        if not line.strip() or line.startswith("%"):
            continue
        m = re.fullmatch(r"(.*) \\\\ % decoder=(\w+) radius_m=(\d+)", line)
        rep.check(bool(m), f"{rel(path)}: not a data row: {line[:60]}")
        if not m:
            continue
        cells, dec, radius = [c.strip() for c in m.group(1).split(" & ")], m.group(2), int(m.group(3))
        seen.append((dec, radius))
        rep.check(len(cells) == 7, f"{rel(path)} {dec} {radius}: {len(cells)} cells")
        rep.check(title is not None and sp_w15_group_fits(title, dec), f"{rel(path)} {dec} {radius}: group title '{title}'")
        rep.check(sp_label_radius(cells[0]) == radius, f"{rel(path)} {dec} {radius}: label '{cells[0]}'")
        if len(cells) != 7:
            continue
        r = {fold: t[(t.fold == fold) & (t.decoder == dec) & (t.radius_m == radius)] for fold in SP_FOLDS}
        rep.check(all(len(d) == 1 for d in r.values()), f"{rel(path)} {dec} {radius}: rows missing in the CSV")
        if not all(len(d) == 1 for d in r.values()):
            continue
        r = {fold: d.iloc[0] for fold, d in r.items()}
        b = r["both"]
        rep.check(all(str(x.complete) == "True" for x in r.values()), f"{rel(path)} {dec} {radius}: incomplete CSV row")
        rep.check(sp_label_fits(cells[0], dec, str(b.advance)), f"{rel(path)} {dec} {radius}: label '{cells[0]}' against advance {b.advance}")
        ci = re.fullmatch(r"(\d+\.\d) \\ci\{\[(\d+\.\d), (\d+\.\d)\]\}", cells[3])
        rep.check(bool(ci), f"{rel(path)} {dec} {radius}: pooled locked cell '{cells[3]}'")
        pairs = [(cells[1], r["test"].locked100), (cells[2], r["few_shot_heldout"].locked100), (cells[4], b.route_ok), (cells[5], b.acquired100)]
        if ci:
            pairs += [(ci.group(1), b.locked100), (ci.group(2), b.locked100_lo), (ci.group(3), b.locked100_hi)]
        for txt, v in pairs:
            rep.check(bool(re.fullmatch(r"\d+\.\d", txt)), f"{rel(path)} {dec} {radius}: '{txt}' is not a share with one decimal")
            if re.fullmatch(r"\d+\.\d", txt):
                rep.close(float(txt), 100 * float(v), 0.05, f"{rel(path)} {dec} {radius}: share")
                n_cells += 1
        if cells[6] == r"$\infty$":
            rep.check(not np.isfinite(float(b.acq100_s_median)), f"{rel(path)} {dec} {radius}: acquisition printed infinite, source {b.acq100_s_median}")
        else:
            rep.check(bool(re.fullmatch(r"[\d{},]+", cells[6])), f"{rel(path)} {dec} {radius}: acquisition time '{cells[6]}' is not a whole number")
            if re.fullmatch(r"[\d{},]+", cells[6]):
                rep.close(number(cells[6]), float(b.acq100_s_median), 0.5, f"{rel(path)} {dec} {radius}: median acquisition time")
        n_cells += 1
    want = sorted({(d, int(x)) for d, x in zip(t.decoder, t.radius_m) if d.startswith(SP_W15_DECODERS)})
    rep.check(sorted(seen) == want and len(seen) == len(set(seen)), f"{rel(path)}: printed rows {sorted(seen)} against the rows of the filter with steering in the CSV {want}")
    lines.append(f"{rel(path)}: {len(seen)} rows, {n_cells} cells compared with {rel(SP_W15_CSV)}")
    return lines


# ---------------------------------------------------------------- (a) appendix tables, generated again
def supplement_tables():
    """{file name: text} of every table that the table functions of scripts/build_supplementary.py generate, in memory:
    its write() is replaced by a capture for the duration of the calls (nothing is written, nothing is printed)."""
    import build_supplementary as BS
    captured, original = {}, BS.write

    def capture(name, lines):
        assert name not in captured, f"build_supplementary.py writes {name} twice"
        captured[name] = "\n".join(lines) + "\n"                  # the text that BS.write would write

    BS.write = capture
    try:
        for fn in SUPP_FUNCTIONS:
            getattr(BS, fn)()
    finally:
        BS.write = original
    return captured


# every number of a table file, in reading order, with its sign ($-$, $+$, a plain or a typographic minus, a plus)
TABLE_NUMBER = re.compile(r"(?:\$-\$|\$\+\$|[-+−])?\d+(?:\{,\}\d{3}|,\d{3})*(?:\.\d+)?")
# Known differences between a copied appendix table and the text its generator writes now: (text in the file, text of the
# generator), applied to the file before the comparison of the whole text. They are float placement ([H] in the paper,
# [t] in the generator) and the words "evaluation drive(s)" of two captions of the copies, which the generator now writes
# "held-out drive(s)". Any other difference fails.
KNOWN_WORDING = {
    "agent_max_hints.tex": [(r"\begin{table}[H]", r"\begin{table}[t]")],
    "agent_max_pairs.tex": [(r"\begin{table}[H]", r"\begin{table}[t]")],
    "agent_selector_max_val.tex": [(r"\begin{table}[H]", r"\begin{table}[t]")],
    "agent_selector_val.tex": [(r"\begin{table}[H]", r"\begin{table}[t]")],
    "agent_rows.tex": [("one five-minute window per evaluation drive", "one five-minute window per held-out drive")],
    "signal_sets.tex": [("five-minute windows of the evaluation drives", "five-minute windows of the held-out drives")],
}


def first_line_difference(a, b):
    """1-based number of the first line in which two texts differ, and the two lines (shortened)."""
    la, lb = a.splitlines(), b.splitlines()
    for i in range(max(len(la), len(lb))):
        x, y = (la[i] if i < len(la) else "<end of text>"), (lb[i] if i < len(lb) else "<end of text>")
        if x != y:
            j = next((k for k, (c, d) in enumerate(zip(x, y)) if c != d), min(len(x), len(y)))
            return i + 1, x[max(0, j - 30): j + 40], y[max(0, j - 30): j + 40]
    return None


def check_appendix_tables(rep):
    """Every number of each appendix table (cells, captions, notes, in order, with its sign) must be the number the
    generator prints now, and the whole text must be the generator's once the known differences of KNOWN_WORDING are
    applied to the file; such files are listed. Any other difference (a sign, a label, a word) is a failure."""
    generated = supplement_tables()
    on_disk = sorted(os.path.basename(p) for p in glob.glob(os.path.join(APPENDIX_TABLES, "*.tex")))
    identical, wording, n_numbers = 0, [], 0
    for name in on_disk:
        p = os.path.join(APPENDIX_TABLES, name)
        rep.check(name in generated, f"{rel(p)}: no table function of scripts/build_supplementary.py generates it")
        if name not in generated:
            continue
        text, fresh = open(p).read(), generated[name]
        a, b = TABLE_NUMBER.findall(text), TABLE_NUMBER.findall(fresh)
        n_numbers += len(a)
        first = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), None if len(a) == len(b) else min(len(a), len(b)))
        rep.check(first is None, f"{rel(p)}: number {first + 1 if first is not None else 0} is "
                                 f"{a[first] if first is not None and first < len(a) else 'missing'} in the file and "
                                 f"{b[first] if first is not None and first < len(b) else 'missing'} in a fresh in-memory run of scripts/build_supplementary.py")
        if first is not None:
            continue                                                     # one failure per file: the number above
        known = text
        for in_file, in_generator in KNOWN_WORDING.get(name, ()):
            known = known.replace(in_file, in_generator)
        d = first_line_difference(known, fresh)
        rep.check(d is None, f"{rel(p)}: line {d[0] if d else 0} differs from a fresh in-memory run of scripts/build_supplementary.py "
                             f"beyond the known differences (file: ...{d[1] if d else ''}...; generator: ...{d[2] if d else ''}...)")
        if text == fresh:
            identical += 1
        elif d is None:
            wording.append(name)
    for name in sorted(set(generated) - set(on_disk)):
        rep.check(False, f"scripts/build_supplementary.py generates {name}, which is not in {rel(APPENDIX_TABLES)}")
    return [f"{rel(APPENDIX_TABLES)}: {len(on_disk)} files, {n_numbers} numbers compared with a fresh in-memory run of the table functions of "
            f"scripts/build_supplementary.py ({len(generated)} tables generated); {identical} files identical byte for byte",
            f"  identical once the known differences (KNOWN_WORDING: float placement, two caption words) are applied: "
            f"{', '.join(wording) if wording else 'none'}"]


# ---------------------------------------------------------------- (a) and (b): generated again
def check_regenerated(rep):
    import kdd_macros
    import kdd_tables_tex
    lines = []
    for name, (text, _) in kdd_tables_tex.build().items():
        p = os.path.join(GEN, name)
        same = os.path.exists(p) and open(p).read() == text
        rep.check(same, f"{rel(p)} differs from a fresh run of scripts/kdd_tables_tex.py")
        lines.append(f"{rel(p)}: {'identical to' if same else 'DIFFERS from'} a fresh run of scripts/kdd_tables_tex.py")
    groups = kdd_macros.collect()
    text, k = kdd_macros.build(groups)
    for p, t in ((kdd_macros.OUT, text), (kdd_macros.CATALOGUE, kdd_macros.catalogue(groups))):
        same = os.path.exists(p) and open(p).read() == t
        rep.check(same, f"{rel(p)} differs from a fresh run of scripts/kdd_macros.py")
        lines.append(f"{rel(p)}: {'up to date' if same else 'OUT OF DATE'} ({k} macros)")
    return lines


# ---------------------------------------------------------------- (c) listing of typed numbers
UNIT = re.compile(r"(?<![A-Za-z\\\d.,{])(\d+(?:\{,\}\d{3}|,\d{3})*(?:\.\d+)?)(?:\s|\\,|~|\\ |\{\}|\$)*(\\%|km/h|km\b|m/s|m\b|s\b|points?\b)")
BARE_CELL = re.compile(r"^(?:\\hc\{)?[\d.,{}]*\d[\d.,{}]*\}?(?:\$\^\{?\\dagger\}?\$)?$")


def strip_comment(line):
    m = re.search(r"(?<!\\)%", line)
    return line if m is None else line[:m.start()]


LITERAL_DIRS = ("sections", "tables", "appendix", os.path.join("appendix", "tables"))   # (c): every *.tex directly in these directories


def literal_numbers(list_all):
    files = [p for d in LITERAL_DIRS for p in sorted(glob.glob(os.path.join(PAPER, d, "*.tex")))]
    total, out = {}, []
    for p in files:
        hits, bare = [], 0
        generated = os.path.dirname(p) == APPENDIX_TABLES
        with open(p) as f:
            for i, line in enumerate(f.read().splitlines(), 1):
                s = strip_comment(line)
                for m in UNIT.finditer(s):
                    hits.append((i, f"{m.group(1)} {m.group(2).replace(chr(92), '')}", s.strip()[max(0, m.start() - 40): m.end() + 20].strip()))
                if os.path.basename(os.path.dirname(p)) == "tables" and "&" in s:
                    bare += sum(bool(BARE_CELL.match(c.strip().replace(r"\\", "").strip())) for c in s.split("&"))
        d = os.path.relpath(os.path.dirname(p), PAPER)
        total[d] = total.get(d, 0) + len(hits)
        out.append(f"  {rel(p)}: {len(hits)} numbers with a unit" + (f", {bare} cells that hold only a typed number" if bare else "")
                   + (" (generated; checked in (a))" if generated else ""))
        if list_all:
            out += [f"    {rel(p)}:{i}: {tok}    ... {ctx}" for i, tok, ctx in hits]
    return total, out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--list", action="store_true", help="print every line of the listing (c), not only the counts per file")
    ap.add_argument("--cells", action="store_true", help="print every third-party cell of the dataset table next to its YAML value")
    a = ap.parse_args()
    rep = Report()
    print("(a) numbers of paper_kdd/tables/gen/*.tex and paper_kdd/appendix/tables/*.tex against their sources")
    for fn in (check_main_board, check_selection):
        print("  " + fn(rep))
    print("  " + check_datasets(rep, a.cells))
    for line in check_start_prior(rep):
        print("  " + line)
    regenerated = check_regenerated(rep)
    n_gen = len(regenerated) - 2                                     # the last two lines are the macro file and the catalogue
    for line in regenerated[:n_gen]:
        print("  " + line)
    for line in check_appendix_tables(rep):
        print("  " + line)
    print("(b) macro file and catalogue")
    for line in regenerated[n_gen:]:
        print("  " + line)
    total, lines = literal_numbers(a.list)
    print("(c) typed numbers that look like results (listing only): " + ", ".join(f"{v} in {k}/*.tex" for k, v in total.items()))
    print("\n".join(lines))
    print(f"checks run: {rep.n}; failed: {len(rep.failures)}")
    for f in rep.failures:
        print("  FAILED " + f)
    sys.exit(1 if rep.failures else 0)


if __name__ == "__main__":
    main()
