#!/usr/bin/env python3
"""Figures of the KDD paper, drawn at their final ACM size (acmart sigconf: column 241 bp, text block 504 bp, body 9 pt;
sizes here are PostScript points, 1/72 in: the text block of 506.3 TeX points is 504.4 bp)
with TrueType fonts (pdf.fonttype 42: no Type 3 font), DejaVu Sans, 6.5 to 7.5 pt, no figure title (panel tags only).
Outputs: paper_kdd/figures/kdd/<name>.pdf and a 300 dpi <name>.png preview. The PDFs carry no creation date, so the same
tables give the same bytes.

    cdf            fig_cdf            Figure 3, one column: failure-aware error distribution of five-minute windows
    horizon        fig_horizon        right panel of Figure 4, half a column: the same drives at 1, 5 and 15 minutes
    start_horizon  fig_start_horizon  Figure 4, one column: (a) start-prior experiment E1, primary outcome 1 (route recovered
                                      and start within 100 m against the disc radius, both groups pooled); (b) the horizon panel
    start_lock     fig_start_lock     appendix, one column: E1, primary outcome 2 (lock curves of the fifteen-minute windows)
    dataset        fig_dataset_stats  copy of reports/kdd/figures/fig_dataset_stats.{pdf,png} (kdd_fig_dataset.py), if it fits
    topk           fig_topk           appendix, one column: best of the first K candidate paths
    robust         fig_robust         appendix, one column: fixed attacks under degraded inputs (the published 13 levels)
    examples       fig_examples       appendix, text width: six example windows on the road map   } drawn from one file of
    pipeline       fig_pipeline       Figure 2, text width: the pipeline on one window            } windows: HEAVY to collect

Light figures (the default) read score tables only: reports/icde/tables/*.csv, reports/kdd/tables/start_prior_*.csv (E1), four columns of
scores/<run>/episodes_all.parquet and three manifests (about 0.4 GB, a few seconds). Where icde_figures.py left a data
file next to a published figure (reports/icde/figures_data), every figure prints whether the values it draws equal it.
fig_cdf keeps the three panels of the published figure and draws a curve only when its row is on the trimmed main board
of the paper (BOARD of kdd_tables_tex.py, read at run time; --cdf-rows all draws all fifteen curves).

The two map figures are drawn from reports/kdd/figures_data/fig_windows.npz. That file is collected with --allow-heavy:
the loader of icde_fig_examples.py decodes six drives, loads their road-map tiles and reads the predictions of two
methods, so it must wait until no benchmark run is active (the script refuses while a run_baseline.py process exists).
The camera is read only with --camera (CANTRAJ_VIDEOS: the released one-minute video segments); both map figures then
show one forward camera frame per window, for display only: no method of the benchmark receives any visual input, and
the captions say so. Check every frame for licence plates, faces and readable place names before a figure is used.
Drawing from the file is light.

Encoding, the same in every figure (colours of icde_figures.py, validated with the dataviz validator, all pairs):
  hue         signals used: orange = speed and steering, blue = speed only, green = steering only
  line width  repeats the hue for grey-scale print: thin = speed only
  dash        decoder: solid = online map filter, dashed = offline beam, dotted = no map, dash-dot with a marker = a
              published method (the marker shape names the method)
  fill        of a marker: filled = start heading known (in fig_robust: the test group), open = unknown (few-shot)
Text is never in a series colour. Every figure passes check_layout() before it is written: no text outside the canvas,
no two texts overlapping, no text on a data line or marker, smallest font 6.5 pt, identifier gate; the PDF is then
searched for a Type 3 font.

Data and helpers are imported from icde_figures.py and icde_tables.py (their main programs are never called: they write
into paper_icde/). No number is typed here: every value comes from a table.

    python scripts/kdd_figures.py [--figs cdf horizon start_horizon start_lock dataset topk robust] [--run icde_v11] [--out-dir DIR]
    python scripts/kdd_figures.py --figs examples pipeline --allow-heavy     # collects the windows, then draws
    python scripts/kdd_figures.py --figs examples pipeline                   # draws again from the collected file
"""
import argparse
import json
import math
import os
import re
import shutil
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.collections import LineCollection  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.ticker import NullFormatter, NullLocator  # noqa: E402
from matplotlib.transforms import offset_copy  # noqa: E402

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cantraj import paths  # noqa: E402
import icde_figures as F  # noqa: E402  (palette, series definitions, ade_vector; F.main is never called)
import icde_tables as T  # noqa: E402  (expected(), MAIN; T.main is never called)

OUT = os.path.join(paths.GPS_DIR, "paper_kdd", "figures", "kdd")
ICDE_TABLES = os.path.join(paths.REPORTS, "icde", "tables")
ICDE_FIG_DATA = os.path.join(paths.REPORTS, "icde", "figures_data")
DATASET_FIG = os.path.join(paths.REPORTS, "kdd", "figures", "fig_dataset_stats")
COL_PT, TEXT_PT = 241.0, 504.0                             # acmart sigconf, in bp: \columnwidth (241.1 TeX pt), \textwidth (506.3 TeX pt = 504.4 bp)
FS, FS_KEY, FS_TITLE = 7.0, 6.5, 7.5                       # text, keys and direct labels, panel tags
INK, INK2, GRID = F.INK, F.INK2, F.GRID
SPEED, STEER, STEER_ONLY = F.SPEED, F.STEER, F.STEER_ONLY
LW = {SPEED: 0.8, STEER: 1.25, STEER_ONLY: 1.25}           # line width repeats the hue
DASH = {"-": "-", "--": (0, (4.0, 1.6)), ":": (0, (1.0, 1.5)), "-.": (0, (4.0, 1.5, 1.0, 1.5))}
MS = 3.0                                                   # marker size of published methods, pt
FOLD_NAME = {"test": "test", "few_shot_heldout": "few-shot"}
# names in the figures: 'filter' is the online map particle filter, 'beam' the offline beam search (the caption says so)
RENAME = {"steering DR, no map": "dead reckoning", "straight line, no map": "straight line", "map PF, speed": "filter, speed",
          "map PF, steering": "filter, steering", "map beam, speed": "beam, speed", "map beam, steering": "beam, steering",
          "OPD-II, online read-out": "OPD-II", "map PF lineage, steering": "filter lineage"}
GATES = (F.FORBIDDEN, re.compile(r"driver_\d|drive_\d|-?\d{1,3}\.\d{4,}"))


# ---------------------------------------------------------------------------------------------------------------------
# shared: style, geometry in points, layout check, saving
# ---------------------------------------------------------------------------------------------------------------------
def rc():
    """The settings of kdd_fig_dataset.rc(), plus the hairline grid of the line figures."""
    plt.rcParams.update({"pdf.fonttype": 42, "ps.fonttype": 42, "font.family": "DejaVu Sans", "font.size": FS, "text.color": INK2,
                         "axes.edgecolor": INK2, "axes.labelcolor": INK2, "axes.linewidth": 0.6, "xtick.color": INK2, "ytick.color": INK2,
                         "xtick.labelsize": FS, "ytick.labelsize": FS, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
                         "xtick.major.size": 2.0, "ytick.major.size": 2.0, "xtick.major.pad": 2.0, "ytick.major.pad": 2.0,
                         "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.5,
                         "grid.linestyle": "-", "axes.axisbelow": True, "lines.solid_capstyle": "round", "lines.dash_capstyle": "butt",
                         "figure.dpi": 300, "savefig.dpi": 300})


def new_fig(w_pt, h_pt):
    return plt.figure(figsize=(w_pt / 72.0, h_pt / 72.0))


def size_pt(fig):
    w, h = fig.get_size_inches()
    return 72.0 * w, 72.0 * h


def add_axes(fig, x, y, w, h, **kw):
    """Axes from a box in points (origin: lower left corner of the figure)."""
    W, H = size_pt(fig)
    return fig.add_axes([x / W, y / H, w / W, h / H], **kw)


def box_pt(fig, ax):
    W, H = size_pt(fig)
    b = ax.get_position()
    return b.x0 * W, b.y0 * H, b.width * W, b.height * H


def text_pt(fig, x, y, s, **kw):
    W, H = size_pt(fig)
    kw.setdefault("color", INK2)
    kw.setdefault("fontsize", FS)
    return fig.text(x / W, y / H, s, **kw)


def line_pt(fig, xs, ys, **kw):
    """A line or marker in figure points that is not a data line (keys, leaders): check_layout() does not test it."""
    W, H = size_pt(fig)
    return fig.add_artist(Line2D([x / W for x in xs], [y / H for y in ys], transform=fig.transFigure, **kw))


def series_style(key):
    """(name, colour, dash pattern, line width, marker) of a (stem, protocol) series of icde_figures.STYLE."""
    lab, col, ls, mk = F.STYLE[key]
    return RENAME.get(lab, lab), col, DASH.get(ls, ls), LW[col], mk


def key_row(fig, x, y, name, col, dash, lw, mk=None, sample=13.0):
    """One key in figure points: a sample of the line (with its marker) and the name in ink."""
    line_pt(fig, [x, x + sample], [y, y], color=col, ls=dash, lw=lw, solid_capstyle="butt")
    if mk:
        line_pt(fig, [x + sample / 2], [y], marker=mk, ms=MS, mfc="white", mec=col, mew=0.8, ls="none")
    text_pt(fig, x + sample + 3.0, y, name, ha="left", va="center_baseline", fontsize=FS_KEY)


def spread(pos, gap, lo=None, hi=None):
    """Positions (any order) moved apart as little as possible (least squares, pool adjacent violators) so that
    neighbours are at least gap apart; the whole set is then shifted into [lo, hi] if it sticks out."""
    order = np.argsort(pos, kind="stable")
    y = np.asarray(pos, dtype=float)[order] - gap * np.arange(len(pos))
    blocks = []                                             # (sum, count) of pooled neighbours
    for v in y:
        blocks.append([v, 1])
        while len(blocks) > 1 and blocks[-2][0] / blocks[-2][1] > blocks[-1][0] / blocks[-1][1]:
            t, c = blocks.pop()
            blocks[-1][0] += t
            blocks[-1][1] += c
    y = np.concatenate([[t / c] * c for t, c in blocks]) + gap * np.arange(len(pos))
    if hi is not None and y[-1] > hi:
        y -= y[-1] - hi
    if lo is not None and y[0] < lo:
        y += lo - y[0]
    out = np.empty(len(y))
    out[order] = y
    return out


def data_pt(fig, ax, x, y):
    """Figure points of a data point of ax (the limits and scales of ax must be final)."""
    d = ax.transData.transform((x, y))
    return d[0] * 72.0 / fig.dpi, d[1] * 72.0 / fig.dpi


def end_labels(fig, ax, items, gap=7.8, dx=3.0):
    """Direct labels right of the axes, each at the height of its line end (items: name, x, y in data units), moved
    apart where two would collide; a hairline leader joins a moved label to its line end. The limits of ax must be final."""
    x0, y0, w, h = box_pt(fig, ax)
    ends = [data_pt(fig, ax, x, y) for _, x, y in items]
    tall = [gap * (1 + name.count("\n")) for name, _, _ in items]
    ys = spread([e[1] for e in ends], max(tall), lo=y0 + max(tall) / 2 - 2.0, hi=y0 + h - max(tall) / 2 + 3.0)
    for (name, _, _), (ex, ey), yl in zip(items, ends, ys):
        text_pt(fig, x0 + w + dx, yl, name, ha="left", va="center", fontsize=FS_KEY, linespacing=1.05)
        if abs(yl - ey) > 1.5:
            line_pt(fig, [ex + 2.5, x0 + w + dx - 1.0], [ey, yl], color=INK2, lw=0.4)


def plain_log_axis(axis, ticks, labels):
    axis.set_ticks(ticks, labels)
    axis.set_minor_locator(NullLocator())
    axis.set_minor_formatter(NullFormatter())


def check_layout(fig, min_font=6.5):
    """No text leaves the canvas, no two texts overlap, no text sits on a data line, an interval bar, a road or a marker
    of an axes, the smallest font is at least min_font, no text looks like an identifier, a path or a coordinate.
    Returns (number of texts, font sizes)."""
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    px = fig.dpi / 72.0
    texts = [t for t in fig.findobj(matplotlib.text.Text) if t.get_visible() and t.get_text().strip()]
    boxes = [(t.get_text().replace("\n", " "), t.get_window_extent(r)) for t in texts]
    fb = fig.bbox
    out = [s for s, b in boxes if b.x0 < fb.x0 - 0.5 or b.x1 > fb.x1 + 0.5 or b.y0 < fb.y0 - 0.5 or b.y1 > fb.y1 + 0.5]
    assert not out, f"text outside the canvas: {out}"
    hit = lambda p, q: min(p.x1, q.x1) - max(p.x0, q.x0) > 0.5 and min(p.y1, q.y1) - max(p.y0, q.y0) > 0.5
    clash = [(boxes[i][0], boxes[j][0]) for i in range(len(boxes)) for j in range(i + 1, len(boxes)) if hit(boxes[i][1], boxes[j][1])]
    assert not clash, f"overlapping texts: {clash}"
    none = ("None", "none", "", " ", None)

    def dense(d):
        """Pixel positions along a polyline, one per pixel."""
        d = d[np.isfinite(d).all(axis=1)]
        if len(d) < 2:
            return d
        n = np.maximum(1, np.ceil(np.hypot(*np.diff(d, axis=0).T)).astype(int))
        return np.vstack([np.linspace(d[i], d[i + 1], n[i], endpoint=False) for i in range(len(n))] + [d[-1:]])

    on_line = set()
    for ax in fig.axes:
        ab = ax.get_window_extent(r)
        marks = []                                          # (pixel positions, half width in pt, clipped to the axes)
        for ln in ax.lines:                                 # curves and markers; reference rules carry gid "rule"
            if ln.get_visible() and ln.get_gid() != "rule":
                xy = np.column_stack([np.asarray(v, dtype=float) for v in ln.get_data()])
                d = ln.get_transform().transform(xy[np.isfinite(xy).all(axis=1)])
                marks.append((d[np.isfinite(d).all(axis=1)] if ln.get_linestyle() in none else dense(d),
                              max(0.0 if ln.get_linestyle() in none else ln.get_linewidth(), 0.0 if ln.get_marker() in none else ln.get_markersize()) / 2.0,
                              ln.get_clip_on()))
        for co in ax.collections:                           # interval bars and road segments
            if isinstance(co, LineCollection) and co.get_visible():
                for seg in co.get_segments():
                    marks.append((dense(co.get_transform().transform(np.asarray(seg, dtype=float))), float(np.max(co.get_linewidths())) / 2.0, co.get_clip_on()))
        for d, half, clipped in marks:
            if clipped:
                d = d[(d[:, 0] >= ab.x0 - 1) & (d[:, 0] <= ab.x1 + 1) & (d[:, 1] >= ab.y0 - 1) & (d[:, 1] <= ab.y1 + 1)]
            pad = px * (half + 0.3)
            for s, b in boxes:
                if len(d) and ((d[:, 0] > b.x0 - pad) & (d[:, 0] < b.x1 + pad) & (d[:, 1] > b.y0 - pad) & (d[:, 1] < b.y1 + pad)).any():
                    on_line.add(s)
    assert not on_line, f"text on a data line: {sorted(on_line)}"
    sizes = sorted({round(t.get_fontsize(), 2) for t in texts})
    assert sizes[0] >= min_font, sizes
    bad = [s for s, _ in boxes if any(g.search(s) for g in GATES)]
    assert not bad, f"identifier gate: {bad}"
    return len(texts), sizes


def save(fig, name, out_dir):
    n_text, sizes = check_layout(fig)
    os.makedirs(out_dir, exist_ok=True)
    pdf = os.path.join(out_dir, f"{name}.pdf")
    fig.savefig(pdf, facecolor="white", metadata={"CreationDate": None})
    fig.savefig(os.path.join(out_dir, f"{name}.png"), facecolor="white")
    with open(pdf, "rb") as f:
        assert b"/Type3" not in f.read().replace(b" ", b""), "a Type 3 font is embedded"
    w, h = size_pt(fig)
    plt.close(fig)
    print(f"{name}: {w:.1f} x {h:.1f} pt ({w / 72:.2f} x {h / 72:.2f} in), {n_text} texts, font sizes {sizes} pt -> {pdf}")


def same_as_published(name, new, ref_file, on, pairs, scale=1.0):
    """Note for the log: do the values drawn here equal the data file that icde_figures.py wrote next to the published
    figure? new: the rows drawn; pairs: (column here, column there); scale: factor from here to there."""
    f = os.path.join(ICDE_FIG_DATA, ref_file)
    if not os.path.exists(f):
        return f"  data: {ref_file} not found, not compared"
    m = new.merge(pd.read_csv(f).drop_duplicates(on), on=on, how="left", suffixes=("", "_ref"))
    cells = [(scale * m[a].to_numpy(dtype=float), m[b if b in m.columns and b != a else f"{b}_ref"].to_numpy(dtype=float)) for a, b in pairs]
    equal = sum(int(np.sum(np.abs(x - y) <= 1e-9 * np.maximum(1.0, np.abs(y)))) for x, y in cells)
    return f"  data: {equal} of {sum(len(x) for x, _ in cells)} values equal the published figure data ({ref_file})"


# ---------------------------------------------------------------------------------------------------------------------
# fig_cdf: error distribution of five-minute windows (Figure 3)
# ---------------------------------------------------------------------------------------------------------------------
CDF_PANELS = [("(a) Baselines", F.CDF_PANELS[0][1]), ("(b) Published", F.CDF_PANELS[1][1]), ("(c) No heading", F.CDF_PANELS[2][1])]


def cdf_panels(rows):
    """The three panels of the published figure. rows='board' (the default) keeps a curve only when its row is on the
    trimmed main board of the paper (BOARD of kdd_tables_tex.py, keys of icde_tables.MAIN); rows='all' keeps all fifteen."""
    if rows == "all":
        return CDF_PANELS, "all fifteen curves of the published figure"
    try:
        from kdd_tables_tex import BOARD                    # (group, key, label, signals); the module only defines on import
        board = {row[1] for row in BOARD}
    except Exception as e:                                  # the tables script is not there (yet): nothing is dropped
        return CDF_PANELS, f"trimmed board not readable ({type(e).__name__}): all fifteen curves drawn"
    key_of = {(m[1], m[2]): m[0] for m in T.MAIN if isinstance(m[1], str)}
    kept = [(title, [k for k in ks if key_of[k] in board]) for title, ks in CDF_PANELS]
    gone = [f"{series_style(k)[0]} in {title[:3]} (row {key_of[k]})" for title, ks in CDF_PANELS for k in ks if key_of[k] not in board]
    assert all(ks for _, ks in kept), "a panel lost all its curves"
    return kept, "rows of the trimmed board only; not drawn: " + ("; ".join(gone) if gone else "none")


def load_scores(run, stems):
    """The tables of icde_tables.load() with the same manifest construction, but only four score columns of the
    requested stems (the full score table has 84 columns)."""
    ep = pd.read_parquet(os.path.join(paths.SCORES, run, "episodes_all.parquet"), columns=["episode_id", "method", "protocol", "ade"],
                         filters=[("method", "in", sorted(stems))])
    man = pd.read_parquet(os.path.join(paths.MANIFESTS, "episode_manifest_v1.parquet"), columns=["episode_id", "driver", "drive", "fold", "win", "eligible_main"])
    me = pd.read_parquet(os.path.join(paths.MANIFESTS, "episode_map_v11.parquet"), columns=["episode_id", "map_ok"])
    aw = pd.read_parquet(os.path.join(paths.MANIFESTS, "availability_wide.parquet"))
    man = man[man.eligible_main & man.fold.isin(list(T.FOLDS))].merge(me, on="episode_id", how="left").merge(aw, on=["driver", "drive"], how="left")
    man["map_ok"] = man.map_ok.fillna(False).astype(bool)
    man["pedal_ok"] = man.gas == "valid"
    return ep, man


def cdf_data(run, fold, panels):
    """Sorted failure-aware ADE (failures = +inf, kept in the denominator) of every curve of the panels."""
    keys = sorted({k for _, ks in panels for k in ks})
    ep, man = load_scores(run, {k[0] for k in keys})
    req_of = {(m[1], m[2]): (m[5], m[6]) for m in T.MAIN if isinstance(m[1], str)}
    return {k: np.sort(F.ade_vector(ep, man, k[0], k[1], "w05", *req_of[k], folds=(fold,)).ade.to_numpy()) for k in keys}


def cdf_check_against_icde(data):
    """The curves must be the data of the published figure: n, failures and median equal reports/icde/figures_data/fig_cdf.csv."""
    f = os.path.join(ICDE_FIG_DATA, "fig_cdf.csv")
    if not os.path.exists(f):
        return "no reference file"
    ref = pd.read_csv(f).drop_duplicates(["stem", "protocol"]).set_index(["stem", "protocol"])
    for k, x in data.items():
        r = ref.loc[k]
        assert len(x) == int(r.n) and int((~np.isfinite(x)).sum()) == int(r.fail) and abs(float(np.median(x)) - float(r["median"])) < 1e-9, k
    return f"{len(data)} of {len(data)} curves equal the published figure data (n, failures, median)"


def fig_cdf(run, fold, out_dir, rows="board"):
    rc()
    panels, rows_note = cdf_panels(rows)
    data = cdf_data(run, fold, panels)
    note = cdf_check_against_icde(data) if (run, fold) == ("icde_v11", "test") else "not compared (other run or group)"
    W, H = COL_PT, 151.0
    left, right, gap, top = 27.0, 2.0, 6.0, 11.5
    pitch, n_keys = 7.8, max(len(ks) for _, ks in panels)
    keys_top = 2.0 + pitch * n_keys                         # the key block sits below the axis label
    bottom = keys_top + 3.5 + 8.5 + 10.5                    # + axis label + tick labels
    pw = (W - left - right - 2 * gap) / 3.0
    fig = new_fig(W, H)
    for p, (title, keys) in enumerate(panels):
        x0 = left + p * (pw + gap)
        ax = add_axes(fig, x0, bottom, pw, H - top - bottom)
        order = sorted(keys, key=lambda k: (np.median(data[k]), k))          # best first: the order of the keys
        marked = 0
        for k in order:
            name, col, dash, lw, mk = series_style(k)
            x = data[k]
            fin = np.isfinite(x)
            y = 100.0 * np.arange(1, len(x) + 1) / len(x)
            ax.plot(x[fin], y[fin], color=col, ls=dash, lw=lw, zorder=3)
            if mk:                                          # markers at fixed shares, staggered between the curves
                ym = np.arange(14.0 + 7.0 * marked, min(96.0, y[fin][-1]), 28.0)
                ax.plot(np.interp(ym, y[fin], x[fin]), ym, ls="none", marker=mk, ms=MS, mfc="white", mec=col, mew=0.8, zorder=4)
                marked += 1
        ax.set_xscale("log")
        ax.set_xlim(5, 3e4)
        ax.set_ylim(0, 101.5)
        plain_log_axis(ax.xaxis, [10, 100, 1000, 10000], ["10", "100", "1k", "10k"])
        ax.set_yticks([0, 25, 50, 75, 100], ["0", "", "50", "", "100"] if p == 0 else [""] * 5)
        if p:
            ax.tick_params(axis="y", length=0)
        text_pt(fig, x0, H - 2.0, title, ha="left", va="top", fontsize=FS_TITLE, color=INK)
        for i, k in enumerate(order):
            name, col, dash, lw, mk = series_style(k)
            key_row(fig, x0, keys_top - pitch * (i + 0.5), name, col, dash, lw, mk)
    text_pt(fig, 5.5, bottom + (H - top - bottom) / 2, "% of windows", rotation=90, ha="center", va="center")
    text_pt(fig, left + (W - left - right) / 2, keys_top + 3.5, f"five-minute ADE (m), {FOLD_NAME[fold]} group", ha="center", va="bottom")
    save(fig, "fig_cdf", out_dir)
    print("  data:", note)
    print("  curves:", rows_note)
    for title, keys in panels:
        print(f"  {title}: " + "; ".join(f"{series_style(k)[0]} n={len(data[k])} fail={int((~np.isfinite(data[k])).sum())}" for k in keys))


# ---------------------------------------------------------------------------------------------------------------------
# fig_horizon: the same drives at 1, 5 and 15 minutes (right panel of Figure 4)
# ---------------------------------------------------------------------------------------------------------------------
# One panel holds five of the thirteen series of the published three-panel figure: both decoders with steering, each with
# the start heading known and unknown, and the speed-only beam as the reference for what speed alone gives.
HORIZON_KEYS = [("map_beam_steer__G3", "F-M-Hp"), ("map_beam_steer__G3", "F-M-Hm"), ("map_pf_steer__G3", "O-M-Hp"), ("map_pf_steer__G3", "O-M-Hm"),
                ("map_beam_none__G1", "F-M-Hp")]
HORIZON_PAD = dict(left=27.0, right=32.5, top=3.5, bottom=29.5)      # room that draw_horizon() uses around its axes, pt
HORIZON_PT = (COL_PT / 2.0, 122.0)                                 # the panel alone: half a column


def horizon_table(fold="test"):
    """Rows of reports/icde/tables/cohort_horizon.csv as the published figure uses them: at 15 minutes the online methods
    come from the prefix scores of their 15-minute runs, not from the main run."""
    t = pd.read_csv(os.path.join(ICDE_TABLES, "cohort_horizon.csv"))
    return t[(t.fold == fold) & ~((t.horizon_s == 900) & (t.source == "icde_v11") & t.protocol.str.startswith("O-"))]


def horizon_axes(fig, x, y, w, h):
    """Axes for draw_horizon() inside a panel box given in points (the box includes HORIZON_PAD)."""
    p = HORIZON_PAD
    return add_axes(fig, x + p["left"], y + p["bottom"], w - p["left"] - p["right"], h - p["top"] - p["bottom"])


def draw_horizon(ax, fold="test", keys=HORIZON_KEYS):
    """Median ADE with its 95 % interval against the window length, same drives at every length. Draws into ax and into
    the room HORIZON_PAD around it: axis labels, one direct label per decoder at the line ends, a key for the marker fill."""
    fig = ax.figure
    t = horizon_table(fold)
    lo, hi = 8.0, 1.2e4
    ends, n = {}, len(keys)
    for j, k in enumerate(keys):
        d = t[(t.method == k[0]) & (t.protocol == k[1])].sort_values("horizon_s")
        assert len(d) == 3, (k, len(d))
        name, col, dash, lw, _ = series_style(k)
        known = k[1].endswith("Hp")
        xs = d.horizon_s.to_numpy() / 60.0 * 10 ** (0.028 * (j - (n - 1) / 2.0))          # dodge: intervals stay apart
        ax.vlines(xs, d.ade_lo, d.ade_hi, color=col, lw=0.45, zorder=2)
        ax.plot(xs, d.ade_median, color=col, ls=dash, lw=lw if known else 0.6, zorder=3)
        ax.plot(xs, d.ade_median, ls="none", marker="o", ms=2.4 if known else 3.0, mfc=col if known else "white", mec=col, mew=0.6, zorder=5 if known else 4)
        ends.setdefault(name, []).append((xs[-1], float(d.ade_median.iloc[-1])))
    drawn = pd.concat([t[(t.method == k[0]) & (t.protocol == k[1])] for k in keys])
    note = same_as_published("fig_horizon", drawn, "fig_horizon.csv", ["method", "protocol", "fold", "horizon_s"],
                             [("ade_median", "ade_median"), ("ade_lo", "ade_lo"), ("ade_hi", "ade_hi")]) if fold == "test" else "  data: not compared (other group)"
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(0.82, 18.5)
    ax.set_ylim(lo, hi)
    plain_log_axis(ax.xaxis, [1, 5, 15], ["1", "5", "15"])
    plain_log_axis(ax.yaxis, [10, 100, 1000, 10000], ["10", "100", "1k", "10k"])
    ax.grid(axis="x", visible=False)
    ax.set_xlabel("window length (min)", labelpad=1.5)
    ax.set_ylabel("median ADE (m)", labelpad=1.0)
    # one direct label per decoder and signal set, at the mid of its line ends
    end_labels(fig, ax, [(name.replace(", ", ",\n"), max(x for x, _ in e), float(np.exp(np.mean(np.log([v for _, v in e]))))) for name, e in ends.items()])
    # key of the marker fill, below the axis label
    p = HORIZON_PAD
    tr = lambda dx: offset_copy(ax.transAxes, fig=fig, x=dx - p["left"], y=4.5 - p["bottom"], units="points")
    x = 2.5
    for word, known in (("start heading known", True), ("unknown", False)):
        fig.add_artist(Line2D([0], [0], transform=tr(x + 1.6), marker="o", ms=2.6 if known else 3.2, mfc=INK2 if known else "white", mec=INK2, mew=0.7, ls="none"))
        tx = ax.text(0, 0, word, transform=tr(x + 5.5), ha="left", va="center_baseline", fontsize=FS_KEY, color=INK2, clip_on=False)
        fig.canvas.draw()
        x += 5.5 + tx.get_window_extent().width * 72.0 / fig.dpi + 6.0
    return note


def fig_horizon(fold, out_dir):
    rc()
    fig = new_fig(*HORIZON_PT)
    note = draw_horizon(horizon_axes(fig, 0, 0, *HORIZON_PT), fold)
    save(fig, "fig_horizon", out_dir)
    print(note)


# ---------------------------------------------------------------------------------------------------------------------
# start-prior experiment E1 (added 2026-12-08): panel (a) of Figure 4 and the lock curves of the appendix. Read from the
# summary tables that scripts/kdd_start_tables.py wrote for run kdd_start; nothing is recomputed.
# ---------------------------------------------------------------------------------------------------------------------
SP_TABLES = os.path.join(paths.REPORTS, "kdd", "tables")
SP_W05_CSV = os.path.join(SP_TABLES, "start_prior_w05.csv")
SP_W15_CSV = os.path.join(SP_TABLES, "start_prior_w15.csv")
SP_LOCK_CSV = os.path.join(SP_TABLES, "start_prior_lock_curve.csv")
SP_RADII = (0, 250, 1000, 2500, 5000)                      # the registered radii in m (section 2 of the registration); 0: exact start
# primary outcome 1: (column of start_prior_w05.csv, name in the key, marker). Open markers and a thin solid line, as the
# series without the start heading of the horizon panel: no row of E1 is given the heading, and the decoder is the filter.
SP_SHARES = [("route_ok", "route recovered", "o"), ("start_within_100", "start within 100 m", "s")]
SP_DODGE = 0.2                                             # sideways step of the two shares at one radius, in radius steps
SP_LW_HM = 0.6                                             # line width of a series without the start heading (draw_horizon)
# lock curves: one hue (orange: speed and steering) and an ordinal ramp in lightness from the exact start (darkest) to the
# widest disc (lightest); validated with the dataviz validator (--ordinal: monotone lightness, adjacent steps >= 0.06, light
# end 2.47:1 on white). The curves are named by a key in the order of the ramp, in the empty corner of the axes: their
# ends lie too close for direct labels. The step of 2.5 km is the orange of every other figure. The exact start with the
# per-edge advance of benchmark v1.1 is not a step of the ramp: it is a thin grey line on top of the exact start with the
# vectorised advance, so both stay visible where they coincide.
SP_RAMP = {0: "#6e2a0f", 250: "#9a3a16", 1000: "#c44c1f", 2500: "#eb6834", 5000: "#f08a5c"}
SP_LOCK_PT = (COL_PT, 130.0)
SP_EXACT_NAME = {"pf_online": "exact start, v1.1 advance", "pf_online_vec0": "exact start"}   # names of the two R = 0 curves in the key


def sp_radius_label(r):
    return "exact" if r == 0 else (f"{r:g} m" if r < 1000 else f"{r / 1000:g} km")


def start_prior_points(path=SP_W05_CSV, fold="both"):
    """Primary outcome 1 of E1 as Figure 4(a) draws it: lineage read-out with speed and steering, five-minute cohort, one
    row per registered radius (the exact start with the vectorised advance, the comparator of the registered comparisons,
    then the four discs), with the route-recovered and the start-within-100-m share and their 95 % intervals. Stops on a
    missing column, a radius set that is not the registered one, a row that is incomplete, doubled, on other windows or
    with the other advance, and a share outside [0, 1] or outside its interval."""
    t = pd.read_csv(path)
    name = os.path.basename(path)
    need = {"win", "fold", "decoder", "radius_m", "advance", "n", "complete"} | {c + s for c, _, _ in SP_SHARES for s in ("", "_lo", "_hi")}
    assert need <= set(t.columns), f"{name}: columns missing: {sorted(need - set(t.columns))}"
    d = t[(t.fold == fold) & (((t.decoder == "pf_lineage") & (t.radius_m > 0)) | ((t.decoder == "pf_lineage_vec0") & (t.radius_m == 0)))]
    assert sorted(d.radius_m) == list(SP_RADII), f"{name}: radii {sorted(d.radius_m)} of the lineage read-out ({fold}), registered {list(SP_RADII)}"
    assert (d.win == "w05").all() and d.complete.astype(str).eq("True").all(), f"{name}: a row of the lineage read-out ({fold}) is incomplete"
    assert d.n.nunique() == 1, f"{name}: the rows of the lineage read-out ({fold}) are not on the same windows"
    assert (d.advance == "vectorised").all(), f"{name}: the rows of Figure 4(a) must all use the vectorised advance"
    d = d.sort_values("radius_m").reset_index(drop=True)
    for c, _, _ in SP_SHARES:
        v, lo, hi = (d[c + s].astype(float).to_numpy() for s in ("", "_lo", "_hi"))
        assert np.all(np.isfinite(v)) and np.all((0 <= lo) & (lo <= v) & (v <= hi) & (hi <= 1)), f"{name}: {c} outside its interval or outside [0, 1]"
    return d


def draw_start_prior(ax, d):
    """Figure 4(a): both shares with their 95 % intervals against the radius (equal steps, labelled in km; the two shares
    of a radius stand side by side), each share joined by a thin line, and a key of the two markers inside the axes, in
    the band below every interval (the layout check stops the figure if a line or an interval reaches into the key)."""
    fig = ax.figure
    x = np.arange(len(d), dtype=float)
    for j, (col, _, mk) in enumerate(SP_SHARES):
        xs = x + (j - (len(SP_SHARES) - 1) / 2.0) * 2 * SP_DODGE
        ax.vlines(xs, 100 * d[col + "_lo"], 100 * d[col + "_hi"], color=STEER, lw=0.6, zorder=2)
        ax.plot(xs, 100 * d[col], color=STEER, ls="-", lw=SP_LW_HM, zorder=2.5)
        ax.plot(xs, 100 * d[col], ls="none", marker=mk, ms=3.0, mfc="white", mec=STEER, mew=0.8, zorder=3)
    ax.set_xlim(-0.6, len(d) - 0.4)
    ax.set_ylim(0, 101.5)
    ax.set_xticks(x, ["0" if r == 0 else f"{r / 1000:g}" for r in d.radius_m])
    ax.set_yticks([0, 25, 50, 75, 100], ["0", "", "50", "", "100"])
    ax.tick_params(axis="x", length=0)
    ax.grid(axis="x", visible=False)
    ax.set_xlabel("start disc radius (km)", labelpad=1.5)
    ax.set_ylabel("% of windows", labelpad=1.0)
    x0, y0, _, _ = box_pt(fig, ax)
    for i, (_, label, mk) in enumerate(SP_SHARES):           # one row per share, the first on top
        y = y0 + 5.0 + 8.0 * (len(SP_SHARES) - 1 - i)
        line_pt(fig, [x0 + 7.0], [y], marker=mk, ms=3.0, mfc="white", mec=STEER, mew=0.8, ls="none")
        text_pt(fig, x0 + 11.0, y, label, ha="left", va="center_baseline", fontsize=FS_KEY)


def fig_start_horizon(fold, out_dir):
    """Figure 4: (a) primary outcome 1 of the start-prior experiment E1, both held-out groups pooled; (b) the horizon panel
    (draw_horizon, unchanged). Panel (a) keeps the room of the horizon panel above and below its axes."""
    rc()
    W, H, head = COL_PT, HORIZON_PT[1] + 10.0, 10.0
    fig = new_fig(W, H)
    half = W / 2.0
    p = HORIZON_PAD
    left, right = 28.0, 6.0                                 # y-axis label and three-digit ticks; a gap before the label of the horizon panel
    d = start_prior_points()
    draw_start_prior(add_axes(fig, left, p["bottom"], half - left - right, H - head - p["top"] - p["bottom"]), d)
    draw_horizon(horizon_axes(fig, half, 0, half, H - head), fold)
    text_pt(fig, 4.0, H - 2.0, "(a) Start position", ha="left", va="top", fontsize=FS_TITLE, color=INK)
    text_pt(fig, half + 2.0, H - 2.0, "(b) Window length", ha="left", va="top", fontsize=FS_TITLE, color=INK)
    save(fig, "fig_start_horizon", out_dir)
    print(f"  (a): {int(d.n.iloc[0])} windows per radius; " + "; ".join(
        f"{sp_radius_label(int(r.radius_m))}: route {100 * r.route_ok:.1f} [{100 * r.route_ok_lo:.1f}, {100 * r.route_ok_hi:.1f}], "
        f"start {100 * r.start_within_100:.1f} [{100 * r.start_within_100_lo:.1f}, {100 * r.start_within_100_hi:.1f}]" for r in d.itertuples()))


def lock_curves(path=SP_LOCK_CSV, fold="both", summary=SP_W15_CSV):
    """Primary outcome 2 of E1: the share of fifteen-minute windows locked within 100 m by time t, online read-out with
    speed and steering (start_prior_lock_curve.csv), for the exact start with the per-edge advance of benchmark v1.1, the
    exact start with the vectorised advance and every disc. Returns [(name, radius_m, per_edge, t in minutes, share)] in
    that order; per_edge marks the exact start of benchmark v1.1, the one curve that is not a step of the radius ramp.
    Stops on: a missing column; a curve that is missing, doubled or incomplete; curves on different time grids or numbers
    of windows; a share outside [0, 1]; a curve that falls; an end point that is not the locked share of the summary table
    (start_prior_w15.csv, when given)."""
    t = pd.read_csv(path)
    name = os.path.basename(path)
    need = {"win", "fold", "decoder", "radius_m", "t_s", "n", "complete", "share_lock100"}
    assert need <= set(t.columns), f"{name}: columns missing: {sorted(need - set(t.columns))}"
    t = t[(t.win == "w15") & (t.fold == fold) & t.decoder.isin(["pf_online", "pf_online_vec0"])]
    keys = [(SP_EXACT_NAME[dec], dec, 0) for dec in ("pf_online", "pf_online_vec0")] + [(sp_radius_label(r), "pf_online", r) for r in SP_RADII[1:]]
    have = sorted(zip(t.decoder, t.radius_m))
    assert sorted(set(have)) == sorted((dec, r) for _, dec, r in keys), f"{name}: curves of the online read-out ({fold}): {sorted(set(have))}"
    sm = pd.read_csv(summary) if summary else None
    out, grid, n_win = [], None, None
    for label, dec, r in keys:
        c = t[(t.decoder == dec) & (t.radius_m == r)].sort_values("t_s")
        assert c.complete.astype(str).eq("True").all() and c.t_s.is_unique, f"{name}: curve {dec}, {r} is incomplete or doubled"
        ts, y = c.t_s.to_numpy(dtype=float), c.share_lock100.to_numpy(dtype=float)
        grid = ts if grid is None else grid
        n_win = int(c.n.iloc[0]) if n_win is None else n_win
        assert len(ts) == len(grid) and np.allclose(ts, grid) and (c.n == n_win).all(), f"{name}: curve {dec}, {r} is on another time grid or other windows"
        assert np.all(np.isfinite(y)) and np.all((0 <= y) & (y <= 1)) and np.all(np.diff(y) >= -1e-12), f"{name}: curve {dec}, {r} is not a share that never falls"
        if sm is not None:
            row = sm[(sm.fold == fold) & (sm.decoder == dec) & (sm.radius_m == r)]
            assert len(row) == 1 and abs(float(row.locked100.iloc[0]) - y[-1]) < 1e-9, f"{name}: the end of curve {dec}, {r} is not locked100 of {os.path.basename(summary)}"
        out.append((label, r, (dec, r) == ("pf_online", 0), ts / 60.0, y))
    return out


def fig_start_lock(out_dir, fold="both"):
    """Appendix figure of primary outcome 2 of E1: share of fifteen-minute windows locked within 100 m by time t, online
    read-out with speed and steering, the exact start with both advances and the four discs. The curves are steps on the
    5 s grid of the table. A key in the order of the ramp stands in the lower right corner of the axes, which the curves
    leave empty (the layout check stops the figure if a curve reaches into it)."""
    rc()
    curves = lock_curves(fold=fold)
    W, H = SP_LOCK_PT
    left, right, top, bottom = 27.0, 6.0, 4.0, 22.0
    fig = new_fig(W, H)
    ax = add_axes(fig, left, bottom, W - left - right, H - top - bottom)
    style = lambda r, per_edge: dict(color=INK2, lw=SP_LW_HM) if per_edge else dict(color=SP_RAMP[r], lw=LW[STEER])  # noqa: E731
    hi = max(float(y.max()) for _, _, _, _, y in curves)
    top_pct = 5.0 * math.ceil(100 * hi / 5.0)
    for _, r, per_edge, x, y in curves:                     # the per-edge exact start on top of the vectorised one
        ax.plot(x, 100 * y, drawstyle="steps-post", solid_joinstyle="round", zorder=5 if per_edge else 4 - SP_RADII.index(r) * 0.1, **style(r, per_edge))
    ax.set_xlim(0, float(max(x[-1] for _, _, _, x, _ in curves)))
    ax.set_ylim(0, top_pct + 1.0)
    ax.set_xticks(np.arange(0, ax.get_xlim()[1] + 0.1, 5.0), [f"{v:g}" for v in np.arange(0, ax.get_xlim()[1] + 0.1, 5.0)])
    ax.set_yticks(np.arange(0, top_pct + 0.1, 5.0), [f"{v:g}" for v in np.arange(0, top_pct + 0.1, 5.0)])
    ax.grid(axis="x", visible=False)
    ax.set_xlabel("time since the start of the window (min)" + ("" if fold == "both" else f", {FOLD_NAME[fold]} group"), labelpad=1.5)
    ax.set_ylabel("% of windows locked", labelpad=1.0)
    # the key: right-aligned at the right end of the axes, one row per curve, the exact starts on top, then the radii
    x0, y0, w, _ = box_pt(fig, ax)
    fig.canvas.draw()
    probe = [text_pt(fig, 0, 0, name, fontsize=FS_KEY) for name, _, _, _, _ in curves]
    wide = max(t.get_window_extent(fig.canvas.get_renderer()).width for t in probe) * 72.0 / fig.dpi
    for t in probe:
        t.remove()
    sample, pitch = 13.0, 7.6
    kx = x0 + w - (sample + 3.0 + wide) - 1.0
    for i, (name, r, per_edge, _, _) in enumerate(curves):
        y = y0 + 4.0 + pitch * (len(curves) - 1 - i)
        line_pt(fig, [kx, kx + sample], [y, y], solid_capstyle="butt", **style(r, per_edge))
        text_pt(fig, kx + sample + 3.0, y, name, ha="left", va="center_baseline", fontsize=FS_KEY)
    name = "fig_start_lock" if fold == "both" else f"fig_start_lock_{fold}"
    save(fig, name, out_dir)
    print("  curves: " + "; ".join(f"{name} {100 * y[-1]:.1f} at {x[-1]:g} min" for name, _, _, x, y in curves))


# ---------------------------------------------------------------------------------------------------------------------
# fig_dataset_stats: copy of the statistics strip
# ---------------------------------------------------------------------------------------------------------------------
def pdf_size(path):
    with open(path, "rb") as f:
        m = re.search(rb"/MediaBox\s*\[\s*([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s*\]", f.read())
    assert m, f"no MediaBox in {path}"
    x0, y0, x1, y1 = (float(v) for v in m.groups())
    return x1 - x0, y1 - y0


def copy_dataset(out_dir):
    src = DATASET_FIG + ".pdf"
    if not os.path.exists(src):
        print("fig_dataset_stats: no source file (run scripts/kdd_fig_dataset.py)")
        return
    w, h = pdf_size(src)
    with open(src, "rb") as f:
        type3 = b"/Type3" in f.read().replace(b" ", b"")
    if w > TEXT_PT + 0.5 or type3:
        print(f"fig_dataset_stats: NOT copied ({w:.1f} x {h:.1f} pt, text width {TEXT_PT:.0f} pt, Type 3 font: {type3})")
        return
    os.makedirs(out_dir, exist_ok=True)
    for ext in ("pdf", "png"):
        shutil.copyfile(f"{DATASET_FIG}.{ext}", os.path.join(out_dir, f"fig_dataset_stats.{ext}"))
    print(f"fig_dataset_stats: {w:.1f} x {h:.1f} pt, copied from {os.path.relpath(src, paths.GPS_DIR)}")


# ---------------------------------------------------------------------------------------------------------------------
# fig_topk (appendix): best of the first K candidate paths
# ---------------------------------------------------------------------------------------------------------------------
TOPK_PANELS = [("(a) Start heading known", [("map_beam_none__G1", "F-M-Hp"), ("map_beam_steer__G3", "F-M-Hp"), ("elastic_pathing_hp__G1", "F-M-Hp"),
                                            ("dewri_hp__G1", "F-M-Hp")]),
               ("(b) Start heading unknown", [("map_beam_none__G1", "F-M-Hm"), ("map_beam_steer__G3", "F-M-Hm"), ("elastic_pathing__G1", "F-M-Hm"),
                                              ("dewri__G1", "F-M-Hm")])]
TOPK_K = [1, 3, 5, 10]


def fig_topk(fold, out_dir):
    """Median ADE of the best of the first K candidate paths (rank order) of the offline searches, from topk_w05.csv."""
    rc()
    t = pd.read_csv(os.path.join(ICDE_TABLES, "topk_w05.csv"))
    t = t[t.fold == fold]
    W, H = COL_PT, 118.0
    left, right, gap, top, bottom, lab = 28.5, 1.0, 5.0, 12.0, 21.5, 54.0
    pw = (W - left - right - gap) / 2.0 - lab
    fig = new_fig(W, H)
    vals = {k: [float(t[(t.stem == k[0]) & (t.protocol == k[1])].iloc[0][f"top{K}_ade_median"]) for K in TOPK_K] for _, ks in TOPK_PANELS for k in ks}
    v_min, v_max = min(min(v) for v in vals.values()), max(max(v) for v in vals.values())
    lo = next(b for b in (20.0, 10.0, 5.0, 2.0, 1.0) if b < 0.92 * v_min)
    hi = next(b for b in (2e3, 5e3, 1e4, 2e4, 5e4, 1e5) if b > 1.1 * v_max)
    for p, (title, keys) in enumerate(TOPK_PANELS):
        x0 = left + p * (pw + lab + gap)
        ax = add_axes(fig, x0, bottom, pw, H - top - bottom)
        for k in keys:
            name, col, dash, lw, mk = series_style(k)
            ax.plot(TOPK_K, vals[k], color=col, ls=dash, lw=lw, zorder=3)
            ax.plot(TOPK_K, vals[k], ls="none", marker=mk or "o", ms=MS if mk else 2.6, mfc="white" if mk else col, mec=col, mew=0.8, zorder=4)
        ax.set_yscale("log")
        ax.set_ylim(lo, hi)
        ax.set_xlim(0.3, 10.7)
        ax.set_xticks(TOPK_K, [str(K) for K in TOPK_K])
        plain_log_axis(ax.yaxis, [100, 1000], ["100", "1k"] if p == 0 else ["", ""])
        if p:
            ax.tick_params(axis="y", length=0)
        ax.grid(axis="x", visible=False)
        end_labels(fig, ax, [(series_style(k)[0], TOPK_K[-1], vals[k][-1]) for k in keys])
        text_pt(fig, x0, H - 2.0, title, ha="left", va="top", fontsize=FS_TITLE, color=INK)
    text_pt(fig, 5.5, bottom + (H - top - bottom) / 2, "best-of-K median ADE (m)", rotation=90, ha="center", va="center")
    text_pt(fig, left + (W - left - right) / 2, 2.0, f"K (candidate paths in rank order), {FOLD_NAME[fold]} group", ha="center", va="bottom")
    save(fig, "fig_topk", out_dir)
    if fold == "test":
        drawn = pd.DataFrame([dict(stem=k[0], protocol=k[1], **{f"top{K}": v for K, v in zip(TOPK_K, vals[k])}) for k in vals])
        print(same_as_published("fig_topk", drawn, "fig_topk.csv", ["stem", "protocol"], [(f"top{K}", f"top{K}") for K in TOPK_K]))


# ---------------------------------------------------------------------------------------------------------------------
# fig_robust (appendix): fixed attacks under degraded inputs
# ---------------------------------------------------------------------------------------------------------------------
ROBUST_SERIES = [("map_pf_steer__G3", "filter, steering", STEER, "o"), ("map_beam_steer__G3", "beam, steering", STEER, "s"),
                 ("map_beam_none__G1", "beam, speed", SPEED, "D")]
ROBUST_PANELS = [("steer", "(a) Steering-wheel angle degraded"), ("speed", "(b) Speed degraded")]


def fig_robust(out_dir):
    """Change of the five-minute route recovery rate of the fixed map attacks under degraded inputs, against the clean
    run on the same windows, with 95 % driver-clustered intervals (robustness_map_w05.csv; the levels of F.PROBE_FIG)."""
    rc()
    t = pd.read_csv(os.path.join(ICDE_TABLES, "robustness_map_w05.csv"))
    W, H = COL_PT, 158.0
    left, right, top, mid, bottom = 28.5, 2.0, 11.5, 26.0, 26.5
    ph = (H - top - mid - bottom) / 2.0
    fig = new_fig(W, H)
    shown = t[t.tag.isin([l[0] for v in F.PROBE_FIG.values() for l in v]) & t.stem.isin([s[0] for s in ROBUST_SERIES])]
    ylim = (-11.0, 4.0)                                     # as the published figure
    assert 100 * shown.route_diff_lo.min() > ylim[0] and 100 * shown.route_diff_hi.max() < ylim[1], "an interval leaves the axis"
    for p, (sig, title) in enumerate(ROBUST_PANELS):
        y0 = bottom + (1 - p) * (ph + mid)
        ax = add_axes(fig, left, y0, W - left - right, ph)
        levels = F.PROBE_FIG[sig]
        tags = [l[0] for l in levels]
        ax.axhline(0, color=INK2, lw=0.6, zorder=1, gid="rule")
        present = [s for s in ROBUST_SERIES if ((t.stem == s[0]) & t.tag.isin(tags)).any()]
        for j, (stem, _, col, mk) in enumerate(present):
            for fi, fold in enumerate(("test", "few_shot_heldout")):
                r = t[(t.stem == stem) & (t.fold == fold) & t.tag.isin(tags)].set_index("tag").reindex(tags).dropna(subset=["route_diff"])
                xs = np.array([tags.index(g) for g in r.index]) + (j - (len(present) - 1) / 2) * 0.27 + (fi - 0.5) * 0.11
                ax.vlines(xs, 100 * r.route_diff_lo, 100 * r.route_diff_hi, color=col, lw=0.6, zorder=2)
                ax.plot(xs, 100 * r.route_diff, ls="none", marker=mk, ms=2.7 if mk != "D" else 2.5, mfc=col if fold == "test" else "white", mec=col, mew=0.7, zorder=3)
        ax.set_xticks(range(len(levels)), [l[1] for l in levels])
        ax.set_xlim(-0.6, len(levels) - 0.4)
        ax.set_ylim(*ylim)
        ax.set_yticks([v for v in (-10, -5, 0) if ylim[0] <= v <= ylim[1]])
        ax.tick_params(axis="x", length=0)
        ax.grid(axis="x", visible=False)
        if sig == "steer":                                  # the delay is a timing probe: set apart from the coarsening levels
            ax.axvline(len(levels) - 1.5, color=INK2, lw=0.5, zorder=1, gid="rule")
        text_pt(fig, 11.5, y0 + ph + 2.5, title, ha="left", va="bottom", fontsize=FS_TITLE, color=INK)
    # keys: marker shape and hue = attack, fill = group
    x, y = 2.0, 13.0
    for _, name, col, mk in ROBUST_SERIES:
        line_pt(fig, [x + 2.0], [y], marker=mk, ms=2.7 if mk != "D" else 2.5, mfc=col, mec=col, mew=0.7, ls="none")
        tx = text_pt(fig, x + 6.0, y, name, ha="left", va="center_baseline", fontsize=FS_KEY)
        fig.canvas.draw()
        x += 6.0 + tx.get_window_extent().width * 72.0 / fig.dpi + 9.0
    x = 2.0
    for word, filled in (("test group", True), ("few-shot group", False)):
        line_pt(fig, [x + 2.0], [4.5], marker="o", ms=2.7, mfc=INK2 if filled else "white", mec=INK2, mew=0.7, ls="none")
        tx = text_pt(fig, x + 6.0, 4.5, word, ha="left", va="center_baseline", fontsize=FS_KEY)
        fig.canvas.draw()
        x += 6.0 + tx.get_window_extent().width * 72.0 / fig.dpi + 9.0
    text_pt(fig, 5.5, bottom + ph + mid / 2, "change in route recovery (pp)", rotation=90, ha="center", va="center")
    save(fig, "fig_robust", out_dir)
    print(same_as_published("fig_robust", shown, "fig_robust.csv", ["stem", "fold", "tag"],
                            [("route_diff", "route_diff_pp"), ("route_diff_lo", "lo_pp"), ("route_diff_hi", "hi_pp")], scale=100.0))


# ---------------------------------------------------------------------------------------------------------------------
# fig_examples (appendix) and fig_pipeline (Figure 2): windows on the road map. HEAVY to collect, light to draw.
# ---------------------------------------------------------------------------------------------------------------------
# collect_windows() needs map tiles, decoded drives and predictions; it stores the windows as plain arrays in the episode
# frame (metres from the given start: no coordinate, no identifier, no camera frame unless --camera) in WINDOWS_NPZ, and
# the two figures are drawn from that file. Both recovered paths use speed and steering, so both are orange, as in every
# other figure: the offline beam is the wide dashed line, the online filter the thin solid line on top of it, so both
# stay visible where they coincide on the reference. No text is placed on a map: the errors and the scale bar sit below.
WINDOWS_NPZ = os.path.join(paths.REPORTS, "kdd", "figures_data", "fig_windows.npz")
ROAD = "#d3d2cd"                                           # as icde_fig_examples.ROAD
PIPE_ASPECT = 1.45                                         # width : height of the map panels of the pipeline figure
PIPE_ASPECT_CAM = 1.0                                      # the same with a camera frame (taller figure, square maps)
PIPE_H, PIPE_H_CAM = 113.0, 148.0                          # height of the pipeline figure without and with the camera frame
REF_LW, BEAM_LW, FILTER_LW = 2.6, 1.5, 0.8
BEAM_DASH = (0, (2.0, 1.5))


def chain_active():
    """True when a benchmark run is active on this machine (a process whose command line holds run_baseline.py)."""
    try:
        pids = [d for d in os.listdir("/proc") if d.isdigit()]
    except OSError:
        return False
    for pid in pids:
        try:
            with open(f"/proc/{pid}/cmdline", "rb") as f:
                if b"run_baseline.py" in f.read():
                    return True
        except OSError:
            pass
    return False


def collect_windows(run, camera=False):
    """HEAVY: decodes six drives, loads their map tiles and reads the predictions of two methods. The loader of
    icde_fig_examples.main() runs unchanged (same windows, same paths, same errors as the published figures); its two
    drawing functions are replaced, so nothing is drawn or written into paper_icde/. The camera is read only with camera=True."""
    import contextlib
    import io
    import icde_fig_examples as E
    got = {}
    E.fig_examples = lambda items, out_dir: got.update(examples=items, tmp=out_dir)
    E.fig_method = lambda it, cand, out_dir: got.update(pipeline=(it, cand), tmp=out_dir)
    if not camera:
        E.frame_png = lambda *a, **k: None
    argv, sys.argv = sys.argv, ["icde_fig_examples.py", "--run", run]
    try:
        with contextlib.redirect_stdout(io.StringIO()):     # the loader prints episode names
            E.main()
    finally:
        sys.argv = argv

    def window(it):
        ep = it["ep"]
        return dict(label=it["label"], box=[float(v) for v in it["box"]], ade_beam=float(it["ade_beam"]), ade_pf=float(it["ade_pf"]),
                    ref=np.column_stack([ep.ref["x"].to_numpy(dtype=float), ep.ref["y"].to_numpy(dtype=float)]),
                    beam=np.asarray(it["beam"], dtype=float), pf=np.asarray(it["pf"], dtype=float), roads=[np.asarray(r, dtype=float) for r in it["roads"]],
                    frame=plt.imread(it["frame"]) if it.get("frame") else None)

    out = dict(examples=[window(it) for it in got["examples"]])
    it, cand = got["pipeline"]
    ep, w = it["ep"], window(it)
    if not camera:
        w["frame"] = None                                   # the camera is shown only when it was asked for
    w["box"] = [float(v) for v in E.box_wide(w["ref"][:, 0], w["ref"][:, 1], aspect=PIPE_ASPECT_CAM if w["frame"] is not None else PIPE_ASPECT)]
    w["roads"] = [np.asarray(r, dtype=float) for r in E.roads(ep.frame, *w["box"])]
    w["cand"] = [np.asarray(xy, dtype=float) for c, xy in sorted(cand.items()) if c != 0]
    cs = pd.read_parquet(os.path.join(paths.native_dir(ep.driver, ep.drive), "carstate.parquet"), columns=["t_s", "vEgo", "steeringAngleDeg"])
    cs = cs[(cs.t_s >= ep.t0) & (cs.t_s <= ep.t_end)]
    w["can"] = np.column_stack([cs.t_s.to_numpy(dtype=float) - ep.t0, cs.vEgo.to_numpy(dtype=float), cs.steeringAngleDeg.to_numpy(dtype=float)])[::max(1, len(cs) // 1500)]
    th = ep.init_full.get("theta0")
    w["theta0"] = float(th) if th is not None and np.isfinite(th) else None
    out["pipeline"] = w
    if got.get("tmp") and os.path.isdir(got["tmp"]):         # the loader's directory for camera frames
        shutil.rmtree(got["tmp"], ignore_errors=True)
    return out


def save_windows(b, path):
    """Plain arrays (polylines joined with rows of inf) and a JSON string: no pickled object."""
    arrays = {}

    def put(prefix, w):
        for k in ("ref", "beam", "pf", "can", "frame"):
            if w.get(k) is not None:
                arrays[f"{prefix}_{k}"] = np.asarray(w[k])
        for k in ("roads", "cand"):
            if k in w:
                arrays[f"{prefix}_{k}"] = np.vstack([np.vstack([r, [[np.inf, np.inf]]]) for r in w[k]]) if w[k] else np.zeros((0, 2))
        m = dict(label=w["label"], box=[round(float(v), 1) for v in w["box"]], ade_beam=round(float(w["ade_beam"]), 3), ade_pf=round(float(w["ade_pf"]), 3))
        if "theta0" in w:
            m["theta0"] = None if w["theta0"] is None else round(float(w["theta0"]), 3)
        return m

    meta = dict(examples=[put(f"e{i}", w) for i, w in enumerate(b["examples"])], pipeline=put("p", b["pipeline"]))
    txt = json.dumps(meta)
    assert not any(g.search(txt) for g in GATES), "identifier gate"
    os.makedirs(os.path.dirname(path), exist_ok=True)
    np.savez_compressed(path, meta=np.array(txt), **arrays)


def load_windows(path):
    z = np.load(path, allow_pickle=False)
    meta = json.loads(str(z["meta"]))

    def lines(a):
        cut = np.where(np.isinf(a[:, 0]))[0]
        return [a[i + 1:j] for i, j in zip(np.concatenate([[-1], cut[:-1]]), cut) if j - i > 2]

    def get(prefix, m):
        w = dict(m)
        for k in ("ref", "beam", "pf", "can", "frame"):
            w[k] = z[f"{prefix}_{k}"] if f"{prefix}_{k}" in z.files else None
        for k in ("roads", "cand"):
            if f"{prefix}_{k}" in z.files:
                w[k] = lines(z[f"{prefix}_{k}"])
        return w

    return dict(examples=[get(f"e{i}", m) for i, m in enumerate(meta["examples"])], pipeline=get("p", meta["pipeline"]))


def map_panel(ax, w, layers):
    """One window in the episode frame: roads, then the chosen layers (cand, ref, beam, pf, start, heading). No text."""
    x0, x1, y0, y1 = w["box"]
    if w.get("roads"):
        ax.add_collection(LineCollection(w["roads"], colors=ROAD, linewidths=0.5, zorder=1))
    if "cand" in layers:
        for xy in w.get("cand", []):
            ax.plot(xy[:, 0], xy[:, 1], color=STEER, lw=0.6, alpha=0.45, zorder=3)
    if "ref" in layers:
        ax.plot(w["ref"][:, 0], w["ref"][:, 1], color=INK, lw=REF_LW, solid_capstyle="round", zorder=3)
    if "beam" in layers:
        ax.plot(w["beam"][:, 0], w["beam"][:, 1], color=STEER, lw=BEAM_LW, ls=BEAM_DASH, zorder=4)
    if "pf" in layers:
        ax.plot(w["pf"][:, 0], w["pf"][:, 1], color=STEER, lw=FILTER_LW, zorder=5)
    if "heading" in layers and w.get("theta0") is not None:
        L = 0.11 * (x1 - x0)
        ax.annotate("", xy=(L * math.cos(w["theta0"]), L * math.sin(w["theta0"])), xytext=(0, 0),
                    arrowprops=dict(arrowstyle="-|>", color=INK, lw=1.0, mutation_scale=7, shrinkA=0, shrinkB=0), zorder=6)
    if "start" in layers:
        ax.plot([0], [0], marker="o", ms=4.2, mfc="white", mec=INK, mew=1.0, ls="none", zorder=7)
    ax.set_xlim(x0, x1)
    ax.set_ylim(y0, y1)
    ax.set_aspect("equal", adjustable="box")
    ax.axis("off")


def scale_bar(fig, w, x_right, y, pt_per_m, max_pt=30.0):
    """Scale bar in figure points, right-aligned at x_right, with its length written below; returns nothing."""
    L = max((v for v in (100.0, 200.0, 500.0, 1000.0, 2000.0, 5000.0) if v * pt_per_m <= max_pt), default=100.0)
    line_pt(fig, [x_right - L * pt_per_m, x_right], [y, y], color=INK, lw=1.2, solid_capstyle="butt")
    text_pt(fig, x_right, y - 2.5, f"{L / 1000:g} km" if L >= 1000 else f"{L:.0f} m", ha="right", va="top", fontsize=FS_KEY)


def map_keys(fig, x, y, entries):
    """One row of keys for the map figures, in figure points."""
    for kind, name in entries:
        if kind == "ref":
            line_pt(fig, [x, x + 14], [y, y], color=INK, lw=REF_LW, solid_capstyle="butt")
        elif kind == "beam":
            line_pt(fig, [x, x + 14], [y, y], color=STEER, lw=BEAM_LW, ls=BEAM_DASH)
        elif kind == "pf":
            line_pt(fig, [x, x + 14], [y, y], color=STEER, lw=FILTER_LW)
        elif kind == "cand":
            line_pt(fig, [x, x + 14], [y, y], color=STEER, lw=0.6, alpha=0.45)
        elif kind == "start":
            line_pt(fig, [x + 7], [y], marker="o", ms=4.2, mfc="white", mec=INK, mew=1.0, ls="none")
        tx = text_pt(fig, x + 17.5, y, name, ha="left", va="center_baseline", fontsize=FS)
        fig.canvas.draw()
        x += 17.5 + tx.get_window_extent().width * 72.0 / fig.dpi + 12.0


def fig_examples(b, out_dir):
    """Six example windows in a row (text width): the GNSS reference and the two recovered paths on the road map. A
    row of camera frames is added only when every window of the bundle carries one (collected with --camera)."""
    rc()
    ex = b["examples"]
    n = len(ex)
    frames = all(w.get("frame") is not None for w in ex)
    W, side, gap = TEXT_PT, 2.0, 5.0
    pw = (W - 2 * side - (n - 1) * gap) / n
    fh = pw * ex[0]["frame"].shape[0] / ex[0]["frame"].shape[1] if frames else 0.0   # the frame keeps its own aspect
    y_keys, y_info = 6.0, 13.0                              # key row, then two lines of errors and the scale bar
    y_map = y_info + 18.0
    H = y_map + pw + (fh + 3.0 if frames else 0.0) + 11.5
    fig = new_fig(W, H)
    for k, w in enumerate(ex):
        x0 = side + k * (pw + gap)
        map_panel(add_axes(fig, x0, y_map, pw, pw), w, ("ref", "beam", "pf", "start"))
        if frames:
            axf = add_axes(fig, x0, y_map + pw + 3.0, pw, fh)
            axf.imshow(w["frame"], aspect="auto")
            axf.axis("off")
        text_pt(fig, x0, H - 2.0, f"({'abcdefghij'[k]}) {w['label']}", ha="left", va="top", fontsize=FS_TITLE, color=INK)
        text_pt(fig, x0, y_info + 14.5, f"beam {w['ade_beam']:.1f} m", ha="left", va="top", fontsize=FS_KEY)
        text_pt(fig, x0, y_info + 7.0, f"filter {w['ade_pf']:.1f} m", ha="left", va="top", fontsize=FS_KEY)
        scale_bar(fig, w, x0 + pw, y_info + 11.0, pw / (w["box"][1] - w["box"][0]))
    map_keys(fig, side, y_keys, [("ref", "GNSS reference"), ("beam", "offline beam"), ("pf", "online filter"), ("start", "given start"),
                                 (None, "errors: five-minute ADE")] + ([(None, "camera: display only")] if frames else []))
    save(fig, "fig_examples", out_dir)


def fig_pipeline(b, out_dir):
    """The pipeline on one window (text width): the two CAN signals, what the attacker is given, the candidate paths of
    the beam with the path of the filter, and the scoring against the reference. When the window carries a camera frame
    (collected with --camera), panel 1 shows it above the signals with the words "display only" next to it, the figure
    is taller and the maps are square; the frame is never an input of any method."""
    rc()
    w = b["pipeline"]
    frame = w.get("frame")
    W, side, gap = TEXT_PT, 2.0, 9.0
    H = PIPE_H_CAM if frame is not None else PIPE_H
    y_keys, y_info, top = 6.0, 13.0, 11.5
    y_map = y_info + 10.0
    mh = H - top - y_map
    mw = mh * (w["box"][1] - w["box"][0]) / (w["box"][3] - w["box"][2])   # the aspect of the collected map box
    x_maps = W - side - 3 * mw - 2 * gap
    fig = new_fig(W, H)
    # (1) the camera frame (display only) and the two signals
    lx = side + 24.0
    lw_ = x_maps - gap - 4.0 - lx
    fr_h = 0.0
    if frame is not None:
        fw = 0.62 * lw_
        fh = fw * frame.shape[0] / frame.shape[1]
        fy = H - top - 1.0 - fh
        axf = add_axes(fig, lx, fy, fw, fh)
        axf.imshow(frame, aspect="auto")
        axf.axis("off")
        text_pt(fig, lx + fw + 3.0, fy + fh, "camera\nframe:\ndisplay\nonly", ha="left", va="top", fontsize=FS_KEY)
        fr_h = fh + 5.0
    ph = (H - top - fr_h - y_info - 8.5 - 8.0 - 9.0) / 2.0
    t, v, d = w["can"][:, 0], w["can"][:, 1], w["can"][:, 2]
    for i, (vals, name, col) in enumerate(((v, "speed (m/s)", SPEED), (d, "steering-wheel angle (deg)", STEER))):
        y0 = y_info + 8.5 + (1 - i) * (ph + 9.0)
        ax = add_axes(fig, lx, y0, lw_, ph)
        ax.plot(t, vals, color=col, lw=0.8, zorder=3)
        ax.set_xlim(0, 300)
        ax.set_xticks([0, 150, 300], ["0", "150", "300 s"] if i else ["", "", ""])
        lo_, hi_ = float(np.nanmin(vals)), float(np.nanmax(vals))
        step = next(s_ for s_ in (5, 10, 20, 50, 100, 200, 500) if (hi_ - min(lo_, 0.0)) / s_ <= 2.6)
        ticks = np.arange(step * math.floor(min(lo_, 0.0) / step), hi_ + 0.5 * step, step)
        ax.set_yticks(ticks, [f"{x:g}".replace("-", "−") for x in ticks])
        ax.set_ylim(ticks[0] - 0.08 * (ticks[-1] - ticks[0]), max(hi_, ticks[-1]) + 0.08 * (ticks[-1] - ticks[0]))
        ax.grid(axis="x", visible=False)
        text_pt(fig, lx, y0 + ph + 1.5, name, ha="left", va="bottom", fontsize=FS_KEY)
    titles = ["(1) CAN signals", "(2) Start, heading, map", "(3) Candidate paths", "(4) Score vs reference"]
    text_pt(fig, side, H - 2.0, titles[0], ha="left", va="top", fontsize=FS_TITLE, color=INK)
    for k, layers in enumerate((("heading", "start"), ("cand", "beam", "pf", "start"), ("ref", "beam", "pf", "start"))):
        x0 = x_maps + k * (mw + gap)
        map_panel(add_axes(fig, x0, y_map, mw, mh), w, layers)
        text_pt(fig, x0, H - 2.0, titles[k + 1], ha="left", va="top", fontsize=FS_TITLE, color=INK)
    x4 = x_maps + 2 * (mw + gap)
    text_pt(fig, x4, y_info + 7.0, f"ADE: beam {w['ade_beam']:.1f} m, filter {w['ade_pf']:.1f} m", ha="left", va="top", fontsize=FS_KEY)
    scale_bar(fig, w, x_maps + mw, y_info + 5.5, mw / (w["box"][1] - w["box"][0]))
    map_keys(fig, side, y_keys, [("start", "given start"), ("cand", "beam, other candidates"), ("beam", "beam, best path"), ("pf", "online filter"),
                                   ("ref", "GNSS reference")])
    save(fig, "fig_pipeline", out_dir)


def heavy_figures(a):
    """examples and pipeline: drawn from WINDOWS_NPZ; the file is (re)built only with --allow-heavy."""
    if a.allow_heavy:
        if chain_active() and not a.ignore_chain:
            sys.exit("a benchmark run is active on this machine (run_baseline.py): the heavy figures wait (--ignore-chain overrides)")
        save_windows(collect_windows(a.run, a.camera), a.windows)
        print(f"windows -> {a.windows}")
    if not os.path.exists(a.windows):
        sys.exit(f"{a.windows} does not exist: collect it once with --allow-heavy (map tiles, decoded drives, predictions)")
    b = load_windows(a.windows)
    if "examples" in a.figs:
        fig_examples(b, a.out_dir)
    if "pipeline" in a.figs:
        fig_pipeline(b, a.out_dir)


def main():
    light = ["cdf", "horizon", "start_horizon", "start_lock", "dataset", "topk", "robust"]
    ap = argparse.ArgumentParser()
    ap.add_argument("--figs", nargs="+", default=light, choices=light + ["examples", "pipeline"])
    ap.add_argument("--run", default="icde_v11", help="main run of the score table (fig_cdf)")
    ap.add_argument("--fold", default="test", choices=list(FOLD_NAME), help="group of fig_cdf, fig_horizon and fig_topk (the published figures show the test group)")
    ap.add_argument("--cdf-rows", default="board", choices=("board", "all"),
                    help="fig_cdf: only curves whose row is on the trimmed main board (default), or all fifteen of the published figure")
    ap.add_argument("--out-dir", default=OUT)
    ap.add_argument("--allow-heavy", action="store_true", help="examples and pipeline: collect the windows (map tiles, decoded drives, predictions)")
    ap.add_argument("--ignore-chain", action="store_true", help="with --allow-heavy: collect although a benchmark run is active")
    ap.add_argument("--camera", action="store_true", help="with --allow-heavy: also read one camera frame per example window (CANTRAJ_VIDEOS)")
    ap.add_argument("--windows", default=WINDOWS_NPZ, help="file of the collected windows (examples and pipeline)")
    a = ap.parse_args()
    if "cdf" in a.figs:
        fig_cdf(a.run, a.fold, a.out_dir, a.cdf_rows)
    if "horizon" in a.figs:
        fig_horizon(a.fold, a.out_dir)
    if "start_horizon" in a.figs:
        fig_start_horizon(a.fold, a.out_dir)
    if "start_lock" in a.figs:
        fig_start_lock(a.out_dir)
    if "dataset" in a.figs:
        copy_dataset(a.out_dir)
    if "topk" in a.figs:
        fig_topk(a.fold, a.out_dir)
    if "robust" in a.figs:
        fig_robust(a.out_dir)
    if {"examples", "pipeline"} & set(a.figs):
        heavy_figures(a)


if __name__ == "__main__":
    main()
