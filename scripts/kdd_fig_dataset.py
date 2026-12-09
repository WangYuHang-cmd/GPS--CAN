#!/usr/bin/env python3
"""Dataset statistics strip for the KDD paper: full text width of the two-column ACM page (504 pt = 7.0 in), 1.45 in high,
drawn at final size (7 pt text, 7.5 pt panel titles). Four panels read from reports/kdd/tables (kdd_dataset_stats.py):
  (a) drives per driver   share of drivers per bin; the bins double in width (1, 2, 3-4, 5-8, ...), the last one is open.
                          The note on the last row gives the share of all drives that the drivers of that bin hold.
  (b) drive duration      share of drives per 5-minute bin up to 60 minutes; one pooled bar for 60 minutes or more, in the
                          lighter tone and behind a break of the axis (it is not a 5-minute bin); median line
  (c) vehicle brand       share of drives of the named brands (the largest brands that may be named, see the driver rule
                          of kdd_dataset_stats.py); the bar "N others" pools the N further brands, in the lighter tone
                          and set apart. Drives whose platform is unconfirmed (release only) are in no bar: the script
                          prints their share, and the caption has to give it.
  (d) validated signals   share of drives on which the availability check marks each signal as valid, each bar against
                          the whole (100 %). The remainder is not "signal absent": most of it has the status
                          undetermined (dataset_dist_signal.csv has the split).
One neutral colour for the single-series panels and a lighter tone of it for pooled bars; in (d) speed and steering angle
wear the paper's signal colours (blue, orange: the first two slots of the validated palette of icde_figures.py), the
other signals stay neutral. Every bar is named by a text label, so the figure does not depend on colour. No number is
typed here: labels come from the CSV files; the labels of one panel share one precision.
Fonts are embedded as TrueType (pdf.fonttype 42). Outputs: reports/kdd/figures/fig_dataset_stats.pdf and .png (300 dpi);
the PDF carries no creation date, so the same tables give the same file.

    python scripts/kdd_fig_dataset.py [--population release|benchmark] [--out-dir DIR]"""
import argparse
import math
import os
import re
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.font_manager import FontProperties  # noqa: E402
from matplotlib.transforms import blended_transform_factory  # noqa: E402

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cantraj import paths  # noqa: E402
from icde_macros import pct  # noqa: E402  (number format of the macros; icde_macros.main is never called)
from kdd_dataset_stats import share  # noqa: E402  (the number format of the macro file: labels and text agree)

TABLES = os.path.join(paths.REPORTS, "kdd", "tables")
FIG_DIR = os.path.join(paths.REPORTS, "kdd", "figures")
NAME = "fig_dataset_stats"
W_PT, H_PT = 504.0, 104.4                                  # 7.0 in x 1.45 in
FS, FS_TITLE = 7.0, 7.5
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e6e5e1"           # as icde_figures.py
SPEED, STEER = "#2a78d6", "#eb6834"                         # the paper's signal colours
NEUTRAL = "#7d7c78"
POOLED = "#b3b2ad"                                         # lighter tone of the neutral: a bar that pools several categories or bins
TRACK = "#cfcec9"                                          # the whole (100 %) behind the bars of panel (d); 1.6:1 on white
BAR_PT = 5.2                                               # bar thickness of the three bar panels
LEFT, RIGHT, GAP = 2.0, 3.0, 13.0                          # outer margins and the gap between panels, pt
TOP_PLOT = H_PT - 13.5                                     # plot top (title above)
BOT_BARS, BOT_HIST = 11.5, 21.5                            # plot bottom: bar panels (label below), histogram (ticks and label below)
PLOT_WEIGHT = {"a": 1.12, "b": 1.15, "c": 0.95, "d": 0.9}
POOL_GAP = 0.35                                            # rows of extra space above the pooled bar of panel (c)
SIGNAL_ROWS = (("speed", "speed", SPEED), ("steer_angle", "steering angle", STEER), ("pedal_flags", "pedal-pressed flags", NEUTRAL),
               ("imu_50hz", "inertial sensor ≥ 50 Hz", NEUTRAL), ("accel_pedal", "accel. pedal position", NEUTRAL), ("yaw_rate_can", "CAN yaw rate", NEUTRAL))
BRAND_NAME = {"GWM": "GWM", "BYD": "BYD"}
OVERFLOW_MIN = 60                                          # minutes: bins from here on are pooled into one bar
FORBIDDEN = re.compile(r"dongle|route|driver_\d|drive_\d|\b[0-9a-f]{16}\b|/(?:home|data)/", re.I)


def rc():
    plt.rcParams.update({"pdf.fonttype": 42, "ps.fonttype": 42, "font.family": "DejaVu Sans", "font.size": FS, "text.color": INK2,
                         "axes.edgecolor": INK2, "axes.labelcolor": INK2, "axes.linewidth": 0.6, "xtick.color": INK2, "ytick.color": INK2,
                         "xtick.labelsize": FS, "ytick.labelsize": FS, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
                         "xtick.major.size": 2.0, "ytick.major.size": 2.0, "xtick.major.pad": 2.0, "ytick.major.pad": 2.0,
                         "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 300, "savefig.dpi": 300})


def load(pop):
    def rd(name):
        d = pd.read_csv(os.path.join(TABLES, f"dataset_dist_{name}.csv"))
        return d[d.population == pop]
    st = pd.read_csv(os.path.join(TABLES, "dataset_stats.csv"))
    st = st[st.population == pop].set_index("key").value
    mins = rd("drive_minutes")
    return dict(per=rd("drives_per_driver"), mins=mins[mins.measure == "drive"], brand=rd("brand"), signal=rd("signal").set_index("signal"), st=st)


def text_w(fig, s, size=FS):
    w, _, _ = fig.canvas.get_renderer().get_text_width_height_descent(s, FontProperties(family="DejaVu Sans", size=size), ismath=False)
    return w * 72.0 / fig.dpi


def range_label(lo, hi):
    """Tick label of an integer bin [lo, hi): 1, 3-4, 33+ (ASCII hyphen)."""
    if pd.isna(hi):
        return f"{int(lo)}+"
    return str(int(lo)) if int(hi) - int(lo) == 1 else f"{int(lo)}-{int(hi) - 1}"


def share_labels(values):
    """Per cent labels of one panel in one precision: the decimals that share() needs for the most demanding value
    (a share that would print as 0 or 100 without being either), applied to every label of the panel."""
    d = max(len(share(v).partition(".")[2]) for v in values)
    return [pct(float(v), d) for v in values]


def bar_panel(fig, ax, labels, values, colors, track=None, ypos=None):
    """Horizontal bars from one baseline, first row on top; values are shares of 1, drawn and labelled in per cent, the
    label next to each bar (or right of the track when the bars are drawn against the whole). ypos: row positions when
    a row is set apart. Returns the width of each value label in points."""
    ypos = list(range(len(labels))) if ypos is None else list(ypos)
    span = ypos[-1] + 1.0                                  # rows of the panel, gaps included
    x0, y0, w, h = [v * s for v, s in zip(ax.get_position().bounds, (W_PT, H_PT, W_PT, H_PT))]
    thick = BAR_PT / (h / span)                            # bar thickness in row units
    labels_v, values = share_labels(values), [100.0 * float(v) for v in values]
    widths = [text_w(fig, s) for s in labels_v]
    num_w = max(widths) + 3.5
    full = track if track is not None else max(values)
    ax.set_xlim(0, full * w / (w - num_w))
    ax.set_ylim(span - 0.5, -0.5)
    if track is not None:
        ax.barh(ypos, [track] * len(ypos), height=thick, color=TRACK, lw=0, zorder=1)
    ax.barh(ypos, values, height=thick, color=colors, lw=0, zorder=2)
    for y, v, s in zip(ypos, values, labels_v):
        if track is not None:
            ax.text(1.0, y, s, transform=blended_transform_factory(ax.transAxes, ax.transData), ha="right", va="center_baseline", color=INK2)
        else:
            ax.annotate(s, (v, y), xytext=(2.5, 0), textcoords="offset points", ha="left", va="center_baseline", color=INK2)
    ax.set_yticks(ypos, labels)
    ax.tick_params(axis="y", length=0, pad=3.0)
    ax.set_xticks([])
    ax.spines["bottom"].set_visible(False)
    return widths


def draw(pop):
    rc()
    d = load(pop)
    fig = plt.figure(figsize=(W_PT / 72.0, H_PT / 72.0))
    # rows of the three bar panels
    per = d["per"]
    a_lab, a_val = [range_label(lo, hi) for lo, hi in zip(per.lo, per.hi)], list(per.share_drivers)
    assert pd.isna(per.hi.iloc[-1]), "the last bin of drives per driver is meant to be the open one"
    br = d["brand"]
    named, other, unc = br[~br.brand.isin(["other", "unconfirmed"])].sort_values("rank"), br[br.brand == "other"], br[br.brand == "unconfirmed"]
    assert len(other) == 1 and len(named) >= 1
    n_other = int(other.n_brands.iloc[0])
    c_lab = [BRAND_NAME.get(b, b.title()) for b in named.brand] + [f"{n_other} other{'' if n_other == 1 else 's'}"]
    c_val = list(named.share_drives) + [float(other.share_drives.iloc[0])]
    c_col = [NEUTRAL] * len(named) + [POOLED]
    c_pos = list(range(len(named))) + [len(named) + POOL_GAP]
    not_shown = float(unc.share_drives.sum())               # drives whose platform is unconfirmed: in no bar of (c)
    assert abs(sum(c_val) + not_shown - 1.0) < 1e-4
    d_lab, d_val, d_col = [r[1] for r in SIGNAL_ROWS], [float(d["signal"].share_valid[r[0]]) for r in SIGNAL_ROWS], [r[2] for r in SIGNAL_ROWS]
    assert d_val == sorted(d_val, reverse=True), "signal rows are meant to be ranked"
    # layout in points: label area left of every plot, the rest shared between the plots
    lab = {"a": max(text_w(fig, s) for s in a_lab) + 4.0, "b": 25.0, "c": max(text_w(fig, s) for s in c_lab) + 4.0, "d": max(text_w(fig, s) for s in d_lab) + 4.0}
    free = W_PT - LEFT - RIGHT - 3 * GAP - sum(lab.values())
    ax, x, x0 = {}, LEFT, {}
    for k in "abcd":
        pw = free * PLOT_WEIGHT[k] / sum(PLOT_WEIGHT.values())
        bot = BOT_HIST if k == "b" else BOT_BARS
        x0[k] = x
        ax[k] = fig.add_axes([(x + lab[k]) / W_PT, bot / H_PT, pw / W_PT, (TOP_PLOT - bot) / H_PT])
        x += lab[k] + pw + GAP
    titles = {"a": "(a) Drives per driver", "b": "(b) Drive duration", "c": "(c) Vehicle brand", "d": "(d) Validated signals"}
    below = {"a": "% of drivers", "b": "drive duration (min)", "c": "% of drives", "d": "% of drives"}
    for k in "abcd":
        fig.text(x0[k] / W_PT, (H_PT - 2.0) / H_PT, titles[k], ha="left", va="top", fontsize=FS_TITLE, color=INK)
        b = ax[k].get_position()
        fig.text((b.x0 + b.x1) / 2, 2.0 / H_PT, below[k], ha="center", va="bottom", fontsize=FS, color=INK2)

    # (a) drives per driver; the open top bin also says which share of all drives its drivers hold
    widths = bar_panel(fig, ax["a"], a_lab, a_val, NEUTRAL)
    top_share = share_labels([per.share_drives.iloc[-1]])[0]
    ax["a"].annotate(f"({top_share}% of drives)", (100.0 * a_val[-1], len(a_val) - 1), xytext=(2.5 + widths[-1] + 3.0, 0), textcoords="offset points",
                     ha="left", va="center_baseline", color=INK2)

    # (b) drive duration: 5-minute bins below 60 minutes, then one pooled bar in the lighter tone behind a break of the axis
    m = d["mins"]
    reg, over = m[m.lo < OVERFLOW_MIN], m[m.lo >= OVERFLOW_MIN]
    assert (reg.hi - reg.lo == 5).all() and reg.hi.max() == OVERFLOW_MIN
    a = ax["b"]
    a.bar(reg.lo, 100 * reg.share_drives, width=5, align="edge", color=NEUTRAL, edgecolor="white", linewidth=0.5, zorder=2)
    ox = OVERFLOW_MIN + 4
    a.bar([ox], [100 * over.share_drives.sum()], width=5, align="edge", color=POOLED, edgecolor="white", linewidth=0.5, zorder=2)
    a.set_xlim(0, ox + 5.5)
    a.spines["bottom"].set_bounds(0, OVERFLOW_MIN)          # the axis of the 5-minute bins ends at 60; the pooled bar has its own piece
    a.plot([ox, ox + 5], [0, 0], color=INK2, lw=0.6, solid_capstyle="projecting", clip_on=False, zorder=4)
    a.set_xticks([0, 15, 30, 45, ox + 2.5], ["0", "15", "30", "45", f"{OVERFLOW_MIN}+"])
    ymax = 100 * max(reg.share_drives.max(), over.share_drives.sum())
    step = 10 if ymax > 15 else 5
    last = step * math.ceil(ymax / step) if step * math.ceil(ymax / step) <= 1.12 * ymax else step * math.floor(ymax / step)
    band = 10.0 / (TOP_PLOT - BOT_HIST)                    # the top 10 pt of the plot are kept free for the median label
    ytop = 1.02 * max(ymax, last) / (1.0 - band)
    a.set_ylim(0, ytop)
    a.set_yticks(range(0, last + 1, step))
    a.set_ylabel("% of drives", labelpad=1.5)
    a.grid(axis="y", color=GRID, lw=0.5, zorder=0)
    a.set_axisbelow(True)
    med = float(d["st"]["drive_minutes.median"])
    a.axvline(med, color=INK, lw=0.7, zorder=3)
    a.annotate(f"median {med:.0f} min", (med, ytop), xytext=(3, -1), textcoords="offset points", ha="left", va="top", color=INK2)

    # (c) brand shares and (d) validated signals
    bar_panel(fig, ax["c"], c_lab, c_val, c_col, ypos=c_pos)
    bar_panel(fig, ax["d"], d_lab, d_val, d_col, track=100.0)
    notes = [f"(a) open top bin {a_lab[-1]}: {share(per.share_drivers.iloc[-1])} % of drivers, {top_share} % of drives",
             f"(b) the bar {OVERFLOW_MIN}+ pools {share(over.share_drives.sum())} % of drives",
             f"(c) {len(named)} named brands, '{c_lab[-1]}' pools {n_other} brands; in no bar: {share(not_shown) if not_shown else '0'} % of drives (platform unconfirmed)"]
    return fig, notes


def check_layout(fig):
    """No text leaves the canvas, no two texts overlap, no text sits on a bar."""
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    texts = [t for t in fig.findobj(matplotlib.text.Text) if t.get_visible() and t.get_text().strip()]
    boxes = [(t.get_text(), t.get_window_extent(r)) for t in texts]
    fb = fig.bbox
    out = [s for s, b in boxes if b.x0 < fb.x0 - 0.5 or b.x1 > fb.x1 + 0.5 or b.y0 < fb.y0 - 0.5 or b.y1 > fb.y1 + 0.5]
    assert not out, f"text outside the canvas: {out}"
    hit = lambda p, q: min(p.x1, q.x1) - max(p.x0, q.x0) > 0.5 and min(p.y1, q.y1) - max(p.y0, q.y0) > 0.5
    clash = [(boxes[i][0], boxes[j][0]) for i in range(len(boxes)) for j in range(i + 1, len(boxes)) if hit(boxes[i][1], boxes[j][1])]
    assert not clash, f"overlapping texts: {clash}"
    bars = [p.get_window_extent(r) for a in fig.axes for p in a.patches if p.get_facecolor()[:3] != matplotlib.colors.to_rgb(TRACK)]
    on_bar = sorted({s for s, b in boxes for q in bars if q.width > 0.5 and q.height > 0.5 and hit(b, q)})
    assert not on_bar, f"text on a bar: {on_bar}"
    sizes = sorted({round(t.get_fontsize(), 2) for t in texts})
    assert sizes[0] >= 7.0 and sizes[-1] <= 8.0, sizes
    bad = [s for s, _ in boxes if FORBIDDEN.search(s)]
    assert not bad, f"identifier gate: {bad}"
    return len(texts), sizes


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--population", default="release", choices=("release", "benchmark"))
    ap.add_argument("--out-dir", default=FIG_DIR, help="directory for the two files (default: reports/kdd/figures)")
    a = ap.parse_args()
    fig, notes = draw(a.population)
    n_text, sizes = check_layout(fig)
    os.makedirs(a.out_dir, exist_ok=True)
    fig.savefig(os.path.join(a.out_dir, f"{NAME}.pdf"), facecolor="white", metadata={"CreationDate": None})   # no date: same tables, same bytes
    fig.savefig(os.path.join(a.out_dir, f"{NAME}.png"), facecolor="white")
    with open(os.path.join(a.out_dir, f"{NAME}.pdf"), "rb") as f:
        assert b"/Type3" not in f.read().replace(b" ", b""), "a Type 3 font is embedded"
    w, h = fig.get_size_inches()
    plt.close(fig)
    print(f"{NAME}: population {a.population}, {w:.2f} x {h:.2f} in, {n_text} texts, font sizes {sizes} pt -> {a.out_dir}")
    for s in notes:
        print("  for the caption:", s)


if __name__ == "__main__":
    main()
