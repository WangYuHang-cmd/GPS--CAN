"""Start-position prior for the map decoders (KDD experiment E1; research rows, not the frozen main board).

The benchmark hands every method the exact start p0. Here a method is given only a disc of radius R that contains the
start, and no start heading. Everything the method receives is a function of the disc centre c, never of p0:

  - centre: one unit offset u per DRIVE, u = sqrt(U1) * (cos 2 pi U2, sin 2 pi U2) with U1, U2 from
    episode_rng(drive_key, "start_prior"), and c_R = p0 + R * u in the episode frame. p0 is then uniform in the disc
    around c_R, and the discs of one drive are nested across R (|c_R2 - c_R1| = (R2 - R1) |u| <= R2 - R1);
  - method frame: the local frame centred on c (EpisodeInit.p0 = c, theta0 = None, prior_radius_m = R);
  - visible map: the tiles within min(r(D), cap) of c, with the unchanged radius rule r(D);
  - initial states: every directed road edge inside the disc of radius R + MARGIN_M around c (the margin is the start
    search radius of the exact-start decoders: a start fix at the disc border can lie that far from its road).

Predictions come back in the centre frame and are converted to the episode frame with `to_episode_frame` before they
are written, so the scorer and the prediction file format are unchanged.

The road graph is built per window by `centre_view`, whose only arguments are the tile directory, the centre and the
map radius: the tiles around the centre, in the local frame centred on the centre. The per-drive graph of the
exact-start runs is not used in this mode, because its frame origin is the mean of the true window starts of the drive
(for a drive with one window of the class, the true start itself).
"""
from __future__ import annotations

import dataclasses
import math
import os

import numpy as np

from .geo import LocalFrame
from .perturb import episode_rng

SEED_TAG = "start_prior"       # seed string of the centre draw: episode_rng("<driver>/<drive>", SEED_TAG)
MARGIN_M = 50.0                # states are placed on roads within R + MARGIN_M of the centre


def parse_spec(spec):
    """'radius_m=1000' -> {'radius_m': 1000.0}. Only radius_m is known; it must be positive (the exact start is the
    runner without the flag)."""
    out = {}
    for part in (spec or "").split(","):
        part = part.strip()
        if not part:
            continue
        k, v = part.split("=")
        if k.strip() != "radius_m":
            raise ValueError(f"unknown start-prior field {k.strip()!r}; known: radius_m")
        out["radius_m"] = float(v)
    if not out.get("radius_m", 0.0) > 0.0:
        raise ValueError("start prior needs radius_m > 0 (run without the flag for the exact start)")
    return out


def unit_offset(drive_key: str):
    """Offset of the disc centre from the true start in units of the radius: uniform in the unit disc, one per drive."""
    rng = episode_rng(drive_key, SEED_TAG)
    u1, u2 = float(rng.random()), float(rng.random())
    r = math.sqrt(u1)
    return r * math.cos(2.0 * math.pi * u2), r * math.sin(2.0 * math.pi * u2)


def centre(ep, radius_m):
    """(lat, lon) of the prior centre of episode `ep` for radius R: p0 + R * u(drive) in the episode frame."""
    ux, uy = unit_offset(f"{ep.driver}/{ep.drive}")
    lat, lon = ep.frame.to_lla(float(radius_m) * ux, float(radius_m) * uy)
    return float(lat), float(lon)


def prior_init(init, lat, lon, radius_m):
    """The initialisation a method receives under the prior: the centre as p0, no heading, no start shift, the radius.
    Times (t0, t_end) are kept; nothing of the true start position remains."""
    return dataclasses.replace(init, p0_lat=float(lat), p0_lon=float(lon), theta0=None, dx_m=0.0, dy_m=0.0,
                               prior_radius_m=float(radius_m))


def centre_view(tiles_dir, c_lat, c_lon, map_radius_m):
    """The road map a method receives under the prior, built from the disc centre alone (no argument carries the true
    start): the tiles that intersect the disc of `map_radius_m` around the centre, one graph of those tiles in the local
    frame centred on the centre, and the view of that graph from the same frame with those tiles visible (the
    visibility rule of the exact-start runs: an edge with at least one end node in a visible tile).
    Returns (view, frame, n_absent): view is None when none of the tiles is present; n_absent counts the needed tiles
    that the map does not have (the window then runs with the present tiles)."""
    from .maps.graph import EpisodeGraphView, build_graph_tiles
    from .maps.osm import tiles_in_radius
    frame = LocalFrame(float(c_lat), float(c_lon))
    need = tiles_in_radius(float(c_lat), float(c_lon), float(map_radius_m))
    n_absent = sum(not os.path.exists(os.path.join(tiles_dir, f"t{i}_{j}", "ways.parquet")) for i, j in need)
    g = build_graph_tiles(tiles_dir, need, frame)
    view = EpisodeGraphView(g, frame, visible_tiles=need) if g is not None else None
    return view, frame, int(n_absent)


def _centre_xy(g):
    """The origin of the method frame in the coordinates of the underlying graph (a view converts; a bare graph is its own frame)."""
    return g._to_graph(0.0, 0.0) if hasattr(g, "_to_graph") else (0.0, 0.0)


def disc_intervals(g, radius_m, margin_m=MARGIN_M):
    """Directed edges of `g` (a DriveGraph or an EpisodeGraphView centred on the prior centre) that cross the disc of
    radius R + margin around the origin, in ascending edge order, with the offset interval [lo, hi] (metres from the
    tail node) of each edge that lies inside the disc. Only visible edges of a view are returned."""
    rho = float(radius_m) + float(margin_m)
    es = np.sort(np.asarray(g.nearest_edges(0.0, 0.0, rho), dtype=np.int64))
    if len(es) == 0:
        return es, np.zeros(0), np.zeros(0)
    cx, cy = _centre_xy(g)
    a = g.node_xy[g.u[es]] - np.array([cx, cy])
    d = g.node_xy[g.v[es]] - g.node_xy[g.u[es]]
    L = g.length[es]
    A = np.einsum("ij,ij->i", d, d)                       # |a + t d|^2 <= rho^2 on t in [0, 1]
    B = np.einsum("ij,ij->i", a, d)
    C = np.einsum("ij,ij->i", a, a) - rho * rho
    disc = B * B - A * C
    ok = (A > 0) & (disc >= 0)
    A1 = np.where(ok, A, 1.0)
    sq = np.sqrt(np.where(ok, disc, 0.0))
    lo = np.clip((-B - sq) / A1, 0.0, 1.0)
    hi = np.clip((-B + sq) / A1, 0.0, 1.0)
    keep = ok & (hi > lo)
    return es[keep], (lo * L)[keep], (hi * L)[keep]


def disc_states(g, radius_m, spacing_m, rng, n_min=1, n_max=None, n=None, margin_m=MARGIN_M):
    """Initial (edge, offset) states for the particle filter: systematic sampling along the concatenated in-disc length
    of every directed edge (one random phase from `rng`), so each edge receives states in proportion to its length
    inside the disc and both directions of a two-way road are present. The count is ceil(L / spacing) (or `n` when no
    spacing is given), clipped to [n_min, n_max]. Returns (edges int64, offsets float64, info) with
    info = road_m (directed road length inside the disc), n, n_uncapped, capped, spacing_m (the spacing used)."""
    es, lo, hi = disc_intervals(g, radius_m, margin_m)
    seg = hi - lo
    L = float(seg.sum())
    if not L > 0.0:
        raise ValueError("no drivable road inside the start disc")
    n_raw = int(math.ceil(L / float(spacing_m))) if spacing_m else int(n)
    n_use = max(int(n_min), n_raw)
    capped = bool(n_max is not None and n_use > int(n_max))
    if capped:
        n_use = int(n_max)
    step = L / n_use
    pos = (float(rng.random()) + np.arange(n_use)) * step
    cum = np.concatenate([[0.0], np.cumsum(seg)])
    k = np.clip(np.searchsorted(cum, pos, side="right") - 1, 0, len(es) - 1)
    off = np.minimum(lo[k] + (pos - cum[k]), hi[k])
    info = dict(road_m=L, n=int(n_use), n_uncapped=int(n_raw), capped=capped, spacing_m=float(step))
    return es[k], off, info


def disc_bin_states(g, radius_m, bin_m, margin_m=MARGIN_M):
    """Initial states for the beam search: one state per (edge, offset bin of `bin_m` metres) that the disc touches, at
    the bin centre clipped to the in-disc interval. Deterministic (the beam uses no random numbers). Returns
    (edges int64, offsets float64, road_m)."""
    es, lo, hi = disc_intervals(g, radius_m, margin_m)
    if len(es) == 0:
        return es, np.zeros(0), 0.0
    b0 = np.floor(lo / bin_m).astype(np.int64)
    b1 = np.maximum(np.ceil(hi / bin_m).astype(np.int64) - 1, b0)
    cnt = b1 - b0 + 1
    rep = np.repeat(np.arange(len(es)), cnt)
    first = np.cumsum(cnt) - cnt
    b = b0[rep] + (np.arange(int(cnt.sum())) - first[rep])
    off = np.clip((b + 0.5) * bin_m, lo[rep], hi[rep])
    return es[rep], off, float((hi - lo).sum())


def successor_table(g):
    """Padded successor arrays of a graph or an episode view: the array form of `g.succ(e)` for every edge.
    succ[e, :n[e]] are the edges leaving the head node of e in ascending edge order (the order of `succ`), turn
    restrictions applied and, for a view, only visible edges; succ[e, n[e]:] = -1. uturn[e, k] flags the reverse edge.
    Rows of edges that carry an `only` / `no` restriction are filled from the graph's own succ(e)."""
    base = g.g if hasattr(g, "g") else g
    visible = getattr(g, "visible", None)
    E = len(base.u)
    start = base._out_ptr[base.v]
    deg = base._out_ptr[base.v + 1] - start
    K = int(deg.max()) if E else 0
    pad = np.full((E, K), -1, dtype=np.int32)
    for k in range(K):
        has = deg > k
        pad[has, k] = base._out_sorted[start[has] + k]
    for e in sorted(set(base.only) | {a for a, _ in base.forbid}):
        row = [s[0] for s in base.succ(int(e))]
        pad[e, :] = -1
        pad[e, :len(row)] = row
    if visible is not None and E and K:
        ok = (pad >= 0) & visible[np.maximum(pad, 0)]
        rows = np.flatnonzero(((pad >= 0) & ~ok).any(axis=1))      # rows that lose a successor: compact them
        if len(rows):
            sub = np.where(ok[rows], pad[rows], -1)
            order = np.argsort(sub < 0, axis=1, kind="stable")
            pad[rows] = np.take_along_axis(sub, order, axis=1)
    n = (pad >= 0).sum(axis=1).astype(np.int32)
    uturn = (pad >= 0) & (pad == base.reverse[:, None])
    return pad, n, uturn


def frame_rotation(src_frame, dst_frame):
    """Angle to add to a heading expressed in `src_frame` to express it in `dst_frame` (the meridian convergence
    between the two origins, measured at the source origin)."""
    lat0, lon0 = src_frame.to_lla(0.0, 0.0)
    latn, lonn = src_frame.to_lla(0.0, 100.0)
    x0, y0 = dst_frame.to_enu(lat0, lon0)
    xn, yn = dst_frame.to_enu(latn, lonn)
    return float(math.atan2(float(yn) - float(y0), float(xn) - float(x0)) - math.pi / 2.0)


def to_episode_frame(df, prior_frame: LocalFrame, ep_frame: LocalFrame):
    """Prediction frame (pred_x_m, pred_y_m, optional pred_theta_rad) from the centre frame to the episode frame, exactly
    through WGS-84. Every other column is kept."""
    out = df.copy()
    lat, lon = prior_frame.to_lla(df["pred_x_m"].to_numpy(dtype=float), df["pred_y_m"].to_numpy(dtype=float))
    x, y = ep_frame.to_enu(lat, lon)
    out["pred_x_m"], out["pred_y_m"] = x, y
    if "pred_theta_rad" in out.columns:
        th = out["pred_theta_rad"].to_numpy(dtype=float) + frame_rotation(prior_frame, ep_frame)
        out["pred_theta_rad"] = (th + math.pi) % (2.0 * math.pi) - math.pi
    return out
