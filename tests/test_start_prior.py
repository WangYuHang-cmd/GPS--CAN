"""Start-position prior for the map decoders (KDD experiment E1).

Part A (golden arrays): the default code path of the map particle filter and the map beam search must stay
bit-identical. tests/data/golden_default_path.npz was written from the UNCHANGED decoders (before the start-prior
branches existed) by `python tests/test_start_prior.py --write-golden`; the writer refuses to overwrite the file, so
the reference cannot be regenerated from changed code by accident. The arrays depend on the numpy random streams of
the environment that wrote them (numpy 2.5.2).

Parts B to H: the centre draw, the disc initialisation, non-interference of the true start (the initialisation, and
the map the runner builds), the frame conversion, the vectorised advance (one and two node crossings, and its known
difference from the per-edge loop), global localisation on synthetic grids, the shrink and pruning options, the 32-bit
lineage history, and the lock-time metrics. Part I: the table script (interval bounds with infinite medians,
completeness accounting, expected rows, reference gaps).
"""
import dataclasses
import math
import os
import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from cantraj.baselines import map_pf as map_pf_mod
from cantraj.baselines.map_beam import MapBeamSearch
from cantraj.baselines.map_pf import DISC_N_MIN, SHRINK_CAP, MapParticleFilter
from cantraj.events import EventStream
from cantraj.geo import LocalFrame
from cantraj.inputs import EpisodeInit, EpisodeInputs, StaticParams
from cantraj.maps.graph import DriveGraph, EpisodeGraphView
from cantraj import lockmetrics, predfile, replay
from cantraj import startprior as sp

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from test_map_beam import grid_graph, _inputs, _truth  # noqa: E402
from test_map_pf import _inputs_100hz  # noqa: E402

GOLDEN = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "golden_default_path.npz")
LAT0, LON0 = 37.0, -122.0


def make_grid(xs, ys, lat0=LAT0, lon0=LON0, restrictions=(), frame=None):
    """Two-way residential grid: north-south ways at x in xs, east-west ways at y in ys (metres in the frame centred at
    lat0, lon0, or in `frame`). Row way i has id i, column way j has id len(ys) + j; node (i, j) has id i * len(xs) + j.
    restrictions: (from_way, via_node, to_way, kind) tuples."""
    frame = frame or LocalFrame(lat0, lon0)
    ways, wn, nodes = grid_tables(xs, ys, frame)
    restr = pd.DataFrame(list(restrictions), columns=["from_way", "via_node", "to_way", "restriction"])
    return DriveGraph(ways, wn, nodes, restr, frame)


def grid_tables(xs, ys, frame):
    """The way, way-node and node tables of the grid of `make_grid` (the columns of the map tiles)."""
    xs, ys = list(xs), list(ys)
    nodes, ways, wn = [], [], []
    for i, y in enumerate(ys):
        for j, x in enumerate(xs):
            lat, lon = frame.to_lla(np.array([x]), np.array([y]))
            nodes.append(dict(node_id=i * len(xs) + j, lat=float(lat[0]), lon=float(lon[0])))
    for i in range(len(ys)):
        ways.append(dict(way_id=i, highway="residential", oneway=0, junction="", maxspeed="", lanes="", name_len=0, n_nodes=len(xs)))
        wn += [dict(way_id=i, seq=j, node_id=i * len(xs) + j) for j in range(len(xs))]
    for j in range(len(xs)):
        w = len(ys) + j
        ways.append(dict(way_id=w, highway="residential", oneway=0, junction="", maxspeed="", lanes="", name_len=0, n_nodes=len(ys)))
        wn += [dict(way_id=w, seq=i, node_id=i * len(xs) + j) for i in range(len(ys))]
    return pd.DataFrame(ways), pd.DataFrame(wn), pd.DataFrame(nodes)


def restricted_grid():
    """The 15 x 15 grid of test_map_beam with one `only` and one `no` restriction near the test path."""
    c = [100.0 * (k - 7) for k in range(15)]
    restr = [(7, 7 * 15 + 8, 7, "only_straight_on"),          # east-west way 7 at x = 100: straight on only
             (15 + 9, 6 * 15 + 9, 6, "no_left_turn")]         # column at x = 200, node y = -100: no turn onto row 6
    return make_grid(c, c, restrictions=restr)


class _FakeTurnSource:
    """Deterministic stand-in for the signal-combination provider: signed rate from steering, unsigned turn magnitude."""
    name = "fake_turn"
    needs = ("speed", "steer_angle")

    def reset(self, init, static):
        self.static, self.om = static, 0.0

    def ingest(self, t, view):
        s = self.static
        self.om = view["speed"] * math.tan(math.radians(view["steer_angle"]) / s.steer_ratio) / s.wheelbase_m

    def sync(self, t):
        return None

    def rates(self):
        return 0.5 * self.om, 1.0

    def turn_mag(self):
        return abs(self.om)


Q = np.arange(1.0, 60.0, 1.0)


def _online(pf, inp, g):
    inp.map_graph = g
    xy, th = replay.run_online(pf, inp, Q)
    return dict(xy=xy, th=th)


def _offline(m, inp, g):
    inp.map_graph = g
    xy, th, cands, probs = replay.run_offline(m, inp, Q)
    out = dict(xy=xy, th=np.asarray(th, dtype=float))
    if cands is not None:
        out["cands"], out["probs"] = cands, probs
    return out


def golden_cases():
    """name -> dict of arrays from the default (legacy) code path on the synthetic grids."""
    g = grid_graph()
    view = EpisodeGraphView(g, LocalFrame(LAT0, LON0))
    gr = restricted_grid()
    return {
        "pf_online_hp": _online(MapParticleFilter("steer", seed=0), _inputs_100hz(0.0), g),
        "pf_online_hm": _online(MapParticleFilter("steer", seed=0), _inputs_100hz(None), g),
        "pf_online_view_hm": _online(MapParticleFilter("steer", seed=0), _inputs_100hz(None), view),
        "pf_online_none": _online(MapParticleFilter("none", seed=0), _inputs_100hz(0.0), g),
        "pf_online_event": _online(MapParticleFilter("steer", tick_hz=None, seed=0), _inputs_100hz(0.0), g),
        "pf_online_restr": _online(MapParticleFilter("steer", seed=0), _inputs_100hz(0.0), gr),
        "pf_online_unc": _online(MapParticleFilter("steer", seed=0, omega_source=_FakeTurnSource()), _inputs_100hz(0.0), g),
        "pf_lineage_hp": _offline(MapParticleFilter("steer", seed=0, readout="lineage"), _inputs_100hz(0.0), g),
        "pf_lineage_hm": _offline(MapParticleFilter("steer", seed=0, readout="lineage"), _inputs_100hz(None), g),
        "pf_lineage_none": _offline(MapParticleFilter("none", seed=0, readout="lineage"), _inputs_100hz(None), g),
        "beam_hp": _offline(MapBeamSearch("steer"), _inputs(0.0), g),
        "beam_hm": _offline(MapBeamSearch("steer"), _inputs(None), g),
        "beam_view_hm": _offline(MapBeamSearch("steer"), _inputs(None), view),
        "beam_none": _offline(MapBeamSearch("none"), _inputs(0.0), g),
        "beam_restr": _offline(MapBeamSearch("steer"), _inputs(0.0), gr),
    }


def test_default_path_matches_golden_arrays():
    """Filter (online and lineage read-out) and beam on the synthetic grids: every array equals the one written by the
    unchanged decoders, bit for bit."""
    ref = np.load(GOLDEN)
    cases = golden_cases()
    seen = set()
    for name, arrs in cases.items():
        for k, a in arrs.items():
            key = f"{name}__{k}"
            seen.add(key)
            assert key in ref.files, key
            assert a.shape == ref[key].shape, key
            assert np.array_equal(a, ref[key], equal_nan=True), f"{key}: max abs diff {np.nanmax(np.abs(a - ref[key]))}"
    assert seen == set(ref.files)


# ---------------------------------------------------------------------------------------------------------------------
# helpers for parts B to H

GRID_FRAME = LocalFrame(LAT0, LON0)
KEY = "driver_x/drive_y"
U_PINNED = (-0.31783493845131516, -0.6303394567849518)     # unit_offset(KEY) when this file was written


def special_axes():
    """Irregular grid lines: every spacing is between 330 and 520 m except one pair of columns 220 m apart (x = 0 and
    x = 220) and the two bottom rows 140 m apart (y = -140 and y = 0). No other pair of lines is closer than 330 m, so a
    path with a 140 m leg followed by a 220 m leg exists in one place only (its 180 degree rotation would have to leave
    the grid at the bottom row)."""
    rng = np.random.default_rng(5)
    dx, dy = rng.uniform(330.0, 520.0, 12), rng.uniform(330.0, 520.0, 9)
    dx[5], dy[0] = 220.0, 140.0
    xs, ys = np.r_[0.0, np.cumsum(dx)], np.r_[0.0, np.cumsum(dy)]
    return xs - xs[5], ys - ys[1]


def drive(nodes_xy, v=10.0, hz=100.0):
    """Constant-speed drive along a polyline of grid points: every heading change is steered over 3 s, starting 1.5 s
    before the junction (as in test_map_pf). Returns (events, static, duration, truth(t) in the grid frame)."""
    P = np.asarray(nodes_xy, dtype=float)
    seg = np.hypot(*np.diff(P, axis=0).T)
    cum = np.r_[0.0, np.cumsum(seg)]
    T = cum[-1] / v
    t = np.arange(0.0, T, 1.0 / hz)
    steer = np.zeros(len(t))
    L, SR = 2.7, 15.0
    head = np.arctan2(np.diff(P[:, 1]), np.diff(P[:, 0]))
    for k in range(1, len(seg)):
        d = (head[k] - head[k - 1] + math.pi) % (2 * math.pi) - math.pi
        m = (t >= cum[k] / v - 1.5) & (t < cum[k] / v + 1.5)
        steer[m] = math.degrees(math.atan((d / 3.0) * L / v)) * SR
    ev = EventStream(t, {"speed": np.full(len(t), v), "steer_angle": steer})

    def truth(q):
        s_ = v * np.asarray(q, dtype=float)
        return np.column_stack([np.interp(s_, cum, P[:, 0]), np.interp(s_, cum, P[:, 1])])
    return ev, StaticParams(wheelbase_m=L, steer_ratio=SR), T, truth


def three_turn_case(radius_m):
    """The unique three-turn path on the special grid, an episode frame at its start and a prior centre for the radius."""
    xs, ys = special_axes()
    g = make_grid(xs, ys)
    ev, st, T, truth = drive([(-376.0, 0.0), (0.0, 0.0), (0.0, -140.0), (220.0, -140.0), (220.0, float(ys[3]))])
    lat0, lon0 = GRID_FRAME.to_lla(-376.0, 0.0)
    ep = SimpleNamespace(driver="driver_x", drive="drive_y", frame=LocalFrame(float(lat0), float(lon0)))
    clat, clon = sp.centre(ep, radius_m)
    cf = LocalFrame(clat, clon)
    view = EpisodeGraphView(g, cf)
    init = sp.prior_init(EpisodeInit(0.0, float(lat0), float(lon0), 0.0, t_end=T), clat, clon, radius_m)
    q = np.arange(1.0, T, 1.0)
    return SimpleNamespace(g=g, ev=ev, st=st, T=T, truth=truth, ep=ep, cf=cf, view=view, init=init, q=q, clat=clat, clon=clon)


def grid_errors(xy, q, cf, truth):
    """Errors against the truth after converting centre-frame predictions to the grid frame with to_episode_frame."""
    df = sp.to_episode_frame(predfile.new_frame("e", q, xy), cf, GRID_FRAME)
    tr = truth(q)
    return np.hypot(df["pred_x_m"].to_numpy() - tr[:, 0], df["pred_y_m"].to_numpy() - tr[:, 1])


# ---------------------------------------------------------------------------------------------------------------------
# part B: the centre draw

def test_unit_offset_is_deterministic_inside_the_unit_disc_and_uniform():
    from scipy import stats
    assert sp.unit_offset(KEY) == sp.unit_offset(KEY)
    assert sp.unit_offset(KEY) == pytest.approx(U_PINNED, abs=1e-15)     # the seed string and the generator did not change
    assert sp.unit_offset(KEY) != sp.unit_offset("driver_x/drive_z")
    U = np.array([sp.unit_offset(f"driver_{i:03d}/drive_{j:03d}") for i in range(50) for j in range(40)])
    r2 = (U ** 2).sum(axis=1)
    assert r2.max() <= 1.0
    # uniform over the disc: r^2 uniform on [0, 1] (so P(r <= a) = a^2), angle uniform
    assert stats.kstest(r2, "uniform").pvalue > 1e-3
    assert stats.kstest((np.arctan2(U[:, 1], U[:, 0]) + math.pi) / (2 * math.pi), "uniform").pvalue > 1e-3
    assert abs(np.mean(np.hypot(*U.T) <= 0.5) - 0.25) < 0.03


def test_truth_is_inside_every_disc_and_discs_are_nested():
    ep = SimpleNamespace(driver="driver_x", drive="drive_y", frame=LocalFrame(LAT0, LON0))
    radii = (250.0, 1000.0, 2500.0, 5000.0)
    cs = []
    for R in radii:
        x, y = ep.frame.to_enu(*sp.centre(ep, R))
        cs.append((float(x), float(y)))
        assert math.hypot(*cs[-1]) <= R + 1e-6                           # the true start (the frame origin) is in the disc
        assert (cs[-1][0] / R, cs[-1][1] / R) == pytest.approx(U_PINNED, abs=1e-8)
    for (R1, c1), (R2, c2) in zip(zip(radii, cs), zip(radii[1:], cs[1:])):
        assert math.hypot(c2[0] - c1[0], c2[1] - c1[1]) <= (R2 - R1) + 1e-6      # disc(c1, R1) lies inside disc(c2, R2)
    # another window of the same drive (another start) uses the same unit offset
    ep2 = SimpleNamespace(driver="driver_x", drive="drive_y", frame=LocalFrame(*[float(v) for v in ep.frame.to_lla(4000.0, -2500.0)]))
    x2, y2 = ep2.frame.to_enu(*sp.centre(ep2, 1000.0))
    assert (float(x2) / 1000.0, float(y2) / 1000.0) == pytest.approx(U_PINNED, abs=1e-8)


def test_parse_spec():
    assert sp.parse_spec("radius_m=1000") == {"radius_m": 1000.0}
    for bad in ("radius_m=0", "radius_m=-5", "", "pos_m=20"):
        with pytest.raises(ValueError):
            sp.parse_spec(bad)


# ---------------------------------------------------------------------------------------------------------------------
# part C: disc initialisation

def _offset_view(dx=300.0, dy=500.0):
    xs, ys = special_axes()
    g = make_grid(xs, ys)
    lat, lon = GRID_FRAME.to_lla(dx, dy)
    return g, EpisodeGraphView(g, LocalFrame(float(lat), float(lon)))


def test_disc_states_inside_disc_proportional_to_length_both_directions():
    g, view = _offset_view()
    R = 700.0
    es, lo, hi = sp.disc_intervals(view, R)
    seg = hi - lo
    e, off, info = sp.disc_states(view, R, 5.0, np.random.default_rng(0))
    assert info["road_m"] == pytest.approx(seg.sum()) and info["n"] == len(e) == math.ceil(seg.sum() / 5.0) and not info["capped"]
    pts = view.points(e, off)                                            # centre frame
    assert np.hypot(*pts.T).max() <= R + sp.MARGIN_M + 0.05
    assert np.hypot(*pts.T).max() > R                                    # the margin ring is populated too
    k = np.searchsorted(es, e)
    assert np.array_equal(es[k], e)                                      # only in-disc edges
    assert (off >= lo[k] - 1e-9).all() and (off <= hi[k] + 1e-9).all()
    counts = np.bincount(k, minlength=len(es))
    assert np.abs(counts - seg / info["spacing_m"]).max() < 1.0 + 1e-9   # systematic sampling: proportional to in-disc length
    rev = g.reverse[es]
    assert (rev >= 0).all() and np.isin(rev, es).all()                   # two-way grid: both directions are in the disc set
    j = np.searchsorted(es, rev)
    assert np.allclose(seg[j], seg)                                      # with the same in-disc length
    long_ = seg >= 2 * info["spacing_m"]
    assert (counts[long_] >= 1).all() and (counts[j][long_] >= 1).all()  # and both carry states


def test_disc_states_floor_cap_and_filter_reset():
    g, view = _offset_view()
    R = 700.0
    L = sp.disc_states(view, R, 5.0, np.random.default_rng(0))[2]["road_m"]
    e, off, info = sp.disc_states(view, R, 500.0, np.random.default_rng(0), n_min=2000, n_max=400000)
    assert len(e) == 2000 and info["n_uncapped"] == math.ceil(L / 500.0) and not info["capped"]
    e, off, info = sp.disc_states(view, R, 5.0, np.random.default_rng(0), n_min=2000, n_max=3000)
    assert len(e) == 3000 and info["capped"] and info["n_uncapped"] == math.ceil(L / 5.0) and info["spacing_m"] == pytest.approx(L / 3000)
    init = sp.prior_init(EpisodeInit(0.0, 1.0, 2.0, 0.5), LAT0, LON0, R)
    pf = MapParticleFilter("steer", seed=0, ppm=0.2, n_max=3000)
    pf.reset(init, StaticParams(wheelbase_m=2.7, steer_ratio=15.0), view)
    assert len(pf.e) == len(pf.off) == len(pf.th) == len(pf.w) == 3000 and pf.disc_info["capped"]
    assert pf.w.sum() == pytest.approx(1.0) and np.ptp(pf.w) == 0.0
    assert np.abs(map_pf_mod.wrap(pf.th - view.bearing[pf.e])).max() < math.radians(20.0)      # edge bearing plus a small jitter
    pf = MapParticleFilter("steer", seed=0)                              # no ppm: the particle count of the exact-start filter
    pf.reset(init, StaticParams(wheelbase_m=2.7, steer_ratio=15.0), view)
    assert len(pf.e) == DISC_N_MIN == 2000
    with pytest.raises(ValueError):                                       # a disc without any road
        sp.disc_states(EpisodeGraphView(g, LocalFrame(*[float(v) for v in GRID_FRAME.to_lla(-9000.0, -9000.0)])), 250.0, 5.0, np.random.default_rng(0))


def test_disc_bin_states_one_state_per_edge_bin():
    g, view = _offset_view()
    es, lo, hi = sp.disc_intervals(view, 250.0)
    e, off, road_m = sp.disc_bin_states(view, 250.0, 10.0)
    assert road_m == pytest.approx((hi - lo).sum())
    key = e * 100000 + np.floor(off / 10.0).astype(np.int64)
    assert len(np.unique(key)) == len(key)                               # the beam's merge key: no two states share a bin
    k = np.searchsorted(es, e)
    assert (off >= lo[k] - 1e-9).all() and (off <= hi[k] + 1e-9).all()
    want = {(int(a), int(b)) for a, l, h in zip(es, lo, hi) for b in range(int(math.floor(l / 10.0)), max(int(math.ceil(h / 10.0)), int(math.floor(l / 10.0)) + 1))}
    assert {(int(a), int(math.floor(o / 10.0))) for a, o in zip(e, off)} == want
    e2, off2, _ = sp.disc_bin_states(view, 250.0, 10.0)
    assert np.array_equal(e, e2) and np.array_equal(off, off2)           # no random numbers


# ---------------------------------------------------------------------------------------------------------------------
# part D: non-interference of the true start, frame conversion

def test_method_inputs_and_outputs_do_not_depend_on_the_true_start():
    """Same centre and events, two different true starts (one with a start heading and a start shift): the method
    receives equal initialisations and its outputs in the method frame are bit-identical. Both runs share one view
    object, so this covers the initialisation only; the map the runner builds is covered by
    test_runner_map_of_the_prior_mode_is_a_function_of_the_centre_alone."""
    c = three_turn_case(600.0)
    lat_b, lon_b = c.cf.to_lla(310.0, -95.0)                              # another point of the same disc
    init_a = c.init
    init_b = sp.prior_init(EpisodeInit(0.0, float(lat_b), float(lon_b), None, t_end=c.T, dx_m=12.0, dy_m=-7.0), c.clat, c.clon, 600.0)
    assert init_a == init_b
    assert (init_a.p0_lat, init_a.p0_lon, init_a.theta0, init_a.p0_xy, init_a.prior_radius_m) == (c.clat, c.clon, None, (0.0, 0.0), 600.0)
    outs = []
    for init in (init_a, init_b):
        inp = EpisodeInputs("G3", c.ev, c.st, init, input_layer="events", map_graph=c.view)
        on = replay.run_online(MapParticleFilter("steer", seed=0, ppm=0.1, vec=1), inp, c.q)
        li = MapParticleFilter("steer", seed=0, ppm=0.1, vec=1, shrink=1, readout="lineage").reconstruct(inp, c.q)
        outs.append((on[0], on[1], li[0], li[1]))
    for a, b in zip(*outs):
        assert np.array_equal(a, b)
    c = three_turn_case(250.0)
    init_b = sp.prior_init(EpisodeInit(0.0, float(lat_b), float(lon_b), 1.0, t_end=c.T), c.clat, c.clon, 250.0)
    assert c.init == init_b
    beams = [replay.run_offline(MapBeamSearch("steer"), EpisodeInputs("G3", c.ev, c.st, i, input_layer="events", map_graph=c.view), c.q) for i in (c.init, init_b)]
    assert all(np.array_equal(a, b) for a, b in zip(*beams))


def test_frame_round_trip_at_5_km():
    ep = LocalFrame(LAT0, LON0)
    prior = LocalFrame(*[float(v) for v in ep.to_lla(3000.0, -4000.0)])   # centre 5 km from the start
    rng = np.random.default_rng(0)
    xy = rng.uniform(-6000.0, 6000.0, (500, 2))
    df = predfile.new_frame("e", np.arange(500.0), xy, rng.uniform(-math.pi, math.pi, 500))
    there = sp.to_episode_frame(df, prior, ep)
    back = sp.to_episode_frame(there, ep, prior)
    assert np.abs(back[["pred_x_m", "pred_y_m"]].to_numpy() - xy).max() < 1e-6
    # headings: the convergence is measured at each frame's own origin, so the two rotations cancel to about 1e-7 rad
    assert np.abs(map_pf_mod.wrap(back["pred_theta_rad"].to_numpy() - df["pred_theta_rad"].to_numpy())).max() < 1e-6
    assert list(there.columns) == list(df.columns) and there["episode_id"].eq("e").all() and np.array_equal(there["t"], df["t"])
    origin = sp.to_episode_frame(predfile.new_frame("e", [0.0], np.zeros((1, 2))), prior, ep)
    assert origin[["pred_x_m", "pred_y_m"]].to_numpy()[0] == pytest.approx([3000.0, -4000.0], abs=1e-6)
    # distances are kept to well under a metre at this range, headings turn by the (small) meridian convergence
    d_there = np.hypot(*(there[["pred_x_m", "pred_y_m"]].to_numpy()[1:] - there[["pred_x_m", "pred_y_m"]].to_numpy()[:-1]).T)
    d_orig = np.hypot(*np.diff(xy, axis=0).T)
    assert np.abs(d_there - d_orig).max() < 0.05
    assert abs(sp.frame_rotation(prior, ep)) < math.radians(0.1)
    nan_th = sp.to_episode_frame(predfile.new_frame("e", [0.0], np.zeros((1, 2)), [np.nan]), prior, ep)
    assert np.isnan(nan_th["pred_theta_rad"]).all()


# ---------------------------------------------------------------------------------------------------------------------
# part E: vectorised advance

def _masked_view(g):
    """A view whose visibility mask hides every edge that touches x < -250 m (set directly: the synthetic grid sits on a tile corner)."""
    view = EpisodeGraphView(g, GRID_FRAME)
    nv = g.node_xy[:, 0] >= -250.0
    view.visible = nv[g.u] & nv[g.v]
    return view


@pytest.mark.parametrize("which", ["plain", "restricted", "restricted_masked_view"])
def test_successor_table_equals_succ(which):
    g = grid_graph() if which == "plain" else restricted_grid()
    g = _masked_view(g) if which.endswith("view") else g
    pad, n, uturn = sp.successor_table(g)
    assert (n > 0).any() and pad.shape[0] == g.n_edges()
    for e in range(g.n_edges()):
        succ = g.succ(e)
        assert [int(x) for x in pad[e, :n[e]]] == [s_[0] for s_ in succ], e
        assert [bool(x) for x in uturn[e, :n[e]]] == [bool(s_[2]) for s_ in succ], e
        assert (pad[e, n[e]:] == -1).all() and not uturn[e, n[e]:].any()
    if which != "plain":
        base = g.g if hasattr(g, "g") else g
        e_only = next(iter(base.only))
        assert n[e_only] < 4                                             # the restriction really removed a successor


def _at_junction(pf, g, e_in, n, th):
    """n particles one metre before the head node of e_in, all with heading th; no motion noise."""
    pf.g, pf.static = g, None
    pf.e = np.full(n, e_in, dtype=np.int64)
    pf.off = np.full(n, g.length[e_in] - 1.0)
    pf.th = np.full(n, float(th))
    pf.w = np.full(n, 1.0 / n)
    pf.U = np.zeros(n)
    pf.v, pf.v_scale, pf.om, pf.mag = 50.0, 1.0, 0.0, 0.0


@pytest.mark.parametrize("source", ["steer", "none"])
@pytest.mark.parametrize("which", ["plain", "only_edge", "masked_view"])
def test_vectorised_successor_frequencies_match_the_analytic_proposal(source, which):
    n = 200000
    if which == "plain":
        g = grid_graph()
        e_in = int(np.flatnonzero((np.abs(g.node_xy[g.v] - [0.0, 0.0]).sum(axis=1) < 1e-6) & (np.abs(g.bearing) < 1e-6))[0])   # eastbound into the origin
    elif which == "only_edge":
        g = restricted_grid()
        e_in = next(iter(g.only))
    else:
        g = _masked_view(restricted_grid())
        e_in = int(np.flatnonzero((np.abs(g.node_xy[g.v] - [-200.0, 0.0]).sum(axis=1) < 1e-6) & (np.abs(g.bearing - math.pi / 2) < 1e-6))[0])  # northbound into (-200, 0)
        assert len(g.succ(e_in)) < len(g.g.succ(e_in))                   # the mask hides a successor of this edge
    succ = g.succ(e_in)
    th = float(g.bearing[e_in]) - math.radians(30.0)
    sig = math.radians(60.0)
    if source == "none":
        opts = [s_ for s_ in succ if not s_[2]] or succ
        want = {s_[0]: 1.0 / len(opts) for s_ in opts}
    else:
        p = np.array([math.exp(-0.5 * (map_pf_mod.wrap(float(g.bearing[s_[0]]) - th) / sig) ** 2) * (0.05 if s_[2] else 1.0) for s_ in succ])
        want = {s_[0]: float(v) for s_, v in zip(succ, p / p.sum())}
    for vec in (1, 0):                                                   # the vectorised draw, and the per-edge loop as a control
        pf = MapParticleFilter(source, seed=3, sigma_speed=0.0, sigma_theta_rate=0.0, sigma_turn_deg=60.0, vec=vec)
        _at_junction(pf, g, e_in, n, th)
        pf._advance(0.1)
        assert np.allclose(pf.off, 4.0)                                  # 5 m travelled, 1 m of it on the old edge
        got = dict(zip(*[x.tolist() for x in np.unique(pf.e, return_counts=True)]))
        assert set(got) <= set(want), (vec, got, want)
        for e2, p_ in want.items():
            assert abs(got.get(e2, 0) / n - p_) < 5.0 * math.sqrt(max(p_ * (1 - p_), 1e-9) / n) + 1e-9, (vec, e2, got.get(e2, 0) / n, p_)


def test_dead_end_and_turn_budget_in_vectorised_mode():
    g = make_grid([0.0, 100.0], [0.0])                                    # one two-way road: its ends allow only a U-turn
    view = EpisodeGraphView(g, GRID_FRAME)
    view.visible = np.array([True, False])                               # hide the reverse edge: a dead end for the view
    pf = MapParticleFilter("steer", seed=0, sigma_speed=0.0, sigma_theta_rate=0.0, vec=1)
    _at_junction(pf, view, 0, 50, 0.0)
    pf._advance(0.1)
    assert (pf.e == 0).all() and np.allclose(pf.off, g.length[0]) and np.allclose(pf.w, 0.1 / 50)
    pf = MapParticleFilter("steer", seed=0, omega_source=_FakeTurnSource(), vec=1)
    _at_junction(pf, g, 0, 50, 0.0)
    with pytest.raises(NotImplementedError):
        pf._advance(0.1)


def test_existing_grid_tests_pass_with_vectorised_advance():
    g = grid_graph()
    inp = _inputs_100hz(0.0)
    inp.map_graph = g
    xy, _ = replay.run_online(MapParticleFilter("steer", tick_hz=10.0, seed=0, vec=1), inp, Q)
    e = np.hypot(*(xy - _truth(Q)).T)
    assert np.median(e) < 25.0 and e[-1] < 40.0
    a, b = _inputs_100hz(0.0), _inputs_100hz(0.0)                        # causality
    b.events.cols["steer_angle"][b.events.t_s > 30.0] = 200.0
    a.map_graph = b.map_graph = g
    xa, _ = replay.run_online(MapParticleFilter("steer", tick_hz=10.0, seed=0, vec=1), a, Q)
    xb, _ = replay.run_online(MapParticleFilter("steer", tick_hz=10.0, seed=0, vec=1), b, Q)
    assert np.allclose(xa[Q <= 30.0], xb[Q <= 30.0])
    xy, th, _, _ = MapParticleFilter("steer", tick_hz=10.0, seed=0, readout="lineage", vec=1).reconstruct(inp, Q)
    e = np.hypot(*(xy - _truth(Q)).T)
    assert np.median(e) < 25.0 and e[-1] < 40.0
    on_road = np.minimum(np.abs(xy[:, 0] - np.round(xy[:, 0] / 100) * 100), np.abs(xy[:, 1] - np.round(xy[:, 1] / 100) * 100))
    assert on_road.max() < 1e-6
    xy, _ = replay.run_online(MapParticleFilter("none", tick_hz=10.0, seed=0, vec=1), inp, Q)
    assert np.isfinite(xy).all()


# ---------------------------------------------------------------------------------------------------------------------
# part F: localisation from a disc

@pytest.mark.parametrize("kw", [dict(vec=1), dict(vec=1, shrink=1), dict(vec=0)])
def test_global_localisation_on_an_irregular_grid_with_three_turns(kw):
    """Start known only up to a 600 m disc, no heading: after the three turns the filter is on the true road, and the
    lineage read-out recovers the whole path including its start."""
    c = three_turn_case(600.0)
    inp = EpisodeInputs("G3", c.ev, c.st, c.init, input_layer="events", map_graph=c.view)
    pf = MapParticleFilter("steer", seed=0, ppm=0.1, **kw)
    xy, _ = replay.run_online(pf, inp, c.q)
    err = grid_errors(xy, c.q, c.cf, c.truth)
    assert pf.disc_info["n"] >= DISC_N_MIN
    assert err[0] > 100.0 or err[:30].max() > 100.0                      # not known at the start ...
    assert err[-20:].max() < 30.0                                        # ... and locked at the end
    pf = MapParticleFilter("steer", seed=0, ppm=0.1, readout="lineage", **kw)
    xy, th, _, _ = pf.reconstruct(inp, c.q)
    err = grid_errors(xy, c.q, c.cf, c.truth)
    assert err.max() < 30.0
    s = lockmetrics.lock_summary(err, c.q)
    assert s["lock50_s"] == c.q[0] and s["start_within_100"] and s["acq100_s"] == c.q[0]


def test_beam_localises_from_a_250_m_disc():
    c = three_turn_case(250.0)
    inp = EpisodeInputs("G3", c.ev, c.st, c.init, input_layer="events", map_graph=c.view)
    b = MapBeamSearch("steer")
    xy = replay.run_offline(b, inp, c.q)[0]
    assert grid_errors(xy, c.q, c.cf, c.truth).max() < 30.0
    assert b.disc_info["n"] > b.B and b.disc_info["n_final"] == b.disc_info["n"]     # one hypothesis per (edge, bin), beam as wide


def test_perfect_grid_with_one_turn_keeps_the_translation_equivalent_positions():
    """On the regular 100 m grid one turn cannot tell the blocks apart: the posterior must stay spread over many
    junctions, and every surviving particle must sit where the signal says (90 m into a block)."""
    g = grid_graph()
    view = EpisodeGraphView(g, GRID_FRAME)
    inp = _inputs_100hz(None)
    inp.init = sp.prior_init(inp.init, LAT0, LON0, 400.0)
    inp.map_graph = view
    pf = MapParticleFilter("steer", seed=0, ppm=0.1, vec=1)
    replay.run_online(pf, inp, Q)
    pts = view.points(pf.e, pf.off)
    cell = np.round(pts / 100.0).astype(np.int64)
    _, inv = np.unique(cell[:, 0] * 1000 + cell[:, 1], return_inverse=True)
    mass = np.bincount(inv, weights=pf.w)
    assert (mass >= 0.01).sum() >= 8 and mass.max() < 0.5
    # 590 m driven at the last query, the turn 200 m after the start: 390 m past a junction = 90 m into a block
    assert pf.w[np.abs(pf.off - 90.0) < 20.0].sum() > 0.8


# ---------------------------------------------------------------------------------------------------------------------
# part G: shrink and history pruning

def _binned_filter(n_bins, per_bin):
    g = grid_graph()
    pf = MapParticleFilter("steer", seed=0, shrink=1)
    n = n_bins * per_bin
    pf.g = g
    pf.e = np.repeat(np.arange(n_bins) // 10, per_bin).astype(np.int64)          # ten 10 m bins per 100 m edge
    pf.off = np.repeat((np.arange(n_bins) % 10) * 10.0 + 5.0, per_bin) + np.tile(np.linspace(-4.0, 4.0, per_bin), n_bins)
    pf.th = np.zeros(n)
    pf.U = np.zeros(n)
    pf.w = np.full(n, 1.0 / n)
    return pf


def test_shrink_keeps_the_mass_of_every_bin():
    pf = _binned_filter(400, 125)                                        # uniform weights: the resample keeps every particle once
    pf._resample_shrink()
    key = pf.e * 100000 + np.floor(pf.off / 10.0).astype(np.int64)
    uniq, inv, cnt = np.unique(key, return_inverse=True, return_counts=True)
    assert len(uniq) == 400 and (cnt == SHRINK_CAP).all() and len(pf.w) == 400 * SHRINK_CAP
    assert np.allclose(np.bincount(inv, weights=pf.w), 1.0 / 400) and pf.w.sum() == pytest.approx(1.0)
    assert len(pf._last_parents) == len(pf.w) and len(pf.e) == len(pf.off) == len(pf.th) == len(pf.U) == len(pf.w)
    assert np.array_equal(key, (pf._last_parents // 125 // 10) * 100000 + (pf._last_parents // 125) % 10)   # parents are in the same bin


def test_shrink_never_goes_below_the_particle_floor():
    pf = _binned_filter(50, 1000)                                        # thinning would leave 500 particles
    pf._resample_shrink()
    assert len(pf.w) == DISC_N_MIN and np.ptp(pf.w) == 0.0 and pf.w.sum() == pytest.approx(1.0)
    key = pf.e * 100000 + np.floor(pf.off / 10.0).astype(np.int64)
    assert (np.unique(key, return_counts=True)[1] == DISC_N_MIN // 50).all()      # a plain systematic resample
    pf = _binned_filter(10, 100)                                         # fewer particles than the floor: an ordinary resample
    pf._resample_shrink()
    assert len(pf.w) == 1000 and np.array_equal(pf._last_parents, np.arange(1000))


def test_lineage_pruning_does_not_change_the_output(monkeypatch):
    c = three_turn_case(600.0)
    inp = EpisodeInputs("G3", c.ev, c.st, c.init, input_layer="events", map_graph=c.view)
    outs = []
    for budget in (map_pf_mod.HIST_BUDGET_B, 1.0):                       # 1 byte: prune at every query
        monkeypatch.setattr(map_pf_mod, "HIST_BUDGET_B", budget)
        for shrink in (0, 1):
            outs.append(MapParticleFilter("steer", seed=0, ppm=0.1, vec=1, shrink=shrink, readout="lineage").reconstruct(inp, c.q)[:2])
    for a, b in zip(outs[:2], outs[2:]):
        assert np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1])


def test_prune_history_keeps_every_back_trace():
    rng = np.random.default_rng(0)
    sizes = [50, 50, 30, 30, 30, 12]
    hist_e, hist_o, hist_p = [], [], []
    for q, n in enumerate(sizes):
        hist_e.append(rng.integers(0, 1000, n).astype(np.int32))
        hist_o.append(rng.uniform(0, 100, n).astype(np.float32))
        same = q > 0 and n == sizes[q - 1] and q % 2 == 1
        hist_p.append(None if (q == 0 or same) else np.sort(rng.integers(0, sizes[q - 1], n)).astype(np.int32))

    def trace(he, ho, hp, k):
        out = []
        for q in range(len(he) - 1, -1, -1):
            out.append((int(he[q][k]), float(ho[q][k])))
            if hp[q] is not None:
                k = int(hp[q][k])
        return out
    before = [trace(hist_e, hist_o, hist_p, k) for k in range(sizes[-1])]
    stored = MapParticleFilter._prune_history(hist_e, hist_o, hist_p)
    assert [trace(hist_e, hist_o, hist_p, k) for k in range(sizes[-1])] == before
    assert len(hist_e[0]) <= sizes[-1] and stored == sum(a.nbytes for a in hist_e + hist_o) + sum(p.nbytes for p in hist_p if p is not None)


# ---------------------------------------------------------------------------------------------------------------------
# part H: lock-time metrics

def test_lock_time_definitions():
    t = np.arange(1.0, 301.0)
    err = np.full(300, 500.0)
    err[120:] = 20.0                                                     # inside from the 121st reference second on
    s = lockmetrics.lock_summary(err, t)
    assert (s["lock100_s"], s["lock50_s"], s["acq100_s"]) == (121.0, 121.0, 121.0)
    assert s["start_err_m"] == 500.0 and s["start_within_100"] is False
    e2 = err.copy()
    e2[200:205] = 150.0                                                  # an excursion: the lock moves, the acquisition does not
    s = lockmetrics.lock_summary(e2, t)
    assert (s["lock100_s"], s["acq100_s"]) == (206.0, 121.0)
    e3 = err.copy()
    e3[-1] = 100.5                                                       # the window ends outside 100 m: never locked
    s = lockmetrics.lock_summary(e3, t)
    assert s["lock100_s"] == math.inf and s["lock50_s"] == math.inf and s["acq100_s"] == 121.0
    s = lockmetrics.lock_summary(np.full(300, 70.0), t)                  # within 100 m, never within 50 m
    assert (s["lock100_s"], s["lock50_s"], s["acq100_s"], s["start_within_100"]) == (1.0, math.inf, 1.0, True)
    e4 = err.copy()
    e4[150] = np.nan                                                     # a missing prediction is outside
    s = lockmetrics.lock_summary(e4, t)
    assert (s["lock100_s"], s["acq100_s"]) == (152.0, 121.0)             # 30 points inside before the hole: still acquired at 121
    e5 = err.copy()
    e5[149] = np.nan                                                     # only 29 points before the hole
    assert lockmetrics.acq_s(e5, t) == 151.0
    e6 = np.full(300, 500.0)
    e6[280:] = 5.0                                                       # 20 points at the end: locked, never acquired
    s = lockmetrics.lock_summary(e6, t)
    assert (s["lock100_s"], s["acq100_s"]) == (281.0, math.inf)
    for s in (lockmetrics.lock_summary(np.full(300, np.nan), t), lockmetrics.no_output_summary()):      # no output at all
        assert s["lock100_s"] == s["lock50_s"] == s["acq100_s"] == s["start_err_m"] == math.inf and s["start_within_100"] is False
    e7 = err.copy()
    e7[0] = np.nan                                                       # no prediction at the first reference second
    s = lockmetrics.lock_summary(e7, t)
    assert s["start_err_m"] == math.inf and s["start_within_100"] is False
    share = lockmetrics.share_by_time([121.0, 206.0, math.inf, math.inf], [0.0, 121.0, 205.9, 206.0, 1e9])
    assert share.tolist() == [0.0, 0.25, 0.25, 0.5, 0.5]                 # failures stay in the denominator


def test_lock_boundary_is_inclusive():
    """An error of exactly r is inside r, for the lock, the acquisition and the start flag."""
    t = np.arange(1.0, 61.0)
    s = lockmetrics.lock_summary(np.full(60, 100.0), t)
    assert (s["lock100_s"], s["acq100_s"], s["start_within_100"], s["lock50_s"]) == (1.0, 1.0, True, math.inf)
    e = np.full(60, 100.0)
    e[9] = np.nextafter(100.0, 200.0)                                    # one point just outside
    s = lockmetrics.lock_summary(e, t)
    assert (s["lock100_s"], s["acq100_s"]) == (11.0, 11.0)
    assert lockmetrics.lock_s(np.full(60, 50.0), t, 50.0) == 1.0


# ---------------------------------------------------------------------------------------------------------------------
# part D (continued): the map the runner builds in the prior mode, heading conversion

def _load_script(name):
    """A script of scripts/ as a module (its own sys.path lines make its sibling imports work)."""
    import importlib.util
    path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts", f"{name}.py")
    spec = importlib.util.spec_from_file_location(f"_script_{name}", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def write_tiles(tiles_dir, xs, ys, frame, skip=()):
    """The grid of `make_grid` as map tiles on disk, in the layout `load_tiles` reads: every way goes into each
    0.25 degree tile that holds one of its nodes, with all of its nodes. Tiles in `skip` are not written (absent from
    the map). Returns the tile indices that the grid touches."""
    from cantraj.maps.osm import TILE_DEG
    ways, wn, nodes = grid_tables(xs, ys, frame)
    tile = {int(r.node_id): (int(math.floor(r.lat / TILE_DEG)), int(math.floor(r.lon / TILE_DEG))) for r in nodes.itertuples(index=False)}
    wn_tile = wn.assign(ti=[tile[int(n)][0] for n in wn.node_id], tj=[tile[int(n)][1] for n in wn.node_id])
    tiles = sorted(set(tile.values()))
    for ti, tj in tiles:
        if (ti, tj) in skip:
            continue
        wids = sorted(set(wn_tile.way_id[(wn_tile.ti == ti) & (wn_tile.tj == tj)]))
        d = os.path.join(tiles_dir, f"t{ti}_{tj}")
        os.makedirs(d)
        w_n = wn[wn.way_id.isin(wids)]
        ways[ways.way_id.isin(wids)].to_parquet(os.path.join(d, "ways.parquet"), index=False)
        w_n.to_parquet(os.path.join(d, "way_nodes.parquet"), index=False)
        nodes[nodes.node_id.isin(set(w_n.node_id))].to_parquet(os.path.join(d, "nodes.parquet"), index=False)
        pd.DataFrame(columns=["from_way", "via_node", "to_way", "restriction"]).astype({"from_way": "int64", "via_node": "int64", "to_way": "int64", "restriction": "object"}).to_parquet(os.path.join(d, "restrictions.parquet"), index=False)
    return tiles


def _fake_episode(driver, drive, x, y, t_end):
    """What the runner's prior branch reads of an episode: the drive key, the frame at the true start, the duration."""
    lat, lon = GRID_FRAME.to_lla(x, y)
    return SimpleNamespace(driver=driver, drive=drive, episode_id=f"{driver}/{drive}/w05/000", frame=LocalFrame(float(lat), float(lon)),
                           init_full=dict(p0_lat=float(lat), p0_lon=float(lon)), t0=0.0, t_end=float(t_end), win="w05")


def _graph_arrays(view):
    g = view.g
    return dict(node_xy=g.node_xy, u=g.u, v=g.v, length=g.length, graph_bearing=g.bearing, view_bearing=view.bearing, visible=view.visible,
                reverse=g.reverse, rot=np.array([view.rot]), graph_origin=np.array([g.frame.lat0, g.frame.lon0]),
                view_origin=np.array([view.frame.lat0, view.frame.lon0]))


def test_runner_map_of_the_prior_mode_is_a_function_of_the_centre_alone(tmp_path, monkeypatch):
    """The runner's prior branch (scripts/run_baseline.py::_prior_map) for two windows with different true starts and
    different drives but the same disc centre: the graph, its frame, the visible set and the decoder outputs in the
    method frame are bit-identical. The control at the end builds the graph the way the first implementation did (in a
    frame derived from the true starts) and shows that this test would see it."""
    from cantraj import registry
    from cantraj.maps.graph import build_graph_tiles
    from cantraj.maps.osm import tiles_in_radius
    rb = _load_script("run_baseline")
    xs, ys = special_axes()
    tiles_dir = str(tmp_path / "tiles")
    tiles = write_tiles(tiles_dir, xs, ys, GRID_FRAME)
    assert len(tiles) == 4                                                # the grid sits on a tile corner
    R = 600.0
    ev, st, T, truth = drive([(-376.0, 0.0), (0.0, 0.0), (0.0, -140.0), (220.0, -140.0), (220.0, float(ys[3]))])
    ep_a = _fake_episode("driver_x", "drive_y", -376.0, 0.0, T)
    centre = sp.centre(ep_a, R)
    ep_b = _fake_episode("driver_q", "drive_r", -90.0, 310.0, T)          # another true start, another drive
    assert sp.unit_offset("driver_q/drive_r") != sp.unit_offset("driver_x/drive_y")
    assert (ep_a.frame.lat0, ep_a.frame.lon0) != (ep_b.frame.lat0, ep_b.frame.lon0)
    monkeypatch.setattr(sp, "centre", lambda ep, radius_m: centre)       # both windows are given the same disc
    spec = registry.protocol_spec("F-M-Hm")
    out = []
    for ep, theta0 in ((ep_a, 0.0), (ep_b, 1.3)):
        c_lat, c_lon, view, frame, n_absent = rb._prior_map(ep, spec, R, tiles_dir)
        assert (c_lat, c_lon) == centre and (frame.lat0, frame.lon0) == centre and n_absent == 0
        assert (view.g.frame.lat0, view.g.frame.lon0) == centre           # the graph frame is the centre frame
        assert abs(view.rot) < 1e-12 and view.visible is not None and view.visible.all()
        init = sp.prior_init(EpisodeInit(0.0, ep.init_full["p0_lat"], ep.init_full["p0_lon"], theta0, t_end=T), c_lat, c_lon, R)
        inp = EpisodeInputs("G3", ev, st, init, input_layer="events", map_graph=view)
        q = np.arange(1.0, T, 1.0)
        on = replay.run_online(MapParticleFilter("steer", seed=0, ppm=0.1, vec=1), inp, q)
        li = MapParticleFilter("steer", seed=0, ppm=0.1, vec=1, shrink=1, readout="lineage").reconstruct(inp, q)
        init_b = dataclasses.replace(init, prior_radius_m=250.0)
        bm = replay.run_offline(MapBeamSearch("steer"), EpisodeInputs("G3", ev, st, init_b, input_layer="events", map_graph=view), q[:40])
        out.append(dict(_graph_arrays(view), init=np.array([init.p0_lat, init.p0_lon, init.prior_radius_m]), on_xy=on[0], on_th=on[1],
                        li_xy=li[0], li_th=li[1], beam_xy=bm[0], beam_th=np.asarray(bm[1])))
        err = grid_errors(li[0], q, frame, truth)                         # and the decoders really work on this map
        assert err.max() < 30.0
    for k in out[0]:
        assert np.array_equal(out[0][k], out[1][k]), k
    # the map radius rule is the unchanged r(D), around the centre
    need = tiles_in_radius(centre[0], centre[1], registry.map_radius_m(spec, T))
    assert sorted(need) == sorted(tiles)
    # control: a graph frame derived from the true start (the first implementation) makes the two maps differ
    old = [_graph_arrays(EpisodeGraphView(build_graph_tiles(tiles_dir, need, ep.frame), LocalFrame(*centre), visible_tiles=need)) for ep in (ep_a, ep_b)]
    assert not np.array_equal(old[0]["node_xy"], old[1]["node_xy"]) and not np.array_equal(old[0]["length"], old[1]["length"])
    assert old[0]["rot"][0] != old[1]["rot"][0]


def test_centre_view_counts_absent_tiles_and_runs_with_the_present_ones(tmp_path):
    from cantraj.maps.osm import tiles_in_radius
    xs, ys = special_axes()
    xs, ys = xs - xs.min() + 300.0, ys + 50.0                             # east of the tile border; the bottom row (y = -90 m) is in the southern tile
    full = str(tmp_path / "full")
    tiles = write_tiles(full, xs, ys, GRID_FRAME)
    assert len(tiles) == 2
    south = min(tiles)
    part = str(tmp_path / "part")
    write_tiles(part, xs, ys, GRID_FRAME, skip={south})                   # the southern tile is absent from the map
    none = str(tmp_path / "none")
    os.makedirs(none)
    c_lat, c_lon = [float(v) for v in GRID_FRAME.to_lla(1500.0, 400.0)]
    assert sorted(tiles_in_radius(c_lat, c_lon, 1000.0)) == sorted(tiles)  # the disc needs exactly these two tiles
    v_full, f_full, a_full = sp.centre_view(full, c_lat, c_lon, 1000.0)
    v_part, f_part, a_part = sp.centre_view(part, c_lat, c_lon, 1000.0)
    v_none, f_none, a_none = sp.centre_view(none, c_lat, c_lon, 1000.0)
    assert (a_full, a_part, a_none) == (0, 1, 2) and v_none is None and (f_none.lat0, f_none.lon0) == (c_lat, c_lon)
    # the window still gets the roads the present tile holds: everything but the way that lies in the absent tile only
    assert v_part.g.n_edges() == v_full.g.n_edges() - 2 * (len(xs) - 1) > 0
    assert set(v_part.g.way_id.tolist()) == set(v_full.g.way_id.tolist()) - {0}
    assert (f_part.lat0, f_part.lon0) == (v_part.g.frame.lat0, v_part.g.frame.lon0) == (c_lat, c_lon)
    e, off, info = sp.disc_states(v_part, 600.0, 10.0, np.random.default_rng(0))
    assert len(e) > 0 and v_part.visible[e].all() and info["road_m"] < sp.disc_states(v_full, 600.0, 10.0, np.random.default_rng(0))[2]["road_m"]


def test_start_prior_rows_need_their_own_stem_and_registry_entries(monkeypatch):
    rb = _load_script("run_baseline")

    def stop(args):                                                       # main() must never get past its argument checks in this test
        raise RuntimeError("past the argument checks")
    monkeypatch.setattr(rb, "version_fields", stop)
    base = ["run_baseline.py", "--run", "kdd_never_written", "--baseline", "map_pf_steer_lineage", "--group", "G3", "--protocols", "F-M-Hm", "--start-prior", "radius_m=250"]
    monkeypatch.setattr(sys, "argv", base)
    with pytest.raises(SystemExit) as ex:                                 # without a suffix the disc rows would take the exact-start stem
        rb.main()
    assert "--stem-suffix" in str(ex.value)
    monkeypatch.setattr(sys, "argv", base[:3] + ["--baseline", "dr_steer", "--group", "G3", "--protocols", "O-N-Hm", "--start-prior", "radius_m=250", "--stem-suffix", "_r250"])
    with pytest.raises(SystemExit) as ex:
        rb.main()
    assert "map protocols" in str(ex.value)
    monkeypatch.setattr(sys, "argv", base + ["--stem-suffix", "_r250"])   # with a suffix the checks pass (and the test stops main there)
    with pytest.raises(RuntimeError, match="past the argument checks"):
        rb.main()
    s0, s1, sn = rb.BASELINES["map_pf_steer_lineage"](), rb.BASELINES["map_pf_steer_lineage_s1"](), rb.BASELINES["map_pf_none_lineage"]()
    assert (s0.readout, s1.readout, sn.readout, sn.source, s1.source) == ("lineage", "lineage", "lineage", "none", "steer")
    assert s0.rng.random() == np.random.default_rng(0).random() and s1.rng.random() == np.random.default_rng(1).random()
    assert (s1.N, s1.sigma_turn, s1.sigma_h, s1.vec, s1.shrink) == (s0.N, s0.sigma_turn, s0.sigma_h, 0, 0)      # only the seed differs


def test_heading_conversion_adds_the_meridian_convergence():
    """At 60 degrees north and 5 km east the two frames are turned against each other by more than a milliradian: the
    converted heading must be the direction of the converted displacement."""
    ep = LocalFrame(60.0, 10.0)
    prior = LocalFrame(*[float(v) for v in ep.to_lla(5000.0, 0.0)])
    rot = sp.frame_rotation(prior, ep)
    assert abs(rot) > 1e-3
    rng = np.random.default_rng(1)
    th = rng.uniform(-math.pi, math.pi, 200)
    p = rng.uniform(-50.0, 50.0, (200, 2))                                # near the prior origin, where the rotation is measured
    step = 1.0
    a = sp.to_episode_frame(predfile.new_frame("e", np.arange(200.0), p, th), prior, ep)
    b = sp.to_episode_frame(predfile.new_frame("e", np.arange(200.0), p + step * np.column_stack([np.cos(th), np.sin(th)])), prior, ep)
    direction = np.arctan2(b["pred_y_m"].to_numpy() - a["pred_y_m"].to_numpy(), b["pred_x_m"].to_numpy() - a["pred_x_m"].to_numpy())
    assert np.abs(map_pf_mod.wrap(a["pred_theta_rad"].to_numpy() - direction)).max() < 2e-5
    assert np.abs(map_pf_mod.wrap(a["pred_theta_rad"].to_numpy() - th)).min() > 1e-3     # and it is not the unrotated heading


# ---------------------------------------------------------------------------------------------------------------------
# part E (continued): several edges and several node crossings in one advance

def chain_graph(n_edges=4, length=50.0):
    """A one-way road of n_edges consecutive edges along x: edge k runs from node k to node k + 1."""
    nodes = []
    for i in range(n_edges + 1):
        lat, lon = GRID_FRAME.to_lla(np.array([i * length]), np.array([0.0]))
        nodes.append(dict(node_id=i, lat=float(lat[0]), lon=float(lon[0])))
    ways = [dict(way_id=0, highway="residential", oneway=1, junction="", maxspeed="", lanes="", name_len=0, n_nodes=n_edges + 1)]
    wn = [dict(way_id=0, seq=i, node_id=i) for i in range(n_edges + 1)]
    return DriveGraph(pd.DataFrame(ways), pd.DataFrame(wn), pd.DataFrame(nodes), pd.DataFrame(columns=["from_way", "via_node", "to_way", "restriction"]), GRID_FRAME)


def _place(pf, g, e, off, th, v=50.0):
    pf.g, pf.static = g, None
    pf.e, pf.off, pf.th = np.asarray(e, dtype=np.int64).copy(), np.asarray(off, dtype=float).copy(), np.asarray(th, dtype=float).copy()
    n = len(pf.e)
    pf.w = np.full(n, 1.0 / n)
    pf.U = np.zeros(n)
    pf.v, pf.v_scale, pf.om, pf.mag = float(v), 1.0, 0.0, 0.0


def test_vectorised_advance_crosses_one_node_per_particle_and_the_per_edge_loop_does_not():
    """Two particles on consecutive edges of a one-way road, each 1 m before the end of its edge, advanced by 5 m.
    Vectorised advance: each is 4 m into the next edge. The per-edge loop of the exact-start filter (unchanged, frozen
    in benchmark v1.1) processes the first particle a second time, because it has just hopped onto the edge that is
    handled next in the same round: it ends one edge further with a negative offset. The two advances therefore do not
    have the same distribution; this test pins the documented difference."""
    g = chain_graph()
    assert np.allclose(g.length, 50.0) and list(zip(g.u.tolist(), g.v.tolist())) == [(0, 1), (1, 2), (2, 3), (3, 4)]
    res = {}
    for vec in (1, 0):
        pf = MapParticleFilter("steer", seed=0, sigma_speed=0.0, sigma_theta_rate=0.0, vec=vec)
        _place(pf, g, [0, 1], [g.length[0] - 1.0, g.length[1] - 1.0], [0.0, 0.0])
        pf._advance(0.1)
        res[vec] = (pf.e.tolist(), pf.off.tolist())
    assert res[1][0] == [1, 2] and res[1][1] == pytest.approx([4.0, 4.0], abs=1e-6)
    assert res[0][0] == [2, 2] and res[0][1] == pytest.approx([-46.0, 4.0], abs=1e-6)     # the re-processing of the per-edge loop
    # a population spread over the road: the vectorised advance never leaves a particle before the start of its edge
    rng = np.random.default_rng(0)
    pf = MapParticleFilter("steer", seed=0, sigma_speed=0.3, sigma_theta_rate=0.0, vec=1)
    _place(pf, g, rng.integers(0, 3, 5000), rng.uniform(0.0, 50.0, 5000), np.zeros(5000), v=300.0)
    start = pf.e * 50.0 + pf.off
    pf._advance(0.1)
    assert (pf.off >= 0.0).all() and (pf.off <= g.length[pf.e] + 1e-9).all()
    moved = pf.e * 50.0 + pf.off - start
    inside = pf.e * 50.0 + pf.off < 200.0 - 1e-9                          # not stopped at the dead end of the road
    assert inside.sum() > 1000 and (moved[inside] >= 0.0).all() and (moved[inside] > 50.0).any() and (moved[inside] < 50.0).any()


def _short_grid():
    """A two-way grid whose edges are all between 2.2 and 3.8 m long: a particle that starts 1 m before a node and
    moves 5 m crosses exactly two nodes."""
    rng = np.random.default_rng(11)
    xs = np.r_[0.0, np.cumsum(rng.uniform(2.2, 3.8, 5))]
    ys = np.r_[0.0, np.cumsum(rng.uniform(2.2, 3.8, 5))]
    return make_grid(xs, ys)


def _two_step_distribution(g, e0, th, source, sigma, uturn_weight=0.05):
    """Analytic distribution of the final edge after two node crossings from edge e0 with heading th (a dead end after
    the first crossing keeps the particle on that edge)."""
    def proposal(e):
        succ = g.succ(int(e))
        if not succ:
            return []
        if source == "none":
            opts = [s_ for s_ in succ if not s_[2]] or succ
            return [(s_[0], 1.0 / len(opts)) for s_ in opts]
        p = np.array([math.exp(-0.5 * (map_pf_mod.wrap(float(g.bearing[s_[0]]) - th) / sigma) ** 2) * (uturn_weight if s_[2] else 1.0) for s_ in succ])
        return [(s_[0], float(v)) for s_, v in zip(succ, p / p.sum())]
    out = {}
    for e1, p1 in proposal(e0):
        nxt = proposal(e1)
        if not nxt:
            out[e1] = out.get(e1, 0.0) + p1
        for e2, p2 in nxt:
            out[e2] = out.get(e2, 0.0) + p1 * p2
    return out


@pytest.mark.parametrize("source", ["steer", "none"])
@pytest.mark.parametrize("which", ["graph", "masked_view"])
def test_vectorised_advance_two_crossings_from_many_edges_match_the_analytic_probabilities(source, which):
    """Particles on 24 different edges at once, each crossing two nodes in one advance: the final edge frequencies
    match the product of the two successor proposals, per start edge."""
    g = _short_grid()
    if which == "masked_view":
        view = EpisodeGraphView(g, GRID_FRAME)
        view.visible = np.random.default_rng(4).random(g.n_edges()) >= 0.15
        g = view
    base = g.g if hasattr(g, "g") else g
    assert base.length.min() > 2.2 - 1e-6 and base.length.max() < 3.8 + 1e-6
    rng = np.random.default_rng(2)
    cand = np.flatnonzero(g.visible) if which == "masked_view" else np.arange(base.n_edges())
    starts = np.sort(rng.choice(cand, 24, replace=False))
    n_per = 20000
    sig = math.radians(60.0)
    e0 = np.repeat(starts, n_per)
    th = g.bearing[e0] - math.radians(30.0)
    pf = MapParticleFilter(source, seed=5, sigma_speed=0.0, sigma_theta_rate=0.0, sigma_turn_deg=60.0, vec=1)
    _place(pf, g, e0, base.length[e0] - 1.0, th)
    pf._advance(0.1)                                                     # 5 m: 1 m to the first node, then one whole edge and a remainder
    assert (pf.off >= 0.0).all() and (pf.off <= base.length[pf.e] + 1e-9).all()
    n_two = 0
    for k, e in enumerate(starts):
        want = _two_step_distribution(g, int(e), float(g.bearing[e]) - math.radians(30.0), source, sig)
        sl = slice(k * n_per, (k + 1) * n_per)
        got = dict(zip(*[x.tolist() for x in np.unique(pf.e[sl], return_counts=True)]))
        assert set(got) <= set(want), (int(e), got, want)
        n_two += len(want) > 1
        for e2, p_ in want.items():
            assert abs(got.get(e2, 0) / n_per - p_) < 5.0 * math.sqrt(max(p_ * (1 - p_), 1e-9) / n_per) + 1e-9, (int(e), e2, got.get(e2, 0) / n_per, p_)
    assert n_two >= 20                                                   # the test is not vacuous


# ---------------------------------------------------------------------------------------------------------------------
# part G (continued): shrink with unequal bins and unequal weights, 32-bit lineage history

def _shrink_population(bin_sizes, seed=7, spread=1.0):
    """Particles in (edge, 10 m) bins of the given sizes, sorted by offset inside each bin (so the index order carries
    information), with weights that differ between bins and rise with the offset inside a bin (`spread` scales how
    unequal they are). Returns the arrays, the bin index of every particle and f = offset minus the bin centre."""
    rng = np.random.default_rng(seed)
    sizes = np.asarray(bin_sizes, dtype=np.int64)
    b = np.repeat(np.arange(len(sizes)), sizes)
    f = np.concatenate([np.sort(rng.uniform(-4.5, 4.5, k)) for k in sizes])
    e = (b // 10).astype(np.int64)
    off = (b % 10) * 10.0 + 5.0 + f
    w = np.repeat(rng.lognormal(0.0, 0.8 * spread, len(sizes)), sizes) * np.exp(0.25 * spread * f) * rng.uniform(1.0 - 0.5 * spread, 1.0 + 0.5 * spread, len(b))
    return e, off, w / w.sum(), b, f


def _shrink_replicates(bin_sizes, n_rep=200, spread=1.0):
    g = grid_graph()
    e, off, w, b, f = _shrink_population(bin_sizes, spread=spread)
    assert e.max() < g.n_edges()
    n_bins = len(bin_sizes)
    pre_mass = np.bincount(b, weights=w, minlength=n_bins)
    pre_stat = float(np.sum(w * f))
    masses, stats_, sizes = [], [], []
    for r in range(n_rep):
        pf = MapParticleFilter("steer", seed=1000 + r, shrink=1)
        pf.g = g
        pf.e, pf.off, pf.w = e.copy(), off.copy(), w.copy()
        pf.th, pf.U = np.zeros(len(e)), np.zeros(len(e))
        pf._resample_shrink()
        bb = pf.e * 10 + np.floor(pf.off / 10.0).astype(np.int64)        # bin index of the kept particles
        ff = pf.off - (np.floor(pf.off / 10.0) * 10.0 + 5.0)
        assert pf.w.sum() == pytest.approx(1.0) and len(pf._last_parents) == len(pf.w)
        assert np.array_equal(pf.e, e[pf._last_parents]) and np.array_equal(pf.off, off[pf._last_parents])
        masses.append(np.bincount(bb, weights=pf.w, minlength=n_bins))
        stats_.append(float(np.sum(pf.w * ff)))
        sizes.append((len(pf.w), float(np.ptp(pf.w))))
    return dict(n=len(e), pre_mass=pre_mass, pre_stat=pre_stat, masses=np.array(masses), stats=np.array(stats_), sizes=sizes)


def _assert_unbiased(res, n_out):
    """Every bin keeps its mass up to the rounding of one systematic resample into n_out particles, in every replicate;
    the weighted within-bin statistic has the pre-resample value on average."""
    assert np.abs(res["masses"] - res["pre_mass"][None, :]).max() <= 1.0 / n_out + 1e-12
    se = res["stats"].std(ddof=1) / math.sqrt(len(res["stats"]))
    assert se > 0 and abs(res["stats"].mean() - res["pre_stat"]) < 5.0 * se, (res["stats"].mean(), res["pre_stat"], se)


def test_shrink_is_unbiased_with_unequal_bins_and_weights_thinning_branch():
    sizes = [6] * 400 + [60] * 60 + [2000] * 6
    res = _shrink_replicates(sizes)
    n = res["n"]
    assert n == 18000
    for m, spread in res["sizes"]:
        assert DISC_N_MIN <= m < n and spread > 0.0                        # thinned, with unequal weights
    _assert_unbiased(res, n)
    assert abs(res["pre_stat"]) > 0.05                                     # the statistic is not trivially zero


def test_shrink_is_unbiased_with_unequal_bins_and_weights_floor_branch():
    res = _shrink_replicates([400] * 50)                                  # thinning would leave 500 particles
    for m, spread in res["sizes"]:
        assert m == DISC_N_MIN and spread == 0.0
    _assert_unbiased(res, DISC_N_MIN)
    assert np.ptp(res["pre_mass"]) > 5.0 / DISC_N_MIN                      # bins of very different mass, same particle count


def test_shrink_is_unbiased_with_unequal_bins_and_weights_plain_branches():
    res = _shrink_replicates([30] * 50)                                   # fewer particles than the floor: an ordinary resample
    assert all(m == 1500 and spread == 0.0 for m, spread in res["sizes"])
    _assert_unbiased(res, 1500)
    res = _shrink_replicates([2] * 1500, spread=0.15)                     # above the floor, mild weights: no bin above the cap after resampling
    assert all(m == 3000 and spread == 0.0 for m, spread in res["sizes"])
    _assert_unbiased(res, 3000)


def _reference_lineage(pf, inp, q):
    """The lineage read-out with the history kept in int64 / float64 and never pruned (the storage of the exact-start
    read-out), over the same filter steps as `_reconstruct_disc`."""
    pf.reset(inp.init, inp.static, inp.map_graph)
    ev = inp.events
    he, ho, hp = [], [], []
    i = 0
    for t in np.asarray(q, dtype=float):
        j = int(np.searchsorted(ev.t_s, t, side="right"))
        if j > i:
            pf.observe(replay._slice(ev, i, j))
            i = j
        pf._last_parents = None
        dt = float(t - pf.t_last)
        if dt > 0:
            pf._advance(min(dt, 1.0))
            pf.t_last = float(t)
        pf._reweight()
        he.append(pf.e.copy())
        ho.append(pf.off.copy())
        hp.append(None if pf._last_parents is None else np.asarray(pf._last_parents).copy())
    k = int(np.argmax(pf.w))
    es, os_ = np.empty(len(he), dtype=np.int64), np.empty(len(he))
    for s_ in range(len(he) - 1, -1, -1):
        es[s_], os_[s_] = he[s_][k], ho[s_][k]
        if hp[s_] is not None:
            k = int(hp[s_][k])
    return pf.g.points(es, np.minimum(os_, pf.g.length[es])), pf.g.bearing[es], es


@pytest.mark.parametrize("shrink", [0, 1])
def test_32_bit_pruned_lineage_equals_a_64_bit_unpruned_run_on_a_large_graph(monkeypatch, shrink):
    """A graph with more than 32767 directed edges, the disc on edges with ids above that: the lineage read-out with its
    int32 / float32 history, pruned at every query, gives the edges of a float64 / int64 run that is never pruned, and
    its positions to float32 rounding."""
    c = 100.0 * (np.arange(100) - 50)
    g = make_grid(c, c)
    assert g.n_edges() > 32767
    ev, st, T, truth = drive([(1000.0, 200.0), (1000.0, -100.0), (800.0, -100.0), (800.0, -300.0)])
    lat, lon = GRID_FRAME.to_lla(1000.0, 60.0)
    cf = LocalFrame(float(lat), float(lon))
    view = EpisodeGraphView(g, cf)
    init = sp.prior_init(EpisodeInit(0.0, 0.0, 0.0, None, t_end=T), float(lat), float(lon), 400.0)
    inp = EpisodeInputs("G3", ev, st, init, input_layer="events", map_graph=view)
    q = np.arange(1.0, T, 1.0)
    xy_ref, th_ref, es_ref = _reference_lineage(MapParticleFilter("steer", seed=0, ppm=0.1, vec=1, shrink=shrink), inp, q)
    assert es_ref.max() > 32767 and (es_ref > 32767).sum() >= 10          # the read-out path uses edges a 16-bit id cannot hold
    monkeypatch.setattr(map_pf_mod, "HIST_BUDGET_B", 1.0)                 # prune at every query
    xy, th, _, _ = MapParticleFilter("steer", seed=0, ppm=0.1, vec=1, shrink=shrink, readout="lineage").reconstruct(inp, q)
    assert np.array_equal(th, th_ref)                                     # the same edges
    assert np.abs(xy - xy_ref).max() < 1e-3                               # offsets up to 100 m in float32: about 1e-5 m
    assert np.ptp(np.hypot(*np.diff(xy_ref, axis=0).T)) > 1.0             # the path moves along its edges (offsets matter)


# ---------------------------------------------------------------------------------------------------------------------
# part I: the table script (scripts/kdd_start_tables.py)

def test_time_medians_have_no_nan_bounds_when_most_windows_fail():
    """stats.median_inf interpolates between bootstrap medians and returns NaN bounds once a bound falls between two
    infinite medians; the table script uses nearest-rank bounds over the same resamples."""
    import warnings
    from cantraj import stats
    kst = _load_script("kdd_start_tables")
    rng = np.random.default_rng(0)
    drivers = rng.integers(0, 37, 400)
    for share in (0.0, 0.3, 0.45, 0.55, 0.85, 1.0):
        v = rng.uniform(20.0, 300.0, 400)
        v[rng.random(400) < share] = np.inf
        m, (lo, hi) = kst.median_ci(v, drivers)
        assert not (np.isnan(m) or np.isnan(lo) or np.isnan(hi)) and lo <= m <= hi
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            m0, (lo0, hi0) = stats.median_inf(v, drivers)
        assert m == m0                                                    # the same point estimate
        if np.isfinite(hi0):                                              # where the interpolated bounds exist, the two agree closely
            assert abs(lo - lo0) < 5.0 and abs(hi - hi0) < 5.0
    v = rng.uniform(20.0, 300.0, 400)
    v[rng.random(400) < 0.55] = np.inf
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        assert np.isnan(stats.median_inf(v, drivers)[1][1])               # the case the table script must not hit
    assert kst.median_ci(v, drivers)[1][1] == math.inf


def test_table_script_tells_unattempted_windows_from_decoder_failures(tmp_path, monkeypatch):
    import json
    from cantraj import paths
    kst = _load_script("kdd_start_tables")
    monkeypatch.setattr(paths, "PREDS", str(tmp_path))
    d = tmp_path / "run_x" / "F-M-Hm"
    d.mkdir(parents=True)
    st = "map_pf_steer_lineage_r250__G3"
    pd.DataFrame([("F-M-Hm", "map_pf_steer_lineage", "w_ok", 1.0, 1), ("F-M-Hm", "map_pf_steer_lineage", "w_failed", 2.0, 0),
                  ("_load", "_drive", "d/1", 0.5, 1), ("_graph", "w05", "w_ok", 0.7, 1), ("O-M-Hm", "map_pf_steer", "w_other_protocol", 1.0, 1)],
                 columns=["protocol", "baseline", "key", "secs", "ok"]).to_csv(d / f"{st}.part0.timing.csv", index=False)
    pd.DataFrame([("w_skipped", "map_pf_steer_lineage: ValueError: no drivable road inside the start disc")],
                 columns=["episode_id", "reason"]).to_csv(d / f"{st}.part0.skipped.csv", index=False)
    (d / f"{st}.part0.meta.json").write_text(json.dumps(dict(partial=False)))
    # a longer stem that shares the prefix must not be read
    pd.DataFrame([("F-M-Hm", "map_pf_steer_lineage", "w_of_another_stem", 1.0, 1)], columns=["protocol", "baseline", "key", "secs", "ok"]).to_csv(d / f"{st[:-4]}0__G3.part0.timing.csv", index=False)
    att, partial = kst.read_attempts("run_x", "F-M-Hm", st)
    assert att == {"w_ok", "w_failed", "w_skipped"} and partial is False
    (d / f"{st}.part1.meta.json").write_text(json.dumps(dict(partial=True)))
    assert kst.read_attempts("run_x", "F-M-Hm", st)[1] is True
    assert kst.read_attempts("run_x", "F-M-Hm", "map_beam_steer__G3") == (set(), False)

    def window(eid, driver, attempted, no_output, lock, gap=1.0, partial=False):
        return dict(episode_id=eid, driver=driver, attempted=attempted, partial=partial, no_output=no_output, capped=False, n_absent_tiles=0.0,
                    route_ok=not no_output, start_within_100=not no_output, end_within_100=not no_output, end_within_500=not no_output,
                    locked100=np.isfinite(lock), locked50=np.isfinite(lock), acquired100=np.isfinite(lock), lock100_s=lock, lock50_s=lock, acq100_s=lock,
                    start_err_m=10.0 if not no_output else math.inf, max_gap_s=gap)
    W = pd.DataFrame([window("a", "d1", True, False, 20.0), window("b", "d1", True, True, math.inf), window("c", "d2", True, False, 30.0, gap=4.0),
                      window("d", "d3", True, True, math.inf)])
    row = kst.rate_cols(W)
    assert (row["n"], row["n_no_output"], row["n_not_attempted"], row["n_ref_missing"], row["partial"], row["complete"]) == (4, 2, 0, 0, False, True)
    assert row["route_ok"] == 0.5 and row["n_nogap"] == 3 and row["locked100_nogap"] == pytest.approx(1 / 3)
    assert not any(isinstance(v, float) and np.isnan(v) for k, v in row.items() if k.endswith(("_median", "_median_lo", "_median_hi")))
    W2 = pd.concat([W, pd.DataFrame([window("e", "d2", False, True, math.inf)])], ignore_index=True)     # never attempted: flagged, not a silent failure
    row = kst.rate_cols(W2)
    assert (row["n"], row["n_no_output"], row["n_not_attempted"], row["complete"]) == (5, 3, 1, False)
    assert kst.rate_cols(W, n_ref_missing=2)["complete"] is False and kst.rate_cols(W.assign(partial=True))["complete"] is False


def test_table_script_expected_rows_and_reference_gaps(tmp_path):
    import json
    kst = _load_script("kdd_start_tables")
    rows = kst.expected_rows(["w05", "w15"])
    stems = {(r[0], r[6]) for r in rows}
    assert len(rows) == len(stems) == 2 * (5 + 5 + 3 + 2 + 3)
    assert ("w15", "map_pf_steer_lineage_r5000__G3") in stems and ("w05", "map_pf_steer_vec__G3") in stems and ("w05", "map_beam_steer_r250__G3") in stems
    assert not any("beam" in s and "_vec" in s for _, s in stems)         # the beam has no advance
    fz = tmp_path / "frozen.json"
    fz.write_text(json.dumps(dict(spacing_m=10, shrink=0, radii_w15=[250, 1000, 2500])))
    stems = {(r[0], r[6]) for r in kst.expected_rows(["w05", "w15"], str(fz))}
    assert ("w15", "map_pf_steer_lineage_r5000__G3") not in stems and ("w15", "map_pf_steer_r5000__G3") not in stems
    assert ("w05", "map_pf_steer_lineage_r5000__G3") in stems and ("w15", "map_pf_steer_lineage__G3") in stems
    assert ("w15", "map_pf_none_lineage_r1000__G1") in stems             # the speed-only radii do not follow the frozen list
    coh = pd.DataFrame(dict(episode_id=list("abcdef"), driver=["d1", "d1", "d2", "d2", "d3", "d3"], fold=["test"] * 3 + ["few_shot_heldout"] * 3,
                            max_gap_s=[1.0, 1.6, 6.0, 1.0, 31.0, 1.5]))
    t = kst.gap_table({"w05": coh}, [("test", ["test"]), ("both", ["test", "few_shot_heldout"])]).set_index("fold")
    assert t.loc["test", ["n", "n_gap_above_1p5_s", "n_gap_above_5_s", "n_gap_above_30_s", "n_gap_free"]].tolist() == [3, 2, 1, 0, 1]
    assert t.loc["both", ["n", "n_gap_above_1p5_s", "n_gap_above_5_s", "n_gap_above_30_s", "n_gap_free"]].tolist() == [6, 3, 2, 1, 3]



if __name__ == "__main__":
    if "--write-golden" in sys.argv:
        if os.path.exists(GOLDEN):
            raise SystemExit(f"{GOLDEN} exists: the reference of the unchanged decoders is never rewritten")
        os.makedirs(os.path.dirname(GOLDEN), exist_ok=True)
        flat = {f"{name}__{k}": a for name, arrs in golden_cases().items() for k, a in arrs.items()}
        np.savez_compressed(GOLDEN, **flat)
        print(f"wrote {len(flat)} arrays -> {GOLDEN}")
