"""Perturbation probe: exact quantisation, causal holds and delay, drive-keyed steering noise shared by overlapping
windows, determinism per episode, untouched other columns, unknown keys rejected."""
import numpy as np
import pytest

from cantraj.events import EventStream
from cantraj.perturb import episode_rng, parse_spec, perturb_stream


def _ev(n=500, dt=0.01, t_start=0.0):
    t = t_start + np.arange(n) * dt
    rng = np.random.default_rng(1)
    return EventStream(t, {"speed": 10 + rng.normal(0, 1, n), "steer_angle": rng.normal(0, 20, n), "other": rng.normal(0, 1, n)})


def test_quantisation_and_noise():
    ev = _ev()
    p = perturb_stream(ev, parse_spec("speed_quant=1"), episode_rng("e", "speed_quant=1"))
    assert np.allclose(p.cols["speed"], np.round(p.cols["speed"]))
    assert np.array_equal(p.cols["other"], ev.cols["other"]) and np.array_equal(p.t_s, ev.t_s)
    q = perturb_stream(ev, parse_spec("speed_noise=0.5"), episode_rng("e", "speed_noise=0.5"))
    d = q.cols["speed"] - ev.cols["speed"]
    assert 0.3 < d.std() < 0.7 and (q.cols["speed"] >= 0).all()


def test_steer_quantisation_exact():
    ev = _ev()
    ev.cols["steer_angle"][10] = np.nan
    p = perturb_stream(ev, parse_spec("steer_quant=5"), episode_rng("e", "steer_quant=5"))
    st = p.cols["steer_angle"]
    assert np.isnan(st[10]) and np.allclose(st[~np.isnan(st)] % 5, 0)
    assert np.abs(st[~np.isnan(st)] - ev.cols["steer_angle"][~np.isnan(st)]).max() <= 2.5 + 1e-9
    assert np.array_equal(p.cols["speed"], ev.cols["speed"])


def test_steer_hold_is_causal_zoh():
    ev = _ev()
    p = perturb_stream(ev, parse_spec("steer_hz=1"), episode_rng("e", "steer_hz=1"))
    st = p.cols["steer_angle"]
    # within each 1 s bin the value equals the bin's first sample, which is an earlier-or-equal event
    bins = np.floor(ev.t_s).astype(int)
    for b in np.unique(bins):
        k = np.flatnonzero(bins == b)
        assert np.all(st[k] == ev.cols["steer_angle"][k[0]])
    # changing future events never changes the past
    ev2 = _ev(); ev2.cols["steer_angle"][ev2.t_s >= 3.0] += 100.0
    p2 = perturb_stream(ev2, parse_spec("steer_hz=1"), episode_rng("e", "steer_hz=1"))
    assert np.array_equal(p2.cols["steer_angle"][ev2.t_s < 3.0], st[ev.t_s < 3.0])


def test_speed_hold_is_causal_zoh():
    ev = _ev()
    p = perturb_stream(ev, parse_spec("speed_hz=1"), episode_rng("e", "speed_hz=1"))
    v = p.cols["speed"]
    bins = np.floor(ev.t_s).astype(int)
    for b in np.unique(bins):
        k = np.flatnonzero(bins == b)
        assert np.all(v[k] == ev.cols["speed"][k[0]])
    assert np.array_equal(p.cols["steer_angle"], ev.cols["steer_angle"])


def test_steer_delay_reads_the_past_only():
    ev = _ev()
    p = perturb_stream(ev, parse_spec("steer_delay=0.5"), episode_rng("e", "steer_delay=0.5"))
    st, x, t = p.cols["steer_angle"], ev.cols["steer_angle"], ev.t_s
    for i in (0, 25, 49, 50, 200, 499):
        j = np.flatnonzero(t <= t[i] - 0.5)
        assert st[i] == (x[j[-1]] if len(j) else x[0])
    ev2 = _ev(); ev2.cols["steer_angle"][ev2.t_s >= 3.0] += 100.0
    p2 = perturb_stream(ev2, parse_spec("steer_delay=0.5"), episode_rng("e", "steer_delay=0.5"))
    assert np.array_equal(p2.cols["steer_angle"][ev2.t_s < 3.5], st[ev.t_s < 3.5])
    assert not np.array_equal(p2.cols["steer_angle"], st)


def test_steer_noise_is_binned_and_shared_by_overlapping_windows():
    spec = parse_spec("steer_noise=5")
    a = _ev(n=500)                                   # a window covering drive seconds 0 to 5
    pa = perturb_stream(a, spec, episode_rng("d/ep1", "steer_noise=5"), drive_key="d1/d")
    off = pa.cols["steer_angle"] - a.cols["steer_angle"]
    bins = np.floor(a.t_s).astype(int)
    per_bin = np.array([off[bins == b][0] for b in np.unique(bins)])
    for b in np.unique(bins):
        assert np.allclose(off[bins == b], per_bin[b])        # constant within a bin
    assert len(np.unique(np.round(per_bin, 9))) == len(per_bin)   # and different across bins
    # a window of the same drive that starts 2 s later sees the same offsets at the same drive seconds
    b_ev = _ev(n=300, t_start=2.0)
    pb = perturb_stream(b_ev, spec, episode_rng("d/ep2", "steer_noise=5"), drive_key="d1/d")
    offb = pb.cols["steer_angle"] - b_ev.cols["steer_angle"]
    assert np.allclose(offb[np.floor(b_ev.t_s).astype(int) == 3], per_bin[3])
    # another drive, or another release seed, gets other offsets; the speed column is untouched
    pc = perturb_stream(a, spec, episode_rng("d/ep1", "steer_noise=5"), drive_key="d2/d")
    assert not np.allclose(pc.cols["steer_angle"], pa.cols["steer_angle"])
    pd_ = perturb_stream(a, spec, episode_rng("d/ep1", "steer_noise=5"), drive_key="d1/d", release_seed=1)
    assert not np.allclose(pd_.cols["steer_angle"], pa.cols["steer_angle"])
    assert np.array_equal(pa.cols["speed"], a.cols["speed"])
    # many bins: the offsets have about the requested spread
    long = _ev(n=60000)
    pl = perturb_stream(long, spec, episode_rng("x", "steer_noise=5"), drive_key="d1/d")
    o = pl.cols["steer_angle"] - long.cols["steer_angle"]
    assert 3.5 < np.std([o[np.floor(long.t_s).astype(int) == b][0] for b in range(600)]) < 6.5


def test_fixed_order_noise_quantise_hold_delay():
    ev = _ev()
    spec = parse_spec("steer_delay=0.5,steer_hz=1,steer_quant=5,steer_noise=2")
    p = perturb_stream(ev, spec, episode_rng("e", "x"), drive_key="d/d")
    # whatever the spec order, the result is quantised (noise came first), held and then delayed
    st = p.cols["steer_angle"]
    assert np.allclose(st % 5, 0)
    assert np.all(st[(ev.t_s >= 0.5) & (ev.t_s < 1.5)] == st[np.flatnonzero(ev.t_s >= 0.5)[0]])


def test_determinism_per_episode_and_unknown_key():
    ev = _ev()
    a = perturb_stream(ev, parse_spec("speed_noise=0.5"), episode_rng("drive/ep1", "speed_noise=0.5"))
    b = perturb_stream(ev, parse_spec("speed_noise=0.5"), episode_rng("drive/ep1", "speed_noise=0.5"))
    c = perturb_stream(ev, parse_spec("speed_noise=0.5"), episode_rng("drive/ep2", "speed_noise=0.5"))
    assert np.array_equal(a.cols["speed"], b.cols["speed"]) and not np.array_equal(a.cols["speed"], c.cols["speed"])
    with pytest.raises(ValueError):
        parse_spec("steer_jitter=1")


# ---- KDD E2 additions: direction-only steering, long holds, fixed order with the new operation, pinned outputs -------
import hashlib

from cantraj import perturb as P


def test_steer_sign_is_direction_only_with_dead_band():
    t = np.arange(9) * 0.01
    x = np.array([-200.0, -10.5, -10.0, -3.0, 0.0, 10.0, 10.0000001, 55.0, np.nan])
    ev = EventStream(t, {"speed": np.full(9, 7.0), "steer_angle": x.copy(), "other": np.arange(9.0)})
    p = perturb_stream(ev, parse_spec("steer_sign=10"), episode_rng("e", "steer_sign=10"))
    level = P.STEER_SIGN_LEVEL_FACTOR * 10.0
    assert level == 20.0
    st = p.cols["steer_angle"]
    assert np.array_equal(st[:8], np.array([-level, -level, 0.0, 0.0, 0.0, 0.0, level, level]))   # |angle| = D is straight
    assert np.isnan(st[8])
    assert np.array_equal(p.cols["speed"], ev.cols["speed"]) and np.array_equal(p.cols["other"], ev.cols["other"])
    assert np.array_equal(ev.cols["steer_angle"][:8], x[:8])                  # the input stream is not modified
    # the release is a three-level quantiser of step 2 D that saturates at +-2 D
    ev2 = _ev(n=4000)
    ev2.cols["steer_angle"] *= 3.0
    s2 = perturb_stream(ev2, parse_spec("steer_sign=10"), episode_rng("e", "x")).cols["steer_angle"]
    assert set(np.unique(s2)) == {-20.0, 0.0, 20.0}
    assert np.array_equal(s2, np.clip(np.round(ev2.cols["steer_angle"] / 20.0) * 20.0, -20.0, 20.0))
    # left is positive: the sign of the release follows the sign of the angle
    k = s2 != 0
    assert np.array_equal(np.sign(s2[k]), np.sign(ev2.cols["steer_angle"][k]))


@pytest.mark.parametrize("hz", [0.1, 0.05, 0.02])
def test_long_holds_take_the_first_sample_of_each_bin(hz):
    ev = _ev(n=30000, t_start=137.3)                      # 300 s that start inside a bin
    period = 1.0 / hz
    spec = f"steer_hz={hz:g},speed_hz={hz:g}"
    p = perturb_stream(ev, parse_spec(spec), episode_rng("e", spec))
    bins = np.floor(ev.t_s / period).astype(int)
    assert len(np.unique(bins)) in (int(300 * hz), int(300 * hz) + 1)
    for name in ("steer_angle", "speed"):
        out = p.cols[name]
        for b in np.unique(bins):
            k = np.flatnonzero(bins == b)
            assert np.all(out[k] == ev.cols[name][k[0]])
        assert len(np.unique(out)) <= len(np.unique(bins))
    assert np.array_equal(p.cols["other"], ev.cols["other"]) and np.array_equal(p.t_s, ev.t_s)
    # causal: changing the stream after 250 s never changes what was released before
    ev2 = _ev(n=30000, t_start=137.3)
    late = ev2.t_s >= 137.3 + 250.0
    ev2.cols["steer_angle"][late] += 100.0
    ev2.cols["speed"][late] += 5.0
    p2 = perturb_stream(ev2, parse_spec(spec), episode_rng("e", spec))
    for name in ("steer_angle", "speed"):
        assert np.array_equal(p2.cols[name][~late], p.cols[name][~late])
    # a whole drive and one of its windows agree from the window's first full bin on
    w = ev.window(200.0, 300.0)
    pw = perturb_stream(w, parse_spec(spec), episode_rng("e", spec))
    full = (ev.t_s >= 200.0) & (ev.t_s <= 300.0)
    after = w.t_s >= period * np.ceil(200.0 / period)
    assert np.array_equal(pw.cols["steer_angle"][after], p.cols["steer_angle"][full][after])
    assert np.all(pw.cols["steer_angle"][~after] == w.cols["steer_angle"][0])


def test_hold_of_an_empty_stream():
    ev = EventStream(np.zeros(0), {"speed": np.zeros(0), "steer_angle": np.zeros(0)})
    p = perturb_stream(ev, parse_spec("steer_hz=0.05,speed_hz=0.1,steer_sign=10"), episode_rng("e", "x"))
    assert len(p) == 0 and len(p.cols["steer_angle"]) == 0


def test_fixed_order_with_the_direction_operation():
    """noise -> quantise -> direction -> hold -> delay, whatever the order in the spec string."""
    ev = _ev(n=3000)
    ev.cols["steer_angle"] *= 2.0
    a = perturb_stream(ev, parse_spec("steer_delay=0.5,steer_hz=1,steer_sign=10,steer_quant=5,steer_noise=2"), episode_rng("e", "x"), drive_key="d/d")
    b = perturb_stream(ev, parse_spec("steer_noise=2,steer_quant=5,steer_sign=10,steer_hz=1,steer_delay=0.5"), episode_rng("e", "y"), drive_key="d/d")
    assert np.array_equal(a.cols["steer_angle"], b.cols["steer_angle"])
    t, x = ev.t_s, ev.cols["steer_angle"]
    step = x + P._binned_offsets(t, 2.0, "d/d|steer_angle|steer_noise=2|seed=0")
    step = P._quantise(step, 5.0)
    step = P._sign(step, 10.0)
    step = P._hold(t, step, 1.0)
    step = P._delay(t, step, 0.5)
    assert np.array_equal(a.cols["steer_angle"], step)
    assert set(np.unique(a.cols["steer_angle"])) <= {-20.0, 0.0, 20.0}
    # quantise before direction: 12 degrees quantised to 10 is inside the dead band, 13 quantised to 15 is outside
    one = EventStream(np.arange(2) * 0.01, {"steer_angle": np.array([12.0, 13.0])})
    assert np.array_equal(perturb_stream(one, parse_spec("steer_sign=10,steer_quant=5"), episode_rng("e", "z")).cols["steer_angle"], [0.0, 20.0])


# The probe as it was before the direction operation was added (benchmark v1.1, run icde_probe), copied unchanged:
# the existing specs must keep giving exactly these values.
def _reference_perturb_stream(ev, spec, rng, drive_key="", release_seed=0):
    def hold(t, x, hz):
        period = 1.0 / hz
        bins = np.floor(t / period).astype(np.int64)
        first = np.r_[True, bins[1:] != bins[:-1]]
        idx = np.maximum.accumulate(np.where(first, np.arange(len(t)), 0))
        return x[idx]

    def quantise(x, q):
        return np.where(np.isfinite(x), np.round(x / q) * q, x)

    def binned_offsets(t, std, key):
        bins = np.floor(t / 1.0).astype(np.int64)
        uniq, inv = np.unique(bins, return_inverse=True)
        vals = np.empty(len(uniq))
        for i, b in enumerate(uniq):
            h = hashlib.sha256(f"{key}|{int(b)}".encode()).digest()
            vals[i] = np.random.default_rng(int.from_bytes(h[:8], "little")).normal(0.0, std)
        return vals[inv]

    def delay(t, x, d):
        j = np.searchsorted(t, t - d, side="right") - 1
        return x[np.maximum(j, 0)]

    if not spec:
        return ev
    cols = {k: v.copy() for k, v in ev.cols.items()}
    t = ev.t_s
    if "speed" in cols:
        v = cols["speed"]
        if spec.get("speed_noise", 0.0) > 0:
            fin = np.isfinite(v)
            v = v + np.where(fin, rng.normal(0.0, spec["speed_noise"], len(v)), 0.0)
            v = np.where(fin, np.maximum(v, 0.0), v)
        q = spec.get("speed_quant", 0.0)
        if q > 0:
            v = quantise(v, q)
        f = spec.get("speed_hz", 0.0)
        if f > 0:
            v = hold(t, v, f)
        cols["speed"] = v
    if "steer_angle" in cols:
        st = cols["steer_angle"]
        s = spec.get("steer_noise", 0.0)
        if s > 0:
            key = f"{drive_key}|steer_angle|steer_noise={s:g}|seed={release_seed}"
            st = np.where(np.isfinite(st), st + binned_offsets(t, s, key), st)
        q = spec.get("steer_quant", 0.0)
        if q > 0:
            st = quantise(st, q)
        f = spec.get("steer_hz", 0.0)
        if f > 0:
            st = hold(t, st, f)
        d = spec.get("steer_delay", 0.0)
        if d > 0:
            st = delay(t, st, d)
        cols["steer_angle"] = st
    return EventStream(t.copy(), cols, ev.nominal_dt)


def _pin_stream(n=6000):
    """Built from integers only, so the values are the same on every platform."""
    i = np.arange(n, dtype=np.int64)
    speed = ((i * 37) % 4001) / 100.0
    steer = ((i * 7919) % 36001) / 100.0 - 180.0
    steer[[5, 1234]] = np.nan
    speed[[77]] = np.nan
    return EventStream(100.0 + i * 0.01, {"speed": speed, "steer_angle": steer, "other": (i % 13) / 4.0})


PROBE_SPECS = ["steer_quant=2", "steer_quant=5", "steer_quant=10", "steer_quant=20", "steer_hz=1", "steer_hz=0.2", "steer_noise=5", "steer_noise=2",
               "steer_delay=0.5", "speed_quant=1", "speed_quant=5", "speed_hz=1", "speed_quant=2"]          # scripts/run_icde_probe.sh
OTHER_SPECS = ["speed_noise=0.5", "speed_quant=1,speed_noise=0.5,steer_hz=1", "steer_delay=0.5,steer_hz=1,steer_quant=5,steer_noise=2"]
# sha256 (first 20 hex digits) of speed, steering, other and time of the released pin stream, computed with the probe
# before the direction operation was added. Specs with random noise are left to the reference comparison below, because
# their bytes depend on the random generator of the installed numpy. (20 digits, not 16: a string of exactly 16 hex
# digits is what the privacy scans of this project take for a log identifier.)
PINNED = {
    "steer_quant=2": "aa98b9224ea56c5171de", "steer_quant=5": "7486be8f69da79236151", "steer_quant=10": "7ad2f2e835ac6152ca37",
    "steer_quant=20": "e594f55bcacc3f48d4b9", "steer_hz=1": "24f6f0753cc41d7cda3a", "steer_hz=0.2": "4da18c0d9c98a103e5a2",
    "steer_delay=0.5": "fdd84259280cac584173", "speed_quant=1": "02787226d69a9da1bfba", "speed_quant=5": "eee520ccfabed62b76be",
    "speed_hz=1": "08d70952012f1560b78e", "speed_quant=2": "1cb3c984b03109417ade",
}


def _digest(p):
    h = hashlib.sha256()
    for k in ("speed", "steer_angle", "other"):
        h.update(np.ascontiguousarray(p.cols[k]).tobytes())
    h.update(np.ascontiguousarray(p.t_s).tobytes())
    return h.hexdigest()[:20]


@pytest.mark.parametrize("spec", PROBE_SPECS + OTHER_SPECS)
def test_existing_specs_are_bit_identical_to_the_probe_before_the_change(spec):
    eid, key = "driver_x/drive_y/w05/k003", "driver_x/drive_y"
    new = perturb_stream(_pin_stream(), parse_spec(spec), episode_rng(eid, spec), drive_key=key)
    old = _reference_perturb_stream(_pin_stream(), parse_spec(spec), episode_rng(eid, spec), drive_key=key)
    assert set(new.cols) == set(old.cols)
    for name in old.cols:
        assert np.array_equal(new.cols[name], old.cols[name], equal_nan=True)
        assert new.cols[name].tobytes() == old.cols[name].tobytes()
    assert np.array_equal(new.t_s, old.t_s)
    if spec in PINNED:
        assert _digest(new) == PINNED[spec]


def test_every_probe_level_is_pinned_or_random():
    assert set(PINNED) == {s for s in PROBE_SPECS if "noise" not in s}
    assert all(len(v) == 20 for v in PINNED.values())


def test_release_only_drops_every_column_the_probe_cannot_degrade():
    """A release is the event times, speed and steering-wheel angle. Signal group G3 also carries the steering-wheel
    rate, which no operation degrades. By default it passes through byte for byte (the published probe); with
    release_only the degraded stream holds no column outside the release, and the released values are the same."""
    from cantraj.inputs import EpisodeInit, EpisodeInputs, StaticParams
    from cantraj.registry import group_signals
    assert P.RELEASED_SIGNALS == ("speed", "steer_angle")
    n = 3000
    t = 50.0 + np.arange(n) * 0.01
    steer = 60.0 * np.sin(2 * np.pi * t / 9.0)
    ev = EventStream(t, {"speed": 10.0 + 3.0 * np.sin(t / 7.0), "steer_angle": steer, "steer_rate": np.gradient(steer, t), "accel_long": np.zeros(n)})
    inp = EpisodeInputs("G3", ev, StaticParams(wheelbase_m=2.7, steer_ratio=15.0), EpisodeInit(t[0], 0.0, 0.0, 0.0, t_end=t[-1]))
    assert inp.events.names() == group_signals("G3") == ["speed", "steer_angle", "steer_rate"]       # what a G3 method is handed
    for spec in ("steer_quant=20", "steer_hz=0.05", "steer_sign=10", "steer_noise=20", "steer_delay=0.5", "speed_quant=5", "speed_hz=0.1",
                 "steer_quant=20,speed_quant=5"):
        full = perturb_stream(inp.events, parse_spec(spec), episode_rng("e", spec), drive_key="d/d")
        assert full.names() == ["speed", "steer_angle", "steer_rate"]
        assert full.cols["steer_rate"].tobytes() == inp.events.cols["steer_rate"].tobytes()          # default: untouched
        rel = perturb_stream(inp.events, parse_spec(spec), episode_rng("e", spec), drive_key="d/d", release_only=True)
        assert rel.names() == list(P.RELEASED_SIGNALS)                                               # no undegraded steering column
        assert not (set(group_signals("G3")) - set(P.RELEASED_SIGNALS)) & set(rel.names())
        for name in P.RELEASED_SIGNALS:
            assert rel.cols[name].tobytes() == full.cols[name].tobytes()
        assert np.array_equal(rel.t_s, inp.events.t_s) and rel.nominal_dt == inp.events.nominal_dt
    # no operation: the default returns the stream itself (as before), release_only a reduced copy
    assert perturb_stream(inp.events, {}, episode_rng("e", "")) is inp.events
    clean = perturb_stream(inp.events, {}, episode_rng("e", ""), release_only=True)
    assert clean.names() == list(P.RELEASED_SIGNALS) and clean.cols["steer_angle"].tobytes() == inp.events.cols["steer_angle"].tobytes()
    view = P.release_view(inp.events)
    assert view.names() == list(P.RELEASED_SIGNALS) and view.cols["speed"] is not inp.events.cols["speed"]
    only_speed = perturb_stream(inp.events.select(["speed"]), parse_spec("speed_quant=1"), episode_rng("e", "x"), release_only=True)
    assert only_speed.names() == ["speed"]                                                           # a speed-only group
