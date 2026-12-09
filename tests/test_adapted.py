"""Adapted attacker (KDD E2): what is inferred from a released stream, the reconstructions, the wrapper and the
variant registry. Synthetic streams and tables only; no drive, map tile, reference position or generated file is read
(the direction table of reports/kdd/ is put out of reach for every test)."""
import math
import pathlib
import re

import numpy as np
import pytest

from cantraj.baselines import adapted as A
from cantraj.baselines.map_beam import MapBeamSearch
from cantraj.events import EventStream
from cantraj.perturb import RELEASED_SIGNALS, episode_rng, parse_spec, perturb_stream
from cantraj import replay

from test_map_beam import _inputs, grid_graph


@pytest.fixture(autouse=True)
def _no_generated_table(monkeypatch, tmp_path):
    """The default direction table is a generated file (reports/kdd/steer_sign_table.csv). A test that reached for it
    would pass here and fail in a checkout without it, so the default path points to a file that does not exist."""
    monkeypatch.setattr(A, "SIGN_TABLE_FILE", str(tmp_path / "absent" / "steer_sign_table.csv"))
    A.load_sign_table.cache_clear()
    yield
    A.load_sign_table.cache_clear()


def _stream(n=30000, dt=0.01, t_start=137.3):
    """A live stream: speed without a grid, steering on the 0.0625 degree grid of a real sensor."""
    t = t_start + np.arange(n) * dt
    speed = np.clip(12 + 8 * np.sin(2 * np.pi * t / 90) + 3 * np.sin(2 * np.pi * t / 17), 0, None)
    steer = 40 * np.sin(2 * np.pi * t / 23) * (np.sin(2 * np.pi * t / 61) > 0.3) + 4 * np.sin(2 * np.pi * t / 5.1)
    return EventStream(t, {"speed": speed, "steer_angle": np.round(steer / 0.0625) * 0.0625})


def _release(ev, spec):
    return perturb_stream(ev, parse_spec(spec), episode_rng("e", spec), drive_key="d/d")


def _table():
    """A direction table with one magnitude per speed bin for every dead band (first step: 15 degrees)."""
    edges = np.array(A.SIGN_SPEED_EDGES)
    mean = {d: 100.0 - 8.0 * np.arange(len(edges)) for d in A.SIGN_DEAD_BANDS}
    return dict(edges=edges, mean=mean, first_mean={d: np.full(len(edges), 15.0) for d in A.SIGN_DEAD_BANDS},
                first_share={d: np.full(len(edges), 0.1) for d in A.SIGN_DEAD_BANDS})


def _rmse(a, b):
    return float(np.sqrt(np.mean((a - b) ** 2)))


# ---- grid ------------------------------------------------------------------------------------------------------------
def test_grid_has_the_13_probe_levels_10_new_ones_and_3_reserve_levels():
    assert len(A.EXISTING_LEVELS) == 13 and len(A.NEW_LEVELS) == 10 and len(A.LEVELS) == 23 and len(A.RESERVE_LEVELS) == 3
    new = {tag: spec for tag, (spec, _, _) in A.NEW_LEVELS.items()}
    assert new == {"sq45": "steer_quant=45", "sq90": "steer_quant=90", "ss10": "steer_sign=10", "s01hz": "steer_hz=0.1",
                   "s005hz": "steer_hz=0.05", "sn20": "steer_noise=20", "pq10": "speed_quant=10", "v02hz": "speed_hz=0.2",
                   "v01hz": "speed_hz=0.1", "j1": "steer_quant=20,speed_quant=5"}
    assert {spec for spec, _, _ in A.RESERVE_LEVELS.values()} == {"steer_noise=50", "speed_quant=20", "steer_hz=0.02"}
    assert not set(A.RESERVE_LEVELS) & set(A.LEVELS)
    for spec, family, _ in list(A.LEVELS.values()) + list(A.RESERVE_LEVELS.values()):
        keys = set(parse_spec(spec))
        assert family == ("joint" if len({k.split("_")[0] for k in keys}) == 2 else "steer" if all(k.startswith("steer") for k in keys) else "speed")


def test_existing_levels_are_the_levels_of_the_published_probe():
    """Tag and spec of the 13 existing levels, read from the chain script that produced the published sweep."""
    text = (pathlib.Path(__file__).resolve().parents[1] / "scripts" / "run_icde_probe.sh").read_text()
    probe = {}
    for line in re.findall(r'^(?:CORE|REST)_(?:STEER|SPEED)="([^"]*)"', text, flags=re.M):
        for item in line.split():
            tag, spec = item.split(":")
            assert tag not in probe
            probe[tag] = spec
    assert len(probe) == 13
    assert {tag: spec for tag, (spec, _, _) in A.EXISTING_LEVELS.items()} == probe
    steer_tags = set(re.search(r'^CORE_STEER="([^"]*)"', text, flags=re.M).group(1).replace(":", " ").split()[::2])
    assert all(A.EXISTING_LEVELS[tag][1] == "steer" for tag in steer_tags)


# ---- inference -------------------------------------------------------------------------------------------------------
def test_a_live_stream_shows_no_release_operation():
    info = A.infer_release(_stream())
    assert info["speed"] == A.SignalRelease() and info["steer_angle"] == A.SignalRelease()
    info10 = A.infer_release(_stream(n=3000, dt=0.1))                      # the same at a 10 Hz message rate
    assert info10["speed"] == A.SignalRelease() and info10["steer_angle"] == A.SignalRelease()


@pytest.mark.parametrize("spec,signal,step", [("steer_quant=2", "steer_angle", 2.0), ("steer_quant=5", "steer_angle", 5.0),
                                              ("steer_quant=20", "steer_angle", 20.0), ("speed_quant=1", "speed", 1.0),
                                              ("speed_quant=2", "speed", 2.0), ("speed_quant=10", "speed", 10.0)])
def test_step_inference(spec, signal, step):
    info = A.infer_release(_release(_stream(), spec))
    assert info[signal].step == pytest.approx(step, rel=1e-9) and info[signal].period == 0.0
    other = "speed" if signal == "steer_angle" else "steer_angle"
    assert info[other] == A.SignalRelease()                                # the untouched signal shows nothing


def test_two_arbitrary_values_are_not_a_quantiser():
    assert A.infer_step(np.array([4.0, 22.0, 4.0]), A.MIN_SPEED_STEP_MPS) == (0.0, False)     # not multiples of 18
    assert A.infer_step(np.array([0.0, 10.0, 20.0, 10.0]), A.MIN_SPEED_STEP_MPS) == (10.0, False)
    assert A.infer_step(np.array([10.0, 30.0]), A.MIN_SPEED_STEP_MPS) == (0.0, False)         # gaps of 20, values not on that grid
    assert A.infer_step(np.array([np.nan, 7.0]), A.MIN_SPEED_STEP_MPS) == (0.0, False)
    assert A.infer_step(np.array([-20.0, 0.0, 20.0]), A.MIN_STEER_STEP_DEG) == (20.0, True)
    assert A.infer_step(np.array([-0.1, 0.0, 0.1]), A.MIN_STEER_STEP_DEG) == (0.0, False)     # below a material step


def test_step_inference_on_a_decimal_step_and_a_joint_level():
    ev = _stream()
    ev.cols["steer_angle"] = np.round(ev.cols["steer_angle"] / 0.3) * 0.3   # a coarse native grid is not a release step
    assert A.infer_release(ev)["steer_angle"].step == 0.0
    step, three = A.infer_step(np.round(_stream().cols["steer_angle"] / 2.5) * 2.5, A.MIN_STEER_STEP_DEG)
    assert step == pytest.approx(2.5, rel=1e-9) and not three
    info = A.infer_release(_release(_stream(), "steer_quant=20,speed_quant=5"))
    assert info["steer_angle"].step == pytest.approx(20.0) and info["speed"].step == pytest.approx(5.0)


@pytest.mark.parametrize("spec,signal,period,dt", [("steer_hz=1", "steer_angle", 1.0, 0.01), ("steer_hz=0.2", "steer_angle", 5.0, 0.01),
                                                   ("steer_hz=0.1", "steer_angle", 10.0, 0.01), ("steer_hz=0.05", "steer_angle", 20.0, 0.01),
                                                   ("speed_hz=1", "speed", 1.0, 0.01), ("speed_hz=0.2", "speed", 5.0, 0.01),
                                                   ("speed_hz=0.1", "speed", 10.0, 0.1), ("steer_hz=1", "steer_angle", 1.0, 0.1)])
def test_period_inference(spec, signal, period, dt):
    ev = _stream(n=int(300 / dt), dt=dt)
    rng = np.random.default_rng(5)
    ev.t_s = ev.t_s + rng.uniform(0, 0.2 * dt, len(ev))                   # message jitter
    info = A.infer_release(_release(ev, spec))
    assert info[signal].period == pytest.approx(period, rel=2e-3)
    other = "speed" if signal == "steer_angle" else "steer_angle"
    assert info[other].period == 0.0


def test_period_fit_on_a_long_stream_with_outliers():
    """Thousands of gaps, some of them off the grid (changes seen late after message gaps): the chance test works in
    log space and the period is still found; gaps at random places are rejected."""
    rng = np.random.default_rng(11)
    k = rng.integers(1, 4, 4000)
    d = k * 1.0 + rng.uniform(-0.01, 0.01, 4000)
    d[rng.choice(4000, 200, replace=False)] += rng.uniform(0.2, 0.8, 200)
    p, share = A._fit_period(np.sort(d), 0.015, 0.25)
    assert p == pytest.approx(1.0, rel=1e-3) and 0.94 < share < 0.96
    assert A._fit_period(np.sort(rng.uniform(1.0, 30.0, 4000)), 0.015, 0.25) == (0.0, 0.0)
    assert A._log_binom_tail(10, 10, 0.25) == pytest.approx(10 * math.log(0.25))
    assert A._log_binom_tail(5, 0, 0.3) == 0.0 and A._log_binom_tail(3, 2, 0.5) == pytest.approx(math.log(0.5))
    assert math.exp(A._log_binom_tail(5000, 4500, 0.06)) == 0.0            # far below any float, no overflow on the way


def test_quantised_live_streams_are_not_taken_for_holds():
    for dt in (0.01, 0.1):
        ev = _stream(n=int(300 / dt), dt=dt)
        for spec in ("speed_quant=1", "speed_quant=2", "speed_quant=5", "steer_quant=5", "steer_sign=10", "steer_noise=5"):
            info = A.infer_release(_release(ev, spec))
            assert info["speed"].period == 0.0 and info["steer_angle"].period == 0.0, (spec, dt)


def test_direction_only_and_noise_inference():
    ev = _stream()
    info = A.infer_release(_release(ev, "steer_sign=10"))["steer_angle"]
    assert info.three_level and info.step == pytest.approx(20.0)           # dead band = half the released level
    quant = A.infer_release(_release(ev, "steer_quant=20"))["steer_angle"]
    assert not quant.three_level                                           # this stream leaves the first step
    for s in (2.0, 5.0, 20.0):
        n = A.infer_release(_release(ev, f"steer_noise={s:g}"))["steer_angle"]
        assert n.noise_bin == 1.0 and 0.7 * s < n.noise < 1.4 * s and n.step == 0.0 and n.period == 0.0


# ---- holds -----------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("hz", [1.0, 0.2, 0.05])
def test_linear_signals_are_recovered_exactly_from_holds(hz):
    t = 137.3 + np.arange(30000) * 0.01
    x = 3.0 + 0.7 * t
    ev = EventStream(t, {"speed": x.copy(), "steer_angle": -2.0 * x})
    spec = f"steer_hz={hz:g},speed_hz={hz:g}"
    p = _release(ev, spec)
    assert _rmse(p.cols["speed"], x) > 0.1                                 # the release is a staircase
    period = A.infer_hold(t, p.cols["speed"])
    assert period == pytest.approx(1.0 / hz, rel=1e-3)
    rec = A.undo_hold(t, p.cols["speed"], period)
    last = t[np.flatnonzero(np.diff(p.cols["speed"]) != 0)[-1] + 1]        # first sample of the last hold bin
    assert np.allclose(rec[t <= last], x[t <= last], rtol=0, atol=1e-9)
    assert np.all(rec[t > last] == p.cols["speed"][-1])                    # kept after the last change
    out = A.reconstruct_stream(p)                                          # the chain finds and undoes both holds
    assert np.allclose(out.cols["speed"][t <= last], x[t <= last], atol=1e-9)
    assert np.allclose(out.cols["steer_angle"][t <= last], -2.0 * x[t <= last], atol=1e-9)


def test_hold_reconstruction_keeps_flat_stretches_and_fills_missing_samples():
    t = np.arange(4000) * 0.01
    x = np.where(t < 20.0, 5.0, 5.0 + (t - 20.0))                          # flat, then a ramp
    held = perturb_stream(EventStream(t, {"speed": x}), parse_spec("speed_hz=1"), episode_rng("e", "x")).cols["speed"]
    rec = A.undo_hold(t, held, 1.0)
    assert np.allclose(rec[t <= 39.0], x[t <= 39.0], atol=1e-9)            # no ramp is invented before the change at 21 s
    held[1500:1600] = np.nan
    rec2 = A.undo_hold(t, held, 1.0)
    assert np.isfinite(rec2).all() and np.allclose(rec2[t <= 39.0], x[t <= 39.0], atol=1e-9)


def test_hold_reconstruction_keeps_a_flat_stretch_between_two_ramps():
    """The knot at the first sample of the last unchanged bin: without it the flat stretch would become a slow ramp."""
    t = np.arange(4000) * 0.01
    x = np.where(t < 10.0, t, np.where(t < 20.0, 10.0, 10.0 + 2.0 * (t - 20.0)))            # ramp, flat for 10 s, ramp
    held = _release(EventStream(t, {"speed": x}), "speed_hz=1").cols["speed"]
    assert _rmse(held, x) > 0.3
    rec = A.undo_hold(t, held, 1.0)
    flat = (t >= 10.0) & (t <= 20.0)
    assert np.abs(rec[flat] - 10.0).max() < 1e-9
    assert np.allclose(rec[t <= 39.0], x[t <= 39.0], atol=1e-9)
    assert np.array_equal(A.reconstruct_stream(EventStream(t, {"speed": held})).cols["speed"], rec)


GAPS = [(150.4, 152.85), (201.2, 201.93), (260.1, 268.88), (280.5, 281.3)]   # message gaps (s); three of them cross a 1 s bin border


def _with_gaps(ev, gaps=GAPS):
    keep = np.ones(len(ev), dtype=bool)
    for a, b in gaps:
        keep &= ~((ev.t_s >= a) & (ev.t_s < b))
    return EventStream(ev.t_s[keep], {k: v[keep] for k, v in ev.cols.items()})


@pytest.mark.parametrize("dt", [0.01, 0.1])
def test_a_message_gap_does_not_switch_the_hold_inference_off(dt):
    """The first event after a message gap that crosses a bin border is a late change, and the next change follows it
    by less than any hold period. Such changes are set aside before the test on the smallest gap between changes."""
    live = _with_gaps(_stream(n=int(300 / dt), dt=dt))
    assert int((np.diff(live.t_s) > 0.5).sum()) == len(GAPS)
    info = A.infer_release(live)
    assert info["speed"] == A.SignalRelease() and info["steer_angle"] == A.SignalRelease()   # gaps alone are not a hold
    for spec, signal, period in (("steer_hz=1", "steer_angle", 1.0), ("speed_hz=1", "speed", 1.0), ("steer_hz=0.2", "steer_angle", 5.0),
                                 ("speed_hz=0.1", "speed", 10.0)):
        rel = _release(live, spec)
        if period == 1.0:                                                  # the late change is in the stream
            chg = np.flatnonzero(np.diff(rel.cols[signal]) != 0) + 1
            assert np.diff(rel.t_s[chg]).min() < 0.2
        assert A.infer_release(rel)[signal].period == pytest.approx(period, rel=2e-3), spec
        rec = A.reconstruct_stream(rel)
        assert _rmse(rec.cols[signal], live.cols[signal]) < 0.7 * _rmse(rel.cols[signal], live.cols[signal]), spec


def test_one_late_message_does_not_switch_the_hold_inference_off():
    """The first message of a bin comes 60 ms late (a hiccup, not a message gap): the gap before it is longer and the
    gap after it shorter than a period. The smallest gap is then off the grid and no other gap is a multiple of it,
    so the fit must not rest on the smallest gap alone."""
    ev = _with_gaps(_stream(), [(200.0, 200.06), (250.0, 250.04)])
    assert np.diff(ev.t_s).max() < 0.1                                     # no message gap in the sense of the gap rule
    assert A.infer_release(ev)["speed"].period == 0.0 and A.infer_release(ev)["steer_angle"].period == 0.0
    for spec, signal in (("steer_hz=1", "steer_angle"), ("speed_hz=1", "speed")):
        rel = _release(ev, spec)
        chg = np.flatnonzero(np.diff(rel.cols[signal]) != 0) + 1
        d = np.sort(np.diff(rel.t_s[chg]))
        assert 0.93 < d[0] < 0.95 and 0.95 < d[1] < 0.97 and abs(d[2] - 1.0) < 0.005      # two gaps off the grid, the rest on it
        period, share = A._fit_period(d, 0.015, 0.25)
        assert period == pytest.approx(1.0, rel=1e-3) and share > 0.98
        assert A.infer_release(rel)[signal].period == pytest.approx(1.0, rel=1e-3)
        rec = A.reconstruct_stream(rel)
        assert _rmse(rec.cols[signal], ev.cols[signal]) < 0.7 * _rmse(rel.cols[signal], ev.cols[signal])
    assert A.HOLD_SEED_SHARES[0] == 0.0 and max(A.HOLD_SEED_SHARES) <= 1.0 - A.MIN_HOLD_EXPLAINED + 1e-12


@pytest.mark.parametrize("dt", [0.01, 0.1])
def test_linear_signals_are_recovered_exactly_from_holds_across_message_gaps(dt):
    """A late change is a knot at its own time and no flat stretch is invented for bins that were not seen."""
    t = 137.3 + np.arange(int(300 / dt)) * dt
    ev = _with_gaps(EventStream(t, {"speed": 3.0 + 0.7 * t, "steer_angle": -2.0 * (3.0 + 0.7 * t)}))
    t, x = ev.t_s, ev.cols["speed"]
    p = _release(ev, "steer_hz=1,speed_hz=1")
    period = A.infer_hold(t, p.cols["speed"], ev.nominal_dt)
    assert period == pytest.approx(1.0, rel=1e-3)
    rec = A.undo_hold(t, p.cols["speed"], period, ev.nominal_dt)
    last = t[np.flatnonzero(np.diff(p.cols["speed"]) != 0)[-1] + 1]
    assert np.allclose(rec[t <= last], x[t <= last], rtol=0, atol=1e-9)
    out = A.reconstruct_stream(p)
    assert np.allclose(out.cols["speed"][t <= last], x[t <= last], atol=1e-9)
    assert np.allclose(out.cols["steer_angle"][t <= last], -2.0 * x[t <= last], atol=1e-9)


def test_unchanged_bins_before_a_message_gap_stay_flat():
    """Flat, a message gap, then a new value: the flat stretch ends with the last bin seen before the gap."""
    t = np.arange(6000) * 0.01
    x = np.where(t < 30.0, 5.0 + 0.5 * np.minimum(t, 10.0), 40.0)          # ramp to 10 s, flat at 10 until 30 s, then 40
    ev = _with_gaps(EventStream(t, {"speed": x}), [(22.4, 30.6)])
    t = ev.t_s
    held = _release(ev, "speed_hz=1").cols["speed"]
    rec = A.undo_hold(t, held, 1.0, ev.nominal_dt)
    seen_flat = (t >= 10.0) & (t <= 22.0)                                  # bins 10 to 22 were seen with the same value
    assert np.abs(rec[seen_flat] - 10.0).max() < 1e-9
    assert np.all(rec[t >= 30.6] == 40.0) and np.all((rec[(t > 22.0) & (t < 22.4)] >= 10.0) & (rec[(t > 22.0) & (t < 22.4)] < 12.0))


# ---- quantisation ----------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("step", [2.0, 10.0, 20.0])
def test_quantisation_reconstruction_stays_within_half_a_step_and_beats_the_release_on_a_sine(step):
    t = np.arange(12000) * 0.01
    x = 30.0 * np.sin(2 * np.pi * t / 20.0)
    q = np.round(x / step) * step
    for relax in (True, False):
        rec = A.undo_quant(t, q, step, relax=relax)
        assert np.abs(rec - q).max() <= 0.5 * step + 1e-9
        assert np.abs(rec - x).max() <= step + 1e-9
    assert _rmse(A.undo_quant(t, q, step), x) < 0.8 * _rmse(q, x)
    # the crossing knots are exact: at a change of level the reconstruction is on the threshold
    chg = np.flatnonzero(np.diff(q) != 0)
    rec = A.undo_quant(t, q, step)
    assert np.abs(0.5 * (rec[chg] + rec[chg + 1]) - 0.5 * (q[chg] + q[chg + 1])).max() < 0.2


@pytest.mark.parametrize("step", [2.0, 5.0, 20.0])
def test_quantisation_band_holds_on_jumps_of_several_levels_and_across_message_gaps(step):
    """The publisher's admissible band, released level plus or minus half a step, on a stream that is not smooth:
    jumps of several levels between two events, message gaps and missing values. Without the clip the straight line
    between two crossing knots leaves the band wherever a level is skipped."""
    rng = np.random.default_rng(3)
    t = 20.0 + np.arange(20000) * 0.01
    x = 0.6 * np.cumsum(rng.normal(0.0, 1.0, len(t))) + 25.0 * np.sin(2 * np.pi * t / 30.0)
    x[5000:] += 3.7 * step                                                 # jumps of several levels
    x[9000:] -= 6.1 * step
    x[14000:14050] += 2.5 * step
    keep = ~(((t > 60.0) & (t < 64.5)) | ((t > 150.0) & (t < 150.8)))      # message gaps
    t, x = t[keep], x[keep]
    q = np.round(x / step) * step
    q[[40, 4000, 12000]] = np.nan
    fin = np.isfinite(q)
    assert np.abs(np.diff(q[fin])).max() >= 3 * step
    for relax in (True, False):
        rec = A.undo_quant(t, q, step, relax=relax)
        assert np.isfinite(rec).all()
        assert np.abs(rec - q)[fin].max() <= 0.5 * step + 1e-9
    ev = EventStream(t, {"speed": np.abs(q), "steer_angle": q})
    info = A.infer_release(ev)
    assert info["steer_angle"].step == pytest.approx(step) and not info["steer_angle"].three_level and info["speed"].step == pytest.approx(step)
    out = A.reconstruct_stream(ev)
    assert np.abs(out.cols["steer_angle"] - q)[fin].max() <= 0.5 * step + 1e-9
    assert np.abs(out.cols["speed"] - np.abs(q))[fin].max() <= 0.5 * step + 1e-9 and out.cols["speed"][fin].min() >= 0.0


def test_the_band_does_not_hold_on_a_three_level_stream():
    """Documented exception: a stream that shows -c, 0 and +c only is rebuilt from the direction table, because it can
    be a direction-only release, where the angle has no upper bound. If it came from a quantiser of step c that stayed
    inside its first step, the rebuilt magnitude can lie outside that quantiser's band (c plus or minus c / 2). The
    direction-only release has likelihood 1 for every stream, so its posterior weight is never below one half."""
    t = np.arange(6000) * 0.01
    x = 12.0 * np.sin(2 * np.pi * t / 20.0 + 1.2 * np.sin(2 * np.pi * t / 13.7))     # inside the first step of a 10 degree quantiser
    q = np.round(x / 10.0) * 10.0
    ev = EventStream(t, {"speed": np.full(len(t), 4.0), "steer_angle": q})
    info = A.infer_release(ev)["steer_angle"]
    assert info.three_level and info.step == 10.0 and info.period == 0.0
    tab = _table()
    out = A.reconstruct_stream(ev, table=tab).cols["steer_angle"]
    assert np.array_equal(np.sign(out), np.sign(q))                        # the direction is kept
    assert np.abs(out[q != 0]).min() > 1.5 * 10.0                          # every non-zero sample is outside the band of that quantiser
    mean, first = tab["mean"][5.0][1], tab["first_mean"][5.0][1]           # dead band 5 degrees, speed bin 2.5 to 5 m/s
    assert 0.5 * (mean + first) < np.abs(out[q != 0]).min() <= mean        # weight of the direction-only release above one half
    sure = dict(tab, first_share={d: np.ones(len(tab["edges"])) for d in tab["first_share"]})
    even = A.undo_sign(t, q, ev.cols["speed"], sure)                       # every visit fully compatible with the quantiser: equal weights
    assert np.allclose(np.abs(even[q != 0]), 0.5 * (mean + first))


def test_quantised_speed_stays_non_negative_and_a_long_stop_is_a_stop():
    t = np.arange(12000) * 0.01
    v = np.clip(15.0 * np.sin(2 * np.pi * (t - 10.0) / 80.0), 0.0, None)   # drive, stop for 40 s, drive
    q = np.round(v / 5.0) * 5.0
    rec = A.undo_quant(t, q, 5.0, lo=0.0)
    assert rec.min() >= 0.0
    stop = (t > 60.0) & (t < 80.0)
    assert np.abs(rec[stop]).max() < 1e-9 and _rmse(rec, v) < _rmse(q, v)
    out = A.reconstruct_stream(EventStream(t, {"speed": q}))
    assert np.array_equal(out.cols["speed"], rec)


def test_constant_or_single_level_streams_are_left_alone():
    t = np.arange(500) * 0.01
    assert np.array_equal(A.undo_quant(t, np.full(500, 10.0), 10.0), np.full(500, 10.0))
    assert np.array_equal(A.undo_hold(t, np.full(500, 3.0), 1.0), np.full(500, 3.0))
    ev = EventStream(t, {"speed": np.full(500, 10.0), "steer_angle": np.zeros(500)})
    out = A.reconstruct_stream(ev)
    assert np.array_equal(out.cols["speed"], ev.cols["speed"]) and np.array_equal(out.cols["steer_angle"], ev.cols["steer_angle"])


# ---- offset noise ----------------------------------------------------------------------------------------------------
def test_smooth_bins_keeps_the_shape_inside_bins_and_averages_the_bin_means():
    ev = _stream(n=12000)
    p = _release(ev, "steer_noise=20").cols["steer_angle"]
    rec = A.smooth_bins(ev.t_s, p, 1.0, width=5)
    bins = np.floor(ev.t_s).astype(int)
    same = bins[1:] == bins[:-1]
    assert np.allclose(np.diff(rec)[same], np.diff(p)[same], atol=1e-9)
    means = lambda y: np.array([y[bins == b].mean() for b in np.unique(bins)])  # noqa: E731
    assert np.allclose(means(rec)[2:-2], np.convolve(means(p), np.ones(5) / 5, mode="valid"), atol=1e-9)
    assert np.array_equal(A.smooth_bins(ev.t_s, p, 1.0, width=1), p)
    assert A.smooth_width(ev.t_s, p, 1.0, 20.0) > 1                       # large offsets: averaging pays
    clean = ev.cols["steer_angle"]
    assert A.smooth_width(ev.t_s, clean, 1.0, 0.5) == 1                    # small offsets on a moving signal: it does not


def test_jump_removal_recovers_the_signal_under_offset_noise():
    ev = _stream()
    x = ev.cols["steer_angle"]
    for s in (5.0, 20.0):
        p = _release(ev, f"steer_noise={s:g}")
        assert _rmse(p.cols["steer_angle"], x) > 0.8 * s
        rec = A.destep_bins(ev.t_s, p.cols["steer_angle"], 1.0, spread=s)
        assert _rmse(rec, x) < 0.25 * s
        out1 = A.reconstruct_stream(p)                                     # recon mode 1: moving average
        out2 = A.reconstruct_stream(p, noise="destep")                     # recon mode 2: jump removal
        assert _rmse(out2.cols["steer_angle"], x) < _rmse(out1.cols["steer_angle"], x) <= _rmse(p.cols["steer_angle"], x) + 1e-9
        assert np.array_equal(out2.cols["speed"], ev.cols["speed"])
    assert np.array_equal(A.destep_bins(ev.t_s, x, 1.0, spread=1e-3), x)   # nothing to gain: returned unchanged


# ---- direction only --------------------------------------------------------------------------------------------------
def test_direction_table_from_synthetic_training_streams():
    t = np.arange(0, 100.0, 0.01)
    slow = ("driver_a", t, np.full(len(t), 4.0), np.where(t < 50, 90.0, 0.0))        # half the time at 90 degrees, 4 m/s
    fast = ("driver_b", t, np.full(len(t), 22.0), np.where(t < 25, -12.0, 3.0))      # a quarter at -12 degrees, 22 m/s
    rows = {(r["dead_band_deg"], r["speed_lo_mps"]): r for r in A.build_sign_table([slow, fast])}
    r = rows[(10.0, 2.5)]
    assert r["mean_abs_deg"] == pytest.approx(90.0) and r["share_outside"] == pytest.approx(0.5, abs=0.01) and r["share_first_step"] == 0.0
    r = rows[(10.0, 20.0)]
    assert r["mean_abs_deg"] == pytest.approx(12.0) and r["share_outside"] == pytest.approx(0.25, abs=0.01)
    assert r["share_first_step"] == 1.0 and r["mean_abs_first_step_deg"] == pytest.approx(12.0)
    assert rows[(2.5, 20.0)]["share_outside"] == pytest.approx(1.0) and rows[(45.0, 20.0)]["n_outside"] == 0
    assert math.isnan(rows[(45.0, 20.0)]["mean_abs_deg"]) and r["n_drives"] == 2 and r["n_drivers"] == 2
    assert all(set(x) >= {"dead_band_deg", "speed_lo_mps", "speed_hi_mps", "n_samples", "mean_abs_deg"} for x in rows.values())


def test_direction_table_reads_training_drives_of_the_main_set_only(tmp_path, monkeypatch):
    """`train_streams` on a tiny manifest: one drive per fold and set, written as native event tables with a value
    that names the drive. Only the training drive of the main set with valid steering and a table comes back."""
    import pandas as pd
    import pyarrow as pa
    import pyarrow.parquet as pq
    rows = [("main", "driver_a", "drive_1", "train", True), ("main", "driver_a", "drive_2", "val", True),
            ("main", "driver_b", "drive_1", "test", True), ("main", "driver_c", "drive_1", "few_shot_heldout", True),
            ("other", "driver_d", "drive_1", "supplement", True), ("other", "driver_d", "drive_2", "train", True),
            ("main", "driver_e", "drive_1", "train", False),               # steering not valid on this drive
            ("main", "driver_f", "drive_1", "train", True)]                # no native event table
    man, native = tmp_path / "manifests", tmp_path / "native"
    man.mkdir()
    pd.DataFrame([r[:4] for r in rows], columns=["set", "driver", "drive", "fold"]).to_csv(man / "split_drives.csv", index=False)
    pd.DataFrame([(r[1], r[2], r[4]) for r in rows], columns=["driver", "drive", "G3"]).to_csv(man / "availability_wide.csv", index=False)
    t = np.arange(300) * 0.01
    for k, r in enumerate(rows[:-1]):
        d = native / r[1] / r[2]
        d.mkdir(parents=True)
        pq.write_table(pa.table({"t_s": t[::-1].copy(), "vEgo": np.full(300, 3.0 + k), "steeringAngleDeg": np.full(300, 20.0 + k),
                                 "unused": np.zeros(300)}), d / "carstate.parquet")
    monkeypatch.setattr(A.paths, "MANIFESTS", str(man))
    monkeypatch.setattr(A.paths, "native_dir", lambda driver, drive: str(native / driver / drive))
    got = list(A.train_streams())
    assert [g[0] for g in got] == ["driver_a"]
    _, tt, v, st = got[0]
    assert np.all(np.diff(tt) > 0) and np.all(v == 3.0) and np.all(st == 20.0)       # drive_1 of driver_a (k = 0), sorted by time
    table = A.build_sign_table(A.train_streams())
    assert {(r["n_drives"], r["n_drivers"]) for r in table} == {(1, 1)}
    r = next(r for r in table if r["dead_band_deg"] == 10.0 and r["speed_lo_mps"] == 2.5)
    assert r["mean_abs_deg"] == pytest.approx(20.0) and r["share_outside"] == 1.0


def test_direction_only_stream_gets_the_training_magnitude_for_its_speed():
    t = np.arange(6000) * 0.01
    speed = np.where(t < 30.0, 4.0, 22.0)
    steer = np.zeros(len(t))
    steer[(t > 5) & (t < 12)] = 150.0                                      # a slow left turn
    steer[(t > 40) & (t < 50)] = -14.0                                     # a fast right bend
    steer[100] = np.nan
    p = _release(EventStream(t, {"speed": speed, "steer_angle": steer}), "steer_sign=10")
    tab = _table()
    info = A.infer_release(p)["steer_angle"]
    assert info.three_level and info.step == 20.0
    out = A.reconstruct_stream(p, table=tab).cols["steer_angle"]
    w = 1.0 / (1.0 + 0.1 * 0.1)                                            # two visits, first-step share 0.1 each
    left, right = (t > 5.5) & (t < 11.5), (t > 40.5) & (t < 49.5)
    assert np.allclose(out[left], w * tab["mean"][10.0][1] + (1 - w) * 15.0)             # speed bin 2.5 to 5 m/s
    assert np.allclose(out[right], -(w * tab["mean"][10.0][7] + (1 - w) * 15.0))         # speed bin 20 to 25 m/s
    assert np.all(out[(t > 13) & (t < 39)] == 0.0) and np.isnan(out[100])
    assert np.array_equal(A.reconstruct_stream(p, table=tab).cols["speed"], speed)
    assert A.sign_band(10.0, tab) == 10.0 and A.sign_band(12.0, tab) == 10.0 and A.sign_band(40.0, tab) == 45.0


# ---- wrapper and variants --------------------------------------------------------------------------------------------
def _same(a, b):
    return all((x is None and y is None) or np.array_equal(x, y) for x, y in zip(a, b))


def test_recon_off_with_default_parameters_is_the_fixed_beam_bit_for_bit():
    g = grid_graph()
    q = np.arange(1.0, 60.0, 1.0)
    for theta0 in (0.0, None):
        inp = _inputs(theta0)
        inp.map_graph = g
        ref = replay.run_offline(MapBeamSearch("steer"), inp, q)
        assert _same(replay.run_offline(A.AdaptedOffline(MapBeamSearch("steer"), None), inp, q), ref)
        assert _same(replay.run_offline(A.adapted_variants()[A.DEFAULT_VARIANT](), inp, q), ref)
        ref_none = replay.run_offline(MapBeamSearch("none"), inp, q)
        assert _same(replay.run_offline(A.adapted_variants()["adp_beam_none_r0"](), inp, q), ref_none)


def test_reconstruction_of_a_live_stream_is_the_identity():
    for ev in (_stream(), _stream(n=3000, dt=0.1)):
        for fn in (A.reconstruct_stream, A.reconstruct_stream_destep):
            out = fn(ev)
            assert out is not ev and out.nominal_dt == ev.nominal_dt and np.array_equal(out.t_s, ev.t_s)
            for name in ev.cols:
                assert out.cols[name].tobytes() == ev.cols[name].tobytes()
    only_speed = _stream().select(["speed"])                               # a speed-only signal group
    assert A.reconstruct_stream(only_speed).names() == ["speed"]
    held = A.reconstruct_stream(_release(only_speed, "speed_hz=1"))
    assert _rmse(held.cols["speed"], only_speed.cols["speed"]) < 0.3 * _rmse(_release(only_speed, "speed_hz=1").cols["speed"], only_speed.cols["speed"])


def test_wrapper_reconstructs_a_copy_and_delegates():
    g = grid_graph()
    inp = _inputs(0.0)
    inp.map_graph = g
    released = perturb_stream(inp.events, parse_spec("steer_hz=0.2"), episode_rng("e", "x"))
    inp.events = released
    seen = {}

    class Probe:
        name, needs = "probe", ("speed", "steer_angle")

        def reconstruct(self, inputs, t_query):
            seen["events"] = inputs.events
            seen["graph"] = inputs.map_graph
            return np.zeros((len(t_query), 2)), None, None, None

    # the steering of this stream takes two values (0 and one angle), which reads as a three-level release: the
    # magnitude comes from a direction table, here a synthetic one (the default table is a generated file)
    assert A.infer_release(released)["steer_angle"].three_level
    with pytest.raises(FileNotFoundError):
        A.reconstruct_stream(released)
    wrapped = A.AdaptedOffline(Probe(), lambda ev: A.reconstruct_stream(ev, table=_table()))
    assert wrapped.name == "probe_adapted" and wrapped.needs == ("speed", "steer_angle")
    wrapped.reconstruct(inp, np.arange(1.0, 5.0))
    assert inp.events is released                                          # the caller's inputs keep the released stream
    assert seen["graph"] is g and seen["events"] is not released
    assert not np.array_equal(seen["events"].cols["steer_angle"], released.cols["steer_angle"])
    assert np.array_equal(seen["events"].cols["speed"], released.cols["speed"]) and np.array_equal(seen["events"].t_s, released.t_s)
    A.AdaptedOffline(Probe(), None).reconstruct(inp, np.arange(1.0, 5.0))
    assert seen["events"] is released


def test_reconstruction_brings_the_decoder_inputs_closer():
    """What the beam reads is the distance and the dead-reckoned heading of map_beam.integrate_can, and it re-anchors
    the heading to the road as it goes, so the check is on their change over 10 s: closer to the original after the
    reconstruction under holds, and under offset noise with the jump removal."""
    from cantraj.baselines.map_beam import integrate_can
    from cantraj.inputs import StaticParams
    ev, st = _stream(), StaticParams(wheelbase_m=2.7, steer_ratio=15.0)
    q = np.arange(ev.t_s[0] + 1.0, ev.t_s[-1], 1.0)
    d10 = lambda a: a[10:] - a[:-10]  # noqa: E731
    s_true, psi_true = integrate_can(ev, st, "steer", ev.t_s[0], q)
    for spec, fn in (("steer_hz=1", A.reconstruct_stream), ("steer_hz=0.2", A.reconstruct_stream), ("steer_hz=0.1", A.reconstruct_stream),
                     ("speed_hz=0.2", A.reconstruct_stream), ("speed_hz=0.1", A.reconstruct_stream), ("steer_noise=20", A.reconstruct_stream_destep)):
        released = _release(ev, spec)
        s_rel, psi_rel = integrate_can(released, st, "steer", ev.t_s[0], q)
        s_rec, psi_rec = integrate_can(fn(released), st, "steer", ev.t_s[0], q)
        assert _rmse(d10(psi_rec), d10(psi_true)) < 0.7 * _rmse(d10(psi_rel), d10(psi_true)), spec
        if spec.startswith("speed"):
            assert _rmse(d10(s_rec), d10(s_true)) < 0.7 * _rmse(d10(s_rel), d10(s_true)), spec


def test_variant_registry():
    assert [len(A.variant_params(f)) for f in ("steer", "steer_noise", "speed", "joint", "speed_only", None)] == [12, 18, 12, 20, 2, 28]
    v = A.adapted_variants()
    assert set(v) == set(A.variant_params()) and A.DEFAULT_VARIANT in v
    steer = A.variant_params("steer")
    assert {(p["recon"], p["sigma_heading_deg"], p["sigma_turn_deg"], p["anchor_gain"]) for p in steer.values()} == {
        (r, h, tn, g) for r in (0, 1) for h, tn in ((15.0, 20.0), (30.0, 40.0), (45.0, 60.0)) for g in (0.3, 0.6)}
    assert {(p["sigma_len_frac"], p["sigma_len_min_m"]) for p in steer.values()} == {(0.02, 10.0)}
    speed = A.variant_params("speed")
    assert {(p["recon"], p["sigma_heading_deg"], p["sigma_turn_deg"], p["sigma_len_frac"], p["sigma_len_min_m"]) for p in speed.values()} == {
        (r, h, tn, lf, lm) for r in (0, 1) for h, tn in ((15.0, 20.0), (30.0, 40.0)) for lf, lm in ((0.02, 10.0), (0.05, 25.0), (0.10, 50.0))}
    assert {p["anchor_gain"] for p in speed.values()} == {0.3}
    assert set(A.variant_params("joint")) == set(steer) | set(speed)
    assert set(A.variant_params("steer_noise")) - set(steer) == {n for n in v if "_r2_" in n} and len({n for n in v if "_r2_" in n}) == 6
    b = v["adp_beam_r1_h45_g06_l02"]()
    assert b.recon is A.reconstruct_stream and b.base.source == "steer" and b.base.anchor_gain == 0.6
    assert b.base.sig_h == pytest.approx(math.radians(45)) and b.base.sig_t == pytest.approx(math.radians(60))
    b = v["adp_beam_r0_h30_g03_l10"]()
    assert b.recon is None and b.base.sig_len_frac == 0.10 and b.base.sig_len_min == 50.0 and b.base.sig_h == pytest.approx(math.radians(30))
    assert v["adp_beam_r2_h15_g03_l02"]().recon is A.reconstruct_stream_destep
    assert v["adp_beam_none_r1"]().base.source == "none" and v["adp_beam_none_r0"]().recon is None
    assert v["adp_beam_none_r1"]().recon is A.reconstruct_stream and A.variant_params()["adp_beam_none_r1"]["recon"] == 1
    for name, p in A.variant_params().items():                             # the name says what the variant does
        assert A.RECON[p["recon"]] is v[name]().recon and (f"_r{p['recon']}" in name)
    d = v[A.DEFAULT_VARIANT]().base
    ref = MapBeamSearch("steer")
    assert (d.sig_h, d.sig_t, d.anchor_gain, d.sig_len_frac, d.sig_len_min, d.B, d.K) == (ref.sig_h, ref.sig_t, ref.anchor_gain, ref.sig_len_frac, ref.sig_len_min, ref.B, ref.K)
    assert A.variants_for_level("sq45") == {"G3": list(steer)}
    assert A.variants_for_level("sn20") == {"G3": list(A.variant_params("steer_noise"))}
    assert A.variants_for_level("pq10") == {"G3": list(speed), "G1": list(A.SPEED_ONLY_VARIANTS)}
    assert A.variants_for_level("j1") == {"G3": list(A.variant_params("joint")), "G1": list(A.SPEED_ONLY_VARIANTS)}
    assert A.level_family("sn50") == "steer_noise" and A.level_family("s002hz") == "steer"
    with pytest.raises(ValueError):
        A.variant_params("brake")


def test_no_attacker_of_the_experiment_reads_a_column_outside_the_release():
    """A release is the event times, speed and steering-wheel angle (perturb.RELEASED_SIGNALS). Signal group G3 also
    carries the steering-wheel rate, which the probe does not degrade: no attacker may read it, and the beam gives
    the same output bit for bit whether the stream carries it or not."""
    from cantraj.baselines.map_pf import MapParticleFilter
    from cantraj.registry import group_signals
    assert RELEASED_SIGNALS == ("speed", "steer_angle")
    assert set(group_signals("G3")) - set(RELEASED_SIGNALS) == {"steer_rate"} and set(group_signals("G1")) <= set(RELEASED_SIGNALS)
    for name, factory in A.adapted_variants().items():
        assert set(factory().needs) <= set(RELEASED_SIGNALS), name
    for fixed in (MapParticleFilter("steer"), MapBeamSearch("steer"), MapBeamSearch("none")):
        assert set(fixed.needs) <= set(RELEASED_SIGNALS), fixed.name
    g = grid_graph()
    q = np.arange(1.0, 60.0, 1.0)

    def run(method, with_rate, spec):
        inp = _inputs(0.0)
        inp.map_graph = g
        if with_rate:                                                      # what the runner hands a G3 method today
            ev = inp.events
            inp.events = EventStream(ev.t_s, {**ev.cols, "steer_rate": np.gradient(ev.cols["steer_angle"], ev.t_s)}, ev.nominal_dt)
        inp.events = perturb_stream(inp.events, parse_spec(spec), episode_rng("e", spec), drive_key="d/d", release_only=not with_rate)
        assert ("steer_rate" in inp.events.cols) == with_rate
        return replay.run_offline(method, inp, q)

    adapted = lambda: A.AdaptedOffline(MapBeamSearch("steer"), lambda ev: A.reconstruct_stream(ev, table=_table()))  # noqa: E731
    for spec in ("steer_hz=0.2", "steer_quant=20"):
        for make in (lambda: MapBeamSearch("steer"), lambda: A.adapted_variants()[A.DEFAULT_VARIANT](), adapted):
            assert _same(run(make(), True, spec), run(make(), False, spec)), spec
