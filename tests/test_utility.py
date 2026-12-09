"""Utility proxies of the degradation experiment (scripts/kdd_utility.py) on synthetic streams: harsh events, speed
shares, turns, steering reversals, trip distance, retention 1 for identical streams, pooled statistics."""
import math
import pathlib
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "scripts"))
import kdd_utility as U  # noqa: E402

from cantraj.baselines import adapted as A  # noqa: E402
from cantraj.baselines.map_beam import integrate_can  # noqa: E402
from cantraj.events import EventStream  # noqa: E402
from cantraj.inputs import StaticParams  # noqa: E402

L, SR = 2.7, 15.0


@pytest.fixture(autouse=True)
def _no_generated_table(monkeypatch, tmp_path):
    """Synthetic streams only: the generated direction table (reports/kdd/steer_sign_table.csv) is out of reach."""
    monkeypatch.setattr(A, "SIGN_TABLE_FILE", str(tmp_path / "absent" / "steer_sign_table.csv"))
    A.load_sign_table.cache_clear()
    yield
    A.load_sign_table.cache_clear()


def _speed_profile(t):
    """20 m/s; brake at -4 m/s2 from 30 to 32 s; mild brake at -1.5 m/s2 from 60 to 62 s; accelerate at +3 m/s2 from
    90 to 92 s."""
    a = np.where((t >= 30) & (t < 32), -4.0, 0.0) + np.where((t >= 60) & (t < 62), -1.5, 0.0) + np.where((t >= 90) & (t < 92), 3.0, 0.0)
    return 20.0 + np.cumsum(a) * (t[1] - t[0])


def _steer_for_turn(t, v, start, deg, dur=3.0):
    """Steering-wheel angle that turns the heading by `deg` (left positive) in `dur` seconds at speed v."""
    omega = math.radians(deg) / dur
    return np.where((t >= start) & (t < start + dur), math.degrees(math.atan(omega * L / v)) * SR, 0.0)


def _grid(t, v):
    tg, idx, fresh = U.grid_index(t)
    return tg, U.ffill(v)[idx], fresh


def test_synthetic_braking_and_acceleration_events():
    t = np.arange(0, 120.0, 0.01)
    tg, vg, valid = _grid(t, _speed_profile(t))
    brake3 = U.harsh_events(tg, vg, valid, -1, 3.0)
    brake2 = U.harsh_events(tg, vg, valid, -1, 2.0)
    accel = U.harsh_events(tg, vg, valid, +1, 2.5)
    assert len(brake3) == 1 and brake3[0] == pytest.approx(31.0, abs=0.11)        # the hard brake only
    assert len(brake2) == 1 and brake2[0] == pytest.approx(31.0, abs=0.11)        # -1.5 m/s2 is not harsh
    assert len(accel) == 1 and accel[0] == pytest.approx(91.0, abs=0.11)
    a = U.acceleration(vg, valid)
    assert np.nanmin(a) == pytest.approx(-4.0, abs=0.05) and np.nanmax(a) == pytest.approx(3.0, abs=0.05)
    assert np.isnan(a[:5]).all() and np.isnan(a[-5:]).all()
    # a 0.2 s spike of -6 m/s2 moves the 1 s difference by 1.2 m/s2 only: no event
    spike = 20.0 + np.cumsum(np.where((t >= 10) & (t < 10.2), -6.0, 0.0)) * 0.01
    assert len(U.harsh_events(*_grid(t, spike), -1, 3.0)) == 0
    # samples in a message gap are not used
    keep = (t < 30.2) | (t > 31.8)
    tg2, vg2, valid2 = _grid(t[keep], _speed_profile(t)[keep])
    assert (~valid2).sum() >= 10 and len(U.harsh_events(tg2, vg2, valid2, -1, 3.0)) == 0


def test_a_harsh_event_needs_a_run_of_three_tenths_of_a_second():
    """On the 10 Hz grid the 1 s difference of a speed change spread evenly over n grid steps has its full size at
    11 - n samples: two samples (0.2 s) at or beyond the threshold are not an event, three samples (0.3 s) are."""
    hz = 10.0
    tg, valid = np.arange(600) / hz, np.ones(600, dtype=bool)

    def speed(change, n):
        v = np.full(600, 20.0)
        v[300:300 + n + 1] = 20.0 + change * np.arange(n + 1) / n
        v[300 + n + 1:] = 20.0 + change
        return v

    for n, run_len, n_events in ((10, 1, 0), (9, 2, 0), (8, 3, 1), (5, 6, 1)):
        brake, accel = speed(-3.2, n), speed(+2.6, n)
        with np.errstate(invalid="ignore"):
            assert int((U.acceleration(brake, valid, hz) <= -3.0).sum()) == run_len
            assert int((U.acceleration(accel, valid, hz) >= 2.5).sum()) == run_len
        assert len(U.harsh_events(tg, brake, valid, -1, 3.0, hz)) == n_events, n
        assert len(U.harsh_events(tg, accel, valid, +1, 2.5, hz)) == n_events, n
        assert len(U.harsh_events(tg, brake, valid, +1, 2.5, hz)) == 0
    assert U.harsh_events(tg, speed(-3.2, 8), valid, -1, 3.0, hz)[0] == pytest.approx(30.4, abs=1e-9)   # middle of the run
    assert int(round(U.HARSH_MIN_RUN_S * hz)) == 3


def test_event_matching_and_f1():
    assert U.match_events(np.array([10.0, 20.0, 30.0]), np.array([11.0, 26.0, 29.5, 80.0]), 3.0) == 2
    assert U.match_events(np.array([10.0]), np.array([9.0, 11.0]), 3.0) == 1                  # one to one
    assert U.match_events(np.array([]), np.array([1.0]), 3.0) == 0
    assert U.f1(2, 3, 4) == pytest.approx(4 / 7) and U.f1(0, 0, 0) == 1.0 and U.f1(0, 2, 0) == 0.0
    assert U.retention(90.0, 100.0) == pytest.approx(0.9) and U.retention(300.0, 100.0) == 0.0 and U.retention(5.0, 5.0) == 1.0
    assert U.runs(np.array([0, 1, 1, 0, 1, 1, 1, 0, 1], bool), 2).tolist() == [[1, 2], [4, 6]]


def test_time_above_speed_shares():
    t = np.arange(0, 100.0, 0.01)
    v = np.where(t < 40, 10.0, np.where(t < 70, 20.0, 30.0))
    m = U.measure(EventStream(t, {"speed": v}), U.grid_index(t), None)
    assert m["above"][13.9] == pytest.approx(0.6, abs=0.002) and m["above"][25.0] == pytest.approx(0.3, abs=0.002) and m["above"][31.3] == 0.0
    assert m["dist"] == pytest.approx(40 * 10 + 30 * 20 + 30 * 30, rel=1e-3)
    assert "srr" not in m and "turns" not in m


def test_heading_and_distance_follow_the_beam_integration():
    rng = np.random.default_rng(2)
    t = np.sort(np.r_[np.arange(0, 60.0, 0.01), 61.5 + np.arange(0, 20.0, 0.01)])              # with a 1.5 s gap
    v = 12 + 3 * np.sin(t / 7.0)
    st = 30 * np.sin(t / 4.0)
    v[rng.integers(0, len(t), 50)] = np.nan
    st[rng.integers(0, len(t), 50)] = np.nan
    ev = EventStream(t, {"speed": v, "steer_angle": st})
    s_ref, psi_ref = integrate_can(ev, StaticParams(wheelbase_m=L, steer_ratio=SR), "steer", t[0], t)
    s, psi = U.can_distance_heading(t, v, st, L, SR, ev.nominal_dt)
    assert np.allclose(s, s_ref, rtol=0, atol=1e-6) and np.allclose(psi, psi_ref, rtol=0, atol=1e-9)
    assert abs(psi[-1]) > 0.1 and s[-1] > 500


def test_one_turn_is_one_turn():
    t = np.arange(0, 120.0, 0.01)
    v = np.full(len(t), 10.0)
    steer = _steer_for_turn(t, 10.0, 20.0, -90.0) + _steer_for_turn(t, 10.0, 50.0, 30.0) + _steer_for_turn(t, 10.0, 80.0, 90.0)
    ev = EventStream(t, {"speed": v, "steer_angle": steer})
    m = U.measure(ev, U.grid_index(t), (L, SR))
    times, dirs = m["turns"]
    assert len(times) == 2                                                    # the 30 degree bend is not a turn
    assert times[0] == pytest.approx(21.5, abs=1.0) and dirs[0] == -1.0       # right
    assert times[1] == pytest.approx(81.5, abs=1.0) and dirs[1] == 1.0        # left
    only_right = U.measure(EventStream(t, {"speed": v, "steer_angle": _steer_for_turn(t, 10.0, 20.0, -90.0)}), U.grid_index(t), (L, SR))
    assert len(only_right["turns"][0]) == 1
    assert U.match_turns(m["turns"], only_right["turns"]) == 1
    mirrored = (only_right["turns"][0], -only_right["turns"][1])              # same time, other direction: no match
    assert U.match_turns(m["turns"], mirrored) == 0
    c = U.compare(m, only_right)
    assert c["turn_f1"] == (2.0, 3.0) and c["turn_count"] == (0.5, 1.0)
    assert U.measure(ev, U.grid_index(t), None)["turns"] is None              # no vehicle parameters: not computed


def test_the_turn_window_is_ten_seconds():
    t = np.arange(0, 120.0, 0.01)
    v = np.full(len(t), 10.0)

    def turns(steer):
        return U.measure(EventStream(t, {"speed": v, "steer_angle": steer}), U.grid_index(t), (L, SR))["turns"]

    # two left turns of 60 degrees whose starts are 15 s apart: two turns (a longer window would merge them)
    times, dirs = turns(_steer_for_turn(t, 10.0, 20.0, 60.0) + _steer_for_turn(t, 10.0, 35.0, 60.0))
    assert len(times) == 2 and np.all(dirs == 1.0)
    assert times[0] == pytest.approx(21.5, abs=1.0) and times[1] == pytest.approx(36.5, abs=1.0)
    # two bends of 30 degrees inside 10 s add up to one turn of 60 degrees (a shorter window would see none)
    times, dirs = turns(_steer_for_turn(t, 10.0, 20.0, 30.0) + _steer_for_turn(t, 10.0, 26.0, 30.0))
    assert len(times) == 1 and dirs[0] == 1.0 and times[0] == pytest.approx(24.5, abs=1.0)
    # the same two bends 12 s apart never give 45 degrees within 10 s
    assert len(turns(_steer_for_turn(t, 10.0, 20.0, 30.0) + _steer_for_turn(t, 10.0, 32.0, 30.0))[0]) == 0


def test_known_reversal_count():
    hz = 10.0
    t = np.arange(0, 60.0 + 1e-9, 1.0 / hz)
    theta = 10.0 * np.sin(2 * np.pi * 0.2 * t)                # 12 cycles: 13 upward and 12 downward swings of 10 to 20 degrees
    assert len(U.reversals(theta)) == 25
    assert len(U.reversals(U.lowpass(theta, hz))) == 25
    assert len(U.reversals(1.0 * np.sin(2 * np.pi * 0.2 * t))) == 0           # swings of 2 degrees are below the 3 degree gap
    assert len(U.reversals(theta, gap=25.0)) == 0
    fast = theta + 5.0 * np.sin(2 * np.pi * 2.0 * t)                          # a 2 Hz ripple is removed by the 0.6 Hz filter
    assert len(U.reversals(fast)) > 100 and len(U.reversals(U.lowpass(fast, hz))) == 25
    assert np.abs(U.lowpass(theta, hz) - theta).max() < 0.6 and np.allclose(U.lowpass(np.full(200, 3.0), hz), 3.0)
    valid = np.ones(len(t), bool)
    rate, minutes = U.reversal_rate(theta, np.full(len(t), 10.0), valid, hz)
    assert minutes == pytest.approx(1.0, abs=0.01) and rate == pytest.approx(25.0, abs=0.3)
    rate_half, minutes_half = U.reversal_rate(theta, np.where(t < 30.0, 10.0, 2.0), valid, hz)   # second half below 5 m/s
    assert minutes_half == pytest.approx(0.5, abs=0.01) and rate_half == pytest.approx(25.0, abs=2.5)
    assert math.isnan(U.reversal_rate(theta, np.full(len(t), 1.0), valid, hz)[0])
    # the rate is counted on the low-pass filtered angle: the 2 Hz ripple adds no reversal
    rate_fast, _ = U.reversal_rate(fast, np.full(len(t), 10.0), valid, hz)
    assert rate_fast == pytest.approx(25.0, abs=0.3)
    assert float(np.ones(len(t), bool)[U.reversals(fast)].sum()) > 4 * rate_fast            # what the unfiltered angle would give


def _drive(n=60000):
    t = 5.0 + np.arange(n) * 0.01
    v = np.clip(_speed_profile(t - 5.0) + 3 * np.sin(2 * np.pi * t / 37.0), 0, None)
    steer = (_steer_for_turn(t, 20.0, 150.0, -90.0, 6.0) + _steer_for_turn(t, 20.0, 300.0, 90.0, 6.0) + 6.0 * np.sin(2 * np.pi * 0.2 * t)
             + 40.0 * np.sin(2 * np.pi * t / 53.0) * (np.sin(2 * np.pi * t / 211.0) > 0.5))
    return EventStream(t, {"speed": v, "steer_angle": np.round(steer / 0.1) * 0.1})


def test_identical_streams_give_retention_one():
    ev = _drive()
    gi = U.grid_index(ev.t_s)
    m = U.measure(ev, gi, (L, SR))
    assert len(m["turns"][0]) >= 2 and len(m["harsh"]["harsh_brake_3.0_f1"]) >= 1 and m["srr"] > 5
    c = U.compare(m, U.measure(ev, gi, (L, SR)))
    assert set(c) == set(U.POOLED) | set(U.MEAN)
    for proxy, (a, b) in c.items():
        assert a == b and (proxy in U.POOLED or a == 1.0), proxy
    rows = U.drive_components(ev, (L, SR), {"sq20": A.LEVELS["sq20"], "pq5": A.LEVELS["pq5"], "sn20": A.LEVELS["sn20"]}, "driver_x/drive_y")
    df = pd.DataFrame([("driver_x", "drive_y", "test") + r for r in rows], columns=["driver", "drive", "fold", "level", "variant", "proxy", "a", "b"])
    assert set(df.level) == {"clean", "sq20", "pq5", "sn20"}
    assert set(df[df.level == "sn20"].variant) == {"released", "reconstructed", "reconstructed_jump_removal"}
    assert set(df[df.level == "pq5"].variant) == {"released", "reconstructed"}
    clean = df[df.level == "clean"]
    assert (clean.a == clean.b).all()                                         # the check level: retention 1, both variants
    table = U.aggregate(df, {k: A.LEVELS[k] for k in ("sq20", "pq5", "sn20")}, n_boot=50)
    assert (table[table.level == "clean"].value == 1.0).all() and set(table.fold) == {"test"}
    get = lambda lv, px, var="released": float(table[(table.level == lv) & (table.proxy == px) & (table.variant == var)].value.iloc[0])  # noqa: E731
    assert get("sq20", "trip_distance") == 1.0 and get("sq20", "harsh_brake_3.0_f1") == 1.0      # steering levels leave speed alone
    assert get("pq5", "steer_reversal_rate") > 0.9 and get("pq5", "harsh_brake_3.0_f1") < 1.0
    assert get("sq20", "steer_reversal_rate") < 0.9 and get("sn20", "steer_reversal_rate") < 0.5
    assert get("sn20", "steer_reversal_rate", "reconstructed_jump_removal") > get("sn20", "steer_reversal_rate", "reconstructed") >= get("sn20", "steer_reversal_rate")
    prim = table[table.primary]
    assert set(prim[prim.family == "steer"].proxy) == {"steer_reversal_rate"} and set(prim[prim.family == "speed"].proxy) == {"harsh_brake_3.0_f1"}
    assert not table[table.level == "clean"].primary.any()
    assert list(table.columns) == ["level", "spec", "family", "operation", "proxy", "statistic", "variant", "fold", "value", "ci_lo", "ci_hi",
                                   "n_drives", "n_drivers", "primary"]


def test_pooled_statistics_and_undefined_proxies():
    num, den, drv = [2, 0, 4, 0], [4, 0, 4, 2], ["a", "a", "b", "c"]
    value, (lo, hi) = U.pooled_ci(num, den, drv, n_boot=200)
    assert value == pytest.approx(6 / 10) and 0.0 <= lo <= value <= hi <= 1.0
    assert U.pooled_ci([0, 0], [0, 0], ["a", "b"], n_boot=20) == (1.0, (1.0, 1.0))        # no event anywhere
    comp = pd.DataFrame(dict(driver=["a", "a", "b", "c"], drive=["1", "2", "1", "1"], fold=["test", "test", "few_shot_heldout", "test"], level="pq5",
                             variant="released", proxy="trip_distance", a=[1.0, 0.8, 0.6, float("nan")], b=[1.0, 1.0, 1.0, float("nan")]))
    t = U.aggregate(comp, {"pq5": A.LEVELS["pq5"]}, n_boot=50).set_index("fold")
    assert t.loc["test", "value"] == pytest.approx(0.9) and t.loc["test", "n_drives"] == 2 and t.loc["test", "n_drivers"] == 1
    assert t.loc["both", "value"] == pytest.approx(0.8) and t.loc["both", "n_drives"] == 3 and t.loc["both", "n_drivers"] == 2
    short = U.compare(dict(dist=50.0, harsh={k: np.zeros(0) for k in U.HARSH}, above={v: 0.0 for v in U.SPEED_LEVELS_MPS}),
                      dict(dist=10.0, harsh={k: np.zeros(0) for k in U.HARSH}, above={v: 0.0 for v in U.SPEED_LEVELS_MPS}))
    assert math.isnan(short["trip_distance"][0]) and math.isnan(short["turn_f1"][0]) and math.isnan(short["steer_reversal_rate"][0])
    assert short["harsh_brake_3.0_f1"] == (0.0, 0.0) and short["time_above_25"] == (1.0, 1.0)


def test_intervals_are_clustered_on_drivers_not_on_drives():
    """Two drivers with 20 drives each, the drives of a driver alike: resampling DRIVERS gives the two driver values as
    the interval (each pure resample has probability one quarter); resampling the 40 drives would give a narrow one."""
    rows = []
    for driver, (ret, num, den) in {"driver_a": (1.0, 4.0, 4.0), "driver_b": (0.5, 1.0, 4.0)}.items():
        for k in range(20):
            base = dict(driver=driver, drive=f"{driver}_drive_{k:02d}", fold="test", level="pq5", variant="released")
            rows.append(dict(base, proxy="trip_distance", a=ret, b=1.0))
            rows.append(dict(base, proxy="harsh_brake_3.0_f1", a=num, b=den))
    comp = pd.DataFrame(rows)
    t = U.aggregate(comp, {"pq5": A.LEVELS["pq5"]}, n_boot=400).set_index("proxy")
    mean, pooled = t.loc["trip_distance"], t.loc["harsh_brake_3.0_f1"]
    assert mean.statistic == "mean_retention" and pooled.statistic == "pooled_f1"
    assert mean.value == pytest.approx(0.75) and (mean.ci_lo, mean.ci_hi) == pytest.approx((0.5, 1.0))
    assert pooled.value == pytest.approx(0.625) and (pooled.ci_lo, pooled.ci_hi) == pytest.approx((0.25, 1.0))
    assert mean.n_drives == 40 and mean.n_drivers == 2 and pooled.n_drives == 40 and pooled.n_drivers == 2
    f1 = comp[comp.proxy == "harsh_brake_3.0_f1"]
    assert U.pooled_ci(f1.a, f1.b, f1.driver, n_boot=400)[1] == pytest.approx((0.25, 1.0))
    lo, hi = U.pooled_ci(f1.a, f1.b, f1.drive, n_boot=400)[1]                               # what drive clusters would give
    assert 0.25 < lo and hi < 1.0


def test_command_line_needs_an_explicit_flag_for_the_evaluation_folds(monkeypatch, tmp_path):
    out = str(tmp_path / "partial.csv")

    def run(*argv):
        return U.resolve_run(U.parse_args(list(argv)))

    def refused(*argv):
        with pytest.raises(SystemExit) as e:
            run(*argv)
        assert isinstance(e.value.code, str) and e.value.code                              # a message, not a silent stop
        return e.value.code

    assert "nothing to run" in refused()                                                    # a bare call starts nothing
    assert "--evaluation" in refused("--folds", "test", "--out", out)                       # an evaluation fold needs the flag
    refused("--folds", "val", "few_shot_heldout", "--out", out)
    refused("--evaluation", "--folds", "val")
    refused("--evaluation", "--with-reserve")                                               # all reserve levels: validation only
    assert "not reserve levels" in refused("--evaluation", "--promoted-reserve", "sq45")
    refused("--evaluation", "--levels", "sn50")                                             # a reserve level that was not promoted
    assert "own --out" in refused("--evaluation", "--max-drives", "5")                      # partial runs never write the registered output
    assert "own --out" in refused("--evaluation", "--levels", "sq20")
    assert "own --out" in refused("--folds", "val")
    refused("--evaluation", "--workers", "3")
    folds, levels, partial = run("--evaluation")
    assert folds == list(U.EVAL_FOLDS) and list(levels) == list(A.LEVELS) and len(levels) == 23 and not partial
    folds, levels, partial = run("--evaluation", "--promoted-reserve", "sn50", "--workers", "2")
    assert folds == list(U.EVAL_FOLDS) and list(levels) == list(A.LEVELS) + ["sn50"] and levels["sn50"] == A.RESERVE_LEVELS["sn50"] and not partial
    folds, levels, partial = run("--folds", "val", "--with-reserve", "--out", out)
    assert folds == ["val"] and set(levels) == set(A.LEVELS) | set(A.RESERVE_LEVELS) and partial
    folds, levels, partial = run("--folds", "val", "--levels", "sq20", "pq5", "--max-drives", "20", "--out", out)
    assert folds == ["val"] and list(levels) == ["sq20", "pq5"] and partial
    assert run("--evaluation", "--max-drives", "5", "--out", out)[2]                        # an explicit partial evaluation run is allowed
    assert U.parse_args([]).out == U.DEFAULT_OUT

    def no_drives(*a, **k):
        raise AssertionError("the drive list was read")

    monkeypatch.setattr(U, "drive_list", no_drives)
    with pytest.raises(SystemExit):
        U.main([])                                                                          # stops before any drive is listed
    with pytest.raises(SystemExit):
        U.main(["--folds", "test", "few_shot_heldout", "--out", out])
    with pytest.raises(AssertionError):
        U.main(["--folds", "val", "--max-drives", "2", "--out", out])                       # an allowed call goes on to the drive list


def test_thresholds_are_the_registered_ones():
    assert U.HARSH == {"harsh_brake_3.0_f1": (-1, 3.0), "harsh_brake_2.0_f1": (-1, 2.0), "harsh_accel_2.5_f1": (1, 2.5)}
    assert (U.HARSH_MIN_RUN_S, U.HARSH_MATCH_S, U.GRID_HZ, U.ACC_HALF_S) == (0.3, 3.0, 10.0, 0.5)
    assert U.SPEED_LEVELS_MPS == (13.9, 25.0, 31.3) and (U.TURN_DEG, 2 * U.TURN_HALF_WINDOW_S, U.TURN_MATCH_S) == (45.0, 10.0, 5.0)
    assert (U.SRR_CUTOFF_HZ, U.SRR_GAP_DEG, U.SRR_MIN_SPEED_MPS) == (0.6, 3.0, 5.0)
    assert U.PRIMARY == {"steer": "steer_reversal_rate", "speed": "harsh_brake_3.0_f1"} and U.EVAL_FOLDS == ("test", "few_shot_heldout")
