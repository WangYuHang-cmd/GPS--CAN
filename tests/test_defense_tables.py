"""Selection, checks and tables of the adapted-attacker experiment (scripts/kdd_defense_tables.py, KDD E2) on synthetic
runs: the selection key of pre-registration section 5 and its tie rules, the break criterion of section 3, the reserve
rule of section 2, the restriction to the listed windows, intervals from resamples of drivers, completeness (a window
never attempted is not a failure), the frozen file (never from incomplete rows, from another run or another list, never
overwritten), the output directory of flagged tables, the lists of passes of the two chains, the comparison with the
published sweep (always made; a pass that is not finished is not a difference, unless the predictions it has written
differ), and the join with the utility table.
Every run below is made of invented windows and invented scores in a temporary directory."""
import json
import os
import pathlib
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "scripts"))
import kdd_defense_tables as D  # noqa: E402

from cantraj import paths, stats  # noqa: E402
from cantraj.baselines import adapted as A  # noqa: E402

N_BOOT = 40
DEFAULT = (0.0, 0.2, 300.0)             # route recovered, path recall at 50 m, ADE of a window with output


class Bench:
    """A synthetic bench directory: manifests, prediction parts (parquet, timing, meta) and score tables."""

    def __init__(self, root, monkeypatch, folds=("val",), n_drivers=4, per_driver=3, unlisted_per_drive=0):
        """unlisted_per_drive: further eligible windows of every drive that the tuning list does not hold."""
        self.root = pathlib.Path(root)
        for name in ("PREDS", "SCORES", "MANIFESTS"):
            monkeypatch.setattr(paths, name, str(self.root / name.lower()))
            (self.root / name.lower()).mkdir(parents=True)
        rows = [dict(episode_id=f"person_{f}_{d}/trip_{j}/w05/{k}", driver=f"person_{f}_{d}", drive=f"trip_{j}", fold=f, win="w05", eligible_main=True)
                for f in folds for d in range(n_drivers) for j in range(per_driver) for k in range(1 + unlisted_per_drive)]
        self.man = pd.DataFrame(rows)
        listed = self.man.episode_id.str.endswith("/w05/0")                # one window per drive, as the registered list
        self.man.to_parquet(self.root / "manifests" / "episode_manifest_v1.parquet", index=False)
        self.man[["episode_id"]].assign(map_ok=True).to_parquet(self.root / "manifests" / "episode_map_v11.parquet", index=False)
        self.man[["driver", "drive"]].drop_duplicates().assign(G1=True, G3=True, gas="valid").to_parquet(self.root / "manifests" / "availability_wide.parquet", index=False)
        self.ids = list(self.man.episode_id[listed])                       # the windows of the tuning list (every window unless unlisted_per_drive > 0)
        self.unlisted = list(self.man.episode_id[~listed])
        self.tune = str(self.root / "manifests" / "kdd_val_tune.csv")
        self.man[listed].assign(k=0, t0_s=0.0)[["episode_id", "driver", "drive", "fold", "k", "t0_s"]].to_csv(self.tune, index=False)
        monkeypatch.setattr(D, "REGISTERED_TUNE_SHA12", D.sha256_file(self.tune)[:12])
        self.sign = self.root / "steer_sign_table.csv"
        self.sign.write_text("speed_bin,dead_band,magnitude\n0,1,2\n")
        monkeypatch.setattr(A, "SIGN_TABLE_FILE", str(self.sign))
        self.scores = {}

    def add(self, run, proto, st, values, spec, attempted=None, partial=False, release=True, scored=True, shift=0.0):
        """One stem. values: {episode_id: (route recovered, path recall, ADE)} for the windows with a prediction;
        attempted: the windows the runner recorded (default: every window)."""
        d = self.root / "preds" / run / proto
        d.mkdir(parents=True, exist_ok=True)
        attempted = self.ids if attempted is None else attempted
        pred = pd.DataFrame([dict(episode_id=e, t=float(t), pred_x_m=10.0 * t + shift, pred_y_m=-1.0 * t, candidate_id=np.int16(c), prob=np.float32(0.5),
                                  pred_theta_rad=np.nan if t == 0 else 0.1 * t) for e in values for c in (0, 1) for t in (0, 1, 2)])
        if len(pred):
            pred.to_parquet(d / f"{st}.part0.parquet", index=False)
        pd.DataFrame([dict(protocol="_load", baseline="_drive", key=e.rsplit("/", 2)[0], secs=0.1, ok=1) for e in attempted]
                     + [dict(protocol=proto, baseline=st, key=e, secs=0.5, ok=int(e in values)) for e in attempted],
                     columns=["protocol", "baseline", "key", "secs", "ok"]).to_csv(d / f"{st}.part0.timing.csv", index=False)
        meta = dict(partial=partial, perturb=spec or None, sign_table_sha="abc123" if st.startswith("adp_beam_") else None)
        if release:
            meta["release_only"] = True
        (d / f"{st}.part0.meta.json").write_text(json.dumps(meta))
        if scored:
            self.scores.setdefault(run, []).extend(dict(episode_id=e, protocol=proto, method=st, route_ok=bool(v[0]), path_recall50=v[1], ade=v[2])
                                                   for e, v in values.items())

    def write_scores(self, run):
        d = self.root / "scores" / run
        d.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(self.scores.get(run, []), columns=["episode_id", "protocol", "method", "route_ok", "path_recall50", "ade"]).to_parquet(d / "episodes_all.parquet", index=False)

    def uniform(self, n_route, recall=DEFAULT[1], ade=DEFAULT[2], ids=None):
        """The first n_route windows recovered, the same recall and ADE on every window."""
        ids = self.ids if ids is None else ids
        return {e: (i < n_route, recall, ade) for i, e in enumerate(ids)}

    def fill_val(self, run=D.VAL_RUN, levels=None, default=3, overrides=None):
        """Every stem of the validation chain for the clean level and the given levels (default: the whole grid).
        default: number of windows recovered by a stem without an entry in overrides ({stem: values or kwargs})."""
        overrides = overrides or {}
        for phase, tag, group, proto, spec, baselines in D.val_passes():
            if tag != D.CLEAN and levels is not None and tag not in levels:
                continue
            for b in baselines:
                st = D.stem(b, tag, group)
                o = overrides.get(st, {})
                kw = o if "values" in o else dict(values=o or self.uniform(default))
                self.add(run, proto, st, spec=spec, **kw)
        self.write_scores(run)

    def val(self, *extra, out=None):
        out = str(out or self.root / "tables")
        D.main(["--val", "--tune-list", self.tune, "--out", out, "--frozen", str(self.root / "defense_frozen.json"), "--n-boot", str(N_BOOT), *extra])
        return pd.read_csv(os.path.join(out, "defense_val_selection.csv"))


@pytest.fixture
def bench(tmp_path, monkeypatch):
    return Bench(tmp_path / "bench", monkeypatch)


# ---- grid and passes ------------------------------------------------------------------------------------------------
def test_validation_passes_cover_the_grid_in_the_registered_order():
    passes = D.val_passes()
    assert len(passes) == 64
    phases = [p[0] for p in passes]
    assert list(dict.fromkeys(phases)) == ["clean", "new", "reserve", "existing"]
    assert [(p[1], p[2], p[3], p[5]) for p in passes[:3]] == [
        ("clean", "G3", "F-M-Hp", ["adp_beam_r0_h15_g03_l02"]), ("clean", "G1", "F-M-Hp", ["adp_beam_none_r0", "adp_beam_none_r1"]),
        ("clean", "G3", "O-M-Hp", ["map_pf_steer"])]
    tags = list(dict.fromkeys(p[1] for p in passes if p[0] != "clean"))
    assert tags == list(A.NEW_LEVELS) + list(A.RESERVE_LEVELS) + list(A.EXISTING_LEVELS) and len(tags) == 26
    stems = [(p[3], D.stem(b, p[1], p[2])) for p in passes for b in p[5]]
    assert len(stems) == len(set(stems)) == 392
    for tag in tags:
        mine = [p for p in passes if p[1] == tag]
        spec = {**A.LEVELS, **A.RESERVE_LEVELS}[tag][0]
        assert all(p[4] == spec for p in mine)
        want = A.variants_for_level(tag)
        assert [(p[2], p[3]) for p in mine] == [("G3", "F-M-Hp"), ("G3", "O-M-Hp")] + ([("G1", "F-M-Hp")] if "G1" in want else [])
        assert mine[0][5] == want["G3"] and mine[1][5] == ["map_pf_steer"]
        if "G1" in want:
            assert mine[2][5] == ["adp_beam_none_r0", "adp_beam_none_r1"]


def test_registered_constants():
    assert D.FIXED_BEAM == "adp_beam_r0_h15_g03_l02" and (D.SPEED_ONLY, D.SPEED_ONLY_ADAPTED) == ("adp_beam_none_r0", "adp_beam_none_r1")
    assert D.CANDIDATES == ("fixed_filter", "fixed_beam", "adapted_beam", "speed_only_beam", "adapted_speed_only_beam")
    assert D.PRIMARY_PROXY == {"steer": ("steer_reversal_rate",), "speed": ("harsh_brake_3.0_f1",), "joint": ("steer_reversal_rate", "harsh_brake_3.0_f1")}
    # a reserve level belongs to the strongest registered level of its operation
    def strength(tag):
        spec, family, op = {**A.LEVELS, **A.RESERVE_LEVELS}[tag]
        v = float(spec.split("=")[1])
        return (family, op), (-v if op == "hold" else v)
    for reserve, strongest in D.RESERVE_OF.items():
        key, s = strength(strongest)
        same = [strength(t)[1] for t in A.LEVELS if "," not in A.LEVELS[t][0] and strength(t)[0] == key]
        assert s == max(same) and strength(reserve)[0] == key and strength(reserve)[1] > s
    # the order of the variant table of section 4: the fixed beam first in every family; the speed family is not in the
    # order of variants_for_level
    for tag in list(A.LEVELS) + list(A.RESERVE_LEVELS):
        v = D.family_variants(tag)
        assert v[0] == D.FIXED_BEAM and sorted(v) == sorted(A.variants_for_level(tag)["G3"])
        assert [D.VARIANT_ORDER[n] for n in v] == sorted(D.VARIANT_ORDER[n] for n in v)
    assert D.family_variants("pq5")[:4] == ["adp_beam_r0_h15_g03_l02", "adp_beam_r0_h30_g03_l02", "adp_beam_r1_h15_g03_l02", "adp_beam_r1_h30_g03_l02"]
    assert D.speed_tag("sq20") == "clean" and D.speed_tag("pq5") == "pq5" and D.speed_tag("j1") == "j1"
    assert D.level_info("ss10") == dict(level="ss10", spec="steer_sign=10", family="steer", operation="direction only", status="new")
    with pytest.raises(SystemExit):
        D.level_info("sq3")


def test_print_passes_needs_the_registered_tuning_list(bench, capsys, monkeypatch):
    D.main(["--print-passes", "val", "--tune-list", bench.tune])
    lines = capsys.readouterr().out.strip().splitlines()
    assert len(lines) == 64 and all(len(ln.split("|")) == 6 for ln in lines)
    assert lines[0] == "clean|clean|G3|F-M-Hp||adp_beam_r0_h15_g03_l02"
    assert "new|j1|G1|F-M-Hp|steer_quant=20,speed_quant=5|adp_beam_none_r0 adp_beam_none_r1" in lines
    monkeypatch.setattr(D, "REGISTERED_TUNE_SHA12", "0" * 12)
    with pytest.raises(SystemExit, match="not the registered tuning list"):
        D.main(["--print-passes", "val", "--tune-list", bench.tune])


# ---- selection key ---------------------------------------------------------------------------------------------------
def test_selection_key_orders_by_route_then_recall_then_median_error_and_keeps_the_order_on_ties():
    def row(route, recall, ade):
        return dict(route_ok=route, path_recall50=recall, ade_median=ade)
    rows = [row(0.5, 0.9, 50.0), row(0.6, 0.1, 900.0), row(0.6, 0.3, np.inf), row(0.6, 0.3, 120.0), row(0.6, 0.3, 120.0), row(0.6, 0.3, 80.0)]
    # route first (row 0 loses although its recall and error are the best); then recall (row 1 last of the 0.6 group);
    # then the median error (80 before 120 before +inf); a full tie keeps the listed order (3 before 4)
    assert D.rank_by_key(rows) == [5, 3, 4, 2, 1, 0]
    assert D.same_key(rows[3], rows[4]) and not D.same_key(rows[3], rows[5])
    with pytest.raises(ValueError):
        D.rank_by_key([row(np.nan, 0.1, 1.0)])


def test_level_selection_with_failures_a_route_winner_with_lower_recall_and_ties(bench):
    n = len(bench.ids)                                                    # 12 windows of 4 drivers
    half = {e: (i < 5, 0.99, 20.0) for i, e in enumerate(bench.ids[:5])}  # output on 5 windows only, all recovered
    over = {
        "adp_beam_r0_h15_g03_l02_sq20__G3": bench.uniform(6, 0.50, 100.0),   # the fixed beam
        "adp_beam_r1_h30_g03_l02_sq20__G3": bench.uniform(7, 0.40, 150.0),   # wins on route recovery, lower recall and higher error
        "adp_beam_r0_h15_g06_l02_sq20__G3": bench.uniform(7, 0.40, 150.0),   # the same key: listed earlier in the variant table
        "adp_beam_r0_h45_g06_l02_sq20__G3": bench.uniform(6, 0.90, 30.0),    # best recall and error, fewer routes
        "adp_beam_r1_h45_g06_l02_sq20__G3": dict(values=half),               # 7 failures: not recovered, infinite error
        "map_pf_steer_sq20__G3": bench.uniform(7, 0.45, 400.0),              # ties on route with the adapted beam, higher recall
        "adp_beam_none_r0_clean__G1": bench.uniform(3), "adp_beam_none_r1_clean__G1": bench.uniform(3),
    }
    t = bench.fill_val(levels=["sq20"], overrides=over) or bench.val("--levels", "sq20")
    v = t[(t.kind == "variant") & (t.level == "sq20")].set_index("name")
    assert len(v) == 12 and v.n_expected.eq(n).all() and v.complete.all()
    assert v.chosen.sum() == 1 and v.loc["adp_beam_r0_h15_g06_l02", "chosen"] and v.loc["adp_beam_r0_h15_g06_l02", "rank"] == 1
    assert v.loc["adp_beam_r1_h30_g03_l02", "rank"] == 2 and v.loc["adp_beam_r1_h30_g03_l02", "key_tied_with_chosen"]
    assert v.loc["adp_beam_r0_h45_g06_l02", "rank"] == 3 and v.loc["adp_beam_r0_h15_g03_l02", "rank"] == 4
    f = v.loc["adp_beam_r1_h45_g06_l02"]                                  # failures stay in the denominator
    assert (f.n_output, f.n_no_output, f.n_failed, f.n_not_attempted) == (5, 7, 7, 0) and f.route_ok == pytest.approx(5 / 12, abs=1e-6)
    assert np.isinf(f.ade_median) and f["rank"] > 4
    assert v.loc["adp_beam_r0_h15_g06_l02", "d_route_minus_fixed_beam"] == pytest.approx(1 / 12, abs=1e-6)
    c = t[(t.kind == "candidate") & (t.level == "sq20")].set_index("name")
    assert list(c.index) == ["fixed filter", "fixed beam", "adapted beam", "speed-only beam", "adapted speed-only beam"]
    assert c.loc["adapted beam", "stem"] == "adp_beam_r0_h15_g06_l02_sq20__G3"
    assert c.loc["speed-only beam", "stem"] == "adp_beam_none_r0_clean__G1" and c.loc["speed-only beam", "source_level"] == "clean"
    assert c.loc["fixed filter", "chosen"] and c.chosen.sum() == 1         # same route share as the adapted beam, higher recall
    assert list(c["rank"]) == [1, 3, 2, 4, 5]                               # the two speed-only rows tie: the list order
    b = t[(t.kind == "break") & (t.level == "sq20")].iloc[0]
    assert b.stem == "map_pf_steer_sq20__G3" and not b.break_met and b.route_ok == pytest.approx(7 / 12, abs=1e-6) and b.reference_route_ok == pytest.approx(3 / 12, abs=1e-6)
    assert b.d_route_minus_speed_only_clean == pytest.approx(4 / 12, abs=1e-6)


def test_a_variant_that_only_ties_with_the_fixed_beam_is_not_shown_as_a_gain_and_speed_levels_read_their_own_speed_only_rows(bench):
    over = {"adp_beam_none_r1_pq5__G1": bench.uniform(5), "adp_beam_none_r0_pq5__G1": bench.uniform(4),
            "adp_beam_none_r0_clean__G1": bench.uniform(3), "adp_beam_none_r1_clean__G1": bench.uniform(3)}
    bench.fill_val(levels=["pq5"], default=2, overrides=over)             # every steering attacker: the same 2 windows
    t = bench.val("--levels", "pq5")
    v = t[(t.kind == "variant") & (t.level == "pq5")]
    assert v[v.chosen].name.tolist() == [D.FIXED_BEAM] and v.key_tied_with_chosen.all()
    c = t[(t.kind == "candidate") & (t.level == "pq5")].set_index("name")
    assert c.loc["adapted beam", "stem"] == c.loc["fixed beam", "stem"] == "adp_beam_r0_h15_g03_l02_pq5__G3"
    assert c.loc["adapted beam", "d_route_minus_fixed_beam"] == 0.0 and not c.loc["adapted beam", "d_route_minus_fixed_beam_excludes_zero"]
    assert c.loc["adapted speed-only beam", "stem"] == "adp_beam_none_r1_pq5__G1" and c.loc["adapted speed-only beam", "chosen"]
    b = t[(t.kind == "break") & (t.level == "pq5")].iloc[0]                # best steering attacker: the first of the tied three
    assert b.stem == "map_pf_steer_pq5__G3" and b.break_met and b.route_ok == pytest.approx(2 / 12, abs=1e-6) and b.reference_route_ok == pytest.approx(3 / 12, abs=1e-6)


def test_selection_is_restricted_to_the_listed_windows_episode_by_episode(tmp_path, monkeypatch):
    """The validation fold holds other eligible windows of the listed drives. They are not expected (a restriction by
    drive would keep them), and a score on one of them does not enter a row."""
    bench = Bench(tmp_path / "bench", monkeypatch, unlisted_per_drive=1)
    assert len(bench.ids) == 12 and len(bench.unlisted) == 12 and len(pd.read_csv(bench.tune)) == 12
    x = "adp_beam_r1_h15_g03_l02"
    values = bench.uniform(3)
    values.update({e: (True, 0.9, 10.0) for e in bench.unlisted[:5]})     # predictions and scores on unlisted windows, all recovered
    over = {f"{x}_sq20__G3": dict(values=values, attempted=bench.ids + bench.unlisted[:5])}
    t = bench.fill_val(levels=["sq20"], overrides=over) or bench.val("--levels", "sq20")
    rows = t[t.kind.isin(["reference", "variant", "candidate"])]
    assert rows.n_expected.eq(12).all() and rows.complete.all() and rows.n_not_attempted.eq(0).all()
    v = t[t.kind == "variant"].set_index("name")
    assert (v.loc[x, "n_output"], v.loc[x, "n_no_output"]) == (12, 0) and v.loc[x, "route_ok"] == pytest.approx(3 / 12, abs=1e-6)
    assert v.loc[x, "path_recall50"] == pytest.approx(DEFAULT[1], abs=1e-6) and v.loc[x, "ade_median"] == DEFAULT[2]
    assert v[v.chosen].index.tolist() == [D.FIXED_BEAM]                    # every variant has the same key: the unlisted scores change nothing


# ---- break criterion and reserve rule ---------------------------------------------------------------------------------
def test_break_criterion_is_no_higher_than_the_clean_speed_only_beam_on_the_same_windows():
    ids = np.array(["a", "b"])
    def row(route, ids=ids):
        return dict(route_ok=route, _ids=ids)
    assert D.break_criterion(row(0.30), row(0.31)) is True
    assert D.break_criterion(row(0.31), row(0.31)) is True                 # equal counts as broken (no higher than)
    assert D.break_criterion(row(0.32), row(0.31)) is False
    with pytest.raises(AssertionError):
        D.break_criterion(row(0.3), row(0.3, np.array(["a", "c"])))


def test_reserve_rule():
    assert D.reserve_rule({"sn20": False, "pq10": True, "s005hz": None}) == {"sn50": True, "pq20": False, "s002hz": None}
    assert D.reserve_rule({}) == {"sn50": None, "pq20": None, "s002hz": None}


def test_reserve_level_is_added_only_when_the_strongest_registered_level_is_not_broken(bench, capsys):
    # the reference of the break criterion is the FIXED speed-only beam on the clean release (4 of 12), not the adapted
    # one (6 of 12): against the adapted one sn20 would count as broken
    over = {"adp_beam_none_r0_clean__G1": bench.uniform(4), "adp_beam_none_r1_clean__G1": bench.uniform(6),
            "adp_beam_r1_h15_g03_l02_sn20__G3": bench.uniform(5),          # one steering attacker above the clean speed-only beam
            "adp_beam_none_r0_pq10__G1": bench.uniform(9)}                 # a speed-only row never enters the break criterion
    bench.fill_val(levels=["sn20", "sn50", "pq10", "pq20"], default=4, overrides=over)
    t = bench.val("--levels", "sn20", "sn50", "pq10", "pq20")
    out = capsys.readouterr().out
    r = t[t.kind == "reserve"].set_index("level")
    assert set(r.index) == {"sn50", "pq20"}                                # s002hz and s005hz were not asked for
    assert r.loc["sn50", "strongest_registered"] == "sn20" and not r.loc["sn50", "break_met"] and r.loc["sn50", "promoted"]
    assert r.loc["pq20", "strongest_registered"] == "pq10" and r.loc["pq20", "break_met"] and not r.loc["pq20", "promoted"]
    assert "sn50 is ADDED to the evaluation grid" in out and "pq20 is not added to the evaluation grid" in out
    assert "no clear evidence of a difference" in out
    b = t[t.kind == "break"].set_index("level")
    assert len(b) == 4 and np.allclose(b.reference_route_ok, 4 / 12, atol=1e-6)   # every level against the same clean row
    assert b.loc["sn20", "stem"] == "adp_beam_r1_h15_g03_l02_sn20__G3" and b.loc["sn20", "route_ok"] == pytest.approx(5 / 12, abs=1e-6)
    assert not b.loc["sn20", "break_met"] and b.loc["sn20", "d_route_minus_speed_only_clean"] == pytest.approx(1 / 12, abs=1e-6)
    assert b.loc["pq10", "break_met"] and b.loc["pq10", "d_route_minus_speed_only_clean"] == 0.0
    s = t[(t.kind == "candidate") & (t.level == "sn20")].set_index("name")   # shown on sn20: the adapted speed-only beam on the clean release (6 of 12)
    assert s.loc["adapted speed-only beam", "chosen"] and s.loc["adapted speed-only beam", "stem"] == "adp_beam_none_r1_clean__G1"
    c = t[(t.kind == "candidate") & (t.level == "pq10")].set_index("name")
    assert c.loc["speed-only beam", "chosen"]                              # shown: the speed-only beam on the released speed


def test_no_interval_is_reported_from_a_single_driver(tmp_path, monkeypatch, capsys):
    bench = Bench(tmp_path / "bench", monkeypatch, n_drivers=1, per_driver=8)
    over = {"adp_beam_r1_h30_g03_l02_sq20__G3": bench.uniform(6), "adp_beam_none_r0_clean__G1": bench.uniform(2), "adp_beam_none_r1_clean__G1": bench.uniform(2)}
    bench.fill_val(levels=["sq20"], default=3, overrides=over)
    t = bench.val("--levels", "sq20")
    out = capsys.readouterr().out
    c = t[(t.kind == "candidate") & (t.level == "sq20")].set_index("name")
    assert c.loc["adapted beam", "d_route_minus_fixed_beam"] == pytest.approx(3 / 8, abs=1e-6)
    assert np.isnan(c.loc["adapted beam", "d_route_minus_fixed_beam_lo"]) and not c.loc["adapted beam", "d_route_minus_fixed_beam_excludes_zero"]
    assert t[t.kind.isin(["variant", "candidate", "reference"])].route_ok_lo.isna().all()
    assert "fewer than two drivers: no interval" in out and "interval excludes zero" not in out


def test_intervals_resample_drivers_not_windows(tmp_path, monkeypatch):
    """One variant recovers every window of three drivers and no window of the other three; the fixed beam recovers
    none. Resampling the six drivers gives a wide interval for the share and for the paired difference; resampling the
    60 windows would give a narrow one."""
    bench = Bench(tmp_path / "bench", monkeypatch, n_drivers=6, per_driver=10)
    x, n_boot = "adp_beam_r1_h30_g03_l02", 400
    bench.fill_val(levels=["sq20"], default=0, overrides={f"{x}_sq20__G3": bench.uniform(30)})
    t = bench.val("--levels", "sq20", "--n-boot", str(n_boot))
    route, drv = np.r_[np.ones(30), np.zeros(30)], bench.man.driver.to_numpy()
    assert [len(set(drv[route == r])) for r in (1, 0)] == [3, 3]
    _, (lo, hi) = stats.mean_ci(route, drv, n_boot)                        # resamples of drivers
    _, (w_lo, w_hi) = stats.mean_ci(route, np.arange(len(route)), n_boot)  # resamples of windows: not what the tables report
    assert lo < 0.3 < w_lo and w_hi < 0.7 < hi
    v = t[t.kind == "variant"].set_index("name").loc[x]
    assert v.route_ok == 0.5 and (v.route_ok_lo, v.route_ok_hi) == pytest.approx((lo, hi), abs=1e-6)
    assert v.d_route_minus_fixed_beam == 0.5 and v.d_route_minus_fixed_beam_n == 60
    assert (v.d_route_minus_fixed_beam_lo, v.d_route_minus_fixed_beam_hi) == pytest.approx((lo, hi), abs=1e-6)
    c = t[(t.kind == "candidate") & (t.name == "adapted beam")].iloc[0]
    assert c.stem == f"{x}_sq20__G3" and (c.route_ok_lo, c.route_ok_hi) == pytest.approx((lo, hi), abs=1e-6)
    assert (c.d_route_minus_speed_only_clean_lo, c.d_route_minus_speed_only_clean_hi) == pytest.approx((lo, hi), abs=1e-6)
    b = t[t.kind == "break"].iloc[0]
    assert (b.d_route_minus_speed_only_clean_lo, b.d_route_minus_speed_only_clean_hi) == pytest.approx((lo, hi), abs=1e-6)


@pytest.mark.parametrize("share_without_output", [0.05, 0.45, 0.50, 0.55])
def test_interval_of_the_median_error_is_never_undefined(tmp_path, monkeypatch, share_without_output):
    """With few failures the bounds are those of the published tables (stats.median_inf, interpolated percentiles).
    With close to half of the windows without output a bound falls between infinite resampled medians, where the
    interpolation of the published tables gives NaN: that bound is then the nearest-rank bound of the same resamples
    (stats.seed_median), infinite here, not missing; every bound that is defined keeps its published value. The errors
    are spread out, so that interpolated and nearest-rank bounds differ and the test can tell them apart."""
    bench = Bench(tmp_path / "bench", monkeypatch, n_drivers=12, per_driver=20)
    n = len(bench.ids)
    keep = np.sort(np.random.default_rng(3).permutation(n)[: int(round(n * (1 - share_without_output)))])
    err = np.round(np.random.default_rng(5).uniform(50.0, 300.0, n), 3)
    x = "adp_beam_r1_h15_g03_l02"
    values = {bench.ids[i]: (bool(i % 2), 0.3, float(err[i])) for i in keep}
    bench.fill_val(levels=["sq20"], overrides={f"{x}_sq20__G3": dict(values=values)})
    r = (lambda t: t[(t.kind == "variant") & (t.name == x)].iloc[0])(bench.val("--levels", "sq20"))
    ade = np.full(n, np.inf)
    ade[keep] = err[keep]
    drv = bench.man.driver.to_numpy()
    with np.errstate(invalid="ignore"):
        med, (lo, hi) = stats.median_inf(ade, drv, N_BOOT)                # the published bounds (interpolated)
    _, (n_lo, n_hi) = stats.seed_median(ade[None, :], drv, N_BOOT)       # nearest-rank bounds of the same resamples
    assert r.n_no_output == n - len(keep) and r.ade_median == pytest.approx(med, abs=1e-6) and not np.isnan(r.ade_lo) and not np.isnan(r.ade_hi)
    assert r.ade_lo <= r.ade_median <= r.ade_hi
    for got, published, nearest in ((r.ade_lo, lo, n_lo), (r.ade_hi, hi, n_hi)):
        assert got == pytest.approx(nearest if np.isnan(published) else published, abs=1e-6)
    assert any(abs(p - q) > 1e-3 for p, q in ((lo, n_lo), (hi, n_hi)) if not np.isnan(p))   # the data tell the two kinds of bound apart
    if share_without_output < 0.1:
        assert np.isfinite(lo) and np.isfinite(hi)
    else:
        assert np.isfinite(lo) and np.isnan(hi) and np.isinf(r.ade_hi)


# ---- completeness -----------------------------------------------------------------------------------------------------
def test_a_window_never_attempted_is_not_a_failure(bench, capsys):
    ids = bench.ids
    over = {"adp_beam_r1_h15_g03_l02_sq20__G3": dict(values=bench.uniform(3, ids=ids[:11]), attempted=ids[:11]),   # one window never attempted
            "adp_beam_r1_h30_g03_l02_sq20__G3": dict(values=bench.uniform(3, ids=ids[:11])),                     # one attempted window failed
            "adp_beam_r1_h45_g03_l02_sq20__G3": dict(values=bench.uniform(3), partial=True),
            "adp_beam_r0_h30_g03_l02_sq20__G3": dict(values=bench.uniform(3), release=False),
            "adp_beam_r0_h45_g03_l02_sq20__G3": dict(values=bench.uniform(3), scored=False)}
    bench.fill_val(levels=["sq20"], overrides=over)
    with pytest.raises(SystemExit, match="nothing was written"):
        bench.val("--levels", "sq20")
    out = capsys.readouterr().out
    assert "1 windows never attempted" in out and "partial flush" in out and "--release-only" in out and "12 predictions not scored" in out
    assert "adp_beam_r1_h30_g03_l02_sq20__G3" not in out                   # a failure of the method is not an incomplete row
    assert not os.path.exists(bench.root / "tables" / "defense_val_selection.csv")
    t = bench.val("--levels", "sq20", "--allow-incomplete")
    v = t[t.kind == "variant"].set_index("name")
    a = v.loc["adp_beam_r1_h15_g03_l02"]
    assert (a.n_expected, a.n_output, a.n_failed, a.n_not_attempted) == (12, 11, 0, 1) and not a.complete
    f = v.loc["adp_beam_r1_h30_g03_l02"]
    assert (f.n_expected, f.n_output, f.n_failed, f.n_not_attempted) == (12, 11, 1, 0) and f.complete
    assert v.loc["adp_beam_r1_h45_g03_l02", "partial"] and not v.loc["adp_beam_r1_h45_g03_l02", "complete"]
    assert not v.loc["adp_beam_r0_h30_g03_l02", "complete"]
    u = v.loc["adp_beam_r0_h45_g03_l02"]
    assert (u.n_output, u.n_unscored, u.n_failed) == (0, 12, 0) and not u.complete
    assert not t[t.kind == "break"].complete.any()
    assert "(INCOMPLETE rows)" in capsys.readouterr().out


def test_a_part_with_another_spec_than_its_level_and_a_row_without_files_are_incomplete(bench, capsys):
    bench.fill_val(levels=["sq20"])
    d = bench.root / "preds" / D.VAL_RUN / "F-M-Hp"
    meta = json.loads((d / "adp_beam_r1_h15_g03_l02_sq20__G3.part0.meta.json").read_text())
    (d / "adp_beam_r1_h15_g03_l02_sq20__G3.part0.meta.json").write_text(json.dumps(dict(meta, perturb="steer_quant=10")))
    with pytest.raises(SystemExit, match="nothing was written"):
        bench.val("--levels", "sq20", "sq45")                              # sq45 was never run
    out = capsys.readouterr().out
    assert "the spec of a part is not the spec of the level" in out
    assert "run kdd_defense_val, level sq45: 13 rows without any prediction, timing or skipped file and without a score (the chain step did not run)" in out
    t = bench.val("--levels", "sq20", "sq45", "--allow-incomplete")
    assert not (t.level == "sq45").any() and "sq45 (steer, quantisation, new): undecided" in capsys.readouterr().out


def test_flagged_and_partial_selection_tables_need_their_own_output_directory(bench, monkeypatch, capsys):
    """The report directory holds tables from complete rows only: --allow-incomplete and --levels are refused there."""
    monkeypatch.setattr(paths, "REPORTS", str(bench.root / "reports"))     # the default --out is <reports>/kdd/tables
    bench.fill_val(levels=["sq20"])
    base = ["--val", "--tune-list", bench.tune, "--frozen", str(bench.root / "defense_frozen.json"), "--n-boot", str(N_BOOT)]
    default = bench.root / "reports" / "kdd" / "tables"
    with pytest.raises(SystemExit, match="--allow-incomplete gives a flagged selection table"):
        D.main(base + ["--allow-incomplete"])
    with pytest.raises(SystemExit, match="--allow-incomplete gives a flagged selection table"):
        D.main(base + ["--allow-incomplete", "--out", str(default) + os.sep])
    with pytest.raises(SystemExit, match="--levels gives a partial selection table"):
        D.main(base + ["--levels", "sq20"])
    with pytest.raises(SystemExit, match="nothing was written"):           # 25 levels were not run: no table without the flag
        D.main(base)
    assert not (bench.root / "reports").exists()
    D.main(base + ["--allow-incomplete", "--out", str(bench.root / "inspect")])
    t = pd.read_csv(bench.root / "inspect" / "defense_val_selection.csv")
    assert set(t.level[t.kind != "reserve"]) == {"clean", "sq20"} and t[t.kind == "reserve"].promoted.isna().all()
    assert not (bench.root / "reports").exists()


# ---- frozen file ------------------------------------------------------------------------------------------------------
def _full_grid(bench):
    over = {"adp_beam_none_r0_clean__G1": bench.uniform(4), "adp_beam_none_r1_clean__G1": bench.uniform(4),
            "adp_beam_r1_h30_g06_l02_sq2__G3": bench.uniform(9), "map_pf_steer_ss10__G3": bench.uniform(6),
            "adp_beam_r2_h15_g03_l02_sn20__G3": bench.uniform(5), "adp_beam_none_r1_v01hz__G1": bench.uniform(7)}
    bench.fill_val(default=4, overrides=over)


def test_frozen_file_is_written_once_from_complete_rows_of_the_whole_grid(bench, capsys):
    _full_grid(bench)
    fz_path = bench.root / "defense_frozen.json"
    for extra in (["--levels", "sq20"], ["--allow-incomplete"]):
        with pytest.raises(SystemExit, match="not frozen"):
            bench.val("--write-frozen", *extra, out=bench.root / "partial")
    assert not fz_path.exists()
    t = bench.val("--write-frozen")
    assert len(t[t.kind == "variant"]) == 13 * 12 + 4 * 18 + 8 * 12 + 20 and len(t[t.kind == "candidate"]) == 26 * 5
    assert len(t[t.kind == "break"]) == 26 and len(t[t.kind == "reserve"]) == 3 and len(t[t.kind == "reference"]) == 4
    fz = json.loads(fz_path.read_text())
    D.check_frozen(fz)
    assert fz["run"] == D.VAL_RUN and fz["n_expected"] == 12 and fz["n_drivers"] == 4 and fz["fixed_beam"] == D.FIXED_BEAM
    assert fz["tune_list_sha256"] == D.sha256_file(bench.tune) and fz["sign_table_sha256"] == D.sha256_file(str(bench.sign)) and fz["sign_table_sha_runner"] == "abc123"
    table = bench.root / "tables" / "defense_val_selection.csv"
    assert fz["selection_sha256"] == D.sha256_file(str(table)) and os.path.samefile(os.path.join(paths.GPS_DIR, fz["source"]), table)
    assert fz["promoted_reserve"] == ["sn50"]                              # sn20 is not broken (5 against 4); pq10 and s005hz are (4 against 4)
    assert fz["evaluation_levels"] == list(A.LEVELS) + ["sn50"] and len(fz["evaluation_levels"]) == 24
    lv = fz["levels"]
    assert lv["sq2"]["adapted_variant"] == "adp_beam_r1_h30_g06_l02" and lv["sq2"]["shown"] == dict(
        candidate="adapted_beam", baseline="adp_beam_r1_h30_g06_l02", protocol="F-M-Hp", group="G3", level="sq2")
    assert lv["sq2"]["best_steering"] == lv["sq2"]["shown"] and lv["sq2"]["break_met_validation"] is False
    assert lv["ss10"]["shown"] == dict(candidate="fixed_filter", baseline="map_pf_steer", protocol="O-M-Hp", group="G3", level="ss10")
    assert lv["v01hz"]["shown"] == dict(candidate="adapted_speed_only_beam", baseline="adp_beam_none_r1", protocol="F-M-Hp", group="G1", level="v01hz")
    assert lv["v01hz"]["best_steering"]["candidate"] == "fixed_filter" and lv["v01hz"]["break_met_validation"] is True
    # everything ties at 4 of 12 on sq20: the first candidate of the list, the first variant of the table
    assert lv["sq20"]["adapted_variant"] == D.FIXED_BEAM and lv["sq20"]["shown"]["candidate"] == "fixed_filter"
    assert lv["sn50"] == dict(lv["sn50"], status="reserve", evaluation=True, promoted=True, strongest_registered="sn20")
    assert lv["pq20"]["evaluation"] is False and lv["pq20"]["promoted"] is False and lv["s002hz"]["promoted"] is False
    before = fz_path.read_text()
    with pytest.raises(SystemExit, match="frozen values are not overwritten"):
        bench.val("--write-frozen")
    assert fz_path.read_text() == before
    # the selection table the frozen file was written with: a note (on stderr, the list of passes stays clean) when the
    # table on disk is another file, nothing when it is the same
    capsys.readouterr()
    assert D.selection_note(fz) is None
    D.main(["--print-passes", "eval", "--frozen", str(fz_path)])
    io = capsys.readouterr()
    n_passes = len(io.out.strip().splitlines())
    assert n_passes == len(D.eval_passes(fz)) and io.err == ""
    table.write_text(table.read_text() + "\n")
    assert "is not the selection table the frozen file was written with" in D.selection_note(fz)
    D.main(["--print-passes", "eval", "--frozen", str(fz_path)])
    io = capsys.readouterr()
    assert len(io.out.strip().splitlines()) == n_passes and all(len(ln.split("|")) == 6 for ln in io.out.strip().splitlines())
    assert io.err.startswith("NOTE: ") and "written again since" in io.err
    table.unlink()
    assert "is not on disk" in D.selection_note(fz)


def test_nothing_is_frozen_from_incomplete_rows_or_from_another_list(bench, monkeypatch, capsys):
    _full_grid(bench)
    fz_path = bench.root / "defense_frozen.json"
    timing = bench.root / "preds" / D.VAL_RUN / "O-M-Hp" / "map_pf_steer_v1hz__G3.part0.timing.csv"
    full = timing.read_text()
    t = pd.read_csv(timing)
    last = bench.ids[-1]
    t[t.key != last].to_csv(timing, index=False)                           # the runner never recorded the last window ...
    pred = bench.root / "preds" / D.VAL_RUN / "O-M-Hp" / "map_pf_steer_v1hz__G3.part0.parquet"
    p = pd.read_parquet(pred)
    p[p.episode_id != last].to_parquet(pred, index=False)                  # ... and wrote no prediction for it
    sc_path = bench.root / "scores" / D.VAL_RUN / "episodes_all.parquet"
    sc = pd.read_parquet(sc_path)
    sc[~((sc.method == "map_pf_steer_v1hz__G3") & (sc.episode_id == last))].to_parquet(sc_path, index=False)
    with pytest.raises(SystemExit, match="nothing was written"):
        bench.val("--write-frozen")
    assert "1 windows never attempted" in capsys.readouterr().out and not fz_path.exists()
    timing.write_text(full)                                                # recorded, without a prediction: a failure, complete
    monkeypatch.setattr(D, "REGISTERED_TUNE_SHA12", "0" * 12)
    with pytest.raises(SystemExit, match="not the registered tuning list"):
        bench.val("--write-frozen")
    assert not fz_path.exists()
    monkeypatch.setattr(D, "REGISTERED_TUNE_SHA12", D.sha256_file(bench.tune)[:12])
    t = bench.val("--write-frozen")
    row = t[(t.kind == "candidate") & (t.level == "v1hz") & (t.name == "fixed filter")].iloc[0]
    assert (row.n_output, row.n_failed, row.n_not_attempted) == (11, 1, 0) and row.complete and fz_path.exists()


def test_nothing_is_frozen_from_another_run_than_the_validation_run(bench, capsys):
    _full_grid(bench)
    fz_path = bench.root / "defense_frozen.json"
    for d in ("preds", "scores"):                                          # the same complete grid under another run id
        os.rename(bench.root / d / D.VAL_RUN, bench.root / d / "some_other_run")
    with pytest.raises(SystemExit, match="not frozen: the frozen file is written from run kdd_defense_val only"):
        bench.val("--run", "some_other_run", "--write-frozen")
    assert not fz_path.exists() and not (bench.root / "tables").exists()   # refused before anything is read or written
    t = bench.val("--run", "some_other_run")                               # the selection table of another run can be written, not frozen
    assert len(t[t.kind == "break"]) == 26 and not fz_path.exists()


def _frozen(variants=None, shown=None, promoted=()):
    """A frozen table built from the registered grid: the fixed beam everywhere unless stated."""
    variants, shown, lv = variants or {}, shown or {}, {}
    for tag in D.all_levels():
        info = D.level_info(tag)
        v = variants.get(tag, D.FIXED_BEAM)
        lv[tag] = dict(spec=info["spec"], family=info["family"], operation=info["operation"], status=info["status"],
                       evaluation=bool(info["status"] != "reserve" or tag in promoted), adapted_variant=v,
                       shown=D.candidate_ref(tag, shown.get(tag, "fixed_beam"), v), best_steering=D.candidate_ref(tag, "fixed_beam", v), break_met_validation=False)
        if info["status"] == "reserve":
            lv[tag].update(promoted=bool(tag in promoted), strongest_registered=D.RESERVE_OF[tag])
    return dict(run=D.VAL_RUN, tune_list_sha256=D.REGISTERED_TUNE_SHA12 + "0" * 52,
                sign_table_sha256=D.sha256_file(A.SIGN_TABLE_FILE), sign_table_sha_runner="abc123", fixed_beam=D.FIXED_BEAM,
                promoted_reserve=[t for t in A.RESERVE_LEVELS if t in promoted], evaluation_levels=[t for t in D.all_levels() if lv[t]["evaluation"]], levels=lv)


def test_frozen_file_must_be_the_registered_grid(bench):
    D.check_frozen(_frozen())
    def broken(change, match):
        fz = _frozen(promoted=("pq20",))
        change(fz)
        with pytest.raises(SystemExit, match=match):
            D.check_frozen(fz)
    broken(lambda fz: fz["levels"]["sq2"].update(spec="steer_quant=3"), "sq2: spec")
    broken(lambda fz: fz["levels"]["sq2"].update(adapted_variant="adp_beam_r2_h15_g03_l02"), "not a variant of the level's family")
    broken(lambda fz: fz["levels"]["sq2"]["shown"].update(baseline="map_beam_steer"), "names of shown")
    broken(lambda fz: fz["levels"]["sq2"]["best_steering"].update(candidate="speed_only_beam"), "best_steering candidate")
    broken(lambda fz: fz["levels"].pop("j1"), "j1: level missing")
    broken(lambda fz: fz["levels"]["sn50"].pop("promoted"), "sn50: a reserve level needs promoted")
    broken(lambda fz: fz["levels"]["s002hz"].update(evaluation=True), "s002hz: evaluation must be False")
    broken(lambda fz: fz["levels"].update(sq3=dict(fz["levels"]["sq2"])), "outside the registered grid")
    broken(lambda fz: fz.update(evaluation_levels=fz["evaluation_levels"][:-1]), "evaluation_levels")
    broken(lambda fz: fz.pop("sign_table_sha256"), "sign_table_sha256")
    # where the file comes from: the validation run and the registered tuning list
    broken(lambda fz: fz.update(run="some_other_run"), "run 'some_other_run' is not the validation run kdd_defense_val")
    broken(lambda fz: fz.pop("run"), "is not the validation run")
    broken(lambda fz: fz.update(tune_list_sha256="1" * 64), "is not the registered tuning list")
    broken(lambda fz: fz.update(tune_list_sha256=D.REGISTERED_TUNE_SHA12), "is not the registered tuning list")
    broken(lambda fz: fz.pop("tune_list_sha256"), "is not the registered tuning list")


def test_evaluation_passes_follow_the_frozen_file(bench, capsys):
    fz = _frozen(variants={"sq2": "adp_beam_r1_h30_g06_l02", "pq10": "adp_beam_r1_h15_g03_l10"}, promoted=("pq20",))
    passes = D.eval_passes(fz, filter_check=["sq20"])
    assert [p[:4] for p in passes[:3]] == [("clean", "clean", "G3", "F-M-Hp"), ("clean", "clean", "G1", "F-M-Hp"), ("clean", "clean", "G3", "O-M-Hp")]
    by = {}
    for p in passes[3:]:
        by.setdefault(p[1], []).append(p)
    assert list(by) == list(A.EXISTING_LEVELS) + list(A.NEW_LEVELS) + ["pq20"]         # sq20 is in the grid already
    assert [p[0] for p in by["sq2"]] == ["identity"] and by["sq2"][0][5] == ["adp_beam_r0_h15_g03_l02", "adp_beam_r1_h30_g06_l02"]
    assert [(p[0], p[2], p[3], p[5]) for p in by["sq5"]] == [("existing", "G3", "F-M-Hp", ["adp_beam_r0_h15_g03_l02"])]    # variant = fixed beam: one baseline
    assert [(p[0], p[2], p[3]) for p in by["pq1"]] == [("existing", "G3", "F-M-Hp"), ("existing", "G1", "F-M-Hp")]         # no filter: the published row is read
    assert [(p[0], p[2], p[3]) for p in by["sq45"]] == [("new", "G3", "F-M-Hp"), ("new", "G3", "O-M-Hp")]
    assert [(p[0], p[2], p[3], p[5]) for p in by["pq10"]] == [("new", "G3", "F-M-Hp", ["adp_beam_r0_h15_g03_l02", "adp_beam_r1_h15_g03_l10"]),
                                                             ("new", "G3", "O-M-Hp", ["map_pf_steer"]), ("new", "G1", "F-M-Hp", ["adp_beam_none_r0", "adp_beam_none_r1"])]
    assert [(p[0], p[2], p[3]) for p in by["pq20"]] == [("reserve", "G3", "F-M-Hp"), ("reserve", "G3", "O-M-Hp"), ("reserve", "G1", "F-M-Hp")]
    assert [(p[0], p[2], p[3], p[5]) for p in by["sq20"]] == [("existing", "G3", "F-M-Hp", ["adp_beam_r0_h15_g03_l02"]), ("check", "G3", "O-M-Hp", ["map_pf_steer"])]
    assert all(p[4] == D.level_info(p[1])["spec"] for p in passes)
    assert "sn50" not in by and "s002hz" not in by
    with pytest.raises(SystemExit, match="only an existing level"):
        D.eval_passes(fz, filter_check=["sq45"])
    path = bench.root / "fz.json"
    path.write_text(json.dumps(fz))
    D.main(["--print-passes", "eval", "--frozen", str(path)])
    assert len(capsys.readouterr().out.strip().splitlines()) == len(passes) - 1
    bench.sign.write_text("another table\n")                               # the direction table changed since validation
    with pytest.raises(SystemExit, match="direction table is not the one of the validation run"):
        D.main(["--print-passes", "eval", "--frozen", str(path)])
    with pytest.raises(SystemExit, match="missing"):
        D.main(["--print-passes", "eval", "--frozen", str(bench.root / "absent.json")])


# ---- comparison with the published sweep ----------------------------------------------------------------------------------
def _pred(ids, shift=0.0, n_t=50):
    return pd.DataFrame([dict(episode_id=e, t=float(t), pred_x_m=3.0 * t + shift, pred_y_m=-2.0 * t, candidate_id=np.int16(c), prob=np.float32(1.0 / (c + 1)),
                              pred_theta_rad=np.nan if t == 0 else 0.01 * t) for e in ids for c in (0, 1, 2) for t in range(n_t)])


def test_identity_with_the_published_predictions_is_exact(tmp_path):
    ids = [f"person_{i}/trip_0/w05/0" for i in range(9)]
    a = _pred(ids)
    fa = str(tmp_path / "a.part0.parquet")
    a.to_parquet(fa, index=False, row_group_size=400)
    # the same rows in another order, in two parts and other row groups
    b = a.sample(frac=1.0, random_state=1).reset_index(drop=True)
    fb = [str(tmp_path / "b.part0.parquet"), str(tmp_path / "b.part1.parquet")]
    b.iloc[:700].to_parquet(fb[0], index=False, row_group_size=250)
    b.iloc[700:].to_parquet(fb[1], index=False, row_group_size=250)
    r = D.compare_predictions([fa], fb, ids, chunk_rows=300)                # several chunks of windows
    assert r["identical"] and r["same_rows"] and r["max_abs_diff"] == 0.0 and r["n_windows_a"] == r["n_windows_b"] == 9 and r["n_rows_a"] == len(a)
    assert D.compare_predictions([fa], fb, ids)["identical"]               # one chunk
    c = a.copy()
    c.loc[len(c) - 7, "pred_y_m"] += 1e-9
    fc = str(tmp_path / "c.part0.parquet")
    c.to_parquet(fc, index=False)
    r = D.compare_predictions([fa], [fc], ids, chunk_rows=300)
    assert not r["identical"] and r["same_rows"] and 0.0 < r["max_abs_diff"] < 1e-8
    fd = str(tmp_path / "d.part0.parquet")
    a[a.episode_id != ids[3]].to_parquet(fd, index=False)                  # a window without output on one side
    r = D.compare_predictions([fa], [fd], ids)
    assert not r["identical"] and not r["same_rows"] and (r["n_windows_a"], r["n_windows_b"]) == (9, 8)
    r = D.compare_predictions([fd], [fa], ids)                             # ... and on the other side: this run lacks a window of the published row
    assert not r["identical"] and not r["same_rows"] and (r["n_windows_a"], r["n_windows_b"]) == (8, 9) and np.isnan(r["max_abs_diff"])
    assert D.compare_predictions([fa], [fd], [e for e in ids if e != ids[3]])["identical"]   # on the common windows only
    fe = str(tmp_path / "e.part0.parquet")
    a.iloc[:-1].to_parquet(fe, index=False)                                # one row missing
    assert not D.compare_predictions([fa], [fe], ids)["identical"]


# ---- evaluation tables --------------------------------------------------------------------------------------------------
def _fill_eval(bench, fz, shift=None, filter_check=()):
    """Run kdd_defense from the frozen table and a published sweep icde_probe with the same predictions for the fixed
    attacks. shift: {stem of run kdd_defense: offset of its predictions}."""
    shift = shift or {}
    routes = {"adp_beam_none_r0_clean__G1": 4, "adp_beam_r0_h15_g03_l02_clean__G3": 20, "adp_beam_r1_h30_g06_l02_sq2__G3": 14,
              "adp_beam_r0_h15_g03_l02_sq2__G3": 12, "adp_beam_r0_h15_g03_l02_sq90__G3": 2, "map_pf_steer_sq90__G3": 2,
              "adp_beam_r0_h15_g03_l02_pq10__G3": 6, "adp_beam_none_r0_pq10__G1": 10}   # between the clean (4) and the released (10) speed-only beam
    def values(st):
        n = routes.get(st, 8)                                              # windows recovered in each fold (24 windows): n / 2 of every 12
        return {e: (i % 12 < n // 2, 0.3, 200.0) for i, e in enumerate(bench.ids)}
    for phase, tag, group, proto, spec, baselines in D.eval_passes(fz, filter_check):
        for b in baselines:
            st = D.stem(b, tag, group)
            bench.add(D.EVAL_RUN, proto, st, values(st), spec, shift=shift.get(st, 0.0))
    for tag in A.EXISTING_LEVELS:
        spec = A.LEVELS[tag][0]
        for b, group, proto in ((D.FIXED_BEAM, "G3", "F-M-Hp"), (D.FILTER, "G3", "O-M-Hp")) + (((D.SPEED_ONLY, "G1", "F-M-Hp"),) if D.speed_tag(tag) == tag else ()):
            pub = D.stem(D.PUBLISHED[b], tag, group)
            bench.add(D.PROBE_RUN, proto, pub, values(D.stem(b, tag, group) if b != D.FILTER else pub), spec, release=False)
    bench.write_scores(D.EVAL_RUN)
    bench.write_scores(D.PROBE_RUN)


def _utility(path, levels, drop=None):
    rows = []
    for tag in ["clean"] + list(levels):
        info = D.level_info(tag) if tag != "clean" else dict(spec="", family="none")
        fam = info["family"]
        for proxy in ("steer_reversal_rate", "harsh_brake_3.0_f1", "trip_distance"):
            primary = proxy in D.PRIMARY_PROXY.get(fam, ())
            for fold in ("test", "few_shot_heldout", "both"):
                for variant in ("released", "reconstructed") + (("reconstructed_jump_removal",) if tag.startswith("sn") else ()):
                    if (tag, proxy, fold, variant) == drop:
                        continue
                    rows.append(dict(level=tag, spec=info["spec"], family=fam, operation="x", proxy=proxy, statistic="mean_retention", variant=variant, fold=fold,
                                     value=0.5 if variant == "released" else 0.7, ci_lo=0.4, ci_hi=0.8, n_drives=30, n_drivers=6, primary=primary))
    pd.DataFrame(rows).to_csv(path, index=False)


@pytest.fixture
def eval_bench(tmp_path, monkeypatch):
    b = Bench(tmp_path / "bench", monkeypatch, folds=("test", "few_shot_heldout"), n_drivers=4, per_driver=6)
    fz = _frozen(variants={"sq2": "adp_beam_r1_h30_g06_l02"}, shown={"sq2": "adapted_beam", "sq5": "fixed_filter", "sq90": "speed_only_beam", "pq10": "adapted_speed_only_beam"},
                 promoted=("pq20",))
    b.frozen = str(b.root / "defense_frozen.json")
    pathlib.Path(b.frozen).write_text(json.dumps(fz))
    cohort = b.man.groupby(["driver", "drive"]).head(1).iloc[::2]          # a second, smaller population
    b.cohort = str(b.root / "manifests" / "icde_agent_cohort.csv")
    cohort[["episode_id", "driver", "drive", "fold"]].to_csv(b.cohort, index=False)
    b.n_cohort = cohort.groupby("fold").size().to_dict()
    b.args = ["--frozen", b.frozen, "--cohort", b.cohort, "--out", str(b.root / "tables"), "--utility", str(b.root / "tables" / "utility_levels.csv"), "--n-boot", str(N_BOOT)]
    return b, fz


def test_evaluation_tables_identity_and_join(eval_bench, capsys):
    b, fz = eval_bench
    _fill_eval(b, fz, filter_check=["sq20"])
    out = b.root / "tables"
    with pytest.raises(SystemExit, match="utility_levels.csv is missing"):   # the join stops with a message; the other tables are written
        D.main(b.args)
    ident = pd.read_csv(out / "defense_identity.csv")
    assert len(ident) == 13 + 4 + 1 and ident.identical.all() and (ident.max_abs_diff == 0.0).all()   # 13 beams, 4 speed-only beams, 1 requested filter
    assert set(ident[ident.row == "fixed beam"].published_method) == {f"map_beam_steer_{t}__G3" for t in A.EXISTING_LEVELS}
    assert ident[ident.row == "fixed filter"].level.tolist() == ["sq20"] and not ident[ident.row == "fixed filter"].required.any()
    t = pd.read_csv(out / "defense_w05.csv")
    assert not (out / "privacy_utility.csv").exists()
    assert len(t) == 2 * 24 * 2 * 7 and set(t.row) == set(D.ROWS) and set(t.fold) == {"test", "few_shot_heldout"}
    assert set(t.level) == set(A.LEVELS) | {"pq20"} and t.complete.all() and (t.n_not_attempted == 0).all()
    allw = t[t.population == "all eligible five-minute windows"]
    assert allw.n_expected.eq(24).all() and t[t.population == "one window per drive"].n_expected.isin(set(b.n_cohort.values())).all()
    def row(level, name, fold="test", pop=allw):
        return pop[(pop.level == level) & (pop.row == name) & (pop.fold == fold)].iloc[0]
    # the fixed filter of an existing level is the published row; on a new or promoted level it is this run's
    assert row("sq2", "fixed filter").source_run == D.PROBE_RUN and row("sq90", "fixed filter").source_run == D.EVAL_RUN and row("pq20", "fixed filter").source_run == D.EVAL_RUN
    assert row("sq2", "fixed beam").source_run == D.EVAL_RUN and row("sq2", "fixed beam").method == "adp_beam_r0_h15_g03_l02_sq2__G3"
    assert row("sq2", "adapted beam (frozen variant)").method == row("sq2", "shown attacker").method == "adp_beam_r1_h30_g06_l02_sq2__G3"
    assert row("sq5", "shown attacker").method == "map_pf_steer_sq5__G3" and row("sq5", "shown attacker").source_run == D.PROBE_RUN
    assert row("sq90", "shown attacker").method == "adp_beam_none_r0_clean__G1" and row("pq10", "shown attacker").method == "adp_beam_none_r1_pq10__G1"
    assert row("sq90", "speed-only beam released").method == "adp_beam_none_r0_clean__G1" and row("pq10", "speed-only beam released").method == "adp_beam_none_r0_pq10__G1"
    assert row("pq10", "steering beam clean").method == "adp_beam_r0_h15_g03_l02_clean__G3"
    # numbers: 14 of 24 windows for the adapted variant on sq2 (7 of each 12), 12 for the fixed beam; 4 for the clean speed-only beam
    assert row("sq2", "shown attacker").route_ok == pytest.approx(14 / 24, abs=1e-6) and row("sq2", "fixed beam").route_ok == pytest.approx(12 / 24, abs=1e-6)
    assert row("sq2", "shown attacker").d_route_minus_fixed_beam == pytest.approx(2 / 24, abs=1e-6) and row("sq2", "fixed beam").d_route_minus_fixed_beam == 0.0
    assert row("sq2", "speed-only beam clean").route_ok == pytest.approx(4 / 24, abs=1e-6)
    assert not row("sq2", "fixed beam").break_met                          # best steering attacker (frozen: the fixed beam) 12 against 4
    assert row("sq90", "fixed beam").route_ok == pytest.approx(2 / 24, abs=1e-6) and row("sq90", "fixed beam").break_met   # 2 against 4: broken
    assert row("sq90", "shown attacker").d_route_minus_speed_only_clean == 0.0
    # the reference of the break criterion is the speed-only beam on the CLEAN signals (4 of 24), also on a speed level,
    # where the speed-only beam on the released stream is another row (10 of 24): the fixed beam (6 of 24) is not broken
    for fold in D.EVAL_FOLDS:
        assert row("pq10", "speed-only beam clean", fold).method == "adp_beam_none_r0_clean__G1" and row("pq10", "speed-only beam clean", fold).route_ok == pytest.approx(4 / 24, abs=1e-6)
        assert row("pq10", "speed-only beam released", fold).route_ok == pytest.approx(10 / 24, abs=1e-6)
        assert row("pq10", "speed-only beam released", fold).d_route_minus_speed_only_clean == pytest.approx(6 / 24, abs=1e-6)
        assert row("pq10", "fixed beam", fold).best_steering_route_ok == pytest.approx(6 / 24, abs=1e-6) and not allw[(allw.level == "pq10") & (allw.fold == fold)].break_met.any()
    assert t.groupby(["population", "level", "fold"]).break_met.nunique().eq(1).all()   # one flag per level, fold and population
    # the outcome of the comparison with the published sweep travels with every row
    assert set(t[t.status == "existing"].published_identity) == {"identical"} and set(t[t.status != "existing"].published_identity) == {"no published row"}
    lo, hi = row("sq2", "fixed beam").route_ok_lo, row("sq2", "fixed beam").route_ok_hi
    assert lo <= 0.5 <= hi
    # the join: one row per population, level, fold, attacker row and primary proxy
    _utility(out / "utility_levels.csv", fz["evaluation_levels"])
    D.main(b.args + ["--join-only"])
    pu = pd.read_csv(out / "privacy_utility.csv")
    assert len(pu) == 2 * 2 * 7 * (23 + 2)                                 # 23 single-panel levels and the joint level with both proxies
    assert set(pu[pu.level == "j1"].proxy) == {"steer_reversal_rate", "harsh_brake_3.0_f1"}
    assert set(pu[pu.family == "steer"].proxy) == {"steer_reversal_rate"} and set(pu[pu.family == "speed"].proxy) == {"harsh_brake_3.0_f1"}
    assert (pu.utility_released == 0.5).all() and (pu.utility_reconstructed == 0.7).all()
    assert set(pu[pu.status == "existing"].published_identity) == {"identical"} and set(pu[pu.status != "existing"].published_identity) == {"no published row"}
    assert pu[pu.level == "sn20"].utility_reconstructed_jump_removal.notna().all() and pu[pu.level == "sq2"].utility_reconstructed_jump_removal.isna().all()
    j = pu[(pu.level == "sq2") & (pu.row == "shown attacker") & (pu.fold == "test") & (pu.population == "all eligible five-minute windows")].iloc[0]
    assert j.route_ok == pytest.approx(14 / 24, abs=1e-6) and j.utility_n_drives == 30
    _utility(out / "utility_levels.csv", fz["evaluation_levels"], drop=("pq20", "harsh_brake_3.0_f1", "test", "released"))
    with pytest.raises(SystemExit, match="does not hold the primary proxy of every evaluation level"):
        D.main(b.args + ["--join-only"])
    D.main(b.args + ["--identity-only", "--levels", "sq2"])
    assert "identity check passed on 1 comparisons" in capsys.readouterr().out
    D.main(b.args + ["--identity-only"])                                   # what the chain asks after all existing levels
    assert "identity check passed on 18 comparisons" in capsys.readouterr().out
    with pytest.raises(SystemExit, match="nothing was compared"):          # a new level has no published row
        D.main(b.args + ["--identity-only", "--levels", "sq45"])
    pd.read_csv(out / "defense_w05.csv").drop(columns="published_identity").to_csv(out / "defense_w05.csv", index=False)
    with pytest.raises(SystemExit, match="columns missing .'published_identity'."):   # a table without the outcome of the comparison is not joined
        D.main(b.args + ["--join-only"])


def test_a_fixed_beam_that_differs_from_the_published_row_stops_the_tables(eval_bench, capsys):
    b, fz = eval_bench
    _fill_eval(b, fz, shift={"adp_beam_r0_h15_g03_l02_sn5__G3": 1e-7})
    out = b.root / "tables"
    with pytest.raises(SystemExit, match="identity check FAILED"):
        D.main(b.args + ["--identity-only", "--levels", "sn5"])
    D.main(b.args + ["--identity-only", "--levels", "sq2"])                # the level the chain checks first is fine
    with pytest.raises(SystemExit, match="the tables were not written"):
        D.main(b.args)
    txt = capsys.readouterr().out
    assert "identity sn5 fixed beam: adp_beam_r0_h15_g03_l02_sn5__G3 is NOT identical to the published map_beam_steer_sn5__G3" in txt
    assert not (out / "defense_w05.csv").exists()
    _utility(b.root / "utility_levels.csv", fz["evaluation_levels"])
    D.main(b.args[:-4] + ["--utility", str(b.root / "utility_levels.csv"), "--n-boot", str(N_BOOT), "--allow-incomplete"])
    ident = pd.read_csv(out / "defense_identity.csv").set_index(["level", "row"])
    assert ident.loc[("sn5", "fixed beam"), "status"] == "different" and ident.loc[("sn5", "fixed beam"), "max_abs_diff"] == pytest.approx(1e-7, rel=1e-6)
    assert ident.drop(("sn5", "fixed beam")).identical.all() and (out / "privacy_utility.csv").exists()
    for name in ("defense_w05.csv", "privacy_utility.csv"):                # the flagged tables say which level is not the published attack
        t = pd.read_csv(out / name)
        assert set(t[t.level == "sn5"].published_identity) == {"different"}
        assert set(t[(t.status == "existing") & (t.level != "sn5")].published_identity) == {"identical"}


def test_the_comparison_with_the_published_sweep_cannot_be_left_out(eval_bench, monkeypatch, capsys):
    """No option writes the evaluation tables without the comparison, and a flagged table never lands in the report
    directory."""
    b, fz = eval_bench
    _fill_eval(b, fz, shift={"adp_beam_r0_h15_g03_l02_sn5__G3": 0.5})    # the fixed beam of sn5 is half a metre off the published row
    out = b.root / "tables"
    out.mkdir()
    _utility(out / "utility_levels.csv", fz["evaluation_levels"])
    with pytest.raises(SystemExit) as e:
        D.main(b.args + ["--skip-identity"])
    assert e.value.code == 2 and "unrecognized arguments: --skip-identity" in capsys.readouterr().err
    with pytest.raises(SystemExit, match="the tables were not written"):
        D.main(b.args)
    assert "identity sn5 fixed beam: adp_beam_r0_h15_g03_l02_sn5__G3 is NOT identical" in capsys.readouterr().out
    assert sorted(f.name for f in out.iterdir()) == ["utility_levels.csv"]
    monkeypatch.setattr(paths, "REPORTS", str(b.root / "reports"))         # the default --out is <reports>/kdd/tables
    base = ["--frozen", b.frozen, "--cohort", b.cohort, "--utility", str(out / "utility_levels.csv"), "--n-boot", str(N_BOOT)]
    with pytest.raises(SystemExit, match="--allow-incomplete gives flagged tables"):
        D.main(base + ["--allow-incomplete"])
    with pytest.raises(SystemExit, match="--levels gives partial tables"):
        D.main(base + ["--levels", "sn5"])
    with pytest.raises(SystemExit, match="the tables were not written"):
        D.main(base)
    assert not (b.root / "reports").exists()


def test_identity_tells_a_difference_from_a_pass_that_is_not_finished(eval_bench, capsys):
    """Exit code of --identity-only, which the evaluation chain reads: 1 when a comparison is different (the chain
    stops), 2 when none is different but a pass is missing or not finished (the chain goes on and the pass resumes)."""
    b, fz = eval_bench
    _fill_eval(b, fz)
    d = b.root / "preds" / D.EVAL_RUN / "F-M-Hp"
    st, last = "adp_beam_r0_h15_g03_l02_sq5__G3", b.ids[-1]
    timing = d / f"{st}.part0.timing.csv"
    full = timing.read_text()
    pred = pd.read_parquet(d / f"{st}.part0.parquet")
    pred[pred.episode_id != last].to_parquet(d / f"{st}.part0.parquet", index=False)   # no prediction for the last window ...
    tm = pd.read_csv(timing)
    tm[tm.key != last].to_csv(timing, index=False)                         # ... which the runner never reached
    with pytest.raises(SystemExit) as e:
        D.main(b.args + ["--identity-only", "--levels", "sq2", "sq5"])
    out = capsys.readouterr().out
    assert e.value.code == 2 and "identity check NOT COMPLETE" in out and "identity sq2 fixed beam: identical" in out
    assert "identity sq5 fixed beam: the pass of adp_beam_r0_h15_g03_l02_sq5__G3 is not finished (1 windows of the published row never attempted)" in out
    assert "the 47 windows it has written are identical" in out
    p = pred[pred.episode_id != last].copy()                               # the unfinished pass is off the published row on a window it has
    p.loc[p.episode_id == b.ids[0], "pred_x_m"] += 0.25                    # written: a difference, found before the pass is finished
    p.to_parquet(d / f"{st}.part0.parquet", index=False)
    with pytest.raises(SystemExit, match="identity check FAILED") as e:
        D.main(b.args + ["--identity-only", "--levels", "sq2", "sq5"])
    assert e.value.code != 2 and ("adp_beam_r0_h15_g03_l02_sq5__G3 is NOT identical to the published map_beam_steer_sq5__G3 on the windows its unfinished "
                                  "pass has written (windows 47 against 47, same rows True, maximum absolute difference 0.25") in capsys.readouterr().out
    pred[pred.episode_id != last].to_parquet(d / f"{st}.part0.parquet", index=False)
    timing.write_text(full)                                                # the runner recorded the window and gave no prediction: a difference
    with pytest.raises(SystemExit, match="identity check FAILED") as e:
        D.main(b.args + ["--identity-only", "--levels", "sq2", "sq5"])
    assert e.value.code != 2 and "is NOT identical to the published map_beam_steer_sq5__G3 (windows 47 against 48" in capsys.readouterr().out
    for f in d.glob("adp_beam_r0_h15_g03_l02_sq10__G3.part0.*"):           # a pass that did not run
        f.unlink()
    with pytest.raises(SystemExit) as e:
        D.main(b.args + ["--identity-only", "--levels", "sq2", "sq10"])
    assert e.value.code == 2 and "identity sq10 fixed beam: no prediction file in run kdd_defense" in capsys.readouterr().out
    with pytest.raises(SystemExit, match="identity check FAILED"):         # a difference outweighs a pass that did not run
        D.main(b.args + ["--identity-only"])
    capsys.readouterr()
    meta = d / f"{st}.part0.meta.json"
    meta.write_text(json.dumps(dict(json.loads(meta.read_text()), partial=True)))   # a part that is still a partial flush: not finished
    with pytest.raises(SystemExit) as e:
        D.main(b.args + ["--identity-only", "--levels", "sq5"])
    assert e.value.code == 2 and "a part is a partial flush" in capsys.readouterr().out
    # the tables: neither outcome lets a table be written; the flagged table names both
    with pytest.raises(SystemExit, match="the tables were not written"):
        D.main(b.args)
    _utility(b.root / "utility_levels.csv", fz["evaluation_levels"])
    D.main(b.args[:-4] + ["--utility", str(b.root / "utility_levels.csv"), "--n-boot", str(N_BOOT), "--allow-incomplete"])
    ident = pd.read_csv(b.root / "tables" / "defense_identity.csv").set_index(["level", "row"])
    assert ident.loc[("sq5", "fixed beam"), "status"] == "incomplete" and ident.loc[("sq10", "fixed beam"), "status"] == "not run"
    t = pd.read_csv(b.root / "tables" / "defense_w05.csv")
    assert set(t[t.level == "sq5"].published_identity) == {"incomplete"} and set(t[t.level == "sq10"].published_identity) == {"not run"}
    assert set(t[t.level == "sq2"].published_identity) == {"identical"}


def test_evaluation_rows_that_were_not_run_stop_the_tables(eval_bench, capsys):
    b, fz = eval_bench
    _fill_eval(b, fz)
    for f in (b.root / "preds" / D.EVAL_RUN / "F-M-Hp").glob("adp_beam_none_r1_pq10__G1.part0.*"):
        f.unlink()
    sc = pd.read_parquet(b.root / "scores" / D.EVAL_RUN / "episodes_all.parquet")
    sc[sc.method != "adp_beam_none_r1_pq10__G1"].to_parquet(b.root / "scores" / D.EVAL_RUN / "episodes_all.parquet", index=False)
    with pytest.raises(SystemExit, match="the tables were not written"):
        D.main(b.args)
    txt = capsys.readouterr().out
    assert ("run kdd_defense, level pq10: 1 rows without any prediction, timing or skipped file and without a score (the chain step did not run): "
            "F-M-Hp adp_beam_none_r1_pq10__G1") in txt and "identity pq5 speed-only beam: identical" in txt
    assert not (b.root / "tables").exists()
    with pytest.raises(SystemExit, match="--levels gives partial tables"):
        D.main(["--frozen", b.frozen, "--levels", "sq2"])
    with pytest.raises(SystemExit, match="not a level of the evaluation grid"):
        D.main(b.args + ["--levels", "sn50"])
