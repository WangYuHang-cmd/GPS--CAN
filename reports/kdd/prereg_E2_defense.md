# Pre-registration E2: adapted attacker and privacy against utility

Part 1 (design). Written 2026-12-01 13:57 EST (output of the `date` command), before any validation or test run of this experiment.
Part 2 (validation results and frozen values) is appended below by the lead before the evaluation run.

Part 1 revised 2026-12-01 16:58 EST (output of the `date` command) after the review of the building blocks, still before
any validation or test run of this experiment. What changed: the content of a release is stated (section 2); the
exception to the quantisation band on three-level streams, the expectation for quantisation levels and the treatment of
message gaps and of late messages in the hold inference are stated (section 4); the command line of the utility script
(sections 2 and 7); the list of what was looked at (section 10). No level, criterion, variant, selection rule, proxy
or threshold changed.

Code: `src/cantraj/perturb.py`, `src/cantraj/baselines/adapted.py`, `scripts/kdd_utility.py`,
`scripts/kdd_build_val_tune.py`. Tests: `tests/test_perturb.py`, `tests/test_adapted.py`, `tests/test_utility.py`.
Run ids of this experiment start with `kdd_`; the published runs (`icde_v11`, `icde_probe`) are not touched.

## 1. Question

The published sensitivity sweep degrades the released CAN signals (quantisation, sample and hold, offset noise) and
re-runs FIXED attacks. It does not say what a publisher gains, because (a) the sweep stops before the fixed attacks
break, (b) an attacker who knows that the stream was coarsened can adapt, and (c) coarsening also removes what the
data are useful for. This experiment asks, level by level:

1. How many routes do the fixed attacks still recover when the degradation is pushed further?
2. How many does an attacker recover who reads the released stream, works out how it was coarsened, rebuilds the
   signal and re-tunes the decoder on validation drives?
3. What do simple uses of the same released stream (utility proxies computed from CAN alone) still give?

The outcome is descriptive: route recovery of the fixed and of the adapted attacker against retained utility, per level.
It is not a protection threshold and not a guarantee: only the attackers listed here are measured.

## 2. Degradation grid

Operations are those of `cantraj.perturb` (fixed order per signal: noise, quantise, direction only, hold, delay; inputs
only, the reference and the start are untouched). 13 existing levels (those of `scripts/run_icde_probe.sh`) plus
10 new levels = 23 levels, all fixed here. The constants are `adapted.LEVELS` and `adapted.RESERVE_LEVELS`.

| tag | spec | family | operation | status | variant family (variants) |
|---|---|---|---|---|---|
| `sq2` | `steer_quant=2` | steer | quantisation | existing | steer (12) |
| `sq5` | `steer_quant=5` | steer | quantisation | existing | steer (12) |
| `sq10` | `steer_quant=10` | steer | quantisation | existing | steer (12) |
| `sq20` | `steer_quant=20` | steer | quantisation | existing | steer (12) |
| `s1hz` | `steer_hz=1` | steer | sample and hold | existing | steer (12) |
| `s02hz` | `steer_hz=0.2` | steer | sample and hold | existing | steer (12) |
| `sn2` | `steer_noise=2` | steer | offset noise | existing | steer_noise (18) |
| `sn5` | `steer_noise=5` | steer | offset noise | existing | steer_noise (18) |
| `sd05` | `steer_delay=0.5` | steer | time delay | existing | steer (12) |
| `pq1` | `speed_quant=1` | speed | quantisation | existing | speed (12) |
| `pq2` | `speed_quant=2` | speed | quantisation | existing | speed (12) |
| `pq5` | `speed_quant=5` | speed | quantisation | existing | speed (12) |
| `v1hz` | `speed_hz=1` | speed | sample and hold | existing | speed (12) |
| `sq45` | `steer_quant=45` | steer | quantisation | new | steer (12) |
| `sq90` | `steer_quant=90` | steer | quantisation | new | steer (12) |
| `ss10` | `steer_sign=10` | steer | direction only | new | steer (12) |
| `s01hz` | `steer_hz=0.1` | steer | sample and hold | new | steer (12) |
| `s005hz` | `steer_hz=0.05` | steer | sample and hold | new | steer (12) |
| `sn20` | `steer_noise=20` | steer | offset noise | new | steer_noise (18) |
| `pq10` | `speed_quant=10` | speed | quantisation | new | speed (12) |
| `v02hz` | `speed_hz=0.2` | speed | sample and hold | new | speed (12) |
| `v01hz` | `speed_hz=0.1` | speed | sample and hold | new | speed (12) |
| `j1` | `steer_quant=20,speed_quant=5` | joint | joint | new | joint (20) |
| `sn50` | `steer_noise=50` | steer | offset noise | reserve | steer_noise (18) |
| `pq20` | `speed_quant=20` | speed | quantisation | reserve | speed (12) |
| `s002hz` | `steer_hz=0.02` | steer | sample and hold | reserve | steer (12) |

Content of a release. A release consists of the event times, the speed and the steering-wheel angle, and of nothing
else (`perturb.RELEASED_SIGNALS`). Signal group G3 of the benchmark also carries the steering-wheel rate as an optional
column, and no operation of the probe degrades it: left next to a coarsened angle, it would give much of the angle back
by integration. It is not part of a release. No attacker of section 4 reads it (their declared signals are speed and
steering angle, and the beam gives the same output with and without that column; tested). The runs of this experiment
are to hand the methods the released columns only (`perturb_stream(..., release_only=True)`, which drops every column
the probe cannot degrade). That is a change in the runner, which this document does not make; part 2 records that it
was in place for the validation run. Until then the stream handed to a G3 method still carries the untouched rate. A
release that carried a steering rate, or another signal derived from the steering, is a different release and is not
measured here.

Notes on the operations.

* Direction only (`steer_sign=D`): the released steering is 0 when the absolute angle is at most D degrees and otherwise
  +L (left) or -L (right) with the fixed level L = 2 D. For `ss10` the stream takes the values -20, 0 and +20 degrees.
  With this level the release is a three-level quantiser of step 2 D that saturates, so a fixed attack receives the
  conventional bin centre and a reader can recover the dead band as half the level.
* Offset noise (`steer_noise=S`): one Gaussian offset per second of the drive, constant within the second (unchanged
  from the published probe; one release seed).
* Holds: the bins are multiples of the period on the drive time axis. When a window is degraded on its own, as the
  runner does, its first, partial bin holds the first sample of the window, which is more recent than the sample a
  release of the whole drive would hold there; later bins agree with a release of the whole drive. The utility proxies
  degrade whole drives.
* The time delay level `sd05` is a time-misalignment probe and is reported apart, as before; the adapted attacker does
  not try to infer a delay.

Reserve rule. The reserve levels `sn50`, `pq20` and `s002hz` are run on the validation list only. One of them is
added to the evaluation grid only if, on the validation list, the strongest registered level of its operation (`sn20`,
`pq10`, `s005hz`) does not meet the break criterion of section 3. The decision uses validation results only, is taken
before any evaluation run of this experiment and is recorded in part 2. A reserve level that is not added is still
reported as a validation result. No other level is added or dropped on results. A reserve level that is added is passed
to the utility script by its tag (`--promoted-reserve`); the option for all reserve levels (`--with-reserve`) is
refused on the evaluation folds.

## 3. Break criterion (fixed in advance)

An operation is said to break the steering attacks at a level when the route recovery of the best steering attacker
(the best of the fixed filter, the fixed beam and the adapted beam, chosen on validation as in section 5) is no higher
than the route recovery of the speed-only beam on the CLEAN signals, on the same windows. Route recovery is the share
of expected windows whose route is recovered (the `route_ok` rate of the benchmark, failures counted as not recovered).
The criterion is evaluated on the validation list for the reserve rule and on each evaluation fold for the report.
A level that does not meet it is reported as not broken; nothing is concluded beyond the registered levels.

## 4. Attackers

Fixed attacks (unchanged code and parameters, benchmark v1.1): the map particle filter with steering
(`map_pf_steer`, protocol O-M-Hp), the offline beam search with steering (`map_beam_steer`, F-M-Hp) and the speed-only
beam (`map_beam_none`, F-M-Hp).

Adapted attacker (`cantraj.baselines.adapted`, offline, F-M-Hp). It never reads the publisher's spec. From one
released stream it infers (`infer_release`): a quantisation step (common divisor of the gaps between the distinct
released values; the values must be multiples of it); a hold period (fitted to the gaps between the times at which the
value changes, accepted when at least 0.9 of the gaps are whole periods and chance does not explain the fit; a change
seen first after a message gap is late and is set aside, and the fit is seeded with the smallest gap and, when that
fails, with gaps a little above it, so that one message gap or one late message does not switch the inference off);
a three-level steering stream (values -c, 0, +c); piecewise-constant offset noise on steering (the step across the
borders of regular bins is larger than both neighbouring steps at 0.6 of the borders or more; candidate bin lengths
0.5, 1, 2, 5, 10 s). It then rebuilds the signal (`reconstruct_stream`):

* hold: linear interpolation between the first sample of each hold bin (`undo_hold`); a change seen first after a
  message gap is a knot at its own time, and no flat stretch is assumed for bins that fell inside the gap;
* quantisation: knots at the level-crossing times, linear in between, clipped to the released level plus or minus half a
  step; between crossings the released level is approached at the stream's typical crossing slope (`undo_quant`);
* three-level steering: the released direction times a magnitude that depends on the speed, from a table built on
  training drives only (`reports/kdd/steer_sign_table.csv`, 2118 training drives of 206 drivers, 10 speed bins, 6 dead
  bands). A three-level stream comes from a direction-only release or from a quantiser that stayed inside its first
  step; the stream cannot tell which, so the two magnitudes are mixed with posterior weights under equal priors
  (`undo_sign`). The band of the quantisation rule (released level plus or minus half a step) does not apply to a
  three-level stream: when it came from a quantiser that stayed inside its first step, the rebuilt magnitude can lie
  outside that quantiser's band. The direction-only release explains every three-level stream, so its weight is never
  below one half. Everywhere else the band holds (tested);
* offset noise, recon mode 1: a moving average over the bin means that keeps the shape inside each bin, its width
  chosen from the stream (`smooth_bins`); recon mode 2: the jumps at the bin borders are removed, which also takes out
  the slow part of the offsets that a moving average leaves in (`destep_bins`). Mode 2 differs from mode 1 only on
  streams with offset noise and is run on the offset noise levels only.

Expectation, from signal errors on validation windows (no route decoded): the reconstruction of a quantised signal
stayed close to the released stream, and on three-level windows of quantised steering it was further from the original
than the released stream, while the reconstructions of holds and the jump removal moved the stream clearly towards the
original. A gain of the adapted attacker on quantisation levels, if there is one, is therefore expected from the
re-tuned decoder parameters more than from the reconstruction. Whether recon on or off is shown on a level is decided
by the validation selection of section 5, for the level as a whole and not window by window.

A hold found on a quantised signal is undone alone. Per-event speed noise and a time delay are not inferred. The
reconstruction is non-causal (it interpolates between held samples), which is legitimate for an attacker who works on a
released file; no online attacker is adapted. `AdaptedOffline(base, recon)` hands the reconstructed events to the
unchanged beam search; the variant with recon off and default parameters is `map_beam_steer` bit for bit (tested).

Variants (`adapted_variants()`, 28 names; all variants of a level run in one pass over the drives). Steering levels:
recon off or on, three pairs (sigma_heading, sigma_turn), two anchor gains = 12; offset noise levels add recon mode 2 =
18; speed levels: recon off or on, two pairs (sigma_heading, sigma_turn), three pairs (sigma_len_frac, sigma_len_min) = 12;
the joint level: both sets = 20 distinct; speed-only beam: recon off or on = 2.

| name | signals | recon | sigma_heading (deg) | sigma_turn (deg) | anchor gain | sigma_len_frac, sigma_len_min (m) |
|---|---|---|---|---|---|---|
| `adp_beam_r0_h15_g03_l02` | speed and steering | off | 15 | 20 | 0.3 | 0.02, 10 |
| `adp_beam_r0_h15_g06_l02` | speed and steering | off | 15 | 20 | 0.6 | 0.02, 10 |
| `adp_beam_r0_h30_g03_l02` | speed and steering | off | 30 | 40 | 0.3 | 0.02, 10 |
| `adp_beam_r0_h30_g06_l02` | speed and steering | off | 30 | 40 | 0.6 | 0.02, 10 |
| `adp_beam_r0_h45_g03_l02` | speed and steering | off | 45 | 60 | 0.3 | 0.02, 10 |
| `adp_beam_r0_h45_g06_l02` | speed and steering | off | 45 | 60 | 0.6 | 0.02, 10 |
| `adp_beam_r1_h15_g03_l02` | speed and steering | on | 15 | 20 | 0.3 | 0.02, 10 |
| `adp_beam_r1_h15_g06_l02` | speed and steering | on | 15 | 20 | 0.6 | 0.02, 10 |
| `adp_beam_r1_h30_g03_l02` | speed and steering | on | 30 | 40 | 0.3 | 0.02, 10 |
| `adp_beam_r1_h30_g06_l02` | speed and steering | on | 30 | 40 | 0.6 | 0.02, 10 |
| `adp_beam_r1_h45_g03_l02` | speed and steering | on | 45 | 60 | 0.3 | 0.02, 10 |
| `adp_beam_r1_h45_g06_l02` | speed and steering | on | 45 | 60 | 0.6 | 0.02, 10 |
| `adp_beam_r0_h15_g03_l05` | speed and steering | off | 15 | 20 | 0.3 | 0.05, 25 |
| `adp_beam_r0_h15_g03_l10` | speed and steering | off | 15 | 20 | 0.3 | 0.1, 50 |
| `adp_beam_r0_h30_g03_l05` | speed and steering | off | 30 | 40 | 0.3 | 0.05, 25 |
| `adp_beam_r0_h30_g03_l10` | speed and steering | off | 30 | 40 | 0.3 | 0.1, 50 |
| `adp_beam_r1_h15_g03_l05` | speed and steering | on | 15 | 20 | 0.3 | 0.05, 25 |
| `adp_beam_r1_h15_g03_l10` | speed and steering | on | 15 | 20 | 0.3 | 0.1, 50 |
| `adp_beam_r1_h30_g03_l05` | speed and steering | on | 30 | 40 | 0.3 | 0.05, 25 |
| `adp_beam_r1_h30_g03_l10` | speed and steering | on | 30 | 40 | 0.3 | 0.1, 50 |
| `adp_beam_r2_h15_g03_l02` | speed and steering | on, jump removal | 15 | 20 | 0.3 | 0.02, 10 |
| `adp_beam_r2_h15_g06_l02` | speed and steering | on, jump removal | 15 | 20 | 0.6 | 0.02, 10 |
| `adp_beam_r2_h30_g03_l02` | speed and steering | on, jump removal | 30 | 40 | 0.3 | 0.02, 10 |
| `adp_beam_r2_h30_g06_l02` | speed and steering | on, jump removal | 30 | 40 | 0.6 | 0.02, 10 |
| `adp_beam_r2_h45_g03_l02` | speed and steering | on, jump removal | 45 | 60 | 0.3 | 0.02, 10 |
| `adp_beam_r2_h45_g06_l02` | speed and steering | on, jump removal | 45 | 60 | 0.6 | 0.02, 10 |
| `adp_beam_none_r0` | speed only | off | | | | |
| `adp_beam_none_r1` | speed only | on | | | | |

All other parameters of the beam search keep their published values. The constants of the inference and of the
reconstruction are listed at the top of `adapted.py`.

## 5. Selection rule

For every level, the attacker SHOWN is the one with the highest VALIDATION route recovery among five candidates:

1. the fixed filter (`map_pf_steer`);
2. the fixed beam (`map_beam_steer`, the same as `adp_beam_r0_h15_g03_l02`);
3. the adapted beam: the variant of the level's family with the highest validation route recovery;
4. the fixed speed-only beam (`map_beam_none`, the same as `adp_beam_none_r0`);
5. the adapted speed-only beam (`adp_beam_none_r1`).

Key, as in `scripts/icde_val_select.py`: route recovery, then path recall at 50 m, then median ADE (failures count
as not recovered and as an infinite error); ties keep the order of the list above. Steering levels leave the speed-only
beam unchanged, so candidates 4 and 5 are the clean speed-only rows there. The choice is made once, on the validation
list of section 6, and frozen in part 2. Nothing is chosen, tuned or re-ranked on `test` or `few_shot_heldout`: each
evaluation fold is run with the frozen choice. The fixed attacks are reported for every level next to the shown
attacker, so that the gain from adapting is visible and can also be zero.

## 6. Tuning list

`manifests/kdd_val_tune.csv`, written by `scripts/kdd_build_val_tune.py`: one eligible, map-ok five-minute window per
validation drive, at the position int(sha256("kdd_val_tune_v1|<driver>/<drive>"), 16) mod (number of such windows of
the drive). 610 windows, 610 drives, 43 drivers (`reports/kdd/tables/val_tune_counts.csv`, which also holds the full
sha256 of the file; first 12 digits `ff6b51406d37`). No output of any method was consulted. In
`manifests/split_drives.csv` no validation driver has a drive in `test` or `few_shot_heldout`.

## 7. Utility proxies (thresholds fixed in advance)

`scripts/kdd_utility.py --evaluation`, whole drives of the two evaluation folds, native event tables only (no reference
position, no map; event times, speed and steering-wheel angle, the content of a release). The script reads an
evaluation fold only with that flag, a call without arguments stops with a message, and only the complete evaluation
run writes the registered output. For every level the original stream is compared with the released stream and with
the released stream after `reconstruct_stream` (on offset noise levels also after the jump removal). Signals are read
on a 10 Hz grid (last event at or before each grid time).

| proxy | definition | value |
|---|---|---|
| `trip_distance` | integral of the speed; drives of at least 100 m | 1 - relative error, mean over drives |
| `harsh_brake_3.0_f1`, `harsh_brake_2.0_f1`, `harsh_accel_2.5_f1` | acceleration = central difference of the speed over 1 s; an event is a run of at least 0.3 s; `harsh_brake_3.0_f1`: acceleration at or below -3 m/s2; `harsh_brake_2.0_f1`: acceleration at or below -2 m/s2; `harsh_accel_2.5_f1`: acceleration at or above +2.5 m/s2; events matched one to one within 3 s | F1 pooled over drives |
| `time_above_13.9`, `time_above_25`, `time_above_31.3` | share of the time with speed above 13.9, 25, 31.3 m/s | 1 - absolute difference of the shares, mean over drives |
| `turn_f1`, `turn_count` | heading from speed and steering as in `map_beam.integrate_can` (nominal wheelbase and steering ratio); a turn is a heading change of more than 45 degrees within 10 s; turns matched within 5 s, same direction | F1 pooled over drives; 1 - relative difference of the count, mean over drives with a turn |
| `steer_reversal_rate` | reversals per minute while the speed is above 5 m/s: angle low-pass filtered at 0.6 Hz, a reversal is a swing of at least 3 degrees between stationary points; drives with at least 1 min above that speed and one reversal | 1 - relative error, mean over drives |

Every value is a retention between 0 and 1 (1 = the released stream gives what the original gives; relative errors
above 1 give 0). A drive on which a proxy is not defined is left out of that proxy only; the rule looks at the original
stream alone. Output: `reports/kdd/tables/utility_levels.csv` (level, family, proxy, variant released or reconstructed,
fold, value, driver-clustered interval, number of drives; on offset noise levels a third variant,
`reconstructed_jump_removal`). The level `clean` is written as a check (retention 1).

Primary proxy per panel, fixed here: `steer_reversal_rate` for the steering levels and `harsh_brake_3.0_f1` (harsh braking at
or below -3.0 m/s2) for the speed levels; the joint level is shown with both. The other proxies are reported in full in
the appendix table.

The proxies are stand-ins for uses of the data. They are not measures of those uses, they are not validated against any
downstream task here, and they are not combined into one score.

## 8. Statistics

* Route recovery, path recall and median ADE: the failure-aware statistics of the published tables
  (`scripts/icde_tables.py`, functions imported, not run): an expected window without output is a failure; intervals
  from 1000 resamples of drivers (seed of `cantraj.stats`).
* Adapted against fixed: paired difference of route recovery on the common windows of a level, with a driver-clustered
  interval. An interval that includes zero is reported as no clear evidence of a difference.
* Utility: pooled F1 = ratio of sums over drives; other proxies = mean over drives; 95% percentile intervals from
  1000 resamples of drivers.
* The two evaluation folds are reported separately (the utility table also carries a pooled row, fold `both`).

## 9. Reporting commitments

* Every registered level is reported, for the fixed attacks and for the shown attacker, whatever the outcome; the
  validation selection table is released with the results.
* No significance claims are made across the grid: the 23 levels are described one by one with their intervals and
  are not corrected for multiple comparisons.
* Findings are observational. A lower route recovery at a level is reported as what these attackers recovered at that
  level, not as a property of the operation and not as protection against other attackers.
* The utility proxies are proxies and are not combined into one score; privacy against utility is drawn per panel with
  the primary proxy of that panel.
* This experiment was designed after the main test results of the benchmark (run `icde_v11`) and of the fixed-attack
  sweep (run `icde_probe`) were known. The grid, the break criterion, the attackers, the selection rule and the proxies
  were fixed in this document before any validation or test run of the experiment.
* Failures stay in the denominators; no window is dropped by model error.

## 10. What was looked at before this registration

* Synthetic streams (the tests).
* Native event tables (speed and steering only; no reference position, no map, no attack) of validation drives, to set
  the constants of the inference and of the reconstruction in `adapted.py`: the tolerance of the hold fit, the offset
  noise test, the way the released level is approached between quantisation crossings, the treatment of three-level
  streams, and the window of the jump removal. The quantities compared were signal errors of the reconstruction
  against the original stream; no route was decoded.
* The direction table was built from training drives only.
* A smoke test of `scripts/kdd_utility.py` on 20 validation drives (written to a scratch file, not to the report).
* In the revision of 2026-12-01 (and, according to its report, in the review of the building blocks that preceded
  it): the 610 windows of the tuning list, native event tables only (speed, steering-wheel angle and, in the revision,
  the steering-wheel rate, to size the point of section 2). The
  quantities were the share of windows on which the release operation is inferred, whether the reconstruction stays
  inside the quantisation band, and signal errors against the original stream, for the released stream, the
  reconstructions and an integration of the rate. No route was decoded. Two changes to the hold inference came out
  of this. The treatment of message gaps (inference and `undo_hold`) was written on synthetic streams, since the 610
  windows contain no message gap, and then checked on the whole validation drives that have one. The additional seeds
  of the period fit were added after timing statistics of these windows showed that a single late message stopped the
  fit on some of them; on the 610 windows every result that changed is a hold that is now inferred, and no hold is
  inferred on a signal that was not held.
* No drive of `test` or `few_shot_heldout` was read by the code of this experiment, and no attack was run on any
  degraded stream of the new levels.

## 11. Validation results and frozen values

Written 2026-12-09 12:22 EST (output of `date`), after the freeze and before any evaluation run of E2: run id
`kdd_defense` does not exist (no prediction directory). Validation chain `scripts/run_kdd_defense_val.sh`, run id
`kdd_defense_val`, 2026-12-08 10:37 to 2026-12-09 08:44 EST, 64 passes, every step rc 0 (log
`logs/kdd_defense_val.log`; memory gate 8 GB, 3 workers). Validation list `manifests/kdd_val_tune.csv`: 610 windows
of 43 drivers, all expected. Table `reports/kdd/tables/defense_val_selection.csv` (507 rows, sha256
dafa63dddb668e2b7e2251da4c5db60cebbec063a8cd0b0965b4358f97c07ac3). Route recovered in points with driver-clustered 95 % intervals; the lead recomputed nine of the
shares below from the scorer's per-window outcomes (`<bench>/scores/kdd_defense_val/*/*.episodes.parquet`): identical.

- Clean signals: fixed filter 79.18 [75.59, 85.60], fixed beam 81.31 [76.79, 87.44], speed-only beam 22.30
  [18.35, 30.94]; the adapted speed-only beam equals the fixed one on the clean signals.
- Break criterion (section 3): NOT met at any of the 26 levels on the validation list. The best steering attacker
  minus the clean speed-only beam is above zero with an interval above zero at every level; the smallest margins are
  the reserve levels s002hz (+20.66 [+14.94, +28.71]) and pq20 (+21.48 [+15.37, +30.79]) and the registered level
  s005hz (+28.85 [+20.89, +34.27]).
- Reserve rule (section 2): the strongest registered level of each operation (sn20, pq10, s005hz) does not meet the
  break criterion, so all three reserve levels (sn50, pq20, s002hz) are added to the evaluation grid.
- Adapted beam minus fixed beam (the variant chosen on validation for the level): interval above zero on ss10 (+12.62
  [+8.66, +15.89]), s01hz (+6.72), s005hz (+4.75), v02hz (+7.05), v01hz (+10.66), pq1 (+1.64), v1hz (+1.48), pq10
  (+1.80), and the reserve levels sn50 (+36.89 [+27.86, +54.10]), pq20 (+4.43) and s002hz (+4.43); no clear evidence
  of a difference on the other levels; on sq2, sq5, sq10, s1hz, s02hz, sn2, sn5, sd05, sq45 and sq90 the selection key
  picked the fixed beam's own parameters (difference exactly zero).
- Attacker shown per level (section 5): the fixed beam on sq2, sq5, sq10, s1hz, s02hz, sn2, sn5, sd05 and sq90; the
  fixed filter on sq45; the adapted beam on sq20, pq1, pq2, pq5, v1hz, ss10, s01hz, s005hz, sn20, pq10, v02hz,
  v01hz, j1, sn50, pq20 and s002hz (the variant of each is in the frozen file).

Frozen values: `reports/kdd/defense_frozen.json`, written 2026-12-09 12:22:02 EST by
`scripts/kdd_defense_tables.py --val --run kdd_defense_val --tune-list manifests/kdd_val_tune.csv --write-frozen`
(sha256 e7f00741e7feb26ba89ea12f62530630f9d55861888032714d083e0b13208bf7; it records the sha256 of the selection
table, the tuning list and the direction table): the 26 evaluation levels (the 23 registered levels and the three
promoted reserve levels), the attacker shown and the adapted variant of each. Nothing else changes. The evaluation
chain runs as `FILTER_CHECK="sq20 pq5" GATE_MB=8000 WORKERS=3 scripts/run_kdd_defense.sh` (15.2, section 16), and the
utility table is computed with `scripts/kdd_utility.py --evaluation --promoted-reserve sn50 pq20 s002hz`.

## 12. Deviations (append only)

(none)

## 13. Part 1 addendum (operational)

Written 2026-12-01 21:35 EST (output of the `date` command), before any validation or test run of this experiment and
before any score of this experiment existed. It records how the runs and the tables are carried out. No level,
criterion, variant, selection rule, proxy or threshold changed.

13.1 Run ids, chains and scripts. Validation: run `kdd_defense_val`, chain `scripts/run_kdd_defense_val.sh` (fold `val`
only, the windows of `manifests/kdd_val_tune.csv`). Evaluation: run `kdd_defense`, chain `scripts/run_kdd_defense.sh`
(folds `test` and `few_shot_heldout`). Tables: `scripts/kdd_defense_tables.py`, tests `tests/test_defense_tables.py`.
Both chains take their list of passes from the tables script, so the stems they write are the stems the tables read:
`<baseline>_<tag>__<group>`, with the tag `clean` for a release on which nothing is degraded. The validation chain runs
the clean level, then the 10 new levels, the 3 reserve levels and the 13 existing levels, and scores after the clean
level, after the new and reserve levels and at the end. After the second scoring it prints the break criterion and
the reserve rule for the new and reserve levels from a partial table that is kept with the logs and is not a report.

13.2 Content of a release in the runner. The runner now has the flag `--release-only` (`scripts/run_baseline.py`): the
method receives the event times, the speed and the steering-wheel angle, degraded by the spec of the level, and no
other column. Every call of both chains uses it: every level, the clean level, the fixed filter, the fixed beam, the
adapted variants and the speed-only beam. This is the change in the runner that section 2 announces. The tables script
reads the metadata the runner writes with every part and treats a part that was not written with the flag, or that
carries another spec than its level, as incomplete (13.6).

13.3 Rows of the validation run. Clean level: the fixed beam (`adp_beam_r0_h15_g03_l02`) and the fixed filter in G3,
the two speed-only variants in G1. Every level of the grid and every reserve level: the G3 variants of the level's
family in one pass (F-M-Hp), the fixed filter (O-M-Hp) and, on speed and joint levels, the two speed-only variants in
G1 (F-M-Hp). The clean rows of the speed-only beam are candidates 4 and 5 on steering levels and the reference of the
break criterion.

13.4 Windows of the selection. The scores of the validation run are restricted episode by episode to the windows of
the tuning list (`scripts/icde_val_select.py` restricts by drive; here the list holds one window per drive, so the
restriction is by window). The expected windows are the listed windows that are eligible, pass the unchanged map rule
(`manifests/episode_map_v11.parquet`) and have speed and steering valid: the 610 listed windows of 43 drivers (counts
from the manifests). Every row of a level has the same expected windows, which is what "on the same windows" in
section 3 asks for. On the validation fold and on the two evaluation folds the windows with a valid speed and the
windows with a valid speed and steering are the same windows (checked on the manifests).

13.5 How the script applies sections 2, 3 and 5.
* Key: route recovery, then path recall at 50 m, then median ADE, compared exactly, from the failure-aware summary of
  `scripts/icde_tables.py` (an expected window without output is not recovered and has an infinite error).
* Ties among the five candidates keep the order of the list of section 5. Section 5 names no order inside candidate 3;
  the script keeps the order of the variant table of section 4 (the first row among variants with the same key). Its
  first row is the fixed beam, so a variant whose key only equals the key of the fixed beam is not shown as a gain.
* Break criterion: the best steering attacker is the first of candidates 1 to 3 by the same key on the validation
  list. It is frozen with the level and is evaluated on each evaluation fold without being chosen again. The
  reference is the fixed speed-only beam on the clean release, on the same windows. "No higher than" is read as lower
  than or equal.
* Reserve rule: `sn50` follows `sn20`, `pq20` follows `pq10`, `s002hz` follows `s005hz`.
* Paired differences (adapted minus fixed beam, shown attacker minus clean speed-only beam): mean of the per-window
  differences of route recovered on the windows both rows expect, failures counted as not recovered, with an interval
  from 1000 resamples of drivers, as in the published sweep table.

13.6 Completeness rule. A window is attempted for a stem when the runner wrote a prediction for it or recorded it in
its timing or skipped file. An attempted window without a prediction is a failure of the method and stays in every
denominator. The following are not failures and are never counted as failures in silence: a window the runner never
attempted (a chain step that was killed or did not run, a drive that could not be loaded), a prediction that was not
scored, a part that is still a partial flush, a row without any file, and a part that is not what its level needs
(13.2). Such rows are listed and no table is written; a flag writes a table in which they are marked, for inspection
only. The frozen file `reports/kdd/defense_frozen.json` is written only from complete rows of the whole grid and of
the registered tuning list (first 12 digits of its sha256 as in section 6), and an existing frozen file is never
overwritten. It holds, per level, the adapted variant, the attacker shown (name, protocol, signal group), the best
steering attacker, and whether a reserve level is added to the evaluation grid; it also holds the sha256 of the
direction table.

13.7 Windows of the evaluation. All eligible five-minute windows of `test` and `few_shot_heldout` that pass the map
rule, which are the windows of the published sweep (run `icde_probe`): 1917 and 1959 windows (counts from the
manifests). As a second population the same rows are reported on the one-window-per-drive cohort
`manifests/icde_agent_cohort.csv` (268 and 391 windows). Nothing is chosen on either population, and the two folds are
reported separately.

13.8 Rows of the evaluation run. The evaluation chain does not start without the frozen file, and it stops before its
first step when the file does not fit the registered grid or when the direction table is not the one of the validation
run. Clean level as in 13.3. Every evaluation level (the 23 registered levels and the reserve levels that the reserve
rule adds): one G3 pass with the fixed beam and the frozen adapted variant of the level (one method when they are the
same), and the two speed-only variants on speed and joint levels. The fixed filter is run on the 10 new levels and on
added reserve levels.

13.9 Reuse of the published sweep and identity check. For the 13 existing levels the rows of the fixed filter are read
from run `icde_probe` and are not run again. Those rows were computed on a stream that still carried the steering-wheel
rate, a column the filter does not read (section 2). The fixed beam is run again from a release on every level, and
the tables script compares, for each of the 13 existing levels and on the same windows, the predictions of
`adp_beam_r0_h15_g03_l02_<tag>` in run `kdd_defense` with the published predictions of `map_beam_steer_<tag>` in run
`icde_probe`: the same rows and a maximum absolute difference of exactly 0.0. The same comparison is made for the
speed-only beam on the four existing speed levels. This is the check that a release without the steering-wheel rate,
and the wrapper of the adapted attacker, leave the fixed attack unchanged. The evaluation chain makes the comparison
after its first existing level and stops when it fails. A comparison that fails is reported, and no table is written
unless a flag asks for a marked table. The filter can be run again on named existing levels for the same comparison;
this is optional and adds no row to the tables.

13.10 Tables. `reports/kdd/tables/defense_val_selection.csv` (validation: every level, every variant and candidate,
the key, the rank, the choice, the break criterion, the reserve rule), `defense_identity.csv` (13.9),
`defense_w05.csv` (per population, level and fold: fixed filter, fixed beam, adapted beam, shown attacker, speed-only
beam on the clean and on the released stream, steering beam on the clean stream) and `privacy_utility.csv`
(`defense_w05.csv` joined with `utility_levels.csv` on the primary proxy of the panel, section 7). Statistics as in
section 8: the functions of `scripts/icde_tables.py` and `cantraj.stats` are imported, not written again.

13.11 What existed when this addendum was written. A smoke run of the runner (run id `kdd_smoke_e2`, decoded today
between 20:53 and 21:03 according to its files): the first 8 windows of the tuning list, the clean level and the
existing levels `sq20` and `pq5`, with `--release-only`. The work log reports its return code and its run time. No
score of it existed when this addendum was written. It is scored afterwards only to test that the tables script reads
the files of the runner; its numbers are not used for any choice and are not reported. The prediction directories of
the bench hold no other run of this experiment: none on a degraded stream of the new or reserve levels, and none on
`test` or `few_shot_heldout`.

## 14. Corrections and operational changes after the review of the chain scripts and the tables script

Written 2026-12-07 08:00 EST (output of the `date` command), before any prediction or score of run `kdd_defense_val` or
`kdd_defense` existed. Section 13 is not edited; this note records what changed since it was written. No level,
criterion, variant, selection rule, proxy or threshold changed.

14.1 Correction to the first sentence of section 13. "Before any validation or test run of this experiment" refers to
the chain runs `kdd_defense_val` and `kdd_defense`. The smoke run `kdd_smoke_e2` of 13.11 (the first 8 windows of the
tuning list, levels `clean`, `sq20` and `pq5`, decoded 2026-12-01 between 20:53 and 21:03) existed before section 13
was written. It was scored at 21:37, after section 13, only to test the wiring of the tables script; its numbers are
not used for any choice and are not reported.

14.2 Comparison with the published sweep (13.9). The evaluation chain makes the comparison twice before the new levels:
after its first existing level, and again after all 13 existing levels (the fixed beam on each, the speed-only beam on
the four existing speed levels, the filter where it was run again). It stops when a row is not identical or when the
comparison stops with an error. A pass that is not finished (a step that failed or was killed) is compared on the
predictions it has written: a difference there stops the chain; otherwise the comparison is reported as not finished,
the chain goes on, and the pass resumes when the chain is started again. The tables script always makes the
comparison (no option leaves it out) and writes no table to `reports/kdd/tables` until every comparison is identical.

14.3 Flagged tables and the frozen file (13.6). A table written with the flag for incomplete rows, or for a subset of
the levels, goes to a directory other than `reports/kdd/tables`. The frozen file also records the run id and the
sha256 of the selection table it was written from. A frozen file that names another run than `kdd_defense_val` or
another tuning list than the registered one is refused wherever it is read.

14.4 Interval of the median ADE (section 8). The bounds are those of the published tables (interpolated percentiles of
the driver resamples). When such a bound is undefined because it falls between infinite resampled medians, which
happens when close to half of the windows have no output, the nearest-rank bound of the same resamples
(`cantraj.stats.seed_median`) is reported in its place (a resampled median or +inf). A bound that is defined keeps its
published value.

## 15. Decisions of the lead before the validation chain

Written 2026-12-07 08:42 EST (output of the `date` command), before any prediction or score of run `kdd_defense_val` or
`kdd_defense` existed. Sections 1 to 14 are not edited. These choices close the items that the reviews of sections 13
and 14 left open; none of them changes a level, criterion, variant, selection rule, proxy or threshold.

15.1 Ties inside candidate 3 (section 5). An exact tie on the whole key is broken by the row order of the variant
table of section 4, the fixed beam first, as 13.5 states, and not by the order of `variants_for_level`.

15.2 Fixed filter on the existing levels (13.9). The evaluation chain runs with `FILTER_CHECK="sq20 pq5"`: the filter
is run again on these two existing levels and compared with the published rows before the new levels, and a
difference stops the chain. The filter rows of the other existing levels are taken from the published sweep.
The fixed filter is the benchmark v1.1 filter, whose per-edge advance is described in amendment A2 of the start-prior
registration (`prereg_E1_start_prior.md`); the adapted attacker builds on the beam and does not use it. If the
benchmark filter rows are run again with the vectorised advance (a decision of the data owner, informed by amendment
A11 of that registration), the fixed-filter rows of this experiment are run again with them, and a dated note here
records it before the evaluation chain starts.

15.3 Interval of the median ADE: as 14.4 (the published bound where it is defined, the nearest-rank bound of the same
resamples where it is not).

15.4 The comparison steps of 14.2, the rules of 14.3 and the operational choices of section 13 are confirmed as
written.

15.5 Resumed passes. The runner marks a pass as finished only when it writes predictions, so a pass that was resumed
after an interruption and whose remaining windows all fail keeps the mark of a partial pass, and the tables report it
as incomplete. If that happens, the pass is run again from the start with the same flags, and the work log records it.

## 16. Decision of the data owner on the benchmark filter rows (written 2026-12-07 13:16 EST, output of `date`; no run of E2 exists)

The data owner decided on 2026-12-07, after the A11 measurement of the start-prior registration (validation fold only:
in the configuration of the main-board filter row, the vectorised advance minus the per-edge advance is +1.1 points of
route recovery [-0.4, +3.1], no clear evidence of a difference), to keep the benchmark v1.1 filter rows with the
per-edge advance and to describe that behaviour in the paper. The contingency of 15.2 therefore does not apply: the
fixed filter of this experiment stays the benchmark v1.1 filter (per-edge advance), and `FILTER_CHECK="sq20 pq5"`
compares the rerun with the published rows as written.
