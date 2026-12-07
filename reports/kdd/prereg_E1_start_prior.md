# Pre-registration, experiment E1: start-position prior for the map decoders

Part 1. Written on 2026-12-01 13:48 EST (output of the `date` command), before any validation run of the new mode and
before any run of the new mode on the evaluation folds.

Amended on 2026-12-01 17:38 EST (section 16, after an independent review), still before any validation run and before any run of
the new mode on the evaluation folds. Amended again on 2026-12-01 20:53 EST (section 17, by the lead), also before any
validation run. The original sentences are kept; bracketed pointers mark what an amendment
replaces.

**Timing statement.** This experiment was designed after the main test results of benchmark v1.1 (run `icde_v11`) were
known. It is a post hoc extension, not part of the frozen main board. What is fixed in advance is everything below:
the threat model, the radii, the centre rule, the decoders and their parameters, the selection rules that use the
validation fold only, the metrics, the outcomes and the statistics.

A smoke test of about ten validation windows (run id `kdd_smoke`) follows this part. It measures run time, memory and
the particle count. Its accuracy numbers are not used to choose any parameter.

## 1. Question and threat model

The benchmark gives every method the exact start position p0. E1 asks how well the map decoders still recover the
route when the start is known only up to a disc.

- The method is given a disc of radius R that contains the true start, and the same CAN signals and road map as before.
- For R above 0 the method is given no start heading.
- The method is never given p0, the offset of p0 from the disc centre, or anything computed from them.
- R = 0 is the existing exact-start task, run with the unchanged code. The R = 0 comparison rows use the
  heading-unknown protocols, so that the comparison isolates the position prior.

## 2. Radii

R = 0 (exact start), 250 m, 1 km, 2.5 km, 5 km.

## 3. Centre rule and seed string

One unit offset per drive: u = sqrt(U1) * (cos 2 pi U2, sin 2 pi U2), with U1 and U2 the first two uniform draws of
`episode_rng("<driver>/<drive>", "start_prior")` (`src/cantraj/perturb.py`, SHA-256 of the string, first 8 bytes as the
seed). The disc centre of a window is c_R = p0 + R * u in the window's local frame.

Consequences: the true start is uniformly distributed in the disc; the discs of one drive are nested across R; every
window of a drive, in both cohorts, uses the same u, so radii can be compared on the same windows.

## 4. What the method receives

Everything is a function of the centre c only (`src/cantraj/startprior.py`):

- the method frame is the local frame centred on c; the initialisation holds c as its position, no heading, and R;
- the predictions are produced in that frame and converted to the window frame before they are written, so the
  prediction files and the scorer are unchanged;
- initial states lie on every visible directed road edge within R + 50 m of c (50 m is the start search radius of
  the exact-start decoders).

Known limit of the implementation, stated for completeness: the road graph of a drive is shared by its windows and is
built as for the exact-start runs (the unchanged tile union plus the tiles around the centres). Its internal edge
numbering and the floating-point rounding of its internal frame therefore depend on the drive. The decoders reach the
graph only through the centre-frame view.

[Added 2026-12-01 17:38 EST: the paragraph above is superseded by amendment A1 in section 16. The graph is now built per
window from the centre alone.]

Note added 2026-12-01 14:20 EST, after the smoke test and before any validation run. No rule is changed; the
note states a consequence of the 50 m margin that was found by reading `manifests/episode_map_v11.parquet` (column
`start_edge_dist_m`), not from any result. Some cohort windows start farther than 50 m from the nearest mapped
drivable edge; the exact-start decoders widen their start search up to 400 m for them. Under the prior, the first
mapped road of such a window can lie outside the R + 50 m disc, and a disc that holds no visible road makes the
decoder fail (no output). These windows stay in the denominator and are counted in the no-output column.

## 5. Visible-map rule

Unchanged radius rule: the visible tiles are the 0.25 degree tiles that intersect the disc of radius
min(r(D), 60 km) around c, with r(D) = 5 km + 40 m/s * D and D the window duration. An edge is visible when at least
one of its end nodes lies in a visible tile. Because r(D) starts at 5 km, the true route stays inside the visible
region for every radius used here.

## 6. Absent-tile rule

If the disc around c needs a tile that map version 2 does not have, the window runs with the tiles that are present.
It is listed in `preds/<run>/start_prior_absent_tiles.csv` and it stays in the denominator of every statistic.

The set of windows is the same for every radius: the cohort windows that pass the v1.1 map rule for the exact start.

## 7. Decoders and fixed parameters

| Row | Registry name | Signals | Protocol | Radii |
|---|---|---|---|---|
| Map particle filter, online read-out | `map_pf_steer` | speed, steering (G3) | O-M-Hm | 0, 250, 1000, 2500, 5000 |
| Map particle filter, lineage read-out | `map_pf_steer_lineage` | speed, steering (G3) | F-M-Hm | 0, 250, 1000, 2500, 5000 |
| Speed-only filter, lineage read-out | `map_pf_none_lineage` | speed (G1) | F-M-Hm | 0, 250, 1000 |
| Map beam search | `map_beam_steer` | speed, steering (G3) | F-M-Hm | 0, 250 |

Fixed for every row: all decoder parameters of benchmark v1.1 (motion noise, turn and heading likelihoods, 10 Hz tick,
resampling rule, beam scores), filter seed 0.

Fixed for the filter rows with R above 0:

- particle count N = clip(ceil(L * ppm), 2000, n_max), with L the directed road length inside the disc of radius
  R + 50 m, ppm = 1 / spacing, floor 2000 (the particle count of the exact-start filter) and n_max = 400000;
- particles are placed by systematic sampling along the concatenated in-disc road length, so both directions of a
  two-way road are present; heading = edge bearing plus the 3 degree jitter of the exact-start filter; uniform weights;
- the vectorised advance (`vec=1`): the same proposal distribution as the per-edge loop of the exact-start filter,
  another random stream; [Added 2026-12-01 17:38 EST: corrected by amendment A2. The two advances share the successor
  proposal of one node crossing, but they do not have the same distribution.]
- the lineage read-out stores its history in 32-bit arrays and prunes dead lineages; pruning does not change the output.

Shrink rule (option `shrink=1`, decided on validation, section 8): at every resampling step, after systematic
resampling, at most 10 particles are kept per occupied 10 m road bin (a random subset) and share the bin's resampled
mass equally; the particle count never falls below 2000 (when thinning would go below it, a plain systematic resample
to 2000 particles is taken instead). [Added 2026-12-01 17:38 EST: see amendment A3 for a measured property of this rule.]

Beam row at R = 250 m: one hypothesis per (edge, 10 m merge bin) inside the disc, equal scores, heading = edge bearing;
beam width = max(200, number of initial hypotheses). No random numbers.

## 8. Choices made on the validation fold only

Validation windows: every window of `manifests/icde_agent_val.csv` (610 rows, fold val), run id `kdd_dev`. Nothing is
tuned on the test or few-shot folds.

1. **Spacing grid and saturation rule.** Lineage read-out at R = 1 km with spacing 20 m, 10 m and 5 m (ppm 0.05, 0.1,
   0.2), shrink off. Choose the coarsest spacing for which halving it changes the validation route-recovered share by
   less than 1 point (absolute paired difference on the same windows): 20 m if |share(20) - share(10)| is below 1
   point; otherwise 10 m if |share(10) - share(5)| is below 1 point; otherwise 5 m, with the statement that saturation
   was not shown. The chosen spacing is used for every radius.
2. **Shrink.** At R = 1 km and 10 m spacing, shrink on against shrink off. Shrink is used in the evaluation runs
   only if the absolute paired difference in route-recovered share is below 1 point; otherwise it stays off.
3. **Vectorised advance.** At the exact start, lineage read-out with the vectorised advance against the unchanged
   per-edge advance. Expected: an absolute paired difference in route-recovered share below 1 point. A larger
   difference stops the experiment until it is explained, and is recorded under Deviations.
4. **Cost pilot.** The first 120 validation windows at R = 5 km under `/usr/bin/time -v`, with the spacing and the
   shrink setting chosen in steps 1 and 2 (the chain script runs it with 10 m spacing and shrink on; it is rerun if
   the chosen values differ). Limits: at most 60 s per five-minute window (median) and at most 3.5 GB peak memory per
   process. If a limit is not met, the fallbacks are, in this order and each recorded under Deviations: n_max = 200000
   for R = 5 km; then R = 5 km on the five-minute cohort only.

[Added 2026-12-01 17:38 EST: rule 1 is unchanged. Rule 2 and rule 4 are extended by amendment A3 (shrink is also validated at
5 km on the pilot windows). Rule 3 is read as stated in amendment A2. Every rule is reported with its paired interval
and a seed-to-seed noise floor, amendment A5.]

## 9. Cap rule

A window whose ceil(L * ppm) exceeds n_max runs with n_max particles, evenly spaced. It is flagged (`capped` in
`<stem>.part<k>.startprior.csv`), the number of capped windows is reported per radius, and it is never dropped.

## 10. Evaluation cohorts

- Five-minute cohort: every window of `manifests/icde_agent_cohort.csv` (659 rows: the first five-minute window of a
  drive; folds test and few_shot_heldout).
- Fifteen-minute cohort: every window of `manifests/cohort_v11_episodes.csv` (426 rows, fifteen-minute windows, the
  same two folds).

Run id `kdd_start`. Both folds are reported separately and pooled.

## 11. Metric definitions

All metrics are computed per window from the Top-1 prediction at the 1 Hz reference seconds. A window without any
output counts as not recovered, not within any radius and never locked. A missing prediction at a reference second
counts as outside every radius.

- **Route recovered**: at least 80% of the reference path length lies within 50 m of the predicted path (the
  `route_ok` rule of the benchmark scorer, `src/cantraj/metrics.py`).
- **Start within 100 m** (`start_within_100`, `start_err_m`): error at the first reference second, at most 100 m.
- **End within 100 m, end within 500 m**: error at the last reference second.
- **Lock time** (`lock100_s`, `lock50_s`): the first reference second from which the error stays within 100 m (50 m)
  until the window ends; infinite if the window ends outside the radius.
- **Acquisition time** (`acq100_s`): the first reference second that starts 30 consecutive reference seconds within
  100 m; infinite if there is none. [Added 2026-12-01 17:38 EST: the hold is 30 consecutive reference points, amendment A6.]
- **No output**: the share of windows without a prediction.

Lock and acquisition times are computed outside the scorer (`src/cantraj/lockmetrics.py`); the scorer and its recorded
hash are unchanged.

## 12. Outcomes

Primary:

1. Five-minute cohort, lineage read-out with steering: route-recovered share and start-within-100 m share at each
   radius, and their paired differences against R = 0 (eight comparisons). [Added 2026-12-01 20:53 EST: the R = 0 row
   of these comparisons is the exact start with the vectorised advance, amendment A9.]
2. Fifteen-minute cohort, online read-out with steering: share of windows locked by time t (`lock100_s` at most t),
   as a curve over t for each radius.

Secondary (reported in full, exploratory): the online read-out at five minutes; end within 100 m and 500 m; lock50 and
acquisition curves; the lineage read-out on the fifteen-minute cohort; the speed-only filter at 0, 250 and 1000 m; the
beam at 250 m against the lineage read-out at 250 m; the number of capped windows and of windows with absent tiles.

## 13. Strata (five-minute cohort, lineage read-out, exploratory)

- Turn count of the reference path (heading changes above 45 degrees within 10 s, `turn_times` of
  `scripts/paper_curves.py`): 0 to 1, 2 to 3, 4 or more.
- Road density around the start (`nodes_per_km2` of `manifests/episode_density_v11.parquet`): tertiles over the cohort.
- Directed road length inside the disc (km, from the runner's side file): tertiles within each radius.

The strata are defined from the reference path and the map only, never from a method's error.

## 14. Statistics

- Shares: mean over windows with a 95% percentile interval from 1000 bootstrap resamples of drivers
  (`cantraj.stats.mean_ci`, seed 20261028). Failures are in the denominator.
- Lock and acquisition times: median with failures as infinite (`cantraj.stats.median_inf`), same bootstrap.
  [Added 2026-12-01 17:38 EST: the interval bounds are taken by nearest rank, amendment A4.]
- Paired differences against R = 0 on the same windows: mean difference of the per-window indicators with a
  driver-clustered interval (`cantraj.stats.paired`).
- An interval that includes zero is reported as no clear evidence of a difference. No correction for multiple
  comparisons is applied; the eight primary comparisons are named above and everything else is exploratory.
- The findings are observational. They describe these decoders on these windows and are not a bound on what any
  method could recover.
- Seed variability: the filter seed is 0 in every row. Additional seeds, if run, are reported as a sensitivity
  analysis and do not replace the seed 0 rows.

## 15. Outputs

`reports/kdd/tables/start_prior_w05.csv`, `start_prior_w15.csv`, `start_prior_lock_curve.csv`,
`start_prior_strata.csv` (written by `scripts/kdd_start_tables.py`); frozen values in
`reports/kdd/start_prior_frozen.json`. [Added 2026-12-01 17:38 EST: further outputs in amendment A8.]

## 16. Amendments after the independent review (before any validation run)

Written on 2026-12-01 17:38 EST (output of the `date` command), after an independent review of the implementation. At this
time no validation run of the new mode exists (run id `kdd_dev` has not been created) and the new mode has not been run
on the evaluation folds. The smoke runs (`kdd_smoke`) were made with the code as it was before amendment A1; their
accuracy numbers were not used for any choice. The text of sections 1 to 15 is left as it was written. Where an
amendment replaces or corrects a sentence, a bracketed pointer with this date was added at that place.

**A1. The road graph is built from the centre alone (replaces the "Known limit" paragraph of section 4).**
The review found that the first implementation handed the method a graph built in a frame whose origin was the mean of
the true window starts of the drive, which is the true start itself when the drive has one window of the class. Node
coordinates, edge lengths and bearings then depended on the true start through rounding and projection distortion, and
filter outputs changed with it by amounts that looked like seed noise. The review found no sign of a systematic
advantage, but the statement of section 1 (the method is never given anything computed from p0) did not hold.

The implementation now builds, for every window, one graph from the tiles within min(r(D), 60 km) of c, in the local
frame centred on c (`startprior.centre_view`, called from `scripts/run_baseline.py::_prior_map`). The per-drive graph
of the exact-start runs is not used in this mode. Which windows run is still decided by the unchanged v1.1 map rule on
the true start (section 6); that rule selects windows and is not an input of the method.

Checks: a unit test builds the runner's map for two different true starts with the same centre on synthetic tiles and
requires bit-identical graphs and decoder outputs. A runner-level check on three validation windows (true start moved
by about 400 m and by about 12 km with the centre held fixed; lineage, online, shrink, beam and speed-only rows) gave
bit-identical inputs and method-frame outputs in every comparison.

**A2. The vectorised advance does not have the distribution of the per-edge advance (corrects the bullet in section 7
and the reading of rule 3).**
The per-edge loop of the exact-start filter selects the particles of an edge against the live edge array. A particle
that has just moved onto an edge with a higher index that is handled later in the same round is processed a second
time: it moves on again with a negative offset and has then chosen its next successor one edge early. This behaviour
is part of the frozen benchmark v1.1 filter and is not changed here. The vectorised advance moves a particle across a
node only while its offset is past the end of its edge, so it never produces a negative offset. It uses the same
successor proposal for one node crossing (tested against the analytic one-step and two-step probabilities), but it is
not a second implementation of the same distribution.

Consequences:

- The R = 0 rows (unchanged code, per-edge advance) and the rows with R above 0 (vectorised advance) differ in the
  advance as well as in the prior. The registered comparisons against R = 0 stay as they are. In addition, the exact
  start is run with the vectorised advance for the three filter rows (stems `<baseline>_vec__<group>`). The tables
  report the paired differences of every disc row against that row as well (columns `dvec_*`), and the difference
  between the two R = 0 rows. These are sensitivity rows (secondary).
- Rule 3 keeps its threshold and its consequence: a difference of 1 point or more stops the experiment until it is
  explained. Such a difference can have three sources: the re-processing in the per-edge loop, the different random
  stream, or an error in the vectorised code. It is therefore read next to the seed-to-seed noise floor of amendment
  A5, and an explanation recorded under Deviations has to say which source it rests on.

**A3. Shrink: a measured property, and validation at 5 km (extends rule 2 and rule 4 of section 8).**
The shrink step keeps the mass of every road bin, but the kept particles carry unequal weights. The resampling test
(effective sample size below half the particle count) then usually fires again at the next query without new evidence,
and the particle count falls towards the floor of 2000 within a few queries of the first thinning. With shrink on, the
filter can therefore become, in effect, a 2000-particle filter soon after the posterior first concentrates in some
road bins. The shrink rule itself is not changed.

Because the count falls further at larger radii, the switch is not carried from 1 km to 5 km untested. Rule 2 becomes:
shrink is used in the evaluation runs only if the absolute paired difference in route-recovered share is below 1 point
at R = 1 km and 10 m spacing (all validation windows) and also at R = 5 km on the 120 pilot windows; otherwise it stays
off. The cost pilot of rule 4 is run twice, with shrink off and with shrink on, each under `/usr/bin/time -v`. The
limits of rule 4 are judged on the pilot run that has the shrink setting chosen by rule 2.

**A4. Interval bounds of the time medians (section 14).**
`cantraj.stats.median_inf` interpolates between bootstrap medians and returns an undefined bound when the bound falls
between two infinite medians, which is the expected case once about half of the windows never lock. The tables use the
same driver resamples with nearest-rank bounds (`cantraj.stats.seed_median` with one row), so a bound is always a
number or infinite. Point estimates are unchanged. Shares and curves are not affected.

**A5. Seed-to-seed noise floor and intervals for the validation rules (section 8).**
The rules of section 8 compare point estimates of runs that use different random streams, and two streams of the same
filter can differ by an amount of the order of 1 point on the validation windows. Two rows are added to the validation
chain: the exact start with the unchanged per-edge advance and filter seed 1 (registry name
`map_pf_steer_lineage_s1`), and R = 1 km at 10 m spacing with seed 1. The validation table reports, for every rule, the
paired difference with its driver-clustered interval, and the two differences seed 1 minus seed 0 as the noise floor.
The thresholds of rules 1 and 2 are unchanged: when a difference is not below 1 point they already fall back to the
conservative choice (finer spacing, shrink off). Rule 3 is read as stated in A2.

**A6. Acquisition hold and reference gaps (section 11).**
The acquisition time is the first reference second that starts 30 consecutive reference points within 100 m. Lock and
acquisition are evaluated at the available reference seconds, so in a window whose reference has a gap the 30 points
span more than 30 s. By the manifest column `max_gap_s` (table `start_prior_ref_gaps.csv`, written by
`scripts/kdd_start_tables.py --gaps-only`), 112 of the 659 five-minute cohort windows and 101 of the 426
fifteen-minute cohort windows have a gap above 1.5 s between reference seconds; 7 and 15 have a gap above 5 s; none has
a gap above 30 s. The summary tables also give the locked and acquired shares on the windows without such a gap
(columns `locked100_nogap`, `acquired100_nogap`, `n_nogap`) as a sensitivity analysis.

**A7. Completeness of the tables.**
A cohort window counts as a decoder failure only if the runner attempted it (a timing or skipped record) and wrote no
prediction. A window that was never attempted, a stem whose files are a partial flush, a window whose reference cannot
be rebuilt and a missing row are reported as incomplete. The tables are then not written unless `--allow-incomplete`
is given, in which case the rows carry the counts (`n_not_attempted`, `n_ref_missing`, `partial`, `complete`). The
validation table carries the same columns, and no value is frozen from an incomplete row.

**A8. Outputs added to section 15.**
`start_prior_ref_gaps.csv`; in `start_prior_w05.csv` and `start_prior_w15.csv` the rows `pf_online_vec0`,
`pf_lineage_vec0` and `pf_speed_lineage_vec0`, the columns `dvec_*`, the gap-free columns and the completeness columns.

Operational changes that do not alter the design: `--start-prior` requires `--stem-suffix`, so a disc row cannot be
written under an exact-start stem; both chain scripts refuse to start unless PYTHON names the interpreter, print its
numpy version and first check that it reproduces the reference arrays of the default code path; the evaluation chain
validates the frozen file before its first step.

## 17. Amendments by the lead after the review round (before any validation run)

Written on 2026-12-01 20:53 EST (output of the `date` command). At this time run id `kdd_dev` does not exist and the new
mode has not been run on the evaluation folds. The runner (`scripts/run_baseline.py`) was edited once more after
amendment A1 (registration of the E2 attackers and the `--release-only` option, both outside the code path of this
experiment); the bit-identity check of the default code path is repeated after that edit (run id `kdd_identity_r3`)
before the validation chain starts, and the chain starts only if the maximum absolute difference is 0.0.

**A9. The primary comparisons are like for like (changes which R = 0 row the eight primary comparisons of section 12
use; replaces the first bullet of the consequences of A2).**
The rows with R above 0 use the vectorised advance, and the unchanged exact-start rows use the per-edge advance with
its re-processing (A2). A difference between a disc row and the unchanged R = 0 row would mix the effect of the prior
with the effect of the advance. The eight primary comparisons of section 12 are therefore taken against the exact start
decoded with the vectorised advance (stems `<baseline>_vec__<group>`, table columns `dvec_*`, rows `*_vec0`), for the
five-minute lineage read-out. The differences against the unchanged benchmark v1.1 rows (per-edge advance, columns
`d_*`) are reported next to them as secondary; they link the experiment to the main board. The lock curves of primary
outcome 2 show both R = 0 rows. No threshold, radius, metric or statistic changes.

**A10. Sensitivity subset: windows that start on a mapped road (adds one exploratory stratum to section 13).**
By the map table (`manifests/episode_map_v11.parquet`, column `start_edge_dist_m`; no method output), 622 of the 659
five-minute cohort windows and 397 of the 426 fifteen-minute cohort windows start within 50 m of a mapped drivable
edge; 37 and 29 do not. For those the exact-start decoders widen their start search up to 400 m, which the disc rows
cannot do (note of 14:20 EST in section 4), so on them the comparison against R = 0 also contains the margin. The
summary tables give the primary outcomes on the windows that start within 50 m of a mapped edge as a sensitivity
analysis (stratum `start_on_map`), next to the registered result on all windows. The registered result stays the one on
all windows, with the off-map windows in the denominator.

**A11. Effect of the re-processing on the main-board filter row (validation only; not an outcome of E1).**
The behaviour described in A2 belongs to every `map_pf_*` row of benchmark v1.1. To size it without touching the
evaluation folds, the validation chain also runs the exact start with heading known and online read-out
(`map_pf_steer`, O-M-Hp, the configuration of the main-board filter row) with the unchanged per-edge advance and with
the vectorised advance (stem suffix `_vec`), on the validation windows of section 8. Reported: route-recovered share
and median ADE of both, and their paired differences with driver-clustered intervals, next to the two heading-unknown
lineage rows of rule 3 and the seed-to-seed noise floor of A5. This measurement informs a decision about the benchmark
version (keep the v1.1 rows and describe the behaviour, or rerun the filter rows with a corrected advance). It selects
nothing in E1 and no evaluation window is read for it.

## Validation results and frozen values

Written 2026-12-07 12:47 EST (output of `date`), after the freeze and before any evaluation run of E1: run id
`kdd_start` does not exist (no prediction directory). Validation fold only: the 610 windows of
`manifests/icde_agent_val.csv` (43 drivers), run id `kdd_dev`. First chain `scripts/run_kdd_start_val.sh` (ended
2026-12-02 02:09 EST), second chain `scripts/run_kdd_start_val2.sh` (2026-12-07 11:16 to 11:45 EST, every step rc 0,
log `logs/kdd_start_val2.log`). Table `reports/kdd/tables/start_prior_val_selection.csv` (21 rows; the 17 rows of the
first chain are numerically identical to the archived copy
`reports/kdd/archive/start_prior_val_selection_chain1_20261202.csv`). Route recovered; paired differences with
driver-clustered 95 % intervals. One driver holds 234 of the 610 windows, which widens these intervals.

- Rule 1 (spacing): 5 m, saturation NOT shown. 20 m minus 10 m: -2.62 points [-4.91, +0.00]; 10 m minus 5 m:
  -2.30 points [-4.14, -0.70]. As rule 1 requires, the paper states that saturation of the spacing was not shown.
- Rule 2 with A3 (shrink): on. On minus off at R = 1 km and 10 m: +0.66 points [-1.88, +2.24]; at R = 5 km on the
  120 pilot windows: +0.00 points [-3.09, +2.94].
- Rule 3 (vectorised advance): not met, +1.48 points [+0.50, +3.31]; deviation D1.
- Check of D1 (second chain): confirmed by the registered rule, which uses point estimates. Vectorised minus
  per-edge at seed 1: +1.80 points [-1.47, +3.60] (45 windows change, 28 gained, 17 lost); mean of the two same-seed
  differences +1.64 points. Seed-to-seed differences: per-edge +0.33 points [-1.59, +2.00] (17 gained, 15 lost);
  vectorised +0.66 points [-3.27, +2.36] (18 gained, 14 lost). The interval at seed 1 includes zero. The four counts
  were recomputed by the lead from the scorer's per-window route outcomes
  (`<bench>/scores/kdd_dev/F-M-Hm/*.episodes.parquet`) and agree exactly. D1's explanation (source 3 of A2,
  re-processing in the per-edge loop, with random-stream churn of the size of the noise floor on top) stands.
- Rule 4 (cost pilot, R = 5 km, 5 m spacing, shrink on, the 120 pilot windows; row `r5000_pilot_sp5_shrink`): met.
  Median 2.8 s per window (90th percentile 11.2 s, largest 23.5 s; limit 60 s). Peak resident set 1,833,800 kB
  (1.88e9 bytes; limit 3.5e9 bytes = 3,417,968.75 kB), one GNU time record in `logs/kdd_dev_pilot_sp5_shrink.time`. No
  window was capped (median initial particle count 197,192.5 against n_max 400,000). No fallback is used.
- A11 (validation only; not an outcome of E1; it informs the owner's decision on the benchmark version), table
  `reports/kdd/tables/pf_advance_val.csv`. Heading known, online read-out (the configuration of the main-board filter
  row), vectorised minus per-edge: route recovered +1.1 points [-0.4, +3.1] (17 windows change, 12 gained, 5 lost:
  no clear evidence of a difference); median ADE 35.6 m per-edge and 33.6 m vectorised; median of the per-window
  paired ADE differences -0.15 m [-0.31, -0.08]; the vectorised advance is closer on 59.8 % of the windows.

Frozen values: `reports/kdd/start_prior_frozen.json`, written 2026-12-07 12:46:20 EST by
`scripts/kdd_start_tables.py --val --run kdd_dev --pilot-time-log logs/kdd_dev_pilot_sp5_shrink.time --write-frozen
--rule3-deviation D1` (sha256 897d97aa0f68f1147b0c4680b8bc2b80c3de3335abf6c83d8bad0b64caceb2f4): spacing 5 m (ppm 0.2),
saturated false, shrink on, vectorised advance for every disc row, n_max 400,000 at every radius, D1 check confirmed.
The file carries no radius list, so `scripts/run_kdd_start.sh` uses the registered radii of section 2 (250 m, 1 km,
2.5 km and 5 km for both cohorts; the speed-only filter at 250 m and 1 km and the beam at 250 m, as in its header).
Everything else stays as registered in sections 1 to 17. The evaluation chain runs with a memory gate of 8 GB
(the owner's choice on 2026-12-07) and 2 workers.

## Deviations (append only)

**D1. Rule 3 is not met (written 2026-12-07 07:31 EST, output of `date`; the validation chain of run `kdd_dev` ended on
2026-12-02 at 02:09 EST; no evaluation run of E1 exists).**

Result. Exact start, heading unknown, lineage read-out, the 610 validation windows of 43 drivers
(`reports/kdd/tables/start_prior_val_selection.csv`): route recovered 71.6 % with the vectorised advance and 70.2 %
with the per-edge advance of benchmark v1.1. Paired difference, vectorised minus per-edge: +1.48 points
[+0.50, +3.31]; 41 windows change, 25 gained and 16 lost; on balance 8 drivers gain and 1 loses. Noise floor (A5),
seed 1 minus seed 0 of the same filter: +0.33 points [-1.59, +2.00] at the exact start (32 windows change, 17 gained,
15 lost) and -0.16 points [-3.13, +1.50] at R = 1 km and 10 m (49 change, 24 gained, 25 lost). The absolute
difference is 1 point or more, so the experiment stopped at this rule.

The three sources of A2:
1. An error in the vectorised code: not supported. Its successor frequencies match the analytic proposal for one node
   crossing and for two crossings from 24 start edges at once (20,000 particles per edge, within five standard
   errors), for both signal sources, on the full graph and on a masked view (`tests/test_start_prior.py`). The one
   documented difference to the per-edge loop is the re-processing, which has its own test.
2. The random stream alone: not supported. The two advances draw different random numbers, and they change about as
   many windows as a change of seed does (41 against 32 and 49). But here the changes are one-sided, and the
   driver-clustered interval excludes zero, while both seed-to-seed intervals include it.
3. The re-processing in the per-edge loop: consistent with the data. The A11 rows (exact start, heading known, online
   read-out: the configuration of the main-board filter row) differ in the same direction: route recovered 74.9 %
   against 73.8 %, +1.15 points [-0.41, +3.12], 17 windows change, 12 gained and 5 lost.

The per-window counts above were computed from the predictions of run `kdd_dev` with the functions of
`scripts/kdd_start_tables.py` (the route rule of the scorer); the A11 ADE comparison of the scorer is still to come.

Explanation: the difference rests on source 3, the re-processing in the per-edge loop, with random-stream churn of the
size of the noise floor on top.

Check added before it runs (validation only; it selects nothing): the vectorised advance with filter seed 1 on the
same windows (stem `map_pf_steer_lineage_s1_vec__G3`). The explanation counts as confirmed if vectorised minus
per-edge at seed 1 is positive as well, and if the mean of the two same-seed differences is at least 1 point and larger
in absolute value than both seed-to-seed differences (per-edge and vectorised). Otherwise the source is reported as
undecided between 2 and 3.

Decision: E1 continues with the vectorised advance whatever the check shows. Source 1 is excluded by the tests, and
the eight primary comparisons are taken against the exact start decoded with the same advance (A9), so the
difference between the two advances does not enter them. The secondary differences against the unchanged v1.1 rows
(columns `d_*`) contain the effect of the prior and the effect of the advance together, and are described that way.
Whether the filter rows of the benchmark are rerun is the owner's decision on the benchmark version, informed by A11.

**N1. Two readings fixed before the second validation chain (written 2026-12-07 09:18 EST, output of `date`; no prediction of
stem `map_pf_steer_lineage_s1_vec__G3` or `map_pf_steer_lineage_r5000_pilot_sp5_shrink__G3` exists). A clarification,
not a deviation: no rule, limit or value changes.**
- The two seed-to-seed differences of the D1 check are those at the exact start with the heading unknown and the
  lineage read-out: per-edge seed 1 minus per-edge seed 0, and vectorised seed 1 minus vectorised seed 0, on the same
  windows. The R = 1 km floor of A5 is not one of them.
- The memory limit of rule 4, 3.5 GB per process, is read as 3.5e9 bytes, the stricter of the two readings: at most
  3,417,968.75 kB of 1024 bytes in the "Maximum resident set size" line of the GNU time record. The peak is the largest
  such value over the records of the pilot row at the chosen spacing and shrink setting.
