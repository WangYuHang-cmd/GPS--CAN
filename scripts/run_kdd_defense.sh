#!/usr/bin/env bash
# KDD experiment E2 (adapted attacker, privacy against utility), EVALUATION chain: run id kdd_defense, folds test and
# few_shot_heldout, all eligible five-minute windows (the windows of the published sweep, run icde_probe).
# Pre-registration: reports/kdd/prereg_E2_defense.md. Runs only after the validation chain
# (scripts/run_kdd_defense_val.sh) and after reports/kdd/defense_frozen.json holds the frozen choice of every level
# (scripts/kdd_defense_tables.py --val --write-frozen). Nothing is chosen, tuned or re-ranked here.
# Every call hands the method a release (--release-only: event times, speed and steering-wheel angle, nothing else):
#   clean level (tag clean): adp_beam_r0_h15_g03_l02 (the fixed beam) in G3 and adp_beam_none_r0, adp_beam_none_r1 in
#     G1 under F-M-Hp, map_pf_steer in G3 under O-M-Hp
#   every evaluation level (the 23 registered levels and the reserve levels the frozen file promotes): one G3 pass under
#     F-M-Hp with the fixed beam and the frozen adapted variant of the level (one baseline when they coincide); on
#     speed and joint levels the two speed-only variants in G1 under F-M-Hp; on the 10 new levels and on promoted
#     reserve levels also map_pf_steer under O-M-Hp
#   the fixed filter rows of the 13 existing levels are the published rows of run icde_probe (read only, not rerun);
#     FILTER_CHECK="sq20 pq5" reruns the filter on the named existing levels, only to compare it with those rows
# Order: clean; the first existing level, then the comparison of its fixed beam with the published row
# map_beam_steer_<tag> of run icde_probe (same rows, maximum absolute difference exactly 0.0); the other existing
# levels and the optional filter passes of FILTER_CHECK, then the same comparison on all 13 existing levels (the fixed
# beam on each, the speed-only beam on the four speed levels, the filter where FILTER_CHECK ran it), so that a
# difference on an offset-noise, delay or speed level is found before the new levels are run; score.py; the new and
# promoted levels; score.py; the tables (scripts/kdd_defense_tables.py: the comparison once more, defense_w05.csv and
# the join with the utility table, which stops with a message while reports/kdd/tables/utility_levels.csv does not
# exist).
# Outcome of a comparison step (exit code of kdd_defense_tables.py --identity-only): 0 identical; 1 a row of this run
# is NOT the published fixed attack (also when a pass that is not finished differs on the predictions it has written),
# or the comparison stopped with an error: the chain stops there (IDENTITY_STOP=0 to go on); 2 nothing differs, but a
# pass of an existing level is missing or not finished (a step that failed or was killed): the chain goes on, a rerun
# of the chain resumes that pass and repeats the comparison, and the tables are not written before it is identical.
# The list of passes comes from scripts/kdd_defense_tables.py --print-passes eval (the code that names the stems the
# tables read) and is printed to the log before anything runs. Stems: <baseline>_<tag>__<group>.
# One sequential chain, memory gate before every step, nice + ionice, every step resumes from its flushed parts.
# A wait at the memory gate is written to the log (when it starts, every 30 minutes, when it ends).
# Exit code: 0 when every step returned 0, otherwise 1 (the END lines of the log give the return code of each step).
# While reports/kdd/tables/utility_levels.csv does not exist the last step returns 1 (the join), after it has written
# defense_identity.csv and defense_w05.csv, so the chain ends with 1 for that reason alone.
# Usage: PYTHON=<project interpreter> [WORKERS=3] [GATE_MB=12000] run_kdd_defense.sh [pid-to-wait-for] > logs/kdd_defense.log 2>&1
# PYTHON must be set: `python3` on the PATH can be another environment with another numpy (other random streams).
# DRY_RUN=1 prints every step instead of running it (no preflight, no waiting, no memory gate).
# Do not edit while it runs.
set -u
cd "$(dirname "$0")/.."
: "${PYTHON:?set PYTHON to the project interpreter (python3 on the PATH may be another environment)}"
PY=$PYTHON
DRY_RUN=${DRY_RUN:-0}
"$PY" -c "import sys, numpy; print('interpreter:', sys.executable, '| python', sys.version.split()[0], '| numpy', numpy.__version__)" || exit 1
if [ "${PREFLIGHT:-1}" = "1" ] && [ "$DRY_RUN" != "1" ]; then
  # the interpreter must reproduce the random streams of the reference arrays (default code path of the filter and of
  # the beam), and the adapted wrapper with the default parameters must be the fixed beam, reading the release only
  "$PY" -m pytest tests/test_start_prior.py -q -p no:cacheprovider -k "golden" > /dev/null 2>&1 \
    || { echo "preflight failed: $PY does not reproduce tests/data/golden_default_path.npz (wrong environment?); nothing was run"; exit 1; }
  "$PY" -m pytest tests/test_adapted.py -q -p no:cacheprovider -k "bit_for_bit or outside_the_release or variant_registry" > /dev/null 2>&1 \
    || { echo "preflight failed: the adapted wrapper is not the fixed beam bit for bit, or an attacker reads a column outside the release; nothing was run"; exit 1; }
  echo "preflight: the golden arrays of the default code path are reproduced; the default adapted variant is the fixed beam; no attacker reads a column outside the release"
fi
RUN=kdd_defense
PROBE=icde_probe
FROZEN=${FROZEN:-reports/kdd/defense_frozen.json}
SIGN=reports/kdd/steer_sign_table.csv
FILTER_CHECK=${FILTER_CHECK:-}
IDENTITY_STOP=${IDENTITY_STOP:-1}
if [ ! -f "$FROZEN" ]; then
  echo "missing $FROZEN: run the validation chain (scripts/run_kdd_defense_val.sh) and freeze the choice of every level first (scripts/kdd_defense_tables.py --val --write-frozen); nothing was run"
  exit 1
fi
[ -f "$SIGN" ] || { echo "missing $SIGN: nothing was run"; exit 1; }
echo "sha256 $(sha256sum "$SIGN")"
echo "sha256 $(sha256sum "$FROZEN")"
# the list of passes: phase|tag|group|protocol|spec|baselines. The frozen file is checked once, before anything runs:
# a level, a spec or a variant outside the registration, or another direction table than the one of the validation
# run, stops the chain here and not inside a step
PLAN=$("$PY" scripts/kdd_defense_tables.py --print-passes eval --frozen "$FROZEN" ${FILTER_CHECK:+--filter-check $FILTER_CHECK}) \
  || { echo "the list of passes could not be built (see the message above: the frozen file $FROZEN, the direction table, or FILTER_CHECK): nothing was run"; exit 1; }
mapfile -t PASSES <<< "$PLAN"
echo "plan: ${#PASSES[@]} passes (phase|tag|group|protocol|spec|baselines)"
printf '  %s\n' "${PASSES[@]}"
WAIT_PID=${1:-0}
while [ "$DRY_RUN" != "1" ] && [ "$WAIT_PID" -gt 0 ] && kill -0 "$WAIT_PID" 2>/dev/null; do sleep 30; done
GATE_MB=${GATE_MB:-12000}
WORKERS=${WORKERS:-3}
TILES=$("$PY" -c "import sys; sys.path.insert(0, 'src'); from cantraj import paths; print(paths.BENCH + '/maps/tiles_v2')") || exit 1
# the flags of the published sweep (scripts/run_icde_probe.sh) with another run id: same windows, same graph per drive
BASE="--run $RUN --version v1.1 --manifest manifests/episode_manifest_v1.parquet --eligible-only --folds test few_shot_heldout --wins w05 --tiles-dir $TILES --map-episodes manifests/episode_map_v11.parquet --resume --flush-min 15 --workers $WORKERS"
echo "workers $WORKERS, memory gate $GATE_MB MB, run $RUN, frozen file $FROZEN"
N_BAD=0
mem_avail() { awk '/MemAvailable/ {print int($2/1024)}' /proc/meminfo; }
gate() {                 # gate <label>: wait until MemAvailable is at least GATE_MB; the wait is written to the log
  local avail n=0
  avail=$(mem_avail)
  while [ "$avail" -lt "$GATE_MB" ]; do
    if [ $((n % 30)) -eq 0 ]; then
      echo "$(date '+%F %T') GATE waiting before $1: MemAvailable $avail MB is below $GATE_MB MB ($n min so far; checked every 60 s)"
    fi
    n=$((n + 1))
    sleep 60
    avail=$(mem_avail)
  done
  if [ "$n" -gt 0 ]; then echo "$(date '+%F %T') GATE passed before $1 after $n min: MemAvailable $avail MB"; fi
}
step() {                 # step <label> <command...>: memory gate, then the command under nice + ionice; counts failures
  label=$1; shift
  if [ "$DRY_RUN" = "1" ]; then echo "DRY $label: $*"; return 0; fi
  gate "$label"
  echo "$(date '+%F %T') START $label: $*"
  nice -n 10 ionice -c3 "$@"
  rc=$?
  [ "$rc" -eq 0 ] || N_BAD=$((N_BAD + 1))
  echo "$(date '+%F %T') END rc=$rc $label"
  return "$rc"
}
run() { step run "$PY" scripts/run_baseline.py "$@"; }
score() { step score "$PY" scripts/score.py --manifest manifests/episode_manifest_v1.parquet --eligible-only --workers 2 --resume --run "$RUN" --folds test few_shot_heldout; }
phase() {                # phase <name...>: the passes of the named phases, in the order of the plan
  for line in "${PASSES[@]}"; do
    IFS='|' read -r ph tag group proto spec bl <<< "$line"
    case " $* " in *" $ph "*) ;; *) continue ;; esac
    if [ -n "$spec" ]; then
      run --baselines $bl --group "$group" --protocols "$proto" --release-only --perturb "$spec" --stem-suffix "_$tag" $BASE
    else
      run --baselines $bl --group "$group" --protocols "$proto" --release-only --stem-suffix "_$tag" $BASE
    fi
  done
}
tags_of() {              # tags_of <name...>: the level tags of the named phases, in the order of the plan
  for line in "${PASSES[@]}"; do
    IFS='|' read -r ph tag _rest <<< "$line"
    case " $* " in *" $ph "*) echo "$tag" ;; esac
  done | awk '!seen[$0]++'
}
identity_gate() {        # identity_gate <label> [--levels <tags>]: this run against the published sweep, from the prediction files
  local code
  step "$1" "$PY" scripts/kdd_defense_tables.py --identity-only --run "$RUN" --probe-run "$PROBE" --frozen "$FROZEN" "${@:2}"
  code=$?
  case $code in
    0) ;;
    2) echo "$(date '+%F %T') $1: NOT COMPLETE, nothing differs but a pass listed above is missing or not finished (see the END lines of its step); the chain goes on, a rerun resumes that pass and repeats the comparison" ;;
    *) if [ "$IDENTITY_STOP" = "1" ]; then
         echo "$(date '+%F %T') CHAIN STOPPED at the $1 (exit code $code): a row of run $RUN is not identical to the published row of run $PROBE, or the comparison stopped with an error (see above); nothing else was run"
         exit 1
       fi
       echo "$(date '+%F %T') the $1 failed (exit code $code) and IDENTITY_STOP=0: the chain goes on" ;;
  esac
}
# 1. clean level
phase clean
# 2. the first existing level, then the fixed beam of this run against the published sweep on that level
phase identity
identity_gate "identity check (first existing level)" --levels $(tags_of identity)
# 3. the other existing levels and the optional filter passes, then the comparison on all existing levels
phase existing check
identity_gate "identity check (all existing levels)"
score
# 4. the 10 new levels and the promoted reserve levels
phase new reserve
score
# tables: identity on every existing level, defense_w05.csv, and the join with the utility table
step "tables" "$PY" scripts/kdd_defense_tables.py --run "$RUN" --probe-run "$PROBE" --frozen "$FROZEN"
echo "$(date '+%F %T') CHAIN DONE ($N_BAD steps with a non-zero exit code)"
exit $((N_BAD > 0))
