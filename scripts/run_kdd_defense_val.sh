#!/usr/bin/env bash
# KDD experiment E2 (adapted attacker, privacy against utility), VALIDATION chain: run id kdd_defense_val, validation
# fold only, the windows of manifests/kdd_val_tune.csv (one five-minute window per validation drive).
# Pre-registration: reports/kdd/prereg_E2_defense.md (sections 2 to 6 and the operational addendum of part 1). Nothing
# here reads or writes the test or few-shot folds.
# Every call hands the method a release (--release-only: event times, speed and steering-wheel angle, nothing else):
#   clean level (tag clean, nothing degraded): adp_beam_r0_h15_g03_l02 (the fixed beam) in G3 and adp_beam_none_r0,
#     adp_beam_none_r1 in G1 under F-M-Hp, map_pf_steer in G3 under O-M-Hp
#   every level of adapted.LEVELS and adapted.RESERVE_LEVELS: the G3 variants of the level's family under F-M-Hp (one
#     pass over the drives), map_pf_steer under O-M-Hp and, on speed and joint levels, the two speed-only variants in
#     G1 under F-M-Hp
# Order: clean, the 10 new levels, the 3 reserve levels, the 13 existing levels. score.py runs after the clean level,
# after the new and reserve levels (followed by an early read-out of the break criterion and of the reserve rule on
# those levels: a partial table in $EARLY_OUT, not in the report) and at the end; then the selection table
# (scripts/kdd_defense_tables.py --val). The frozen file is written by hand with --write-frozen, never by this chain.
# The list of passes comes from scripts/kdd_defense_tables.py --print-passes val (the code that names the stems the
# tables read) and is printed to the log before anything runs. Stems: <baseline>_<tag>__<group>.
# One sequential chain, memory gate before every step, nice + ionice, every step resumes from its flushed parts.
# A wait at the memory gate is written to the log (when it starts, every 30 minutes, when it ends).
# Exit code: 0 when every step returned 0, otherwise 1 (the END lines of the log give the return code of each step).
# Usage: PYTHON=<project interpreter> [WORKERS=3] [GATE_MB=12000] run_kdd_defense_val.sh [pid-to-wait-for] > logs/kdd_defense_val.log 2>&1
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
RUN=kdd_defense_val
TUNE=manifests/kdd_val_tune.csv
SIGN=reports/kdd/steer_sign_table.csv
for f in "$TUNE" "$SIGN"; do
  [ -f "$f" ] || { echo "missing $f: nothing was run"; exit 1; }
done
echo "sha256 $(sha256sum "$SIGN")"
echo "sha256 $(sha256sum "$TUNE")"
# the list of passes: phase|tag|group|protocol|spec|baselines (stops here when the tuning list is not the registered one)
PLAN=$("$PY" scripts/kdd_defense_tables.py --print-passes val --tune-list "$TUNE") || { echo "the list of passes could not be built: nothing was run"; exit 1; }
mapfile -t PASSES <<< "$PLAN"
echo "plan: ${#PASSES[@]} passes (phase|tag|group|protocol|spec|baselines)"
printf '  %s\n' "${PASSES[@]}"
WAIT_PID=${1:-0}
while [ "$DRY_RUN" != "1" ] && [ "$WAIT_PID" -gt 0 ] && kill -0 "$WAIT_PID" 2>/dev/null; do sleep 30; done
GATE_MB=${GATE_MB:-12000}
WORKERS=${WORKERS:-3}
EARLY_OUT=${EARLY_OUT:-logs/kdd_defense_val_early}
TILES=$("$PY" -c "import sys; sys.path.insert(0, 'src'); from cantraj import paths; print(paths.BENCH + '/maps/tiles_v2')") || exit 1
BASE="--run $RUN --version v1.1 --manifest manifests/episode_manifest_v1.parquet --eligible-only --folds val --wins w05 --episodes-file $TUNE --tiles-dir $TILES --map-episodes manifests/episode_map_v11.parquet --resume --flush-min 15 --workers $WORKERS"
echo "workers $WORKERS, memory gate $GATE_MB MB, run $RUN"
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
score() { step score "$PY" scripts/score.py --manifest manifests/episode_manifest_v1.parquet --eligible-only --workers 2 --resume --run "$RUN" --folds val --episodes-file "$TUNE"; }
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
# 1. clean level
phase clean
score
# 2. the 10 new levels and the 3 reserve levels, then the early read-out of the reserve rule (partial table, validation only)
phase new reserve
score
step "tables --val (early read-out, new and reserve levels)" "$PY" scripts/kdd_defense_tables.py --val --run "$RUN" --tune-list "$TUNE" --levels $(tags_of new reserve) --out "$EARLY_OUT"
# 3. the 13 existing levels
phase existing
score
# validation selection table (pre-registered rules; the frozen file is written only with --write-frozen, by hand)
step "tables --val" "$PY" scripts/kdd_defense_tables.py --val --run "$RUN" --tune-list "$TUNE"
echo "$(date '+%F %T') CHAIN DONE ($N_BAD steps with a non-zero exit code)"
exit $((N_BAD > 0))
