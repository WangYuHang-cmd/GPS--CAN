#!/usr/bin/env bash
# KDD experiment E1 (start-position prior), VALIDATION chain: run id kdd_dev, validation windows only
# (manifests/icde_agent_val.csv, fold val). Pre-registration: reports/kdd/prereg_E1_start_prior.md, section 8 and the
# amendments of section 16. Nothing here reads or writes the test or few-shot folds.
#   1. spacing grid: lineage read-out at R = 1 km with spacing 20, 10 and 5 m (ppm 0.05, 0.1, 0.2), shrink off
#   2. shrink on against off at R = 1 km, 10 m spacing
#   3. exact start, heading unknown: the unchanged per-edge advance (seed 0), the vectorised advance, and the per-edge
#      advance with seed 1 (the seed-to-seed noise floor the 1-point rules are read against); the same noise floor at
#      R = 1 km, 10 m (seed 1)
#      plus (amendment A11) the main-board filter configuration (heading known, online read-out) with both advances
#   4. cost pilot: the first 120 validation windows at R = 5 km under /usr/bin/time -v, shrink off and shrink on
#      (PILOT_SPACING: default 10 m; rerun with the chosen spacing if it differs). The two pilot rows are also the
#      shrink on against off comparison at 5 km: shrink is used only if it is within 1 point at 1 km and at 5 km
# then the validation selection table (scripts/kdd_start_tables.py --val), which applies the pre-registered rules.
# One sequential chain, memory gate before every step, nice + ionice, every step resumes from its flushed parts.
# Usage: PYTHON=<project interpreter> run_kdd_start_val.sh [pid-to-wait-for] > logs/kdd_start_val.log 2>&1.
# PYTHON must be set: `python3` on the PATH can be another environment with another numpy (other random streams).
# Do not edit while it runs.
set -u
cd "$(dirname "$0")/.."
: "${PYTHON:?set PYTHON to the project interpreter (python3 on the PATH may be another environment)}"
PY=$PYTHON
"$PY" -c "import sys, numpy; print('interpreter:', sys.executable, '| python', sys.version.split()[0], '| numpy', numpy.__version__)" || exit 1
if [ "${PREFLIGHT:-1}" = "1" ]; then   # the interpreter must reproduce the random streams of the reference arrays (default code path)
  "$PY" -m pytest tests/test_start_prior.py -q -p no:cacheprovider -k "golden" > /dev/null 2>&1 \
    || { echo "preflight failed: $PY does not reproduce tests/data/golden_default_path.npz (wrong environment?); nothing was run"; exit 1; }
  echo "preflight: the golden arrays of the default code path are reproduced by this interpreter"
fi
WAIT_PID=${1:-0}
while [ "$WAIT_PID" -gt 0 ] && kill -0 "$WAIT_PID" 2>/dev/null; do sleep 30; done
GATE_MB=${GATE_MB:-12000}
WORKERS=${WORKERS:-2}
PILOT_SPACING=${PILOT_SPACING:-10}
TILES=$("$PY" -c "import sys; sys.path.insert(0, 'src'); from cantraj import paths; print(paths.BENCH + '/maps/tiles_v2')") || exit 1
COMMON="--run kdd_dev --version v1.1 --manifest manifests/episode_manifest_v1.parquet --eligible-only --folds val --wins w05 --tiles-dir $TILES --map-episodes manifests/episode_map_v11.parquet --resume --flush-min 15 --workers $WORKERS"
BASE="$COMMON --episodes-file manifests/icde_agent_val.csv"
LIN="--baselines map_pf_steer_lineage --group G3 --protocols F-M-Hm"
LIN_S1="--baselines map_pf_steer_lineage_s1 --group G3 --protocols F-M-Hm"
gate() {
  while [ "$(awk '/MemAvailable/ {print int($2/1024)}' /proc/meminfo)" -lt "$GATE_MB" ]; do sleep 60; done
}
run() {
  gate
  echo "$(date '+%F %T') START $*"
  nice -n 10 ionice -c3 "$PY" scripts/run_baseline.py "$@"
  rc=$?
  echo "$(date '+%F %T') END rc=$rc $*"
}
run_timed() {            # the same under /usr/bin/time -v (peak memory of the largest process, wall time)
  gate
  echo "$(date '+%F %T') START (timed) $*"
  nice -n 10 ionice -c3 /usr/bin/time -v "$PY" scripts/run_baseline.py "$@"
  rc=$?
  echo "$(date '+%F %T') END rc=$rc (timed) $*"
}
ppm_of() { "$PY" -c "print(1.0 / float('$1'))"; }
# 1. spacing grid at R = 1 km, shrink off
for sp in 20 10 5; do
  P=$(ppm_of "$sp") || exit 1
  run $LIN --start-prior radius_m=1000 --set "ppm=$P,vec=1" --stem-suffix "_r1000_sp$sp" $BASE
done
# 2. shrink on at R = 1 km, 10 m spacing (against _r1000_sp10)
P10=$(ppm_of 10) || exit 1
run $LIN --start-prior radius_m=1000 --set "ppm=$P10,vec=1,shrink=1" --stem-suffix "_r1000_sp10_shrink" $BASE
# 3. exact start, heading unknown: unchanged per-edge advance, the vectorised advance, the per-edge advance with seed 1
run $LIN $BASE
run $LIN --set "vec=1" --stem-suffix "_vec" $BASE
run $LIN_S1 $BASE
#    and the seed-to-seed noise floor of the disc rows: R = 1 km, 10 m spacing, seed 1 (against _r1000_sp10)
run $LIN_S1 --start-prior radius_m=1000 --set "ppm=$P10,vec=1" --stem-suffix "_r1000_sp10" $BASE
#    pre-registration A11 (not an outcome of E1): the configuration of the main-board filter row (heading known, online
#    read-out) at the exact start with the unchanged per-edge advance and with the vectorised advance, validation windows
run --baselines map_pf_steer --group G3 --protocols O-M-Hp $BASE
run --baselines map_pf_steer --group G3 --protocols O-M-Hp --set "vec=1" --stem-suffix "_vec" $BASE
# 4. cost pilot: first 120 validation windows at R = 5 km, shrink off and shrink on (each timed)
PILOT=$(mktemp --suffix=.csv)
head -n 121 manifests/icde_agent_val.csv > "$PILOT"
PP=$(ppm_of "$PILOT_SPACING") || exit 1
run_timed $LIN --start-prior radius_m=5000 --set "ppm=$PP,vec=1" --stem-suffix "_r5000_pilot" $COMMON --episodes-file "$PILOT"
run_timed $LIN --start-prior radius_m=5000 --set "ppm=$PP,vec=1,shrink=1" --stem-suffix "_r5000_pilot_shrink" $COMMON --episodes-file "$PILOT"
rm -f "$PILOT"
# validation selection table (pre-registered rules; the frozen file is written only with --write-frozen, by hand)
gate
echo "$(date '+%F %T') START tables --val"
nice -n 10 ionice -c3 "$PY" scripts/kdd_start_tables.py --val --run kdd_dev
rc=$?
echo "$(date '+%F %T') END rc=$rc tables --val"
echo "$(date '+%F %T') CHAIN DONE"
