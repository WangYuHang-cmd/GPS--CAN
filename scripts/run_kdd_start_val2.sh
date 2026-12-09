#!/usr/bin/env bash
# KDD experiment E1 (start-position prior), SECOND VALIDATION chain: run id kdd_dev, validation windows only
# (manifests/icde_agent_val.csv, fold val). Pre-registration: reports/kdd/prereg_E1_start_prior.md, section 8, the
# amendments and deviation D1. Runs after the first validation chain (scripts/run_kdd_start_val.sh), whose rules gave
# spacing 5 m (rule 1, saturation not shown), shrink on (rule 2) and rule 3 not met (deviation D1); its cost pilot ran
# at 10 m, so rule 4 is rerun at the chosen values. Nothing here reads or writes the test or few-shot folds.
#   a. the check of deviation D1: exact start, heading unknown, lineage read-out, vectorised advance with filter seed 1
#      (registry name map_pf_steer_lineage_s1, --set vec=1, stem suffix _vec: stem map_pf_steer_lineage_s1_vec__G3), on
#      the windows and with the base flags of the exact-start rows of the first chain
#   b. rule 4 at the chosen values: the cost pilot on the same 120 validation windows as the first chain (the first 120
#      rows of the list) at R = 5 km with 5 m spacing (ppm 0.2) and shrink on (stem suffix _r5000_pilot_sp5_shrink),
#      under /usr/bin/time -v; the time record is appended to logs/kdd_dev_pilot_sp5_shrink.time and printed here
#   c. scoring of run kdd_dev, fold val (scripts/score.py; scripts/kdd_pf_advance_val.py reads the scores)
#   d. the validation selection table with the check of D1 and rule 4 (scripts/kdd_start_tables.py --val; the peak
#      memory of rule 4 comes from the time file of step b). It rewrites reports/kdd/tables/start_prior_val_selection.csv
#      with the rows of both chains
#   e. the advance comparison of amendment A11 with the seed-1 rows (scripts/kdd_pf_advance_val.py, writes
#      reports/kdd/tables/pf_advance_val.csv)
# It never writes reports/kdd/start_prior_frozen.json (that is done by hand: kdd_start_tables.py --val --write-frozen
# ...) and never starts the evaluation chain (scripts/run_kdd_start.sh).
# One sequential chain, memory gate before every step, nice + ionice; steps a and b resume from their flushed parts and
# step c reuses score parts newer than their predictions. The chain stops at the first step that fails. The sha256 of
# every code file it runs is recorded in logs/kdd_dev_val2.sha256 when it starts and checked before every step (a
# changed file stops the chain).
# Usage: PYTHON=<project interpreter> run_kdd_start_val2.sh [pid-to-wait-for] > logs/kdd_start_val2.log 2>&1.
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
TIME_LOG=logs/kdd_dev_pilot_sp5_shrink.time
SHA_LOG=logs/kdd_dev_val2.sha256
mkdir -p logs || exit 1
# the code files this chain runs: the chain itself, the runner, the scorer, the two table scripts and the scripts they
# import, the whole package (with its native part), and the preflight test with the modules and reference arrays it reads
CODE="scripts/run_kdd_start_val2.sh scripts/run_baseline.py scripts/score.py scripts/kdd_start_tables.py scripts/kdd_pf_advance_val.py scripts/paper_curves.py pytest.ini tests/conftest.py tests/test_start_prior.py tests/test_map_beam.py tests/test_map_pf.py tests/data/golden_default_path.npz $(find src/cantraj -type f \( -name '*.py' -o -name '*.so' -o -name '*.c' \) -not -path '*/__pycache__/*' | LC_ALL=C sort)"
sha256sum $CODE > "$SHA_LOG" || { echo "cannot record the sha256 of the code files in $SHA_LOG: nothing was run"; exit 1; }
echo "$(date '+%F %T') sha256 of $(wc -l < "$SHA_LOG") code files recorded in $SHA_LOG"
TILES=$("$PY" -c "import sys; sys.path.insert(0, 'src'); from cantraj import paths; print(paths.BENCH + '/maps/tiles_v2')") || exit 1
COMMON="--run kdd_dev --version v1.1 --manifest manifests/episode_manifest_v1.parquet --eligible-only --folds val --wins w05 --tiles-dir $TILES --map-episodes manifests/episode_map_v11.parquet --resume --flush-min 15 --workers $WORKERS"
BASE="$COMMON --episodes-file manifests/icde_agent_val.csv"
LIN="--baselines map_pf_steer_lineage --group G3 --protocols F-M-Hm"
LIN_S1="--baselines map_pf_steer_lineage_s1 --group G3 --protocols F-M-Hm"
gate() {
  while [ "$(awk '/MemAvailable/ {print int($2/1024)}' /proc/meminfo)" -lt "$GATE_MB" ]; do sleep 60; done
}
before() {               # before every step: the hashed code files are unchanged, then the memory gate
  sha256sum --quiet -c "$SHA_LOG" || { echo "$(date '+%F %T') a code file recorded in $SHA_LOG changed since the chain started: chain stopped"; exit 1; }
  gate
}
after() {                # after every step: its END line with the return code; the chain stops at the first failing step
  echo "$(date '+%F %T') END rc=$1 $2"
  [ "$1" -eq 0 ] || { echo "$(date '+%F %T') step failed (rc=$1): chain stopped"; exit 1; }
}
run() {
  before
  echo "$(date '+%F %T') START $*"
  nice -n 10 ionice -c3 "$PY" scripts/run_baseline.py "$@"
  after $? "$*"
}
run_timed() {            # the same under /usr/bin/time -v (peak memory of the largest process, wall time); the record is appended to $TIME_LOG and printed
  before
  echo "$(date '+%F %T') START (timed) $*"
  n0=0
  if [ -f "$TIME_LOG" ]; then
    n0=$(wc -l < "$TIME_LOG")
    echo "note: $TIME_LOG already holds $n0 lines (earlier attempts of this step); the table script takes the largest peak over every record of this row"
  fi
  nice -n 10 ionice -c3 /usr/bin/time -v -a -o "$TIME_LOG" "$PY" scripts/run_baseline.py "$@"
  rc=$?
  tail -n +"$((n0 + 1))" "$TIME_LOG"
  after $rc "(timed) $*"
}
# a. the check of deviation D1: the vectorised advance with filter seed 1 at the exact start (heading unknown, lineage)
run $LIN_S1 --set "vec=1" --stem-suffix "_vec" $BASE
# b. rule 4 at the values chosen by rules 1 and 2 (5 m spacing: ppm = 1 / 5 = 0.2; shrink on), timed, on the same 120
#    pilot windows as the first chain
PILOT=$(mktemp --suffix=.csv) || exit 1
trap 'rm -f "$PILOT"' EXIT
head -n 121 manifests/icde_agent_val.csv > "$PILOT" || exit 1
run_timed $LIN --start-prior radius_m=5000 --set "ppm=0.2,vec=1,shrink=1" --stem-suffix "_r5000_pilot_sp5_shrink" $COMMON --episodes-file "$PILOT"
rm -f "$PILOT"
# c. scores of run kdd_dev on the validation fold (read by kdd_pf_advance_val.py)
before
echo "$(date '+%F %T') START score --run kdd_dev --folds val"
nice -n 10 ionice -c3 "$PY" scripts/score.py --run kdd_dev --manifest manifests/episode_manifest_v1.parquet --eligible-only --folds val --workers 2 --resume
after $? "score --run kdd_dev --folds val"
# d. validation selection table: rules 1 to 4 and the check of D1 (no frozen file is written here)
before
echo "$(date '+%F %T') START tables --val"
nice -n 10 ionice -c3 "$PY" scripts/kdd_start_tables.py --val --run kdd_dev --folds val --pilot-time-log "$TIME_LOG"
after $? "tables --val"
# e. amendment A11, with the seed-1 rows of deviation D1
before
echo "$(date '+%F %T') START advance comparison (A11)"
nice -n 10 ionice -c3 "$PY" scripts/kdd_pf_advance_val.py --run kdd_dev
after $? "advance comparison (A11)"
echo "$(date '+%F %T') CHAIN DONE"
