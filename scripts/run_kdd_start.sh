#!/usr/bin/env bash
# KDD experiment E1 (start-position prior), EVALUATION chain: run id kdd_start, folds test and few_shot_heldout.
# Pre-registration: reports/kdd/prereg_E1_start_prior.md. Runs only after the validation chain
# (scripts/run_kdd_start_val.sh) and after reports/kdd/start_prior_frozen.json holds the frozen values:
#   {"spacing_m": 10, "shrink": 1, "n_max": 400000}   (optional: "n_max_by_radius": {"5000": 200000},
#   "radii_w05": [250, 1000, 2500, 5000], "radii_w15": [250, 1000, 2500, 5000])
# Rows, for the five-minute cohort (manifests/icde_agent_cohort.csv) and then the fifteen-minute cohort
# (manifests/cohort_v11_episodes.csv):
#   exact start, heading unknown (unchanged code path): map_pf_steer O-M-Hm, map_pf_steer_lineage F-M-Hm,
#     map_pf_none_lineage F-M-Hm, map_beam_steer F-M-Hm
#   exact start, heading unknown, vectorised advance (stem suffix _vec; like-for-like sensitivity rows, because every
#     disc row of the filter uses that advance and it does not have the distribution of the per-edge advance):
#     map_pf_steer O-M-Hm, map_pf_steer_lineage F-M-Hm, map_pf_none_lineage F-M-Hm
#   disc of radius R: map_pf_steer O-M-Hm and map_pf_steer_lineage F-M-Hm at every radius; map_pf_none_lineage at
#     250 and 1000 m; map_beam_steer at 250 m
# then score.py and scripts/kdd_start_tables.py. Stems: <baseline>__<group> (R = 0), <baseline>_vec__<group>,
# <baseline>_r<R>__<group>.
# One sequential chain, memory gate before every step, nice + ionice, every step resumes from its flushed parts.
# Usage: PYTHON=<project interpreter> run_kdd_start.sh [pid-to-wait-for] > logs/kdd_start.log 2>&1.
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
GATE_MB=${GATE_MB:-12000}
WORKERS=${WORKERS:-2}
FROZEN=${FROZEN:-reports/kdd/start_prior_frozen.json}
if [ ! -f "$FROZEN" ]; then
  echo "missing $FROZEN: run the validation chain and freeze the spacing first"
  exit 1
fi
# the frozen file is checked once, before anything runs: a malformed value must stop the chain here, not inside a step
FROZEN_FILE="$FROZEN" "$PY" - <<'PYEOF' || { echo "invalid $FROZEN: nothing was run"; exit 1; }
import json, os, sys
d = json.load(open(os.environ["FROZEN_FILE"]))
ok_radii = {250, 1000, 2500, 5000}
err = []
if not isinstance(d, dict):
    sys.exit("the frozen file is not a JSON object")
if not (isinstance(d.get("spacing_m"), (int, float)) and not isinstance(d.get("spacing_m"), bool) and d["spacing_m"] > 0):
    err.append("spacing_m must be a positive number")
if d.get("shrink") not in (0, 1) or isinstance(d.get("shrink"), bool):
    err.append("shrink must be 0 or 1")
def pos_int(v):
    return isinstance(v, int) and not isinstance(v, bool) and v > 0
if "n_max" in d and not pos_int(d["n_max"]):
    err.append("n_max must be a positive integer")
nb = d.get("n_max_by_radius", {})
if not isinstance(nb, dict) or not all(str(k).isdigit() and int(k) in ok_radii and pos_int(v) for k, v in nb.items()):
    err.append("n_max_by_radius must map a radius (250, 1000, 2500, 5000) to a positive integer")
for k in ("radii_w05", "radii_w15"):
    if k in d and not (isinstance(d[k], list) and all(isinstance(r, int) and not isinstance(r, bool) and r in ok_radii for r in d[k])):
        err.append(f"{k} must be a list of radii out of 250, 1000, 2500, 5000")
if err:
    sys.exit("; ".join(err))
PYEOF
WAIT_PID=${1:-0}
while [ "$WAIT_PID" -gt 0 ] && kill -0 "$WAIT_PID" 2>/dev/null; do sleep 30; done
TILES=$("$PY" -c "import sys; sys.path.insert(0, 'src'); from cantraj import paths; print(paths.BENCH + '/maps/tiles_v2')") || exit 1
frozen() {               # frozen <python expression over d>: one value from the frozen file
  "$PY" -c "import json; d = json.load(open('$FROZEN')); print($1)"
}
PPM=$(frozen "1.0 / float(d['spacing_m'])") || exit 1
SHRINK=$(frozen "int(d['shrink'])") || exit 1
RADII_W05=$(frozen "' '.join(str(int(r)) for r in d.get('radii_w05', [250, 1000, 2500, 5000]))") || exit 1
RADII_W15=$(frozen "' '.join(str(int(r)) for r in d.get('radii_w15', [250, 1000, 2500, 5000]))") || exit 1
set_of() {               # --set string of the filter rows at radius $1; fails (return 1) when the frozen value cannot be read
  nmax=$(frozen "int(d.get('n_max_by_radius', {}).get('$1', d.get('n_max', 400000)))") || return 1
  [ -n "$nmax" ] || return 1
  echo "ppm=$PPM,vec=1,shrink=$SHRINK,n_max=$nmax"
}
COMMON="--run kdd_start --version v1.1 --manifest manifests/episode_manifest_v1.parquet --eligible-only --folds test few_shot_heldout --tiles-dir $TILES --map-episodes manifests/episode_map_v11.parquet --resume --flush-min 15 --workers $WORKERS"
C05="$COMMON --wins w05 --episodes-file manifests/icde_agent_cohort.csv"
C15="$COMMON --wins w15 --episodes-file manifests/cohort_v11_episodes.csv"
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
score() {
  gate
  echo "$(date '+%F %T') START score $*"
  nice -n 10 ionice -c3 "$PY" scripts/score.py --manifest manifests/episode_manifest_v1.parquet --eligible-only --workers 2 --resume "$@"
  rc=$?
  echo "$(date '+%F %T') END rc=$rc score $*"
}
cohort() {               # cohort "<common flags>" "<radii>"
  C=$1; RADII=$2
  # exact start, heading unknown: the unchanged code path (the R = 0 rows of every decoder)
  run --baselines map_pf_steer_lineage --group G3 --protocols F-M-Hm $C
  run --baselines map_pf_steer --group G3 --protocols O-M-Hm $C
  run --baselines map_pf_none_lineage --group G1 --protocols F-M-Hm $C
  run --baselines map_beam_steer --group G3 --protocols F-M-Hm $C
  # exact start, heading unknown, vectorised advance: like-for-like sensitivity rows for the disc rows of the filter
  run --baselines map_pf_steer_lineage --group G3 --protocols F-M-Hm --set "vec=1" --stem-suffix "_vec" $C
  run --baselines map_pf_steer --group G3 --protocols O-M-Hm --set "vec=1" --stem-suffix "_vec" $C
  run --baselines map_pf_none_lineage --group G1 --protocols F-M-Hm --set "vec=1" --stem-suffix "_vec" $C
  # disc of radius R, no start heading
  for R in $RADII; do
    S=$(set_of "$R") || { echo "$(date '+%F %T') cannot read the frozen values for radius $R: chain stopped"; exit 1; }
    run --baselines map_pf_steer_lineage --group G3 --protocols F-M-Hm --start-prior "radius_m=$R" --set "$S" --stem-suffix "_r$R" $C
    run --baselines map_pf_steer --group G3 --protocols O-M-Hm --start-prior "radius_m=$R" --set "$S" --stem-suffix "_r$R" $C
  done
  for R in 250 1000; do
    S=$(set_of "$R") || { echo "$(date '+%F %T') cannot read the frozen values for radius $R: chain stopped"; exit 1; }
    run --baselines map_pf_none_lineage --group G1 --protocols F-M-Hm --start-prior "radius_m=$R" --set "$S" --stem-suffix "_r$R" $C
  done
  run --baselines map_beam_steer --group G3 --protocols F-M-Hm --start-prior radius_m=250 --stem-suffix "_r250" $C
}
echo "$(date '+%F %T') frozen: ppm=$PPM shrink=$SHRINK radii w05: $RADII_W05, w15: $RADII_W15"
cohort "$C05" "$RADII_W05"
score --run kdd_start --folds test few_shot_heldout
cohort "$C15" "$RADII_W15"
score --run kdd_start --folds test few_shot_heldout
gate
echo "$(date '+%F %T') START tables"
nice -n 10 ionice -c3 "$PY" scripts/kdd_start_tables.py --run kdd_start --frozen "$FROZEN"
rc=$?
echo "$(date '+%F %T') END rc=$rc tables"
echo "$(date '+%F %T') CHAIN DONE"
