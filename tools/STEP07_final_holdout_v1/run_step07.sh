#!/bin/bash
set -uo pipefail
BASE=${BASE:-/data/sy/BA-PRAD}
PY=${PY:-/data/sy/envs/ba_prpad_paper2/bin/python}
CODE=$(cd "$(dirname "$0")" && pwd)
S4=${STEP04_ROOT:-$BASE/supplement_P0_P1/STEP04_20261129_135620_17320}
S5=${STEP05_ROOT:-$BASE/supplement_P0_P1/STEP05_PATHA_20261129_160229_43278}
S6=${STEP06_ROOT:-$BASE/STEP06_dual_branch_final_v1/run_20261129_174507_43168}
S6ZIP=${STEP06_ZIP:-$S6/STEP06_RESULTS_FIX01_20261129_180441_62119.zip}
WORKERS=${WORKERS:-3}
OUT=${OUT:-$BASE/STEP07_final_holdout_v1/run_$(date +%Y%m%d_%H%M%S)_$$}
if [ -e "$OUT" ]; then echo "STOP: output exists $OUT"; exit 1; fi
mkdir -p "$OUT" || exit 1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
{
echo "OUTPUT_DIR=$OUT"; echo "AVAILABLE_CPUS=$(nproc) WORKERS=$WORKERS"
if [ "$WORKERS" -gt "$(nproc)" ]; then WORKERS=$(nproc); fi
# Keep six-unit holdout and RGB/Stage6 jobs separate so they cannot overwrite one another.
# Run the holdout first; F has no dependency on A-E performance and is attempted even on an A-E failure.
"$PY" -B "$CODE/step07.py" --base "$BASE" --step04 "$S4" --step05 "$S5" --step06 "$S6" --out "$OUT/A_E_holdout" --workers "$WORKERS"
R1=$?
"$PY" -B "$CODE/real07.py" --base "$BASE" --step06-zip "$S6ZIP" --out "$OUT/F_real_cases"
R2=$?
printf 'A_E_EXIT=%s\nF_EXIT=%s\n' "$R1" "$R2" > "$OUT/module_status.txt"
echo "STEP07_MODULES A_E_EXIT=$R1 F_EXIT=$R2"
} 2>&1 | tee "$OUT/server.log"
# Logging is now complete; package its fixed bytes.
if [ ! -f "$OUT/module_status.txt" ]; then echo "Missing module status"; exit 1; fi
R1=$(sed -n "s/^A_E_EXIT=//p" "$OUT/module_status.txt")
R2=$(sed -n "s/^F_EXIT=//p" "$OUT/module_status.txt")
"$PY" -B "$CODE/pack07.py" "$OUT"
P=$?
echo "UPLOAD_FILE=$OUT/STEP07_RESULTS_TO_UPLOAD.zip"
if [ "$R1" -ne 0 ] || [ "$R2" -ne 0 ] || [ "$P" -ne 0 ]; then exit 1; fi
