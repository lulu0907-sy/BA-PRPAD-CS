#!/usr/bin/env bash
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
BASE=${BASE:-/data/sy/BA-PRAD}
PY=${PY:-/data/sy/envs/ba_prpad_paper2/bin/python}
STEP04_ROOT=${STEP04_ROOT:-$BASE/supplement_P0_P1/STEP04_20261129_135620_17320}
STEP05_ROOT=${STEP05_ROOT:-$BASE/supplement_P0_P1/STEP05_PATHA_20261129_160229_43278}
WORKERS=${WORKERS:-6}
MODE=${MODE:-all}
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
OUT="$BASE/STEP06_dual_branch_final_v1/run_$(date +%Y%m%d_%H%M%S)_$$"
mkdir -p "$OUT"
echo "OUTPUT_DIR=$OUT"
set +e
(
set -e
"$PY" -B "$HERE/stats06.py" --step04 "$STEP04_ROOT" --step05 "$STEP05_ROOT" --out "$OUT/A_statistics" --workers 2
if [ "$MODE" = stats ]; then exit 0; fi
[ "$MODE" = all ] || { echo 'MODE must be stats or all'; exit 2; }
# Stage18 and Stage19 share inputs and six independent unit workers.
set +e
"$PY" -B "$HERE/dual06.py" --base "$BASE" --step04 "$STEP04_ROOT" --step05 "$STEP05_ROOT" --stats "$OUT/A_statistics" --out "$OUT/B_formal" --workers "$WORKERS"
R=$?
if [ "$R" -eq 0 ]; then
  "$PY" -B "$HERE/real_preview06.py" --base "$BASE" --stats "$OUT/A_statistics" --out "$OUT/C_real_preview" > "$OUT/real_preview.log" 2>&1
  P=$?
else
  P=99
fi
printf 'FORMAL_EXIT=%s\nREAL_PREVIEW_EXIT=%s\n' "$R" "$P" > "$OUT/module_status.txt"
if [ "$R" -ne 0 ]; then exit "$R"; fi
if [ "$P" -ne 0 ]; then echo 'REAL_PREVIEW_STOPPED (formal results independent)'; exit 3; fi

) 2>&1 | tee "$OUT/server.log"
RC=${PIPESTATUS[0]}
set -e
printf 'STEP06_EXIT=%s\nMODE=%s\n' "$RC" "$MODE" > "$OUT/status.txt"
"$PY" -B "$HERE/pack06.py" "$OUT"
echo "UPLOAD_FILE=$OUT/STEP06_RESULTS_TO_UPLOAD.zip"
exit "$RC"
