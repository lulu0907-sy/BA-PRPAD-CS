#!/bin/bash
set -uo pipefail
BASE=${BASE:-/data/sy/BA-PRAD}
PY=${PY:-/data/sy/envs/ba_prpad_paper2/bin/python}
RUN=${RUN:-$BASE/STEP07_final_holdout_v1/run_20261129_202816_20308}
S6ZIP=${STEP06_ZIP:-$BASE/STEP06_dual_branch_final_v1/run_20261129_174507_43168/STEP06_RESULTS_FIX01_20261129_180441_62119.zip}
CODE=$(cd "$(dirname "$0")" && pwd)
OLD="$BASE/tools/STEP07_final_holdout_v1"
OUT="$RUN/F_ARCHIVE_FIX02_$(date +%Y%m%d_%H%M%S)_$$"
if [ ! -f "$RUN/STEP07_RESULTS_TO_UPLOAD.zip" ] || ! grep -qx 'A_E_EXIT=0' "$RUN/module_status.txt"; then echo 'STOP: original A-E not complete'; exit 1; fi
mkdir "$OUT" || exit 1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
printf 'SOURCE_RUN=%s\n' "$RUN" | tee "$OUT/source.txt"
sha256sum "$RUN/STEP07_RESULTS_TO_UPLOAD.zip" >> "$OUT/source.txt" || exit 1
"$PY" -B "$CODE/real07_fix02.py" --base "$BASE" --step06-zip "$S6ZIP" --out "$OUT/F_real_cases" 2>&1 | tee "$OUT/fix02.log"
RC=${PIPESTATUS[0]}
printf 'F_FIX02_EXIT=%s\n' "$RC" | tee "$OUT/module_status.txt"
"$PY" -B "$OLD/pack07.py" "$OUT" || exit 1
echo "UPLOAD_FILE=$OUT/STEP07_RESULTS_TO_UPLOAD.zip"
exit "$RC"
