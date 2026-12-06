#!/usr/bin/env bash
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
BASE=${BASE:-/data/sy/BA-PRAD}
PY=${PY:-/data/sy/envs/ba_prpad_paper2/bin/python}
CODE=${CODE:-$BASE/tools/STEP06_dual_branch_final_v1}
RUN=${RUN:-$BASE/STEP06_dual_branch_final_v1/run_20261129_174507_43168}
STEP04_ROOT=${STEP04_ROOT:-$BASE/supplement_P0_P1/STEP04_20261129_135620_17320}
STEP05_ROOT=${STEP05_ROOT:-$BASE/supplement_P0_P1/STEP05_PATHA_20261129_160229_43278}
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
[[ -d "$RUN/B_formal" && -d "$RUN/A_statistics" ]] || { echo 'STOP: previous run missing'; exit 2; }
# Never start workers or overwrite the failed B_formal directory. Each repair has unique paths.
TAG=$(date +%Y%m%d_%H%M%S)_$$
FIX="$RUN/B_formal_summary_FIX01_$TAG"
PREVIEW="$RUN/C_real_preview_FIX01_$TAG"
LOG="$RUN/summary_FIX01_$TAG.log"
echo "SOURCE_RUN=$RUN"
echo "SUMMARY_OUT=$FIX"
set +e
"$PY" -B "$HERE/resume_summary.py" --code "$CODE" --run "$RUN" --step04 "$STEP04_ROOT" --step05 "$STEP05_ROOT" --out "$FIX" 2>&1 | tee "$LOG"
R=${PIPESTATUS[0]}
P=99
if [[ "$R" -eq 0 && "${RUN_PREVIEW:-1}" == 1 ]]; then
  "$PY" -B "$CODE/real_preview06.py" --base "$BASE" --stats "$RUN/A_statistics" --out "$PREVIEW" 2>&1 | tee "$RUN/preview_FIX01_$TAG.log"
  P=${PIPESTATUS[0]}
fi
set -e
printf 'SUMMARY_FIX01_EXIT=%s\nREAL_PREVIEW_EXIT=%s\nSUMMARY_DIR=%s\nPREVIEW_DIR=%s\nORIGINAL_FORMAL_EXIT_PRESERVED=1\n' "$R" "$P" "$FIX" "$PREVIEW" > "$RUN/recovery_status_$TAG.txt"
echo "SUMMARY_FIX01_EXIT=$R REAL_PREVIEW_EXIT=$P"
# Pack without replacing any existing package or original run manifest.
"$PY" -B "$HERE/pack_recovery.py" "$RUN" "$TAG"
exit "$R"
