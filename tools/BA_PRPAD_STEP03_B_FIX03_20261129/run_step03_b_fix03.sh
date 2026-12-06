#!/usr/bin/env bash
set -euo pipefail
BASE=/data/sy/BA-PRAD
SCRIPTS="$BASE/tools/BA_PRPAD_STEP03_B_FIX03_20261129"
mkdir -p "$BASE/supplement_P0_P1" "$BASE/logs"
PY=""
for p in /data/sy/envs/ba_prpad_paper2/bin/python /home/sy/miniforge3/bin/python /usr/bin/python3; do
  if [ -x "$p" ] && "$p" -c 'import numpy,pandas,sklearn' >/dev/null 2>&1; then PY="$p";break;fi
done
if [ -z "$PY" ];then echo 'STOP: no suitable existing Python environment' >&2;exit 2;fi
RUNID="STEP03_B_FIX03_$(date +%Y%m%d_%H%M%S)_$$"
OUT="$BASE/supplement_P0_P1/$RUNID"
if [ -e "$OUT" ];then echo "STOP: existing output $OUT" >&2;exit 3;fi
mkdir "$OUT"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
LOG="$OUT/STEP03_server.log"
echo "OUTPUT_DIR=$OUT"
set +e
{
  echo "BEGIN $(date -Is) PY=$PY RUNID=$RUNID"
  "$PY" -c 'import numpy,pandas,sklearn;print("VERSIONS",numpy.__version__,pandas.__version__,sklearn.__version__)'
  echo 'PHASE_B_ONLY: historical NPY case index + SHA-pinned IForest inputs + frozen replay + 5 method fixed NDVI dose comparison'
  "$PY" -B "$SCRIPTS/step03_p1_five_methods.py" --base "$BASE" --out "$OUT/B_p1_five_methods" || exit $?
  echo "PHASE_B_COMPLETE $(date -Is)"
} 2>&1 | tee "$LOG"
phase_rc=${PIPESTATUS[0]}
set -e
if [ "$phase_rc" -eq 0 ];then
  echo 'STEP03_B_FIX03_STATUS=PASS' | tee "$OUT/STEP03_status.txt"
else
  echo "STEP03_B_FIX03_STATUS=STOPPED_OR_PARTIAL phase_exit_code=$phase_rc" | tee "$OUT/STEP03_status.txt"
fi
"$PY" -B "$SCRIPTS/step03_pack.py" --root "$OUT"
echo "UPLOAD_FILE=$OUT/STEP03_RESULTS_TO_UPLOAD.zip"
exit "$phase_rc"
