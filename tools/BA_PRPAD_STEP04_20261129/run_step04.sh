#!/usr/bin/env bash
set -euo pipefail
BASE=${BA_PRPAD_BASE:-/data/sy/BA-PRAD}
SCRIPTS=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
PY=/data/sy/envs/ba_prpad_paper2/bin/python
[ -x "$PY" ] || { echo "STOP: missing existing python $PY" >&2; exit 2; }
mkdir -p "$BASE/supplement_P0_P1"
OUT="$BASE/supplement_P0_P1/STEP04_$(date +%Y%m%d_%H%M%S)_$$"
mkdir "$OUT"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1
printf 'OUTPUT_DIR=%s\n' "$OUT"
set +e
"$PY" -B -u "$SCRIPTS/step04.py" --base "$BASE" --out "$OUT/five_doses" 2>&1 | tee "$OUT/STEP04_server.log"
rc=${PIPESTATUS[0]}
set -e
if [ "$rc" -eq 0 ]; then echo 'STEP04_STATUS=PASS' | tee "$OUT/STEP04_status.txt"; else echo "STEP04_STATUS=STOPPED_OR_PARTIAL phase_exit_code=$rc" | tee "$OUT/STEP04_status.txt"; fi
"$PY" -B "$SCRIPTS/pack.py" "$OUT"
echo "UPLOAD_FILE=$OUT/STEP04_RESULTS_TO_UPLOAD.zip"
exit "$rc"
