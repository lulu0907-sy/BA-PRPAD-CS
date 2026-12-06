#!/usr/bin/env bash
set -euo pipefail
BASE=/data/sy/BA-PRAD
PY=/home/sy/miniforge3/bin/python
SCRIPT="$BASE/tools/step01_preflight.py"
[[ -f "$SCRIPT" ]] || { echo "MISSING: $SCRIPT" >&2; exit 2; }
[[ -x "$PY" ]] || { echo "MISSING: $PY" >&2; exit 2; }
mkdir -p "$BASE/logs"
LOG="$BASE/logs/BA_PRPAD_P0P1_step01_$(date +%Y%m%d_%H%M%S).log"
"$PY" -B "$SCRIPT" --base "$BASE" 2>&1 | tee "$LOG"
echo "STEP01_LOG=$LOG"
