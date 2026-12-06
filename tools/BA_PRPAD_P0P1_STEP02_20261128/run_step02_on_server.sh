#!/usr/bin/env bash
set -euo pipefail
BASE=/data/sy/BA-PRAD
TOOL_DIR="$BASE/tools/BA_PRPAD_P0P1_STEP02_20261128"
OUTROOT="$BASE/supplement_P0_P1"
mkdir -p "$OUTROOT" "$BASE/logs"

# STEP01 used /home/sy/miniforge3/bin/python, but its optional table
# preview reported numpy missing. Prefer a Python with numpy available.
PY=""
for candidate in \
  /home/sy/miniforge3/bin/python \
  /data/sy/envs/proagro_p2_geo/bin/python \
  /data/sy/BA-PRAD/envs/p0p1/bin/python \
  "$(command -v python3 || true)"; do
  if [[ -n "$candidate" && -x "$candidate" ]] && "$candidate" -c 'import numpy' >/dev/null 2>&1; then
    PY="$candidate";break
  fi
done
if [[ -z "$PY" ]]; then
  echo 'NO_NUMPY_PYTHON_FOUND. Create isolated env first:' >&2
  echo '  /home/sy/miniforge3/bin/conda create -y --prefix /data/sy/BA-PRAD/envs/p0p1 python=3.11 numpy matplotlib' >&2
  echo 'Then rerun this script. Do not install into the historical BA-PRPAD project env.' >&2
  exit 3
fi

echo "STEP02_PY=$PY"
"$PY" -c 'import numpy; print("numpy=",numpy.__version__)'
"$PY" -B "$TOOL_DIR/selftest_synthetic.py"

echo '===== P0 five-method fair threshold analysis ====='
"$PY" -B "$TOOL_DIR/step02_p0_from_frozen_masks.py" \
  --base "$BASE" \
  --out "$OUTROOT/STEP02_P0_equal_burden_v1" \
  2>&1 | tee "$BASE/logs/BA_PRPAD_STEP02_P0_$(date +%Y%m%d_%H%M%S).log"

echo '===== P1 fixed-delta generation and BA-only initial sensitivity ====='
"$PY" -B "$TOOL_DIR/step02_p1_fixed_delta_cases.py" \
  --base "$BASE" --deltas 0.05,0.10,0.15 --materialize \
  --out "$OUTROOT/STEP02_P1_fixed_delta_v1" \
  2>&1 | tee "$BASE/logs/BA_PRPAD_STEP02_P1_$(date +%Y%m%d_%H%M%S).log"

echo '===== Collect small report only (no 1728 NPZ files) ====='
"$PY" -B "$TOOL_DIR/step02_collect_report.py" --base "$BASE"
echo 'NO_SOURCE_FILES_MODIFIED; NO_FIVE_METHOD_P1_RESULT_CLAIMED'
