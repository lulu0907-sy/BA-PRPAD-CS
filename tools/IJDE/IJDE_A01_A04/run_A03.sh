#!/usr/bin/env bash
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
BASE=${BASE:-/data/sy/BA-PRAD}
PY=${PY:-/data/sy/envs/ba_prpad_paper2/bin/python}
STAGEA=${STAGEA:-"$BASE/PAPER1_TEMPORAL_STAGEA_GRdDyHFC"}
STAGEB=${STAGEB:-"$BASE/PAPER1_TEMPORAL_STAGEB_FIX02_wtaKbF42"}
STAGEC=${STAGEC:-"$BASE/PAPER1_TEMPORAL_STAGEC_FIX01_WT7Whkvw"}
cd "$HERE"
sha256sum -c SHA256SUMS.txt
for p in "$STAGEA" "$STAGEB" "$STAGEC"; do
    test -d "$p" || { echo "MISSING_INPUT_DIR=$p"; exit 2; }
done
"$PY" -B -c 'import numpy,pandas,sklearn; print("ENV",numpy.__version__,pandas.__version__,sklearn.__version__)'
STAMP=$(date +%Y%m%d_%H%M%S)_$$
OUT="$BASE/IJDE_A03_STRICT_$STAMP"
EVAL="$BASE/IJDE_A03_EVAL_$STAMP"
mkdir "$OUT"
echo "STRICT_OUTPUT=$OUT"
"$PY" -B -u "$HERE/a03_strict_f02.py" --base "$BASE" --stagea "$STAGEA" --stageb "$STAGEB" --stagec "$STAGEC" --out "$OUT" 2>&1 | tee "$OUT/audit.log"
"$PY" -B -u "$HERE/evaluate.py" --strict-scores "$OUT" --out "$EVAL" 2>&1 | tee "$EVAL.log"
PACKAGE="$BASE/IJDE_A03_EVIDENCE_$STAMP.tar.gz"
tar -czf "$PACKAGE" -C "$BASE" "$(basename "$OUT")" "$(basename "$EVAL")" "$(basename "$EVAL").log"
sha256sum "$PACKAGE"
echo "PACKAGE=$PACKAGE"
echo "A03_SERVER_RUN_COMPLETE"
