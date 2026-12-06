#!/usr/bin/env bash
set -euo pipefail
BASE=${BASE:-/data/sy/BA-PRAD}
PY=${PY:-/data/sy/envs/ba_prpad_paper2/bin/python}
PREV=${STEP04_ROOT:-$BASE/supplement_P0_P1/STEP04_20261129_135620_17320}
HERE=$(cd "$(dirname "$0")" && pwd)
RUN="$BASE/supplement_P0_P1/STEP05_PATHA_$(date +%Y%m%d_%H%M%S)_$$"
mkdir -p "$BASE/supplement_P0_P1"
mkdir "$RUN"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
printf 'OUTPUT_DIR=%s\n' "$RUN"
set +e
"$PY" -B "$HERE/step05.py" --base "$BASE" --step04 "$PREV" --out "$RUN/results" --workers "${WORKERS:-6}" 2>&1 | tee "$RUN/STEP05_server.log"
rc=${PIPESTATUS[0]}
set -e
if [ "$rc" -eq 0 ]; then echo STEP05_STATUS=PASS | tee "$RUN/STEP05_status.txt"; else echo "STEP05_STATUS=STOPPED exit=$rc" | tee "$RUN/STEP05_status.txt"; fi
"$PY" -B - "$RUN" <<'PY'
import sys, pathlib, zipfile, hashlib, json
r=pathlib.Path(sys.argv[1]); fs=sorted(p for p in r.rglob('*') if p.is_file()); m=[dict(rel=str(p.relative_to(r)),bytes=p.stat().st_size,sha256=hashlib.sha256(p.read_bytes()).hexdigest()) for p in fs]; man=r/'STEP05_file_manifest.json';man.write_text(json.dumps(m,indent=2)); z=r/'STEP05_RESULTS_TO_UPLOAD.zip'
with zipfile.ZipFile(z,'x',compression=zipfile.ZIP_DEFLATED) as f:
    for p in fs+[man]:f.write(p,p.relative_to(r))
print('UPLOAD_FILE='+str(z))
PY
exit "$rc"
