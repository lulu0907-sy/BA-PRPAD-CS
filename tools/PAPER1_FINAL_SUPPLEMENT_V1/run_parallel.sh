#!/usr/bin/env bash
# No historical write. Independent process groups; monitor three logs.
set -u
BASE=${BASE:-/data/sy/BA-PRAD}
PY=${PY:-/data/sy/envs/ba_prpad_paper2/bin/python}
CODE=$(cd -- "$(dirname -- "$0")" && pwd)
export BASE PY OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
OUT="$BASE/PAPER1_FINAL_SUPPLEMENT_V1/run_$(date +%Y%m%d_%H%M%S)_$$"
mkdir -p "$OUT" || exit 1
printf 'OUTPUT_DIR=%s\n' "$OUT"
"$PY" -B "$CODE/resolve_inputs.py" --base "$BASE" > "$OUT/input_paths.sh" 2> "$OUT/input_resolution.log" || { cat "$OUT/input_resolution.log"; exit 1; }
source "$OUT/input_paths.sh"
cat "$OUT/input_paths.sh"
CPUS=$(nproc); MEMKB=$(awk '/MemAvailable:/{print $2}' /proc/meminfo); echo "AVAILABLE_CPUS=$CPUS MEM_AVAILABLE_KB=$MEMKB"
# Check quota on cgroup v1/v2 including ancestors; physical/logical affinity alone can overstate quota.
read -r EFFECTIVE MEM_GB < <("$PY" -B "$CODE/resource_limits.py")
if (( EFFECTIVE >= 12 && MEM_GB >= 24 )); then DEFAULT1=4; DEFAULT2=2; DEFAULT3=3
elif (( EFFECTIVE >= 6 && MEM_GB >= 16 )); then DEFAULT1=3; DEFAULT2=1; DEFAULT3=2
else DEFAULT1=1; DEFAULT2=1; DEFAULT3=1; fi
W1=${S01_WORKERS:-$DEFAULT1}; W2=${S02_WORKERS:-$DEFAULT2}; W3=${S03_WORKERS:-$DEFAULT3}
for w in "$W1" "$W2" "$W3"; do [[ $w =~ ^[1-6]$ ]] || { echo 'Workers must be 1..6'; exit 1; }; done
printf 'EFFECTIVE_CPU=%s AVAILABLE_GIB=%s WORKERS=%s/%s/%s\n' "$EFFECTIVE" "$MEM_GB" "$W1" "$W2" "$W3"
if (( EFFECTIVE < 3 )); then echo 'WARNING: all three jobs start together, but CPU quota/affinity limits actual parallel throughput.'; fi
if (( MEM_GB < 8 )); then echo 'BLOCKED: <8 GiB available; parallel runs could exhaust memory. No jobs started.'; exit 1; fi
printf '%s\n' "$W1,$W2,$W3" > "$OUT/worker_config.txt"
common=(--base "$BASE" --stagea "$STAGEA" --stageb "$STAGEB" --stagec "$STAGEC" --f02 "$F02")
"$PY" -B "$CODE/s01.py" --base "$BASE" --f01 "$F01" --stagea "$STAGEA" --out "$OUT/S01" --workers "$W1" > "$OUT/S01.log" 2>&1 & P1=$!
"$PY" -B "$CODE/s02.py" "${common[@]}" --out "$OUT/S02" --workers "$W2" > "$OUT/S02.log" 2>&1 & P2=$!
"$PY" -B "$CODE/s03.py" "${common[@]}" --out "$OUT/S03" --workers "$W3" > "$OUT/S03.log" 2>&1 & P3=$!
printf 'S01_PID=%s\nS02_PID=%s\nS03_PID=%s\n' "$P1" "$P2" "$P3" | tee "$OUT/pids.txt"
wait "$P1"; R1=$?; wait "$P2"; R2=$?; wait "$P3"; R3=$?
printf 'S01_EXIT=%s\nS02_EXIT=%s\nS03_EXIT=%s\n' "$R1" "$R2" "$R3" | tee "$OUT/module_status.txt"
"$PY" -B "$CODE/pack_results.py" "$OUT" "$R1" "$R2" "$R3"
PK=$?; echo "OUTPUT_DIR=$OUT"
if (( R1 || R2 || R3 || PK )); then exit 1; fi
