# STEP03-B FIX03
FIX02 incorrectly compared the byte SHA256 recorded by Stage16c for full_generated_case_index.npy with the SHA256 of the CSV export. Stage16c CASE_INDEX_PATH explicitly points to NPY. FIX03 verifies the original NPY SHA against all six historical unit manifests before any fitting, uses NPY as the source of 576 case identities, and cross-checks 13 identity/hash fields against CSV by case_uid. A genuine NPY hash or identity mismatch still stops. All FIX02 training table SHA pins, fit-summary checks, and frozen score/decision/validity checks remain. P1 doses and historical files are unchanged. Only new output directories are created. No claim of server replay success. Tested Python/shell syntax, a synthetic six-manifest NPY/CSV match (different byte hashes), and rejection of a tampered CSV identity. 

Upload zip to /data/sy/BA-PRAD/tools, then:

```bash
BASE=/data/sy/BA-PRAD
cd "$BASE/tools"
unzip -n BA_PRPAD_STEP03_B_FIX03_20261129.zip -d "$BASE/tools"
bash "$BASE/tools/BA_PRPAD_STEP03_B_FIX03_20261129/run_step03_b_fix03.sh"
```
Upload STEP03_RESULTS_TO_UPLOAD.zip, including if stopped. If true historical NPY hash differs, do not bypass. If historical inputs and counts match but IForestTime still fails, consider a separately labelled R2 baseline instead of repeated historical replay fixes.
