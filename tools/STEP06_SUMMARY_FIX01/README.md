# STEP06 summary-only recovery FIX01
The server log shows all six unit workers completed; original dual06.py failed at `at.gt` (DataFrame.gt method) in the final pAUC table. This package never invokes formal workers, recomputes scenarios, changes thresholds, or overwrites the original B_formal. It reads all existing unit files, checks counts and validity, restores calibration scores from clean ablation records, verifies 12 saved threshold points and STEP05 cached BA/CS scores, and writes reconstructed summary tables into a new directory. It records current source hashes (not a preexisting cryptographic seal). Uses the existing code package to retain the exact aggregation and pAUC convention. After summary PASS, optionally runs original real-case preview separately (NDVI only, not certified Table 1 maps). Set RUN_PREVIEW=0 to skip preview. Original exit code remains 1; recovery has separate status. A new uniquely named ZIP contains original unit outputs, logs and recovery outputs.

Upload ZIP to /data/sy/BA-PRAD/tools and unzip -n. Run:
```
BASE=/data/sy/BA-PRAD
bash "$BASE/tools/STEP06_SUMMARY_FIX01/run_summary_fix01.sh"
```
Default source is run_20261129_174507_43168. Override RUN explicitly only for the intended failed run. No GPU or multiworker run is required. Expected: SUMMARY_UNIT_CACHE_PASS x6, SUMMARY_THRESHOLDS_REPLAY_PASS 12/12, STEP06_SUMMARY_FIX01_PASS, SUMMARY_FIX01_EXIT=0, UPLOAD_FILE=... . Preview exit is separate. If any recovery check fails, upload the diagnostic ZIP, don't rerun the original automatically.

Local checks: Python and Bash syntax; actual uploaded STEP04/05 data clean reconstruction 5947 rows and zero BA/CS score difference; known six BA/CS threshold rows and synthetic stand-ins for the six all-vote threshold rows; pAUC reconstruction using real BA/CS scores (0.424734 and 0.486094 at 0.25 on the common track), synthetic all-vote columns for functionality only. Server unit caches not locally accessible; full recovery pending server execution.
