# IJDE pre-submission targeted sensitivities A01–A04

**A01/A02/A04 completed on uploaded real archived scores and parcel metrics.
A03 is NOT run here: Stage 3/Stage 4 arrays and original pinned stages reside on the user's server.**

## Completed
- Replay F02 HOLD: 630 pAUC rows (6 methods × 5 doses × 7 strata × 3 tracks) matched to 1e-12; original thresholds replay exactly, 7219 HOLD background rows matched exact score keys and values.
- A01: exclude precisely the two confirmed HOLD case_uids, no changes to original scores/thresholds/fit. HOLD 574 total, 191 clean controls, 191 core cases, 192 boundary cases. Background 7192 observations. Boundary-only cases are in membership but not F02 core-detection pAUC.
- A02: same HOLD subset, remove overlapping DEV calibration case (only this case) from calibration, 95 controls/3027 observations; recompute all 101 thresholds per method using original higher quantile rule. No retraining, original scores and reference pools unchanged.
- A04: independent sensitivity of known-duplicate-excluded HOLD plus no-edge selection (483 cases), DEV no-edge selection (495 cases); fixed original thresholds, not a new edge-only calibration. Spatial rates and paired boundary weighting from 112173 non-edge common-valid records, same masks/references and archived per-record scores. Original F01/E05 macro results first replayed. Compare all, edge, non-edge. All reports distinguish macro and pooled weights.

F02 uses actual frozen doses 0.05, 0.10, 0.15, 0.20, 0.25; three planned event slots, any-method-invalid event is a miss for all six; strict greater-than threshold; pAUC normalized over actual background burden 0–30%, no extrapolation; 101-point grid. All-cases, per-dose clip gate, common-five clip gate. All 6 units and ALL pooled, operating points at calibration targets 15/20/25%. Bootstrap 10000 paired, stratified by year-tile and using original F02 method; unadjusted percentile CI (not Holm-adjusted); only ALL, all-cases and common-five tracks as in F02. A04 spatial results point estimates only. No conclusion of full spatial independence; other potential aliases, cross-year matches and original vector geometries are unresolved. No change to BARC analyses.

## A03 on server
Unzip to a new directory in /data/sy/BA-PRAD. Run:
    bash /data/sy/BA-PRAD/IJDE_A01_A04/run_A03.sh

This verifies package SHA256 and uses original exact source pins (including Stage A/B/C manifests and original Stage 3/4 hashes). If directories differ, set STAGEA/STAGEB/STAGEC to actual paths before running. Defaults are printed in script. No installation or GPU needed; use original Python env. Fresh timestamped score/evaluation output directories, fail fast with pipefail. Original data/results unchanged.

A03 reuses original F02 pixel extraction and event replay. Only IForest fit row eligibility is changed: remove all 96 original calibration identities via region+ID across years, same-year IDs across tiles, and both known overlapping year+ID pairs. Preserve original HOLD exclusion. This is conservative ID-based exclusion, not a global geometry audit. The 95 surviving calibration identities and known-de-duplicated HOLD are used for evaluation. No new calibration members or event selection. Other five method scores must be exactly equal to original archive, including NaNs; if not, evaluation stops. Check all 97 known identities excluded from fit, all model counts nonincreasing, 6 units preserved. New common-valid support may differ due to IForest model availability; report exact support counts and no silent substitution. A03 reports all methods' thresholds on resulting common calibration support, as in F02.
The script was syntax-checked and source-reviewed, not executed on real server arrays here. A03 is pending until returned evidence shows A03_EVALUATION_COMPLETE. If fails, send logs; do not change historical inputs.
The final output tar.gz is printed at end; return it for validation. 

## Reproduce locally archived statistics
    python evaluate.py --out NEW_SCREENING_DIR
    python spatial_a04.py --f01 /path/to/PAPER1_TEMPORAL_FINAL_F01_pOr3XjjV --level1 /path/to/BA-PRPAD-CS_LEVEL1_RESULTS.zip --out NEW_SPATIAL_DIR
The second script requires the external original archives (not duplicated in this zip).
