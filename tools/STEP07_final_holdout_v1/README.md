# BA-PRPAD-CS STEP07 final holdout v1

Only A–F; no G, no STEP08, no new parameter or formula search. Independent case-level holdout in the same six units, not external geography or real-damage labels. Preserve all historical outputs. The runtime needs NumPy, pandas, SciPy, sklearn, Matplotlib and netCDF4 for F. All fit/input/source files are read only; outputs in a new timestamped directory.

## Launch

Upload `STEP07_final_holdout_v1_20261129.zip` to `/data/sy/BA-PRAD/tools/`, unzip there with `unzip -n`, start a screen. Run:

```bash
export BASE=/data/sy/BA-PRAD
export PY=/data/sy/envs/ba_prpad_paper2/bin/python
export WORKERS=3
bash "$BASE/tools/STEP07_final_holdout_v1/run_step07.sh"
```

Three workers by default (31 GiB RAM; per-unit IForest model collections can be large); six allowed if memory available, with all internal numerical-library threads set to 1. No GPU. A–E uses Stage3/4 NPY, not raw NC. F reads only the three locked raw NC patches. No time guarantee. The known STEP04/05/06 paths are defaults in the wrapper; they can be overridden explicitly. The six-unit computation is parallel; F is separate and attempted after A–E even if A–E fails. Logs and any partial outputs are packaged; never overwrite old results.

## A–E protocol

- Pin old 576 case index, both pilot manifests against the historical pool audit, `full_candidate_pool_holdout.npy`, historical mean/median Stage4 tables, original baseline source and STEP04/05 manifests. Explicit Stage3 path translation from historical output root. No recursive guessing for Stage4. Old calibration: 96 original cases only, grid q=0...1 in 0.01 increments for all six methods. Reproduce six STEP06 thresholds exactly. New 192 backgrounds are test-only.
- New 576 planned cases, 96 per unit, 32 each core/boundary/clean. Exclude old and pilot UIDs and region+parcel_id conservatively across years; prevent new duplicates the same way. Reuse original Stage15b minimum-cost exact marginal allocation (8 per boundary/size quartile per type), not equal forced joint-cell quotas. Equal feasible joint allocation across types, deterministic seed 70729 and SHA256 priority. Case selection frozen before scoring, no score/scale/clip feasibility selection. Ineligible strata or missing pilot identity block instead of loosening constraints.
- Event stage scheduled cyclically (11 early, 11 middle, 10 late per type/unit); a three-consecutive-observed-slot window selected deterministically using target-region observation availability only. No replacing cases based on results. Missing window/reference is recorded and counted as missed event slots in end-to-end evaluation. Report valid coverage. Background denominators common-valid across six methods; empty entire background case triggers a blocker instead of silently dropping it.
- Exclude all newly selected region+parcel_id identities from same-region training/reference populations across both years, including IForest fit. This is stricter than original target-LOO protocol and changes reference population. Retain original frozen threshold grid; report actual burden drift. For ParcelMeanSTD no target-containing fallback allowed. Historical candidate pool itself is eligibility-filtered; not population-representative. No physical polygon disjointness claim. BA/CS exact STEP05 float32 order-statistic scores, tau=.40 and intra+inter scale coefficient 1. No other new candidates evaluated.
- Five fixed doses .05/.10/.15/.20/.25; core/boundary injection as STEP04; clipping lower bound -.1, gate case 5%, any event time 10%. Three tracks. Same method-common positive denominator (all planned event slots including invalid; flag valid slots separately). No new 2.5sigma or Stage19 experiments.
- Report frozen calibration target 15/20/25%, actual burden, majority/complete, descriptive pAUC/actual-burden interpolation separately. IForest global score cutoff, not native group-specific threshold. No extrapolation when actual background range does not cover 0–30%. Primary common-five-dose mean: stratified case-level paired bootstrap 10000, resampling positives and new backgrounds with shared weights across doses and methods, fixed original calibration grid; Wilcoxon and exact McNemar 45 tests, Holm. Six units directions and pre-existing diagnostic thresholds in `science_decision.json`. No guarantee of passing scientific gates; no follow-on tuning.

## F protocol

- Use exact STEP06 zip and three original locked IDs/assets, verify embedded SHA256, clean NPZ and common manifest membership. Reconstruct original Stage6 maps using original Stage6 formulas, compare per-zone counts at the selected time against original archived Stage6 tables. Stage6 BA includes its historical floor, unlike Stage16's invalid-reference protocol. Save comparison to Stage16 pixel masks for transparency. Matching aggregate counts is not proof of an archived pixel-mask replay.
- Raw NC B04/B03/B02 and B08, parcel ID raster, check integer pixel indices, unique orientation and NDVI identity over all observed times, band time/grid alignment. No invented RGB or guessed time mapping; blocked cases remain recorded and never replaced. Original common manifest contains 131401 parcel rows without time; time-level common cohort membership cannot be verified from it alone. Final figure can be called reconstructed Stage6 response with matching selected-time counts, not complete Table1 replay. Only 3/3 RGB/count matches generate final PDF/TIFF; otherwise a clearly labeled partial preview and audit.
- No original raw NC available locally, so no real RGB/Stage6 run has been performed. If a source table is missing or NC schema differs, F reports BLOCKED, while A–E results remain valid. A source-identity/format issue can be repaired within STEP07 only without changing science or resampling.

## Key outputs

`A_E_holdout/case_plan.csv`, `allocation.csv`, `plan_lock.json`, `threshold_grid.csv`, `pauc.csv`, `calibrated.csv`, `curves.csv`, `actual_burden_descriptive.csv`, `bootstrap.csv`, `paired_tests.csv`, `unit_pauc.csv`, `unit_direction.csv`, `science_decision.json`, `clipping.csv`, `boundary_invariance.csv`, per-unit caches/audits. `F_real_cases/case*_audit.json`, `stage6_count_replay.csv` and figure only if all pass. `module_status.txt`, `server.log`, `file_manifest.json`, `STEP07_RESULTS_TO_UPLOAD.zip`.

## Local checks

Actual STEP04/05 result manifests and all six old BA/CS fixed thresholds reproduced (606 grid points, 0 error at 6 checked thresholds). STEP06 unit -0.25 table confirms 6/6 positive. Exact BA/CS scoring parity tested against frozen STEP05 on synthetic valid/invalid data; boundary invariant; historical min-cost allocation tested with empty joint cells. Full summary executed on 576 synthetic cases, 34560 event records, 630 pAUC rows, 45 tests, 960 boundary checks, 40 mock bootstrap draws; production 10000. No new server fit/score results obtained locally. Python/shell syntax checks. Server data and real NC schema are not available in this environment, so actual A–F end-to-end execution is unverified.
