# BA-PRPAD Paper 1 — F04 data/code freeze candidate
Generated from the uploaded, completed Stage A–C and F01–F03 archives.
No new detector run, model fit, window selection or threshold selection was performed.

## Primary results
- F01: 131,401 common parcel-year-patch records; macro BA BBI −2.152 pp.
  Use `F01_overall_macro_summary.csv`, track T2_LEGACY, population new_common.
  BBI is descriptive; rates are not accuracy or confirmed false-positive rates.
  Aggregate baselines report zone-curve responses, not per-pixel labels.
- F02: corrected chronological windows; HOLD new_common_five, 113 positive cases / 339 planned slots per dose.
  BA pAUC 0.373742, CS 0.405329, difference +0.031587, 95% CI [0.009308, 0.056174].
  This is the primary contrast; other contrasts/dose CIs are unadjusted.
  CS ranks fourth, below IForestTime and tied MeanSTD/ParcelMeanSTD.
- F03: DEV only; 22 scenarios including baseline, two doses, three fixed calibration targets.
  All 132 combinations have positive end-to-end Event-time CS−BA, but CS burden increases in all 132.
  No degradation pAUC claim: only fixed-target detection statistics available.
  Core voting causes zero new boundary alerts in the tested boundary-only interventions.

## F04 statistical addition
`F04_fixed_target_paired_tests_Holm.csv`: 45 tests per cohort (5 doses × 3 calibration targets × 3 endpoints).
Case-level Wilcoxon (two-sided, asymptotic, zero differences excluded) for detected-slot count;
exact McNemar for >=2/3 and 3/3 planned-slot hits.
Invalid common event scores treated as misses. Uses frozen F02 calibration thresholds and Stage C common five-dose clip membership.
HOLD 9/45 and DEV 15/45 Holm-adjusted p<0.05; adjustment separately by cohort.
Not equal-realized-burden inference. DEV exploratory; primary pAUC bootstrap inference remains F02.
No new tests of the many F03 scenario comparisons (descriptive).

## Figure data and draft panels
`tables/` includes source result tables and the derived replicate-mean and paired-test tables.
`draft_figures/` contains 5 draft figure sets (PNG and editable SVG) and `plot_corrected_panels.py` regenerates them.
F01 statistical panels omit independent AI4Boundaries geometry panel. Fixed example draft has NDVI, old/new BA and baseline response maps, and true-date trajectories; no RGB or CS trajectories available in F01 archive. Retain verified original geometry assets and RGB assets (do not invent them); final manuscript layout and figure labels still need assembly.
Case 1039730 originally had 92/107 core BA alerts; corrected BA has zero. Keep case and report correction, not confirmed damage.
Use two-sided absolute residual score; negative shifts are perturbation direction, not detector sidedness.
Core adaptive erosion, not universally one pixel. AI4Boundaries 56.0% is mean per-polygon inward buffer area fraction, not land fraction or pixel fraction.
Three successive observed dates do not imply three successive days or true damage durations.

## Freeze protocol
Upload zip to server and extract to new directory. `verify_final_freeze.py` checks every included package file (excluding the self-referential manifest), all 160 regular result files from six uploaded archives, and 7 workflow scripts.
It writes a new verification directory, does not change original files or run detectors. A failure is not permission to repin or ignore mismatches.
This is a byte snapshot verification of result/code, not a new full rehash of historical raw inputs; original stage input manifests remain preserved in their output trees.
Final journal figure layout/legacy RGB and AI4Boundaries assets are not claimed frozen here.
