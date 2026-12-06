# Selected frozen-result reproduction (Level 1)

Recompute selected published-experiment statistics from frozen results. This does not regenerate detector scores or reconstruct raw inputs, and requires no GPU or original server mount.

## Inputs and execution
Extract `BA-PRPAD-CS_LEVEL1_RESULTS.zip` separately after the authors approve redistribution. Pass its `reproduction_results` directory; preserve filenames and contents. The export contains 384 files, 255 with historical hash anchors. Use Python 3.10 and these direct dependencies (not a full transitive lock):

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-level1.txt
python release/run_level1.py --data /path/to/reproduction_results --out /path/to/new_audit_directory
```

Do not use Python -O. The runner checks historical source and verifier hashes, executes both suites, and writes phase reports, combined_audit.csv and status.json. Expected status: SELECTED_LEVEL1_RELEASE_CHECKS_PASS, 18 checks, 7,124 numerical records (excluding 384 file checks), maximum absolute error <= 1e-12. Use a new output directory outside the repository and frozen data trees.

## Scope and limitations
- F01: archived parcel metrics to unit summaries. F02: calibration and normalized pAUC, not independent detector scoring or full bootstrap.
- F03: selected ablation operating points, calibration/pAUC and scale summaries, not all robustness scenarios. F04: paired tests and Holm adjustment, not all frozen artifacts or final figures.
- S01: macro summary. S02: calibration strata and pAUC. S03: partial-perturbation pAUC.
- E01: confidence intervals from saved draws. E02: original transition-statistics routine and case-block bootstrap from frozen scores. E05: unit-to-macro aggregation. E06: calibration and pAUC.
- E03, E04 and DATA_QC are not independently rechecked. Figures 8–9 have separate rendering tests; see FIGURE_MAPPING.md. Figures 3–7 are not verified as final artwork. Original data-quality review warning remains applicable. Method-level and raw-data reproduction are not claimed.

Both individual suites passed on the authors' server (Python 3.10.21, NumPy 1.26.4, pandas 2.2.3). See REPRODUCTION.md for the historical workflow and unresolved release blockers.
