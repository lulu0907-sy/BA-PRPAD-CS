# Manuscript v7 result-figure mapping — private review

Manuscript title: Boundary-Aware Spatial Diagnosis and Parcel-Level Anomaly Screening in Sentinel-2 NDVI Time Series.

The exact v7 manuscript archive SHA256 is `d5a932371870682a0ba5b4d6cdaa879560bf6a381cde969bca87dd92ab9715bf`. The manuscript figure filenames and hashes are recorded for provenance. No manuscript PNGs are distributed here. This candidate retains the original scientific sources without modification.

| Figure | Status | Next step |
|---|---|---|
| Fig. 1 | AUTHOR_DRAWN_NO_GENERATOR_REQUIRED | Author-drawn illustration; intentionally excluded from code-generation scope. |
| Fig. 2 | AUTHOR_DRAWN_NO_GENERATOR_REQUIRED | Author-drawn illustration; intentionally excluded from code-generation scope. |
| Fig. 3 | FINAL_STATS_AVAILABLE_RENDERER_UNCONFIRMED | Historical plotting code contains BA core/boundary 13.3711/10.2083%, not final 12.9261/10.7744%. F04 draft does not replicate final panel layout. AI4Boundaries area-bin source table missing from Level 1; retain exact final data source. |
| Fig. 4 | RESELECT_RENDERER_CANDIDATE_NEW_ASSETS_MISSING | The listed inputs are OLD replay controls only: 1039730,1590591,1530037. Final manuscript: 948701,867424,1704706. Need final selected_positive_dates.csv, case_metadata.csv, plot_audit.json, verified_inputs.csv, per-case pixel_responses.csv, trajectory.csv, panel_audit.json, RGB/NDVI/mask source panels, and original command/assembly. Do not substitute old examples. |
| Fig. 5 | FINAL_STATS_AVAILABLE_RENDERER_UNCONFIRMED | Historical STEP04–06 plotting candidate is not the final date-aligned renderer. Final F02 table inputs present; F04 draft renderer only. |
| Fig. 6 | FINAL_STATS_AVAILABLE_RENDERER_UNCONFIRMED | Historical STEP05–06 plotting candidate is not final date-aligned renderer; F04 draft renderer only. Full 132-comparison figure-level replay not performed. |
| Fig. 7 | FINAL_STATS_AVAILABLE_RENDERER_UNCONFIRMED | Historical STEP07 renderer uses 103 primary cases, not final 113. Use final F02 five-dose mean, per-unit values, saved bootstrap and trackwise values. Bootstrap generation not rechecked. |
| Fig. 8 | RENDER_TEST_PASS_NOT_PIXEL_IDENTICAL | Re-rendered at 150 dpi; five source pins pass. Visually matching panel structure and annotations; different raster size. common.py is required. |
| Fig. 9 | RENDER_TEST_PASS_NOT_PIXEL_IDENTICAL | Re-rendered at 150 dpi; five source pins pass; 168 endpoints replayed. Visually matching panel structure and annotations; different raster size. common.py is required. |

## Figure 8–9 rendering

The `release/run_figures_level1.py` entry point is included. Install `requirements-figures.txt` in addition to using the Level 1 data archive. Use a new output directory outside the repo and data tree.

```bash
python release/run_figures_level1.py --data /path/to/reproduction_results --out /path/to/new_figure_audit --dpi 150
```

Expected status: `SELECTED_FIGURES_RENDER_PASS`. The original rendering scripts verify their frozen inputs. This test does not guarantee identical pixels, typography, or image resolution. Figures 1–2 are author-drawn and outside the generation scope. Figures 3–7 are not declared reproduced. Figures 3, 5–7 have identified final statistics; the F04 `plot_corrected_panels.py` produces draft panels, not the exact manuscript artwork. Fig. 4 must use the newly selected cases; original fixed cases are replay controls only.

## Statistical verification

This figure-only addition does not change the statistical verification scope.

## Publication gate

All scientific-source and data licensing gates remain applicable. No repository was created, and method-level execution remains unverified.
