# Figure Mapping — IJDE Manuscript

This document describes the figure-generation workflow for the revised IJDE manuscript, *How Disturbance Coverage Alters the Effect of Within-Parcel Normalization on Sentinel-2 NDVI Anomaly Screening*.

## Current manuscript figures

| Figure | Description | Input tables |
|---|---|---|
| Fig. 1 | Study area | Author-prepared illustration |
| Fig. 2 | Dual-branch BA-PRPAD framework | Author-prepared illustration |
| Fig. 3 | Disturbance coverage and fixed-scale mechanism | coverage, supports, scale_diagnostic |
| Fig. 4 | Uniform perturbations, calibration transfer and boundary responses | uniform_actual20, cs_transfer, boundary_units |
| Fig. S1 | Uniform-shift performance comparisons | method_ci, uniform_doses, uniform_units |
| Fig. S2 | Observation-degradation analysis | F03_group_means |
| Fig. S3 | Voting sensitivity, ablation and sample selection | dev_tau, ablation, supports |
| Fig. S4 | BARC yield associations and scouting allocations | S4 |
| Fig. S5 | Temporal-window sensitivity at BARC | S5 |
| Fig. S6 | Within-field scouting uncertainty | S6 |

## Figure-generation scripts

All eight statistical figures are generated through:

`tools/IJDE/plotting/source/rebuild.py`

The rendering implementation uses `plot_experiments.py` and `plot_barc.py`. The `prepare_data.py` script supports the reconstruction of selected plotting tables.

Input CSV files are provided in `tools/IJDE/plotting/data/`.

Install the plotting dependencies and run:

```bash
python -m pip install -r tools/IJDE/plotting/requirements.txt
python tools/IJDE/plotting/source/rebuild.py
```

The default outputs are PDF, SVG and PNG files under `tools/IJDE/plotting/output/`.

## Reproducibility scope

The plotting workflow regenerates figures from archived statistical tables. It does not, by itself, independently reproduce all underlying experiments from raw satellite observations or BARC pixel-level yield measurements.

The historical v1.0.0 figure numbering and verified Level-1 plotting entry point belong to the earlier manuscript version. The current IJDE figure numbering supersedes that historical mapping for the revised manuscript.