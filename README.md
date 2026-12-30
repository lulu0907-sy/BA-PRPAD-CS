# BA-PRPAD-CS — Research Reproducibility Repository

This repository provides the experimental source code, evaluation
scripts, result-figure plotting scripts, provenance manifests,
and reproducibility resources associated with the BA-PRPAD-CS study.

## IJDE Manuscript

**How Disturbance Coverage Alters the Effect of Within-Parcel
Normalization on Sentinel-2 NDVI Anomaly Screening**

This study investigates how the spatial coverage of vegetation
disturbances affects the performance of within-parcel scale
normalization in agricultural anomaly screening using Sentinel-2
NDVI time series.

The Boundary-Aware Parcel-Level Reference-Based Phenological
Anomaly Detection (BA-PRPAD) framework separates two analytical
tasks:

- **Boundary-aware spatial diagnosis:** Characterizes spatial
  responses within agricultural parcels using differentiated
  core and boundary thresholds.
- **Parcel-level anomaly screening:** Aggregates standardized
  core-pixel residuals using a common voting rule.

Two screening configurations are considered:

- **BA-PRPAD (BA):** Normalization using inter-parcel reference
  dispersion.
- **BA-PRPAD-CS (CS):** Combined normalization using inter-parcel
  reference dispersion and contemporaneous within-core dispersion.

The primary scientific objective is to characterize the
coverage-dependent effects of scale normalization rather than
to establish universal superiority of a single screening method.

The revised analysis includes controlled NDVI perturbations,
fixed-scale mechanism diagnostics, matched realized background
alert burdens, spatial response analysis, and exploratory BARC
yield-association and scouting analyses.

---

## Repository Structure

```text
BA-PRPAD-CS/
├── README.md
├── LICENSE
├── DATA_LICENSE.md
├── CITATION.cff
├── .gitattributes
├── baidu_download/
│   └── BA_PRPAD_repro_final_v1/
├── release/
│   ├── run_level1.py
│   ├── run_figures_level1.py
│   ├── verify_sources.py
│   └── export_assets.py
├── manifests/
│   └── source_manifest.csv
├── docs/
│   ├── LEVEL1.md
│   ├── REPRODUCTION.md
│   └── FIGURE_MAPPING.md
└── tools/
    ├── Original scientific and experimental scripts
    └── IJDE/
        ├── IJDE_A01_A04/
        ├── IJDE_PRE_SUBMISSION_AUDIT/
        ├── audit_collision_overlap.py
        ├── r4_pre_submission_audit/
        └── plotting/
            ├── README.md
            ├── requirements.txt
            ├── source/
            ├── data/
            ├── audit/
            └── output/
```

The original scientific source layout is retained where required
for computational provenance and historical reproducibility.
The revised IJDE analysis, sensitivity experiments, audit
scripts, and figure-generation workflow are organized under
`tools/IJDE/`.

---

## Source Integrity and Verification

The historical v1.0.0 release contains 231 scientific source
files verified using SHA-256.

In the revised repository, 26 obsolete plotting candidates
have been removed from the active source tree and replaced by
an updated figure-generation workflow.

The remaining 205 original scientific source files have been
verified against their original SHA-256 values.

| Verification item | Status |
|---|---|
| Historical source files | 231 |
| Obsolete plotting candidates removed | 26 |
| Retained original scientific source files | 205 |
| Retained files matching original SHA-256 | 205 |
| SHA-256 mismatches | 0 |

Source integrity can be verified using:

```bash
python -X utf8 release/verify_sources.py
```

Expected output:

```text
SOURCES_CHECKED=205 MISMATCH=0
```

The active source-integrity manifest is available at:

```text
manifests/source_manifest.csv
```

This verification applies to the retained historical scientific
source files listed in the manifest. Newly added IJDE scripts
and plotting resources are separate extensions to the original
source-integrity verification scope.

A repository-level `.gitattributes` configuration is provided
to prevent automatic line-ending conversion from altering
the byte-level integrity of frozen source files.

---

## Level 1 Numerical Reproducibility

The selected historical Level 1 verification suite comprises
18 checks covering 7,124 numerical records, with a maximum
absolute discrepancy of approximately 2.15 × 10⁻¹⁴.

The Level 1 resources support verification of selected reported
statistics from frozen experimental outputs. They do not
constitute complete end-to-end reproduction from raw satellite
imagery and parcel geometries.

### Reproduction Data

The Level 1 results archive is available from the
[GitHub Releases](https://github.com/lulu0907-sy/BA-PRPAD-CS/releases)
section.

**Archive:**

```text
BA-PRPAD-CS_LEVEL1_RESULTS.zip
```

**SHA-256:**

```text
6ec4309259738f22fa98ed21b174fdbfd4950b9c310966e996e755ecd87a2b88
```

After extracting the archive, install the required dependencies:

```bash
python -m pip install -r requirements-level1.txt
```

Run the Level 1 verification:

```bash
python -X utf8 release/run_level1.py --data reproduction_results --out reproduction_audit
```

See [Level 1 Instructions](docs/LEVEL1.md) for the verification
scope and detailed reproduction procedures.

The historical Level 1 archive remains unchanged. Additional
IJDE experiments and figure-generation resources extend this
verification framework without changing its original numerical
verification scope.

---

## Additional Sensitivity Experiments

Four targeted sensitivity experiments, A01–A04, were conducted
to examine the robustness of the original findings to
identified dataset overlaps, calibration-set membership,
fitting-set exclusions, and patch-edge effects.

| ID | Experiment | Description |
|---|---|---|
| A01 | Cross-cohort duplicate exclusion | Excludes two identified overlapping HOLD parcel records. |
| A02 | Calibration-set deduplication | Removes the overlapping calibration control and recalibrates thresholds using the remaining 95 controls. |
| A03 | Independent IForestTime refitting | Refits the isolation forest models after additional calibration and linked-record exclusions. |
| A04 | Patch-edge sensitivity | Evaluates screening and spatial responses after excluding identified duplicate records and/or records touching NetCDF patch boundaries, according to the respective analysis protocol. |

The supplementary experiment implementation is available in:

```text
tools/IJDE/IJDE_A01_A04/
```

### Main Experiment Scripts

| Script | Description |
|---|---|
| `evaluate.py` | Evaluation of A01, A02, A04 screening sensitivities and A03 refitted scores |
| `a03_strict_f02.py` | Strict IForestTime refitting and score generation |
| `spatial_a04.py` | Spatial diagnosis after patch-edge exclusion |
| `run_A03.sh` | Server-side execution entry point for A03 |
| `paper1_temporal_stageB_FIX02_resume.py` | Historical computational dependency |

### Reproduction from Archived Scores

The score-based sensitivity analyses can be reproduced using
the associated archived inputs:

```bash
python tools/IJDE/IJDE_A01_A04/evaluate.py --out IJDE_sensitivity_results
```

The A03 model-level refitting additionally requires the
original frozen Stage A, Stage B, Stage C, and associated
parcel-level data arrays.

The corresponding Linux execution entry point is:

```bash
bash tools/IJDE/IJDE_A01_A04/run_A03.sh
```

The execution environment and required historical paths are
described in the supplementary experiment documentation.

The A03 runner was originally designed for the historical
server layout. Its required data paths and Python environment
must be configured appropriately before execution.

The A01–A04 analyses retain the established benchmark protocols
and distinguish targeted sensitivity checks from the original
frozen experimental results.

These additional analyses do not establish global spatial
independence among all agricultural parcels.

---

## Raw-Input Audits and Additional Sensitivity Analyses

Additional pre-submission audits are available under:

```text
tools/IJDE/IJDE_PRE_SUBMISSION_AUDIT/
```

The audits address:

- Identified cross-cohort parcel-ID overlap.
- Raster-space overlap between identified duplicate records.
- NetCDF patch-edge contact.
- IForestTime fitting-set and calibration-set membership.
- Input provenance and SHA-256 consistency.

The main raw-input audit script is:

```text
tools/IJDE/IJDE_PRE_SUBMISSION_AUDIT/audit_raw_inputs.py
```

The raster overlap verification script is:

```text
tools/IJDE/audit_collision_overlap.py
```

The cross-cohort overlap audit identifies shared raster
representations associated with two parcel identifiers:

```text
2019/893600
2020/1535629
```

The audit is based on the available rasterized parcel masks.
It is not a verification of unavailable original, unclipped
vector polygon geometries.

Subsequent coverage-related sensitivity analyses are provided
in:

```text
tools/IJDE/r4_pre_submission_audit/
```

The corresponding script is:

```text
run_r4_90_86_and_a03.py
```

These analyses provide additional evidence concerning
the coverage-dependent screening mechanism under alternative
sample-selection and fitting conditions.

---

## Updated Figure Generation

The revised IJDE figure-generation package is available in:

```text
tools/IJDE/plotting/
```

It includes the Python plotting source code, prepared input
tables, English figure captions, rendered statistical figures,
and plotting audit records.

The package targets eight statistical figures:

- Figure 3
- Figure 4
- Figures S1–S6

Figures 1 and 2 are author-prepared illustrations.

### Figure-to-Script and Data Mapping

| Figure | Description | Rendering script | Main input tables |
|---|---|---|---|
| Fig. 3 | Disturbance coverage and fixed-scale mechanism | `plot_experiments.py` | `coverage.csv`, `supports.csv`, `scale_diagnostic.csv` |
| Fig. 4 | Uniform perturbations, calibration transfer and spatial responses | `plot_experiments.py` | `uniform_actual20.csv`, `cs_transfer.csv`, `boundary_units.csv` |
| Fig. S1 | Uniform-shift performance comparisons | `plot_experiments.py` | `method_ci.csv`, `uniform_doses.csv`, `uniform_units.csv` |
| Fig. S2 | Observation-degradation analysis | `plot_experiments.py` | `F03_group_means.csv` |
| Fig. S3 | Voting sensitivity, component ablation and sample selection | `plot_experiments.py` | `dev_tau.csv`, `ablation.csv`, `supports.csv` |
| Fig. S4 | BARC yield associations and scouting allocations | `plot_barc.py` | `S4.csv` |
| Fig. S5 | Temporal-window sensitivity at BARC | `plot_barc.py` | `S5.csv` |
| Fig. S6 | Within-field scouting uncertainty | `plot_barc.py` | `S6.csv` |

All listed statistical figures can be generated through the
unified plotting entry point:

```text
tools/IJDE/plotting/source/rebuild.py
```

### Plotting Environment

Python 3.11 or later is recommended.

Install the plotting dependencies:

```bash
python -m pip install -r tools/IJDE/plotting/requirements.txt
```

### Generate All Eight Statistical Figures

From the repository root, run:

```bash
python tools/IJDE/plotting/source/rebuild.py
```

### Generate Selected Figures

For example, to generate Figure 3, Figure S2, and Figure S6:

```bash
python tools/IJDE/plotting/source/rebuild.py 3 S2 S6
```

### Generate Figures in a Separate Output Directory

To avoid overwriting the existing rendered figures:

```bash
python tools/IJDE/plotting/source/rebuild.py --out ./new_ijde_figures
```

### Prepare Selected Plotting Tables

The plotting package includes a data-preparation script for
reconstructing selected input tables:

```bash
python tools/IJDE/plotting/source/prepare_data.py
```

The corresponding tables can also be reconstructed using
the verified Level 1 results archive:

```bash
python tools/IJDE/plotting/source/prepare_data.py --level1 /path/to/BA-PRPAD-CS_LEVEL1_RESULTS.zip
```

These commands update selected plotting input tables.
Use an independent working copy when preserving the original
packaged input data is required.

### Figure Outputs

The default output directory is:

```text
tools/IJDE/plotting/output/
```

The figure package provides:

```text
output/figures/     # Vector PDF figures
output/svg/         # SVG figures
output/preview/     # PNG previews
```

For additional information, see:

- [Figure Mapping](docs/FIGURE_MAPPING.md)
- [Plotting Instructions](tools/IJDE/plotting/README.md)
- [English Figure Captions](tools/IJDE/plotting/source/English_captions.md)

The plotting workflow supports figure regeneration from
prepared statistical tables. It does not independently
recalculate all underlying experiments from raw satellite
imagery or BARC pixel-level yield observations.

In particular, the BARC figures use archived or previously
reported numerical summaries. Independent recalculation of
pixel-level yield associations and spatial-block confidence
intervals requires the corresponding underlying observations.

---

## Original Data Sources

### 1. Sen4AgriNet

Sen4AgriNet provides the Sentinel-2 multispectral time series
and agricultural parcel information used for NDVI time-series
analysis, spatial response diagnostics, and controlled anomaly
screening experiments.

- Official repository:
  https://github.com/Orion-AI-Lab/S4A
- Dataset:
  https://huggingface.co/datasets/orion-ai-lab/S4A
- Study years: 2019 and 2020
- Sentinel-2 tiles: 31TCF, 31TCG, and 31TDG

### 2. AI4Boundaries

AI4Boundaries provides agricultural parcel vector geometries
and spatial sampling information for parcel geometry
characterization and boundary-related analysis.

Required data files:

```text
ai4boundaries_parcels_vector_sampled.gpkg
ai4boundaries_sampling.gpkg
```

Official resources:

- Dataset DOI:
  https://doi.org/10.2905/JRC.ENFKDWG
- Dataset publication:
  https://doi.org/10.5194/essd-15-317-2023
- Download directory:
  https://jeodpp.jrc.ec.europa.eu/ftp/jrc-opendata/DRLL/AI4BOUNDARIES/sampling/

AI4Boundaries sampling data are provided by the European
Commission, Joint Research Centre (JRC), under the
[Creative Commons Attribution 4.0 International licence](https://creativecommons.org/licenses/by/4.0/).

### 3. USDA BARC Yield Data

The Beltsville Agricultural Research Center (BARC) yield data
support the exploratory agronomic association and
budget-constrained scouting analyses.

The revised manuscript uses four agricultural fields from
BARC, Maryland, USA, with 2019 observations.

Relevant resources:

- Gridded yield data archive:
  https://doi.org/10.15482/USDA.ADC/28950746
- Associated data publication:
  https://doi.org/10.1002/agg2.20474
- Auxiliary field-boundary source:
  https://github.com/AmeyGohil/hack-the-harvest

The auxiliary field-boundary dataset is:

```text
04_Evaluation/BARC_Corn.2021-2023.gpkg
```

The 2021–2023 boundary geometries are used as proxy field
boundaries for the retrospective 2019 analysis. They are not
verified original 2019 field-boundary ground truth.

BARC analyses should be interpreted as exploratory
agronomic and scouting assessments rather than independent
validation of real crop-stress detection or universal
transferability.

### 4. Sentinel-2 Level-2A Data

Sentinel-2 Level-2A data used in the BARC analysis are
available through the Microsoft Planetary Computer:

https://planetarycomputer.microsoft.com/dataset/sentinel-2-l2a

Users should follow the applicable data-access,
attribution, and redistribution requirements.

---

## Reproduction Levels

The repository distinguishes the following reproduction scopes.

### Level 1 — Result-Level Numerical Verification

Includes selected archived F04 tables, original A–C/F01–F03
results, selected S01–S03 and E01–E06 results, and associated
numerical verification procedures.

The historical results can be exported using:

```bash
python release/export_assets.py --tier results
```

This scope supports verification of selected reported statistics
from frozen outputs.

### IJDE Additional Sensitivity Analysis

Includes A01–A04, original-input audits, and subsequent
coverage-related sensitivity analyses.

Some analyses can be reproduced directly from archived scores.
Others, including A03 model refitting, require the original
historical data arrays and model execution environment.

### Figure-Level Reproduction

The revised IJDE statistics can be visualized using the
prepared plotting tables and the unified figure-generation
entry point.

```bash
python tools/IJDE/plotting/source/rebuild.py
```

Figure regeneration is distinct from independent numerical
reproduction of the underlying experiments.

### Method-Level Reproduction

Requires the historically SHA-pinned inputs, intermediate
data products, experimental manifests, and appropriate
execution environment.

The historical method-level inventory can be exported using:

```bash
python release/export_assets.py --tier method
```

Some raw data and intermediate dependencies may need further
acquisition. This inventory is not a proof of complete
dependency closure.

### Raw Pipeline

The raw pipeline requires the original Sen4AgriNet data
for 2019 and 2020 and the three selected Sentinel-2 tiles.

See:

```text
manifests/raw_nc_inventory.csv
```

The raw inventory describes files present in the original
research environment, not necessarily all files used in the
reported analyses.

AI4Boundaries and BARC inputs are subject to their respective
data-access and licensing conditions.

---

## Historical v1.0.0 Reproduction

The historical v1.0.0 release remains available through:

https://github.com/lulu0907-sy/BA-PRPAD-CS/releases

The original scientific source layout is retained where
required to avoid invalidating source and path-dependent
input hashes.

For faithful reproduction of the original server-side
experiments, use a dedicated Linux environment configured
with the historical workspace path:

```text
/data/sy/BA-PRAD
```

Do not mount or overwrite the original research directory
when running independent reproduction experiments.

Do not modify absolute paths inside SHA-pinned scientific
source files without explicitly documenting the resulting
changes.

See [Reproduction Instructions](docs/REPRODUCTION.md) for
historical paths and execution entry points.

The historical `run_parallel.sh` script is not the final
S01 entry point. The two S01 FIX01 candidates are retained,
and their exact historical execution identity remains
unresolved.

The historical manuscript figure numbering differs from the
revised IJDE figure numbering.

The two previously verified historical plotting scripts
are retained:

```text
tools/plot_fig08_mechanism.py
tools/plot_fig09_partial_core.py
```

The historical rendering entry point remains:

```bash
python -m pip install -r requirements-figures.txt
python release/run_figures_level1.py --data /path/to/reproduction_results --out /path/to/new_figure_audit --dpi 150
```

This entry point generates historical Figures 8–9 only.
They should not be confused with the current IJDE figure
numbering.

Other historical plotting candidates and their provenance
remain accessible through the original release and Git
history.

The historical figure-source and figure-input manifests
document the earlier manuscript version. The current
IJDE figure mapping is provided in:

```text
docs/FIGURE_MAPPING.md
```

---

## Data Availability and Attribution

The original third-party datasets are not redistributed
in this source-code repository.

Users should obtain them from their official sources and
comply with the applicable licences, attribution requirements,
and redistribution conditions.

Frozen experimental outputs for selected Level 1 numerical
verification are provided separately through the GitHub
Releases section, subject to the applicable redistribution
requirements.

The revised IJDE plotting package includes prepared statistical
tables for the generation of the current manuscript figures.
These tables are not a substitute for the original satellite,
vector geometry, or pixel-level yield datasets.

---

## License

The original source code is licensed under the MIT License.

See [LICENSE](LICENSE) for the full software licence.

Third-party datasets and derived data remain subject to
their applicable licensing, attribution, and redistribution
requirements, as described in:

[DATA_LICENSE.md](DATA_LICENSE.md)

The software licence does not override the licensing
conditions of third-party datasets.

---

## Citation

If you use this repository, its source code, or its
reproducibility resources in your research, please cite the
associated study and relevant original datasets.

Repository citation information is provided in:

[CITATION.cff](CITATION.cff)

---

## Reproducibility Summary

| Component | Reproducibility scope |
|---|---|
| Retained original source code | 205 SHA-256 verified scientific source files |
| Historical Level 1 suite | 18 checks covering 7,124 numerical records |
| Additional sensitivity experiments | A01–A04 |
| Raw-input audits | Parcel overlap, patch-edge contact and fitting-set membership |
| Current IJDE statistical figures | Figure 3, Figure 4 and Figures S1–S6 |
| Historical verified figure workflow | Earlier Figures 8–9 |
| Full raw-data reproduction | Requires additional datasets and historical execution dependencies |
| BARC independent statistical recalculation | Requires underlying pixel-level and temporal observations |

Source integrity, result verification, figure regeneration,
and complete end-to-end scientific reproduction are distinct
verification scopes. The repository documents these scopes
separately to avoid overstating reproducibility.