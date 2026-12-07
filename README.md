# BA-PRPAD-CS — Research Reproducibility Repository

This repository provides the experimental source code,
evaluation scripts, result-figure plotting scripts, provenance
manifests, and reproducibility resources associated with the
BA-PRPAD-CS study.

The archived scientific source files are preserved in their
historical layout to maintain computational provenance.
A total of 231 source files have been verified using SHA-256.

The selected Level 1 verification suite comprises 18 checks
covering 7,124 numerical records, with a maximum absolute
discrepancy of approximately 2.15 × 10⁻¹⁴.

The Level 1 resources support verification of selected reported
statistics from frozen experimental outputs. They do not
constitute complete end-to-end reproduction from raw satellite
imagery and parcel geometries.

The original source code is licensed under the MIT License.
Third-party datasets and derived data remain subject to the
applicable licensing and attribution requirements described
in [DATA_LICENSE.md](DATA_LICENSE.md).

### Reproduction Data

The Level 1 results archive is available from the
[GitHub Releases](https://github.com/lulu0907-sy/BA-PRPAD-CS/releases)
section.

Archive: `BA-PRPAD-CS_LEVEL1_RESULTS.zip`

SHA-256:

`6ec4309259738f22fa98ed21b174fdbfd4950b9c310966e996e755ecd87a2b88`

After extracting the archive, run:

```bash
python -m pip install -r requirements-level1.txt
python -X utf8 release/run_level1.py --data reproduction_results --out reproduction_audit
```

For source integrity verification:

```bash
python -X utf8 release/verify_sources.py
```

See [Level 1 instructions](docs/LEVEL1.md) for the
verification scope and detailed reproduction procedures.

## Reproduction levels
- Results: archived F04 tables and original A–C/F01–F03 results; selected S01–S03 and E01–E06 runs. Export them with `release/export_assets.py --tier results`.
- Method: the above and the historically SHA-pinned inputs (`--tier method`). Some raw data and intermediate dependencies may need further acquisition. This is a conservative input inventory, not a proof of dependency closure.
- Raw pipeline: Sen4AgriNet original data (2019/2020, 31TCF/31TCG/31TDG). See `manifests/raw_nc_inventory.csv`. The raw inventory describes files present, not all files used in the paper. AI4Boundaries inputs and licenses require separate verification.

## Original Data Sources

### 1. Sen4AgriNet

Sen4AgriNet provides the Sentinel-2 multispectral time series and agricultural parcel information used for NDVI time-series analysis, spatial response diagnostics, and controlled anomaly screening experiments.

- Official repository: https://github.com/Orion-AI-Lab/S4A
- Dataset: https://huggingface.co/datasets/orion-ai-lab/S4A
- Study years: 2019 and 2020
- Sentinel-2 tiles: 31TCF, 31TCG, and 31TDG

### 2. AI4Boundaries

AI4Boundaries provides agricultural parcel vector geometries and spatial sampling information for parcel geometry characterization and boundary-related analysis.

Required data files:

- `ai4boundaries_parcels_vector_sampled.gpkg`
- `ai4boundaries_sampling.gpkg`

Official resources:

- Dataset DOI: https://doi.org/10.2905/JRC.ENFKDWG
- Dataset publication: https://doi.org/10.5194/essd-15-317-2023
- Download directory: https://jeodpp.jrc.ec.europa.eu/ftp/jrc-opendata/DRLL/AI4BOUNDARIES/sampling/

AI4Boundaries sampling data are provided by the European Commission, Joint Research Centre (JRC), under the [Creative Commons Attribution 4.0 International licence](https://creativecommons.org/licenses/by/4.0/).

### Data Availability and Attribution

The original third-party datasets are not redistributed in this source-code repository. Users should obtain them from their official repositories and comply with the applicable licences and attribution requirements.

Frozen experimental outputs for selected Level 1 numerical verification are provided separately through the GitHub Releases section, subject to the applicable redistribution requirements.


## Historical layout
Retained to avoid invalidating source and path-dependent input hashes. For faithful execution use a dedicated Linux environment with the workspace mounted at `/data/sy/BA-PRAD` (not over the original research directory). Do not replace absolute paths inside pinned code. Source review and actual run reproduction are different checks.

Run `python release/verify_sources.py` to verify the candidate source bytes. See `docs/REPRODUCTION.md` for exact archived paths and execution entrypoints. See `manifests/source_manifest.csv` for the original-to-release mapping. The historical `run_parallel.sh` is not the final S01 entrypoint. The two S01 FIX01 candidates are retained; exact execution identity is unresolved.

Manuscript v7 figure mapping is documented in [Figure mapping](docs/FIGURE_MAPPING.md). Figures 1–2 were drawn by the authors and have no required generator. Original result-figure scripts for Figures 3–9 are retained in `tools/`; only Figures 8–9 have a verified frozen-data rendering entry point. F04 regenerates draft panels, not the final manuscript; Figures 3–7 have documented historical candidate renderers and limitations. No manuscript PNGs are included. The original data audit warns that S02 pre-score/scale and archived T2 rules differ. No scientific parameters are changed.

## Result figures

```bash
python -m pip install -r requirements-figures.txt
python release/run_figures_level1.py --data /path/to/reproduction_results --out /path/to/new_figure_audit --dpi 150
```

The entry point renders Figures 8–9 only. See the figure mapping for historical/draft scripts and final input availability for Figures 3–7.
