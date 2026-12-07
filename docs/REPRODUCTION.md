# Reproduction notes

Use Python 3.10.21 and the captured `requirements-frozen.txt` (not a complete transitive lock). The old geospatial workflow environment is retained separately at `baidu_download/BA_PRPAD_repro_final_v1/environment-ba-prpad.yml`. Confirm geospatial dependencies before running geometry code.

Historical workspace: `/data/sy/BA-PRAD` inside an isolated environment. The original sources include absolute paths and exact byte pins; merely changing `--base` may not work. Do not run historical workflows in the original production directories. Use new output directories. Selected Level-1 numerical checks passed; method-level and raw pipeline validation remain pending. See LEVEL1.md.

| Experiment | Source / entrypoint | Frozen input or result directory |
|---|---|---|
| Stage A | tools/paper1_temporal_stageA_v1.py | PAPER1_TEMPORAL_STAGEA_GRdDyHFC |
| Stage B | tools/paper1_temporal_stageB_FIX02_resume.py | PAPER1_TEMPORAL_STAGEB_FIX02_wtaKbF42; cache PAPER1_TEMPORAL_STAGEB_eR2Wuxcf |
| Stage C | tools/paper1_temporal_stageC_FIX01_v1.py | PAPER1_TEMPORAL_STAGEC_FIX01_WT7Whkvw |
| F01 | tools/paper1_temporal_final_F01_v1.py | PAPER1_TEMPORAL_FINAL_F01_pOr3XjjV |
| F02 | tools/paper1_temporal_final_F02_FIX01_v1.py | PAPER1_TEMPORAL_FINAL_F02_FIX01_QNY8aO2c |
| F03 | tools/paper1_temporal_final_F03_v1.py | PAPER1_TEMPORAL_FINAL_F03_GnGgpZjP |
| F04 | PAPER1_F04_POST_REPAIR_DxIOSxdi/FINAL_FREEZE/frozen_F04_package/verify_final_freeze.py | PAPER1_F04_POST_REPAIR_DxIOSxdi/FINAL_FREEZE/frozen_F04_package |
| S01 | tools/s01_fix01.py; tools/PAPER1_FINAL_SUPPLEMENT_V1/s01_fix01.py | PAPER1_FINAL_SUPPLEMENT_V1/run_20261205_143649_13117/S01_FIX01_20261205_150114 |
| S02, S03 | tools/PAPER1_FINAL_SUPPLEMENT_V1/s02.py, s03.py | PAPER1_FINAL_SUPPLEMENT_V1/run_20261205_143649_13117 |
| E01/E03/E04 | tools/S03_EVIDENCE_V1.py | S03_EVIDENCE_V1/run_20261206_104818 |
| E02 | tools/E02_ALARM_TRANSITION_FULL6_V2.py | E02_ALARM_TRANSITION_FULL6_V2/run_20261206_113249 |
| E05 | tools/E05_E06_SENSITIVITY_V1.py | E05_E06_SENSITIVITY_V1/E05_20261206_112207 |
| E06 | tools/E05_E06_SENSITIVITY_V1_FIX01.py | E05_E06_SENSITIVITY_V1/E06_FIX01_20261206_113432 |
| QC | tools/DATA_QC_AUDIT_V1.py | DATA_QC_AUDIT_V1/run_20261206_105926 |

Use frozen Stage A–C files as inputs for downstream replays rather than substituting regenerated files with different archive hashes. F02 precedes F01 where F01 reads F02 membership. F04 `plot_corrected_panels.py` writes into its own package: copy that package to a new directory before plotting. `reproduce_fixed_target_tests.py --base ... --out ...` independently recomputes the F04 tests from archived data. F04 verifier checks the package and original workflow sources/results. The final paper figure sources and RGB/geometry assets require author mapping.

### Final release blockers
1. Export actual data, verify SHA and obtain permission for redistribution; record exact download instructions and DOI after publication.
2. Audit historical hard-coded paths and any non-pinned inputs. Preserve source bytes; adapt through a separate runner or isolated mount.
3. Verify S01 exact source identity, figure source mapping, original raw/AI4Boundaries coverage, and data quality warning. Keep historical failed-run inputs required by Stage B.
4. Test an independent environment against frozen reference outputs. Add a user-approved code license and citation metadata. Do not claim reproducibility or publish a public link until confirmed.

## Acquisition of Original Datasets

### Sen4AgriNet

The Sentinel-2 time-series data used in this study cover 2019 and 2020 and the following tiles:

- 31TCF
- 31TCG
- 31TDG

Official sources:

- https://github.com/Orion-AI-Lab/S4A
- https://huggingface.co/datasets/orion-ai-lab/S4A

### AI4Boundaries

The agricultural parcel geometry analysis uses the following files:

- `ai4boundaries_parcels_vector_sampled.gpkg`
- `ai4boundaries_sampling.gpkg`

Download directory:

https://jeodpp.jrc.ec.europa.eu/ftp/jrc-opendata/DRLL/AI4BOUNDARIES/sampling/

Dataset DOI:

https://doi.org/10.2905/JRC.ENFKDWG

Dataset publication:

https://doi.org/10.5194/essd-15-317-2023

The sampling data are provided by the European Commission,
Joint Research Centre (JRC), under the CC BY 4.0 licence.

### Reproduction Requirements

The original datasets must be obtained separately from their
official sources.

The Level 1 verification workflow uses archived experimental
outputs and does not require downloading the complete raw
datasets.

The original dataset files are not included in the source-code
repository. Their respective licences and attribution
requirements remain applicable.
