# BA-PRPAD-CS — reproduction release candidate

**PRIVATE REVIEW — not ready for public release.** This candidate preserves the byte-identical scientific sources in the historical layout. It contains no bulk experiment arrays or full results. Do not publish before data permissions, local paths, third-party terms and independent reproduction are verified. No license is assigned yet.

## Quick result reproduction

Both selected Level-1 suites passed the server checks. See [Level 1 instructions](docs/LEVEL1.md) for the single entry point and exact scope. A separate frozen result archive is required. This does not establish method-level reproduction.

## Reproduction levels
- Results: archived F04 tables and original A–C/F01–F03 results; selected S01–S03 and E01–E06 runs. Export them with `release/export_assets.py --tier results`.
- Method: the above and the historically SHA-pinned inputs (`--tier method`). Some raw data and intermediate dependencies may need further acquisition. This is a conservative input inventory, not a proof of dependency closure.
- Raw pipeline: Sen4AgriNet original data (2019/2020, 31TCF/31TCG/31TDG). See `manifests/raw_nc_inventory.csv`. The raw inventory describes files present, not all files used in the paper. AI4Boundaries inputs and licenses require separate verification.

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
