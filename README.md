# BA-PRPAD-CS

Research software for *How Disturbance Coverage Alters the Effect of Within-Parcel Normalization on Sentinel-2 NDVI Anomaly Screening*, prepared for the International Journal of Digital Earth. This repository contains the **v2.0.0 release candidate**.

BA-PRPAD distinguishes spatial diagnosis at parcel cores and boundaries from parcel-level screening by core-pixel voting. BA scales NDVI residuals by inter-parcel reference dispersion. CS also uses contemporaneous within-core dispersion. The study examines how disturbance coverage changes the effect of that second scale.

## Quick start

From the repository root, check the historical sources and the files already in the public tree. Use a fresh output directory for figures. The [quick start](docs/IJDE_QUICKSTART.md) describes the additional inputs for authorized local checks.

```bash
python -X utf8 release/verify_sources.py
python -X utf8 release/verify_ijde.py
python -m pip install -r tools/IJDE/plotting/requirements.txt
python -B -X utf8 tools/IJDE/plotting/source/rebuild.py --out ../ijde_figures_rebuilt
```

The source verifier checks 205 historical files against [SHA-256 pins](manifests/source_manifest.csv). The expected result is `SOURCES_CHECKED=205 MISMATCH=0`. The figure command draws Figures 3, 4 and S1–S6 from prepared tables. See the [figure mapping](docs/FIGURE_MAPPING.md) for inputs and output paths.

## Evidence and limits

| Location | Scope |
|---|---|
| `release/` and `manifests/` | Source integrity and selected numerical verification |
| [A01–A04 scripts](tools/IJDE/IJDE_A01_A04/README.md) | Archived-score evaluation and server workflow |
| [Final evidence](tools/IJDE/IJDE_A01_A04_FINAL/FINAL_AUDIT.md) | A01, A02 and A04 complete. A03 completed with independent evaluation replay. |
| [Input audit](tools/IJDE/IJDE_PRE_SUBMISSION_AUDIT/README.md) | Historical inputs and audit procedure. Detailed new audit records are held privately. |
| [R4](tools/IJDE/r4_pre_submission_audit/README.md) | Two local replays matched the server statistics for the 90, 90 and 86 case analyses. The JSON files are held privately. |
| `tools/IJDE/plotting/` | Prepared tables, renderers and reference artwork |

A03 refitted IForestTime on the server with stricter exclusions. Independent evaluation of the archived scores matched nine CSVs exactly. The Windows replay matched all nine after line-ending normalization. On the common-five subset, mean normalized partial AUC was 0.4081 for CS, 0.3755 for BA and 0.4691 for IForestTime.

The 3,869-file audit found edge contact in 81/576 DEV, 92/576 HOLD and 14/96 calibration records. Contact alone cannot establish physical truncation. The original IForestTime audit confirmed fit membership for all 3,051 calibration observations across 96 parcels. Individual tree samples remain unverified. Two repeated year–ID pairs overlap on registered 10 m masks. Original polygon geometry and global spatial independence remain unverified.

## Availability

The public main branch already contains archived scores, parcel and calibration identifiers, audit inputs, aggregate results and plotting tables. Their presence does not establish permission to redistribute them. The v2.0.0 candidate adds documentation and verification tools. The complete A03 archive, strict score inputs, R4 outputs and detailed new audit records remain private pending clearance. The BARC boundary proxy must be obtained separately under its source terms.

## Historical reproduction and citation

The [v1.0.0 release](https://github.com/lulu0907-sy/BA-PRPAD-CS/releases/tag/v1.0.0) supports [Level 1 verification](docs/LEVEL1.md). Its 18 checks covered 7,124 numerical records with a maximum absolute difference of approximately 2.15 × 10⁻¹⁴. [Historical methods](docs/REPRODUCTION.md) require additional inputs. End-to-end reproduction from raw imagery remains unverified.

The [MIT licence](LICENSE) covers original software. See [data sources and terms](DATA_LICENSE.md) for Sen4AgriNet, AI4Boundaries, USDA BARC, boundary proxies, Sentinel-2 and derived materials. Cite the research software using [CITATION.cff](CITATION.cff) and credit the underlying datasets.
