# IJDE reproducibility guide

Run commands from the repository root, with assertions enabled. Use fresh output directories outside the checkout. The local replay and figure checks used Windows, Python 3.10.11, NumPy 2.2.6, pandas 2.3.3 and Matplotlib 3.10.9. The plotting package originally documented Python 3.11+.

## Integrity

```bash
python -X utf8 release/verify_sources.py
python -X utf8 release/verify_ijde.py
```

The default check verifies the 53 A01–A04 entries, 16 historical audit entries and 45 available final evidence files. It checks the recorded A03 archive digest without requiring the archive itself. The public tree already contains scores, parcel identifiers, audit inputs and plotting data. See [data terms](../DATA_LICENSE.md) before sharing them.

For an authorized local copy, `python -X utf8 release/verify_ijde.py --private` additionally checks the full A03 archive, seven new audit files and the local R4 result. The detailed audit records are held privately. The audit found 3,051 matching calibration observations and 3,869 scanned files. Original polygon validation remains blocked.

The [R4 comparison](../tools/IJDE/r4_pre_submission_audit/README.md) matched both earlier local replays to the server result. The original JSON and local replays remain private.

## Archived-score evaluation

Install the plotting requirements for the local NumPy and pandas environment. A01 excludes the two known HOLD duplicates. A02 also removes one overlapping calibration control and recalculates thresholds with 95 controls. A04 screens the 483 non-edge, deduplicated HOLD records using original thresholds. It is a separate sensitivity analysis from A03.

```bash
python -m pip install -r tools/IJDE/plotting/requirements.txt
python -B -X utf8 tools/IJDE/IJDE_A01_A04/evaluate.py --out ../screening_replay
```

For A03, the server refitted IForestTime under stricter exclusions, removing 110 candidate rows. The remaining five methods retained their scores. The evaluation used 95 calibration cases, 191 HOLD background controls and 10,000 paired bootstrap replicates. The [final audit](../tools/IJDE/IJDE_A01_A04_FINAL/FINAL_AUDIT.md) supersedes the earlier pending status in the historical package.

The public tree contains the evaluator and reference tables. A03 replay additionally needs ten private inputs. These are `status.json`, `strict_fit_exclusions.csv`, `six_method_clean_scores.csv.gz`, `six_method_event_scores.csv.gz` and one `iforest_fit_summary.csv` for each of six year–tile units. The score and exclusion tables contain parcel keys. A reduced input bundle has neither been cleared for distribution nor tested independently.

With authorized access, verify the original `IJDE_A03_EVIDENCE_20261218_210742_54503.tar.gz` in `tools/IJDE/IJDE_A01_A04_FINAL/` against SHA-256 `d0e02aea3d488e5dc254cd296af0bf44e32c85a069a501e066145bc2edded4df` before extraction. Use a new isolated directory.

```bash
python -m tarfile -e tools/IJDE/IJDE_A01_A04_FINAL/IJDE_A03_EVIDENCE_20261218_210742_54503.tar.gz ../a03_input
python -B -X utf8 tools/IJDE/IJDE_A01_A04/evaluate.py --strict-scores ../a03_input/IJDE_A03_STRICT_20261218_210742_54503 --out ../a03_replay
python -X utf8 release/verify_ijde.py --replay ../a03_replay
```

The archived independent evaluation matched all nine CSVs byte for byte. Windows produced CRLF instead of LF for all nine and the status file. The comparison reports raw matches and checks all bytes after normalizing only CRLF to LF. See the [R4 runner](../tools/IJDE/r4_pre_submission_audit/README.md) for the 90/90/86 sensitivities.

## Result-level numerical verification

Use a separate Python 3.10 environment for the historical [Level 1 suite](LEVEL1.md). Extract the authorized `BA-PRPAD-CS_LEVEL1_RESULTS.zip` with SHA-256 `6ec4309259738f22fa98ed21b174fdbfd4950b9c310966e996e755ecd87a2b88`.

```bash
python -m pip install -r requirements-level1.txt
python -X utf8 release/run_level1.py --data ../reproduction_results --out ../level1_audit
```

The [historical status](verification/level1_status.json) reports 18 checks, 7,124 numerical records and a maximum absolute error of 2.1455 × 10⁻¹⁴. Verification covers selected statistics calculated from frozen outputs.

## Figure-level reproduction

```bash
python -B -X utf8 tools/IJDE/plotting/source/rebuild.py --out ../ijde_figures_rebuilt
```

The [mapping](FIGURE_MAPPING.md) lists the 24 outputs. Rebuilding uses the supplied tables, including reported BARC statistics. Renderer versions, fonts, rounding and metadata can affect the files. The Windows run matched the reference SVG text for all eight figures, with different rendered bytes.

## Method-level reproduction

The [historical workflow](REPRODUCTION.md) describes the stage dependencies and pinned server paths. The [A03 package](../tools/IJDE/IJDE_A01_A04/README.md) describes the strict refit and additional inputs. A method-level run requires the original intermediate arrays, references and execution environment. The archived evaluation establishes a narrower scope.

## Raw-data end-to-end reproduction

A full run requires authorized satellite observations, parcel geometry and all upstream dependencies. See [data terms](../DATA_LICENSE.md) and [historical audit procedure](../tools/IJDE/IJDE_PRE_SUBMISSION_AUDIT/README.md). Raw-data reconstruction, original-vector validation and global spatial independence remain unverified.
