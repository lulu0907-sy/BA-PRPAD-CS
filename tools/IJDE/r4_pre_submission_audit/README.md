# R4 archived-score replay

[run_r4_90_86_and_a03.py](run_r4_90_86_and_a03.py) is the original server script. [run_r4_portable.py](run_r4_portable.py) substitutes its five path assignments in memory before the server script creates its output directory. The original evaluation, calibration, case filters and paired bootstrap run unchanged. Use Python 3.10+ with NumPy 2.2.6 and pandas 2.3.3 for the tested environment. Keep assertions enabled.

From the repository root, supply an authorized Level 1 archive and the verified A03 evidence described in the [quick start](../../../docs/IJDE_QUICKSTART.md). The A01 ZIP needs only the original edge flags. The command below packages that pinned file for transport. Use a new filename and output directory.

```bash
python -m zipfile -c ../r4_inputs.zip tools/IJDE/IJDE_A01_A04/inputs/selected_parcel_edge_flags.csv.gz
python -B -X utf8 tools/IJDE/r4_pre_submission_audit/run_r4_portable.py --a01-zip ../r4_inputs.zip --level1 ../BA-PRPAD-CS_LEVEL1_RESULTS.zip --out ../r4_replay
```

The default `--a03-dir` and `--a03-tar` point to the final evaluation tables and original evidence archive. The runner checks input digests and requires a new output directory. It writes `r4_a03_and_90_86_verified.json` and checks the three case counts.

## Comparison with the original server result

Two earlier local runs matched all 674 numerical values in the server JSON, including the 90/90/86 case counts. The only differing field was `a03.evidence_tar`. The absolute paths differed, while the archive basename and SHA-256 matched.

The original `r4_a03_and_90_86_verified.json` and local outputs are privately archived. The original SHA-256 is `78f3bd646c38c20b5572ab8407f817da92bf1ab0b139b30be4693de884f19873`. A separate review candidate replaces only the absolute path with the archive basename. Its SHA-256 is `08e66171d12c59e8b2c3adb36052ccaadbc9ae5fa889585b9c2e6697b4be9217`. Both versions remain outside the public release pending permission. The scripts and instructions describe how to reproduce the analysis with authorized inputs.
