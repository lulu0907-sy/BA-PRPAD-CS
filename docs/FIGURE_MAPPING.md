# IJDE figure mapping

Figures 1 and 2 are author-prepared illustrations of the study area and framework. The eight statistical figures use [rebuild.py](../tools/IJDE/plotting/source/rebuild.py) and the [English captions](../tools/IJDE/plotting/source/English_captions.md). Paths below are relative to `tools/IJDE/plotting/`.

| Figure | Renderer in `source/` | CSV inputs in `data/` | Output stem |
|---|---|---|---|
| 3 | `plot_experiments.py` › `F3` | `coverage.csv`, `supports.csv`, `scale_diagnostic.csv` | `Fig3` |
| 4 | `plot_experiments.py` › `F4` | `uniform_actual20.csv`, `cs_transfer.csv`, `boundary_units.csv` | `Fig4` |
| S1 | `plot_experiments.py` › `S1` | `method_ci.csv`, `uniform_doses.csv`, `uniform_units.csv` | `FigS1` |
| S2 | `plot_experiments.py` › `S2` | `F03_group_means.csv` | `FigS2` |
| S3 | `plot_experiments.py` › `S3` | `dev_tau.csv`, `ablation.csv`, `supports.csv` | `FigS3` |
| S4 | `plot_barc.py` › `s4` | `S4.csv` | `FigS4` |
| S5 | `plot_barc.py` › `s5` | `S5.csv` | `FigS5` |
| S6 | `plot_barc.py` › `s6` | `S6.csv` | `FigS6` |

The BARC renderer cross-checks all three BARC tables when available. `F03_replot_192.csv` supports preparation of the grouped input for S2. The [plotting notes](../tools/IJDE/plotting/README.md) explain the data sources.

Run from the repository root with a fresh destination. The default destination `output/` holds the reference artwork.

```bash
python -m pip install -r tools/IJDE/plotting/requirements.txt
python -B -X utf8 tools/IJDE/plotting/source/rebuild.py --out ../ijde_figures_rebuilt
```

For each stem, the destination contains `figures/<stem>.pdf`, `preview/<stem>.png` at 600 dpi and `svg/<stem>.svg`. The optional alignment audit requires a separate module. The standard command generates 24 files from the prepared tables.

The [historical Level 1 workflow](LEVEL1.md) uses the earlier figure numbering. The current IJDE figure set uses the mapping above.
