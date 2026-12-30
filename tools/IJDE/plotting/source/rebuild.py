"""Generate Figures 3, 4 and S1–S6 from the case-study tables."""
import argparse
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TABLES = {
    "Fig3": ("coverage", "supports", "scale_diagnostic"),
    "Fig4": ("uniform_actual20", "cs_transfer", "boundary_units"),
    "FigS1": ("method_ci", "uniform_doses", "uniform_units"),
    "FigS2": ("F03_group_means",),
    "FigS3": ("dev_tau", "ablation", "supports"),
    "FigS4": ("S4",),
    "FigS5": ("S5",),
    "FigS6": ("S6",),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("figures", nargs="*", metavar="FIGURE",
                        help="3, 4, S1–S6 or full stems, e.g. Fig3. Default: all eight")
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--out", type=Path, default=ROOT / "output")
    parser.add_argument("--audit", action="store_true",
                        help="Run the optional Nature Figure alignment audit")
    args = parser.parse_args()
    stems = {name.lower(): name for name in TABLES}
    stems.update({name[3:].lower(): name for name in TABLES})
    invalid = [name for name in args.figures if name.lower() not in stems]
    if invalid:
        parser.error("Unknown figure(s): " + ", ".join(invalid))
    selected = list(dict.fromkeys(stems[name.lower()] for name in args.figures)) or list(TABLES)

    available = []
    failed = []
    for stem in selected:
        missing = [name + ".csv" for name in TABLES[stem]
                   if not (args.data_dir / (name + ".csv")).is_file()]
        if missing:
            failed.append(stem)
            print(f"{stem}: missing {', '.join(missing)}", flush=True)
        else:
            available.append(stem)

    # Set a writable cache for deterministic offline rendering.
    os.environ.setdefault("MPLCONFIGDIR", str(args.out.resolve() / ".mpl"))
    if available:
        import plot_experiments
        import plot_barc

        # BARC and the experiment panels use their established styles separately.
        def renderer(stem):
            if stem in plot_experiments.RENDERERS:
                return plot_experiments.render
            return plot_barc.render

        for stem in available:
            try:
                renderer(stem)(stem, args.data_dir, args.out, args.audit)
            except (ValueError, KeyError, AssertionError, OSError) as exc:
                failed.append(stem)
                print(f"{stem}: {exc or 'input data or layout failed validation'}", flush=True)
            else:
                print(f"{stem}: PDF, SVG, PNG", flush=True)
    if failed:
        print("Figures requiring attention: " + ", ".join(failed), flush=True)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

