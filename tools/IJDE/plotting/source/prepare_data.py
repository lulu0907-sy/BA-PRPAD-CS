"""Regenerate derived plotting tables from the frozen analysis outputs.

Usage: python source/prepare_data.py --level1 PATH/BA-PRPAD-CS_LEVEL1_RESULTS.zip
The degradation means only need data/F03_replot_192.csv. The Level 1 archive is
optional and regenerates the threshold-transfer and uniform-shift CI tables.
"""
import argparse
import hashlib
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
LEVEL1_SHA256 = "6ec4309259738f22fa98ed21b174fdbfd4950b9c310966e996e755ecd87a2b88"
CS = "BA-PRPAD-CS"


def group_degradation(folder):
    data = pd.read_csv(folder / "F03_replot_192.csv")
    if len(data) != 264 or set(data.positive_cases) != {192} or set(data.event_total) != {576}:
        raise ValueError("S2 requires the 192-case DEV track with 576 planned dates per condition")
    keys = ["delta", "target", "scenario", "method"]
    if data.duplicated(keys).any() or data.scenario.nunique() != 22:
        raise ValueError("Unexpected F03 scenario keys")
    if not np.allclose(data.event_time_end_to_end, data.event_detected / data.event_total):
        raise ValueError("F03 event detection disagrees with event counts")
    data["family"] = data.scenario.str.split("_").str[0]
    means = data.groupby(["target", "family", "delta", "method"]).agg(
        n=("scenario", "size"),
        detection_pct=("event_time_end_to_end", "mean"),
        burden_pct=("actual_background_burden", "mean"),
    ).reset_index()
    if len(means) != 96 or not (means.n == np.where(means.family.eq("R00"), 1, 3)).all():
        raise ValueError("Expected one undegraded run and three runs per degraded condition")
    means[["detection_pct", "burden_pct"]] *= 100
    means.to_csv(folder / "F03_group_means.csv", index=False, float_format="%.8f")


def level1_tables(archive, folder):
    with archive.open("rb") as source:
        if hashlib.file_digest(source, "sha256").hexdigest() != LEVEL1_SHA256:
            raise ValueError("Level 1 archive checksum differs from the reviewed release")
    with ZipFile(archive) as bundle:
        def read(table):
            names = [name for name in bundle.namelist()
                     if name.rsplit("/", 1)[-1] in (table + ".csv", table + ".csv.gz")]
            if len(names) != 1:
                raise ValueError(f"Expected one archive member for {table}")
            path = names[0]
            with bundle.open(path) as source:
                return pd.read_csv(source, compression="gzip" if path.endswith(".gz") else None,
                                   float_precision="round_trip", low_memory=False)

        grid = read("F02_threshold_grid")
        grid = grid.loc[grid.method.eq(CS) & grid.q.le(0.30)].sort_values("q").copy()
        grid["calibration_target_pct"] = 100 * grid.q
        membership = read("E06_background_membership")
        cal = read("six_method_clean_scores").merge(
            membership, on=["case_uid", "raw_index"], validate="one_to_one").query("split=='CAL'")
        hold = read("E02_background_scores")
        if (len(cal), len(hold), len(grid)) != (3051, 7219, 31):
            raise ValueError("Unexpected calibration, held-out background or grid size")
        for label, sample in (("cal", cal), ("hold", hold)):
            grid[label + "_pct"] = 100 * (sample[CS].to_numpy()[:, None] > grid.threshold.to_numpy()).mean(axis=0)
        grid.to_csv(folder / "cs_transfer.csv", index=False, float_format="%.10g")
        summary = read("F02_bootstrap").query("track=='new_common_five' and dose=='mean'")
        summary.to_csv(folder / "method_ci.csv", index=False, float_format="%.10g")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--level1", type=Path)
    args = parser.parse_args()
    group_degradation(args.data_dir)
    if args.level1:
        level1_tables(args.level1, args.data_dir)


if __name__ == "__main__":
    main()

