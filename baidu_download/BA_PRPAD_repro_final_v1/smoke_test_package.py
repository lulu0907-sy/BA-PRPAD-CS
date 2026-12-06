# -*- coding: utf-8 -*-
"""Run a small synthetic end-to-end smoke test.

This test verifies code integrity only. It does not validate scientific results
and does not use the real Sen4AgriNet dataset.
"""
from __future__ import annotations

import argparse
import os
import shutil
import sys
from pathlib import Path

import numpy as np
from netCDF4 import Dataset


def create_test_patch(path: Path) -> None:
    time_count, height, width = 20, 100, 100
    parcels = np.zeros((height, width), dtype=np.int32)
    labels = np.zeros((height, width), dtype=np.int16)
    positions = [(0, 0), (0, 25), (0, 50), (25, 0), (25, 25), (25, 50)]
    for parcel_id, (y, x) in enumerate(positions, start=1):
        parcels[y:y + 20, x:x + 20] = parcel_id
        labels[y:y + 20, x:x + 20] = 1

    time = np.arange(time_count)
    base_curve = 0.45 + 0.12 * np.sin(2 * np.pi * time / time_count)
    rng = np.random.default_rng(42)
    ndvi = np.full((time_count, height, width), 0.1, dtype=np.float32)
    for parcel_id, (y, x) in enumerate(positions, start=1):
        curve = base_curve + (parcel_id - 3.5) * 0.005
        noise = rng.normal(0, 0.01, size=(time_count, 20, 20)).astype(np.float32)
        ndvi[:, y:y + 20, x:x + 20] = curve[:, None, None] + noise
    ndvi[8:11, 25:45, 50:70] -= 0.15

    red = np.full_like(ndvi, 0.2, dtype=np.float32)
    nir = red * (1 + ndvi) / (1 - ndvi)

    path.parent.mkdir(parents=True, exist_ok=True)
    with Dataset(path, "w") as dataset:
        for group_name, array in (("B04", red), ("B08", nir)):
            group = dataset.createGroup(group_name)
            group.createDimension("time", time_count)
            group.createDimension("y", height)
            group.createDimension("x", width)
            variable = group.createVariable(group_name, "f4", ("time", "y", "x"))
            variable[:] = array
            time_var = group.createVariable("time", "i4", ("time",))
            time_var[:] = time

        parcel_group = dataset.createGroup("parcels")
        parcel_group.createDimension("y", height)
        parcel_group.createDimension("x", width)
        parcel_var = parcel_group.createVariable("parcels", "i4", ("y", "x"))
        parcel_var[:] = parcels

        label_group = dataset.createGroup("labels")
        label_group.createDimension("y", height)
        label_group.createDimension("x", width)
        label_var = label_group.createVariable("labels", "i2", ("y", "x"))
        label_var[:] = labels


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--keep", action="store_true", help="Keep the synthetic runtime directory")
    args = parser.parse_args()

    project_root = Path(__file__).resolve().parent
    runtime_root = project_root / "_smoke_test_runtime"
    if runtime_root.exists():
        shutil.rmtree(runtime_root)

    data_dir = runtime_root / "data" / "Sen4AgriNet" / "2019" / "TCG"
    output_dir = runtime_root / "output"
    create_test_patch(data_dir / "2019_31TCG_patch_00_00.nc")

    os.environ["SEN4AGRINET_DATA_ROOT"] = str(runtime_root / "data" / "Sen4AgriNet")
    os.environ["TOPJOURNAL_OUTPUT_ROOT"] = str(output_dir)
    os.environ["AI4B_DIR"] = str(runtime_root / "data" / "AI4Boundaries")
    sys.path.insert(0, str(project_root))

    from config import get_experiment_dir
    from npy_table_io import read_table, table_exists
    from run_prpad_threshold_sensitivity_fast import run_prpad_multi_k_fast
    from stage1_statistics import run_statistics
    from stage2_filtering_formal import run_formal_filtering
    from stage3_pixel_timeseries_streaming import run_pixel_timeseries_streaming
    from stage4_parcel_timeseries import run_parcel_timeseries
    from stage5_center_boundary import run_center_boundary_analysis
    from stage6_additional_baselines import run_iforest_time, run_parcel_meanstd
    from stage6_anomaly_detection import run_anomaly_detection
    from stage6_ba_prpad import run_ba_prpad_detection

    experiment_dir = get_experiment_dir("2019", "TCG")
    run_statistics("2019", "TCG", str(data_dir), experiment_dir)
    run_formal_filtering("2019", "TCG", experiment_dir)
    filtered = read_table(Path(experiment_dir) / "02_filtering" / "filtered_parcel_metadata.npy")
    if len(filtered) != 6:
        raise RuntimeError(f"Expected six synthetic parcels, got {len(filtered)}")

    run_pixel_timeseries_streaming("2019", "TCG", str(data_dir), experiment_dir)
    run_parcel_timeseries("2019", "TCG", experiment_dir, aggregation_methods=("mean", "median"))
    run_center_boundary_analysis("2019", "TCG", experiment_dir, aggregation="mean")
    run_anomaly_detection("2019", "TCG", experiment_dir, pixel_k=2.0, parcel_k=2.0, aggregation="mean")
    run_prpad_multi_k_fast("2019", "TCG", experiment_dir, [2.0], aggregation="mean")
    run_ba_prpad_detection(
        "2019", "TCG", experiment_dir, k=2.0, parcel_vote_tau=0.40,
        center_weight=1.0, boundary_weight=1.5, aggregation="median",
    )
    run_parcel_meanstd(Path(experiment_dir), k=2.0, tau=0.40)
    run_iforest_time(Path(experiment_dir), contamination=0.10, tau=0.40, random_state=42)

    required = [
        Path(experiment_dir) / "01_statistics" / "raw_parcel_metadata.npy",
        Path(experiment_dir) / "02_filtering" / "filtered_parcel_metadata.npy",
        Path(experiment_dir) / "03_pixel_timeseries" / "chunk_manifest.npy",
        Path(experiment_dir) / "04_parcel_timeseries" / "parcel_timeseries_summary.npy",
        Path(experiment_dir) / "05_center_boundary" / "parcel_boundary_center_difference.npy",
        Path(experiment_dir) / "06_anomaly_k2.0" / "pixel_vs_parcel_anomaly_comparison.npy",
        Path(experiment_dir) / "06_prpad_mad_k2.0" / "pixel_vs_parcel_anomaly_comparison.npy",
        Path(experiment_dir) / "06_extra_parcel_meanstd_k2p0_tau0p4" / "pixel_vs_parcel_anomaly_comparison.npy",
        Path(experiment_dir) / "06_extra_iforest_time_contam0p1_tau0p4" / "pixel_vs_parcel_anomaly_comparison.npy",
    ]
    for path in required:
        if not table_exists(path):
            raise FileNotFoundError(path)

    print("SMOKE TEST PASSED")
    print("Synthetic outputs:", output_dir)
    if not args.keep:
        shutil.rmtree(runtime_root)
        print("Synthetic runtime removed. Use --keep to retain it.")


if __name__ == "__main__":
    main()
