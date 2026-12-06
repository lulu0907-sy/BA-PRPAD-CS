# -*- coding: utf-8 -*-
"""
Stage 5: Center-vs-boundary parcel NDVI difference analysis.

Outputs under <experiment_dir>/05_center_boundary or 05_center_boundary_<boundary_mode>:
- parcel_boundary_center_difference.npy
- figures/
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from utils import ensure_dir, get_time_cols
from npy_table_io import read_table, save_dataframe_npy


def run_center_boundary_analysis(year: str, region: str, experiment_dir: str, aggregation="mean", boundary_mode="original"):
    if boundary_mode == "original":
        parcel_dir = os.path.join(experiment_dir, "04_parcel_timeseries")
        output_dir = ensure_dir(os.path.join(experiment_dir, "05_center_boundary"))
    else:
        parcel_dir = os.path.join(experiment_dir, f"04_parcel_timeseries_{boundary_mode}")
        output_dir = ensure_dir(os.path.join(experiment_dir, f"05_center_boundary_{boundary_mode}"))

    fig_dir = ensure_dir(os.path.join(output_dir, "figures"))
    out_table = os.path.join(output_dir, "parcel_boundary_center_difference.npy")

    center_table = os.path.join(parcel_dir, f"parcel_center_timeseries_{aggregation}.npy")
    boundary_table = os.path.join(parcel_dir, f"parcel_boundary_timeseries_{aggregation}.npy")
    all_table = os.path.join(parcel_dir, f"parcel_all_timeseries_{aggregation}.npy")

    center_df = read_table(center_table)
    boundary_df = read_table(boundary_table)
    all_df = read_table(all_table)

    time_cols = get_time_cols(center_df)
    group_keys = ["year", "region", "experiment_id", "file", "parcel_id"]

    center_df = center_df.sort_values(group_keys).reset_index(drop=True)
    boundary_df = boundary_df.sort_values(group_keys).reset_index(drop=True)
    all_df = all_df.sort_values(group_keys).reset_index(drop=True)

    center_keys = center_df[group_keys].astype(str).agg("_".join, axis=1)
    boundary_keys = boundary_df[group_keys].astype(str).agg("_".join, axis=1)
    all_keys = all_df[group_keys].astype(str).agg("_".join, axis=1)

    if not center_keys.equals(boundary_keys):
        raise ValueError("center and boundary parcel tables are not aligned")
    if not center_keys.equals(all_keys):
        raise ValueError("center and all parcel tables are not aligned")

    center_values = center_df[time_cols].astype(float)
    boundary_values = boundary_df[time_cols].astype(float)
    all_values = all_df[time_cols].astype(float)

    diff_values = boundary_values - center_values
    abs_diff_values = diff_values.abs()
    valid_mask = center_values.notna() & boundary_values.notna()
    valid_time_count = valid_mask.sum(axis=1)

    meta_cols = [
        "year", "region", "experiment_id", "file", "parcel_id", "crop_label",
        "pixel_count", "center_count", "boundary_count", "center_ratio", "boundary_ratio",
    ]
    diff_df = center_df[meta_cols].copy()
    diff_df["aggregation"] = aggregation
    diff_df["boundary_mode"] = boundary_mode
    diff_df["valid_time_count"] = valid_time_count

    diff_df["mean_signed_time_diff"] = diff_values.mean(axis=1, skipna=True)
    diff_df["mean_abs_time_diff"] = abs_diff_values.mean(axis=1, skipna=True)
    diff_df["max_abs_time_diff"] = abs_diff_values.max(axis=1, skipna=True)
    diff_df["std_signed_time_diff"] = diff_values.std(axis=1, skipna=True)
    diff_df["positive_diff_ratio"] = (diff_values > 0).sum(axis=1) / valid_time_count.replace(0, np.nan)
    diff_df["negative_diff_ratio"] = (diff_values < 0).sum(axis=1) / valid_time_count.replace(0, np.nan)

    diff_df["center_ndvi_mean"] = center_values.mean(axis=1, skipna=True)
    diff_df["boundary_ndvi_mean"] = boundary_values.mean(axis=1, skipna=True)
    diff_df["all_ndvi_mean"] = all_values.mean(axis=1, skipna=True)
    diff_df["center_ndvi_std"] = center_values.std(axis=1, skipna=True)
    diff_df["boundary_ndvi_std"] = boundary_values.std(axis=1, skipna=True)
    diff_df["all_ndvi_std"] = all_values.std(axis=1, skipna=True)
    diff_df["boundary_center_ndvi_mean_diff"] = diff_df["boundary_ndvi_mean"] - diff_df["center_ndvi_mean"]
    diff_df["boundary_center_ndvi_mean_abs_diff"] = diff_df["boundary_center_ndvi_mean_diff"].abs()

    diff_df["center_ndvi_amplitude"] = center_values.max(axis=1, skipna=True) - center_values.min(axis=1, skipna=True)
    diff_df["boundary_ndvi_amplitude"] = boundary_values.max(axis=1, skipna=True) - boundary_values.min(axis=1, skipna=True)
    diff_df["all_ndvi_amplitude"] = all_values.max(axis=1, skipna=True) - all_values.min(axis=1, skipna=True)
    diff_df["boundary_center_amplitude_diff"] = diff_df["boundary_ndvi_amplitude"] - diff_df["center_ndvi_amplitude"]
    diff_df["boundary_center_std_ratio"] = diff_df["boundary_ndvi_std"] / diff_df["center_ndvi_std"].replace(0, np.nan)

    all_center_abs_diff = (all_values - center_values).abs()
    diff_df["mean_abs_all_center_diff"] = all_center_abs_diff.mean(axis=1, skipna=True)
    diff_df["max_abs_all_center_diff"] = all_center_abs_diff.max(axis=1, skipna=True)

    save_dataframe_npy(diff_df, out_table)

    # Figures
    plt.figure(figsize=(8, 5))
    plt.hist(diff_df["mean_abs_time_diff"].dropna(), bins=40)
    plt.xlabel("Mean absolute NDVI difference")
    plt.ylabel("Parcel count")
    plt.title(f"{year}_{region}: Boundary-center NDVI difference")
    plt.tight_layout()
    plt.savefig(os.path.join(fig_dir, "mean_abs_time_diff_hist.png"), dpi=300)
    plt.close()

    plt.figure(figsize=(8, 5))
    plt.scatter(diff_df["boundary_ratio"], diff_df["mean_abs_time_diff"], s=12, alpha=0.5)
    plt.xlabel("Boundary ratio")
    plt.ylabel("Mean absolute NDVI difference")
    plt.title(f"{year}_{region}: Boundary ratio vs NDVI difference")
    plt.tight_layout()
    plt.savefig(os.path.join(fig_dir, "boundary_ratio_vs_diff.png"), dpi=300)
    plt.close()

    # crop-level boxplot if not too many classes
    crop_counts = diff_df["crop_label"].value_counts().sort_index()
    valid_crops = crop_counts[crop_counts >= 3].index.tolist()
    if len(valid_crops) >= 2:
        data = [diff_df.loc[diff_df["crop_label"] == c, "mean_abs_time_diff"].dropna().values for c in valid_crops]
        plt.figure(figsize=(max(8, len(valid_crops) * 0.8), 5))
        plt.boxplot(data, labels=[str(c) for c in valid_crops], showfliers=False)
        plt.xlabel("Crop label")
        plt.ylabel("Mean absolute NDVI difference")
        plt.title(f"{year}_{region}: Crop-wise boundary-center difference")
        plt.tight_layout()
        plt.savefig(os.path.join(fig_dir, "crop_wise_diff_boxplot.png"), dpi=300)
        plt.close()

    print("Saved:", out_table)
    return out_table


if __name__ == "__main__":
    from config import YEARS, REGIONS, get_experiment_dir
    for y in YEARS:
        for r in REGIONS:
            run_center_boundary_analysis(y, r, get_experiment_dir(y, r), aggregation="mean")
