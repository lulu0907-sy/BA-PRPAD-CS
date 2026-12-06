# -*- coding: utf-8 -*-
"""Fast MedianMAD/PR-PAD using chunked NPY tables."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd

from config import (
    EPS, K_LIST, MIN_STD, NDVI_MAX, NDVI_MIN, OUTPUT_ROOT, REGIONS,
    ROBUST_SCALE, YEARS, get_experiment_dir,
)
from npy_table_io import read_table, save_dataframe_npy, table_exists
from utils import calc_continuous_anomaly_segments, ensure_dir, get_time_cols, safe_divide

GROUP_KEYS = ["year", "region", "experiment_id", "file", "parcel_id"]


def robust_median_mad(df, time_cols):
    values = df[time_cols].astype(float)
    median = values.median(axis=0, skipna=True)
    mad = values.sub(median, axis=1).abs().median(axis=0, skipna=True)
    robust_std = (ROBUST_SCALE * mad).fillna(0).replace(0, MIN_STD)
    return median, robust_std


def get_prpad_output_dir(experiment_dir, k, boundary_mode="original"):
    if boundary_mode == "original":
        return ensure_dir(os.path.join(experiment_dir, f"06_prpad_mad_k{k}"))
    return ensure_dir(os.path.join(experiment_dir, f"06_prpad_mad_{boundary_mode}_k{k}"))


def get_prpad_comparison_table(experiment_dir, k, boundary_mode="original"):
    return os.path.join(
        get_prpad_output_dir(experiment_dir, k, boundary_mode),
        "pixel_vs_parcel_anomaly_comparison.npy",
    )


def compute_pixel_prpad_multi_k(pixel_df, time_cols, year, region, k_list, boundary_mode):
    rows_by_k = {float(k): [] for k in k_list}
    for _, group in pixel_df.groupby(GROUP_KEYS, sort=False):
        file_name = str(group.iloc[0]["file"])
        parcel_id = int(group.iloc[0]["parcel_id"])
        crop = group["crop_label"].dropna()
        crop_label = int(crop.mode().iloc[0]) if len(crop) else -1
        center_group = group[group["pixel_type"] == "center"]
        if center_group.empty:
            continue
        center_ref, center_std = robust_median_mad(center_group, time_cols)
        base_rows = {
            float(k): {
                "year": str(year), "region": str(region),
                "experiment_id": f"{year}_{region}", "file": file_name,
                "parcel_id": parcel_id, "crop_label": crop_label,
                "pixel_k": float(k), "parcel_k": float(k),
                "aggregation": "mean", "boundary_mode": boundary_mode,
                "anomaly_method": "prpad_mad",
            }
            for k in k_list
        }
        for pixel_type in ("center", "boundary", "all"):
            sub = group if pixel_type == "all" else group[group["pixel_type"] == pixel_type]
            if sub.empty:
                for row in base_rows.values():
                    for name in (
                        "pixel_count", "overall_anomaly_rate", "mean_time_anomaly_rate",
                        "max_time_anomaly_rate", "anomaly_time_count",
                        "max_anomaly_segment_length",
                    ):
                        row[f"{pixel_type}_{name}"] = np.nan
                continue
            values = sub[time_cols].astype(float)
            valid = values.notna()
            abs_diff = values.sub(center_ref, axis=1).abs()
            valid_by_time = valid.sum(axis=0)
            total_valid = int(valid.sum().sum())
            for k, row in base_rows.items():
                anomaly = abs_diff.gt(k * center_std, axis=1) & valid
                count_by_time = anomaly.sum(axis=0)
                rate_by_time = count_by_time / valid_by_time.replace(0, np.nan)
                _, max_segment = calc_continuous_anomaly_segments((count_by_time > 0).values)
                row[f"{pixel_type}_pixel_count"] = int(len(sub))
                row[f"{pixel_type}_overall_anomaly_rate"] = safe_divide(
                    int(anomaly.sum().sum()), total_valid
                )
                row[f"{pixel_type}_mean_time_anomaly_rate"] = rate_by_time.mean(skipna=True)
                row[f"{pixel_type}_max_time_anomaly_rate"] = rate_by_time.max(skipna=True)
                row[f"{pixel_type}_anomaly_time_count"] = int((count_by_time > 0).sum())
                row[f"{pixel_type}_max_anomaly_segment_length"] = max_segment
        for k, row in base_rows.items():
            boundary_rate = row.get("boundary_overall_anomaly_rate", np.nan)
            center_rate = row.get("center_overall_anomaly_rate", np.nan)
            row["boundary_minus_center_anomaly_rate"] = boundary_rate - center_rate
            row["boundary_center_anomaly_ratio"] = safe_divide(boundary_rate, center_rate + EPS)
            row["BBI"] = row["boundary_minus_center_anomaly_rate"]
            row["BBI_ratio"] = row["boundary_center_anomaly_ratio"]
            rows_by_k[k].append(row)
    return rows_by_k


def compute_parcel_prpad_multi_k(parcel_df, time_cols, year, region, k_list, boundary_mode):
    rows_by_k = {float(k): [] for k in k_list}
    crop_groups = {label: group.copy() for label, group in parcel_df.groupby("crop_label")}
    for _, row in parcel_df.iterrows():
        crop_label = row["crop_label"]
        same_crop = crop_groups.get(crop_label)
        if same_crop is None:
            continue
        ref = same_crop[
            ~(
                (same_crop["file"].astype(str) == str(row["file"]))
                & (same_crop["parcel_id"].astype(int) == int(row["parcel_id"]))
            )
        ]
        if len(ref) < 3:
            continue
        ref_median, ref_std = robust_median_mad(ref, time_cols)
        values = row[time_cols].astype(float)
        valid = values.notna()
        abs_diff = (values - ref_median).abs()
        total_valid = int(valid.sum())
        for k in rows_by_k:
            anomaly = (abs_diff > k * ref_std) & valid
            _, max_segment = calc_continuous_anomaly_segments(anomaly.values)
            rows_by_k[k].append(
                {
                    "year": str(year), "region": str(region),
                    "experiment_id": f"{year}_{region}", "file": row["file"],
                    "parcel_id": int(row["parcel_id"]), "crop_label": int(crop_label),
                    "pixel_k": k, "parcel_k": k, "aggregation": "mean",
                    "boundary_mode": boundary_mode, "anomaly_method": "prpad_mad",
                    "reference_mode": "leave_one_out_crop",
                    "reference_parcel_count": int(len(ref)),
                    "parcel_valid_time_count": total_valid,
                    "parcel_anomaly_time_count": int(anomaly.sum()),
                    "parcel_overall_anomaly_rate": safe_divide(int(anomaly.sum()), total_valid),
                    "parcel_max_anomaly_segment_length": max_segment,
                }
            )
    return rows_by_k


def save_prpad_multi_k_outputs(
    year, region, experiment_dir, pixel_rows_by_k, parcel_rows_by_k,
    k_list, boundary_mode="original",
):
    for raw_k in k_list:
        k = float(raw_k)
        output_dir = Path(get_prpad_output_dir(experiment_dir, k, boundary_mode))
        pixel_df = pd.DataFrame(pixel_rows_by_k.get(k, []))
        parcel_df = pd.DataFrame(parcel_rows_by_k.get(k, []))
        save_dataframe_npy(pixel_df, output_dir / "pixel_anomaly_summary_by_parcel.npy")
        save_dataframe_npy(parcel_df, output_dir / "parcel_anomaly_summary.npy")
        if not parcel_df.empty:
            comparison = pixel_df.merge(
                parcel_df[
                    [
                        "year", "region", "experiment_id", "file", "parcel_id",
                        "parcel_overall_anomaly_rate", "parcel_anomaly_time_count",
                        "parcel_max_anomaly_segment_length", "reference_parcel_count",
                    ]
                ],
                on=GROUP_KEYS,
                how="left",
            )
        else:
            comparison = pixel_df.copy()
            for column in (
                "parcel_overall_anomaly_rate", "parcel_anomaly_time_count",
                "parcel_max_anomaly_segment_length", "reference_parcel_count",
            ):
                comparison[column] = np.nan
        comparison["all_minus_parcel_anomaly_rate"] = (
            comparison["all_overall_anomaly_rate"]
            - comparison["parcel_overall_anomaly_rate"]
        )
        comparison["all_parcel_anomaly_ratio"] = (
            comparison["all_overall_anomaly_rate"]
            / (comparison["parcel_overall_anomaly_rate"] + EPS)
        )
        comparison.loc[
            comparison["parcel_overall_anomaly_rate"].isna(),
            "all_parcel_anomaly_ratio",
        ] = np.nan
        comparison["PPD_signed"] = comparison["all_minus_parcel_anomaly_rate"]
        comparison["PPD"] = comparison["PPD_signed"].abs()
        comparison["PPD_ratio"] = comparison["all_parcel_anomaly_ratio"]
        save_dataframe_npy(comparison, output_dir / "pixel_vs_parcel_anomaly_comparison.npy")
        print(f"Saved NPY PR-PAD K={k} outputs:", output_dir)


def run_prpad_multi_k_fast(
    year, region, experiment_dir, k_list,
    boundary_mode="original", aggregation="mean",
):
    if boundary_mode == "original":
        pixel_dir = Path(experiment_dir) / "03_pixel_timeseries"
        parcel_dir = Path(experiment_dir) / "04_parcel_timeseries"
    else:
        pixel_dir = Path(experiment_dir) / f"03_pixel_timeseries_{boundary_mode}"
        parcel_dir = Path(experiment_dir) / f"04_parcel_timeseries_{boundary_mode}"

    manifest = read_table(pixel_dir / "chunk_manifest.npy")
    parcel_df = read_table(parcel_dir / f"parcel_center_timeseries_{aggregation}.npy")
    time_cols = get_time_cols(parcel_df)
    parcel_df[time_cols] = parcel_df[time_cols].apply(pd.to_numeric, errors="coerce")
    parcel_df[time_cols] = parcel_df[time_cols].where(
        (parcel_df[time_cols] >= NDVI_MIN) & (parcel_df[time_cols] <= NDVI_MAX), np.nan
    )

    pixel_rows_by_k = {float(k): [] for k in k_list}
    for index, manifest_row in manifest.iterrows():
        pixel_df = read_table(pixel_dir / str(manifest_row["chunk_file"]))
        if get_time_cols(pixel_df) != time_cols:
            raise ValueError("pixel and parcel time columns are inconsistent")
        pixel_df[time_cols] = pixel_df[time_cols].apply(pd.to_numeric, errors="coerce")
        pixel_df[time_cols] = pixel_df[time_cols].where(
            (pixel_df[time_cols] >= NDVI_MIN) & (pixel_df[time_cols] <= NDVI_MAX), np.nan
        )
        partial = compute_pixel_prpad_multi_k(
            pixel_df, time_cols, year, region, k_list, boundary_mode
        )
        for k, rows in partial.items():
            pixel_rows_by_k[k].extend(rows)
        if (index + 1) % 100 == 0 or index + 1 == len(manifest):
            print(f"MedianMAD chunks: {index + 1}/{len(manifest)}")

    parcel_rows_by_k = compute_parcel_prpad_multi_k(
        parcel_df, time_cols, year, region, k_list, boundary_mode
    )
    save_prpad_multi_k_outputs(
        year, region, experiment_dir, pixel_rows_by_k, parcel_rows_by_k,
        k_list, boundary_mode,
    )


def all_prpad_k_exist(experiment_dir, k_list, boundary_mode="original"):
    return all(
        table_exists(get_prpad_comparison_table(experiment_dir, float(k), boundary_mode))
        for k in k_list
    )


def run_all_thresholds_fast():
    for year in YEARS:
        for region in REGIONS:
            exp_dir = get_experiment_dir(year, region)
            if all_prpad_k_exist(exp_dir, K_LIST):
                print(f"Skip existing PR-PAD multi-K results: {year}_{region}")
                continue
            run_prpad_multi_k_fast(year, region, exp_dir, K_LIST)


def summarize_thresholds():
    output_dir = Path(ensure_dir(os.path.join(OUTPUT_ROOT, "08_prpad_threshold_sensitivity")))
    rows: list[dict[str, object]] = []
    all_comparison: list[pd.DataFrame] = []
    for year in YEARS:
        for region in REGIONS:
            exp_dir = get_experiment_dir(year, region)
            for raw_k in K_LIST:
                k = float(raw_k)
                table = get_prpad_comparison_table(exp_dir, k)
                if not table_exists(table):
                    print("Missing:", table)
                    continue
                df = read_table(table)
                df["K"] = k
                all_comparison.append(df)
                rows.append(
                    {
                        "year": str(year), "region": str(region), "K": k,
                        "parcel_count": len(df),
                        "center_anomaly_rate": df["center_overall_anomaly_rate"].mean(),
                        "boundary_anomaly_rate": df["boundary_overall_anomaly_rate"].mean(),
                        "all_pixel_anomaly_rate": df["all_overall_anomaly_rate"].mean(),
                        "parcel_anomaly_rate": df["parcel_overall_anomaly_rate"].mean(),
                        "BBI": df["BBI"].mean(), "BBI_ratio": df["BBI_ratio"].mean(),
                        "PPD": df["PPD"].mean(), "PPD_signed": df["PPD_signed"].mean(),
                        "PPD_ratio": df["PPD_ratio"].mean(),
                    }
                )
    summary = pd.DataFrame(rows)
    summary_out = output_dir / "prpad_threshold_sensitivity_summary.npy"
    save_dataframe_npy(summary, summary_out)
    if all_comparison:
        save_dataframe_npy(
            pd.concat(all_comparison, ignore_index=True),
            output_dir / "prpad_threshold_sensitivity_all_comparison.npy",
        )
    print("Saved:", summary_out)
    return str(summary_out)


if __name__ == "__main__":
    run_all_thresholds_fast()
    summarize_thresholds()
