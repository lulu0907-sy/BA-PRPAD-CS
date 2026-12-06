# -*- coding: utf-8 -*-
"""Stage 6 MeanSTD using chunked NPY input and NPY result tables.

The anomaly formulas are unchanged from the recovered implementation.  Pixel
chunks are processed one NetCDF patch at a time to reduce CSV parsing and peak
memory.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd

from config import MIN_STD, NDVI_MAX, NDVI_MIN
from npy_table_io import read_table, save_dataframe_npy
from utils import calc_continuous_anomaly_segments, ensure_dir, get_time_cols, safe_divide

GROUP_KEYS = ["year", "region", "experiment_id", "file", "parcel_id"]


def _pixel_records_from_group(
    group: pd.DataFrame,
    *,
    year: str,
    region: str,
    pixel_k: float,
    parcel_k: float,
    aggregation: str,
    boundary_mode: str,
    time_cols: list[str],
) -> list[dict[str, object]]:
    crop_label = int(group["crop_label"].mode().iloc[0])
    center_group = group[group["pixel_type"] == "center"]
    if center_group.empty:
        return []

    center_mean = center_group[time_cols].mean(axis=0, skipna=True)
    center_std = (
        center_group[time_cols].std(axis=0, skipna=True)
        .fillna(0).replace(0, MIN_STD)
    )
    file_name = str(group.iloc[0]["file"])
    parcel_id = int(group.iloc[0]["parcel_id"])

    records: list[dict[str, object]] = []
    for pixel_type in ("center", "boundary", "all"):
        sub = group if pixel_type == "all" else group[group["pixel_type"] == pixel_type]
        if sub.empty:
            continue
        values = sub[time_cols].astype(float)
        valid = values.notna()
        anomaly = (values - center_mean).abs().gt(pixel_k * center_std, axis=1)
        valid_by_time = valid.sum(axis=0)
        anomaly_by_time = (anomaly & valid).sum(axis=0)
        rate_by_time = anomaly_by_time / valid_by_time.replace(0, np.nan)
        total_valid = int(valid.sum().sum())
        total_anomaly = int((anomaly & valid).sum().sum())
        segment_count, max_segment = calc_continuous_anomaly_segments(
            (anomaly_by_time > 0).values
        )
        record: dict[str, object] = {
            "year": str(year), "region": str(region),
            "experiment_id": f"{year}_{region}", "file": file_name,
            "parcel_id": parcel_id, "crop_label": crop_label,
            "pixel_type": pixel_type, "pixel_k": float(pixel_k),
            "parcel_k": float(parcel_k), "aggregation": aggregation,
            "boundary_mode": boundary_mode, "pixel_count": int(len(sub)),
            "valid_time_count": int((valid_by_time > 0).sum()),
            "total_valid_observations": total_valid,
            "total_anomaly_observations": total_anomaly,
            "overall_anomaly_rate": safe_divide(total_anomaly, total_valid),
            "anomaly_time_count": int((anomaly_by_time > 0).sum()),
            "mean_time_anomaly_rate": rate_by_time.mean(skipna=True),
            "max_time_anomaly_rate": rate_by_time.max(skipna=True),
            "anomaly_segment_count": segment_count,
            "max_anomaly_segment_length": max_segment,
        }
        for time_col in time_cols:
            record[f"anomaly_count_{time_col}"] = int(anomaly_by_time[time_col])
            record[f"valid_count_{time_col}"] = int(valid_by_time[time_col])
            record[f"anomaly_rate_{time_col}"] = (
                float(rate_by_time[time_col]) if valid_by_time[time_col] > 0 else np.nan
            )
        records.append(record)
    return records


def run_anomaly_detection(
    year: str,
    region: str,
    experiment_dir: str,
    pixel_k=2.0,
    parcel_k=2.0,
    aggregation="mean",
    boundary_mode="original",
    reference_mode="leave_one_out_crop",
):
    if boundary_mode == "original":
        pixel_dir = Path(experiment_dir) / "03_pixel_timeseries"
        parcel_dir = Path(experiment_dir) / "04_parcel_timeseries"
        output_dir = Path(ensure_dir(os.path.join(experiment_dir, f"06_anomaly_k{pixel_k}")))
    else:
        pixel_dir = Path(experiment_dir) / f"03_pixel_timeseries_{boundary_mode}"
        parcel_dir = Path(experiment_dir) / f"04_parcel_timeseries_{boundary_mode}"
        output_dir = Path(
            ensure_dir(os.path.join(experiment_dir, f"06_anomaly_{boundary_mode}_k{pixel_k}"))
        )

    manifest = read_table(pixel_dir / "chunk_manifest.npy")
    parcel_center_df = read_table(
        parcel_dir / f"parcel_center_timeseries_{aggregation}.npy"
    )
    if manifest.empty or parcel_center_df.empty:
        raise RuntimeError(f"Missing/empty Stage 3 or Stage 4 data for {year}_{region}")

    time_cols = get_time_cols(parcel_center_df)
    parcel_center_df[time_cols] = parcel_center_df[time_cols].apply(pd.to_numeric, errors="coerce")
    parcel_center_df[time_cols] = parcel_center_df[time_cols].where(
        (parcel_center_df[time_cols] >= NDVI_MIN) & (parcel_center_df[time_cols] <= NDVI_MAX),
        np.nan,
    )

    print("=" * 90)
    print(f"NPY MeanSTD: {year}_{region}, K={pixel_k}, mode={boundary_mode}")
    print("Chunks:", len(manifest), "Parcel curves:", len(parcel_center_df))
    print("=" * 90)

    pixel_records: list[dict[str, object]] = []
    pixel_row_count = 0
    for chunk_index, manifest_row in manifest.iterrows():
        pixel_df = read_table(pixel_dir / str(manifest_row["chunk_file"]))
        chunk_time_cols = get_time_cols(pixel_df)
        if chunk_time_cols != time_cols:
            raise ValueError("pixel and parcel time columns are inconsistent")
        pixel_df[time_cols] = pixel_df[time_cols].apply(pd.to_numeric, errors="coerce")
        pixel_df[time_cols] = pixel_df[time_cols].where(
            (pixel_df[time_cols] >= NDVI_MIN) & (pixel_df[time_cols] <= NDVI_MAX), np.nan
        )
        pixel_row_count += len(pixel_df)
        for _, group in pixel_df.groupby(GROUP_KEYS, sort=False):
            pixel_records.extend(
                _pixel_records_from_group(
                    group, year=str(year), region=str(region),
                    pixel_k=float(pixel_k), parcel_k=float(parcel_k),
                    aggregation=aggregation, boundary_mode=boundary_mode,
                    time_cols=time_cols,
                )
            )
        if (chunk_index + 1) % 100 == 0 or chunk_index + 1 == len(manifest):
            print(f"Processed chunks: {chunk_index + 1}/{len(manifest)}")

    pixel_anomaly_df = pd.DataFrame(pixel_records)
    pixel_records_out = output_dir / "pixel_anomaly_records.npy"
    save_dataframe_npy(pixel_anomaly_df, pixel_records_out)

    summary_rows: list[dict[str, object]] = []
    for keys, group in pixel_anomaly_df.groupby(GROUP_KEYS, sort=False):
        _, _, _, file_name, parcel_id = keys
        row: dict[str, object] = {
            "year": str(year), "region": str(region),
            "experiment_id": f"{year}_{region}", "file": file_name,
            "parcel_id": int(parcel_id), "pixel_k": float(pixel_k),
            "parcel_k": float(parcel_k), "aggregation": aggregation,
            "boundary_mode": boundary_mode,
        }
        crop_values = group["crop_label"].dropna().unique()
        row["crop_label"] = int(crop_values[0]) if len(crop_values) else np.nan
        for ptype in ("center", "boundary", "all"):
            sub = group[group["pixel_type"] == ptype]
            if sub.empty:
                for name in (
                    "pixel_count", "overall_anomaly_rate", "mean_time_anomaly_rate",
                    "max_time_anomaly_rate", "anomaly_time_count",
                    "max_anomaly_segment_length",
                ):
                    row[f"{ptype}_{name}"] = np.nan
            else:
                source = sub.iloc[0]
                for name in (
                    "pixel_count", "overall_anomaly_rate", "mean_time_anomaly_rate",
                    "max_time_anomaly_rate", "anomaly_time_count",
                    "max_anomaly_segment_length",
                ):
                    row[f"{ptype}_{name}"] = source[name]
        row["boundary_minus_center_anomaly_rate"] = (
            row["boundary_overall_anomaly_rate"] - row["center_overall_anomaly_rate"]
        )
        row["boundary_center_anomaly_ratio"] = safe_divide(
            row["boundary_overall_anomaly_rate"], row["center_overall_anomaly_rate"]
        )
        summary_rows.append(row)
    pixel_summary_df = pd.DataFrame(summary_rows)
    pixel_summary_out = output_dir / "pixel_anomaly_summary_by_parcel.npy"
    save_dataframe_npy(pixel_summary_df, pixel_summary_out)

    time_summary_records: list[dict[str, object]] = []
    for pixel_type in ("center", "boundary", "all"):
        sub = pixel_anomaly_df[pixel_anomaly_df["pixel_type"] == pixel_type]
        for time_col in time_cols:
            anomaly_col = f"anomaly_count_{time_col}"
            valid_col = f"valid_count_{time_col}"
            total_anomaly = sub[anomaly_col].sum() if anomaly_col in sub else 0
            total_valid = sub[valid_col].sum() if valid_col in sub else 0
            time_summary_records.append(
                {
                    "year": str(year), "region": str(region),
                    "experiment_id": f"{year}_{region}", "pixel_type": pixel_type,
                    "pixel_k": float(pixel_k), "aggregation": aggregation,
                    "boundary_mode": boundary_mode, "time": time_col,
                    "time_index": int(time_col.replace("t", "")),
                    "total_valid_observations": int(total_valid),
                    "total_anomaly_observations": int(total_anomaly),
                    "anomaly_rate": safe_divide(total_anomaly, total_valid),
                }
            )
    pixel_time_summary_df = pd.DataFrame(time_summary_records)
    pixel_time_summary_out = output_dir / "pixel_anomaly_summary_by_time.npy"
    save_dataframe_npy(pixel_time_summary_df, pixel_time_summary_out)

    parcel_records: list[dict[str, object]] = []
    crop_groups = {
        label: group.copy() for label, group in parcel_center_df.groupby("crop_label", sort=False)
    }
    for _, row in parcel_center_df.iterrows():
        crop_label = row["crop_label"]
        same_crop = crop_groups.get(crop_label)
        if same_crop is None:
            continue
        if reference_mode == "leave_one_out_crop":
            same_crop = same_crop[
                ~(
                    (same_crop["file"].astype(str) == str(row["file"]))
                    & (same_crop["parcel_id"].astype(int) == int(row["parcel_id"]))
                )
            ]
        if len(same_crop) < 3:
            continue
        ref_mean = same_crop[time_cols].mean(axis=0, skipna=True)
        ref_std = same_crop[time_cols].std(axis=0, skipna=True).fillna(0).replace(0, MIN_STD)
        values = row[time_cols].astype(float)
        valid = values.notna()
        anomaly = ((values - ref_mean).abs() > parcel_k * ref_std) & valid
        segment_count, max_segment = calc_continuous_anomaly_segments(anomaly.values)
        record: dict[str, object] = {
            "year": str(year), "region": str(region),
            "experiment_id": f"{year}_{region}", "file": row["file"],
            "parcel_id": int(row["parcel_id"]), "crop_label": int(crop_label),
            "pixel_k": float(pixel_k), "parcel_k": float(parcel_k),
            "aggregation": aggregation, "boundary_mode": boundary_mode,
            "reference_mode": reference_mode,
            "reference_parcel_count": int(len(same_crop)),
            "parcel_valid_time_count": int(valid.sum()),
            "parcel_anomaly_time_count": int(anomaly.sum()),
            "parcel_overall_anomaly_rate": safe_divide(int(anomaly.sum()), int(valid.sum())),
            "parcel_anomaly_segment_count": segment_count,
            "parcel_max_anomaly_segment_length": max_segment,
        }
        for time_col in time_cols:
            record[f"parcel_anomaly_{time_col}"] = bool(anomaly[time_col]) if valid[time_col] else False
        parcel_records.append(record)

    parcel_anomaly_df = pd.DataFrame(parcel_records)
    parcel_records_out = output_dir / "parcel_anomaly_records.npy"
    parcel_summary_out = output_dir / "parcel_anomaly_summary.npy"
    save_dataframe_npy(parcel_anomaly_df, parcel_records_out)
    save_dataframe_npy(parcel_anomaly_df, parcel_summary_out)

    comparison_df = pixel_summary_df.merge(
        parcel_anomaly_df[
            [
                "year", "region", "experiment_id", "file", "parcel_id",
                "parcel_overall_anomaly_rate", "parcel_anomaly_time_count",
                "parcel_max_anomaly_segment_length", "reference_parcel_count",
            ]
        ],
        on=GROUP_KEYS,
        how="left",
    )
    comparison_df["all_minus_parcel_anomaly_rate"] = (
        comparison_df["all_overall_anomaly_rate"]
        - comparison_df["parcel_overall_anomaly_rate"]
    )
    comparison_df["all_parcel_anomaly_ratio"] = (
        comparison_df["all_overall_anomaly_rate"]
        / comparison_df["parcel_overall_anomaly_rate"].replace(0, np.nan)
    )
    comparison_out = output_dir / "pixel_vs_parcel_anomaly_comparison.npy"
    save_dataframe_npy(comparison_df, comparison_out)

    report_out = output_dir / "experiment_3_summary.txt"
    with report_out.open("w", encoding="utf-8") as handle:
        handle.write(f"Experiment: {year}_{region}\n")
        handle.write(
            f"pixel_k={pixel_k}, parcel_k={parcel_k}, aggregation={aggregation}, "
            f"boundary_mode={boundary_mode}\n"
        )
        handle.write(f"pixel source rows: {pixel_row_count}\n")
        handle.write(f"pixel records: {len(pixel_anomaly_df)}\n")
        handle.write(f"parcel records: {len(parcel_anomaly_df)}\n")

    print("Saved NPY anomaly outputs:", output_dir)
    return {
        "pixel_anomaly_records": str(pixel_records_out),
        "pixel_summary": str(pixel_summary_out),
        "pixel_time_summary": str(pixel_time_summary_out),
        "parcel_records": str(parcel_records_out),
        "parcel_summary": str(parcel_summary_out),
        "comparison": str(comparison_out),
    }


if __name__ == "__main__":
    from config import MAIN_K, REGIONS, YEARS, get_experiment_dir

    for y in YEARS:
        for r in REGIONS:
            run_anomaly_detection(
                str(y), str(r), get_experiment_dir(str(y), str(r)),
                pixel_k=MAIN_K, parcel_k=MAIN_K,
            )
