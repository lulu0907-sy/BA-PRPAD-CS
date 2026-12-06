# -*- coding: utf-8 -*-
"""Stage 4: aggregate chunked NPY pixel time series into parcel curves.

The aggregation formulas are unchanged.  The implementation reads one patch
chunk at a time, so it no longer parses or materializes a region-scale CSV.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd

from config import AGGREGATION_METHODS, NDVI_MAX, NDVI_MIN
from npy_table_io import read_table, save_dataframe_npy
from utils import ensure_dir, get_time_cols

GROUP_KEYS = ["year", "region", "experiment_id", "file", "parcel_id"]


def _aggregate_timeseries(df, time_cols, method="mean"):
    if method == "mean":
        return df.groupby(GROUP_KEYS, sort=False)[time_cols].mean().reset_index()
    if method == "median":
        return df.groupby(GROUP_KEYS, sort=False)[time_cols].median().reset_index()
    raise ValueError(f"Unknown aggregation method: {method}")


def _generate_parcel_timeseries(pixel_df, base_info, time_cols, pixel_type, method):
    if pixel_type == "all":
        sub_df = pixel_df
    else:
        sub_df = pixel_df[pixel_df["pixel_type"] == pixel_type]

    if len(sub_df) == 0:
        return pd.DataFrame()

    ts = _aggregate_timeseries(sub_df, time_cols, method=method)
    ts["valid_time_count"] = ts[time_cols].notna().sum(axis=1)
    ts["missing_time_count"] = ts[time_cols].isna().sum(axis=1)
    ts["missing_time_ratio"] = ts["missing_time_count"] / len(time_cols)
    ts["ndvi_mean"] = ts[time_cols].mean(axis=1, skipna=True)
    ts["ndvi_std"] = ts[time_cols].std(axis=1, skipna=True)
    ts["ndvi_min"] = ts[time_cols].min(axis=1, skipna=True)
    ts["ndvi_max"] = ts[time_cols].max(axis=1, skipna=True)
    ts["ndvi_amplitude"] = ts["ndvi_max"] - ts["ndvi_min"]

    out = base_info.merge(ts, on=GROUP_KEYS, how="left")
    out["timeseries_type"] = pixel_type
    out["aggregation"] = method
    return out


def _base_info(pixel_df: pd.DataFrame, boundary_mode: str) -> pd.DataFrame:
    crop_info = (
        pixel_df.groupby(GROUP_KEYS, sort=False)["crop_label"]
        .agg(lambda x: x.mode().iloc[0])
        .reset_index()
    )
    pixel_count = pixel_df.groupby(GROUP_KEYS, sort=False).size().reset_index(name="pixel_count")
    center_count = (
        pixel_df[pixel_df["pixel_type"] == "center"]
        .groupby(GROUP_KEYS, sort=False)
        .size()
        .reset_index(name="center_count")
    )
    boundary_count = (
        pixel_df[pixel_df["pixel_type"] == "boundary"]
        .groupby(GROUP_KEYS, sort=False)
        .size()
        .reset_index(name="boundary_count")
    )

    base = crop_info.merge(pixel_count, on=GROUP_KEYS, how="left")
    base = base.merge(center_count, on=GROUP_KEYS, how="left")
    base = base.merge(boundary_count, on=GROUP_KEYS, how="left")
    base["center_count"] = base["center_count"].fillna(0).astype(int)
    base["boundary_count"] = base["boundary_count"].fillna(0).astype(int)
    base["center_ratio"] = base["center_count"] / base["pixel_count"].replace(0, np.nan)
    base["boundary_ratio"] = base["boundary_count"] / base["pixel_count"].replace(0, np.nan)
    base["boundary_mode"] = boundary_mode
    return base


def run_parcel_timeseries(
    year: str,
    region: str,
    experiment_dir: str,
    boundary_mode="original",
    aggregation_methods=AGGREGATION_METHODS,
):
    if boundary_mode == "original":
        pixel_dir = Path(experiment_dir) / "03_pixel_timeseries"
        output_dir = Path(ensure_dir(str(Path(experiment_dir) / "04_parcel_timeseries")))
    else:
        pixel_dir = Path(experiment_dir) / f"03_pixel_timeseries_{boundary_mode}"
        output_dir = Path(
            ensure_dir(str(Path(experiment_dir) / f"04_parcel_timeseries_{boundary_mode}"))
        )

    manifest_path = pixel_dir / "chunk_manifest.npy"
    manifest = read_table(manifest_path)
    if manifest.empty:
        raise RuntimeError(f"Empty Stage 3 manifest: {manifest_path}")

    accum: dict[tuple[str, str], list[pd.DataFrame]] = {
        (pixel_type, method): []
        for method in aggregation_methods
        for pixel_type in ("center", "boundary", "all")
    }
    summary_frames: list[pd.DataFrame] = []
    canonical_time_cols: list[str] | None = None

    print("=" * 90)
    print(f"NPY Stage 4: {year}_{region}, mode={boundary_mode}")
    print("Chunks:", len(manifest))
    print("=" * 90)

    for index, row in manifest.iterrows():
        chunk_path = pixel_dir / str(row["chunk_file"])
        pixel_df = read_table(chunk_path)
        if pixel_df.empty:
            continue
        time_cols = get_time_cols(pixel_df)
        if canonical_time_cols is None:
            canonical_time_cols = time_cols
        elif time_cols != canonical_time_cols:
            raise ValueError(f"Inconsistent time columns in {chunk_path}")

        pixel_df[time_cols] = pixel_df[time_cols].apply(pd.to_numeric, errors="coerce")
        pixel_df[time_cols] = pixel_df[time_cols].where(
            (pixel_df[time_cols] >= NDVI_MIN) & (pixel_df[time_cols] <= NDVI_MAX),
            np.nan,
        )
        base = _base_info(pixel_df, boundary_mode)
        summary_frames.append(base)

        for method in aggregation_methods:
            for pixel_type in ("center", "boundary", "all"):
                out = _generate_parcel_timeseries(
                    pixel_df, base, time_cols, pixel_type, method
                )
                if not out.empty:
                    accum[(pixel_type, method)].append(out)

        if (index + 1) % 100 == 0 or index + 1 == len(manifest):
            print(f"Processed chunks: {index + 1}/{len(manifest)}")

    if canonical_time_cols is None:
        raise RuntimeError("No non-empty pixel chunks were found")

    outputs: dict[str, str] = {}
    for method in aggregation_methods:
        for pixel_type in ("center", "boundary", "all"):
            frames = accum[(pixel_type, method)]
            out_df = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
            out_path = output_dir / f"parcel_{pixel_type}_timeseries_{method}.npy"
            save_dataframe_npy(out_df, out_path)
            outputs[f"{pixel_type}_{method}"] = str(out_path)
            print("Saved:", out_path, "rows=", len(out_df))

    summary_df = pd.concat(summary_frames, ignore_index=True)
    summary_out = output_dir / "parcel_timeseries_summary.npy"
    save_dataframe_npy(summary_df, summary_out)
    outputs["summary"] = str(summary_out)
    return outputs


if __name__ == "__main__":
    from config import REGIONS, YEARS, get_experiment_dir

    for y in YEARS:
        for r in REGIONS:
            run_parcel_timeseries(str(y), str(r), get_experiment_dir(str(y), str(r)))
