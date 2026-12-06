# -*- coding: utf-8 -*-
"""
Stage 1: Sen4AgriNet full patch/parcel statistics.

Outputs under <experiment_dir>/01_statistics:
- raw_patch_metadata.npy
- raw_parcel_metadata.npy
"""

import os
import glob
import warnings
import numpy as np
import pandas as pd
from netCDF4 import Dataset
from scipy.ndimage import binary_erosion, label

from config import NDVI_MIN, NDVI_MAX
from utils import ensure_dir
from npy_table_io import save_dataframe_npy

warnings.filterwarnings("ignore", category=RuntimeWarning)


def _nanmean_or_nan(values):
    values = np.asarray(values, dtype=float)
    if values.size == 0 or np.all(np.isnan(values)):
        return np.nan
    return float(np.nanmean(values))


def _nanstd_or_nan(values):
    values = np.asarray(values, dtype=float)
    if values.size == 0 or np.all(np.isnan(values)):
        return np.nan
    return float(np.nanstd(values))


def _nanamp_or_nan(values):
    values = np.asarray(values, dtype=float)
    if values.size == 0 or np.all(np.isnan(values)):
        return np.nan
    return float(np.nanmax(values) - np.nanmin(values))


def run_statistics(year: str, region: str, data_dir: str, experiment_dir: str):
    output_dir = ensure_dir(os.path.join(experiment_dir, "01_statistics"))
    raw_patch_out = os.path.join(output_dir, "raw_patch_metadata.npy")
    raw_parcel_out = os.path.join(output_dir, "raw_parcel_metadata.npy")

    nc_files = sorted(glob.glob(os.path.join(data_dir, "*.nc")))

    print("=" * 80)
    print(f"Stage 1 Statistics: {year}_{region}")
    print("Data dir:", data_dir)
    print("Total nc files:", len(nc_files))
    print("=" * 80)

    if len(nc_files) == 0:
        raise RuntimeError(f"No .nc files found in {data_dir}")

    patch_results = []
    parcel_results = []

    for idx, nc_path in enumerate(nc_files):
        fname = os.path.basename(nc_path)
        print(f"\n[{idx + 1}/{len(nc_files)}] Processing: {fname}")

        try:
            ds = Dataset(nc_path)
            red = ds.groups["B04"].variables["B04"][:].astype(np.float32)
            nir = ds.groups["B08"].variables["B08"][:].astype(np.float32)
            parcels = ds.groups["parcels"].variables["parcels"][:]
            labels_arr = ds.groups["labels"].variables["labels"][:]

            if "time" in ds.groups["B04"].variables:
                time = ds.groups["B04"].variables["time"][:]
            else:
                time = np.arange(red.shape[0])

            if red.shape != nir.shape:
                raise RuntimeError(f"B04/B08 shape mismatch: {red.shape} vs {nir.shape}")
            if red.ndim != 3:
                raise RuntimeError(f"B04/B08 should be 3D, got {red.shape}")
            if parcels.shape != red.shape[1:]:
                raise RuntimeError(f"parcels shape {parcels.shape} != image shape {red.shape[1:]}")

            ndvi = (nir - red) / (nir + red + 1e-6)
            ndvi[(ndvi < NDVI_MIN) | (ndvi > NDVI_MAX)] = np.nan

            H, W = parcels.shape
            total_pixels = int(H * W)
            parcel_pixels = int(np.sum(parcels != 0))
            agriculture_ratio = parcel_pixels / total_pixels if total_pixels > 0 else np.nan
            patch_nan_ratio = float(np.isnan(ndvi).mean())

            parcel_ids = np.unique(parcels)
            parcel_ids = parcel_ids[parcel_ids != 0]

            patch_sizes = []
            patch_boundary_ratios = []
            patch_temporal_smoothness = []

            for parcel_id in parcel_ids:
                parcel_mask = parcels == parcel_id
                parcel_size = int(np.sum(parcel_mask))
                if parcel_size <= 0:
                    continue

                adaptive_iters = max(1, int(np.sqrt(parcel_size) / 20))
                eroded_mask = binary_erosion(parcel_mask, iterations=adaptive_iters)
                boundary_mask = parcel_mask ^ eroded_mask
                center_mask = eroded_mask

                _, cc_num = label(center_mask)

                center_pixels = int(np.sum(center_mask))
                boundary_pixels = int(np.sum(boundary_mask))
                center_ratio = center_pixels / parcel_size
                boundary_ratio = boundary_pixels / parcel_size

                crop_values = labels_arr[parcel_mask]
                crop_values = crop_values[crop_values != 0]
                if len(crop_values) > 0:
                    crop_values = crop_values.astype(int)
                    counts = np.bincount(crop_values)
                    dominant_label = int(counts.argmax())
                    crop_purity = float(counts[dominant_label] / len(crop_values))
                else:
                    dominant_label = -1
                    crop_purity = np.nan

                parcel_curve = []
                center_curve = []
                boundary_curve = []

                for t in range(ndvi.shape[0]):
                    ndvi_t = ndvi[t]
                    parcel_curve.append(_nanmean_or_nan(ndvi_t[parcel_mask]))
                    center_curve.append(_nanmean_or_nan(ndvi_t[center_mask]))
                    boundary_curve.append(_nanmean_or_nan(ndvi_t[boundary_mask]))

                parcel_curve = np.array(parcel_curve, dtype=float)
                center_curve = np.array(center_curve, dtype=float)
                boundary_curve = np.array(boundary_curve, dtype=float)

                valid_mask = ~np.isnan(center_curve)
                valid_count = int(np.sum(valid_mask))
                nan_ratio = 1.0 - valid_count / len(center_curve) if len(center_curve) else np.nan

                temporal_amplitude = _nanamp_or_nan(center_curve)
                center_std = _nanstd_or_nan(center_curve)
                boundary_std = _nanstd_or_nan(boundary_curve)
                parcel_std = _nanstd_or_nan(parcel_curve)

                valid_curve = center_curve[valid_mask]
                valid_time = time[valid_mask]
                if len(valid_curve) > 1:
                    dt = np.diff(valid_time).astype(float)
                    dt[dt == 0] = 1
                    temporal_smoothness = float(np.mean(np.abs(np.diff(valid_curve)) / dt))
                else:
                    temporal_smoothness = np.nan

                parcel_results.append({
                    "year": str(year),
                    "region": str(region),
                    "experiment_id": f"{year}_{region}",
                    "file": fname,
                    "parcel_id": int(parcel_id),
                    "crop_label": dominant_label,
                    "crop_purity": crop_purity,
                    "parcel_size": parcel_size,
                    "center_pixels": center_pixels,
                    "boundary_pixels": boundary_pixels,
                    "center_ratio": center_ratio,
                    "boundary_ratio": boundary_ratio,
                    "connected_components": int(cc_num),
                    "valid_time_count": valid_count,
                    "nan_ratio": nan_ratio,
                    "parcel_std": parcel_std,
                    "center_std": center_std,
                    "boundary_std": boundary_std,
                    "temporal_amplitude": temporal_amplitude,
                    "temporal_smoothness": temporal_smoothness,
                    "time_count": int(ndvi.shape[0]),
                    "adaptive_erosion_iters": int(adaptive_iters),
                })

                patch_sizes.append(parcel_size)
                patch_boundary_ratios.append(boundary_ratio)
                patch_temporal_smoothness.append(temporal_smoothness)

            patch_results.append({
                "year": str(year),
                "region": str(region),
                "experiment_id": f"{year}_{region}",
                "file": fname,
                "height": int(H),
                "width": int(W),
                "time_count": int(ndvi.shape[0]),
                "total_pixels": total_pixels,
                "parcel_pixels": parcel_pixels,
                "agriculture_ratio": agriculture_ratio,
                "patch_nan_ratio": patch_nan_ratio,
                "parcel_count": int(len(parcel_ids)),
                "mean_parcel_size": _nanmean_or_nan(patch_sizes),
                "mean_boundary_ratio": _nanmean_or_nan(patch_boundary_ratios),
                "mean_temporal_smoothness": _nanmean_or_nan(patch_temporal_smoothness),
            })

            ds.close()

        except Exception as e:
            print(f"Failed processing {fname}: {e}")
            continue

    patch_df = pd.DataFrame(patch_results)
    parcel_df = pd.DataFrame(parcel_results)

    save_dataframe_npy(patch_df, raw_patch_out)
    save_dataframe_npy(parcel_df, raw_parcel_out)

    print("Saved:")
    print(raw_patch_out)
    print(raw_parcel_out)
    print("patch_df shape:", patch_df.shape)
    print("parcel_df shape:", parcel_df.shape)

    return raw_patch_out, raw_parcel_out


if __name__ == "__main__":
    from config import YEARS, REGIONS, get_data_dir, get_experiment_dir, ensure_dir
    for y in YEARS:
        for r in REGIONS:
            run_statistics(y, r, get_data_dir(y, r), ensure_dir(get_experiment_dir(y, r)))
