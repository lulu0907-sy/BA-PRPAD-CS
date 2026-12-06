# -*- coding: utf-8 -*-
"""Stage 3: vectorized, chunked NPY pixel time-series extraction.

The numerical logic follows the recovered Stage 3.  The only intentional
change is I/O: each NetCDF patch is stored as one structured ``.npy`` chunk.
This removes CSV text formatting/parsing and avoids holding an entire region in
memory.

Outputs under ``03_pixel_timeseries`` (or a boundary-mode variant):
- ``chunks/<netcdf_stem>.npy``
- ``chunk_manifest.npy``
- ``pixel_timeseries_report.txt``
"""

from __future__ import annotations

import glob
import os
import shutil
import warnings
from pathlib import Path
from typing import List

import numpy as np
import pandas as pd
from netCDF4 import Dataset
from scipy.ndimage import binary_dilation, binary_erosion

from config import NDVI_MAX, NDVI_MIN
from npy_table_io import read_table, save_dataframe_npy
from utils import ensure_dir

warnings.filterwarnings("ignore", category=RuntimeWarning)

META_COLUMNS = [
    "year", "region", "experiment_id", "boundary_mode", "file",
    "parcel_id", "crop_label", "x", "y", "pixel_type",
]


def shift_mask(mask, shift_y=0, shift_x=0):
    shifted = np.roll(mask, shift=(shift_y, shift_x), axis=(0, 1))
    if shift_y > 0:
        shifted[:shift_y, :] = False
    elif shift_y < 0:
        shifted[shift_y:, :] = False
    if shift_x > 0:
        shifted[:, :shift_x] = False
    elif shift_x < 0:
        shifted[:, shift_x:] = False
    return shifted


def apply_boundary_mode(parcel_mask, mode="original"):
    if mode == "original":
        return parcel_mask.copy()
    if mode == "erode_1":
        return binary_erosion(parcel_mask, iterations=1)
    if mode == "erode_2":
        return binary_erosion(parcel_mask, iterations=2)
    if mode == "dilate_1":
        return binary_dilation(parcel_mask, iterations=1)
    if mode == "dilate_2":
        return binary_dilation(parcel_mask, iterations=2)
    if mode == "shift_x_1":
        return shift_mask(parcel_mask, shift_x=1)
    if mode == "shift_y_1":
        return shift_mask(parcel_mask, shift_y=1)
    if mode == "shift_x_2":
        return shift_mask(parcel_mask, shift_x=2)
    if mode == "shift_y_2":
        return shift_mask(parcel_mask, shift_y=2)
    raise ValueError(f"Unknown boundary mode: {mode}")


def _pixel_block(
    *,
    year: str,
    region: str,
    boundary_mode: str,
    file_name: str,
    parcel_id: int,
    crop_label: int,
    pixel_type: str,
    mask: np.ndarray,
    ndvi: np.ndarray,
    max_time_count: int,
) -> pd.DataFrame:
    ys, xs = np.where(mask)
    count = len(xs)
    if count == 0:
        return pd.DataFrame()

    # Shape: [pixels, time]. Advanced indexing is vectorized and much faster
    # than creating one Python dictionary per pixel.
    curves = ndvi[:, ys, xs].T.astype(np.float32, copy=False)
    data: dict[str, object] = {
        "year": np.full(count, str(year)),
        "region": np.full(count, str(region)),
        "experiment_id": np.full(count, f"{year}_{region}"),
        "boundary_mode": np.full(count, boundary_mode),
        "file": np.full(count, file_name),
        "parcel_id": np.full(count, parcel_id, dtype=np.int64),
        "crop_label": np.full(count, crop_label, dtype=np.int32),
        "x": xs.astype(np.int16, copy=False),
        "y": ys.astype(np.int16, copy=False),
        "pixel_type": np.full(count, pixel_type),
    }
    for time_index in range(max_time_count):
        if time_index < curves.shape[1]:
            data[f"t{time_index + 1}"] = curves[:, time_index]
        else:
            data[f"t{time_index + 1}"] = np.full(count, np.nan, dtype=np.float32)
    return pd.DataFrame(data)


def run_pixel_timeseries_streaming(
    year: str,
    region: str,
    data_dir: str,
    experiment_dir: str,
    boundary_mode: str = "original",
    batch_rows: int = 10_000,  # retained for runner compatibility; NPY is patch-chunked
) -> str:
    del batch_rows
    filtering_dir = Path(experiment_dir) / "02_filtering"
    if boundary_mode == "original":
        output_dir = Path(ensure_dir(str(Path(experiment_dir) / "03_pixel_timeseries")))
    else:
        output_dir = Path(
            ensure_dir(str(Path(experiment_dir) / f"03_pixel_timeseries_{boundary_mode}"))
        )

    filtered_parcel_table = filtering_dir / "filtered_parcel_metadata.npy"
    manifest_path = output_dir / "chunk_manifest.npy"
    report_path = output_dir / "pixel_timeseries_report.txt"
    chunks_dir = output_dir / "chunks"

    parcel_df = read_table(filtered_parcel_table)
    if parcel_df.empty:
        raise RuntimeError(f"filtered_parcel_metadata is empty for {year}_{region}")

    max_time_count = int(pd.to_numeric(parcel_df["time_count"], errors="coerce").max())
    if max_time_count <= 0:
        raise RuntimeError("Cannot determine max time_count from filtered parcel metadata")

    nc_files = sorted(glob.glob(os.path.join(data_dir, "*.nc")))
    nc_map = {os.path.basename(path): path for path in nc_files}

    if chunks_dir.exists():
        shutil.rmtree(chunks_dir)
    chunks_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 90)
    print(f"NPY Stage 3: {year}_{region}, boundary_mode={boundary_mode}")
    print("Filtered parcels:", len(parcel_df))
    print("NC files:", len(nc_files))
    print("Max time count:", max_time_count)
    print("Chunk directory:", chunks_dir)
    print("=" * 90)

    manifest_rows: List[dict[str, object]] = []
    missing_files: List[str] = []
    missing_parcels: List[dict[str, object]] = []
    failed_files: List[str] = []
    total_records = 0

    grouped = parcel_df.groupby("file", sort=True)
    for file_idx, (file_name_raw, group_df) in enumerate(grouped, start=1):
        file_name = str(file_name_raw)
        if not file_name.endswith(".nc"):
            file_name += ".nc"
        print(f"[{file_idx}/{grouped.ngroups}] {file_name} | parcels={len(group_df)}")

        if file_name not in nc_map:
            missing_files.append(file_name)
            continue

        try:
            with Dataset(nc_map[file_name], "r") as ds:
                parcels = np.asarray(ds.groups["parcels"].variables["parcels"][:])
                red = np.ma.filled(
                    ds.groups["B04"].variables["B04"][:], np.nan
                ).astype(np.float32)
                nir = np.ma.filled(
                    ds.groups["B08"].variables["B08"][:], np.nan
                ).astype(np.float32)

                if red.shape != nir.shape or red.ndim != 3 or parcels.shape != red.shape[1:]:
                    raise RuntimeError(
                        f"Shape mismatch: B04={red.shape}, B08={nir.shape}, parcels={parcels.shape}"
                    )

                with np.errstate(divide="ignore", invalid="ignore"):
                    ndvi = (nir - red) / (nir + red + 1e-6)
                ndvi = np.asarray(ndvi, dtype=np.float32)
                ndvi[(ndvi < NDVI_MIN) | (ndvi > NDVI_MAX)] = np.nan

                blocks: list[pd.DataFrame] = []
                written_parcels = 0
                for _, row in group_df.iterrows():
                    parcel_id = int(row["parcel_id"])
                    crop_label = (
                        int(row["crop_label"])
                        if pd.notna(row.get("crop_label"))
                        else -1
                    )
                    original_mask = parcels.astype(np.int32, copy=False) == parcel_id
                    if int(original_mask.sum()) == 0:
                        missing_parcels.append({"file": file_name, "parcel_id": parcel_id})
                        continue

                    parcel_mask = apply_boundary_mode(original_mask, mode=boundary_mode)
                    pixel_count = int(parcel_mask.sum())
                    if pixel_count == 0:
                        continue

                    adaptive_iters = max(1, int(np.sqrt(pixel_count) / 20))
                    center_mask = binary_erosion(parcel_mask, iterations=adaptive_iters)
                    boundary_mask = parcel_mask ^ center_mask

                    center_block = _pixel_block(
                        year=str(year), region=str(region), boundary_mode=boundary_mode,
                        file_name=file_name, parcel_id=parcel_id, crop_label=crop_label,
                        pixel_type="center", mask=center_mask, ndvi=ndvi,
                        max_time_count=max_time_count,
                    )
                    boundary_block = _pixel_block(
                        year=str(year), region=str(region), boundary_mode=boundary_mode,
                        file_name=file_name, parcel_id=parcel_id, crop_label=crop_label,
                        pixel_type="boundary", mask=boundary_mask, ndvi=ndvi,
                        max_time_count=max_time_count,
                    )
                    if not center_block.empty:
                        blocks.append(center_block)
                    if not boundary_block.empty:
                        blocks.append(boundary_block)
                    written_parcels += 1

                if not blocks:
                    continue
                chunk_df = pd.concat(blocks, ignore_index=True)
                chunk_name = f"{Path(file_name).stem}.npy"
                chunk_path = chunks_dir / chunk_name
                save_dataframe_npy(chunk_df, chunk_path)
                row_count = len(chunk_df)
                total_records += row_count
                manifest_rows.append(
                    {
                        "year": str(year),
                        "region": str(region),
                        "boundary_mode": boundary_mode,
                        "source_file": file_name,
                        "chunk_file": str(Path("chunks") / chunk_name),
                        "row_count": int(row_count),
                        "parcel_count": int(written_parcels),
                        "time_count": int(ndvi.shape[0]),
                        "max_time_count": int(max_time_count),
                    }
                )
        except Exception as exc:
            print(f"Failed file {file_name}: {exc}")
            failed_files.append(file_name)

    manifest_df = pd.DataFrame(manifest_rows)
    save_dataframe_npy(manifest_df, manifest_path)

    report_path.write_text(
        "\n".join(
            [
                f"year={year}",
                f"region={region}",
                f"boundary_mode={boundary_mode}",
                f"records={total_records}",
                f"chunk_count={len(manifest_df)}",
                f"max_time_count={max_time_count}",
                f"missing_files={missing_files}",
                f"missing_parcels_count={len(missing_parcels)}",
                f"failed_files={failed_files}",
            ]
        ),
        encoding="utf-8",
    )

    print("Saved manifest:", manifest_path)
    print("Records:", total_records)
    print("Chunks:", len(manifest_df))
    print("Failed files:", len(failed_files))
    return str(manifest_path)


# Backward-compatible function name used by some scripts.
run_pixel_timeseries = run_pixel_timeseries_streaming


if __name__ == "__main__":
    from config import REGIONS, YEARS, get_data_dir, get_experiment_dir

    for y in YEARS:
        for r in REGIONS:
            run_pixel_timeseries_streaming(
                str(y), str(r), get_data_dir(str(y), str(r)), get_experiment_dir(str(y), str(r))
            )
