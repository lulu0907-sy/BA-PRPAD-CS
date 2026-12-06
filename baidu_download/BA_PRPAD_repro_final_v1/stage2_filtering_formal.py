# -*- coding: utf-8 -*-
"""Formal Stage 2 filtering for the archived BA-PRPAD experiment.

This module intentionally does not overwrite the recovered stage2_filtering.py.
It applies the frozen paper-facing criteria:
- patch agriculture ratio >= 0.20
- parcel size >= 150 pixels
- center/core pixels >= 30
- valid time count >= 20
- NDVI temporal std >= 0.005 (default column: parcel_std)
- crop purity >= 0.80
- connected_components == 1
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Dict, Tuple

import pandas as pd

from utils import ensure_dir
from npy_table_io import read_table, save_dataframe_npy, table_exists

FORMAL_FILTER_CONFIG: Dict[str, object] = {
    "min_agriculture_ratio": 0.20,
    "min_parcel_size": 150,
    "min_center_pixels": 30,
    "min_valid_time_count": 20,
    "min_ndvi_std": 0.005,
    "ndvi_std_column": os.environ.get("BA_PRPAD_NDVI_STD_COLUMN", "parcel_std"),
    "min_crop_purity": 0.80,
    "connected_components": 1,
}


def _require_columns(df: pd.DataFrame, columns, table_name: str) -> None:
    missing = [c for c in columns if c not in df.columns]
    if missing:
        raise KeyError(f"{table_name} is missing required columns: {missing}")


def run_formal_filtering(
    year: str,
    region: str,
    experiment_dir: str,
    filter_config: Dict[str, object] | None = None,
) -> Tuple[str, str]:
    cfg = dict(FORMAL_FILTER_CONFIG if filter_config is None else filter_config)

    stat_dir = Path(experiment_dir) / "01_statistics"
    output_dir = Path(ensure_dir(str(Path(experiment_dir) / "02_filtering")))

    patch_table = stat_dir / "raw_patch_metadata.npy"
    parcel_table = stat_dir / "raw_parcel_metadata.npy"
    if not table_exists(patch_table) or not table_exists(parcel_table):
        raise FileNotFoundError(
            "Stage 1 outputs are missing. Expected:\n"
            f"  {patch_table}\n  {parcel_table}"
        )

    patch_df = read_table(patch_table)
    parcel_df = read_table(parcel_table)

    ndvi_std_col = str(cfg["ndvi_std_column"])
    _require_columns(patch_df, ["file", "agriculture_ratio"], "raw_patch_metadata.npy")
    _require_columns(
        parcel_df,
        [
            "file", "parcel_id", "parcel_size", "center_pixels",
            "valid_time_count", ndvi_std_col, "crop_purity",
            "connected_components",
        ],
        "raw_parcel_metadata.npy",
    )

    print("=" * 80)
    print(f"Formal Stage 2 Filtering: {year}_{region}")
    print("NDVI std column:", ndvi_std_col)
    print("Config:", cfg)
    print("Raw patches:", len(patch_df))
    print("Raw parcels:", len(parcel_df))
    print("=" * 80)

    patch_condition = (
        pd.to_numeric(patch_df["agriculture_ratio"], errors="coerce")
        >= float(cfg["min_agriculture_ratio"])
    ).fillna(False)
    filtered_patch_df = patch_df.loc[patch_condition].copy()

    valid_files = set(filtered_patch_df["file"].astype(str))
    candidate_df = parcel_df[parcel_df["file"].astype(str).isin(valid_files)].copy()
    if candidate_df.empty:
        raise RuntimeError(f"No parcels remain after patch filtering for {year}_{region}")

    conditions = {
        "parcel_size_ge_150": (
            pd.to_numeric(candidate_df["parcel_size"], errors="coerce")
            >= int(cfg["min_parcel_size"])
        ),
        "center_pixels_ge_30": (
            pd.to_numeric(candidate_df["center_pixels"], errors="coerce")
            >= int(cfg["min_center_pixels"])
        ),
        "valid_time_count_ge_20": (
            pd.to_numeric(candidate_df["valid_time_count"], errors="coerce")
            >= int(cfg["min_valid_time_count"])
        ),
        f"{ndvi_std_col}_ge_0p005": (
            pd.to_numeric(candidate_df[ndvi_std_col], errors="coerce")
            >= float(cfg["min_ndvi_std"])
        ),
        "crop_purity_ge_0p80": (
            pd.to_numeric(candidate_df["crop_purity"], errors="coerce")
            >= float(cfg["min_crop_purity"])
        ),
        "connected_components_eq_1": (
            pd.to_numeric(candidate_df["connected_components"], errors="coerce")
            == int(cfg["connected_components"])
        ),
    }

    final_condition = pd.Series(True, index=candidate_df.index, dtype=bool)
    summary_rows = [
        {
            "year": str(year),
            "region": str(region),
            "level": "patch",
            "condition": "agriculture_ratio_ge_0p20",
            "kept_individual": int(patch_condition.sum()),
            "kept_cumulative": int(patch_condition.sum()),
            "total": int(len(patch_df)),
            "kept_ratio_individual": float(patch_condition.mean()),
            "kept_ratio_cumulative": float(patch_condition.mean()),
        }
    ]

    total_candidates = len(candidate_df)
    for name, cond in conditions.items():
        cond = cond.fillna(False)
        final_condition &= cond
        summary_rows.append(
            {
                "year": str(year),
                "region": str(region),
                "level": "parcel",
                "condition": name,
                "kept_individual": int(cond.sum()),
                "kept_cumulative": int(final_condition.sum()),
                "total": int(total_candidates),
                "kept_ratio_individual": float(cond.mean()),
                "kept_ratio_cumulative": float(final_condition.mean()),
            }
        )

    filtered_parcel_df = candidate_df.loc[final_condition].copy()

    filtered_patch_out = output_dir / "filtered_patch_metadata.npy"
    filtered_parcel_out = output_dir / "filtered_parcel_metadata.npy"
    summary_out = output_dir / "filter_summary.npy"
    manifest_out = output_dir / "filter_manifest.json"

    save_dataframe_npy(filtered_patch_df, filtered_patch_out)
    save_dataframe_npy(filtered_parcel_df, filtered_parcel_out)
    save_dataframe_npy(pd.DataFrame(summary_rows), summary_out)

    manifest = {
        "year": str(year),
        "region": str(region),
        "filter_config": cfg,
        "raw_patch_count": int(len(patch_df)),
        "filtered_patch_count": int(len(filtered_patch_df)),
        "parcel_count_after_patch_filter": int(len(candidate_df)),
        "filtered_parcel_count": int(len(filtered_parcel_df)),
        "ndvi_std_column": ndvi_std_col,
        "important_note": (
            "The recovered Stage 1 field named connected_components is computed "
            "from the eroded center mask. It is retained here for numerical "
            "reproduction; it is not silently redefined."
        ),
    }
    manifest_out.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")

    print("Filtered patches:", len(filtered_patch_df))
    print("Filtered parcels:", len(filtered_parcel_df))
    print("Saved:", filtered_patch_out)
    print("Saved:", filtered_parcel_out)
    print("Saved:", summary_out)
    print("Saved:", manifest_out)

    return str(filtered_patch_out), str(filtered_parcel_out)
