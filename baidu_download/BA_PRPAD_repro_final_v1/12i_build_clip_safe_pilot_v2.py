# -*- coding: utf-8 -*-
"""Build the 120-case clip-safe semi-synthetic pilot v2.

This script creates a NEW benchmark directory and does not overwrite the
original pilot:

    output_npy_v1/12_semisynthetic_pilot_clip_safe_v2/

Design
------
- Keep 119 original pilot parcels except the single infeasible parcel found
  by 12g.
- Replace that parcel with the deterministic rank-1 candidate found by 12h.
- Freeze the 83 retained injection windows to the recommendations produced
  by 12g.
- Freeze the replacement window to the accepted window produced by 12h.
- Keep all 36 clean controls unchanged.
- Enforce:
      case-level floor clipping ratio <= 5%
      maximum per-event-time clipping ratio <= 10%
- Reuse the audited production-range generator implementation by importing
  the local 12e_generate_pilot_cases.py and replacing only:
      input/output paths,
      desired-stage assignment,
      event-window selection.

The local 12e source must have SHA256:
    df55896e118ba86b687de5fa1d6c724a422a80d452194f1b7876679cb4cf9bad

This script also builds a clean-case NPZ and a leave-one-out crop-core
reference NPZ for the replacement parcel.

Run from project root:
    python .\12i_build_clip_safe_pilot_v2.py
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
import warnings
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from config import NDVI_MAX, NDVI_MIN
from npy_table_io import read_table, save_dataframe_npy


FORCE = False

SOURCE_GENERATOR_SHA256 = (
    "df55896e118ba86b687de5fa1d6c724a"
    "422a80d452194f1b7876679cb4cf9bad"
)

MAD_SCALE = 1.4826
CURVE_ATOL = 1e-6
CURVE_RTOL = 1e-5

MAX_CASE_CLIP_RATIO = 0.05
MAX_TIME_CLIP_RATIO = 0.10

WINDOW_TIERS = {
    "strict": (1, 1.0, 0.80),
    "relaxed_1p5": (2, 1.5, 0.80),
    "relaxed_2p0": (3, 2.0, 0.70),
}

BENCHMARK_VERSION = "pilot_clip_safe_v2"


def resolve_project_root() -> Path:
    here = Path(__file__).resolve()
    for candidate in (here.parent, here.parents[1]):
        if (
            (candidate / "output_npy_v1").exists()
            and (candidate / "npy_table_io.py").exists()
        ):
            return candidate
    raise FileNotFoundError(
        "Could not locate project root. Store this script in the project "
        "root or its semisynthetic subdirectory."
    )


PROJECT_ROOT = resolve_project_root()
OUTPUT_ROOT = PROJECT_ROOT / "output_npy_v1"

SOURCE_GENERATOR_PATH = (
    PROJECT_ROOT / "12e_generate_pilot_cases.py"
)

V1_DIR = OUTPUT_ROOT / "12_semisynthetic_pilot_v1"
V1_MANIFEST_PATH = V1_DIR / "pilot_parcel_manifest.npy"
V1_CLEAN_INDEX_PATH = V1_DIR / "clean_case_index.npy"
V1_REFERENCE_INDEX_PATH = V1_DIR / "clean_reference_index.npy"

FEASIBILITY_PATH = (
    V1_DIR
    / "clip_feasibility_v1"
    / "pilot_clip_feasibility_by_case.npy"
)

SELECTED_REPLACEMENT_PATH = (
    V1_DIR
    / "clip_safe_replacement_search_v1"
    / "selected_replacement.npy"
)

V2_DIR = OUTPUT_ROOT / "12_semisynthetic_pilot_clip_safe_v2"
SUPPORT_DIR = V2_DIR / "replacement_support"

V2_MANIFEST_NPY = V2_DIR / "pilot_clip_safe_v2_manifest.npy"
V2_MANIFEST_CSV = V2_DIR / "pilot_clip_safe_v2_manifest.csv"

V2_PLAN_NPY = V2_DIR / "pilot_clip_safe_v2_window_plan.npy"
V2_PLAN_CSV = V2_DIR / "pilot_clip_safe_v2_window_plan.csv"

V2_CLEAN_INDEX_NPY = V2_DIR / "clean_case_index.npy"
V2_CLEAN_INDEX_CSV = V2_DIR / "clean_case_index.csv"

V2_REFERENCE_INDEX_NPY = V2_DIR / "clean_reference_index.npy"
V2_REFERENCE_INDEX_CSV = V2_DIR / "clean_reference_index.csv"

CLIP_AUDIT_NPY = V2_DIR / "pilot_clip_safe_v2_clip_audit.npy"
CLIP_AUDIT_CSV = V2_DIR / "pilot_clip_safe_v2_clip_audit.csv"

BUILD_AUDIT_JSON = V2_DIR / "pilot_clip_safe_v2_build_audit.json"


def sha256_file(
    path: Path,
    chunk_size: int = 1024 * 1024,
) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            block = handle.read(chunk_size)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


def safe_token(text: str, length: int = 24) -> str:
    return hashlib.sha256(
        text.encode("utf-8")
    ).hexdigest()[:length]


def require_columns(
    frame: pd.DataFrame,
    required: set[str],
    label: str,
) -> None:
    missing = sorted(required - set(frame.columns))
    if missing:
        raise KeyError(f"{label} missing columns: {missing}")


def get_time_columns(
    frame: pd.DataFrame,
) -> list[str]:
    columns = [
        str(column)
        for column in frame.columns
        if str(column).startswith("t")
        and str(column)[1:].isdigit()
    ]
    return sorted(
        columns,
        key=lambda value: int(value[1:]),
    )


def nanmedian_axis0(
    values: np.ndarray,
) -> np.ndarray:
    with warnings.catch_warnings():
        warnings.simplefilter(
            "ignore",
            RuntimeWarning,
        )
        return np.nanmedian(values, axis=0)


def stage_of_window(
    start: int,
    duration: int,
    time_count: int,
) -> str:
    midpoint = start + (duration - 1) / 2.0
    relative = (midpoint + 0.5) / float(time_count)

    if relative < 1.0 / 3.0:
        return "early"
    if relative < 2.0 / 3.0:
        return "middle"
    return "late"


def save_clean_replacement(
    *,
    selected: pd.Series,
    new_case_uid: str,
) -> tuple[Path, dict[str, Any], dict[str, Any]]:
    source_path = Path(
        str(selected["source_stage3_path"])
    )
    if not source_path.exists():
        raise FileNotFoundError(source_path)

    year = str(selected["year"])
    region = str(selected["region"])
    file_name = str(selected["file"])
    parcel_id = int(selected["parcel_id"])
    crop_label = int(selected["crop_label"])
    parcel_uid = str(selected["parcel_uid"])
    time_count = int(selected["time_count"])

    chunk = read_table(source_path)

    require_columns(
        chunk,
        {
            "year",
            "region",
            "file",
            "parcel_id",
            "crop_label",
            "x",
            "y",
            "pixel_type",
        },
        "replacement Stage-3 chunk",
    )

    all_time_cols = get_time_columns(chunk)
    if time_count > len(all_time_cols):
        raise AssertionError(
            "Replacement time_count exceeds Stage-3 columns."
        )
    time_cols = all_time_cols[:time_count]

    parcel = chunk[
        chunk["year"].astype(str).eq(year)
        & chunk["region"].astype(str).eq(region)
        & chunk["file"].astype(str).eq(file_name)
        & pd.to_numeric(
            chunk["parcel_id"],
            errors="coerce",
        ).eq(parcel_id)
    ].copy()

    if parcel.empty:
        raise KeyError(
            f"Replacement parcel missing from Stage-3: {parcel_uid}"
        )

    crop_values = (
        pd.to_numeric(
            parcel["crop_label"],
            errors="coerce",
        )
        .dropna()
        .astype(int)
        .unique()
    )
    if len(crop_values) != 1:
        raise AssertionError(
            f"{parcel_uid}: crop values={crop_values}"
        )
    if int(crop_values[0]) != crop_label:
        raise AssertionError(
            f"{parcel_uid}: crop-label mismatch."
        )

    pixel_type = (
        parcel["pixel_type"]
        .astype(str)
        .str.strip()
        .str.lower()
    )
    center_mask = pixel_type.eq(
        "center"
    ).to_numpy()
    boundary_mask = pixel_type.eq(
        "boundary"
    ).to_numpy()

    if np.any(center_mask & boundary_mask):
        raise AssertionError(
            f"{parcel_uid}: center/boundary overlap."
        )
    if not np.all(center_mask | boundary_mask):
        raise AssertionError(
            f"{parcel_uid}: unknown pixel types."
        )

    ndvi = parcel[time_cols].to_numpy(
        dtype=np.float64,
        copy=True,
    )
    valid_mask = np.isfinite(ndvi)

    finite = ndvi[valid_mask]
    if finite.size == 0:
        raise AssertionError(
            f"{parcel_uid}: no finite clean NDVI."
        )
    if finite.min() < NDVI_MIN - 1e-7:
        raise AssertionError(
            f"{parcel_uid}: clean NDVI below {NDVI_MIN}."
        )
    if finite.max() > NDVI_MAX + 1e-7:
        raise AssertionError(
            f"{parcel_uid}: clean NDVI above {NDVI_MAX}."
        )

    expected_pixel_count = int(
        selected["pixel_count"]
    )
    expected_center_count = int(
        selected["center_count"]
    )
    expected_boundary_count = int(
        selected["boundary_count"]
    )

    if len(parcel) != expected_pixel_count:
        raise AssertionError(
            f"{parcel_uid}: pixel count mismatch."
        )
    if int(center_mask.sum()) != expected_center_count:
        raise AssertionError(
            f"{parcel_uid}: center count mismatch."
        )
    if int(
        boundary_mask.sum()
    ) != expected_boundary_count:
        raise AssertionError(
            f"{parcel_uid}: boundary count mismatch."
        )

    SUPPORT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    output_name = (
        f"clean_replacement_"
        f"{safe_token(new_case_uid)}.npz"
    )
    output_path = SUPPORT_DIR / output_name

    np.savez_compressed(
        output_path,
        ndvi_clean=ndvi.astype(
            np.float32,
            copy=False,
        ),
        valid_mask=valid_mask.astype(
            np.bool_,
            copy=False,
        ),
        x=parcel["x"].to_numpy(),
        y=parcel["y"].to_numpy(),
        center_mask=center_mask.astype(
            np.bool_,
            copy=False,
        ),
        boundary_mask=boundary_mask.astype(
            np.bool_,
            copy=False,
        ),
        time_columns=np.asarray(
            time_cols,
            dtype="U16",
        ),
        year=np.asarray(year, dtype="U8"),
        region=np.asarray(region, dtype="U8"),
        source_file=np.asarray(
            file_name,
            dtype="U128",
        ),
        parcel_id=np.asarray(
            parcel_id,
            dtype=np.int64,
        ),
        crop_label=np.asarray(
            crop_label,
            dtype=np.int64,
        ),
        parcel_uid=np.asarray(
            parcel_uid,
            dtype="U256",
        ),
        case_uid=np.asarray(
            new_case_uid,
            dtype="U384",
        ),
        pilot_case_type=np.asarray(
            "core_level_shift",
            dtype="U64",
        ),
        time_count=np.asarray(
            time_count,
            dtype=np.int32,
        ),
    )

    clean_hash = sha256_file(output_path)

    center_valid_time_count = int(
        valid_mask[center_mask, :]
        .any(axis=0)
        .sum()
    )

    clean_index_row = {
        "year": year,
        "region": region,
        "experiment_id": f"{year}_{region}",
        "file": file_name,
        "parcel_id": parcel_id,
        "crop_label": crop_label,
        "parcel_uid": parcel_uid,
        "case_uid": new_case_uid,
        "pilot_case_type": "core_level_shift",
        "clean_case_file": output_name,
        "clean_case_relpath": str(
            output_path.relative_to(
                PROJECT_ROOT
            )
        ),
        "clean_case_path": str(
            output_path.resolve()
        ),
        "clean_case_sha256": clean_hash,
        "source_stage3_path": str(
            source_path.resolve()
        ),
        "source_stage3_size_bytes": int(
            source_path.stat().st_size
        ),
        "source_stage3_mtime_ns": int(
            source_path.stat().st_mtime_ns
        ),
        "pixel_count": int(len(parcel)),
        "center_count": int(
            center_mask.sum()
        ),
        "boundary_count": int(
            boundary_mask.sum()
        ),
        "time_count": time_count,
        "center_valid_time_count": (
            center_valid_time_count
        ),
        "finite_observation_count": int(
            valid_mask.sum()
        ),
        "center_finite_observation_count": int(
            valid_mask[center_mask, :].sum()
        ),
        "boundary_finite_observation_count": int(
            valid_mask[
                boundary_mask,
                :
            ].sum()
        ),
        "ndvi_min": float(finite.min()),
        "ndvi_max": float(finite.max()),
        "x_min": int(
            pd.to_numeric(
                parcel["x"],
                errors="raise",
            ).min()
        ),
        "x_max": int(
            pd.to_numeric(
                parcel["x"],
                errors="raise",
            ).max()
        ),
        "y_min": int(
            pd.to_numeric(
                parcel["y"],
                errors="raise",
            ).min()
        ),
        "y_max": int(
            pd.to_numeric(
                parcel["y"],
                errors="raise",
            ).max()
        ),
    }

    arrays = {
        "ndvi": ndvi,
        "valid_mask": valid_mask,
        "center_mask": center_mask,
        "boundary_mask": boundary_mask,
        "time_columns": time_cols,
    }

    return output_path, clean_index_row, arrays


def save_reference_replacement(
    *,
    selected: pd.Series,
    new_case_uid: str,
    clean_path: Path,
    clean_hash: str,
    arrays: dict[str, Any],
) -> tuple[Path, dict[str, Any]]:
    center_path = Path(
        str(
            selected[
                "source_stage4_center_path"
            ]
        )
    )
    if not center_path.exists():
        raise FileNotFoundError(center_path)

    year = str(selected["year"])
    region = str(selected["region"])
    file_name = str(selected["file"])
    parcel_id = int(selected["parcel_id"])
    crop_label = int(selected["crop_label"])
    parcel_uid = str(selected["parcel_uid"])

    center = read_table(center_path)

    require_columns(
        center,
        {
            "year",
            "region",
            "file",
            "parcel_id",
            "crop_label",
        },
        "replacement Stage-4 center",
    )

    time_cols = list(arrays["time_columns"])

    missing_times = [
        column
        for column in time_cols
        if column not in center.columns
    ]
    if missing_times:
        raise KeyError(
            f"Stage-4 missing time columns: "
            f"{missing_times}"
        )

    target_rows = center[
        center["year"].astype(str).eq(year)
        & center["region"].astype(str).eq(region)
        & center["file"].astype(str).eq(file_name)
        & pd.to_numeric(
            center["parcel_id"],
            errors="coerce",
        ).eq(parcel_id)
    ]
    if len(target_rows) != 1:
        raise AssertionError(
            f"{parcel_uid}: Stage-4 target rows="
            f"{len(target_rows)}"
        )

    ndvi = np.asarray(
        arrays["ndvi"],
        dtype=np.float64,
    )
    valid_mask = np.asarray(
        arrays["valid_mask"],
        dtype=bool,
    )
    center_mask = np.asarray(
        arrays["center_mask"],
        dtype=bool,
    )

    clean_curve = nanmedian_axis0(
        ndvi[center_mask, :]
    )
    stage4_curve = target_rows.iloc[0][
        time_cols
    ].to_numpy(
        dtype=np.float64,
        copy=True,
    )

    curve_match = np.allclose(
        clean_curve,
        stage4_curve,
        rtol=CURVE_RTOL,
        atol=CURVE_ATOL,
        equal_nan=True,
    )
    if not curve_match:
        diff = np.abs(
            clean_curve - stage4_curve
        )
        raise AssertionError(
            f"{parcel_uid}: Stage-3/Stage-4 "
            f"curve mismatch, max="
            f"{np.nanmax(diff)}"
        )

    crop_numeric = pd.to_numeric(
        center["crop_label"],
        errors="coerce",
    )
    crop_group = center[
        crop_numeric.eq(crop_label)
    ].copy()

    references = crop_group[
        ~(
            crop_group["file"]
            .astype(str)
            .eq(file_name)
            & pd.to_numeric(
                crop_group["parcel_id"],
                errors="coerce",
            ).eq(parcel_id)
        )
    ]

    reference_total = int(
        len(references)
    )
    expected_total = int(
        selected[
            "reference_parcel_count"
        ]
    )

    if reference_total != expected_total:
        raise AssertionError(
            f"{parcel_uid}: reference count "
            f"{reference_total} != "
            f"{expected_total}"
        )

    ref_values = references[
        time_cols
    ].to_numpy(
        dtype=np.float64,
        copy=True,
    )
    ref_valid_count = np.isfinite(
        ref_values
    ).sum(axis=0).astype(np.int32)
    ref_median = nanmedian_axis0(
        ref_values
    )
    ref_mad = nanmedian_axis0(
        np.abs(
            ref_values
            - ref_median[None, :]
        )
    )
    ref_sigma = MAD_SCALE * ref_mad

    if not np.isfinite(
        ref_median
    ).all():
        raise AssertionError(
            f"{parcel_uid}: invalid ref median."
        )
    if not np.isfinite(
        ref_sigma
    ).all():
        raise AssertionError(
            f"{parcel_uid}: invalid ref sigma."
        )

    target_valid_count = np.isfinite(
        ndvi[center_mask, :]
    ).sum(axis=0).astype(np.int32)

    output_name = (
        f"reference_replacement_"
        f"{safe_token(new_case_uid)}.npz"
    )
    output_path = SUPPORT_DIR / output_name

    np.savez_compressed(
        output_path,
        time_columns=np.asarray(
            time_cols,
            dtype="U16",
        ),
        target_clean_center_curve=(
            clean_curve.astype(
                np.float32,
                copy=False,
            )
        ),
        target_stage4_center_curve=(
            stage4_curve.astype(
                np.float32,
                copy=False,
            )
        ),
        target_center_valid_count=(
            target_valid_count.astype(
                np.int32,
                copy=False,
            )
        ),
        reference_median=ref_median.astype(
            np.float32,
            copy=False,
        ),
        reference_mad=ref_mad.astype(
            np.float32,
            copy=False,
        ),
        reference_sigma_raw=(
            ref_sigma.astype(
                np.float32,
                copy=False,
            )
        ),
        reference_valid_count=(
            ref_valid_count.astype(
                np.int32,
                copy=False,
            )
        ),
        reference_total_count=np.asarray(
            reference_total,
            dtype=np.int32,
        ),
        expected_reference_total_count=(
            np.asarray(
                expected_total,
                dtype=np.int32,
            )
        ),
        mad_scale=np.asarray(
            MAD_SCALE,
            dtype=np.float64,
        ),
        year=np.asarray(year, dtype="U8"),
        region=np.asarray(
            region,
            dtype="U8",
        ),
        source_file=np.asarray(
            file_name,
            dtype="U128",
        ),
        parcel_id=np.asarray(
            parcel_id,
            dtype=np.int64,
        ),
        crop_label=np.asarray(
            crop_label,
            dtype=np.int64,
        ),
        parcel_uid=np.asarray(
            parcel_uid,
            dtype="U256",
        ),
        case_uid=np.asarray(
            new_case_uid,
            dtype="U384",
        ),
        reference_mode=np.asarray(
            "leave_one_out_crop_core",
            dtype="U64",
        ),
    )

    reference_hash = sha256_file(
        output_path
    )
    stage4_hash = sha256_file(
        center_path
    )

    diff = np.abs(
        clean_curve - stage4_curve
    )
    finite_diff = diff[
        np.isfinite(diff)
    ]
    max_diff = (
        float(finite_diff.max())
        if finite_diff.size
        else 0.0
    )
    mean_diff = (
        float(finite_diff.mean())
        if finite_diff.size
        else 0.0
    )

    positive_sigma = ref_sigma[
        ref_sigma > 0
    ]
    zero_sigma = int(
        np.sum(ref_sigma <= 0)
    )

    reference_index_row = {
        "year": year,
        "region": region,
        "experiment_id": f"{year}_{region}",
        "file": file_name,
        "parcel_id": parcel_id,
        "crop_label": crop_label,
        "parcel_uid": parcel_uid,
        "case_uid": new_case_uid,
        "pilot_case_type": "core_level_shift",
        "time_count": len(time_cols),
        "clean_case_path": str(
            clean_path.resolve()
        ),
        "clean_case_sha256": clean_hash,
        "reference_file": output_name,
        "reference_relpath": str(
            output_path.relative_to(
                PROJECT_ROOT
            )
        ),
        "reference_path": str(
            output_path.resolve()
        ),
        "reference_sha256": (
            reference_hash
        ),
        "source_stage4_center_path": str(
            center_path.resolve()
        ),
        "source_stage4_center_sha256": (
            stage4_hash
        ),
        "reference_mode": (
            "leave_one_out_crop_core"
        ),
        "reference_total_count": (
            reference_total
        ),
        "expected_reference_total_count": (
            expected_total
        ),
        "reference_count_match": True,
        "minimum_reference_valid_count": int(
            ref_valid_count.min()
        ),
        "maximum_reference_valid_count": int(
            ref_valid_count.max()
        ),
        "zero_sigma_time_count": (
            zero_sigma
        ),
        "minimum_positive_sigma": (
            float(positive_sigma.min())
            if positive_sigma.size
            else np.nan
        ),
        "median_sigma": float(
            np.median(ref_sigma)
        ),
        "maximum_sigma": float(
            ref_sigma.max()
        ),
        "target_curve_max_abs_diff": (
            max_diff
        ),
        "target_curve_mean_abs_diff": (
            mean_diff
        ),
        "target_curve_match": True,
    }

    return output_path, reference_index_row


def import_source_generator():
    if not SOURCE_GENERATOR_PATH.exists():
        raise FileNotFoundError(
            SOURCE_GENERATOR_PATH
        )

    actual_hash = sha256_file(
        SOURCE_GENERATOR_PATH
    )
    if actual_hash != SOURCE_GENERATOR_SHA256:
        raise AssertionError(
            "The local 12e generator is not the audited "
            "PRODUCTION_RANGE_v3 source.\n"
            f"Expected: {SOURCE_GENERATOR_SHA256}\n"
            f"Actual  : {actual_hash}"
        )

    spec = importlib.util.spec_from_file_location(
        "clip_safe_source_generator_v3",
        SOURCE_GENERATOR_PATH,
    )
    if spec is None or spec.loader is None:
        raise ImportError(
            f"Cannot import {SOURCE_GENERATOR_PATH}"
        )

    module = importlib.util.module_from_spec(
        spec
    )
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def main() -> None:
    print("=" * 120)
    print("BUILD CLIP-SAFE SEMI-SYNTHETIC PILOT V2")
    print("=" * 120)
    print(f"Project root       : {PROJECT_ROOT}")
    print(f"Source generator   : {SOURCE_GENERATOR_PATH}")
    print(f"V1 pilot           : {V1_DIR}")
    print(f"12g feasibility    : {FEASIBILITY_PATH}")
    print(f"12h replacement    : {SELECTED_REPLACEMENT_PATH}")
    print(f"V2 output          : {V2_DIR}")
    print(
        f"Clip criterion     : case <= "
        f"{MAX_CASE_CLIP_RATIO:.0%}, "
        f"each event time <= "
        f"{MAX_TIME_CLIP_RATIO:.0%}"
    )
    print(f"Force              : {FORCE}")
    print("=" * 120)

    for path in (
        SOURCE_GENERATOR_PATH,
        V1_MANIFEST_PATH,
        V1_CLEAN_INDEX_PATH,
        V1_REFERENCE_INDEX_PATH,
        FEASIBILITY_PATH,
        SELECTED_REPLACEMENT_PATH,
    ):
        if not path.exists():
            raise FileNotFoundError(path)

    if V2_DIR.exists() and any(
        V2_DIR.iterdir()
    ) and not FORCE:
        raise FileExistsError(
            "The clip-safe v2 directory already contains "
            f"files:\n{V2_DIR}\n"
            "Rename or remove only this v2 directory before "
            "rerunning."
        )

    source_generator = import_source_generator()

    pilot = read_table(V1_MANIFEST_PATH)
    clean_index = read_table(
        V1_CLEAN_INDEX_PATH
    )
    reference_index = read_table(
        V1_REFERENCE_INDEX_PATH
    )
    feasibility = read_table(
        FEASIBILITY_PATH
    )
    selected_frame = read_table(
        SELECTED_REPLACEMENT_PATH
    )

    require_columns(
        pilot,
        {
            "year",
            "region",
            "file",
            "parcel_id",
            "crop_label",
            "parcel_uid",
            "case_uid",
            "pilot_case_type",
            "injection_seed",
            "severity_sigma",
            "duration_valid_times",
            "spatial_coverage",
            "time_count",
        },
        "V1 pilot manifest",
    )

    require_columns(
        clean_index,
        {
            "parcel_uid",
            "case_uid",
            "clean_case_path",
            "clean_case_sha256",
            "pixel_count",
            "center_count",
            "boundary_count",
            "time_count",
        },
        "V1 clean index",
    )

    require_columns(
        reference_index,
        {
            "parcel_uid",
            "case_uid",
            "reference_path",
            "reference_sha256",
            "reference_total_count",
            "minimum_reference_valid_count",
            "reference_count_match",
            "target_curve_match",
            "time_count",
        },
        "V1 reference index",
    )

    require_columns(
        feasibility,
        {
            "year",
            "region",
            "parcel_uid",
            "case_uid",
            "pilot_case_type",
            "desired_event_stage",
            "recommendation",
            "replacement_required",
            "recommended_case_clip_ratio",
            "recommended_max_time_clip_ratio",
            "recommended_window_tier",
            "recommended_event_start_index",
            "recommended_event_end_index",
            "recommended_actual_event_stage",
            "recommended_desired_stage_match",
            "candidate_window_count",
            "desired_stage_candidate_count",
        },
        "12g feasibility",
    )

    require_columns(
        selected_frame,
        {
            "failed_parcel_uid",
            "year",
            "region",
            "file",
            "parcel_id",
            "crop_label",
            "parcel_uid",
            "new_case_uid",
            "source_stage3_path",
            "source_stage4_center_path",
            "pixel_count",
            "center_count",
            "boundary_count",
            "valid_time_count",
            "time_count",
            "reference_parcel_count",
            "boundary_ratio",
            "boundary_ratio_quartile",
            "size_quartile",
            "best_accepted_case_clip_ratio",
            "best_accepted_max_time_clip_ratio",
            "best_accepted_window_tier",
            "best_accepted_window_tier_index",
            "best_accepted_event_start_index",
            "best_accepted_event_end_index",
            "best_accepted_event_start_time_column",
            "best_accepted_event_end_time_column",
            "best_accepted_window_actual_max_abs_z",
            "candidate_middle_window_count",
            "new_injection_seed",
            "new_severity_sigma",
            "new_duration_valid_times",
            "new_spatial_coverage",
            "new_case_version",
        },
        "12h selected replacement",
    )

    if len(pilot) != 120:
        raise AssertionError(
            f"V1 pilot rows={len(pilot)}"
        )
    if len(feasibility) != 84:
        raise AssertionError(
            f"12g feasibility rows="
            f"{len(feasibility)}"
        )
    if len(selected_frame) != 1:
        raise AssertionError(
            f"Selected replacement rows="
            f"{len(selected_frame)}"
        )

    selected = selected_frame.iloc[0]
    failed_uid = str(
        selected["failed_parcel_uid"]
    )
    replacement_uid = str(
        selected["parcel_uid"]
    )
    replacement_case_uid = str(
        selected["new_case_uid"]
    )

    replacement_required = feasibility[
        feasibility[
            "replacement_required"
        ].astype(bool)
    ]
    if len(replacement_required) != 1:
        raise AssertionError(
            "12g must contain exactly one "
            "replacement-required case."
        )
    if str(
        replacement_required.iloc[0][
            "parcel_uid"
        ]
    ) != failed_uid:
        raise AssertionError(
            "12g failed parcel and 12h failed "
            "parcel differ."
        )

    if replacement_uid in set(
        pilot["parcel_uid"].astype(str)
    ):
        raise AssertionError(
            "Replacement parcel is already in "
            "the original 120-case pilot."
        )

    if float(
        selected[
            "best_accepted_case_clip_ratio"
        ]
    ) > MAX_CASE_CLIP_RATIO:
        raise AssertionError(
            "Selected replacement exceeds "
            "case clipping threshold."
        )
    if float(
        selected[
            "best_accepted_max_time_clip_ratio"
        ]
    ) > MAX_TIME_CLIP_RATIO:
        raise AssertionError(
            "Selected replacement exceeds "
            "time clipping threshold."
        )

    V2_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )
    SUPPORT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    # ------------------------------------------------------------------
    # Build the fixed 120-case window plan.
    # ------------------------------------------------------------------
    feasibility_by_uid = {
        str(row["parcel_uid"]): row
        for _, row in feasibility.iterrows()
    }

    plan_rows: list[dict[str, Any]] = []

    for _, row in pilot.iterrows():
        parcel_uid = str(row["parcel_uid"])
        if parcel_uid == failed_uid:
            continue

        case_type = str(
            row["pilot_case_type"]
        )

        if case_type == "clean_control":
            plan_rows.append(
                {
                    "year": str(row["year"]),
                    "region": str(row["region"]),
                    "file": str(row["file"]),
                    "parcel_id": int(
                        row["parcel_id"]
                    ),
                    "crop_label": int(
                        row["crop_label"]
                    ),
                    "parcel_uid": parcel_uid,
                    "case_uid": str(
                        row["case_uid"]
                    ),
                    "source_case_uid": str(
                        row["case_uid"]
                    ),
                    "pilot_case_type": case_type,
                    "desired_event_stage": "none",
                    "actual_event_stage": "none",
                    "stage_fallback_used": False,
                    "window_tier": "none",
                    "window_tier_index": 0,
                    "event_start_index": -1,
                    "event_end_index": -1,
                    "expected_case_clip_ratio": 0.0,
                    "expected_max_time_clip_ratio": 0.0,
                    "candidate_window_count": 0,
                    "preferred_candidate_window_count": 0,
                    "plan_source": "clean_control",
                    "benchmark_version": (
                        BENCHMARK_VERSION
                    ),
                }
            )
            continue

        record = feasibility_by_uid.get(
            parcel_uid
        )
        if record is None:
            raise KeyError(
                f"No 12g record for {parcel_uid}"
            )
        if bool(
            record["replacement_required"]
        ):
            raise AssertionError(
                f"Unexpected extra replacement: "
                f"{parcel_uid}"
            )

        tier_name = str(
            record[
                "recommended_window_tier"
            ]
        )
        if tier_name not in WINDOW_TIERS:
            raise KeyError(
                f"Unknown tier {tier_name}"
            )
        tier_index = WINDOW_TIERS[
            tier_name
        ][0]

        plan_rows.append(
            {
                "year": str(row["year"]),
                "region": str(row["region"]),
                "file": str(row["file"]),
                "parcel_id": int(
                    row["parcel_id"]
                ),
                "crop_label": int(
                    row["crop_label"]
                ),
                "parcel_uid": parcel_uid,
                "case_uid": str(
                    row["case_uid"]
                ),
                "source_case_uid": str(
                    row["case_uid"]
                ),
                "pilot_case_type": case_type,
                "desired_event_stage": str(
                    record[
                        "desired_event_stage"
                    ]
                ),
                "actual_event_stage": str(
                    record[
                        "recommended_actual_event_stage"
                    ]
                ),
                "stage_fallback_used": not bool(
                    record[
                        "recommended_desired_stage_match"
                    ]
                ),
                "window_tier": tier_name,
                "window_tier_index": tier_index,
                "event_start_index": int(
                    record[
                        "recommended_event_start_index"
                    ]
                ),
                "event_end_index": int(
                    record[
                        "recommended_event_end_index"
                    ]
                ),
                "expected_case_clip_ratio": float(
                    record[
                        "recommended_case_clip_ratio"
                    ]
                ),
                "expected_max_time_clip_ratio": float(
                    record[
                        "recommended_max_time_clip_ratio"
                    ]
                ),
                "candidate_window_count": int(
                    record[
                        "candidate_window_count"
                    ]
                ),
                "preferred_candidate_window_count": int(
                    record[
                        "desired_stage_candidate_count"
                    ]
                ),
                "plan_source": (
                    "12g_keep_desired"
                    if bool(
                        record[
                            "recommended_desired_stage_match"
                        ]
                    )
                    else "12g_stage_fallback"
                ),
                "benchmark_version": (
                    BENCHMARK_VERSION
                ),
            }
        )

    replacement_tier = str(
        selected[
            "best_accepted_window_tier"
        ]
    )
    if replacement_tier not in WINDOW_TIERS:
        raise KeyError(
            f"Unknown replacement tier "
            f"{replacement_tier}"
        )

    replacement_start = int(
        selected[
            "best_accepted_event_start_index"
        ]
    )
    replacement_end = int(
        selected[
            "best_accepted_event_end_index"
        ]
    )
    replacement_time_count = int(
        selected["time_count"]
    )
    replacement_actual_stage = (
        stage_of_window(
            replacement_start,
            replacement_end
            - replacement_start
            + 1,
            replacement_time_count,
        )
    )
    if replacement_actual_stage != "middle":
        raise AssertionError(
            "Replacement window is not middle "
            "stage."
        )

    plan_rows.append(
        {
            "year": str(selected["year"]),
            "region": str(
                selected["region"]
            ),
            "file": str(selected["file"]),
            "parcel_id": int(
                selected["parcel_id"]
            ),
            "crop_label": int(
                selected["crop_label"]
            ),
            "parcel_uid": replacement_uid,
            "case_uid": replacement_case_uid,
            "source_case_uid": "",
            "pilot_case_type": (
                "core_level_shift"
            ),
            "desired_event_stage": "middle",
            "actual_event_stage": (
                replacement_actual_stage
            ),
            "stage_fallback_used": False,
            "window_tier": replacement_tier,
            "window_tier_index": int(
                selected[
                    "best_accepted_window_tier_index"
                ]
            ),
            "event_start_index": (
                replacement_start
            ),
            "event_end_index": replacement_end,
            "expected_case_clip_ratio": float(
                selected[
                    "best_accepted_case_clip_ratio"
                ]
            ),
            "expected_max_time_clip_ratio": float(
                selected[
                    "best_accepted_max_time_clip_ratio"
                ]
            ),
            "candidate_window_count": int(
                selected[
                    "candidate_middle_window_count"
                ]
            ),
            "preferred_candidate_window_count": int(
                selected[
                    "candidate_middle_window_count"
                ]
            ),
            "plan_source": (
                "12h_rank1_replacement"
            ),
            "benchmark_version": (
                BENCHMARK_VERSION
            ),
        }
    )

    plan = pd.DataFrame(plan_rows)

    if len(plan) != 120:
        raise AssertionError(
            f"V2 plan rows={len(plan)}"
        )
    if plan["parcel_uid"].nunique() != 120:
        raise AssertionError(
            "V2 plan parcel_uid is not unique."
        )
    if plan["case_uid"].nunique() != 120:
        raise AssertionError(
            "V2 plan case_uid is not unique."
        )

    plan_counts = (
        plan["pilot_case_type"]
        .value_counts()
        .to_dict()
    )
    expected_counts = {
        "core_level_shift": 48,
        "boundary_only": 36,
        "clean_control": 36,
    }
    if plan_counts != expected_counts:
        raise AssertionError(
            f"V2 plan counts={plan_counts}"
        )

    injection_plan = plan[
        plan["pilot_case_type"].isin(
            [
                "core_level_shift",
                "boundary_only",
            ]
        )
    ]
    if (
        injection_plan[
            "expected_case_clip_ratio"
        ]
        > MAX_CASE_CLIP_RATIO
    ).any():
        raise AssertionError(
            "Some planned cases exceed the "
            "case clipping threshold."
        )
    if (
        injection_plan[
            "expected_max_time_clip_ratio"
        ]
        > MAX_TIME_CLIP_RATIO
    ).any():
        raise AssertionError(
            "Some planned cases exceed the "
            "time clipping threshold."
        )

    # ------------------------------------------------------------------
    # Build the v2 manifest.
    # ------------------------------------------------------------------
    retained_manifest = pilot[
        ~pilot["parcel_uid"]
        .astype(str)
        .eq(failed_uid)
    ].copy()

    replacement_manifest = {
        column: np.nan
        for column in pilot.columns
    }

    replacement_manifest.update(
        {
            "year": str(selected["year"]),
            "region": str(
                selected["region"]
            ),
            "experiment_id": (
                f"{selected['year']}_"
                f"{selected['region']}"
            ),
            "file": str(selected["file"]),
            "parcel_id": int(
                selected["parcel_id"]
            ),
            "crop_label": int(
                selected["crop_label"]
            ),
            "parcel_uid": replacement_uid,
            "case_uid": replacement_case_uid,
            "pilot_case_type": (
                "core_level_shift"
            ),
            "injection_seed": int(
                selected[
                    "new_injection_seed"
                ]
            ),
            "severity_sigma": float(
                selected[
                    "new_severity_sigma"
                ]
            ),
            "duration_valid_times": int(
                selected[
                    "new_duration_valid_times"
                ]
            ),
            "spatial_coverage": float(
                selected[
                    "new_spatial_coverage"
                ]
            ),
            "time_count": int(
                selected["time_count"]
            ),
            "pixel_count": int(
                selected["pixel_count"]
            ),
            "center_count": int(
                selected["center_count"]
            ),
            "boundary_count": int(
                selected["boundary_count"]
            ),
            "valid_time_count": int(
                selected["valid_time_count"]
            ),
            "reference_parcel_count": int(
                selected[
                    "reference_parcel_count"
                ]
            ),
            "source_stage3_path": str(
                selected[
                    "source_stage3_path"
                ]
            ),
            "source_stage4_center_path": str(
                selected[
                    "source_stage4_center_path"
                ]
            ),
            "boundary_ratio": float(
                selected["boundary_ratio"]
            ),
            "center_ratio": (
                int(selected["center_count"])
                / int(selected["pixel_count"])
            ),
            "boundary_ratio_quartile": str(
                selected[
                    "boundary_ratio_quartile"
                ]
            ),
            "size_quartile": str(
                selected["size_quartile"]
            ),
        }
    )

    replacement_manifest_frame = (
        pd.DataFrame(
            [replacement_manifest],
            columns=pilot.columns,
        )
    )

    v2_manifest = pd.concat(
        [
            retained_manifest,
            replacement_manifest_frame,
        ],
        ignore_index=True,
        sort=False,
    )

    v2_manifest[
        "benchmark_version"
    ] = BENCHMARK_VERSION
    v2_manifest[
        "replaces_parcel_uid"
    ] = ""
    v2_manifest.loc[
        v2_manifest["parcel_uid"]
        .astype(str)
        .eq(replacement_uid),
        "replaces_parcel_uid",
    ] = failed_uid

    desired_stage_map = plan.set_index(
        "parcel_uid"
    )["desired_event_stage"]
    v2_manifest[
        "desired_event_stage"
    ] = (
        v2_manifest["parcel_uid"]
        .astype(str)
        .map(desired_stage_map)
    )

    if len(v2_manifest) != 120:
        raise AssertionError(
            f"V2 manifest rows="
            f"{len(v2_manifest)}"
        )
    if v2_manifest[
        "desired_event_stage"
    ].isna().any():
        raise AssertionError(
            "V2 manifest missing desired stage."
        )

    # ------------------------------------------------------------------
    # Create replacement clean/reference support and v2 indices.
    # ------------------------------------------------------------------
    clean_path, clean_row, arrays = (
        save_clean_replacement(
            selected=selected,
            new_case_uid=(
                replacement_case_uid
            ),
        )
    )
    clean_hash = str(
        clean_row["clean_case_sha256"]
    )

    reference_path, reference_row = (
        save_reference_replacement(
            selected=selected,
            new_case_uid=(
                replacement_case_uid
            ),
            clean_path=clean_path,
            clean_hash=clean_hash,
            arrays=arrays,
        )
    )

    v2_clean_index = clean_index[
        ~clean_index["parcel_uid"]
        .astype(str)
        .eq(failed_uid)
    ].copy()
    v2_clean_index = pd.concat(
        [
            v2_clean_index,
            pd.DataFrame([clean_row]),
        ],
        ignore_index=True,
        sort=False,
    )

    v2_reference_index = reference_index[
        ~reference_index["parcel_uid"]
        .astype(str)
        .eq(failed_uid)
    ].copy()
    v2_reference_index = pd.concat(
        [
            v2_reference_index,
            pd.DataFrame(
                [reference_row]
            ),
        ],
        ignore_index=True,
        sort=False,
    )

    for frame, label in (
        (v2_clean_index, "V2 clean index"),
        (
            v2_reference_index,
            "V2 reference index",
        ),
    ):
        if len(frame) != 120:
            raise AssertionError(
                f"{label} rows={len(frame)}"
            )
        if frame["parcel_uid"].nunique() != 120:
            raise AssertionError(
                f"{label} parcel_uid not unique."
            )
        if frame["case_uid"].nunique() != 120:
            raise AssertionError(
                f"{label} case_uid not unique."
            )

    # Save pre-generation inputs.
    v2_manifest = v2_manifest.sort_values(
        [
            "year",
            "region",
            "pilot_case_type",
            "parcel_uid",
        ]
    ).reset_index(drop=True)

    plan = plan.sort_values(
        [
            "year",
            "region",
            "pilot_case_type",
            "parcel_uid",
        ]
    ).reset_index(drop=True)

    v2_clean_index = v2_clean_index.sort_values(
        [
            "year",
            "region",
            "pilot_case_type",
            "parcel_uid",
        ]
    ).reset_index(drop=True)

    v2_reference_index = (
        v2_reference_index.sort_values(
            [
                "year",
                "region",
                "pilot_case_type",
                "parcel_uid",
            ]
        ).reset_index(drop=True)
    )

    save_dataframe_npy(
        v2_manifest,
        V2_MANIFEST_NPY,
    )
    v2_manifest.to_csv(
        V2_MANIFEST_CSV,
        index=False,
        encoding="utf-8-sig",
    )

    save_dataframe_npy(
        plan,
        V2_PLAN_NPY,
    )
    plan.to_csv(
        V2_PLAN_CSV,
        index=False,
        encoding="utf-8-sig",
    )

    save_dataframe_npy(
        v2_clean_index,
        V2_CLEAN_INDEX_NPY,
    )
    v2_clean_index.to_csv(
        V2_CLEAN_INDEX_CSV,
        index=False,
        encoding="utf-8-sig",
    )

    save_dataframe_npy(
        v2_reference_index,
        V2_REFERENCE_INDEX_NPY,
    )
    v2_reference_index.to_csv(
        V2_REFERENCE_INDEX_CSV,
        index=False,
        encoding="utf-8-sig",
    )

    plan_by_uid = {
        str(row["parcel_uid"]): row
        for _, row in plan.iterrows()
    }

    def assign_fixed_stages(
        targets: pd.DataFrame,
    ) -> pd.DataFrame:
        output = targets.copy()
        output[
            "desired_event_stage"
        ] = (
            output["parcel_uid"]
            .astype(str)
            .map(
                {
                    uid: str(
                        row[
                            "desired_event_stage"
                        ]
                    )
                    for uid, row
                    in plan_by_uid.items()
                }
            )
        )
        if output[
            "desired_event_stage"
        ].isna().any():
            missing = output.loc[
                output[
                    "desired_event_stage"
                ].isna(),
                "parcel_uid",
            ].astype(str).to_list()
            raise AssertionError(
                f"Missing fixed stages: {missing}"
            )
        return output

    def choose_fixed_window(
        *,
        parcel_uid: str,
        desired_stage: str,
        duration: int,
        target_core_curve: np.ndarray,
        reference_median: np.ndarray,
        reference_sigma: np.ndarray,
        reference_valid_count: np.ndarray,
        center_valid_ratio: np.ndarray,
        target_region_valid_ratio: np.ndarray,
    ) -> dict[str, Any]:
        record = plan_by_uid.get(
            str(parcel_uid)
        )
        if record is None:
            raise KeyError(
                f"No fixed window for "
                f"{parcel_uid}"
            )

        if str(
            record["pilot_case_type"]
        ) == "clean_control":
            raise AssertionError(
                "choose_fixed_window called for "
                "clean control."
            )

        start = int(
            record["event_start_index"]
        )
        end = int(
            record["event_end_index"]
        )

        if end - start + 1 != int(
            duration
        ):
            raise AssertionError(
                f"{parcel_uid}: fixed duration "
                f"mismatch."
            )

        tier_name = str(
            record["window_tier"]
        )
        if tier_name not in WINDOW_TIERS:
            raise KeyError(
                f"{parcel_uid}: unknown tier "
                f"{tier_name}"
            )

        tier_index, max_abs_z, min_valid_ratio = (
            WINDOW_TIERS[tier_name]
        )

        finite = (
            np.isfinite(target_core_curve)
            & np.isfinite(reference_median)
            & np.isfinite(reference_sigma)
            & (reference_sigma > 0)
            & (
                reference_valid_count
                >= source_generator
                .MIN_REFERENCE_VALID_COUNT
            )
        )

        z_score = np.full(
            target_core_curve.shape,
            np.nan,
            dtype=np.float64,
        )
        z_score[finite] = np.abs(
            target_core_curve[finite]
            - reference_median[finite]
        ) / reference_sigma[finite]

        indices = np.arange(
            start,
            end + 1,
            dtype=np.int32,
        )

        if start < 0 or end >= len(
            target_core_curve
        ):
            raise IndexError(
                f"{parcel_uid}: fixed window "
                f"out of range."
            )

        eligible = (
            finite
            & (z_score <= max_abs_z)
            & (
                center_valid_ratio
                >= min_valid_ratio
            )
            & (
                target_region_valid_ratio
                >= min_valid_ratio
            )
        )

        if not bool(
            np.all(eligible[indices])
        ):
            raise AssertionError(
                f"{parcel_uid}: fixed window no "
                f"longer satisfies tier "
                f"{tier_name}."
            )

        actual_stage = stage_of_window(
            start,
            duration,
            len(target_core_curve),
        )
        planned_actual = str(
            record["actual_event_stage"]
        )
        if actual_stage != planned_actual:
            raise AssertionError(
                f"{parcel_uid}: actual stage "
                f"{actual_stage} != planned "
                f"{planned_actual}"
            )

        planned_desired = str(
            record["desired_event_stage"]
        )
        if desired_stage != planned_desired:
            raise AssertionError(
                f"{parcel_uid}: desired stage "
                f"{desired_stage} != planned "
                f"{planned_desired}"
            )

        stage_fallback = (
            actual_stage != desired_stage
        )

        return {
            "event_start_index": start,
            "event_end_index": end,
            "event_indices": indices,
            "desired_event_stage": (
                desired_stage
            ),
            "actual_event_stage": (
                actual_stage
            ),
            "stage_fallback_used": (
                stage_fallback
            ),
            "window_tier": tier_name,
            "window_tier_index": tier_index,
            "window_max_abs_z_limit": (
                max_abs_z
            ),
            "window_min_valid_ratio": (
                min_valid_ratio
            ),
            "window_actual_max_abs_z": float(
                np.max(z_score[indices])
            ),
            "candidate_window_count": int(
                record[
                    "candidate_window_count"
                ]
            ),
            "preferred_candidate_window_count": int(
                record[
                    "preferred_candidate_window_count"
                ]
            ),
            "z_score": z_score,
        }

    # Patch only paths and deterministic planning functions.
    source_generator.PILOT_DIR = V2_DIR
    source_generator.PILOT_MANIFEST_PATH = (
        V2_MANIFEST_NPY
    )
    source_generator.CLEAN_INDEX_PATH = (
        V2_CLEAN_INDEX_NPY
    )
    source_generator.REFERENCE_INDEX_PATH = (
        V2_REFERENCE_INDEX_NPY
    )

    source_generator.INJECTED_DIR = (
        V2_DIR / "injected_cases"
    )

    source_generator.CASE_INDEX_NPY = (
        V2_DIR
        / "pilot_generated_case_index.npy"
    )
    source_generator.CASE_INDEX_CSV = (
        V2_DIR
        / "pilot_generated_case_index.csv"
    )

    source_generator.PARCEL_TIME_GT_NPY = (
        V2_DIR
        / "pilot_parcel_time_ground_truth.npy"
    )
    source_generator.PARCEL_TIME_GT_CSV = (
        V2_DIR
        / "pilot_parcel_time_ground_truth.csv"
    )

    source_generator.EVENT_GT_NPY = (
        V2_DIR
        / "pilot_event_ground_truth.npy"
    )
    source_generator.EVENT_GT_CSV = (
        V2_DIR
        / "pilot_event_ground_truth.csv"
    )

    source_generator.AUDIT_NPY = (
        V2_DIR
        / "pilot_case_generation_audit.npy"
    )
    source_generator.AUDIT_CSV = (
        V2_DIR
        / "pilot_case_generation_audit.csv"
    )
    source_generator.AUDIT_JSON = (
        V2_DIR
        / "pilot_case_generation_audit.json"
    )

    source_generator.FORCE = False
    source_generator.assign_desired_stages = (
        assign_fixed_stages
    )
    source_generator.choose_event_window = (
        choose_fixed_window
    )

    print("\n" + "#" * 120)
    print("RUN AUDITED V3 GENERATOR WITH FIXED V2 PLAN")
    print("#" * 120)

    source_generator.main()

    # ------------------------------------------------------------------
    # V2-specific clipping and replacement audit.
    # ------------------------------------------------------------------
    case_index = read_table(
        source_generator.CASE_INDEX_NPY
    )
    time_gt = read_table(
        source_generator
        .PARCEL_TIME_GT_NPY
    )

    require_columns(
        case_index,
        {
            "parcel_uid",
            "case_uid",
            "pilot_case_type",
            "desired_event_stage",
            "actual_event_stage",
            "stage_fallback_used",
            "window_tier",
            "event_start_index",
            "event_end_index",
            "floor_clipped_observation_count",
            "floor_clipped_observation_ratio",
            "intended_injection_observation_count",
            "injected_ndvi_min",
            "injected_ndvi_max",
        },
        "V2 generated case index",
    )

    require_columns(
        time_gt,
        {
            "parcel_uid",
            "case_uid",
            "pilot_case_type",
            "injection_time_gt",
            "intended_injection_pixel_count",
            "floor_clipped_pixel_count",
        },
        "V2 generated parcel-time GT",
    )

    if len(case_index) != 120:
        raise AssertionError(
            f"V2 generated cases="
            f"{len(case_index)}"
        )
    if failed_uid in set(
        case_index["parcel_uid"].astype(str)
    ):
        raise AssertionError(
            "Failed parcel remains in V2."
        )
    if replacement_uid not in set(
        case_index["parcel_uid"].astype(str)
    ):
        raise AssertionError(
            "Replacement parcel missing from V2."
        )

    generated_plan = case_index.merge(
        plan[
            [
                "parcel_uid",
                "case_uid",
                "event_start_index",
                "event_end_index",
                "window_tier",
                "desired_event_stage",
                "actual_event_stage",
                "expected_case_clip_ratio",
                "expected_max_time_clip_ratio",
                "plan_source",
            ]
        ],
        on=["parcel_uid", "case_uid"],
        how="left",
        validate="one_to_one",
        suffixes=("_generated", "_planned"),
    )

    if generated_plan[
        "plan_source"
    ].isna().any():
        raise AssertionError(
            "Generated cases do not fully match "
            "the fixed plan."
        )

    for field in (
        "event_start_index",
        "event_end_index",
        "window_tier",
        "desired_event_stage",
        "actual_event_stage",
    ):
        left = generated_plan[
            f"{field}_generated"
        ].astype(str)
        right = generated_plan[
            f"{field}_planned"
        ].astype(str)
        if not left.eq(right).all():
            bad = generated_plan.loc[
                ~left.eq(right),
                [
                    "parcel_uid",
                    f"{field}_generated",
                    f"{field}_planned",
                ],
            ]
            raise AssertionError(
                f"Generated/planned {field} "
                f"mismatch:\n"
                f"{bad.to_string(index=False)}"
            )

    injection_cases = case_index[
        case_index["pilot_case_type"].isin(
            [
                "core_level_shift",
                "boundary_only",
            ]
        )
    ].copy()

    if len(injection_cases) != 84:
        raise AssertionError(
            f"V2 injection cases="
            f"{len(injection_cases)}"
        )

    if (
        injection_cases[
            "floor_clipped_observation_ratio"
        ]
        > MAX_CASE_CLIP_RATIO + 1e-12
    ).any():
        bad = injection_cases.loc[
            injection_cases[
                "floor_clipped_observation_ratio"
            ]
            > MAX_CASE_CLIP_RATIO + 1e-12,
            [
                "parcel_uid",
                "pilot_case_type",
                "floor_clipped_observation_ratio",
            ],
        ]
        raise AssertionError(
            "V2 case clipping threshold failed:\n"
            + bad.to_string(index=False)
        )

    event_times = time_gt[
        time_gt["injection_time_gt"]
        .astype(bool)
    ].copy()

    event_times[
        "time_clip_ratio"
    ] = np.where(
        event_times[
            "intended_injection_pixel_count"
        ].astype(float)
        > 0,
        event_times[
            "floor_clipped_pixel_count"
        ].astype(float)
        / event_times[
            "intended_injection_pixel_count"
        ].astype(float),
        np.nan,
    )

    if len(event_times) != 84 * 3:
        raise AssertionError(
            f"V2 event-time rows="
            f"{len(event_times)}"
        )

    if (
        event_times["time_clip_ratio"]
        > MAX_TIME_CLIP_RATIO + 1e-12
    ).any():
        bad = event_times.loc[
            event_times["time_clip_ratio"]
            > MAX_TIME_CLIP_RATIO + 1e-12,
            [
                "parcel_uid",
                "pilot_case_type",
                "time_clip_ratio",
            ],
        ]
        raise AssertionError(
            "V2 time clipping threshold failed:\n"
            + bad.to_string(index=False)
        )

    clip_audit = (
        injection_cases.groupby(
            "pilot_case_type",
            as_index=False,
        )
        .agg(
            case_count=("case_uid", "size"),
            affected_cases=(
                "floor_clipped_observation_count",
                lambda values: int(
                    (values > 0).sum()
                ),
            ),
            floor_clipped=(
                "floor_clipped_observation_count",
                "sum",
            ),
            intended=(
                "intended_injection_observation_count",
                "sum",
            ),
            max_case_clip_ratio=(
                "floor_clipped_observation_ratio",
                "max",
            ),
            mean_case_clip_ratio=(
                "floor_clipped_observation_ratio",
                "mean",
            ),
        )
    )

    clip_audit[
        "overall_clip_ratio"
    ] = (
        clip_audit["floor_clipped"]
        / clip_audit["intended"]
    )

    max_time_by_type = (
        event_times.groupby(
            "pilot_case_type",
            as_index=False,
        )["time_clip_ratio"]
        .max()
        .rename(
            columns={
                "time_clip_ratio": (
                    "max_time_clip_ratio"
                )
            }
        )
    )

    clip_audit = clip_audit.merge(
        max_time_by_type,
        on="pilot_case_type",
        how="left",
        validate="one_to_one",
    )

    save_dataframe_npy(
        clip_audit,
        CLIP_AUDIT_NPY,
    )
    clip_audit.to_csv(
        CLIP_AUDIT_CSV,
        index=False,
        encoding="utf-8-sig",
    )

    stage_matches = int(
        (
            injection_cases[
                "desired_event_stage"
            ]
            == injection_cases[
                "actual_event_stage"
            ]
        ).sum()
    )
    stage_fallbacks = int(
        injection_cases[
            "stage_fallback_used"
        ].sum()
    )

    if stage_matches != 72:
        raise AssertionError(
            f"Expected 72 desired-stage matches, "
            f"found {stage_matches}"
        )
    if stage_fallbacks != 12:
        raise AssertionError(
            f"Expected 12 stage fallbacks, "
            f"found {stage_fallbacks}"
        )

    global_min = float(
        case_index["injected_ndvi_min"]
        .min()
    )
    global_max = float(
        case_index["injected_ndvi_max"]
        .max()
    )

    if global_min < NDVI_MIN - 1e-7:
        raise AssertionError(
            f"V2 NDVI min={global_min}"
        )
    if global_max > NDVI_MAX + 1e-7:
        raise AssertionError(
            f"V2 NDVI max={global_max}"
        )

    total_clipped = int(
        injection_cases[
            "floor_clipped_observation_count"
        ].sum()
    )
    total_intended = int(
        injection_cases[
            "intended_injection_observation_count"
        ].sum()
    )
    overall_clip_ratio = (
        total_clipped / total_intended
        if total_intended
        else 0.0
    )

    payload = {
        "status": "passed",
        "created_at": datetime.now().isoformat(
            timespec="seconds"
        ),
        "benchmark_version": (
            BENCHMARK_VERSION
        ),
        "project_root": str(PROJECT_ROOT),
        "v1_directory": str(V1_DIR),
        "v2_directory": str(V2_DIR),
        "source_generator": str(
            SOURCE_GENERATOR_PATH
        ),
        "source_generator_sha256": (
            SOURCE_GENERATOR_SHA256
        ),
        "input_hashes": {
            "v1_manifest": sha256_file(
                V1_MANIFEST_PATH
            ),
            "v1_clean_index": sha256_file(
                V1_CLEAN_INDEX_PATH
            ),
            "v1_reference_index": (
                sha256_file(
                    V1_REFERENCE_INDEX_PATH
                )
            ),
            "feasibility": sha256_file(
                FEASIBILITY_PATH
            ),
            "selected_replacement": (
                sha256_file(
                    SELECTED_REPLACEMENT_PATH
                )
            ),
        },
        "failed_parcel_uid": failed_uid,
        "replacement_parcel_uid": (
            replacement_uid
        ),
        "replacement_case_uid": (
            replacement_case_uid
        ),
        "replacement_clean_path": str(
            clean_path.resolve()
        ),
        "replacement_reference_path": str(
            reference_path.resolve()
        ),
        "case_count": int(
            len(case_index)
        ),
        "case_counts": {
            str(key): int(value)
            for key, value in (
                case_index["pilot_case_type"]
                .value_counts()
                .to_dict()
                .items()
            )
        },
        "injection_case_count": int(
            len(injection_cases)
        ),
        "event_time_count": int(
            len(event_times)
        ),
        "desired_stage_matches": (
            stage_matches
        ),
        "stage_fallbacks": (
            stage_fallbacks
        ),
        "clip_criterion": {
            "max_case_clip_ratio": (
                MAX_CASE_CLIP_RATIO
            ),
            "max_time_clip_ratio": (
                MAX_TIME_CLIP_RATIO
            ),
        },
        "total_floor_clipped": (
            total_clipped
        ),
        "total_intended": (
            total_intended
        ),
        "overall_clip_ratio": (
            overall_clip_ratio
        ),
        "maximum_case_clip_ratio": float(
            injection_cases[
                "floor_clipped_observation_ratio"
            ].max()
        ),
        "maximum_time_clip_ratio": float(
            event_times[
                "time_clip_ratio"
            ].max()
        ),
        "global_injected_ndvi_min": (
            global_min
        ),
        "global_injected_ndvi_max": (
            global_max
        ),
        "output_hashes": {
            "v2_manifest": sha256_file(
                V2_MANIFEST_NPY
            ),
            "v2_plan": sha256_file(
                V2_PLAN_NPY
            ),
            "v2_clean_index": sha256_file(
                V2_CLEAN_INDEX_NPY
            ),
            "v2_reference_index": (
                sha256_file(
                    V2_REFERENCE_INDEX_NPY
                )
            ),
            "case_index": sha256_file(
                source_generator
                .CASE_INDEX_NPY
            ),
            "parcel_time_gt": sha256_file(
                source_generator
                .PARCEL_TIME_GT_NPY
            ),
            "event_gt": sha256_file(
                source_generator
                .EVENT_GT_NPY
            ),
            "clip_audit": sha256_file(
                CLIP_AUDIT_NPY
            ),
        },
    }

    BUILD_AUDIT_JSON.write_text(
        json.dumps(
            payload,
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    print("\n" + "=" * 120)
    print("CLIP-SAFE PILOT V2 BUILD PASSED")
    print("=" * 120)
    print(f"Cases                  : {len(case_index)}")
    print(
        f"Case counts            : "
        f"{case_index['pilot_case_type'].value_counts().to_dict()}"
    )
    print(
        f"Failed parcel removed  : "
        f"{failed_uid}"
    )
    print(
        f"Replacement inserted   : "
        f"{replacement_uid}"
    )
    print(
        f"Desired-stage matches  : "
        f"{stage_matches}/84"
    )
    print(
        f"Stage fallbacks        : "
        f"{stage_fallbacks}/84"
    )
    print(
        f"Floor clipped          : "
        f"{total_clipped:,}/{total_intended:,} "
        f"({overall_clip_ratio:.4%})"
    )
    print(
        f"Maximum case clip      : "
        f"{float(injection_cases['floor_clipped_observation_ratio'].max()):.4%}"
    )
    print(
        f"Maximum time clip      : "
        f"{float(event_times['time_clip_ratio'].max()):.4%}"
    )
    print(
        f"Injected NDVI range    : "
        f"[{global_min:.6f}, {global_max:.6f}]"
    )
    print(f"V2 directory           : {V2_DIR}")
    print(
        f"Generated case index   : "
        f"{source_generator.CASE_INDEX_NPY}"
    )
    print(
        f"Build audit JSON       : "
        f"{BUILD_AUDIT_JSON}"
    )


if __name__ == "__main__":
    main()
