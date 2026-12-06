# -*- coding: utf-8 -*-
"""Stage 16c: run four frozen formal baselines on the audited full benchmark.

Methods
-------
1. MeanSTD
   Pixel response follows stage6_anomaly_detection.py. Parcel-time output
   compares the target parcel-center mean curve with a same-crop,
   leave-one-out mean/std reference using K=2.0.

2. MedianMAD
   Pixel response follows run_prpad_threshold_sensitivity_fast.py. Parcel-time
   output compares the target parcel-center mean curve with a same-crop,
   leave-one-out median/MAD reference using K=2.0.

3. ParcelMeanSTD
   Uses the frozen Stage-4 aggregate curves and the frozen
   stage6_additional_baselines reference and prediction functions. The center
   decision uses tau=0.40.

4. IForestTime
   Fits the frozen crop-by-time IsolationForest models on the original,
   unmodified formal year-region population:
       n_estimators=100
       contamination=0.10
       random_state=42
       n_jobs=1

Leakage control
---------------
All references and models are fitted from the original formal year-region
population. Generated clean/injected copies are never included in fitting.

Validity policy
---------------
All case-time rows are retained. Method-specific non-evaluable times are
marked through clean/injected_parcel_prediction_valid and are excluded from
raw parcel-time metrics. Every injection-positive and parcel-positive
ground-truth time must remain evaluable for every method.

Resume behavior
---------------
Each year-region unit is checkpointed independently. Valid completed units are
reused. Incomplete unit and prediction-mask directories are moved to a
timestamped archive before rebuilding that unit.

Inputs
------
output_npy_v1/12_semisynthetic_benchmark_v1/generated_cases_v1/
output_npy_v1/12_semisynthetic_benchmark_v1/independent_audit_full_v1/
output_npy_v1/16_full_benchmark_results_v1/full_benchmark_five_methods/
    preflight/
    ba_prpad_k2p0_tau0p4_bw1p5/

Outputs
-------
output_npy_v1/16_full_benchmark_results_v1/full_benchmark_five_methods/
    four_baselines/
        unit_runs/<YEAR_REGION>/
        prediction_masks/<YEAR_REGION>/
        four_baseline_full_time_predictions.npy/.csv
        four_baseline_full_case_summary.npy/.csv
        four_baseline_full_reference_audit.npy/.csv
        four_baseline_full_iforest_model_summary.npy/.csv
        four_baseline_full_raw_metrics.npy/.csv
        four_baseline_full_run_audit.npy/.csv/.json

This stage does not compare or rank the five methods. That is deferred until
the four-baseline outputs pass an independent audit.
"""

from __future__ import annotations

import gc
import hashlib
import json
import math
import warnings
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd

import config
import run_prpad_threshold_sensitivity_fast as medianmad_formal
import stage6_additional_baselines as additional
from npy_table_io import read_table, save_dataframe_npy


# =============================================================================
# Frozen experiment settings
# =============================================================================
K = 2.0
TAU = 0.40
IFOREST_CONTAMINATION = 0.10
IFOREST_RANDOM_STATE = 42

FORCE_FINAL = False
FORCE_UNITS: set[str] = set()

UNITS = (
    ("2019", "TCG"),
    ("2019", "TCF"),
    ("2019", "TDG"),
    ("2020", "TCG"),
    ("2020", "TCF"),
    ("2020", "TDG"),
)

EXPECTED_CASES = 576
EXPECTED_CASES_PER_UNIT = 96
EXPECTED_CASES_PER_TYPE = 192
EXPECTED_TIME_ROWS_PER_METHOD = 21333
EXPECTED_TOTAL_TIME_ROWS = 85332
EXPECTED_TOTAL_CASE_ROWS = 2304

METHODS = (
    "MeanSTD",
    "MedianMAD",
    "ParcelMeanSTD",
    "IForestTime",
)

ZONE_ORDER = ("center", "boundary", "all")

EXPECTED_SOURCE_HASHES = {
    "stage6_anomaly_detection.py": (
        "d2a374378169caf5049d8d49f6bf6dd55d0d4608eb2913ac59d992cfb42fefc6"
    ),
    "run_prpad_threshold_sensitivity_fast.py": (
        "1f20464b1c2969ea9c46d8ecda5bbfa999ec0e4f60bb84f69d131838211d7c09"
    ),
    "stage6_additional_baselines.py": (
        "abd2e3a443ad7b958aa97ed3f0926f8191ba7b84acb596e14cb92bfe0ffebde9"
    ),
    "config.py": (
        "cee80f17f9597e19f3e296474a6cc01a34f05e49a4b88252e96ac4220a2bc4aa"
    ),
    "pycharm_run.py": (
        "5956697026af4cf2b61b8ab8b429624b98477a5019a014ced0b8b185502beb23"
    ),
}

EPS = 1e-12
AGGREGATE_MATCH_ATOL = 2e-5
AGGREGATE_MATCH_RTOL = 2e-5


# =============================================================================
# Paths
# =============================================================================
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
        "root or in its semisynthetic subdirectory."
    )


PROJECT_ROOT = resolve_project_root()
OUTPUT_ROOT = PROJECT_ROOT / "output_npy_v1"

BENCHMARK_DIR = (
    OUTPUT_ROOT
    / "12_semisynthetic_benchmark_v1"
)
GENERATED_DIR = (
    BENCHMARK_DIR
    / "generated_cases_v1"
)
CASE_INDEX_PATH = (
    GENERATED_DIR
    / "full_generated_case_index.npy"
)
TIME_GT_PATH = (
    GENERATED_DIR
    / "full_parcel_time_ground_truth.npy"
)
EVENT_GT_PATH = (
    GENERATED_DIR
    / "full_event_ground_truth.npy"
)
GENERATION_AUDIT_PATH = (
    GENERATED_DIR
    / "full_generation_audit.json"
)

INDEPENDENT_AUDIT_PATH = (
    BENCHMARK_DIR
    / "independent_audit_full_v1"
    / "full_benchmark_independent_audit.json"
)

RESULT_ROOT = (
    OUTPUT_ROOT
    / "16_full_benchmark_results_v1"
    / "full_benchmark_five_methods"
)
PREFLIGHT_MANIFEST_PATH = (
    RESULT_ROOT
    / "preflight"
    / "full_five_method_preflight_manifest.json"
)
BA_AUDIT_PATH = (
    RESULT_ROOT
    / "ba_prpad_k2p0_tau0p4_bw1p5"
    / "ba_prpad_full_run_audit.json"
)

RESULT_DIR = (
    RESULT_ROOT
    / "four_baselines"
)
UNIT_ROOT = RESULT_DIR / "unit_runs"
MASK_ROOT = RESULT_DIR / "prediction_masks"
INCOMPLETE_ROOT = (
    RESULT_DIR
    / "_incomplete_unit_runs"
)

TIME_NPY = (
    RESULT_DIR
    / "four_baseline_full_time_predictions.npy"
)
TIME_CSV = (
    RESULT_DIR
    / "four_baseline_full_time_predictions.csv"
)

CASE_NPY = (
    RESULT_DIR
    / "four_baseline_full_case_summary.npy"
)
CASE_CSV = (
    RESULT_DIR
    / "four_baseline_full_case_summary.csv"
)

REFERENCE_NPY = (
    RESULT_DIR
    / "four_baseline_full_reference_audit.npy"
)
REFERENCE_CSV = (
    RESULT_DIR
    / "four_baseline_full_reference_audit.csv"
)

IFOREST_NPY = (
    RESULT_DIR
    / "four_baseline_full_iforest_model_summary.npy"
)
IFOREST_CSV = (
    RESULT_DIR
    / "four_baseline_full_iforest_model_summary.csv"
)

RAW_METRICS_NPY = (
    RESULT_DIR
    / "four_baseline_full_raw_metrics.npy"
)
RAW_METRICS_CSV = (
    RESULT_DIR
    / "four_baseline_full_raw_metrics.csv"
)

RUN_AUDIT_NPY = (
    RESULT_DIR
    / "four_baseline_full_run_audit.npy"
)
RUN_AUDIT_CSV = (
    RESULT_DIR
    / "four_baseline_full_run_audit.csv"
)
RUN_AUDIT_JSON = (
    RESULT_DIR
    / "four_baseline_full_run_audit.json"
)


# =============================================================================
# Generic helpers
# =============================================================================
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


def require_path(path: Path) -> None:
    if not path.exists():
        raise FileNotFoundError(path)


def require_columns(
    frame: pd.DataFrame,
    required: set[str],
    label: str,
) -> None:
    missing = sorted(required - set(frame.columns))
    if missing:
        raise KeyError(f"{label} missing columns: {missing}")


def scalar(
    data: np.lib.npyio.NpzFile,
    key: str,
) -> Any:
    return data[key].item()


def normalize_year(value: Any) -> str:
    text = str(value)
    if text.endswith(".0"):
        text = text[:-2]
    return text


def normalize_region(value: Any) -> str:
    return str(value).strip()


def normalize_file(value: Any) -> str:
    return str(value)


def normalize_parcel_id(value: Any) -> int:
    return int(float(value))


def safe_divide_scalar(
    numerator: int | float,
    denominator: int | float,
) -> float:
    if denominator == 0:
        return np.nan
    return float(numerator) / float(denominator)


def safe_divide_array(
    numerator: np.ndarray,
    denominator: np.ndarray,
) -> np.ndarray:
    numerator = np.asarray(numerator, dtype=np.float64)
    denominator = np.asarray(denominator, dtype=np.float64)
    out = np.full(
        np.broadcast_shapes(numerator.shape, denominator.shape),
        np.nan,
        dtype=np.float64,
    )
    np.divide(
        numerator,
        denominator,
        out=out,
        where=denominator > 0,
    )
    return out


def safe_mask_filename(
    method: str,
    case_uid: str,
) -> str:
    token = hashlib.sha256(
        f"{method}|{case_uid}".encode("utf-8")
    ).hexdigest()[:24]
    method_token = method.lower()
    return f"{method_token}_{token}.npz"


def longest_true_run(values: np.ndarray) -> int:
    best = 0
    current = 0
    for value in np.asarray(values, dtype=bool):
        if value:
            current += 1
            best = max(best, current)
        else:
            current = 0
    return best


def aggregate_curve(
    ndvi: np.ndarray,
    pixel_mask: np.ndarray,
    mode: str,
) -> np.ndarray:
    values = np.asarray(
        ndvi[pixel_mask, :],
        dtype=np.float64,
    )
    if values.shape[0] == 0:
        return np.full(ndvi.shape[1], np.nan, dtype=np.float64)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        if mode == "mean":
            return np.nanmean(values, axis=0)
        if mode == "median":
            return np.nanmedian(values, axis=0)
    raise ValueError(f"Unsupported aggregate mode: {mode}")


def path_aggregation_mode(path_text: str) -> str:
    name = Path(path_text).stem.lower()
    if "median" in name:
        return "median"
    if "mean" in name:
        return "mean"
    raise ValueError(
        "Cannot infer aggregate mode from formal Stage-4 path: "
        f"{path_text}"
    )


def case_match_mask(
    frame: pd.DataFrame,
    *,
    year: str,
    region: str,
    file_name: str,
    parcel_id: int,
) -> pd.Series:
    mask = (
        frame["file"].astype(str).eq(file_name)
        & pd.to_numeric(
            frame["parcel_id"],
            errors="coerce",
        ).eq(parcel_id)
    )
    if "year" in frame.columns:
        mask &= frame["year"].map(normalize_year).eq(year)
    if "region" in frame.columns:
        mask &= frame["region"].map(normalize_region).eq(region)
    return mask


def find_formal_target_row(
    frame: pd.DataFrame,
    case_row: pd.Series,
    label: str,
) -> pd.Series:
    year = normalize_year(case_row["year"])
    region = normalize_region(case_row["region"])
    file_name = normalize_file(case_row["file"])
    parcel_id = normalize_parcel_id(case_row["parcel_id"])

    found = frame[
        case_match_mask(
            frame,
            year=year,
            region=region,
            file_name=file_name,
            parcel_id=parcel_id,
        )
    ]
    if len(found) != 1:
        raise AssertionError(
            f"{case_row['parcel_uid']}: {label} target rows={len(found)}"
        )
    return found.iloc[0]


def entity_key_from_row(
    row: pd.Series,
) -> tuple[Any, ...]:
    return tuple(
        row[column]
        for column in additional.PARCEL_KEYS
    )


def verify_source_hashes() -> dict[str, dict[str, Any]]:
    records: dict[str, dict[str, Any]] = {}
    for filename, expected in EXPECTED_SOURCE_HASHES.items():
        path = PROJECT_ROOT / filename
        require_path(path)
        actual = sha256_file(path)
        records[filename] = {
            "path": str(path),
            "expected_sha256": expected,
            "actual_sha256": actual,
            "match": actual == expected,
        }
        if actual != expected:
            raise AssertionError(
                f"Frozen source changed: {filename}\n"
                f"expected={expected}\nactual={actual}"
            )
    return records


# =============================================================================
# Pilot case loading
# =============================================================================
def load_case_arrays(
    case_row: pd.Series,
) -> dict[str, Any]:
    case_uid = str(case_row["case_uid"])

    clean_path = Path(str(case_row["clean_case_path"]))
    injected_path = Path(str(case_row["injected_case_path"]))

    for path in (clean_path, injected_path):
        require_path(path)

    if sha256_file(clean_path) != str(
        case_row["clean_case_sha256"]
    ):
        raise AssertionError(
            f"{case_uid}: clean-case SHA256 mismatch"
        )
    if sha256_file(injected_path) != str(
        case_row["injected_case_sha256"]
    ):
        raise AssertionError(
            f"{case_uid}: injected-case SHA256 mismatch"
        )

    with np.load(
        clean_path,
        allow_pickle=False,
    ) as clean:
        clean_ndvi = clean["ndvi_clean"].astype(
            np.float64,
            copy=True,
        )
        valid_mask = clean["valid_mask"].astype(
            bool,
            copy=True,
        )
        center_mask = clean["center_mask"].astype(
            bool,
            copy=True,
        )
        boundary_mask = clean["boundary_mask"].astype(
            bool,
            copy=True,
        )
        time_columns = clean["time_columns"].astype(str)

        if str(scalar(clean, "case_uid")) != case_uid:
            raise AssertionError(
                f"{case_uid}: clean NPZ case_uid mismatch"
            )

    with np.load(
        injected_path,
        allow_pickle=False,
    ) as injected:
        injected_ndvi = injected[
            "ndvi_injected"
        ].astype(np.float64, copy=True)
        injected_valid_mask = injected[
            "valid_mask"
        ].astype(bool, copy=True)
        injected_center_mask = injected[
            "center_mask"
        ].astype(bool, copy=True)
        injected_boundary_mask = injected[
            "boundary_mask"
        ].astype(bool, copy=True)
        injected_time_columns = injected[
            "time_columns"
        ].astype(str)
        injection_time_gt = injected[
            "injection_time_gt"
        ].astype(bool, copy=True)
        parcel_time_gt = injected[
            "parcel_time_gt"
        ].astype(bool, copy=True)
        phenological_pixel_gt = injected[
            "phenological_pixel_gt"
        ].astype(bool, copy=True)

        if str(scalar(injected, "case_uid")) != case_uid:
            raise AssertionError(
                f"{case_uid}: injected NPZ case_uid mismatch"
            )

    if clean_ndvi.shape != injected_ndvi.shape:
        raise AssertionError(
            f"{case_uid}: clean/injected shape mismatch"
        )
    if not np.array_equal(
        valid_mask,
        injected_valid_mask,
    ):
        raise AssertionError(
            f"{case_uid}: clean/injected valid mask mismatch"
        )
    if not np.array_equal(
        center_mask,
        injected_center_mask,
    ):
        raise AssertionError(
            f"{case_uid}: clean/injected center mask mismatch"
        )
    if not np.array_equal(
        boundary_mask,
        injected_boundary_mask,
    ):
        raise AssertionError(
            f"{case_uid}: clean/injected boundary mask mismatch"
        )
    if not np.array_equal(
        time_columns,
        injected_time_columns,
    ):
        raise AssertionError(
            f"{case_uid}: clean/injected time columns mismatch"
        )
    if not np.array_equal(
        valid_mask,
        np.isfinite(clean_ndvi),
    ):
        raise AssertionError(
            f"{case_uid}: clean valid-mask mismatch"
        )
    if not np.array_equal(
        valid_mask,
        np.isfinite(injected_ndvi),
    ):
        raise AssertionError(
            f"{case_uid}: injected valid-mask mismatch"
        )
    if np.any(center_mask & boundary_mask):
        raise AssertionError(
            f"{case_uid}: center/boundary masks overlap"
        )
    if not np.all(center_mask | boundary_mask):
        raise AssertionError(
            f"{case_uid}: pixels outside center/boundary masks"
        )

    return {
        "clean_path": clean_path,
        "injected_path": injected_path,
        "clean_ndvi": clean_ndvi,
        "injected_ndvi": injected_ndvi,
        "valid_mask": valid_mask,
        "center_mask": center_mask,
        "boundary_mask": boundary_mask,
        "time_columns": time_columns,
        "injection_time_gt": injection_time_gt,
        "parcel_time_gt": parcel_time_gt,
        "phenological_pixel_gt": phenological_pixel_gt,
    }


# =============================================================================
# MeanSTD / MedianMAD exact pixel logic
# =============================================================================
def compute_own_center_pixel_result(
    *,
    ndvi: np.ndarray,
    center_mask: np.ndarray,
    boundary_mask: np.ndarray,
    method: str,
) -> dict[str, Any]:
    time_count = ndvi.shape[1]
    center_values = pd.DataFrame(
        ndvi[center_mask, :],
        columns=[f"t{i + 1}" for i in range(time_count)],
    )
    local_time_cols = list(center_values.columns)

    if method == "MeanSTD":
        location = center_values.mean(
            axis=0,
            skipna=True,
        )
        scale = (
            center_values.std(
                axis=0,
                skipna=True,
                ddof=1,
            )
            .fillna(0)
            .replace(0, config.MIN_STD)
        )
    elif method == "MedianMAD":
        location, scale = (
            medianmad_formal.robust_median_mad(
                center_values,
                local_time_cols,
            )
        )
    else:
        raise ValueError(method)

    location_array = location.to_numpy(
        dtype=np.float64,
        copy=True,
    )
    scale_array = scale.to_numpy(
        dtype=np.float64,
        copy=True,
    )

    valid = np.isfinite(ndvi)
    absolute_difference = np.abs(
        ndvi - location_array[None, :]
    )
    score = np.full(
        ndvi.shape,
        np.nan,
        dtype=np.float64,
    )
    np.divide(
        absolute_difference,
        scale_array[None, :],
        out=score,
        where=valid,
    )
    anomaly = (
        valid
        & (
            absolute_difference
            > K * scale_array[None, :]
        )
    )

    zone_masks = {
        "center": center_mask,
        "boundary": boundary_mask,
        "all": np.ones(
            ndvi.shape[0],
            dtype=bool,
        ),
    }

    result: dict[str, Any] = {
        "pixel_anomaly": anomaly,
        "pixel_score": score,
        "pixel_reference_location": location_array,
        "pixel_reference_scale": scale_array,
    }

    for zone, mask in zone_masks.items():
        valid_count = valid[mask, :].sum(
            axis=0
        ).astype(np.int32)
        anomaly_count = anomaly[mask, :].sum(
            axis=0
        ).astype(np.int32)
        anomaly_rate = safe_divide_array(
            anomaly_count,
            valid_count,
        )

        result[
            f"{zone}_valid_count"
        ] = valid_count
        result[
            f"{zone}_anomaly_count"
        ] = anomaly_count
        result[
            f"{zone}_anomaly_rate"
        ] = anomaly_rate

    return result


def build_external_parcel_reference(
    *,
    formal_mean_center: pd.DataFrame,
    target_row: pd.Series,
    time_cols: list[str],
    method: str,
) -> dict[str, Any]:
    crop_id = target_row["crop_id"]
    entity_key = entity_key_from_row(target_row)

    same_crop = formal_mean_center[
        formal_mean_center["crop_id"].eq(crop_id)
    ].copy()

    target_mask = np.ones(
        len(same_crop),
        dtype=bool,
    )
    for position, column in enumerate(
        additional.PARCEL_KEYS
    ):
        target_mask &= (
            same_crop[column]
            .astype(str)
            .eq(str(entity_key[position]))
            .to_numpy()
        )
    reference = same_crop[
        ~target_mask
    ].copy()

    if len(reference) < 3:
        raise AssertionError(
            f"{entity_key}: {method} reference rows="
            f"{len(reference)}, expected>=3"
        )

    numeric = reference[
        time_cols
    ].apply(pd.to_numeric, errors="coerce")

    if method == "MeanSTD":
        location = numeric.mean(
            axis=0,
            skipna=True,
        )
        scale = (
            numeric.std(
                axis=0,
                skipna=True,
                ddof=1,
            )
            .fillna(0)
            .replace(0, config.MIN_STD)
        )
    elif method == "MedianMAD":
        location, scale = (
            medianmad_formal.robust_median_mad(
                numeric,
                time_cols,
            )
        )
    else:
        raise ValueError(method)

    valid_count = numeric.notna().sum(
        axis=0
    ).to_numpy(dtype=np.int32)

    return {
        "location": location.to_numpy(
            dtype=np.float64,
            copy=True,
        ),
        "scale": scale.to_numpy(
            dtype=np.float64,
            copy=True,
        ),
        "valid_count": valid_count,
        "total_reference_count": int(
            len(reference)
        ),
        "crop_id": crop_id,
        "entity_key": entity_key,
    }


def compute_external_parcel_prediction(
    *,
    target_curve: np.ndarray,
    reference: dict[str, Any],
) -> dict[str, np.ndarray]:
    location = np.asarray(
        reference["location"],
        dtype=np.float64,
    )
    scale = np.asarray(
        reference["scale"],
        dtype=np.float64,
    )

    valid = (
        np.isfinite(target_curve)
        & np.isfinite(location)
        & np.isfinite(scale)
        & (scale > 0)
    )
    absolute_difference = np.abs(
        target_curve - location
    )
    score = np.full(
        target_curve.shape,
        np.nan,
        dtype=np.float64,
    )
    np.divide(
        absolute_difference,
        scale,
        out=score,
        where=valid,
    )
    prediction = (
        valid
        & (
            absolute_difference
            > K * scale
        )
    )

    return {
        "target_curve": target_curve,
        "prediction_valid": valid,
        "parcel_score": score,
        "parcel_prediction": prediction,
        "reference_location": location,
        "reference_scale": scale,
        "reference_count": np.asarray(
            reference["valid_count"],
            dtype=np.int32,
        ),
    }


def standardize_pixel_method_result(
    *,
    pixel_result: dict[str, Any],
    parcel_result: dict[str, np.ndarray],
) -> dict[str, Any]:
    output = {
        key: value
        for key, value in pixel_result.items()
    }
    output.update(parcel_result)
    return output


# =============================================================================
# ParcelMeanSTD exact target-only reference + formal prediction
# =============================================================================
def build_target_parcelmeanstd_reference(
    *,
    formal_center: pd.DataFrame,
    target_row: pd.Series,
    time_cols: list[str],
) -> tuple[
    dict[tuple[Any, ...], tuple[float, float, int]],
    dict[str, np.ndarray],
]:
    crop_id = target_row["crop_id"]
    entity_key = entity_key_from_row(target_row)

    crop_df = formal_center[
        formal_center["crop_id"].eq(crop_id)
    ][
        additional.PARCEL_KEYS
        + list(time_cols)
    ].copy()

    for column in time_cols:
        crop_df[column] = additional.robust_numeric(
            crop_df[column]
        )

    ref_stats: dict[
        tuple[Any, ...],
        tuple[float, float, int],
    ] = {}

    locations: list[float] = []
    scales: list[float] = []
    counts: list[int] = []

    for time_column in time_cols:
        values_by_parcel = (
            crop_df.groupby(
                additional.PARCEL_KEYS,
                dropna=False,
                sort=False,
            )[time_column]
            .median()
        )
        all_values = values_by_parcel.dropna()

        reference_values = all_values.drop(
            labels=[entity_key],
            errors="ignore",
        )
        fallback_used = (
            len(reference_values)
            < additional.MIN_REFERENCE_PARCELS
        )
        if fallback_used:
            reference_values = all_values

        if len(reference_values) == 0:
            location = np.nan
            scale = np.nan
            count = 0
        else:
            location = float(
                reference_values.mean()
            )
            if len(reference_values) > 1:
                scale = float(
                    reference_values.std(ddof=1)
                )
            else:
                scale = float(
                    reference_values.std(ddof=0)
                )
            count = int(len(reference_values))
            if (
                not np.isfinite(scale)
                or scale < additional.EPS
            ):
                scale = additional.EPS

        ref_stats[
            (
                crop_id,
                time_column,
                *entity_key,
            )
        ] = (
            location,
            scale,
            count,
        )
        locations.append(location)
        scales.append(scale)
        counts.append(count)

    arrays = {
        "location": np.asarray(
            locations,
            dtype=np.float64,
        ),
        "scale": np.asarray(
            scales,
            dtype=np.float64,
        ),
        "count": np.asarray(
            counts,
            dtype=np.int32,
        ),
    }
    return ref_stats, arrays


def make_formal_aggregate_row(
    *,
    target_formal_row: pd.Series,
    crop_id: Any,
    curve: np.ndarray,
    time_cols: list[str],
) -> pd.DataFrame:
    record: dict[str, Any] = {
        column: target_formal_row[column]
        for column in additional.PARCEL_KEYS
    }
    record["crop_id"] = crop_id
    for index, time_column in enumerate(
        time_cols
    ):
        record[time_column] = (
            float(curve[index])
            if np.isfinite(curve[index])
            else np.nan
        )
    return pd.DataFrame([record])


def extract_additional_prediction(
    *,
    records_by_zone: dict[str, pd.DataFrame],
    time_cols: list[str],
    method: str,
    iforest_n_train: np.ndarray | None = None,
) -> dict[str, Any]:
    result: dict[str, Any] = {}

    center_records: pd.DataFrame | None = None

    for zone in ZONE_ORDER:
        records = records_by_zone[zone].sort_values(
            "time_index"
        ).reset_index(drop=True)

        if len(records) != len(time_cols):
            raise AssertionError(
                f"{method}/{zone}: rows={len(records)}, "
                f"expected={len(time_cols)}"
            )
        if records["time"].astype(str).tolist() != [
            str(value) for value in time_cols
        ]:
            raise AssertionError(
                f"{method}/{zone}: time-column order mismatch"
            )

        is_anomaly_numeric = pd.to_numeric(
            records["is_anomaly"],
            errors="coerce",
        ).to_numpy(dtype=np.float64)

        valid = np.isfinite(
            is_anomaly_numeric
        )
        anomaly = np.where(
            valid,
            is_anomaly_numeric > 0,
            False,
        )

        result[
            f"{zone}_valid_count"
        ] = valid.astype(np.int32)
        result[
            f"{zone}_anomaly_count"
        ] = anomaly.astype(np.int32)
        result[
            f"{zone}_anomaly_rate"
        ] = np.where(
            valid,
            anomaly.astype(np.float64),
            np.nan,
        )

        if zone == "center":
            center_records = records

    if center_records is None:
        raise AssertionError(
            f"{method}: center records missing"
        )

    center_is_anomaly = pd.to_numeric(
        center_records["is_anomaly"],
        errors="coerce",
    ).to_numpy(dtype=np.float64)
    prediction_valid = np.isfinite(
        center_is_anomaly
    )
    parcel_prediction = np.where(
        prediction_valid,
        center_is_anomaly >= TAU,
        False,
    )

    parcel_score = pd.to_numeric(
        center_records["anomaly_score"],
        errors="coerce",
    ).to_numpy(dtype=np.float64)

    if method == "ParcelMeanSTD":
        reference_location = pd.to_numeric(
            center_records["reference_mean"],
            errors="coerce",
        ).to_numpy(dtype=np.float64)
        reference_scale = pd.to_numeric(
            center_records["reference_std"],
            errors="coerce",
        ).to_numpy(dtype=np.float64)
        reference_count = pd.to_numeric(
            center_records["n_reference"],
            errors="coerce",
        ).fillna(0).to_numpy(dtype=np.int32)
    elif method == "IForestTime":
        reference_location = np.full(
            len(time_cols),
            np.nan,
            dtype=np.float64,
        )
        reference_scale = np.full(
            len(time_cols),
            np.nan,
            dtype=np.float64,
        )
        if iforest_n_train is None:
            raise AssertionError(
                "IForestTime n_train vector missing"
            )
        reference_count = np.asarray(
            iforest_n_train,
            dtype=np.int32,
        )
    else:
        raise ValueError(method)

    result.update(
        {
            "prediction_valid": (
                prediction_valid
            ),
            "parcel_prediction": (
                parcel_prediction.astype(bool)
            ),
            "parcel_score": parcel_score,
            "reference_location": (
                reference_location
            ),
            "reference_scale": (
                reference_scale
            ),
            "reference_count": (
                reference_count
            ),
            "zone_anomaly_matrix": np.stack(
                [
                    result[
                        f"{zone}_anomaly_count"
                    ].astype(bool)
                    for zone in ZONE_ORDER
                ],
                axis=0,
            ),
            "zone_score_matrix": np.stack(
                [
                    pd.to_numeric(
                        records_by_zone[zone]
                        .sort_values("time_index")[
                            "anomaly_score"
                        ],
                        errors="coerce",
                    ).to_numpy(
                        dtype=np.float64
                    )
                    for zone in ZONE_ORDER
                ],
                axis=0,
            ),
        }
    )

    return result


# =============================================================================
# Aggregate compatibility audit
# =============================================================================
def aggregate_target_and_match(
    *,
    ndvi: np.ndarray,
    center_mask: np.ndarray,
    boundary_mask: np.ndarray,
    formal_rows: dict[str, pd.Series],
    formal_modes: dict[str, str],
    time_cols: list[str],
    case_uid: str,
) -> tuple[
    dict[str, np.ndarray],
    dict[str, float],
]:
    masks = {
        "center": center_mask,
        "boundary": boundary_mask,
        "all": np.ones(
            ndvi.shape[0],
            dtype=bool,
        ),
    }

    curves: dict[str, np.ndarray] = {}
    max_differences: dict[str, float] = {}

    for zone in ZONE_ORDER:
        mode = formal_modes[zone]
        curve = aggregate_curve(
            ndvi,
            masks[zone],
            mode,
        )
        formal_curve = formal_rows[zone][
            time_cols
        ].to_numpy(
            dtype=np.float64,
            copy=True,
        )

        comparable = (
            np.isfinite(curve)
            & np.isfinite(formal_curve)
        )
        if comparable.any():
            differences = np.abs(
                curve[comparable]
                - formal_curve[comparable]
            )
            max_difference = float(
                differences.max()
            )
        else:
            max_difference = 0.0

        if not np.allclose(
            curve,
            formal_curve,
            rtol=AGGREGATE_MATCH_RTOL,
            atol=AGGREGATE_MATCH_ATOL,
            equal_nan=True,
        ):
            raise AssertionError(
                f"{case_uid}: clean {zone} {mode} aggregate "
                f"does not match formal Stage-4 row; "
                f"max_diff={max_difference}"
            )

        curves[zone] = curve
        max_differences[zone] = (
            max_difference
        )

    return curves, max_differences


# =============================================================================
# Output row construction
# =============================================================================
def method_parameters(
    method: str,
) -> dict[str, Any]:
    if method in (
        "MeanSTD",
        "MedianMAD",
        "ParcelMeanSTD",
    ):
        return {
            "k": K,
            "tau": (
                TAU
                if method == "ParcelMeanSTD"
                else np.nan
            ),
            "iforest_contamination": np.nan,
            "iforest_random_state": np.nan,
        }
    if method == "IForestTime":
        return {
            "k": np.nan,
            "tau": TAU,
            "iforest_contamination": (
                IFOREST_CONTAMINATION
            ),
            "iforest_random_state": (
                IFOREST_RANDOM_STATE
            ),
        }
    raise ValueError(method)


def append_time_rows(
    rows: list[dict[str, Any]],
    *,
    case_row: pd.Series,
    method: str,
    clean_result: dict[str, Any],
    injected_result: dict[str, Any],
    time_columns: np.ndarray,
    injection_time_gt: np.ndarray,
    parcel_time_gt: np.ndarray,
    reference_mode: str,
    aggregate_mode: str,
) -> None:
    parameters = method_parameters(method)

    for index, time_column in enumerate(
        time_columns
    ):
        row = {
            "year": normalize_year(
                case_row["year"]
            ),
            "region": normalize_region(
                case_row["region"]
            ),
            "experiment_id": (
                f"{normalize_year(case_row['year'])}_"
                f"{normalize_region(case_row['region'])}"
            ),
            "file": normalize_file(
                case_row["file"]
            ),
            "parcel_id": normalize_parcel_id(
                case_row["parcel_id"]
            ),
            "crop_label": int(
                case_row["crop_label"]
            ),
            "parcel_uid": str(
                case_row["parcel_uid"]
            ),
            "case_uid": str(
                case_row["case_uid"]
            ),
            "pilot_case_type": str(
                case_row["pilot_case_type"]
            ),
            "method": method,
            **parameters,
            "reference_mode": reference_mode,
            "aggregate_mode": aggregate_mode,
            "t_index_zero_based": index,
            "t_index_one_based": index + 1,
            "time_column": str(time_column),
            "injection_time_gt": bool(
                injection_time_gt[index]
            ),
            "parcel_time_gt": bool(
                parcel_time_gt[index]
            ),
            "clean_parcel_prediction_valid": bool(
                clean_result[
                    "prediction_valid"
                ][index]
            ),
            "clean_parcel_prediction": bool(
                clean_result[
                    "parcel_prediction"
                ][index]
            ),
            "clean_parcel_score": float(
                clean_result[
                    "parcel_score"
                ][index]
            ),
            "injected_parcel_prediction_valid": bool(
                injected_result[
                    "prediction_valid"
                ][index]
            ),
            "injected_parcel_prediction": bool(
                injected_result[
                    "parcel_prediction"
                ][index]
            ),
            "injected_parcel_score": float(
                injected_result[
                    "parcel_score"
                ][index]
            ),
            "reference_location": float(
                clean_result[
                    "reference_location"
                ][index]
            ),
            "reference_scale": float(
                clean_result[
                    "reference_scale"
                ][index]
            ),
            "reference_count": int(
                clean_result[
                    "reference_count"
                ][index]
            ),
        }

        for copy_name, result in (
            ("clean", clean_result),
            ("injected", injected_result),
        ):
            for zone in ZONE_ORDER:
                row[
                    f"{copy_name}_{zone}_valid_count"
                ] = int(
                    result[
                        f"{zone}_valid_count"
                    ][index]
                )
                row[
                    f"{copy_name}_{zone}_anomaly_count"
                ] = int(
                    result[
                        f"{zone}_anomaly_count"
                    ][index]
                )
                row[
                    f"{copy_name}_{zone}_anomaly_rate"
                ] = float(
                    result[
                        f"{zone}_anomaly_rate"
                    ][index]
                )

        rows.append(row)


def build_case_summary_row(
    *,
    case_row: pd.Series,
    method: str,
    clean_result: dict[str, Any],
    injected_result: dict[str, Any],
    injection_time_gt: np.ndarray,
    parcel_time_gt: np.ndarray,
    mask_path: Path,
    mask_sha256: str,
    reference_mode: str,
    aggregate_mode: str,
) -> dict[str, Any]:
    event_mask = np.asarray(
        injection_time_gt,
        dtype=bool,
    )
    non_event_mask = ~event_mask

    clean_prediction = np.asarray(
        clean_result["parcel_prediction"],
        dtype=bool,
    )
    injected_prediction = np.asarray(
        injected_result["parcel_prediction"],
        dtype=bool,
    )

    clean_event = clean_prediction[event_mask]
    injected_event = injected_prediction[event_mask]

    zero_to_one = int(
        np.sum(
            (~clean_event)
            & injected_event
        )
    )
    one_to_one = int(
        np.sum(
            clean_event
            & injected_event
        )
    )
    zero_to_zero = int(
        np.sum(
            (~clean_event)
            & (~injected_event)
        )
    )
    one_to_zero = int(
        np.sum(
            clean_event
            & (~injected_event)
        )
    )

    parameters = method_parameters(method)

    output: dict[str, Any] = {
        "year": normalize_year(
            case_row["year"]
        ),
        "region": normalize_region(
            case_row["region"]
        ),
        "experiment_id": (
            f"{normalize_year(case_row['year'])}_"
            f"{normalize_region(case_row['region'])}"
        ),
        "file": normalize_file(
            case_row["file"]
        ),
        "parcel_id": normalize_parcel_id(
            case_row["parcel_id"]
        ),
        "crop_label": int(
            case_row["crop_label"]
        ),
        "parcel_uid": str(
            case_row["parcel_uid"]
        ),
        "case_uid": str(
            case_row["case_uid"]
        ),
        "pilot_case_type": str(
            case_row["pilot_case_type"]
        ),
        "method": method,
        **parameters,
        "reference_mode": reference_mode,
        "aggregate_mode": aggregate_mode,
        "time_count": int(
            len(clean_prediction)
        ),
        "event_time_count": int(
            event_mask.sum()
        ),
        "parcel_positive_gt_count": int(
            parcel_time_gt.sum()
        ),
        "clean_valid_parcel_time_count": int(
            np.asarray(
                clean_result[
                    "prediction_valid"
                ],
                dtype=bool,
            ).sum()
        ),
        "injected_valid_parcel_time_count": int(
            np.asarray(
                injected_result[
                    "prediction_valid"
                ],
                dtype=bool,
            ).sum()
        ),
        "clean_parcel_positive_count": int(
            clean_prediction.sum()
        ),
        "injected_parcel_positive_count": int(
            injected_prediction.sum()
        ),
        "clean_event_positive_count": int(
            clean_event.sum()
        ),
        "injected_event_positive_count": int(
            injected_event.sum()
        ),
        "event_detected_any": bool(
            injected_event.any()
        )
        if event_mask.any()
        else False,
        "event_detected_all": bool(
            injected_event.all()
        )
        if event_mask.any()
        else False,
        "event_detection_fraction": (
            float(injected_event.mean())
            if event_mask.any()
            else np.nan
        ),
        "paired_event_zero_to_one": zero_to_one,
        "paired_event_one_to_one": one_to_one,
        "paired_event_zero_to_zero": zero_to_zero,
        "paired_event_one_to_zero": one_to_zero,
        "clean_non_event_positive_count": int(
            clean_prediction[
                non_event_mask
            ].sum()
        ),
        "injected_non_event_positive_count": int(
            injected_prediction[
                non_event_mask
            ].sum()
        ),
        "reference_min_count": int(
            np.min(
                clean_result[
                    "reference_count"
                ]
            )
        ),
        "reference_max_count": int(
            np.max(
                clean_result[
                    "reference_count"
                ]
            )
        ),
        "prediction_mask_path": str(
            mask_path.resolve()
        ),
        "prediction_mask_sha256": (
            mask_sha256
        ),
    }

    for copy_name, result in (
        ("clean", clean_result),
        ("injected", injected_result),
    ):
        for zone in ZONE_ORDER:
            total_valid = int(
                np.asarray(
                    result[
                        f"{zone}_valid_count"
                    ],
                    dtype=np.int64,
                ).sum()
            )
            total_anomaly = int(
                np.asarray(
                    result[
                        f"{zone}_anomaly_count"
                    ],
                    dtype=np.int64,
                ).sum()
            )
            output[
                f"{copy_name}_{zone}_total_valid"
            ] = total_valid
            output[
                f"{copy_name}_{zone}_total_anomaly"
            ] = total_anomaly
            output[
                f"{copy_name}_{zone}_overall_anomaly_rate"
            ] = safe_divide_scalar(
                total_anomaly,
                total_valid,
            )

        output[
            f"{copy_name}_max_center_anomaly_rate"
        ] = float(
            np.nanmax(
                result[
                    "center_anomaly_rate"
                ]
            )
        )

    return output


def save_prediction_mask(
    *,
    unit_mask_dir: Path,
    case_row: pd.Series,
    method: str,
    arrays: dict[str, Any],
    clean_result: dict[str, Any],
    injected_result: dict[str, Any],
    reference_mode: str,
    aggregate_mode: str,
) -> tuple[Path, str]:
    unit_mask_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    case_uid = str(case_row["case_uid"])
    path = unit_mask_dir / safe_mask_filename(
        method,
        case_uid,
    )

    common = {
        "method": np.asarray(
            method,
            dtype="U32",
        ),
        "parcel_uid": np.asarray(
            str(case_row["parcel_uid"]),
            dtype="U256",
        ),
        "case_uid": np.asarray(
            case_uid,
            dtype="U384",
        ),
        "pilot_case_type": np.asarray(
            str(case_row["pilot_case_type"]),
            dtype="U64",
        ),
        "source_file": np.asarray(
            str(case_row["file"]),
            dtype="U160",
        ),
        "parcel_id": np.asarray(
            normalize_parcel_id(
                case_row["parcel_id"]
            ),
            dtype=np.int64,
        ),
        "time_columns": np.asarray(
            arrays["time_columns"],
            dtype="U16",
        ),
        "injection_time_gt": np.asarray(
            arrays["injection_time_gt"],
            dtype=np.bool_,
        ),
        "parcel_time_gt": np.asarray(
            arrays["parcel_time_gt"],
            dtype=np.bool_,
        ),
        "valid_mask": np.asarray(
            arrays["valid_mask"],
            dtype=np.bool_,
        ),
        "center_mask": np.asarray(
            arrays["center_mask"],
            dtype=np.bool_,
        ),
        "boundary_mask": np.asarray(
            arrays["boundary_mask"],
            dtype=np.bool_,
        ),
        "reference_mode": np.asarray(
            reference_mode,
            dtype="U96",
        ),
        "aggregate_mode": np.asarray(
            aggregate_mode,
            dtype="U96",
        ),
        "clean_parcel_prediction": np.asarray(
            clean_result[
                "parcel_prediction"
            ],
            dtype=np.bool_,
        ),
        "injected_parcel_prediction": np.asarray(
            injected_result[
                "parcel_prediction"
            ],
            dtype=np.bool_,
        ),
        "clean_parcel_prediction_valid": np.asarray(
            clean_result[
                "prediction_valid"
            ],
            dtype=np.bool_,
        ),
        "injected_parcel_prediction_valid": np.asarray(
            injected_result[
                "prediction_valid"
            ],
            dtype=np.bool_,
        ),
        "clean_parcel_score": np.asarray(
            clean_result[
                "parcel_score"
            ],
            dtype=np.float32,
        ),
        "injected_parcel_score": np.asarray(
            injected_result[
                "parcel_score"
            ],
            dtype=np.float32,
        ),
        "reference_location": np.asarray(
            clean_result[
                "reference_location"
            ],
            dtype=np.float32,
        ),
        "reference_scale": np.asarray(
            clean_result[
                "reference_scale"
            ],
            dtype=np.float32,
        ),
        "reference_count": np.asarray(
            clean_result[
                "reference_count"
            ],
            dtype=np.int32,
        ),
        "clean_center_anomaly_rate": np.asarray(
            clean_result[
                "center_anomaly_rate"
            ],
            dtype=np.float32,
        ),
        "injected_center_anomaly_rate": np.asarray(
            injected_result[
                "center_anomaly_rate"
            ],
            dtype=np.float32,
        ),
        "clean_boundary_anomaly_rate": np.asarray(
            clean_result[
                "boundary_anomaly_rate"
            ],
            dtype=np.float32,
        ),
        "injected_boundary_anomaly_rate": np.asarray(
            injected_result[
                "boundary_anomaly_rate"
            ],
            dtype=np.float32,
        ),
        "clean_all_anomaly_rate": np.asarray(
            clean_result[
                "all_anomaly_rate"
            ],
            dtype=np.float32,
        ),
        "injected_all_anomaly_rate": np.asarray(
            injected_result[
                "all_anomaly_rate"
            ],
            dtype=np.float32,
        ),
    }

    if method in ("MeanSTD", "MedianMAD"):
        common.update(
            {
                "clean_pixel_anomaly": np.asarray(
                    clean_result[
                        "pixel_anomaly"
                    ],
                    dtype=np.bool_,
                ),
                "injected_pixel_anomaly": np.asarray(
                    injected_result[
                        "pixel_anomaly"
                    ],
                    dtype=np.bool_,
                ),
                "clean_pixel_score": np.asarray(
                    clean_result[
                        "pixel_score"
                    ],
                    dtype=np.float32,
                ),
                "injected_pixel_score": np.asarray(
                    injected_result[
                        "pixel_score"
                    ],
                    dtype=np.float32,
                ),
                "clean_pixel_reference_location": np.asarray(
                    clean_result[
                        "pixel_reference_location"
                    ],
                    dtype=np.float32,
                ),
                "clean_pixel_reference_scale": np.asarray(
                    clean_result[
                        "pixel_reference_scale"
                    ],
                    dtype=np.float32,
                ),
                "injected_pixel_reference_location": np.asarray(
                    injected_result[
                        "pixel_reference_location"
                    ],
                    dtype=np.float32,
                ),
                "injected_pixel_reference_scale": np.asarray(
                    injected_result[
                        "pixel_reference_scale"
                    ],
                    dtype=np.float32,
                ),
            }
        )
    else:
        common.update(
            {
                "clean_zone_anomaly": np.asarray(
                    clean_result[
                        "zone_anomaly_matrix"
                    ],
                    dtype=np.bool_,
                ),
                "injected_zone_anomaly": np.asarray(
                    injected_result[
                        "zone_anomaly_matrix"
                    ],
                    dtype=np.bool_,
                ),
                "clean_zone_score": np.asarray(
                    clean_result[
                        "zone_score_matrix"
                    ],
                    dtype=np.float32,
                ),
                "injected_zone_score": np.asarray(
                    injected_result[
                        "zone_score_matrix"
                    ],
                    dtype=np.float32,
                ),
                "zone_order": np.asarray(
                    ZONE_ORDER,
                    dtype="U16",
                ),
            }
        )

    np.savez_compressed(
        path,
        **common,
    )
    return path, sha256_file(path)


# =============================================================================
# Raw diagnostic metrics
# =============================================================================
def binary_metrics(
    truth: np.ndarray,
    prediction: np.ndarray,
) -> dict[str, Any]:
    truth = np.asarray(truth, dtype=bool)
    prediction = np.asarray(
        prediction,
        dtype=bool,
    )
    if truth.shape != prediction.shape:
        raise AssertionError(
            f"Metric shape mismatch: "
            f"{truth.shape} vs {prediction.shape}"
        )

    tp = int(np.sum(truth & prediction))
    fp = int(np.sum(~truth & prediction))
    fn = int(np.sum(truth & ~prediction))
    tn = int(np.sum(~truth & ~prediction))

    precision = (
        tp / (tp + fp)
        if tp + fp
        else np.nan
    )
    recall = (
        tp / (tp + fn)
        if tp + fn
        else np.nan
    )
    specificity = (
        tn / (tn + fp)
        if tn + fp
        else np.nan
    )

    return {
        "n": int(len(truth)),
        "positive_truth": int(
            truth.sum()
        ),
        "positive_prediction": int(
            prediction.sum()
        ),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "precision": precision,
        "recall": recall,
        "specificity": specificity,
        "accuracy": (
            (tp + tn) / len(truth)
            if len(truth)
            else np.nan
        ),
    }


def build_raw_metrics(
    time_predictions: pd.DataFrame,
) -> pd.DataFrame:
    rows: list[
        dict[str, Any]
    ] = []

    for method, method_frame in (
        time_predictions.groupby(
            "method",
            sort=False,
        )
    ):
        method_frame = method_frame.reset_index(
            drop=True
        )

        evaluation_valid = (
            method_frame[
                "injected_parcel_prediction_valid"
            ]
            .astype(bool)
            .to_numpy()
        )

        positive_truth = (
            method_frame[
                "parcel_time_gt"
            ]
            .astype(bool)
            .to_numpy()
        )

        invalid_positive_truth = int(
            np.sum(
                positive_truth
                & ~evaluation_valid
            )
        )

        if invalid_positive_truth:
            raise AssertionError(
                f"{method}: {invalid_positive_truth} positive "
                "parcel-time GT rows are not evaluable."
            )

        method_subsets = {
            "all_cases": np.ones(
                len(method_frame),
                dtype=bool,
            ),
            "core_level_shift": (
                method_frame[
                    "pilot_case_type"
                ].eq(
                    "core_level_shift"
                ).to_numpy()
            ),
            "boundary_only": (
                method_frame[
                    "pilot_case_type"
                ].eq(
                    "boundary_only"
                ).to_numpy()
            ),
            "clean_control": (
                method_frame[
                    "pilot_case_type"
                ].eq(
                    "clean_control"
                ).to_numpy()
            ),
        }

        for subset, subset_mask in (
            method_subsets.items()
        ):
            metric_mask = (
                subset_mask
                & evaluation_valid
            )

            truth = (
                method_frame.loc[
                    metric_mask,
                    "parcel_time_gt",
                ]
                .astype(bool)
                .to_numpy()
            )

            prediction = (
                method_frame.loc[
                    metric_mask,
                    "injected_parcel_prediction",
                ]
                .astype(bool)
                .to_numpy()
            )

            record = {
                "method": method,
                "subset": subset,
                "metric_type": (
                    "valid_parcel_time_gt_diagnostic"
                ),
                "total_rows_before_validity_filter": int(
                    subset_mask.sum()
                ),
                "evaluable_rows": int(
                    metric_mask.sum()
                ),
                "invalid_rows_excluded": int(
                    np.sum(
                        subset_mask
                        & ~evaluation_valid
                    )
                ),
                "positive_gt_at_invalid_rows": int(
                    np.sum(
                        subset_mask
                        & positive_truth
                        & ~evaluation_valid
                    )
                ),
                "interpretation_warning": (
                    "Boundary-only and clean-control rows are not "
                    "confirmed biological negatives. Use paired "
                    "clean-to-injected transitions and background "
                    "alert burden in the final interpretable summary."
                ),
            }

            record.update(
                binary_metrics(
                    truth,
                    prediction,
                )
            )
            rows.append(
                record
            )

    return pd.DataFrame(
        rows
    )


# =============================================================================
# Per-unit runner
# =============================================================================
def unit_paths(
    unit_name: str,
) -> dict[str, Path]:
    unit_dir = UNIT_ROOT / unit_name
    return {
        "unit_dir": unit_dir,
        "time": unit_dir / "time_predictions.npy",
        "case": unit_dir / "case_summary.npy",
        "reference": unit_dir / "reference_audit.npy",
        "iforest": unit_dir / "iforest_model_summary.npy",
        "manifest": unit_dir / "unit_run_manifest.json",
        "mask_dir": MASK_ROOT / unit_name,
    }


def checkpoint_is_valid(
    *,
    unit_name: str,
    case_index_sha256: str,
    independent_audit_sha256: str,
    preflight_sha256: str,
) -> bool:
    paths = unit_paths(
        unit_name
    )

    if unit_name in FORCE_UNITS:
        return False

    for key in (
        "time",
        "case",
        "reference",
        "iforest",
        "manifest",
    ):
        if not paths[key].exists():
            return False

    try:
        manifest = json.loads(
            paths[
                "manifest"
            ].read_text(
                encoding="utf-8"
            )
        )

        if manifest.get(
            "status"
        ) != "passed":
            return False

        if manifest.get(
            "unit"
        ) != unit_name:
            return False

        if manifest.get(
            "case_index_sha256"
        ) != case_index_sha256:
            return False

        if manifest.get(
            "independent_audit_sha256"
        ) != independent_audit_sha256:
            return False

        if manifest.get(
            "preflight_sha256"
        ) != preflight_sha256:
            return False

        hashes = manifest.get(
            "output_hashes",
            {},
        )

        for key in (
            "time",
            "case",
            "reference",
            "iforest",
        ):
            expected = hashes.get(
                key
            )

            if not expected:
                return False

            if sha256_file(
                paths[key]
            ) != expected:
                return False

        time_frame = read_table(
            paths["time"]
        )
        case_frame = read_table(
            paths["case"]
        )
        reference_frame = read_table(
            paths["reference"]
        )

        if len(case_frame) != (
            EXPECTED_CASES_PER_UNIT
            * len(METHODS)
        ):
            return False

        expected_unit_time = int(
            case_frame.groupby(
                "case_uid"
            )["time_count"].first().sum()
        ) * len(METHODS)

        if len(time_frame) != (
            expected_unit_time
        ):
            return False

        if len(reference_frame) != (
            expected_unit_time
        ):
            return False

        if len(
            list(
                paths[
                    "mask_dir"
                ].glob(
                    "*.npz"
                )
            )
        ) != (
            EXPECTED_CASES_PER_UNIT
            * len(METHODS)
        ):
            return False

        return True

    except Exception:
        return False

def load_unit_checkpoint(
    unit_name: str,
) -> tuple[
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame,
    dict[str, Any],
]:
    paths = unit_paths(unit_name)
    manifest = json.loads(
        paths["manifest"].read_text(
            encoding="utf-8"
        )
    )
    return (
        read_table(paths["time"]),
        read_table(paths["case"]),
        read_table(paths["reference"]),
        read_table(paths["iforest"]),
        manifest,
    )


def archive_incomplete_path(
    path: Path,
    *,
    category: str,
) -> None:
    if not path.exists():
        return

    INCOMPLETE_ROOT.mkdir(
        parents=True,
        exist_ok=True,
    )

    stamp = datetime.now().strftime(
        "%Y%m%d_%H%M%S_%f"
    )

    destination = (
        INCOMPLETE_ROOT
        / f"{category}_{path.name}_{stamp}"
    )

    path.rename(
        destination
    )

def build_iforest_train_count_vector(
    *,
    model_summary: pd.DataFrame,
    crop_id: Any,
    time_cols: list[str],
) -> np.ndarray:
    crop_summary = model_summary[
        model_summary["crop_id"].eq(crop_id)
    ]
    mapping = {
        str(row["time"]): int(
            row["n_train"]
        )
        for _, row in crop_summary.iterrows()
    }
    return np.asarray(
        [
            mapping.get(
                str(time_column),
                0,
            )
            for time_column in time_cols
        ],
        dtype=np.int32,
    )


def run_unit(
    *,
    year: str,
    region: str,
    all_cases: pd.DataFrame,
    all_time_gt: pd.DataFrame,
    case_index_sha256: str,
    independent_audit_sha256: str,
    preflight_sha256: str,
) -> tuple[
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame,
    dict[str, Any],
]:
    unit_name = f"{year}_{region}"
    paths = unit_paths(unit_name)

    if checkpoint_is_valid(
        unit_name=unit_name,
        case_index_sha256=(
            case_index_sha256
        ),
        independent_audit_sha256=(
            independent_audit_sha256
        ),
        preflight_sha256=(
            preflight_sha256
        ),
    ):
        print(
            f"[{unit_name}] valid four-baseline checkpoint reused."
        )
        return load_unit_checkpoint(
            unit_name
        )

    if paths[
        "unit_dir"
    ].exists():
        archive_incomplete_path(
            paths[
                "unit_dir"
            ],
            category="unit",
        )

    if paths[
        "mask_dir"
    ].exists():
        archive_incomplete_path(
            paths[
                "mask_dir"
            ],
            category="masks",
        )

    paths["unit_dir"].mkdir(
        parents=True,
        exist_ok=True,
    )
    unit_mask_dir = paths[
        "mask_dir"
    ]
    unit_mask_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    experiment_dir = OUTPUT_ROOT / unit_name
    require_path(experiment_dir)

    print("\n" + "=" * 120)
    print(f"RUN FOUR BASELINES: {unit_name}")
    print("=" * 120)

    tables = additional.load_required_tables(
        experiment_dir
    )
    formal_center: pd.DataFrame = tables[
        "center_df"
    ]
    formal_boundary: pd.DataFrame = tables[
        "boundary_df"
    ]
    formal_all: pd.DataFrame = tables[
        "all_df"
    ]
    time_cols = list(tables["time_cols"])
    formal_paths = dict(tables["paths"])

    exact_mean_path = (
        experiment_dir
        / "04_parcel_timeseries"
        / "parcel_center_timeseries_mean.npy"
    )
    require_path(exact_mean_path)
    formal_mean_raw = read_table(
        exact_mean_path
    )
    formal_mean_center, mean_time_cols, _ = (
        additional.standardize_timeseries_df(
            formal_mean_raw,
            str(exact_mean_path),
            year,
            region,
            unit_name,
        )
    )

    if list(mean_time_cols) != list(
        time_cols
    ):
        raise AssertionError(
            f"{unit_name}: formal mean time columns differ from "
            "load_required_tables time columns."
        )

    formal_modes = {
        "center": path_aggregation_mode(
            formal_paths["center"]
        ),
        "boundary": path_aggregation_mode(
            formal_paths["boundary"]
        ),
        "all": path_aggregation_mode(
            formal_paths["all"]
        ),
    }

    unit_cases = all_cases[
        all_cases["year"].map(
            normalize_year
        ).eq(year)
        & all_cases["region"].map(
            normalize_region
        ).eq(region)
    ].sort_values(
        [
            "pilot_case_type",
            "case_uid",
        ]
    ).reset_index(drop=True)

    if len(unit_cases) != EXPECTED_CASES_PER_UNIT:
        raise AssertionError(
            f"{unit_name}: benchmark cases="
            f"{len(unit_cases)}, expected="
            f"{EXPECTED_CASES_PER_UNIT}"
        )

    # Resolve the formal rows once.
    formal_target_rows: dict[
        str,
        dict[str, pd.Series],
    ] = {}
    mean_target_rows: dict[
        str,
        pd.Series,
    ] = {}

    for _, case_row in unit_cases.iterrows():
        case_uid = str(case_row["case_uid"])
        formal_target_rows[case_uid] = {
            "center": find_formal_target_row(
                formal_center,
                case_row,
                "formal center",
            ),
            "boundary": find_formal_target_row(
                formal_boundary,
                case_row,
                "formal boundary",
            ),
            "all": find_formal_target_row(
                formal_all,
                case_row,
                "formal all",
            ),
        }
        mean_target_rows[case_uid] = (
            find_formal_target_row(
                formal_mean_center,
                case_row,
                "formal mean center",
            )
        )

        formal_crop = int(
            float(
                formal_target_rows[
                    case_uid
                ]["center"]["crop_id"]
            )
        )
        if formal_crop != int(
            case_row["crop_label"]
        ):
            raise AssertionError(
                f"{case_uid}: formal crop={formal_crop}, "
                f"manifest crop={case_row['crop_label']}"
            )

    # Fit only the crop groups required by this unit's 96 benchmark parcels.
    target_crops = {
        formal_target_rows[
            str(case_row["case_uid"])
        ]["center"]["crop_id"]
        for _, case_row in unit_cases.iterrows()
    }
    iforest_fit_df = formal_center[
        formal_center["crop_id"].isin(
            target_crops
        )
    ].copy()

    print(
        f"[{unit_name}] fit IForestTime: "
        f"target_crops={len(target_crops)}, "
        f"population_rows={len(iforest_fit_df):,}, "
        f"time_cols={len(time_cols)}"
    )

    iforest_models, iforest_summary = (
        additional.fit_iforest_models(
            iforest_fit_df,
            time_cols,
            contamination=(
                IFOREST_CONTAMINATION
            ),
            random_state=(
                IFOREST_RANDOM_STATE
            ),
        )
    )
    iforest_summary = iforest_summary.copy()
    iforest_summary["year"] = year
    iforest_summary["region"] = region
    iforest_summary[
        "experiment_id"
    ] = unit_name
    iforest_summary[
        "contamination"
    ] = IFOREST_CONTAMINATION
    iforest_summary[
        "random_state"
    ] = IFOREST_RANDOM_STATE

    time_rows: list[dict[str, Any]] = []
    case_rows: list[dict[str, Any]] = []
    reference_rows: list[dict[str, Any]] = []

    for position, case_row in unit_cases.iterrows():
        case_uid = str(
            case_row["case_uid"]
        )
        case_type = str(
            case_row["pilot_case_type"]
        )

        arrays = load_case_arrays(
            case_row
        )
        time_columns = arrays[
            "time_columns"
        ]
        pilot_time_cols = [
            str(value)
            for value in time_columns
        ]
        formal_unit_time_cols = [
            str(value)
            for value in time_cols
        ]

        # Formal Stage-4 tables have the maximum time width of the entire
        # year-region unit. Each NetCDF patch and benchmark parcel keeps only
        # its own available prefix t1..tN. Compare the pilot list with the
        # matching formal prefix rather than with the full unit list.
        if len(pilot_time_cols) > len(
            formal_unit_time_cols
        ):
            raise AssertionError(
                f"{case_uid}: pilot time count "
                f"{len(pilot_time_cols)} exceeds formal unit "
                f"count {len(formal_unit_time_cols)}"
            )

        expected_prefix = formal_unit_time_cols[
            : len(pilot_time_cols)
        ]
        if pilot_time_cols != expected_prefix:
            raise AssertionError(
                f"{case_uid}: pilot time columns are not the "
                "formal unit prefix; "
                f"pilot={pilot_time_cols[:3]}...{pilot_time_cols[-3:]}, "
                f"formal_prefix="
                f"{expected_prefix[:3]}...{expected_prefix[-3:]}"
            )

        case_time_cols = pilot_time_cols

        if int(case_row["time_count"]) != len(
            case_time_cols
        ):
            raise AssertionError(
                f"{case_uid}: manifest time_count="
                f"{case_row['time_count']} but NPZ has "
                f"{len(case_time_cols)}"
            )

        case_time_gt = (
            all_time_gt[
                all_time_gt["case_uid"]
                .astype(str)
                .eq(case_uid)
            ]
            .sort_values(
                "t_index_zero_based"
            )
            .reset_index(drop=True)
        )
        if len(case_time_gt) != len(
            case_time_cols
        ):
            raise AssertionError(
                f"{case_uid}: time GT rows="
                f"{len(case_time_gt)}, expected="
                f"{len(case_time_cols)}"
            )

        if not np.array_equal(
            case_time_gt[
                "injection_time_gt"
            ].astype(bool).to_numpy(),
            arrays["injection_time_gt"],
        ):
            raise AssertionError(
                f"{case_uid}: injection GT mismatch"
            )
        if not np.array_equal(
            case_time_gt[
                "parcel_time_gt"
            ].astype(bool).to_numpy(),
            arrays["parcel_time_gt"],
        ):
            raise AssertionError(
                f"{case_uid}: parcel GT mismatch"
            )

        formal_rows = formal_target_rows[
            case_uid
        ]
        mean_target = mean_target_rows[
            case_uid
        ]

        clean_aggregate_curves, clean_match = (
            aggregate_target_and_match(
                ndvi=arrays["clean_ndvi"],
                center_mask=arrays[
                    "center_mask"
                ],
                boundary_mask=arrays[
                    "boundary_mask"
                ],
                formal_rows=formal_rows,
                formal_modes=formal_modes,
                time_cols=case_time_cols,
                case_uid=case_uid,
            )
        )

        injected_aggregate_curves = {
            "center": aggregate_curve(
                arrays["injected_ndvi"],
                arrays["center_mask"],
                formal_modes["center"],
            ),
            "boundary": aggregate_curve(
                arrays["injected_ndvi"],
                arrays["boundary_mask"],
                formal_modes["boundary"],
            ),
            "all": aggregate_curve(
                arrays["injected_ndvi"],
                np.ones(
                    arrays[
                        "injected_ndvi"
                    ].shape[0],
                    dtype=bool,
                ),
                formal_modes["all"],
            ),
        }

        # MeanSTD and MedianMAD share the formal center-MEAN target curve.
        clean_center_mean = aggregate_curve(
            arrays["clean_ndvi"],
            arrays["center_mask"],
            "mean",
        )
        injected_center_mean = aggregate_curve(
            arrays["injected_ndvi"],
            arrays["center_mask"],
            "mean",
        )

        formal_mean_curve = mean_target[
            case_time_cols
        ].to_numpy(
            dtype=np.float64,
            copy=True,
        )
        if not np.allclose(
            clean_center_mean,
            formal_mean_curve,
            rtol=AGGREGATE_MATCH_RTOL,
            atol=AGGREGATE_MATCH_ATOL,
            equal_nan=True,
        ):
            comparable = (
                np.isfinite(
                    clean_center_mean
                )
                & np.isfinite(
                    formal_mean_curve
                )
            )
            maximum = (
                float(
                    np.abs(
                        clean_center_mean[
                            comparable
                        ]
                        - formal_mean_curve[
                            comparable
                        ]
                    ).max()
                )
                if comparable.any()
                else 0.0
            )
            raise AssertionError(
                f"{case_uid}: clean center mean does not "
                f"match formal mean Stage-4 row; "
                f"max_diff={maximum}"
            )

        # ------------------------------------------------------------------
        # Method 1: MeanSTD
        # ------------------------------------------------------------------
        meanstd_reference = (
            build_external_parcel_reference(
                formal_mean_center=(
                    formal_mean_center
                ),
                target_row=mean_target,
                time_cols=case_time_cols,
                method="MeanSTD",
            )
        )

        meanstd_clean_pixel = (
            compute_own_center_pixel_result(
                ndvi=arrays["clean_ndvi"],
                center_mask=arrays[
                    "center_mask"
                ],
                boundary_mask=arrays[
                    "boundary_mask"
                ],
                method="MeanSTD",
            )
        )
        meanstd_injected_pixel = (
            compute_own_center_pixel_result(
                ndvi=arrays[
                    "injected_ndvi"
                ],
                center_mask=arrays[
                    "center_mask"
                ],
                boundary_mask=arrays[
                    "boundary_mask"
                ],
                method="MeanSTD",
            )
        )
        meanstd_clean_parcel = (
            compute_external_parcel_prediction(
                target_curve=(
                    clean_center_mean
                ),
                reference=meanstd_reference,
            )
        )
        meanstd_injected_parcel = (
            compute_external_parcel_prediction(
                target_curve=(
                    injected_center_mean
                ),
                reference=meanstd_reference,
            )
        )
        meanstd_clean = (
            standardize_pixel_method_result(
                pixel_result=(
                    meanstd_clean_pixel
                ),
                parcel_result=(
                    meanstd_clean_parcel
                ),
            )
        )
        meanstd_injected = (
            standardize_pixel_method_result(
                pixel_result=(
                    meanstd_injected_pixel
                ),
                parcel_result=(
                    meanstd_injected_parcel
                ),
            )
        )

        # ------------------------------------------------------------------
        # Method 2: MedianMAD
        # ------------------------------------------------------------------
        medianmad_reference = (
            build_external_parcel_reference(
                formal_mean_center=(
                    formal_mean_center
                ),
                target_row=mean_target,
                time_cols=case_time_cols,
                method="MedianMAD",
            )
        )

        medianmad_clean_pixel = (
            compute_own_center_pixel_result(
                ndvi=arrays["clean_ndvi"],
                center_mask=arrays[
                    "center_mask"
                ],
                boundary_mask=arrays[
                    "boundary_mask"
                ],
                method="MedianMAD",
            )
        )
        medianmad_injected_pixel = (
            compute_own_center_pixel_result(
                ndvi=arrays[
                    "injected_ndvi"
                ],
                center_mask=arrays[
                    "center_mask"
                ],
                boundary_mask=arrays[
                    "boundary_mask"
                ],
                method="MedianMAD",
            )
        )
        medianmad_clean_parcel = (
            compute_external_parcel_prediction(
                target_curve=(
                    clean_center_mean
                ),
                reference=(
                    medianmad_reference
                ),
            )
        )
        medianmad_injected_parcel = (
            compute_external_parcel_prediction(
                target_curve=(
                    injected_center_mean
                ),
                reference=(
                    medianmad_reference
                ),
            )
        )
        medianmad_clean = (
            standardize_pixel_method_result(
                pixel_result=(
                    medianmad_clean_pixel
                ),
                parcel_result=(
                    medianmad_clean_parcel
                ),
            )
        )
        medianmad_injected = (
            standardize_pixel_method_result(
                pixel_result=(
                    medianmad_injected_pixel
                ),
                parcel_result=(
                    medianmad_injected_parcel
                ),
            )
        )

        # ------------------------------------------------------------------
        # Method 3: ParcelMeanSTD
        # ------------------------------------------------------------------
        parcel_ref_stats, parcel_ref_arrays = (
            build_target_parcelmeanstd_reference(
                formal_center=formal_center,
                target_row=formal_rows[
                    "center"
                ],
                time_cols=case_time_cols,
            )
        )

        parcel_clean_records: dict[
            str,
            pd.DataFrame,
        ] = {}
        parcel_injected_records: dict[
            str,
            pd.DataFrame,
        ] = {}

        crop_id = formal_rows[
            "center"
        ]["crop_id"]

        for zone in ZONE_ORDER:
            clean_df = make_formal_aggregate_row(
                target_formal_row=(
                    formal_rows[zone]
                ),
                crop_id=crop_id,
                curve=clean_aggregate_curves[
                    zone
                ],
                time_cols=case_time_cols,
            )
            injected_df = (
                make_formal_aggregate_row(
                    target_formal_row=(
                        formal_rows[zone]
                    ),
                    crop_id=crop_id,
                    curve=(
                        injected_aggregate_curves[
                            zone
                        ]
                    ),
                    time_cols=case_time_cols,
                )
            )

            parcel_clean_records[zone] = (
                additional.long_predict_meanstd(
                    clean_df,
                    case_time_cols,
                    parcel_ref_stats,
                    k=K,
                    zone_name=zone,
                )
            )
            parcel_injected_records[zone] = (
                additional.long_predict_meanstd(
                    injected_df,
                    case_time_cols,
                    parcel_ref_stats,
                    k=K,
                    zone_name=zone,
                )
            )

        parcelmeanstd_clean = (
            extract_additional_prediction(
                records_by_zone=(
                    parcel_clean_records
                ),
                time_cols=case_time_cols,
                method="ParcelMeanSTD",
            )
        )
        parcelmeanstd_injected = (
            extract_additional_prediction(
                records_by_zone=(
                    parcel_injected_records
                ),
                time_cols=case_time_cols,
                method="ParcelMeanSTD",
            )
        )

        if not np.allclose(
            parcelmeanstd_clean[
                "reference_location"
            ],
            parcel_ref_arrays[
                "location"
            ],
            equal_nan=True,
        ):
            raise AssertionError(
                f"{case_uid}: ParcelMeanSTD reference "
                "location mismatch"
            )
        if not np.allclose(
            parcelmeanstd_clean[
                "reference_scale"
            ],
            parcel_ref_arrays["scale"],
            equal_nan=True,
        ):
            raise AssertionError(
                f"{case_uid}: ParcelMeanSTD reference "
                "scale mismatch"
            )
        if not np.array_equal(
            parcelmeanstd_clean[
                "reference_count"
            ],
            parcel_ref_arrays["count"],
        ):
            raise AssertionError(
                f"{case_uid}: ParcelMeanSTD reference "
                "count mismatch"
            )

        # ------------------------------------------------------------------
        # Method 4: IForestTime
        # ------------------------------------------------------------------
        iforest_train_count = (
            build_iforest_train_count_vector(
                model_summary=(
                    iforest_summary
                ),
                crop_id=crop_id,
                time_cols=case_time_cols,
            )
        )

        iforest_clean_records: dict[
            str,
            pd.DataFrame,
        ] = {}
        iforest_injected_records: dict[
            str,
            pd.DataFrame,
        ] = {}

        for zone in ZONE_ORDER:
            clean_df = make_formal_aggregate_row(
                target_formal_row=(
                    formal_rows[zone]
                ),
                crop_id=crop_id,
                curve=clean_aggregate_curves[
                    zone
                ],
                time_cols=case_time_cols,
            )
            injected_df = (
                make_formal_aggregate_row(
                    target_formal_row=(
                        formal_rows[zone]
                    ),
                    crop_id=crop_id,
                    curve=(
                        injected_aggregate_curves[
                            zone
                        ]
                    ),
                    time_cols=case_time_cols,
                )
            )

            iforest_clean_records[zone] = (
                additional.long_predict_iforest(
                    clean_df,
                    case_time_cols,
                    iforest_models,
                    zone_name=zone,
                )
            )
            iforest_injected_records[zone] = (
                additional.long_predict_iforest(
                    injected_df,
                    case_time_cols,
                    iforest_models,
                    zone_name=zone,
                )
            )

        iforest_clean = (
            extract_additional_prediction(
                records_by_zone=(
                    iforest_clean_records
                ),
                time_cols=case_time_cols,
                method="IForestTime",
                iforest_n_train=(
                    iforest_train_count
                ),
            )
        )
        iforest_injected = (
            extract_additional_prediction(
                records_by_zone=(
                    iforest_injected_records
                ),
                time_cols=case_time_cols,
                method="IForestTime",
                iforest_n_train=(
                    iforest_train_count
                ),
            )
        )

        method_outputs = {
            "MeanSTD": (
                meanstd_clean,
                meanstd_injected,
                "same_crop_leave_one_out_mean_std_min3",
                "pixel=own_center_mean_std;parcel=center_mean",
            ),
            "MedianMAD": (
                medianmad_clean,
                medianmad_injected,
                "same_crop_leave_one_out_median_mad_min3",
                "pixel=own_center_median_mad;parcel=center_mean",
            ),
            "ParcelMeanSTD": (
                parcelmeanstd_clean,
                parcelmeanstd_injected,
                "same_crop_core_leave_one_out_mean_std_min5_fallback_all",
                (
                    f"center={formal_modes['center']};"
                    f"boundary={formal_modes['boundary']};"
                    f"all={formal_modes['all']}"
                ),
            ),
            "IForestTime": (
                iforest_clean,
                iforest_injected,
                "same_crop_core_by_time_isolation_forest",
                (
                    f"center={formal_modes['center']};"
                    f"boundary={formal_modes['boundary']};"
                    f"all={formal_modes['all']}"
                ),
            ),
        }

        for method, (
            clean_result,
            injected_result,
            reference_mode,
            aggregate_mode,
        ) in method_outputs.items():
            mask_path, mask_hash = (
                save_prediction_mask(
                    unit_mask_dir=unit_mask_dir,
                    case_row=case_row,
                    method=method,
                    arrays=arrays,
                    clean_result=clean_result,
                    injected_result=(
                        injected_result
                    ),
                    reference_mode=(
                        reference_mode
                    ),
                    aggregate_mode=(
                        aggregate_mode
                    ),
                )
            )

            append_time_rows(
                time_rows,
                case_row=case_row,
                method=method,
                clean_result=clean_result,
                injected_result=(
                    injected_result
                ),
                time_columns=time_columns,
                injection_time_gt=arrays[
                    "injection_time_gt"
                ],
                parcel_time_gt=arrays[
                    "parcel_time_gt"
                ],
                reference_mode=reference_mode,
                aggregate_mode=aggregate_mode,
            )

            case_rows.append(
                build_case_summary_row(
                    case_row=case_row,
                    method=method,
                    clean_result=clean_result,
                    injected_result=(
                        injected_result
                    ),
                    injection_time_gt=arrays[
                        "injection_time_gt"
                    ],
                    parcel_time_gt=arrays[
                        "parcel_time_gt"
                    ],
                    mask_path=mask_path,
                    mask_sha256=mask_hash,
                    reference_mode=(
                        reference_mode
                    ),
                    aggregate_mode=(
                        aggregate_mode
                    ),
                )
            )

            for time_index, time_column in enumerate(
                time_columns
            ):
                reference_rows.append(
                    {
                        "year": year,
                        "region": region,
                        "experiment_id": (
                            unit_name
                        ),
                        "case_uid": case_uid,
                        "parcel_uid": str(
                            case_row[
                                "parcel_uid"
                            ]
                        ),
                        "method": method,
                        "time_column": str(
                            time_column
                        ),
                        "t_index_zero_based": (
                            time_index
                        ),
                        "reference_mode": (
                            reference_mode
                        ),
                        "reference_location": float(
                            clean_result[
                                "reference_location"
                            ][time_index]
                        ),
                        "reference_scale": float(
                            clean_result[
                                "reference_scale"
                            ][time_index]
                        ),
                        "reference_count": int(
                            clean_result[
                                "reference_count"
                            ][time_index]
                        ),
                        "clean_prediction_valid": bool(
                            clean_result[
                                "prediction_valid"
                            ][time_index]
                        ),
                        "injected_prediction_valid": bool(
                            injected_result[
                                "prediction_valid"
                            ][time_index]
                        ),
                        "clean_formal_center_match_max_diff": float(
                            clean_match[
                                "center"
                            ]
                        ),
                        "clean_formal_boundary_match_max_diff": float(
                            clean_match[
                                "boundary"
                            ]
                        ),
                        "clean_formal_all_match_max_diff": float(
                            clean_match["all"]
                        ),
                        "reference_fitted_from_injected": False,
                    }
                )

        print(
            f"[{unit_name}] "
            f"[{position + 1:03d}/"
            f"{EXPECTED_CASES_PER_UNIT:03d}] "
            f"{case_type:16s} "
            f"{case_uid}"
        )

        del arrays
        gc.collect()

    unit_time = pd.DataFrame(time_rows)
    unit_case = pd.DataFrame(case_rows)
    unit_reference = pd.DataFrame(
        reference_rows
    )

    expected_case_rows = (
        EXPECTED_CASES_PER_UNIT
        * len(METHODS)
    )
    expected_time_rows = int(
        unit_cases["time_count"].sum()
    ) * len(METHODS)

    if len(unit_case) != expected_case_rows:
        raise AssertionError(
            f"{unit_name}: case rows="
            f"{len(unit_case)}, expected="
            f"{expected_case_rows}"
        )
    if len(unit_time) != expected_time_rows:
        raise AssertionError(
            f"{unit_name}: time rows="
            f"{len(unit_time)}, expected="
            f"{expected_time_rows}"
        )
    if len(unit_reference) != expected_time_rows:
        raise AssertionError(
            f"{unit_name}: reference rows="
            f"{len(unit_reference)}, expected="
            f"{expected_time_rows}"
        )

    method_case_counts = (
        unit_case["method"]
        .value_counts()
        .to_dict()
    )
    if method_case_counts != {
        method: EXPECTED_CASES_PER_UNIT
        for method in METHODS
    }:
        raise AssertionError(
            f"{unit_name}: method case counts="
            f"{method_case_counts}"
        )

    # Every event window was selected to contain valid center observations.
    event_rows = unit_time[
        unit_time["injection_time_gt"]
        .astype(bool)
    ]
    if not event_rows[
        "clean_parcel_prediction_valid"
    ].all():
        bad = event_rows.loc[
            ~event_rows[
                "clean_parcel_prediction_valid"
            ],
            [
                "method",
                "case_uid",
                "time_column",
            ],
        ]
        raise AssertionError(
            f"{unit_name}: invalid clean event predictions:\n"
            f"{bad.to_string(index=False)}"
        )
    if not event_rows[
        "injected_parcel_prediction_valid"
    ].all():
        bad = event_rows.loc[
            ~event_rows[
                "injected_parcel_prediction_valid"
            ],
            [
                "method",
                "case_uid",
                "time_column",
            ],
        ]
        raise AssertionError(
            f"{unit_name}: invalid injected event predictions:\n"
            f"{bad.to_string(index=False)}"
        )

    save_dataframe_npy(
        unit_time,
        paths["time"],
    )
    save_dataframe_npy(
        unit_case,
        paths["case"],
    )
    save_dataframe_npy(
        unit_reference,
        paths["reference"],
    )
    save_dataframe_npy(
        iforest_summary,
        paths["iforest"],
    )

    expected_mask_files = (
        EXPECTED_CASES_PER_UNIT
        * len(METHODS)
    )
    actual_mask_files = len(
        list(
            unit_mask_dir.glob(
                "*.npz"
            )
        )
    )

    if actual_mask_files != (
        expected_mask_files
    ):
        raise AssertionError(
            f"{unit_name}: prediction masks="
            f"{actual_mask_files}, expected="
            f"{expected_mask_files}"
        )

    unit_manifest = {
        "status": "passed",
        "created_at": datetime.now().isoformat(
            timespec="seconds"
        ),
        "unit": unit_name,
        "year": year,
        "region": region,
        "experiment_dir": str(
            experiment_dir
        ),
        "benchmark_case_count": int(
            len(unit_cases)
        ),
        "case_index_sha256": (
            case_index_sha256
        ),
        "independent_audit_sha256": (
            independent_audit_sha256
        ),
        "preflight_sha256": (
            preflight_sha256
        ),
        "method_case_count": (
            method_case_counts
        ),
        "time_row_count": int(
            len(unit_time)
        ),
        "case_row_count": int(
            len(unit_case)
        ),
        "reference_row_count": int(
            len(unit_reference)
        ),
        "iforest_model_summary_rows": int(
            len(iforest_summary)
        ),
        "iforest_model_count": int(
            len(iforest_models)
        ),
        "target_crop_count": int(
            len(target_crops)
        ),
        "formal_paths": {
            **{
                key: str(value)
                for key, value in formal_paths.items()
            },
            "exact_mean_center": str(
                exact_mean_path
            ),
        },
        "formal_path_hashes": {
            **{
                key: (
                    sha256_file(Path(value))
                    if value
                    else ""
                )
                for key, value in formal_paths.items()
            },
            "exact_mean_center": (
                sha256_file(
                    exact_mean_path
                )
            ),
        },
        "formal_aggregate_modes": (
            formal_modes
        ),
        "prediction_mask_files": int(
            len(
                list(
                    unit_mask_dir.glob(
                        "*.npz"
                    )
                )
            )
        ),
        "clean_evaluable_time_rows": int(
            unit_time[
                "clean_parcel_prediction_valid"
            ].sum()
        ),
        "injected_evaluable_time_rows": int(
            unit_time[
                "injected_parcel_prediction_valid"
            ].sum()
        ),
        "positive_gt_at_invalid_injected_rows": int(
            (
                unit_time[
                    "parcel_time_gt"
                ].astype(bool)
                & ~unit_time[
                    "injected_parcel_prediction_valid"
                ].astype(bool)
            ).sum()
        ),
        "output_hashes": {
            "time": sha256_file(
                paths["time"]
            ),
            "case": sha256_file(
                paths["case"]
            ),
            "reference": sha256_file(
                paths["reference"]
            ),
            "iforest": sha256_file(
                paths["iforest"]
            ),
        },
    }

    paths["manifest"].write_text(
        json.dumps(
            unit_manifest,
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    del (
        formal_center,
        formal_boundary,
        formal_all,
        formal_mean_center,
        iforest_models,
        tables,
    )
    gc.collect()

    print(
        f"[{unit_name}] UNIT CHECKPOINT PASSED"
    )

    return (
        unit_time,
        unit_case,
        unit_reference,
        iforest_summary,
        unit_manifest,
    )


# =============================================================================
# Main
# =============================================================================
def main() -> None:
    print("=" * 120)
    print(
        "STAGE 16C — RUN FOUR FORMAL BASELINES "
        "ON FULL 576-CASE BENCHMARK"
    )
    print("=" * 120)
    print(f"Project root       : {PROJECT_ROOT}")
    print(f"Benchmark directory: {BENCHMARK_DIR}")
    print(f"Preflight manifest : {PREFLIGHT_MANIFEST_PATH}")
    print(f"Result directory   : {RESULT_DIR}")
    print(f"Methods            : {METHODS}")
    print(f"K                  : {K}")
    print(f"Tau                : {TAU}")
    print(f"IForest contam.    : {IFOREST_CONTAMINATION}")
    print(f"IForest seed       : {IFOREST_RANDOM_STATE}")
    print(f"Force final        : {FORCE_FINAL}")
    print(f"Force units        : {sorted(FORCE_UNITS)}")
    print("=" * 120)

    for path in (
        CASE_INDEX_PATH,
        TIME_GT_PATH,
        EVENT_GT_PATH,
        GENERATION_AUDIT_PATH,
        INDEPENDENT_AUDIT_PATH,
        PREFLIGHT_MANIFEST_PATH,
        BA_AUDIT_PATH,
    ):
        require_path(path)

    source_hashes = verify_source_hashes()

    generation_audit = json.loads(
        GENERATION_AUDIT_PATH.read_text(
            encoding="utf-8"
        )
    )

    if generation_audit.get(
        "status"
    ) != "passed":
        raise AssertionError(
            "Stage-15e generation audit did not pass."
        )

    independent_audit = json.loads(
        INDEPENDENT_AUDIT_PATH.read_text(
            encoding="utf-8"
        )
    )

    if independent_audit.get(
        "status"
    ) != "passed":
        raise AssertionError(
            "Stage-15f independent audit did not pass."
        )

    if not bool(
        independent_audit.get(
            "independent_audit_completed",
            False,
        )
    ):
        raise AssertionError(
            "Stage-15f independent audit is not marked complete."
        )

    independent_counts = (
        independent_audit.get(
            "counts",
            {}
        )
    )

    if int(
        independent_counts.get(
            "audited_cases",
            -1,
        )
    ) != EXPECTED_CASES:
        raise AssertionError(
            "Independent audited-case count is not 576."
        )

    if int(
        independent_counts.get(
            "failed_cases",
            -1,
        )
    ) != 0:
        raise AssertionError(
            "Independent audit contains failed cases."
        )

    ba_audit = json.loads(
        BA_AUDIT_PATH.read_text(
            encoding="utf-8"
        )
    )

    if ba_audit.get(
        "status"
    ) != "passed":
        raise AssertionError(
            "Stage-16b BA-PRPAD run audit did not pass."
        )

    if int(
        ba_audit.get(
            "case_rows",
            -1,
        )
    ) != EXPECTED_CASES:
        raise AssertionError(
            "Stage-16b BA-PRPAD case count is not 576."
        )

    if int(
        ba_audit.get(
            "failed_audit_rows",
            -1,
        )
    ) != 0:
        raise AssertionError(
            "Stage-16b BA-PRPAD run audit contains failures."
        )

    preflight = json.loads(
        PREFLIGHT_MANIFEST_PATH.read_text(
            encoding="utf-8"
        )
    )
    if preflight.get("status") != "passed":
        raise AssertionError(
            "Stage-16a five-method preflight did not pass."
        )
    if int(
        preflight.get(
            "case_support_rows",
            -1,
        )
    ) != EXPECTED_CASES:
        raise AssertionError(
            "Stage-16a preflight case-support count is not 576."
        )
    if int(
        preflight.get(
            "unit_count",
            -1,
        )
    ) != 6:
        raise AssertionError(
            "Stage-16a preflight unit count is not 6."
        )

    final_outputs = (
        TIME_NPY,
        TIME_CSV,
        CASE_NPY,
        CASE_CSV,
        REFERENCE_NPY,
        REFERENCE_CSV,
        IFOREST_NPY,
        IFOREST_CSV,
        RAW_METRICS_NPY,
        RAW_METRICS_CSV,
        RUN_AUDIT_NPY,
        RUN_AUDIT_CSV,
        RUN_AUDIT_JSON,
    )
    existing_final = [
        path
        for path in final_outputs
        if path.exists()
    ]
    if existing_final and not FORCE_FINAL:
        raise FileExistsError(
            "Final four-baseline outputs already exist. "
            "Do not delete unit checkpoints. Move only the final "
            "output files aside before rebuilding the combined result:\n"
            + "\n".join(
                str(path)
                for path in existing_final
            )
        )
    if FORCE_FINAL:
        for path in existing_final:
            path.unlink()

    RESULT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )
    UNIT_ROOT.mkdir(
        parents=True,
        exist_ok=True,
    )
    MASK_ROOT.mkdir(
        parents=True,
        exist_ok=True,
    )

    cases = read_table(
        CASE_INDEX_PATH
    )
    time_gt = read_table(
        TIME_GT_PATH
    )
    events = read_table(
        EVENT_GT_PATH
    )

    require_columns(
        cases,
        {
            "year",
            "region",
            "file",
            "parcel_id",
            "crop_label",
            "parcel_uid",
            "case_uid",
            "pilot_case_type",
            "case_type",
            "clean_case_path",
            "clean_case_sha256",
            "injected_case_path",
            "injected_case_sha256",
            "time_count",
        },
        "full benchmark cases",
    )
    require_columns(
        time_gt,
        {
            "case_uid",
            "t_index_zero_based",
            "time_column",
            "injection_time_gt",
            "parcel_time_gt",
        },
        "full benchmark parcel-time GT",
    )

    if len(cases) != EXPECTED_CASES:
        raise AssertionError(
            f"Benchmark cases={len(cases)}, "
            f"expected={EXPECTED_CASES}"
        )

    if len(time_gt) != (
        EXPECTED_TIME_ROWS_PER_METHOD
    ):
        raise AssertionError(
            f"Time-GT rows={len(time_gt)}, "
            f"expected={EXPECTED_TIME_ROWS_PER_METHOD}"
        )

    if len(events) != EXPECTED_CASES:
        raise AssertionError(
            f"Event rows={len(events)}, "
            f"expected={EXPECTED_CASES}"
        )

    if cases["case_uid"].nunique() != (
        EXPECTED_CASES
    ):
        raise AssertionError(
            "Benchmark case_uid is not unique."
        )

    if cases["parcel_uid"].nunique() != (
        EXPECTED_CASES
    ):
        raise AssertionError(
            "Benchmark parcel_uid is not unique."
        )

    case_type_counts = (
        cases[
            "case_type"
        ].value_counts()
    )

    for case_type in (
        "core_level_shift",
        "boundary_only",
        "clean_control",
    ):
        if int(
            case_type_counts.get(
                case_type,
                0,
            )
        ) != EXPECTED_CASES_PER_TYPE:
            raise AssertionError(
                f"{case_type} count differs from "
                f"{EXPECTED_CASES_PER_TYPE}."
            )

    case_index_sha256 = sha256_file(
        CASE_INDEX_PATH
    )
    independent_audit_sha256 = sha256_file(
        INDEPENDENT_AUDIT_PATH
    )
    preflight_sha256 = sha256_file(
        PREFLIGHT_MANIFEST_PATH
    )

    all_unit_time: list[pd.DataFrame] = []
    all_unit_case: list[pd.DataFrame] = []
    all_unit_reference: list[pd.DataFrame] = []
    all_unit_iforest: list[pd.DataFrame] = []
    unit_manifests: list[dict[str, Any]] = []

    for year, region in UNITS:
        (
            unit_time,
            unit_case,
            unit_reference,
            unit_iforest,
            unit_manifest,
        ) = run_unit(
            year=year,
            region=region,
            all_cases=cases,
            all_time_gt=time_gt,
            case_index_sha256=(
                case_index_sha256
            ),
            independent_audit_sha256=(
                independent_audit_sha256
            ),
            preflight_sha256=(
                preflight_sha256
            ),
        )
        all_unit_time.append(
            unit_time
        )
        all_unit_case.append(
            unit_case
        )
        all_unit_reference.append(
            unit_reference
        )
        all_unit_iforest.append(
            unit_iforest
        )
        unit_manifests.append(
            unit_manifest
        )

    time_predictions = pd.concat(
        all_unit_time,
        ignore_index=True,
    )
    case_summary = pd.concat(
        all_unit_case,
        ignore_index=True,
    )
    reference_audit = pd.concat(
        all_unit_reference,
        ignore_index=True,
    )
    iforest_summary = pd.concat(
        all_unit_iforest,
        ignore_index=True,
    )

    time_predictions = (
        time_predictions.sort_values(
            [
                "method",
                "year",
                "region",
                "pilot_case_type",
                "case_uid",
                "t_index_zero_based",
            ]
        ).reset_index(drop=True)
    )
    case_summary = case_summary.sort_values(
        [
            "method",
            "year",
            "region",
            "pilot_case_type",
            "case_uid",
        ]
    ).reset_index(drop=True)
    reference_audit = (
        reference_audit.sort_values(
            [
                "method",
                "year",
                "region",
                "case_uid",
                "t_index_zero_based",
            ]
        ).reset_index(drop=True)
    )
    iforest_summary = (
        iforest_summary.sort_values(
            [
                "year",
                "region",
                "crop_id",
                "time",
            ]
        ).reset_index(drop=True)
    )

    expected_time_per_method = int(
        cases["time_count"].sum()
    )

    if expected_time_per_method != (
        EXPECTED_TIME_ROWS_PER_METHOD
    ):
        raise AssertionError(
            f"Computed time rows per method="
            f"{expected_time_per_method}, "
            f"expected={EXPECTED_TIME_ROWS_PER_METHOD}"
        )
    expected_time_total = (
        expected_time_per_method
        * len(METHODS)
    )
    expected_case_total = (
        len(cases)
        * len(METHODS)
    )

    if len(time_predictions) != expected_time_total:
        raise AssertionError(
            f"Combined time rows="
            f"{len(time_predictions)}, "
            f"expected={expected_time_total}"
        )
    if len(case_summary) != expected_case_total:
        raise AssertionError(
            f"Combined case rows="
            f"{len(case_summary)}, "
            f"expected={expected_case_total}"
        )
    if len(reference_audit) != expected_time_total:
        raise AssertionError(
            f"Combined reference rows="
            f"{len(reference_audit)}, "
            f"expected={expected_time_total}"
        )

    method_case_counts = (
        case_summary["method"]
        .value_counts()
        .to_dict()
    )
    expected_method_case_counts = {
        method: EXPECTED_CASES
        for method in METHODS
    }
    if method_case_counts != (
        expected_method_case_counts
    ):
        raise AssertionError(
            f"Method case counts="
            f"{method_case_counts}"
        )

    method_time_counts = (
        time_predictions["method"]
        .value_counts()
        .to_dict()
    )
    expected_method_time_counts = {
        method: expected_time_per_method
        for method in METHODS
    }
    if method_time_counts != (
        expected_method_time_counts
    ):
        raise AssertionError(
            f"Method time counts="
            f"{method_time_counts}"
        )

    # Paired-transition closure for every method/case.
    transition_sum = (
        case_summary[
            [
                "paired_event_zero_to_one",
                "paired_event_one_to_one",
                "paired_event_zero_to_zero",
                "paired_event_one_to_zero",
            ]
        ].sum(axis=1)
    )
    if not np.array_equal(
        transition_sum.to_numpy(
            dtype=np.int64
        ),
        case_summary[
            "event_time_count"
        ].to_numpy(dtype=np.int64),
    ):
        bad = case_summary.loc[
            transition_sum
            != case_summary[
                "event_time_count"
            ],
            [
                "method",
                "case_uid",
                "event_time_count",
                "paired_event_zero_to_one",
                "paired_event_one_to_one",
                "paired_event_zero_to_zero",
                "paired_event_one_to_zero",
            ],
        ]
        raise AssertionError(
            "Paired-transition closure failed:\n"
            + bad.to_string(index=False)
        )

    positive_parcel_gt = (
        time_predictions[
            "parcel_time_gt"
        ].astype(bool)
    )
    positive_injection_gt = (
        time_predictions[
            "injection_time_gt"
        ].astype(bool)
    )
    injected_valid = (
        time_predictions[
            "injected_parcel_prediction_valid"
        ].astype(bool)
    )
    clean_valid = (
        time_predictions[
            "clean_parcel_prediction_valid"
        ].astype(bool)
    )

    positive_gt_invalid_injected = int(
        (
            positive_parcel_gt
            & ~injected_valid
        ).sum()
    )
    injection_gt_invalid_injected = int(
        (
            positive_injection_gt
            & ~injected_valid
        ).sum()
    )
    injection_gt_invalid_clean = int(
        (
            positive_injection_gt
            & ~clean_valid
        ).sum()
    )

    if positive_gt_invalid_injected:
        raise AssertionError(
            "Positive parcel GT at invalid injected predictions: "
            f"{positive_gt_invalid_injected}"
        )

    if injection_gt_invalid_injected:
        raise AssertionError(
            "Injection GT at invalid injected predictions: "
            f"{injection_gt_invalid_injected}"
        )

    if injection_gt_invalid_clean:
        raise AssertionError(
            "Injection GT at invalid clean predictions: "
            f"{injection_gt_invalid_clean}"
        )

    raw_metrics = build_raw_metrics(
        time_predictions
    )

    save_dataframe_npy(
        time_predictions,
        TIME_NPY,
    )
    time_predictions.to_csv(
        TIME_CSV,
        index=False,
        encoding="utf-8-sig",
    )

    save_dataframe_npy(
        case_summary,
        CASE_NPY,
    )
    case_summary.to_csv(
        CASE_CSV,
        index=False,
        encoding="utf-8-sig",
    )

    save_dataframe_npy(
        reference_audit,
        REFERENCE_NPY,
    )
    reference_audit.to_csv(
        REFERENCE_CSV,
        index=False,
        encoding="utf-8-sig",
    )

    save_dataframe_npy(
        iforest_summary,
        IFOREST_NPY,
    )
    iforest_summary.to_csv(
        IFOREST_CSV,
        index=False,
        encoding="utf-8-sig",
    )

    save_dataframe_npy(
        raw_metrics,
        RAW_METRICS_NPY,
    )
    raw_metrics.to_csv(
        RAW_METRICS_CSV,
        index=False,
        encoding="utf-8-sig",
    )

    run_audit_rows: list[
        dict[str, Any]
    ] = []
    for method in METHODS:
        method_time = time_predictions[
            time_predictions["method"].eq(
                method
            )
        ]
        method_case = case_summary[
            case_summary["method"].eq(
                method
            )
        ]
        event_time = method_time[
            method_time[
                "injection_time_gt"
            ].astype(bool)
        ]
        run_audit_rows.append(
            {
                "method": method,
                "case_rows": int(
                    len(method_case)
                ),
                "time_rows": int(
                    len(method_time)
                ),
                "event_time_rows": int(
                    len(event_time)
                ),
                "clean_valid_event_predictions": int(
                    event_time[
                        "clean_parcel_prediction_valid"
                    ].sum()
                ),
                "injected_valid_event_predictions": int(
                    event_time[
                        "injected_parcel_prediction_valid"
                    ].sum()
                ),
                "core_event_time_detected": int(
                    event_time.loc[
                        event_time[
                            "pilot_case_type"
                        ].eq(
                            "core_level_shift"
                        ),
                        "injected_parcel_prediction",
                    ].astype(bool).sum()
                ),
                "boundary_incremental_zero_to_one": int(
                    method_case.loc[
                        method_case[
                            "pilot_case_type"
                        ].eq("boundary_only"),
                        "paired_event_zero_to_one",
                    ].sum()
                ),
                "reference_min_count": int(
                    method_time[
                        "reference_count"
                    ].min()
                ),
                "reference_max_count": int(
                    method_time[
                        "reference_count"
                    ].max()
                ),
                "clean_evaluable_time_rows": int(
                    method_time[
                        "clean_parcel_prediction_valid"
                    ].sum()
                ),
                "clean_invalid_time_rows": int(
                    (
                        ~method_time[
                            "clean_parcel_prediction_valid"
                        ].astype(bool)
                    ).sum()
                ),
                "injected_evaluable_time_rows": int(
                    method_time[
                        "injected_parcel_prediction_valid"
                    ].sum()
                ),
                "injected_invalid_time_rows": int(
                    (
                        ~method_time[
                            "injected_parcel_prediction_valid"
                        ].astype(bool)
                    ).sum()
                ),
                "positive_gt_at_invalid_injected_rows": int(
                    (
                        method_time[
                            "parcel_time_gt"
                        ].astype(bool)
                        & ~method_time[
                            "injected_parcel_prediction_valid"
                        ].astype(bool)
                    ).sum()
                ),
                "run_passed": True,
            }
        )

    run_audit = pd.DataFrame(
        run_audit_rows
    )
    save_dataframe_npy(
        run_audit,
        RUN_AUDIT_NPY,
    )
    run_audit.to_csv(
        RUN_AUDIT_CSV,
        index=False,
        encoding="utf-8-sig",
    )

    audit_payload = {
        "status": "passed",
        "created_at": datetime.now().isoformat(
            timespec="seconds"
        ),
        "project_root": str(
            PROJECT_ROOT
        ),
        "benchmark_directory": str(
            BENCHMARK_DIR
        ),
        "result_directory": str(
            RESULT_DIR
        ),
        "preflight_manifest": {
            "path": str(
                PREFLIGHT_MANIFEST_PATH
            ),
            "sha256": sha256_file(
                PREFLIGHT_MANIFEST_PATH
            ),
            "status": preflight.get(
                "status"
            ),
        },
        "generation_audit": {
            "path": str(
                GENERATION_AUDIT_PATH
            ),
            "sha256": sha256_file(
                GENERATION_AUDIT_PATH
            ),
            "status": generation_audit.get(
                "status"
            ),
        },
        "independent_benchmark_audit": {
            "path": str(
                INDEPENDENT_AUDIT_PATH
            ),
            "sha256": (
                independent_audit_sha256
            ),
            "status": independent_audit.get(
                "status"
            ),
            "audited_cases": (
                independent_counts.get(
                    "audited_cases"
                )
            ),
            "failed_cases": (
                independent_counts.get(
                    "failed_cases"
                )
            ),
        },
        "ba_prpad_run_audit": {
            "path": str(
                BA_AUDIT_PATH
            ),
            "sha256": sha256_file(
                BA_AUDIT_PATH
            ),
            "status": ba_audit.get(
                "status"
            ),
            "case_rows": ba_audit.get(
                "case_rows"
            ),
            "failed_audit_rows": ba_audit.get(
                "failed_audit_rows"
            ),
        },
        "source_hashes": source_hashes,
        "methods": list(METHODS),
        "parameters": {
            "k": K,
            "tau": TAU,
            "iforest_contamination": (
                IFOREST_CONTAMINATION
            ),
            "iforest_random_state": (
                IFOREST_RANDOM_STATE
            ),
            "meanstd_min_reference": 3,
            "medianmad_min_reference": 3,
            "parcelmeanstd_min_reference": (
                additional.MIN_REFERENCE_PARCELS
            ),
            "parcelmeanstd_epsilon": (
                additional.EPS
            ),
            "medianmad_robust_scale": (
                config.ROBUST_SCALE
            ),
            "minimum_std": (
                config.MIN_STD
            ),
        },
        "leakage_control": {
            "reference_source": (
                "original full year-region population"
            ),
            "injected_used_for_fit": False,
            "iforest_target_crop_subset_exactness": (
                "Crop-time models are independent; fitting only target "
                "crop groups gives the same fitted models as fitting all "
                "crop groups."
            ),
        },
        "case_count": int(
            len(cases)
        ),
        "expected_cases": (
            EXPECTED_CASES
        ),
        "event_table_rows": int(
            len(events)
        ),
        "time_rows_per_method": int(
            expected_time_per_method
        ),
        "total_time_rows": int(
            len(time_predictions)
        ),
        "total_case_rows": int(
            len(case_summary)
        ),
        "total_reference_rows": int(
            len(reference_audit)
        ),
        "method_case_counts": (
            method_case_counts
        ),
        "method_time_counts": (
            method_time_counts
        ),
        "unit_manifests": (
            unit_manifests
        ),
        "validity": {
            "clean_evaluable_time_rows": int(
                clean_valid.sum()
            ),
            "clean_invalid_time_rows": int(
                (
                    ~clean_valid
                ).sum()
            ),
            "injected_evaluable_time_rows": int(
                injected_valid.sum()
            ),
            "injected_invalid_time_rows": int(
                (
                    ~injected_valid
                ).sum()
            ),
            "positive_parcel_gt_at_invalid_injected_rows": (
                positive_gt_invalid_injected
            ),
            "injection_gt_at_invalid_injected_rows": (
                injection_gt_invalid_injected
            ),
            "injection_gt_at_invalid_clean_rows": (
                injection_gt_invalid_clean
            ),
            "raw_metrics_exclude_invalid_rows": True,
        },
        "ba_prpad_included_in_this_run": False,
        "five_method_comparison_built": False,
        "next_required_step": (
            "Independently audit all four-baseline outputs, then merge "
            "them with the passed BA-PRPAD outputs for the final "
            "five-method comparison."
        ),
        "output_hashes": {
            "time_predictions": (
                sha256_file(TIME_NPY)
            ),
            "case_summary": (
                sha256_file(CASE_NPY)
            ),
            "reference_audit": (
                sha256_file(
                    REFERENCE_NPY
                )
            ),
            "iforest_model_summary": (
                sha256_file(
                    IFOREST_NPY
                )
            ),
            "raw_metrics": (
                sha256_file(
                    RAW_METRICS_NPY
                )
            ),
            "run_audit": (
                sha256_file(
                    RUN_AUDIT_NPY
                )
            ),
        },
    }

    RUN_AUDIT_JSON.write_text(
        json.dumps(
            audit_payload,
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    print("\n" + "=" * 120)
    print(
        "STAGE 16C FOUR FORMAL BASELINES "
        "FULL-BENCHMARK RUN PASSED"
    )
    print("=" * 120)
    print(
        f"Methods              : "
        f"{list(METHODS)}"
    )
    print(
        f"Cases per method     : "
        f"{EXPECTED_CASES}"
    )
    print(
        f"Time rows per method : "
        f"{expected_time_per_method:,}"
    )
    print(
        f"Total case rows      : "
        f"{len(case_summary):,}"
    )
    print(
        f"Total time rows      : "
        f"{len(time_predictions):,}"
    )
    print(
        f"Reference rows       : "
        f"{len(reference_audit):,}"
    )
    print(
        f"Clean valid rows     : "
        f"{int(clean_valid.sum()):,}"
    )
    print(
        f"Clean invalid rows   : "
        f"{int((~clean_valid).sum()):,}"
    )
    print(
        f"Injected valid rows  : "
        f"{int(injected_valid.sum()):,}"
    )
    print(
        f"Injected invalid rows: "
        f"{int((~injected_valid).sum()):,}"
    )
    print(
        f"Positive GT at invalid injected rows: "
        f"{positive_gt_invalid_injected:,}"
    )
    print(
        f"Time predictions NPY : "
        f"{TIME_NPY}"
    )
    print(
        f"Case summary NPY     : "
        f"{CASE_NPY}"
    )
    print(
        f"Run audit JSON       : "
        f"{RUN_AUDIT_JSON}"
    )


if __name__ == "__main__":
    main()
