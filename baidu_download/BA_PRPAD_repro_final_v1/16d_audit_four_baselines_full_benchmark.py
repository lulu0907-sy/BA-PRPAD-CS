# -*- coding: utf-8 -*-
"""Stage 16d: independently audit four baselines on the full benchmark.

This script does not regenerate the 576-case benchmark and does not overwrite
Stage-16c predictions. It independently reopens:

- all generated clean/injected benchmark NPZ files;
- all four-baseline combined result tables;
- all 2,304 per-method prediction-mask NPZ files;
- the original unmodified full year-region Stage-4 populations;
- the frozen formal baseline source implementations.

It verifies:

1. Stage-16c output hashes;
2. exact row, key, method, unit and variable-time coverage;
3. time-table, case-summary and prediction-mask agreement;
4. paired event-transition closure;
5. MeanSTD own-center pixel formula and external same-crop LOO reference;
6. MedianMAD own-center pixel formula and external same-crop LOO reference;
7. ParcelMeanSTD target-specific same-crop reference and zone predictions;
8. IForestTime model training counts, predictions and anomaly scores;
9. clean/injected validity masks and exclusion of invalid method-times;
10. every injection-positive and parcel-positive GT time is evaluable;
11. no generated clean/injected copy is used in fitted references or models.

Each year-region unit is checkpointed independently. Passed unit checkpoints
are reused. Incomplete unit-audit directories are archived automatically.

Outputs
-------
output_npy_v1/16_full_benchmark_results_v1/full_benchmark_five_methods/
    four_baselines/independent_audit/
        unit_runs/<year_region>/
        four_baseline_full_independent_audit_detail.npy/.csv
        four_baseline_full_independent_audit_summary.npy/.csv
        four_baseline_full_independent_audit.json

This stage does not build the final five-method comparison.
"""

from __future__ import annotations

import gc
import hashlib
import json
import warnings
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

import config
import stage6_additional_baselines as additional
from npy_table_io import read_table, save_dataframe_npy


# =============================================================================
# Frozen settings
# =============================================================================
K = 2.0
TAU = 0.40
IFOREST_CONTAMINATION = 0.10
IFOREST_RANDOM_STATE = 42
IFOREST_N_ESTIMATORS = 100
IFOREST_N_JOBS = 1

METHODS = (
    "MeanSTD",
    "MedianMAD",
    "ParcelMeanSTD",
    "IForestTime",
)
ZONE_ORDER = ("center", "boundary", "all")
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
EXPECTED_CASES_PER_METHOD = 576
EXPECTED_TIME_ROWS_PER_METHOD = 21333
EXPECTED_METHOD_CASE_ROWS = 2304
EXPECTED_TOTAL_TIME_ROWS = 85332
EXPECTED_REFERENCE_ROWS = 85332
EXPECTED_DETAIL_ROWS = 2304

FORCE_FINAL = False
FORCE_UNITS: set[str] = set()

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

BOOL_ATOL = 0
FLOAT_ATOL = 5e-6
FLOAT_RTOL = 5e-6
PIXEL_SCORE_ATOL = 2e-5
IFOREST_SCORE_ATOL = 2e-7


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

INDEPENDENT_BENCHMARK_AUDIT_PATH = (
    BENCHMARK_DIR
    / "independent_audit_full_v1"
    / "full_benchmark_independent_audit.json"
)

RESULT_ROOT = (
    OUTPUT_ROOT
    / "16_full_benchmark_results_v1"
    / "full_benchmark_five_methods"
)
PREFLIGHT_PATH = (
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

TIME_PATH = (
    RESULT_DIR
    / "four_baseline_full_time_predictions.npy"
)
CASE_PATH = (
    RESULT_DIR
    / "four_baseline_full_case_summary.npy"
)
REFERENCE_PATH = (
    RESULT_DIR
    / "four_baseline_full_reference_audit.npy"
)
IFOREST_SUMMARY_PATH = (
    RESULT_DIR
    / "four_baseline_full_iforest_model_summary.npy"
)
RAW_METRICS_PATH = (
    RESULT_DIR
    / "four_baseline_full_raw_metrics.npy"
)
RUN_AUDIT_NPY_PATH = (
    RESULT_DIR
    / "four_baseline_full_run_audit.npy"
)
RUN_AUDIT_JSON_PATH = (
    RESULT_DIR
    / "four_baseline_full_run_audit.json"
)

AUDIT_DIR = (
    RESULT_DIR
    / "independent_audit"
)
UNIT_ROOT = AUDIT_DIR / "unit_runs"
INCOMPLETE_ROOT = (
    AUDIT_DIR
    / "_incomplete_unit_audits"
)

DETAIL_NPY = (
    AUDIT_DIR
    / "four_baseline_full_independent_audit_detail.npy"
)
DETAIL_CSV = (
    AUDIT_DIR
    / "four_baseline_full_independent_audit_detail.csv"
)
SUMMARY_NPY = (
    AUDIT_DIR
    / "four_baseline_full_independent_audit_summary.npy"
)
SUMMARY_CSV = (
    AUDIT_DIR
    / "four_baseline_full_independent_audit_summary.csv"
)
AUDIT_JSON = (
    AUDIT_DIR
    / "four_baseline_full_independent_audit.json"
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


def unit_paths(
    unit_name: str,
) -> dict[str, Path]:
    directory = UNIT_ROOT / unit_name

    return {
        "dir": directory,
        "detail": (
            directory
            / "independent_audit_detail.npy"
        ),
        "iforest": (
            directory
            / "independent_iforest_model_summary.npy"
        ),
        "manifest": (
            directory
            / "independent_audit_manifest.json"
        ),
    }


def archive_incomplete_unit(
    directory: Path,
) -> None:
    if not directory.exists():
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
        / f"{directory.name}_{stamp}"
    )

    directory.rename(
        destination
    )


def checkpoint_is_valid(
    *,
    unit_name: str,
    case_index_sha256: str,
    run_audit_sha256: str,
    benchmark_audit_sha256: str,
) -> bool:
    if unit_name in FORCE_UNITS:
        return False

    paths = unit_paths(
        unit_name
    )

    for key in (
        "detail",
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
            "run_audit_sha256"
        ) != run_audit_sha256:
            return False

        if manifest.get(
            "benchmark_audit_sha256"
        ) != benchmark_audit_sha256:
            return False

        detail = read_table(
            paths[
                "detail"
            ]
        )

        if len(detail) != (
            EXPECTED_CASES_PER_UNIT
            * len(METHODS)
        ):
            return False

        if not detail[
            "audit_passed"
        ].astype(bool).all():
            return False

        hashes = manifest.get(
            "output_hashes",
            {},
        )

        if sha256_file(
            paths["detail"]
        ) != hashes.get(
            "detail"
        ):
            return False

        if sha256_file(
            paths["iforest"]
        ) != hashes.get(
            "iforest"
        ):
            return False

        return True

    except Exception:
        return False


def require_columns(
    frame: pd.DataFrame,
    required: set[str],
    label: str,
) -> None:
    missing = sorted(required - set(frame.columns))
    if missing:
        raise KeyError(f"{label} missing columns: {missing}")


def normalize_year(value: Any) -> str:
    text = str(value)
    if text.endswith(".0"):
        text = text[:-2]
    return text


def normalize_region(value: Any) -> str:
    return str(value).strip()


def normalize_parcel_id(value: Any) -> int:
    return int(float(value))


def scalar(
    data: np.lib.npyio.NpzFile,
    key: str,
) -> Any:
    return data[key].item()


def arrays_equal_bool(
    left: np.ndarray,
    right: np.ndarray,
) -> bool:
    return np.array_equal(
        np.asarray(left, dtype=bool),
        np.asarray(right, dtype=bool),
    )


def arrays_close(
    left: np.ndarray,
    right: np.ndarray,
    *,
    atol: float = FLOAT_ATOL,
    rtol: float = FLOAT_RTOL,
) -> bool:
    return np.allclose(
        np.asarray(left, dtype=np.float64),
        np.asarray(right, dtype=np.float64),
        atol=atol,
        rtol=rtol,
        equal_nan=True,
    )


def maximum_abs_difference(
    left: np.ndarray,
    right: np.ndarray,
) -> float:
    left = np.asarray(left, dtype=np.float64)
    right = np.asarray(right, dtype=np.float64)
    comparable = (
        np.isfinite(left)
        & np.isfinite(right)
    )
    if not comparable.any():
        return 0.0
    return float(
        np.abs(
            left[comparable]
            - right[comparable]
        ).max()
    )


def aggregate_curve(
    ndvi: np.ndarray,
    pixel_mask: np.ndarray,
    mode: str,
) -> np.ndarray:
    values = np.asarray(
        ndvi[pixel_mask, :],
        dtype=np.float64,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        if mode == "mean":
            return np.nanmean(values, axis=0)
        if mode == "median":
            return np.nanmedian(values, axis=0)
    raise ValueError(mode)


def parse_aggregate_modes(
    text: str,
) -> dict[str, str]:
    result: dict[str, str] = {}
    for part in str(text).split(";"):
        if "=" not in part:
            continue
        key, value = part.split("=", 1)
        result[key.strip()] = value.strip()
    if set(result) != set(ZONE_ORDER):
        raise ValueError(
            f"Cannot parse aggregate modes: {text}"
        )
    for value in result.values():
        if value not in {"mean", "median"}:
            raise ValueError(
                f"Unsupported aggregate mode: {value}"
            )
    return result


def entity_key_from_row(
    row: pd.Series,
) -> tuple[Any, ...]:
    return tuple(
        row[column]
        for column in additional.PARCEL_KEYS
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
        mask &= frame["year"].map(
            normalize_year
        ).eq(year)
    if "region" in frame.columns:
        mask &= frame["region"].map(
            normalize_region
        ).eq(region)
    return mask


def find_target_row(
    frame: pd.DataFrame,
    case_row: pd.Series,
    label: str,
) -> pd.Series:
    found = frame[
        case_match_mask(
            frame,
            year=normalize_year(
                case_row["year"]
            ),
            region=normalize_region(
                case_row["region"]
            ),
            file_name=str(
                case_row["file"]
            ),
            parcel_id=normalize_parcel_id(
                case_row["parcel_id"]
            ),
        )
    ]
    if len(found) != 1:
        raise AssertionError(
            f"{case_row['case_uid']}: "
            f"{label} target rows={len(found)}"
        )
    return found.iloc[0]


def verify_source_hashes() -> None:
    for filename, expected in EXPECTED_SOURCE_HASHES.items():
        path = PROJECT_ROOT / filename
        require_path(path)
        actual = sha256_file(path)
        if actual != expected:
            raise AssertionError(
                f"Frozen source hash mismatch: {filename}\n"
                f"expected={expected}\nactual={actual}"
            )


# =============================================================================
# Pilot arrays
# =============================================================================
def load_pilot_arrays(
    case_row: pd.Series,
) -> dict[str, Any]:
    case_uid = str(case_row["case_uid"])
    clean_path = Path(str(case_row["clean_case_path"]))
    injected_path = Path(str(case_row["injected_case_path"]))

    require_path(clean_path)
    require_path(injected_path)

    if sha256_file(clean_path) != str(
        case_row["clean_case_sha256"]
    ):
        raise AssertionError(
            f"{case_uid}: clean NPZ hash mismatch"
        )
    if sha256_file(injected_path) != str(
        case_row["injected_case_sha256"]
    ):
        raise AssertionError(
            f"{case_uid}: injected NPZ hash mismatch"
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
        if str(
            scalar(clean, "case_uid")
        ) != case_uid:
            raise AssertionError(
                f"{case_uid}: clean case_uid mismatch"
            )

    with np.load(
        injected_path,
        allow_pickle=False,
    ) as injected:
        injected_ndvi = injected[
            "ndvi_injected"
        ].astype(np.float64, copy=True)
        injection_time_gt = injected[
            "injection_time_gt"
        ].astype(bool, copy=True)
        parcel_time_gt = injected[
            "parcel_time_gt"
        ].astype(bool, copy=True)

        if str(
            scalar(injected, "case_uid")
        ) != case_uid:
            raise AssertionError(
                f"{case_uid}: injected case_uid mismatch"
            )

    if clean_ndvi.shape != injected_ndvi.shape:
        raise AssertionError(
            f"{case_uid}: clean/injected shape mismatch"
        )
    if not np.array_equal(
        valid_mask,
        np.isfinite(clean_ndvi),
    ):
        raise AssertionError(
            f"{case_uid}: clean valid mask mismatch"
        )
    if not np.array_equal(
        valid_mask,
        np.isfinite(injected_ndvi),
    ):
        raise AssertionError(
            f"{case_uid}: injected valid mask mismatch"
        )

    return {
        "clean_ndvi": clean_ndvi,
        "injected_ndvi": injected_ndvi,
        "valid_mask": valid_mask,
        "center_mask": center_mask,
        "boundary_mask": boundary_mask,
        "time_columns": time_columns,
        "injection_time_gt": injection_time_gt,
        "parcel_time_gt": parcel_time_gt,
    }


# =============================================================================
# MeanSTD and MedianMAD independent formulas
# =============================================================================
def own_center_pixel_formula(
    ndvi: np.ndarray,
    center_mask: np.ndarray,
    boundary_mask: np.ndarray,
    method: str,
) -> dict[str, Any]:
    center = np.asarray(
        ndvi[center_mask, :],
        dtype=np.float64,
    )
    columns = [
        f"t{index + 1}"
        for index in range(
            center.shape[1]
        )
    ]
    frame = pd.DataFrame(
        center,
        columns=columns,
    )

    # Use the same pandas reductions as the frozen formal implementations,
    # while independently reconstructing the equations in this auditor.
    if method == "MeanSTD":
        location_series = frame.mean(
            axis=0,
            skipna=True,
        )
        scale_series = (
            frame.std(
                axis=0,
                skipna=True,
                ddof=1,
            )
            .fillna(0)
            .replace(0, config.MIN_STD)
        )
    elif method == "MedianMAD":
        location_series = frame.median(
            axis=0,
            skipna=True,
        )
        deviations = frame.sub(
            location_series,
            axis=1,
        ).abs()
        scale_series = (
            deviations.median(
                axis=0,
                skipna=True,
            )
            .mul(config.ROBUST_SCALE)
            .fillna(0)
            .replace(0, config.MIN_STD)
        )
    else:
        raise ValueError(method)

    location = location_series.to_numpy(
        dtype=np.float64,
        copy=True,
    )
    scale = scale_series.to_numpy(
        dtype=np.float64,
        copy=True,
    )

    valid = np.isfinite(ndvi)
    difference = np.abs(
        ndvi - location[None, :]
    )
    score = np.full(
        ndvi.shape,
        np.nan,
        dtype=np.float64,
    )
    np.divide(
        difference,
        scale[None, :],
        out=score,
        where=valid,
    )
    anomaly = (
        valid
        & (
            difference
            > K * scale[None, :]
        )
    )

    masks = {
        "center": center_mask,
        "boundary": boundary_mask,
        "all": np.ones(
            ndvi.shape[0],
            dtype=bool,
        ),
    }

    result: dict[str, Any] = {
        "location": location,
        "scale": scale,
        "pixel_score": score,
        "pixel_anomaly": anomaly,
    }

    for zone, mask in masks.items():
        valid_count = valid[mask, :].sum(
            axis=0
        ).astype(np.int32)
        anomaly_count = anomaly[mask, :].sum(
            axis=0
        ).astype(np.int32)
        rate = np.full(
            valid_count.shape,
            np.nan,
            dtype=np.float64,
        )
        np.divide(
            anomaly_count,
            valid_count,
            out=rate,
            where=valid_count > 0,
        )
        result[
            f"{zone}_valid_count"
        ] = valid_count
        result[
            f"{zone}_anomaly_count"
        ] = anomaly_count
        result[
            f"{zone}_anomaly_rate"
        ] = rate

    return result


def external_reference_formula(
    formal_mean_center: pd.DataFrame,
    target_row: pd.Series,
    time_cols: list[str],
    method: str,
) -> dict[str, np.ndarray]:
    crop_id = target_row["crop_id"]
    target_entity = entity_key_from_row(
        target_row
    )

    same_crop = formal_mean_center[
        formal_mean_center["crop_id"].eq(
            crop_id
        )
    ].copy()

    target_mask = np.ones(
        len(same_crop),
        dtype=bool,
    )
    for index, column in enumerate(
        additional.PARCEL_KEYS
    ):
        target_mask &= (
            same_crop[column]
            .astype(str)
            .eq(
                str(
                    target_entity[index]
                )
            )
            .to_numpy()
        )

    reference = same_crop[
        ~target_mask
    ].copy()
    if len(reference) < 3:
        raise AssertionError(
            f"{target_entity}: reference rows="
            f"{len(reference)}"
        )

    numeric = reference[
        time_cols
    ].apply(
        pd.to_numeric,
        errors="coerce",
    )

    if method == "MeanSTD":
        location_series = numeric.mean(
            axis=0,
            skipna=True,
        )
        scale_series = (
            numeric.std(
                axis=0,
                skipna=True,
                ddof=1,
            )
            .fillna(0)
            .replace(0, config.MIN_STD)
        )
    elif method == "MedianMAD":
        location_series = numeric.median(
            axis=0,
            skipna=True,
        )
        deviations = numeric.sub(
            location_series,
            axis=1,
        ).abs()
        scale_series = (
            deviations.median(
                axis=0,
                skipna=True,
            )
            .mul(config.ROBUST_SCALE)
            .fillna(0)
            .replace(0, config.MIN_STD)
        )
    else:
        raise ValueError(method)

    location = location_series.to_numpy(
        dtype=np.float64,
        copy=True,
    )
    scale = scale_series.to_numpy(
        dtype=np.float64,
        copy=True,
    )
    count = numeric.notna().sum(
        axis=0
    ).to_numpy(dtype=np.int32)

    return {
        "location": location,
        "scale": scale,
        "count": count,
    }


def parcel_prediction_formula(
    curve: np.ndarray,
    location: np.ndarray,
    scale: np.ndarray,
) -> dict[str, np.ndarray]:
    valid = (
        np.isfinite(curve)
        & np.isfinite(location)
        & np.isfinite(scale)
        & (scale > 0)
    )
    difference = np.abs(
        curve - location
    )
    score = np.full(
        curve.shape,
        np.nan,
        dtype=np.float64,
    )
    np.divide(
        difference,
        scale,
        out=score,
        where=valid,
    )
    prediction = (
        valid
        & (
            difference > K * scale
        )
    )
    return {
        "valid": valid,
        "score": score,
        "prediction": prediction,
    }


# =============================================================================
# ParcelMeanSTD independent reference
# =============================================================================
def parcelmeanstd_reference_formula(
    formal_center: pd.DataFrame,
    target_row: pd.Series,
    time_cols: list[str],
) -> dict[str, np.ndarray]:
    crop_id = target_row["crop_id"]
    entity_key = entity_key_from_row(
        target_row
    )

    crop_df = formal_center[
        formal_center["crop_id"].eq(
            crop_id
        )
    ][
        additional.PARCEL_KEYS
        + time_cols
    ].copy()

    for column in time_cols:
        crop_df[column] = pd.to_numeric(
            crop_df[column],
            errors="coerce",
        )

    locations: list[float] = []
    scales: list[float] = []
    counts: list[int] = []

    for column in time_cols:
        by_parcel = (
            crop_df.groupby(
                additional.PARCEL_KEYS,
                dropna=False,
                sort=False,
            )[column]
            .median()
        )
        all_values = by_parcel.dropna()
        reference = all_values.drop(
            labels=[entity_key],
            errors="ignore",
        )
        if len(
            reference
        ) < additional.MIN_REFERENCE_PARCELS:
            reference = all_values

        if len(reference) == 0:
            location = np.nan
            scale = np.nan
            count = 0
        else:
            location = float(
                reference.mean()
            )
            scale = (
                float(
                    reference.std(
                        ddof=1
                    )
                )
                if len(reference) > 1
                else float(
                    reference.std(
                        ddof=0
                    )
                )
            )
            count = int(len(reference))
            if (
                not np.isfinite(scale)
                or scale < additional.EPS
            ):
                scale = additional.EPS

        locations.append(location)
        scales.append(scale)
        counts.append(count)

    return {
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


# =============================================================================
# Case/table/NPZ consistency
# =============================================================================
def audit_mask_common(
    *,
    case_row: pd.Series,
    method_case: pd.Series,
    method_time: pd.DataFrame,
    pilot_arrays: dict[str, Any],
) -> tuple[
    dict[str, np.ndarray],
    dict[str, float],
]:
    case_uid = str(case_row["case_uid"])
    mask_path = Path(
        str(
            method_case[
                "prediction_mask_path"
            ]
        )
    )
    require_path(mask_path)

    expected_hash = str(
        method_case[
            "prediction_mask_sha256"
        ]
    )
    actual_hash = sha256_file(mask_path)
    if actual_hash != expected_hash:
        raise AssertionError(
            f"{method_case['method']}/{case_uid}: "
            "prediction mask hash mismatch"
        )

    method_time = method_time.sort_values(
        "t_index_zero_based"
    ).reset_index(drop=True)

    with np.load(
        mask_path,
        allow_pickle=False,
    ) as mask:
        if str(
            scalar(mask, "method")
        ) != str(method_case["method"]):
            raise AssertionError(
                f"{case_uid}: method metadata mismatch"
            )
        if str(
            scalar(mask, "case_uid")
        ) != case_uid:
            raise AssertionError(
                f"{case_uid}: mask case_uid mismatch"
            )

        time_columns = mask[
            "time_columns"
        ].astype(str)
        clean_prediction = mask[
            "clean_parcel_prediction"
        ].astype(bool)
        injected_prediction = mask[
            "injected_parcel_prediction"
        ].astype(bool)
        clean_valid = mask[
            "clean_parcel_prediction_valid"
        ].astype(bool)
        injected_valid = mask[
            "injected_parcel_prediction_valid"
        ].astype(bool)
        clean_score = mask[
            "clean_parcel_score"
        ].astype(np.float64)
        injected_score = mask[
            "injected_parcel_score"
        ].astype(np.float64)
        reference_location = mask[
            "reference_location"
        ].astype(np.float64)
        reference_scale = mask[
            "reference_scale"
        ].astype(np.float64)
        reference_count = mask[
            "reference_count"
        ].astype(np.int32)

        if not arrays_equal_bool(
            mask["valid_mask"],
            pilot_arrays["valid_mask"],
        ):
            raise AssertionError(
                f"{case_uid}: mask valid mask differs"
            )
        if not arrays_equal_bool(
            mask["center_mask"],
            pilot_arrays["center_mask"],
        ):
            raise AssertionError(
                f"{case_uid}: mask center mask differs"
            )
        if not arrays_equal_bool(
            mask["boundary_mask"],
            pilot_arrays["boundary_mask"],
        ):
            raise AssertionError(
                f"{case_uid}: mask boundary mask differs"
            )
        if not np.array_equal(
            time_columns,
            pilot_arrays["time_columns"],
        ):
            raise AssertionError(
                f"{case_uid}: mask time columns differ"
            )
        if not arrays_equal_bool(
            mask["injection_time_gt"],
            pilot_arrays[
                "injection_time_gt"
            ],
        ):
            raise AssertionError(
                f"{case_uid}: mask injection GT differs"
            )
        if not arrays_equal_bool(
            mask["parcel_time_gt"],
            pilot_arrays[
                "parcel_time_gt"
            ],
        ):
            raise AssertionError(
                f"{case_uid}: mask parcel GT differs"
            )

        if (
            method_time["time_column"]
            .astype(str)
            .tolist()
            != time_columns.tolist()
        ):
            raise AssertionError(
                f"{case_uid}: time table columns differ"
            )

        table_arrays = {
            "clean_prediction": (
                method_time[
                    "clean_parcel_prediction"
                ].astype(bool).to_numpy()
            ),
            "injected_prediction": (
                method_time[
                    "injected_parcel_prediction"
                ].astype(bool).to_numpy()
            ),
            "clean_valid": (
                method_time[
                    "clean_parcel_prediction_valid"
                ].astype(bool).to_numpy()
            ),
            "injected_valid": (
                method_time[
                    "injected_parcel_prediction_valid"
                ].astype(bool).to_numpy()
            ),
            "clean_score": (
                pd.to_numeric(
                    method_time[
                        "clean_parcel_score"
                    ],
                    errors="coerce",
                ).to_numpy(
                    dtype=np.float64
                )
            ),
            "injected_score": (
                pd.to_numeric(
                    method_time[
                        "injected_parcel_score"
                    ],
                    errors="coerce",
                ).to_numpy(
                    dtype=np.float64
                )
            ),
            "reference_location": (
                pd.to_numeric(
                    method_time[
                        "reference_location"
                    ],
                    errors="coerce",
                ).to_numpy(
                    dtype=np.float64
                )
            ),
            "reference_scale": (
                pd.to_numeric(
                    method_time[
                        "reference_scale"
                    ],
                    errors="coerce",
                ).to_numpy(
                    dtype=np.float64
                )
            ),
            "reference_count": (
                pd.to_numeric(
                    method_time[
                        "reference_count"
                    ],
                    errors="coerce",
                ).fillna(0).to_numpy(
                    dtype=np.int32
                )
            ),
        }

        if not arrays_equal_bool(
            clean_prediction,
            table_arrays[
                "clean_prediction"
            ],
        ):
            raise AssertionError(
                f"{case_uid}: clean prediction table/mask mismatch"
            )
        if not arrays_equal_bool(
            injected_prediction,
            table_arrays[
                "injected_prediction"
            ],
        ):
            raise AssertionError(
                f"{case_uid}: injected prediction table/mask mismatch"
            )
        if not arrays_equal_bool(
            clean_valid,
            table_arrays["clean_valid"],
        ):
            raise AssertionError(
                f"{case_uid}: clean validity table/mask mismatch"
            )
        if not arrays_equal_bool(
            injected_valid,
            table_arrays[
                "injected_valid"
            ],
        ):
            raise AssertionError(
                f"{case_uid}: injected validity table/mask mismatch"
            )

        for label, left, right in (
            (
                "clean score",
                clean_score,
                table_arrays["clean_score"],
            ),
            (
                "injected score",
                injected_score,
                table_arrays[
                    "injected_score"
                ],
            ),
            (
                "reference location",
                reference_location,
                table_arrays[
                    "reference_location"
                ],
            ),
            (
                "reference scale",
                reference_scale,
                table_arrays[
                    "reference_scale"
                ],
            ),
        ):
            if not arrays_close(
                left,
                right,
                atol=FLOAT_ATOL,
                rtol=FLOAT_RTOL,
            ):
                raise AssertionError(
                    f"{case_uid}: {label} table/mask mismatch"
                )

        if not np.array_equal(
            reference_count,
            table_arrays[
                "reference_count"
            ],
        ):
            raise AssertionError(
                f"{case_uid}: reference count table/mask mismatch"
            )

        arrays = {
            "time_columns": time_columns,
            "clean_prediction": clean_prediction,
            "injected_prediction": injected_prediction,
            "clean_valid": clean_valid,
            "injected_valid": injected_valid,
            "clean_score": clean_score,
            "injected_score": injected_score,
            "reference_location": reference_location,
            "reference_scale": reference_scale,
            "reference_count": reference_count,
        }

        for key in mask.files:
            if key not in arrays:
                arrays[key] = mask[key].copy()

    event_mask = pilot_arrays[
        "injection_time_gt"
    ]
    clean_event = clean_prediction[
        event_mask
    ]
    injected_event = injected_prediction[
        event_mask
    ]

    transitions = {
        "zero_to_one": int(
            np.sum(
                (~clean_event)
                & injected_event
            )
        ),
        "one_to_one": int(
            np.sum(
                clean_event
                & injected_event
            )
        ),
        "zero_to_zero": int(
            np.sum(
                (~clean_event)
                & (~injected_event)
            )
        ),
        "one_to_zero": int(
            np.sum(
                clean_event
                & (~injected_event)
            )
        ),
    }

    case_fields = {
        "paired_event_zero_to_one": (
            transitions["zero_to_one"]
        ),
        "paired_event_one_to_one": (
            transitions["one_to_one"]
        ),
        "paired_event_zero_to_zero": (
            transitions["zero_to_zero"]
        ),
        "paired_event_one_to_zero": (
            transitions["one_to_zero"]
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
        "event_time_count": int(
            event_mask.sum()
        ),
    }

    for field, expected in case_fields.items():
        actual = int(
            method_case[field]
        )
        if actual != expected:
            raise AssertionError(
                f"{method_case['method']}/{case_uid}: "
                f"{field}={actual}, recomputed={expected}"
            )

    differences = {
        "table_mask_clean_score_max_diff": (
            maximum_abs_difference(
                clean_score,
                table_arrays["clean_score"],
            )
        ),
        "table_mask_injected_score_max_diff": (
            maximum_abs_difference(
                injected_score,
                table_arrays[
                    "injected_score"
                ],
            )
        ),
    }

    return arrays, differences


# =============================================================================
# Independent per-method formula checks
# =============================================================================
def compare_zone_rates(
    *,
    mask_arrays: dict[str, np.ndarray],
    copy_name: str,
    recomputed: dict[str, Any],
) -> float:
    maximum = 0.0
    for zone in ZONE_ORDER:
        expected = np.asarray(
            recomputed[
                f"{zone}_anomaly_rate"
            ],
            dtype=np.float64,
        )
        actual = np.asarray(
            mask_arrays[
                f"{copy_name}_{zone}_anomaly_rate"
            ],
            dtype=np.float64,
        )
        maximum = max(
            maximum,
            maximum_abs_difference(
                expected,
                actual,
            ),
        )
        if not arrays_close(
            expected,
            actual,
            atol=FLOAT_ATOL,
            rtol=FLOAT_RTOL,
        ):
            raise AssertionError(
                f"{copy_name}/{zone}: anomaly-rate mismatch"
            )
    return maximum


def audit_mean_or_median(
    *,
    method: str,
    case_row: pd.Series,
    pilot_arrays: dict[str, Any],
    mask_arrays: dict[str, np.ndarray],
    formal_mean_center: pd.DataFrame,
    formal_mean_target: pd.Series,
    time_cols: list[str],
) -> dict[str, float]:
    clean_pixel = own_center_pixel_formula(
        pilot_arrays["clean_ndvi"],
        pilot_arrays["center_mask"],
        pilot_arrays["boundary_mask"],
        method,
    )
    injected_pixel = own_center_pixel_formula(
        pilot_arrays["injected_ndvi"],
        pilot_arrays["center_mask"],
        pilot_arrays["boundary_mask"],
        method,
    )

    if not arrays_equal_bool(
        clean_pixel["pixel_anomaly"],
        mask_arrays[
            "clean_pixel_anomaly"
        ],
    ):
        raise AssertionError(
            f"{method}/{case_row['case_uid']}: clean pixel mask mismatch"
        )
    if not arrays_equal_bool(
        injected_pixel[
            "pixel_anomaly"
        ],
        mask_arrays[
            "injected_pixel_anomaly"
        ],
    ):
        raise AssertionError(
            f"{method}/{case_row['case_uid']}: injected pixel mask mismatch"
        )

    clean_pixel_score_diff = (
        maximum_abs_difference(
            clean_pixel["pixel_score"],
            mask_arrays[
                "clean_pixel_score"
            ],
        )
    )
    injected_pixel_score_diff = (
        maximum_abs_difference(
            injected_pixel["pixel_score"],
            mask_arrays[
                "injected_pixel_score"
            ],
        )
    )

    if not arrays_close(
        clean_pixel["pixel_score"],
        mask_arrays[
            "clean_pixel_score"
        ],
        atol=PIXEL_SCORE_ATOL,
        rtol=PIXEL_SCORE_ATOL,
    ):
        raise AssertionError(
            f"{method}/{case_row['case_uid']}: "
            "clean pixel score mismatch"
        )
    if not arrays_close(
        injected_pixel["pixel_score"],
        mask_arrays[
            "injected_pixel_score"
        ],
        atol=PIXEL_SCORE_ATOL,
        rtol=PIXEL_SCORE_ATOL,
    ):
        raise AssertionError(
            f"{method}/{case_row['case_uid']}: "
            "injected pixel score mismatch"
        )

    clean_zone_diff = compare_zone_rates(
        mask_arrays=mask_arrays,
        copy_name="clean",
        recomputed=clean_pixel,
    )
    injected_zone_diff = compare_zone_rates(
        mask_arrays=mask_arrays,
        copy_name="injected",
        recomputed=injected_pixel,
    )

    reference = external_reference_formula(
        formal_mean_center,
        formal_mean_target,
        time_cols,
        method,
    )

    clean_curve = aggregate_curve(
        pilot_arrays["clean_ndvi"],
        pilot_arrays["center_mask"],
        "mean",
    )
    injected_curve = aggregate_curve(
        pilot_arrays["injected_ndvi"],
        pilot_arrays["center_mask"],
        "mean",
    )

    clean_parcel = parcel_prediction_formula(
        clean_curve,
        reference["location"],
        reference["scale"],
    )
    injected_parcel = parcel_prediction_formula(
        injected_curve,
        reference["location"],
        reference["scale"],
    )

    for label, expected, actual in (
        (
            "reference location",
            reference["location"],
            mask_arrays[
                "reference_location"
            ],
        ),
        (
            "reference scale",
            reference["scale"],
            mask_arrays[
                "reference_scale"
            ],
        ),
        (
            "clean parcel score",
            clean_parcel["score"],
            mask_arrays[
                "clean_parcel_score"
            ],
        ),
        (
            "injected parcel score",
            injected_parcel["score"],
            mask_arrays[
                "injected_parcel_score"
            ],
        ),
    ):
        if not arrays_close(
            expected,
            actual,
            atol=FLOAT_ATOL,
            rtol=FLOAT_RTOL,
        ):
            raise AssertionError(
                f"{method}/{case_row['case_uid']}: "
                f"{label} mismatch"
            )

    if not np.array_equal(
        reference["count"],
        mask_arrays["reference_count"],
    ):
        raise AssertionError(
            f"{method}/{case_row['case_uid']}: "
            "reference count mismatch"
        )

    if not arrays_equal_bool(
        clean_parcel["valid"],
        mask_arrays[
            "clean_parcel_prediction_valid"
        ],
    ):
        raise AssertionError(
            f"{method}/{case_row['case_uid']}: "
            "clean parcel validity mismatch"
        )
    if not arrays_equal_bool(
        injected_parcel["valid"],
        mask_arrays[
            "injected_parcel_prediction_valid"
        ],
    ):
        raise AssertionError(
            f"{method}/{case_row['case_uid']}: "
            "injected parcel validity mismatch"
        )
    if not arrays_equal_bool(
        clean_parcel["prediction"],
        mask_arrays[
            "clean_parcel_prediction"
        ],
    ):
        raise AssertionError(
            f"{method}/{case_row['case_uid']}: "
            "clean parcel prediction mismatch"
        )
    if not arrays_equal_bool(
        injected_parcel["prediction"],
        mask_arrays[
            "injected_parcel_prediction"
        ],
    ):
        raise AssertionError(
            f"{method}/{case_row['case_uid']}: "
            "injected parcel prediction mismatch"
        )

    return {
        "pixel_score_max_diff": max(
            clean_pixel_score_diff,
            injected_pixel_score_diff,
        ),
        "zone_rate_max_diff": max(
            clean_zone_diff,
            injected_zone_diff,
        ),
        "reference_location_max_diff": (
            maximum_abs_difference(
                reference["location"],
                mask_arrays[
                    "reference_location"
                ],
            )
        ),
        "reference_scale_max_diff": (
            maximum_abs_difference(
                reference["scale"],
                mask_arrays[
                    "reference_scale"
                ],
            )
        ),
        "parcel_score_max_diff": max(
            maximum_abs_difference(
                clean_parcel["score"],
                mask_arrays[
                    "clean_parcel_score"
                ],
            ),
            maximum_abs_difference(
                injected_parcel["score"],
                mask_arrays[
                    "injected_parcel_score"
                ],
            ),
        ),
    }


def audit_parcelmeanstd(
    *,
    case_row: pd.Series,
    pilot_arrays: dict[str, Any],
    mask_arrays: dict[str, np.ndarray],
    formal_rows: dict[str, pd.Series],
    formal_center: pd.DataFrame,
    time_cols: list[str],
    modes: dict[str, str],
) -> dict[str, float]:
    reference = (
        parcelmeanstd_reference_formula(
            formal_center,
            formal_rows["center"],
            time_cols,
        )
    )

    if not arrays_close(
        reference["location"],
        mask_arrays[
            "reference_location"
        ],
    ):
        raise AssertionError(
            f"ParcelMeanSTD/{case_row['case_uid']}: "
            "reference location mismatch"
        )
    if not arrays_close(
        reference["scale"],
        mask_arrays[
            "reference_scale"
        ],
    ):
        raise AssertionError(
            f"ParcelMeanSTD/{case_row['case_uid']}: "
            "reference scale mismatch"
        )
    if not np.array_equal(
        reference["count"],
        mask_arrays["reference_count"],
    ):
        raise AssertionError(
            f"ParcelMeanSTD/{case_row['case_uid']}: "
            "reference count mismatch"
        )

    clean_zone_anomaly = np.asarray(
        mask_arrays["clean_zone_anomaly"],
        dtype=bool,
    )
    injected_zone_anomaly = np.asarray(
        mask_arrays[
            "injected_zone_anomaly"
        ],
        dtype=bool,
    )
    clean_zone_score = np.asarray(
        mask_arrays["clean_zone_score"],
        dtype=np.float64,
    )
    injected_zone_score = np.asarray(
        mask_arrays[
            "injected_zone_score"
        ],
        dtype=np.float64,
    )

    recomputed_clean_scores = []
    recomputed_injected_scores = []
    recomputed_clean_anomalies = []
    recomputed_injected_anomalies = []

    for zone in ZONE_ORDER:
        pixel_mask = (
            pilot_arrays["center_mask"]
            if zone == "center"
            else pilot_arrays[
                "boundary_mask"
            ]
            if zone == "boundary"
            else np.ones(
                pilot_arrays[
                    "clean_ndvi"
                ].shape[0],
                dtype=bool,
            )
        )

        clean_curve = aggregate_curve(
            pilot_arrays["clean_ndvi"],
            pixel_mask,
            modes[zone],
        )
        injected_curve = aggregate_curve(
            pilot_arrays[
                "injected_ndvi"
            ],
            pixel_mask,
            modes[zone],
        )

        clean_prediction = (
            parcel_prediction_formula(
                clean_curve,
                reference["location"],
                reference["scale"],
            )
        )
        injected_prediction = (
            parcel_prediction_formula(
                injected_curve,
                reference["location"],
                reference["scale"],
            )
        )

        recomputed_clean_scores.append(
            clean_prediction["score"]
        )
        recomputed_injected_scores.append(
            injected_prediction["score"]
        )
        recomputed_clean_anomalies.append(
            clean_prediction["prediction"]
        )
        recomputed_injected_anomalies.append(
            injected_prediction[
                "prediction"
            ]
        )

    expected_clean_score = np.stack(
        recomputed_clean_scores,
        axis=0,
    )
    expected_injected_score = np.stack(
        recomputed_injected_scores,
        axis=0,
    )
    expected_clean_anomaly = np.stack(
        recomputed_clean_anomalies,
        axis=0,
    )
    expected_injected_anomaly = np.stack(
        recomputed_injected_anomalies,
        axis=0,
    )

    if not arrays_close(
        expected_clean_score,
        clean_zone_score,
    ):
        raise AssertionError(
            f"ParcelMeanSTD/{case_row['case_uid']}: "
            "clean zone score mismatch"
        )
    if not arrays_close(
        expected_injected_score,
        injected_zone_score,
    ):
        raise AssertionError(
            f"ParcelMeanSTD/{case_row['case_uid']}: "
            "injected zone score mismatch"
        )
    if not arrays_equal_bool(
        expected_clean_anomaly,
        clean_zone_anomaly,
    ):
        raise AssertionError(
            f"ParcelMeanSTD/{case_row['case_uid']}: "
            "clean zone anomaly mismatch"
        )
    if not arrays_equal_bool(
        expected_injected_anomaly,
        injected_zone_anomaly,
    ):
        raise AssertionError(
            f"ParcelMeanSTD/{case_row['case_uid']}: "
            "injected zone anomaly mismatch"
        )

    expected_clean_parcel = (
        expected_clean_anomaly[0, :]
    )
    expected_injected_parcel = (
        expected_injected_anomaly[0, :]
    )

    if not arrays_equal_bool(
        expected_clean_parcel,
        mask_arrays[
            "clean_parcel_prediction"
        ],
    ):
        raise AssertionError(
            f"ParcelMeanSTD/{case_row['case_uid']}: "
            "clean parcel prediction mismatch"
        )
    if not arrays_equal_bool(
        expected_injected_parcel,
        mask_arrays[
            "injected_parcel_prediction"
        ],
    ):
        raise AssertionError(
            f"ParcelMeanSTD/{case_row['case_uid']}: "
            "injected parcel prediction mismatch"
        )

    return {
        "pixel_score_max_diff": np.nan,
        "zone_rate_max_diff": max(
            maximum_abs_difference(
                expected_clean_anomaly.astype(
                    np.float64
                ),
                clean_zone_anomaly.astype(
                    np.float64
                ),
            ),
            maximum_abs_difference(
                expected_injected_anomaly.astype(
                    np.float64
                ),
                injected_zone_anomaly.astype(
                    np.float64
                ),
            ),
        ),
        "reference_location_max_diff": (
            maximum_abs_difference(
                reference["location"],
                mask_arrays[
                    "reference_location"
                ],
            )
        ),
        "reference_scale_max_diff": (
            maximum_abs_difference(
                reference["scale"],
                mask_arrays[
                    "reference_scale"
                ],
            )
        ),
        "parcel_score_max_diff": max(
            maximum_abs_difference(
                expected_clean_score[0, :],
                mask_arrays[
                    "clean_parcel_score"
                ],
            ),
            maximum_abs_difference(
                expected_injected_score[
                    0,
                    :,
                ],
                mask_arrays[
                    "injected_parcel_score"
                ],
            ),
        ),
    }


def fit_iforest_models_independent(
    formal_center: pd.DataFrame,
    target_crops: set[Any],
    unit_time_cols: list[str],
) -> tuple[
    dict[tuple[Any, str], IsolationForest],
    pd.DataFrame,
]:
    rows = formal_center[
        ["crop_id"]
        + unit_time_cols
    ].copy()

    for column in unit_time_cols:
        rows[column] = pd.to_numeric(
            rows[column],
            errors="coerce",
        )

    rows = rows[
        rows["crop_id"].isin(
            target_crops
        )
    ]

    models: dict[
        tuple[Any, str],
        IsolationForest,
    ] = {}
    summary_rows: list[dict[str, Any]] = []

    for crop_id, crop_frame in rows.groupby(
        "crop_id",
        sort=True,
    ):
        for column in unit_time_cols:
            values = (
                crop_frame[[column]]
                .dropna()
                .to_numpy(dtype=np.float64)
            )
            count = int(len(values))
            if (
                count
                < additional.MIN_REFERENCE_PARCELS
            ):
                summary_rows.append(
                    {
                        "crop_id": crop_id,
                        "time": column,
                        "n_train": count,
                        "status": (
                            "skip_too_few_samples"
                        ),
                    }
                )
                continue

            model = IsolationForest(
                n_estimators=(
                    IFOREST_N_ESTIMATORS
                ),
                contamination=(
                    IFOREST_CONTAMINATION
                ),
                random_state=(
                    IFOREST_RANDOM_STATE
                ),
                n_jobs=IFOREST_N_JOBS,
            )
            model.fit(values)
            models[
                (crop_id, column)
            ] = model
            summary_rows.append(
                {
                    "crop_id": crop_id,
                    "time": column,
                    "n_train": count,
                    "status": "ok",
                }
            )

    return models, pd.DataFrame(
        summary_rows
    )


def audit_iforest(
    *,
    case_row: pd.Series,
    pilot_arrays: dict[str, Any],
    mask_arrays: dict[str, np.ndarray],
    formal_rows: dict[str, pd.Series],
    models: dict[
        tuple[Any, str],
        IsolationForest,
    ],
    n_train_map: dict[
        tuple[Any, str],
        int,
    ],
    time_cols: list[str],
    modes: dict[str, str],
) -> dict[str, float]:
    crop_id = formal_rows[
        "center"
    ]["crop_id"]

    expected_clean_scores = []
    expected_injected_scores = []
    expected_clean_anomaly = []
    expected_injected_anomaly = []
    expected_valid = []
    expected_counts = []

    for zone in ZONE_ORDER:
        pixel_mask = (
            pilot_arrays["center_mask"]
            if zone == "center"
            else pilot_arrays[
                "boundary_mask"
            ]
            if zone == "boundary"
            else np.ones(
                pilot_arrays[
                    "clean_ndvi"
                ].shape[0],
                dtype=bool,
            )
        )
        clean_curve = aggregate_curve(
            pilot_arrays["clean_ndvi"],
            pixel_mask,
            modes[zone],
        )
        injected_curve = aggregate_curve(
            pilot_arrays[
                "injected_ndvi"
            ],
            pixel_mask,
            modes[zone],
        )

        zone_clean_score = []
        zone_injected_score = []
        zone_clean_anomaly = []
        zone_injected_anomaly = []
        zone_valid = []

        for index, column in enumerate(
            time_cols
        ):
            model = models.get(
                (crop_id, column)
            )
            count = int(
                n_train_map.get(
                    (crop_id, column),
                    0,
                )
            )

            clean_value = clean_curve[index]
            injected_value = (
                injected_curve[index]
            )

            if (
                model is None
                or not np.isfinite(
                    clean_value
                )
            ):
                clean_score = np.nan
                clean_anomaly = False
                clean_valid = False
            else:
                array = np.asarray(
                    [[clean_value]],
                    dtype=np.float64,
                )
                clean_anomaly = bool(
                    model.predict(array)[0]
                    == -1
                )
                clean_score = float(
                    -model.score_samples(
                        array
                    )[0]
                )
                clean_valid = True

            if (
                model is None
                or not np.isfinite(
                    injected_value
                )
            ):
                injected_score = np.nan
                injected_anomaly = False
                injected_valid = False
            else:
                array = np.asarray(
                    [[injected_value]],
                    dtype=np.float64,
                )
                injected_anomaly = bool(
                    model.predict(array)[0]
                    == -1
                )
                injected_score = float(
                    -model.score_samples(
                        array
                    )[0]
                )
                injected_valid = True

            if clean_valid != injected_valid:
                # Clean and injected valid masks are identical, so this can
                # differ only if a model is absent, in which case both are
                # invalid.
                raise AssertionError(
                    f"IForestTime/{case_row['case_uid']}: "
                    f"clean/injected validity differs at {column}"
                )

            zone_clean_score.append(
                clean_score
            )
            zone_injected_score.append(
                injected_score
            )
            zone_clean_anomaly.append(
                clean_anomaly
            )
            zone_injected_anomaly.append(
                injected_anomaly
            )
            zone_valid.append(
                clean_valid
            )

            if zone == "center":
                expected_counts.append(
                    count
                )

        expected_clean_scores.append(
            np.asarray(
                zone_clean_score,
                dtype=np.float64,
            )
        )
        expected_injected_scores.append(
            np.asarray(
                zone_injected_score,
                dtype=np.float64,
            )
        )
        expected_clean_anomaly.append(
            np.asarray(
                zone_clean_anomaly,
                dtype=bool,
            )
        )
        expected_injected_anomaly.append(
            np.asarray(
                zone_injected_anomaly,
                dtype=bool,
            )
        )
        if zone == "center":
            expected_valid = np.asarray(
                zone_valid,
                dtype=bool,
            )

    expected_clean_scores_array = (
        np.stack(
            expected_clean_scores,
            axis=0,
        )
    )
    expected_injected_scores_array = (
        np.stack(
            expected_injected_scores,
            axis=0,
        )
    )
    expected_clean_anomaly_array = (
        np.stack(
            expected_clean_anomaly,
            axis=0,
        )
    )
    expected_injected_anomaly_array = (
        np.stack(
            expected_injected_anomaly,
            axis=0,
        )
    )

    if not arrays_close(
        expected_clean_scores_array,
        mask_arrays[
            "clean_zone_score"
        ],
        atol=IFOREST_SCORE_ATOL,
        rtol=IFOREST_SCORE_ATOL,
    ):
        raise AssertionError(
            f"IForestTime/{case_row['case_uid']}: "
            "clean zone score mismatch"
        )
    if not arrays_close(
        expected_injected_scores_array,
        mask_arrays[
            "injected_zone_score"
        ],
        atol=IFOREST_SCORE_ATOL,
        rtol=IFOREST_SCORE_ATOL,
    ):
        raise AssertionError(
            f"IForestTime/{case_row['case_uid']}: "
            "injected zone score mismatch"
        )
    if not arrays_equal_bool(
        expected_clean_anomaly_array,
        mask_arrays[
            "clean_zone_anomaly"
        ],
    ):
        raise AssertionError(
            f"IForestTime/{case_row['case_uid']}: "
            "clean zone anomaly mismatch"
        )
    if not arrays_equal_bool(
        expected_injected_anomaly_array,
        mask_arrays[
            "injected_zone_anomaly"
        ],
    ):
        raise AssertionError(
            f"IForestTime/{case_row['case_uid']}: "
            "injected zone anomaly mismatch"
        )

    if not arrays_equal_bool(
        expected_valid,
        mask_arrays[
            "clean_parcel_prediction_valid"
        ],
    ):
        raise AssertionError(
            f"IForestTime/{case_row['case_uid']}: "
            "clean validity mismatch"
        )
    if not arrays_equal_bool(
        expected_valid,
        mask_arrays[
            "injected_parcel_prediction_valid"
        ],
    ):
        raise AssertionError(
            f"IForestTime/{case_row['case_uid']}: "
            "injected validity mismatch"
        )

    if not arrays_equal_bool(
        expected_clean_anomaly_array[
            0,
            :,
        ],
        mask_arrays[
            "clean_parcel_prediction"
        ],
    ):
        raise AssertionError(
            f"IForestTime/{case_row['case_uid']}: "
            "clean parcel prediction mismatch"
        )
    if not arrays_equal_bool(
        expected_injected_anomaly_array[
            0,
            :,
        ],
        mask_arrays[
            "injected_parcel_prediction"
        ],
    ):
        raise AssertionError(
            f"IForestTime/{case_row['case_uid']}: "
            "injected parcel prediction mismatch"
        )

    if not np.array_equal(
        np.asarray(
            expected_counts,
            dtype=np.int32,
        ),
        mask_arrays["reference_count"],
    ):
        raise AssertionError(
            f"IForestTime/{case_row['case_uid']}: "
            "training-count mismatch"
        )

    return {
        "pixel_score_max_diff": np.nan,
        "zone_rate_max_diff": 0.0,
        "reference_location_max_diff": 0.0,
        "reference_scale_max_diff": 0.0,
        "parcel_score_max_diff": max(
            maximum_abs_difference(
                expected_clean_scores_array[
                    0,
                    :,
                ],
                mask_arrays[
                    "clean_parcel_score"
                ],
            ),
            maximum_abs_difference(
                expected_injected_scores_array[
                    0,
                    :,
                ],
                mask_arrays[
                    "injected_parcel_score"
                ],
            ),
        ),
    }


# =============================================================================
# Main
# =============================================================================
def main() -> None:
    print("=" * 120)
    print(
        "STAGE 16D — INDEPENDENT AUDIT OF FOUR FORMAL "
        "BASELINES ON FULL BENCHMARK"
    )
    print("=" * 120)
    print(f"Project root : {PROJECT_ROOT}")
    print(f"Benchmark dir: {BENCHMARK_DIR}")
    print(f"Result dir   : {RESULT_DIR}")
    print(f"Audit dir    : {AUDIT_DIR}")
    print(f"Force final  : {FORCE_FINAL}")
    print(f"Force units  : {sorted(FORCE_UNITS)}")
    print("=" * 120)

    for path in (
        CASE_INDEX_PATH,
        TIME_GT_PATH,
        EVENT_GT_PATH,
        GENERATION_AUDIT_PATH,
        INDEPENDENT_BENCHMARK_AUDIT_PATH,
        PREFLIGHT_PATH,
        BA_AUDIT_PATH,
        TIME_PATH,
        CASE_PATH,
        REFERENCE_PATH,
        IFOREST_SUMMARY_PATH,
        RAW_METRICS_PATH,
        RUN_AUDIT_NPY_PATH,
        RUN_AUDIT_JSON_PATH,
    ):
        require_path(path)

    verify_source_hashes()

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

    benchmark_audit = json.loads(
        INDEPENDENT_BENCHMARK_AUDIT_PATH.read_text(
            encoding="utf-8"
        )
    )

    if benchmark_audit.get(
        "status"
    ) != "passed":
        raise AssertionError(
            "Stage-15f independent benchmark audit did not pass."
        )

    benchmark_counts = (
        benchmark_audit.get(
            "counts",
            {},
        )
    )

    if int(
        benchmark_counts.get(
            "audited_cases",
            -1,
        )
    ) != EXPECTED_CASES:
        raise AssertionError(
            "Stage-15f audited-case count is not 576."
        )

    if int(
        benchmark_counts.get(
            "failed_cases",
            -1,
        )
    ) != 0:
        raise AssertionError(
            "Stage-15f contains failed benchmark cases."
        )

    preflight = json.loads(
        PREFLIGHT_PATH.read_text(
            encoding="utf-8"
        )
    )

    if preflight.get(
        "status"
    ) != "passed":
        raise AssertionError(
            "Stage-16a preflight did not pass."
        )

    if int(
        preflight.get(
            "case_support_rows",
            -1,
        )
    ) != EXPECTED_CASES:
        raise AssertionError(
            "Stage-16a case-support count is not 576."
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
            "Stage-16b BA-PRPAD audit did not pass."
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
            "Stage-16b BA-PRPAD audit contains failures."
        )

    run_audit = json.loads(
        RUN_AUDIT_JSON_PATH.read_text(
            encoding="utf-8"
        )
    )
    if run_audit.get("status") != "passed":
        raise AssertionError(
            "Stage-16c run audit did not pass."
        )

    output_hashes = run_audit.get(
        "output_hashes",
        {},
    )
    hash_targets = {
        "time_predictions": TIME_PATH,
        "case_summary": CASE_PATH,
        "reference_audit": REFERENCE_PATH,
        "iforest_model_summary": (
            IFOREST_SUMMARY_PATH
        ),
        "raw_metrics": RAW_METRICS_PATH,
        "run_audit": RUN_AUDIT_NPY_PATH,
    }
    for key, path in hash_targets.items():
        expected = output_hashes.get(key)
        if not expected:
            raise KeyError(
                f"Run audit missing output hash: {key}"
            )
        actual = sha256_file(path)
        if actual != expected:
            raise AssertionError(
                f"Output hash mismatch: {key}"
            )

    pilot_cases = read_table(
        CASE_INDEX_PATH
    )
    pilot_time = read_table(
        TIME_GT_PATH
    )
    time_table = read_table(
        TIME_PATH
    )
    case_table = read_table(
        CASE_PATH
    )
    reference_table = read_table(
        REFERENCE_PATH
    )
    iforest_summary_table = read_table(
        IFOREST_SUMMARY_PATH
    )

    require_columns(
        pilot_cases,
        {
            "year",
            "region",
            "file",
            "parcel_id",
            "crop_label",
            "parcel_uid",
            "case_uid",
            "pilot_case_type",
            "clean_case_path",
            "clean_case_sha256",
            "injected_case_path",
            "injected_case_sha256",
            "time_count",
        },
        "full benchmark cases",
    )
    require_columns(
        time_table,
        {
            "method",
            "case_uid",
            "parcel_uid",
            "experiment_id",
            "t_index_zero_based",
            "time_column",
            "injection_time_gt",
            "parcel_time_gt",
            "clean_parcel_prediction",
            "injected_parcel_prediction",
            "clean_parcel_prediction_valid",
            "injected_parcel_prediction_valid",
            "clean_parcel_score",
            "injected_parcel_score",
            "reference_location",
            "reference_scale",
            "reference_count",
        },
        "four-baseline time table",
    )
    require_columns(
        case_table,
        {
            "method",
            "case_uid",
            "parcel_uid",
            "experiment_id",
            "pilot_case_type",
            "time_count",
            "event_time_count",
            "prediction_mask_path",
            "prediction_mask_sha256",
            "paired_event_zero_to_one",
            "paired_event_one_to_one",
            "paired_event_zero_to_zero",
            "paired_event_one_to_zero",
        },
        "four-baseline case table",
    )

    expected_time_per_method = int(
        pilot_cases["time_count"].sum()
    )
    expected_total_time = (
        expected_time_per_method
        * len(METHODS)
    )
    expected_total_cases = (
        len(pilot_cases)
        * len(METHODS)
    )

    if expected_time_per_method != (
        EXPECTED_TIME_ROWS_PER_METHOD
    ):
        raise AssertionError(
            "Full benchmark time total changed: "
            f"{expected_time_per_method}, expected="
            f"{EXPECTED_TIME_ROWS_PER_METHOD}"
        )
    if len(time_table) != expected_total_time:
        raise AssertionError(
            f"Time rows={len(time_table)}, "
            f"expected={expected_total_time}"
        )
    if len(case_table) != expected_total_cases:
        raise AssertionError(
            f"Case rows={len(case_table)}, "
            f"expected={expected_total_cases}"
        )
    if len(reference_table) != expected_total_time:
        raise AssertionError(
            f"Reference rows={len(reference_table)}, "
            f"expected={expected_total_time}"
        )

    if len(pilot_cases) != EXPECTED_CASES:
        raise AssertionError(
            f"Benchmark cases={len(pilot_cases)}, "
            f"expected={EXPECTED_CASES}"
        )

    if len(pilot_time) != (
        EXPECTED_TIME_ROWS_PER_METHOD
    ):
        raise AssertionError(
            f"Benchmark time-GT rows={len(pilot_time)}, "
            f"expected={EXPECTED_TIME_ROWS_PER_METHOD}"
        )

    if len(case_table) != (
        EXPECTED_METHOD_CASE_ROWS
    ):
        raise AssertionError(
            f"Method-case rows={len(case_table)}, "
            f"expected={EXPECTED_METHOD_CASE_ROWS}"
        )

    if len(time_table) != (
        EXPECTED_TOTAL_TIME_ROWS
    ):
        raise AssertionError(
            f"Method-time rows={len(time_table)}, "
            f"expected={EXPECTED_TOTAL_TIME_ROWS}"
        )

    if len(reference_table) != (
        EXPECTED_REFERENCE_ROWS
    ):
        raise AssertionError(
            f"Reference rows={len(reference_table)}, "
            f"expected={EXPECTED_REFERENCE_ROWS}"
        )

    if time_table[
        [
            "method",
            "case_uid",
            "t_index_zero_based",
        ]
    ].duplicated().any():
        raise AssertionError(
            "Duplicate method/case/time rows."
        )
    if case_table[
        ["method", "case_uid"]
    ].duplicated().any():
        raise AssertionError(
            "Duplicate method/case rows."
        )

    injected_valid = (
        time_table[
            "injected_parcel_prediction_valid"
        ].astype(bool)
    )
    clean_valid = (
        time_table[
            "clean_parcel_prediction_valid"
        ].astype(bool)
    )
    parcel_truth = (
        time_table[
            "parcel_time_gt"
        ].astype(bool)
    )
    injection_truth = (
        time_table[
            "injection_time_gt"
        ].astype(bool)
    )

    positive_gt_at_invalid_injected = int(
        (
            parcel_truth
            & ~injected_valid
        ).sum()
    )
    injection_gt_at_invalid_injected = int(
        (
            injection_truth
            & ~injected_valid
        ).sum()
    )
    injection_gt_at_invalid_clean = int(
        (
            injection_truth
            & ~clean_valid
        ).sum()
    )

    if positive_gt_at_invalid_injected:
        raise AssertionError(
            "Positive parcel GT occurs at invalid injected "
            f"method-times: {positive_gt_at_invalid_injected}"
        )

    if injection_gt_at_invalid_injected:
        raise AssertionError(
            "Injection GT occurs at invalid injected "
            f"method-times: {injection_gt_at_invalid_injected}"
        )

    if injection_gt_at_invalid_clean:
        raise AssertionError(
            "Injection GT occurs at invalid clean "
            f"method-times: {injection_gt_at_invalid_clean}"
        )

    for method in METHODS:
        if int(
            (
                time_table[
                    "method"
                ].eq(method)
            ).sum()
        ) != expected_time_per_method:
            raise AssertionError(
                f"{method}: incorrect time rows"
            )
        if int(
            (
                case_table[
                    "method"
                ].eq(method)
            ).sum()
        ) != EXPECTED_CASES_PER_METHOD:
            raise AssertionError(
                f"{method}: incorrect case rows"
            )

    pilot_by_uid = pilot_cases.set_index(
        "case_uid",
        drop=False,
    )

    final_outputs = (
        DETAIL_NPY,
        DETAIL_CSV,
        SUMMARY_NPY,
        SUMMARY_CSV,
        AUDIT_JSON,
    )

    existing_final = [
        path
        for path in final_outputs
        if path.exists()
    ]

    if (
        existing_final
        and not FORCE_FINAL
    ):
        raise FileExistsError(
            "Final Stage-16d outputs already exist. "
            "Unit checkpoints are preserved. Archive only the final "
            "combined files before rebuilding:\n"
            + "\n".join(
                str(path)
                for path in existing_final
            )
        )

    if FORCE_FINAL:
        for path in existing_final:
            path.unlink()

    AUDIT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )
    UNIT_ROOT.mkdir(
        parents=True,
        exist_ok=True,
    )

    case_index_sha256 = sha256_file(
        CASE_INDEX_PATH
    )
    run_audit_sha256 = sha256_file(
        RUN_AUDIT_JSON_PATH
    )
    benchmark_audit_sha256 = sha256_file(
        INDEPENDENT_BENCHMARK_AUDIT_PATH
    )

    detail_rows: list[dict[str, Any]] = []
    independent_iforest_summaries = []
    unit_manifests: list[
        dict[str, Any]
    ] = []

    for year, region in UNITS:
        unit_name = f"{year}_{region}"
        experiment_dir = OUTPUT_ROOT / unit_name
        checkpoint_paths = unit_paths(
            unit_name
        )

        if checkpoint_is_valid(
            unit_name=unit_name,
            case_index_sha256=(
                case_index_sha256
            ),
            run_audit_sha256=(
                run_audit_sha256
            ),
            benchmark_audit_sha256=(
                benchmark_audit_sha256
            ),
        ):
            unit_detail = read_table(
                checkpoint_paths[
                    "detail"
                ]
            )
            unit_iforest = read_table(
                checkpoint_paths[
                    "iforest"
                ]
            )
            unit_manifest = json.loads(
                checkpoint_paths[
                    "manifest"
                ].read_text(
                    encoding="utf-8"
                )
            )

            detail_rows.extend(
                unit_detail.to_dict(
                    orient="records"
                )
            )
            independent_iforest_summaries.append(
                unit_iforest
            )
            unit_manifests.append(
                unit_manifest
            )

            print(
                f"[{unit_name}] valid independent-audit "
                "checkpoint reused"
            )
            continue

        if checkpoint_paths[
            "dir"
        ].exists():
            archive_incomplete_unit(
                checkpoint_paths[
                    "dir"
                ]
            )

        checkpoint_paths[
            "dir"
        ].mkdir(
            parents=True,
            exist_ok=True,
        )

        unit_detail_start = len(
            detail_rows
        )

        print("\n" + "-" * 120)
        print(f"AUDIT UNIT: {unit_name}")
        print("-" * 120)

        tables = additional.load_required_tables(
            experiment_dir
        )
        formal_center = tables[
            "center_df"
        ]
        formal_boundary = tables[
            "boundary_df"
        ]
        formal_all = tables[
            "all_df"
        ]
        unit_time_cols = [
            str(value)
            for value in tables[
                "time_cols"
            ]
        ]

        exact_mean_path = (
            experiment_dir
            / "04_parcel_timeseries"
            / "parcel_center_timeseries_mean.npy"
        )
        require_path(exact_mean_path)
        formal_mean_raw = read_table(
            exact_mean_path
        )
        (
            formal_mean_center,
            mean_time_cols,
            _,
        ) = additional.standardize_timeseries_df(
            formal_mean_raw,
            str(exact_mean_path),
            year,
            region,
            unit_name,
        )

        if [
            str(value)
            for value in mean_time_cols
        ] != unit_time_cols:
            raise AssertionError(
                f"{unit_name}: mean time columns differ"
            )

        unit_cases = pilot_cases[
            pilot_cases["year"].map(
                normalize_year
            ).eq(year)
            & pilot_cases["region"].map(
                normalize_region
            ).eq(region)
        ].sort_values("case_uid")

        if len(unit_cases) != (
            EXPECTED_CASES_PER_UNIT
        ):
            raise AssertionError(
                f"{unit_name}: benchmark cases="
                f"{len(unit_cases)}, expected="
                f"{EXPECTED_CASES_PER_UNIT}"
            )

        formal_rows_by_case: dict[
            str,
            dict[str, pd.Series],
        ] = {}
        mean_rows_by_case: dict[
            str,
            pd.Series,
        ] = {}

        for _, case_row in unit_cases.iterrows():
            case_uid = str(
                case_row["case_uid"]
            )
            formal_rows_by_case[
                case_uid
            ] = {
                "center": find_target_row(
                    formal_center,
                    case_row,
                    "center",
                ),
                "boundary": find_target_row(
                    formal_boundary,
                    case_row,
                    "boundary",
                ),
                "all": find_target_row(
                    formal_all,
                    case_row,
                    "all",
                ),
            }
            mean_rows_by_case[
                case_uid
            ] = find_target_row(
                formal_mean_center,
                case_row,
                "mean center",
            )

        target_crops = {
            formal_rows_by_case[
                str(case_row["case_uid"])
            ]["center"]["crop_id"]
            for _, case_row in unit_cases.iterrows()
        }
        (
            independent_iforest_models,
            independent_iforest_summary,
        ) = fit_iforest_models_independent(
            formal_center,
            target_crops,
            unit_time_cols,
        )
        independent_iforest_summary[
            "year"
        ] = year
        independent_iforest_summary[
            "region"
        ] = region
        independent_iforest_summary[
            "experiment_id"
        ] = unit_name
        independent_iforest_summaries.append(
            independent_iforest_summary
        )

        official_unit_summary = (
            iforest_summary_table[
                iforest_summary_table[
                    "experiment_id"
                ].astype(str).eq(unit_name)
            ][
                [
                    "crop_id",
                    "time",
                    "n_train",
                    "status",
                ]
            ]
            .sort_values(
                ["crop_id", "time"]
            )
            .reset_index(drop=True)
        )
        independent_unit_summary = (
            independent_iforest_summary[
                [
                    "crop_id",
                    "time",
                    "n_train",
                    "status",
                ]
            ]
            .sort_values(
                ["crop_id", "time"]
            )
            .reset_index(drop=True)
        )

        if not official_unit_summary.equals(
            independent_unit_summary
        ):
            merged = official_unit_summary.merge(
                independent_unit_summary,
                on=["crop_id", "time"],
                how="outer",
                suffixes=(
                    "_official",
                    "_independent",
                ),
                indicator=True,
            )
            raise AssertionError(
                f"{unit_name}: IForest model-summary mismatch:\n"
                + merged.head(30).to_string(
                    index=False
                )
            )

        n_train_map = {
            (
                row["crop_id"],
                str(row["time"]),
            ): int(row["n_train"])
            for _, row
            in independent_iforest_summary.iterrows()
        }

        for position, case_row in unit_cases.reset_index(
            drop=True
        ).iterrows():
            case_uid = str(
                case_row["case_uid"]
            )
            pilot_arrays = load_pilot_arrays(
                case_row
            )
            case_time_cols = [
                str(value)
                for value in pilot_arrays[
                    "time_columns"
                ]
            ]

            if case_time_cols != unit_time_cols[
                : len(case_time_cols)
            ]:
                raise AssertionError(
                    f"{case_uid}: time columns are not unit prefix"
                )

            pilot_gt_rows = (
                pilot_time[
                    pilot_time[
                        "case_uid"
                    ].astype(str).eq(case_uid)
                ]
                .sort_values(
                    "t_index_zero_based"
                )
                .reset_index(drop=True)
            )
            if len(
                pilot_gt_rows
            ) != len(case_time_cols):
                raise AssertionError(
                    f"{case_uid}: benchmark time GT rows mismatch"
                )

            formal_rows = (
                formal_rows_by_case[
                    case_uid
                ]
            )
            formal_mean_target = (
                mean_rows_by_case[
                    case_uid
                ]
            )

            for method in METHODS:
                method_time = (
                    time_table[
                        time_table[
                            "method"
                        ].eq(method)
                        & time_table[
                            "case_uid"
                        ].astype(str).eq(
                            case_uid
                        )
                    ]
                    .sort_values(
                        "t_index_zero_based"
                    )
                    .reset_index(drop=True)
                )
                method_case_rows = (
                    case_table[
                        case_table[
                            "method"
                        ].eq(method)
                        & case_table[
                            "case_uid"
                        ].astype(str).eq(
                            case_uid
                        )
                    ]
                )
                if len(
                    method_case_rows
                ) != 1:
                    raise AssertionError(
                        f"{method}/{case_uid}: "
                        f"case rows={len(method_case_rows)}"
                    )
                method_case = (
                    method_case_rows.iloc[0]
                )

                if len(
                    method_time
                ) != len(case_time_cols):
                    raise AssertionError(
                        f"{method}/{case_uid}: "
                        "time-row count mismatch"
                    )

                if not np.array_equal(
                    method_time[
                        "injection_time_gt"
                    ].astype(bool).to_numpy(),
                    pilot_arrays[
                        "injection_time_gt"
                    ],
                ):
                    raise AssertionError(
                        f"{method}/{case_uid}: injection GT mismatch"
                    )
                if not np.array_equal(
                    method_time[
                        "parcel_time_gt"
                    ].astype(bool).to_numpy(),
                    pilot_arrays[
                        "parcel_time_gt"
                    ],
                ):
                    raise AssertionError(
                        f"{method}/{case_uid}: parcel GT mismatch"
                    )

                (
                    mask_arrays,
                    common_differences,
                ) = audit_mask_common(
                    case_row=case_row,
                    method_case=method_case,
                    method_time=method_time,
                    pilot_arrays=pilot_arrays,
                )

                if method in (
                    "MeanSTD",
                    "MedianMAD",
                ):
                    formula_differences = (
                        audit_mean_or_median(
                            method=method,
                            case_row=case_row,
                            pilot_arrays=pilot_arrays,
                            mask_arrays=mask_arrays,
                            formal_mean_center=(
                                formal_mean_center
                            ),
                            formal_mean_target=(
                                formal_mean_target
                            ),
                            time_cols=(
                                case_time_cols
                            ),
                        )
                    )
                elif method == "ParcelMeanSTD":
                    modes = parse_aggregate_modes(
                        str(
                            method_case[
                                "aggregate_mode"
                            ]
                        )
                    )
                    formula_differences = (
                        audit_parcelmeanstd(
                            case_row=case_row,
                            pilot_arrays=pilot_arrays,
                            mask_arrays=mask_arrays,
                            formal_rows=(
                                formal_rows
                            ),
                            formal_center=(
                                formal_center
                            ),
                            time_cols=(
                                case_time_cols
                            ),
                            modes=modes,
                        )
                    )
                elif method == "IForestTime":
                    modes = parse_aggregate_modes(
                        str(
                            method_case[
                                "aggregate_mode"
                            ]
                        )
                    )
                    formula_differences = (
                        audit_iforest(
                            case_row=case_row,
                            pilot_arrays=pilot_arrays,
                            mask_arrays=mask_arrays,
                            formal_rows=(
                                formal_rows
                            ),
                            models=(
                                independent_iforest_models
                            ),
                            n_train_map=(
                                n_train_map
                            ),
                            time_cols=(
                                case_time_cols
                            ),
                            modes=modes,
                        )
                    )
                else:
                    raise ValueError(method)

                detail_rows.append(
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
                        "pilot_case_type": str(
                            case_row[
                                "pilot_case_type"
                            ]
                        ),
                        "method": method,
                        "time_count": int(
                            len(case_time_cols)
                        ),
                        "event_time_count": int(
                            pilot_arrays[
                                "injection_time_gt"
                            ].sum()
                        ),
                        "clean_evaluable_time_count": int(
                            mask_arrays[
                                "clean_valid"
                            ].sum()
                        ),
                        "clean_invalid_time_count": int(
                            (
                                ~mask_arrays[
                                    "clean_valid"
                                ].astype(bool)
                            ).sum()
                        ),
                        "injected_evaluable_time_count": int(
                            mask_arrays[
                                "injected_valid"
                            ].sum()
                        ),
                        "injected_invalid_time_count": int(
                            (
                                ~mask_arrays[
                                    "injected_valid"
                                ].astype(bool)
                            ).sum()
                        ),
                        "injection_gt_at_invalid_clean_times": int(
                            (
                                pilot_arrays[
                                    "injection_time_gt"
                                ].astype(bool)
                                & ~mask_arrays[
                                    "clean_valid"
                                ].astype(bool)
                            ).sum()
                        ),
                        "injection_gt_at_invalid_injected_times": int(
                            (
                                pilot_arrays[
                                    "injection_time_gt"
                                ].astype(bool)
                                & ~mask_arrays[
                                    "injected_valid"
                                ].astype(bool)
                            ).sum()
                        ),
                        "parcel_gt_at_invalid_injected_times": int(
                            (
                                pilot_arrays[
                                    "parcel_time_gt"
                                ].astype(bool)
                                & ~mask_arrays[
                                    "injected_valid"
                                ].astype(bool)
                            ).sum()
                        ),
                        "mask_sha256_match": True,
                        "table_mask_match": True,
                        "formula_match": True,
                        "reference_match": True,
                        "model_match": True,
                        "reference_fitted_from_injected": False,
                        **common_differences,
                        **formula_differences,
                        "audit_passed": True,
                    }
                )

            print(
                f"[{unit_name}] "
                f"[{position + 1:03d}/"
                f"{EXPECTED_CASES_PER_UNIT:03d}] "
                f"{case_row['pilot_case_type']:16s} "
                f"{case_uid}"
            )

            del pilot_arrays
            gc.collect()

        unit_detail = pd.DataFrame(
            detail_rows[
                unit_detail_start:
            ]
        ).sort_values(
            [
                "method",
                "case_uid",
            ]
        ).reset_index(
            drop=True
        )

        expected_unit_detail_rows = (
            EXPECTED_CASES_PER_UNIT
            * len(METHODS)
        )

        if len(unit_detail) != (
            expected_unit_detail_rows
        ):
            raise AssertionError(
                f"{unit_name}: unit audit detail rows="
                f"{len(unit_detail)}, expected="
                f"{expected_unit_detail_rows}"
            )

        if not unit_detail[
            "audit_passed"
        ].astype(bool).all():
            raise AssertionError(
                f"{unit_name}: a unit audit row failed."
            )

        save_dataframe_npy(
            unit_detail,
            checkpoint_paths[
                "detail"
            ],
        )
        unit_detail.to_csv(
            checkpoint_paths[
                "detail"
            ].with_suffix(
                ".csv"
            ),
            index=False,
            encoding="utf-8-sig",
        )

        unit_iforest = (
            independent_iforest_summary
            .sort_values(
                [
                    "crop_id",
                    "time",
                ]
            )
            .reset_index(
                drop=True
            )
        )

        save_dataframe_npy(
            unit_iforest,
            checkpoint_paths[
                "iforest"
            ],
        )
        unit_iforest.to_csv(
            checkpoint_paths[
                "iforest"
            ].with_suffix(
                ".csv"
            ),
            index=False,
            encoding="utf-8-sig",
        )

        unit_manifest = {
            "status": "passed",
            "created_at": datetime.now().isoformat(
                timespec="seconds"
            ),
            "unit": unit_name,
            "case_index_sha256": (
                case_index_sha256
            ),
            "run_audit_sha256": (
                run_audit_sha256
            ),
            "benchmark_audit_sha256": (
                benchmark_audit_sha256
            ),
            "method_case_rows": int(
                len(unit_detail)
            ),
            "unique_cases": int(
                unit_detail[
                    "case_uid"
                ].nunique()
            ),
            "failed_rows": int(
                (
                    ~unit_detail[
                        "audit_passed"
                    ].astype(bool)
                ).sum()
            ),
            "clean_invalid_time_rows": int(
                unit_detail[
                    "clean_invalid_time_count"
                ].sum()
            ),
            "injected_invalid_time_rows": int(
                unit_detail[
                    "injected_invalid_time_count"
                ].sum()
            ),
            "positive_gt_at_invalid_rows": int(
                unit_detail[
                    "parcel_gt_at_invalid_injected_times"
                ].sum()
            ),
            "iforest_model_summary_rows": int(
                len(unit_iforest)
            ),
            "output_hashes": {
                "detail": sha256_file(
                    checkpoint_paths[
                        "detail"
                    ]
                ),
                "iforest": sha256_file(
                    checkpoint_paths[
                        "iforest"
                    ]
                ),
            },
        }

        checkpoint_paths[
            "manifest"
        ].write_text(
            json.dumps(
                unit_manifest,
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )

        unit_manifests.append(
            unit_manifest
        )

        print(
            f"[{unit_name}] UNIT INDEPENDENT AUDIT CHECKPOINT PASSED"
        )

        del (
            formal_center,
            formal_boundary,
            formal_all,
            formal_mean_center,
            independent_iforest_models,
            tables,
        )
        gc.collect()

    detail = pd.DataFrame(
        detail_rows
    )

    if len(detail) != EXPECTED_DETAIL_ROWS:
        raise AssertionError(
            f"Audit detail rows={len(detail)}, "
            f"expected={EXPECTED_DETAIL_ROWS}"
        )
    if not detail[
        "audit_passed"
    ].all():
        raise AssertionError(
            "Some independent audit rows failed."
        )
    if detail[
        ["method", "case_uid"]
    ].duplicated().any():
        raise AssertionError(
            "Duplicate independent audit rows."
        )

    summary = (
        detail.groupby(
            "method",
            as_index=False,
            sort=False,
        )
        .agg(
            audited_cases=(
                "case_uid",
                "size",
            ),
            unique_cases=(
                "case_uid",
                "nunique",
            ),
            total_time_rows=(
                "time_count",
                "sum",
            ),
            total_event_time_rows=(
                "event_time_count",
                "sum",
            ),
            clean_evaluable_time_rows=(
                "clean_evaluable_time_count",
                "sum",
            ),
            clean_invalid_time_rows=(
                "clean_invalid_time_count",
                "sum",
            ),
            injected_evaluable_time_rows=(
                "injected_evaluable_time_count",
                "sum",
            ),
            injected_invalid_time_rows=(
                "injected_invalid_time_count",
                "sum",
            ),
            injection_gt_at_invalid_clean_times=(
                "injection_gt_at_invalid_clean_times",
                "sum",
            ),
            injection_gt_at_invalid_injected_times=(
                "injection_gt_at_invalid_injected_times",
                "sum",
            ),
            parcel_gt_at_invalid_injected_times=(
                "parcel_gt_at_invalid_injected_times",
                "sum",
            ),
            failed_cases=(
                "audit_passed",
                lambda values: int(
                    (~values).sum()
                ),
            ),
            mask_hash_mismatch=(
                "mask_sha256_match",
                lambda values: int(
                    (~values).sum()
                ),
            ),
            table_mask_mismatch=(
                "table_mask_match",
                lambda values: int(
                    (~values).sum()
                ),
            ),
            formula_mismatch=(
                "formula_match",
                lambda values: int(
                    (~values).sum()
                ),
            ),
            reference_mismatch=(
                "reference_match",
                lambda values: int(
                    (~values).sum()
                ),
            ),
            model_mismatch=(
                "model_match",
                lambda values: int(
                    (~values).sum()
                ),
            ),
            maximum_pixel_score_difference=(
                "pixel_score_max_diff",
                "max",
            ),
            maximum_parcel_score_difference=(
                "parcel_score_max_diff",
                "max",
            ),
            maximum_reference_location_difference=(
                "reference_location_max_diff",
                "max",
            ),
            maximum_reference_scale_difference=(
                "reference_scale_max_diff",
                "max",
            ),
        )
    )

    for method in METHODS:
        row = summary[
            summary["method"].eq(method)
        ]
        if len(row) != 1:
            raise AssertionError(
                f"Summary row missing: {method}"
            )
        row = row.iloc[0]
        if int(
            row[
                "audited_cases"
            ]
        ) != EXPECTED_CASES_PER_METHOD:
            raise AssertionError(
                f"{method}: audited_cases != "
                f"{EXPECTED_CASES_PER_METHOD}"
            )

        if int(
            row[
                "total_time_rows"
            ]
        ) != EXPECTED_TIME_ROWS_PER_METHOD:
            raise AssertionError(
                f"{method}: time rows != "
                f"{EXPECTED_TIME_ROWS_PER_METHOD}"
            )
        if int(row["failed_cases"]) != 0:
            raise AssertionError(
                f"{method}: failed audit cases"
            )

        if int(
            row[
                "injection_gt_at_invalid_clean_times"
            ]
        ) != 0:
            raise AssertionError(
                f"{method}: injection GT at invalid clean times"
            )

        if int(
            row[
                "injection_gt_at_invalid_injected_times"
            ]
        ) != 0:
            raise AssertionError(
                f"{method}: injection GT at invalid injected times"
            )

        if int(
            row[
                "parcel_gt_at_invalid_injected_times"
            ]
        ) != 0:
            raise AssertionError(
                f"{method}: parcel GT at invalid injected times"
            )

    save_dataframe_npy(
        detail,
        DETAIL_NPY,
    )
    detail.to_csv(
        DETAIL_CSV,
        index=False,
        encoding="utf-8-sig",
    )

    save_dataframe_npy(
        summary,
        SUMMARY_NPY,
    )
    summary.to_csv(
        SUMMARY_CSV,
        index=False,
        encoding="utf-8-sig",
    )

    independent_iforest_summary_all = pd.concat(
        independent_iforest_summaries,
        ignore_index=True,
    )

    official_iforest_normalized = (
        iforest_summary_table[
            [
                "year",
                "region",
                "experiment_id",
                "crop_id",
                "time",
                "n_train",
                "status",
            ]
        ]
        .sort_values(
            [
                "experiment_id",
                "crop_id",
                "time",
            ]
        )
        .reset_index(
            drop=True
        )
    )

    independent_iforest_normalized = (
        independent_iforest_summary_all[
            [
                "year",
                "region",
                "experiment_id",
                "crop_id",
                "time",
                "n_train",
                "status",
            ]
        ]
        .sort_values(
            [
                "experiment_id",
                "crop_id",
                "time",
            ]
        )
        .reset_index(
            drop=True
        )
    )

    if not official_iforest_normalized.equals(
        independent_iforest_normalized
    ):
        raise AssertionError(
            "Combined independently fitted IForest summary "
            "does not equal the Stage-16c summary."
        )

    payload = {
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
        "audit_directory": str(
            AUDIT_DIR
        ),
        "result_directory": str(
            RESULT_DIR
        ),
        "methods": list(METHODS),
        "audited_method_case_rows": int(
            len(detail)
        ),
        "audited_cases_per_method": (
            EXPECTED_CASES_PER_METHOD
        ),
        "time_rows_per_method": (
            EXPECTED_TIME_ROWS_PER_METHOD
        ),
        "total_time_rows": (
            EXPECTED_TOTAL_TIME_ROWS
        ),
        "source_hashes_verified": True,
        "output_hashes_verified": True,
        "prediction_mask_hashes_verified": True,
        "table_mask_agreement": True,
        "paired_transition_closure": True,
        "meanstd_formula_verified": True,
        "medianmad_formula_verified": True,
        "parcelmeanstd_formula_verified": True,
        "iforest_models_refitted_and_verified": True,
        "reference_fitted_from_injected": False,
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
                positive_gt_at_invalid_injected
            ),
            "injection_gt_at_invalid_injected_rows": (
                injection_gt_at_invalid_injected
            ),
            "injection_gt_at_invalid_clean_rows": (
                injection_gt_at_invalid_clean
            ),
            "invalid_rows_excluded_from_stage16c_metrics": True,
        },
        "input_hashes": {
            "case_index": (
                case_index_sha256
            ),
            "time_ground_truth": sha256_file(
                TIME_GT_PATH
            ),
            "event_ground_truth": sha256_file(
                EVENT_GT_PATH
            ),
            "generation_audit": sha256_file(
                GENERATION_AUDIT_PATH
            ),
            "benchmark_independent_audit": (
                benchmark_audit_sha256
            ),
            "preflight": sha256_file(
                PREFLIGHT_PATH
            ),
            "ba_prpad_run_audit": sha256_file(
                BA_AUDIT_PATH
            ),
            "four_baseline_run_audit": (
                run_audit_sha256
            ),
        },
        "unit_manifests": (
            unit_manifests
        ),
        "four_baselines_independently_audited": True,
        "five_method_comparison_built": False,
        "next_required_step": (
            "Merge the passed BA-PRPAD and four-baseline outputs, "
            "independently verify five-method key equality, and build "
            "the final interpretable comparison tables."
        ),
        "independent_iforest_model_summary_rows": int(
            len(
                independent_iforest_summary_all
            )
        ),
        "output_hashes": {
            "detail": sha256_file(
                DETAIL_NPY
            ),
            "summary": sha256_file(
                SUMMARY_NPY
            ),
        },
    }

    AUDIT_JSON.write_text(
        json.dumps(
            payload,
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    print("\n" + "=" * 120)
    print(
        "STAGE 16D FOUR-BASELINE FULL-BENCHMARK "
        "INDEPENDENT AUDIT PASSED"
    )
    print("=" * 120)
    print(f"Audited method-case rows : {len(detail)}")
    print(
        f"Cases per method         : "
        f"{EXPECTED_CASES_PER_METHOD:,}"
    )
    print(
        f"Time rows per method     : "
        f"{EXPECTED_TIME_ROWS_PER_METHOD:,}"
    )
    print(
        f"Total time rows          : "
        f"{EXPECTED_TOTAL_TIME_ROWS:,}"
    )
    print("Mask hash mismatches     : 0")
    print("Table/mask mismatches    : 0")
    print("Formula mismatches       : 0")
    print("Reference mismatches     : 0")
    print("IForest model mismatches : 0")
    print("Injected data used in fit: False")
    print(
        f"Clean invalid rows       : "
        f"{int((~clean_valid).sum()):,}"
    )
    print(
        f"Injected invalid rows    : "
        f"{int((~injected_valid).sum()):,}"
    )
    print(
        f"Positive GT at invalid rows: "
        f"{positive_gt_at_invalid_injected:,}"
    )
    print(f"Detail NPY              : {DETAIL_NPY}")
    print(f"Summary NPY             : {SUMMARY_NPY}")
    print(f"Audit JSON              : {AUDIT_JSON}")


if __name__ == "__main__":
    main()
