# -*- coding: utf-8 -*-
"""Stage 17b: independent audit of full-benchmark K sensitivity.

This script does not rerun BA-PRPAD and does not regenerate the frozen
semisynthetic benchmark. It independently reopens:

- the 576 frozen clean/reference/injected cases;
- all seven K-specific case and time tables;
- all 4,032 K-specific prediction-mask NPZ files;
- the passed formal K=2.00 Stage-16b outputs.

For each of the 576 cases and each K value, it independently recomputes:

    reference-time validity
    valid observations
    weighted absolute-deviation threshold
    pixel anomaly masks
    anomaly scores
    center/boundary/all anomaly counts and rates
    parcel-time predictions
    event transitions and case summaries
    pixel-level diagnostic counts

It verifies:

1. exact source and mask hashes;
2. all mask arrays and scalar parameters;
3. all time-table values;
4. all case-summary values;
5. identical case/time keys and ground truth across K;
6. exact K=2.00 equality with the frozen formal Stage-16b result;
7. prediction monotonicity as K increases;
8. unchanged reference validity across K;
9. no positive injection or parcel ground truth occurs at invalid references.

Each year-region unit is checkpointed independently. Passed checkpoints are
reused. Incomplete unit-audit directories are archived automatically.

Outputs
-------
output_npy_v1/17_k_sensitivity_v1/independent_audit_v1/
    unit_runs/<year_region>/
    k_sensitivity_independent_audit_detail.npy/.csv
    k_sensitivity_independent_audit_failures.npy/.csv
    k_sensitivity_independent_overall_summary.npy/.csv
    k_sensitivity_independent_unit_summary.npy/.csv
    k_sensitivity_monotonicity_violations.npy/.csv
    k_sensitivity_independent_audit.json

This stage does not interpret or rank K values. Interpretation and figures are
deferred until this independent audit passes.
"""

from __future__ import annotations

import gc
import hashlib
import json
import shutil
import warnings
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from npy_table_io import read_table, save_dataframe_npy


K_VALUES = (
    1.00,
    1.50,
    1.75,
    2.00,
    2.25,
    2.50,
    3.00,
)

MAIN_K = 2.00
TAU = 0.40
CENTER_WEIGHT = 1.0
BOUNDARY_WEIGHT = 1.5
MIN_REFERENCE_VALID_COUNT = 10

EXPECTED_CASES = 576
EXPECTED_CASES_PER_UNIT = 96
EXPECTED_K_CASE_ROWS = 4032
EXPECTED_TIME_ROWS_PER_K = 21333
EXPECTED_K_TIME_ROWS = 149331
EXPECTED_SUMMARY_ROWS = 7
EXPECTED_UNIT_SUMMARY_ROWS = 42
EXPECTED_DETAIL_ROWS = 4032

UNITS = (
    ("2019", "TCG"),
    ("2019", "TCF"),
    ("2019", "TDG"),
    ("2020", "TCG"),
    ("2020", "TCF"),
    ("2020", "TDG"),
)

CASE_TYPES = (
    "core_level_shift",
    "boundary_only",
    "clean_control",
)

SOURCE_ATOL = 0.0
SOURCE_RTOL = 0.0
TABLE_ATOL = 1e-12
TABLE_RTOL = 1e-12
SCORE_ATOL = 0.0
SCORE_RTOL = 0.0
MONOTONIC_ATOL = 1e-12

STAGE17A_FILENAME = (
    "17a_run_k_sensitivity_full_benchmark.py"
)
STAGE17A_SHA256 = (
    "53ca289bbbb4bbcf75aef8c1d5238070"
    "1615140204281f870814da3eca08bf08"
)

FROZEN_RUNNER_FILENAME = (
    "16b_run_ba_prpad_full_benchmark_"
    "FIXED_INVALID_REFERENCE_TIMES.py"
)
FROZEN_RUNNER_SHA256 = (
    "e6a316eacb7a46361d0ea9f8f7a7c30e"
    "117eafabc801b5010dd159166f0c43a5"
)

FORCE_FINAL = False
FORCE_UNITS: set[str] = set()


def resolve_project_root() -> Path:
    here = Path(__file__).resolve()

    for candidate in (
        here.parent,
        here.parents[1],
    ):
        if (
            (candidate / "output_npy_v1").exists()
            and (candidate / "npy_table_io.py").exists()
        ):
            return candidate

    raise FileNotFoundError(
        "Could not locate the project root."
    )


PROJECT_ROOT = resolve_project_root()
OUTPUT_ROOT = PROJECT_ROOT / "output_npy_v1"

STAGE17A_PATH = (
    PROJECT_ROOT
    / STAGE17A_FILENAME
)
FROZEN_RUNNER_PATH = (
    PROJECT_ROOT
    / FROZEN_RUNNER_FILENAME
)

BENCHMARK_DIR = (
    OUTPUT_ROOT
    / "12_semisynthetic_benchmark_v1"
)
GENERATED_DIR = (
    BENCHMARK_DIR
    / "generated_cases_v1"
)
GENERATED_CASE_INDEX_PATH = (
    GENERATED_DIR
    / "full_generated_case_index.npy"
)
BENCHMARK_AUDIT_PATH = (
    BENCHMARK_DIR
    / "independent_audit_full_v1"
    / "full_benchmark_independent_audit.json"
)

FORMAL_ROOT = (
    OUTPUT_ROOT
    / "16_full_benchmark_results_v1"
    / "full_benchmark_five_methods"
)
FORMAL_K2_DIR = (
    FORMAL_ROOT
    / "ba_prpad_k2p0_tau0p4_bw1p5"
)
FORMAL_K2_TIME_PATH = (
    FORMAL_K2_DIR
    / "ba_prpad_full_time_predictions.npy"
)
FORMAL_K2_CASE_PATH = (
    FORMAL_K2_DIR
    / "ba_prpad_full_case_summary.npy"
)
FORMAL_K2_AUDIT_PATH = (
    FORMAL_K2_DIR
    / "ba_prpad_full_run_audit.json"
)

RESULT_DIR = (
    OUTPUT_ROOT
    / "17_k_sensitivity_v1"
)
COMBINED_TIME_PATH = (
    RESULT_DIR
    / "k_sensitivity_full_time_predictions.npy"
)
COMBINED_CASE_PATH = (
    RESULT_DIR
    / "k_sensitivity_full_case_diagnostics.npy"
)
INPUT_SUMMARY_PATH = (
    RESULT_DIR
    / "k_sensitivity_overall_summary.npy"
)
INPUT_UNIT_SUMMARY_PATH = (
    RESULT_DIR
    / "k_sensitivity_unit_summary.npy"
)
RUN_MANIFEST_PATH = (
    RESULT_DIR
    / "k_sensitivity_run_manifest.json"
)

AUDIT_DIR = (
    RESULT_DIR
    / "independent_audit_v1"
)
UNIT_ROOT = AUDIT_DIR / "unit_runs"
INCOMPLETE_ROOT = (
    AUDIT_DIR
    / "_incomplete_unit_audits"
)

DETAIL_NPY = (
    AUDIT_DIR
    / "k_sensitivity_independent_audit_detail.npy"
)
DETAIL_CSV = (
    AUDIT_DIR
    / "k_sensitivity_independent_audit_detail.csv"
)

FAILURE_NPY = (
    AUDIT_DIR
    / "k_sensitivity_independent_audit_failures.npy"
)
FAILURE_CSV = (
    AUDIT_DIR
    / "k_sensitivity_independent_audit_failures.csv"
)

SUMMARY_NPY = (
    AUDIT_DIR
    / "k_sensitivity_independent_overall_summary.npy"
)
SUMMARY_CSV = (
    AUDIT_DIR
    / "k_sensitivity_independent_overall_summary.csv"
)

UNIT_SUMMARY_NPY = (
    AUDIT_DIR
    / "k_sensitivity_independent_unit_summary.npy"
)
UNIT_SUMMARY_CSV = (
    AUDIT_DIR
    / "k_sensitivity_independent_unit_summary.csv"
)

MONOTONIC_NPY = (
    AUDIT_DIR
    / "k_sensitivity_monotonicity_violations.npy"
)
MONOTONIC_CSV = (
    AUDIT_DIR
    / "k_sensitivity_monotonicity_violations.csv"
)

AUDIT_JSON = (
    AUDIT_DIR
    / "k_sensitivity_independent_audit.json"
)


def require_path(path: Path) -> None:
    if not path.exists():
        raise FileNotFoundError(path)


def require_columns(
    frame: pd.DataFrame,
    required: set[str],
    label: str,
) -> None:
    missing = sorted(
        required - set(frame.columns)
    )

    if missing:
        raise KeyError(
            f"{label} missing columns: {missing}"
        )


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


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(
        path.read_text(encoding="utf-8")
    )


def save_table(
    frame: pd.DataFrame,
    npy_path: Path,
    csv_path: Path,
) -> None:
    save_dataframe_npy(
        frame,
        npy_path,
    )
    frame.to_csv(
        csv_path,
        index=False,
        encoding="utf-8-sig",
    )


def safe_ratio(
    numerator: int | float,
    denominator: int | float,
) -> float:
    if not denominator:
        return np.nan

    return float(numerator) / float(denominator)


def k_tag(k_value: float) -> str:
    return (
        f"k{k_value:.2f}"
        .replace(".", "p")
    )


def scalar(
    data: np.lib.npyio.NpzFile,
    key: str,
) -> Any:
    return np.asarray(
        data[key]
    ).item()


def safe_mask_filename(
    case_uid: str,
) -> str:
    token = hashlib.sha256(
        case_uid.encode("utf-8")
    ).hexdigest()[:24]

    return f"ba_prpad_{token}.npz"


def safe_divide(
    numerator: np.ndarray,
    denominator: np.ndarray,
) -> np.ndarray:
    numerator = np.asarray(
        numerator,
        dtype=np.float64,
    )
    denominator = np.asarray(
        denominator,
        dtype=np.float64,
    )

    output = np.full(
        np.broadcast_shapes(
            numerator.shape,
            denominator.shape,
        ),
        np.nan,
        dtype=np.float64,
    )

    np.divide(
        numerator,
        denominator,
        out=output,
        where=denominator > 0,
    )

    return output


def longest_true_run(
    values: np.ndarray,
) -> int:
    best = 0
    current = 0

    for value in np.asarray(
        values,
        dtype=bool,
    ):
        if value:
            current += 1
            best = max(
                best,
                current,
            )
        else:
            current = 0

    return best


def binary_metrics(
    truth: np.ndarray,
    prediction: np.ndarray,
) -> dict[str, float | int]:
    truth = np.asarray(
        truth,
        dtype=bool,
    )
    prediction = np.asarray(
        prediction,
        dtype=bool,
    )

    if truth.shape != prediction.shape:
        raise AssertionError(
            f"Binary metric shapes differ: "
            f"{truth.shape} != {prediction.shape}"
        )

    tp = int(
        np.sum(
            truth
            & prediction
        )
    )
    fp = int(
        np.sum(
            ~truth
            & prediction
        )
    )
    fn = int(
        np.sum(
            truth
            & ~prediction
        )
    )
    tn = int(
        np.sum(
            ~truth
            & ~prediction
        )
    )

    precision = safe_ratio(
        tp,
        tp + fp,
    )
    recall = safe_ratio(
        tp,
        tp + fn,
    )

    f1 = (
        safe_ratio(
            2.0
            * precision
            * recall,
            precision
            + recall,
        )
        if (
            np.isfinite(
                precision
            )
            and np.isfinite(
                recall
            )
        )
        else np.nan
    )

    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }


def assert_close(
    actual: Any,
    expected: Any,
    label: str,
    *,
    atol: float = TABLE_ATOL,
    rtol: float = TABLE_RTOL,
) -> float:
    actual_array = np.asarray(
        actual,
        dtype=np.float64,
    )
    expected_array = np.asarray(
        expected,
        dtype=np.float64,
    )

    if actual_array.shape != expected_array.shape:
        raise AssertionError(
            f"{label}: shape "
            f"{actual_array.shape} != "
            f"{expected_array.shape}"
        )

    if not np.allclose(
        actual_array,
        expected_array,
        rtol=rtol,
        atol=atol,
        equal_nan=True,
    ):
        difference = np.abs(
            actual_array
            - expected_array
        )

        finite = difference[
            np.isfinite(
                difference
            )
        ]

        maximum = (
            float(
                finite.max()
            )
            if finite.size
            else np.nan
        )

        raise AssertionError(
            f"{label}: max_abs_difference="
            f"{maximum}"
        )

    difference = np.abs(
        actual_array
        - expected_array
    )

    finite = difference[
        np.isfinite(
            difference
        )
    ]

    return (
        float(
            finite.max()
        )
        if finite.size
        else 0.0
    )


def assert_exact_array(
    actual: Any,
    expected: Any,
    label: str,
) -> None:
    actual_array = np.asarray(
        actual
    )
    expected_array = np.asarray(
        expected
    )

    if actual_array.shape != expected_array.shape:
        raise AssertionError(
            f"{label}: shape "
            f"{actual_array.shape} != "
            f"{expected_array.shape}"
        )

    if (
        np.issubdtype(
            actual_array.dtype,
            np.floating,
        )
        or np.issubdtype(
            expected_array.dtype,
            np.floating,
        )
    ):
        equal = np.array_equal(
            actual_array,
            expected_array,
            equal_nan=True,
        )
    else:
        equal = np.array_equal(
            actual_array,
            expected_array,
        )

    if not equal:
        if (
            np.issubdtype(
                actual_array.dtype,
                np.floating,
            )
            or np.issubdtype(
                expected_array.dtype,
                np.floating,
            )
        ):
            mismatch = ~np.isclose(
                actual_array,
                expected_array,
                rtol=0.0,
                atol=0.0,
                equal_nan=True,
            )
        else:
            mismatch = (
                actual_array
                != expected_array
            )

        raise AssertionError(
            f"{label}: unequal elements="
            f"{int(mismatch.sum())}"
        )


def nanmax_or_nan(
    values: np.ndarray,
) -> float:
    values = np.asarray(
        values,
        dtype=np.float64,
    )

    if not np.isfinite(
        values
    ).any():
        return np.nan

    return float(
        np.nanmax(
            values
        )
    )


def independent_predictions(
    *,
    ndvi: np.ndarray,
    center_mask: np.ndarray,
    boundary_mask: np.ndarray,
    reference_median: np.ndarray,
    reference_sigma: np.ndarray,
    reference_valid_count: np.ndarray,
    k_value: float,
) -> dict[str, np.ndarray]:
    ndvi = np.asarray(
        ndvi,
        dtype=np.float64,
    )
    center_mask = np.asarray(
        center_mask,
        dtype=bool,
    )
    boundary_mask = np.asarray(
        boundary_mask,
        dtype=bool,
    )
    reference_median = np.asarray(
        reference_median,
        dtype=np.float64,
    )
    reference_sigma = np.asarray(
        reference_sigma,
        dtype=np.float64,
    )
    reference_valid_count = np.asarray(
        reference_valid_count,
        dtype=np.int32,
    )

    if ndvi.ndim != 2:
        raise AssertionError(
            f"NDVI must be 2-D, got {ndvi.shape}"
        )

    pixel_count, time_count = (
        ndvi.shape
    )

    if center_mask.shape != (
        pixel_count,
    ):
        raise AssertionError(
            "Center mask shape differs."
        )

    if boundary_mask.shape != (
        pixel_count,
    ):
        raise AssertionError(
            "Boundary mask shape differs."
        )

    if np.any(
        center_mask
        & boundary_mask
    ):
        raise AssertionError(
            "Center/boundary masks overlap."
        )

    if not np.all(
        center_mask
        | boundary_mask
    ):
        raise AssertionError(
            "Center/boundary masks are not exhaustive."
        )

    for vector, label in (
        (
            reference_median,
            "reference median",
        ),
        (
            reference_sigma,
            "reference sigma",
        ),
        (
            reference_valid_count,
            "reference valid count",
        ),
    ):
        if vector.shape != (
            time_count,
        ):
            raise AssertionError(
                f"{label} shape differs."
            )

    reference_time_valid = (
        np.isfinite(
            reference_median
        )
        & np.isfinite(
            reference_sigma
        )
        & (
            reference_sigma
            > 0
        )
        & (
            reference_valid_count
            >= MIN_REFERENCE_VALID_COUNT
        )
    )

    if not reference_time_valid.any():
        raise AssertionError(
            "No valid reference time."
        )

    weights = np.where(
        center_mask,
        CENTER_WEIGHT,
        BOUNDARY_WEIGHT,
    ).astype(
        np.float64
    )

    valid_observation = (
        np.isfinite(
            ndvi
        )
        & reference_time_valid[
            None,
            :
        ]
    )

    absolute_deviation = np.abs(
        ndvi
        - reference_median[
            None,
            :
        ]
    )

    threshold = (
        float(
            k_value
        )
        * reference_sigma[
            None,
            :
        ]
        * weights[
            :,
            None,
        ]
    )

    anomaly_score = np.full_like(
        absolute_deviation,
        np.nan,
        dtype=np.float64,
    )

    np.divide(
        absolute_deviation,
        reference_sigma[
            None,
            :
        ]
        * weights[
            :,
            None,
        ],
        out=anomaly_score,
        where=valid_observation,
    )

    pixel_anomaly = (
        valid_observation
        & (
            absolute_deviation
            > threshold
        )
    )

    center_valid_count = (
        valid_observation[
            center_mask,
            :
        ].sum(
            axis=0
        ).astype(
            np.int32
        )
    )

    center_anomaly_count = (
        pixel_anomaly[
            center_mask,
            :
        ].sum(
            axis=0
        ).astype(
            np.int32
        )
    )

    center_anomaly_rate = safe_divide(
        center_anomaly_count,
        center_valid_count,
    )

    boundary_valid_count = (
        valid_observation[
            boundary_mask,
            :
        ].sum(
            axis=0
        ).astype(
            np.int32
        )
    )

    boundary_anomaly_count = (
        pixel_anomaly[
            boundary_mask,
            :
        ].sum(
            axis=0
        ).astype(
            np.int32
        )
    )

    boundary_anomaly_rate = safe_divide(
        boundary_anomaly_count,
        boundary_valid_count,
    )

    all_valid_count = (
        valid_observation.sum(
            axis=0
        ).astype(
            np.int32
        )
    )

    all_anomaly_count = (
        pixel_anomaly.sum(
            axis=0
        ).astype(
            np.int32
        )
    )

    all_anomaly_rate = safe_divide(
        all_anomaly_count,
        all_valid_count,
    )

    parcel_prediction = (
        np.isfinite(
            center_anomaly_rate
        )
        & (
            center_anomaly_rate
            >= TAU
        )
    )

    return {
        "reference_time_valid": (
            reference_time_valid
        ),
        "valid_observation": (
            valid_observation
        ),
        "absolute_deviation": (
            absolute_deviation
        ),
        "threshold": threshold,
        "anomaly_score": anomaly_score,
        "pixel_anomaly": (
            pixel_anomaly
        ),
        "center_valid_count": (
            center_valid_count
        ),
        "center_anomaly_count": (
            center_anomaly_count
        ),
        "center_anomaly_rate": (
            center_anomaly_rate
        ),
        "boundary_valid_count": (
            boundary_valid_count
        ),
        "boundary_anomaly_count": (
            boundary_anomaly_count
        ),
        "boundary_anomaly_rate": (
            boundary_anomaly_rate
        ),
        "all_valid_count": (
            all_valid_count
        ),
        "all_anomaly_count": (
            all_anomaly_count
        ),
        "all_anomaly_rate": (
            all_anomaly_rate
        ),
        "parcel_prediction": (
            parcel_prediction
        ),
    }


def load_frozen_case_arrays(
    generated_row: pd.Series,
) -> dict[str, Any]:
    clean_path = Path(
        str(
            generated_row[
                "clean_case_path"
            ]
        )
    )
    reference_path = Path(
        str(
            generated_row[
                "reference_path"
            ]
        )
    )
    injected_path = Path(
        str(
            generated_row[
                "injected_case_path"
            ]
        )
    )

    for path in (
        clean_path,
        reference_path,
        injected_path,
    ):
        require_path(
            path
        )

    if sha256_file(
        clean_path
    ) != str(
        generated_row[
            "clean_case_sha256"
        ]
    ):
        raise AssertionError(
            "Clean-case hash differs."
        )

    if sha256_file(
        reference_path
    ) != str(
        generated_row[
            "reference_sha256"
        ]
    ):
        raise AssertionError(
            "Reference hash differs."
        )

    if sha256_file(
        injected_path
    ) != str(
        generated_row[
            "injected_case_sha256"
        ]
    ):
        raise AssertionError(
            "Injected-case hash differs."
        )

    with np.load(
        clean_path,
        allow_pickle=False,
    ) as clean_npz:
        ndvi_clean = np.asarray(
            clean_npz[
                "ndvi_clean"
            ],
            dtype=np.float64,
        )
        clean_valid = np.asarray(
            clean_npz[
                "valid_mask"
            ],
            dtype=bool,
        )
        center_mask = np.asarray(
            clean_npz[
                "center_mask"
            ],
            dtype=bool,
        )
        boundary_mask = np.asarray(
            clean_npz[
                "boundary_mask"
            ],
            dtype=bool,
        )
        time_columns = [
            str(value)
            for value in np.asarray(
                clean_npz[
                    "time_columns"
                ]
            ).tolist()
        ]
        clean_case_uid = str(
            scalar(
                clean_npz,
                "case_uid",
            )
        )
        clean_parcel_uid = str(
            scalar(
                clean_npz,
                "parcel_uid",
            )
        )
        clean_case_type = str(
            scalar(
                clean_npz,
                "pilot_case_type",
            )
        )

    with np.load(
        reference_path,
        allow_pickle=False,
    ) as reference_npz:
        reference_median = np.asarray(
            reference_npz[
                "reference_median"
            ],
            dtype=np.float64,
        )
        reference_sigma = np.asarray(
            reference_npz[
                "reference_sigma_raw"
            ],
            dtype=np.float64,
        )
        reference_valid_count = np.asarray(
            reference_npz[
                "reference_valid_count"
            ],
            dtype=np.int32,
        )
        reference_time_columns = [
            str(value)
            for value in np.asarray(
                reference_npz[
                    "time_columns"
                ]
            ).tolist()
        ]
        reference_case_uid = str(
            scalar(
                reference_npz,
                "case_uid",
            )
        )
        reference_parcel_uid = str(
            scalar(
                reference_npz,
                "parcel_uid",
            )
        )

    with np.load(
        injected_path,
        allow_pickle=False,
    ) as injected_npz:
        ndvi_injected = np.asarray(
            injected_npz[
                "ndvi_injected"
            ],
            dtype=np.float64,
        )
        injected_valid = np.asarray(
            injected_npz[
                "valid_mask"
            ],
            dtype=bool,
        )
        injected_center = np.asarray(
            injected_npz[
                "center_mask"
            ],
            dtype=bool,
        )
        injected_boundary = np.asarray(
            injected_npz[
                "boundary_mask"
            ],
            dtype=bool,
        )
        injected_time_columns = [
            str(value)
            for value in np.asarray(
                injected_npz[
                    "time_columns"
                ]
            ).tolist()
        ]
        injection_time_gt = np.asarray(
            injected_npz[
                "injection_time_gt"
            ],
            dtype=bool,
        )
        parcel_time_gt = np.asarray(
            injected_npz[
                "parcel_time_gt"
            ],
            dtype=bool,
        )
        phenological_pixel_gt = np.asarray(
            injected_npz[
                "phenological_pixel_gt"
            ],
            dtype=bool,
        )
        injected_case_uid = str(
            scalar(
                injected_npz,
                "case_uid",
            )
        )
        injected_parcel_uid = str(
            scalar(
                injected_npz,
                "parcel_uid",
            )
        )
        injected_case_type = str(
            scalar(
                injected_npz,
                "pilot_case_type",
            )
        )

    case_uid = str(
        generated_row[
            "case_uid"
        ]
    )
    parcel_uid = str(
        generated_row[
            "parcel_uid"
        ]
    )
    case_type = str(
        generated_row[
            "case_type"
        ]
    )

    if not (
        clean_case_uid
        == reference_case_uid
        == injected_case_uid
        == case_uid
    ):
        raise AssertionError(
            "Source case UIDs differ."
        )

    if not (
        clean_parcel_uid
        == reference_parcel_uid
        == injected_parcel_uid
        == parcel_uid
    ):
        raise AssertionError(
            "Source parcel UIDs differ."
        )

    if not (
        clean_case_type
        == injected_case_type
        == case_type
    ):
        raise AssertionError(
            "Source case types differ."
        )

    if not (
        time_columns
        == reference_time_columns
        == injected_time_columns
    ):
        raise AssertionError(
            "Source time columns differ."
        )

    if ndvi_clean.shape != (
        ndvi_injected.shape
    ):
        raise AssertionError(
            "Clean/injected shapes differ."
        )

    assert_exact_array(
        clean_valid,
        injected_valid,
        "clean/injected valid masks",
    )
    assert_exact_array(
        center_mask,
        injected_center,
        "clean/injected center masks",
    )
    assert_exact_array(
        boundary_mask,
        injected_boundary,
        "clean/injected boundary masks",
    )

    if not np.array_equal(
        clean_valid,
        np.isfinite(
            ndvi_clean
        ),
    ):
        raise AssertionError(
            "Clean valid mask differs from finite observations."
        )

    if not np.array_equal(
        injected_valid,
        np.isfinite(
            ndvi_injected
        ),
    ):
        raise AssertionError(
            "Injected valid mask differs from finite observations."
        )

    return {
        "clean_path": clean_path,
        "reference_path": (
            reference_path
        ),
        "injected_path": (
            injected_path
        ),
        "ndvi_clean": ndvi_clean,
        "ndvi_injected": (
            ndvi_injected
        ),
        "valid_mask": clean_valid,
        "center_mask": center_mask,
        "boundary_mask": (
            boundary_mask
        ),
        "time_columns": (
            time_columns
        ),
        "reference_median": (
            reference_median
        ),
        "reference_sigma": (
            reference_sigma
        ),
        "reference_valid_count": (
            reference_valid_count
        ),
        "injection_time_gt": (
            injection_time_gt
        ),
        "parcel_time_gt": (
            parcel_time_gt
        ),
        "phenological_pixel_gt": (
            phenological_pixel_gt
        ),
    }


def compare_time_table(
    *,
    time_rows: pd.DataFrame,
    arrays: dict[str, Any],
    clean_result: dict[str, np.ndarray],
    injected_result: dict[str, np.ndarray],
) -> float:
    ordered = time_rows.sort_values(
        "t_index_zero_based"
    ).reset_index(
        drop=True
    )

    time_count = len(
        arrays[
            "time_columns"
        ]
    )

    if len(ordered) != time_count:
        raise AssertionError(
            "Time-table row count differs."
        )

    expected_indices = np.arange(
        time_count,
        dtype=np.int64,
    )

    assert_exact_array(
        pd.to_numeric(
            ordered[
                "t_index_zero_based"
            ],
            errors="raise",
        ).to_numpy(
            dtype=np.int64
        ),
        expected_indices,
        "time-table indices",
    )

    if (
        ordered[
            "time_column"
        ].astype(str).tolist()
        != arrays[
            "time_columns"
        ]
    ):
        raise AssertionError(
            "Time-table columns differ."
        )

    assert_exact_array(
        ordered[
            "injection_time_gt"
        ].astype(bool).to_numpy(),
        arrays[
            "injection_time_gt"
        ],
        "time-table injection GT",
    )

    assert_exact_array(
        ordered[
            "parcel_time_gt"
        ].astype(bool).to_numpy(),
        arrays[
            "parcel_time_gt"
        ],
        "time-table parcel GT",
    )

    exact_columns = (
        (
            "clean_center_valid_count",
            clean_result[
                "center_valid_count"
            ],
            np.int32,
        ),
        (
            "clean_center_anomaly_count",
            clean_result[
                "center_anomaly_count"
            ],
            np.int32,
        ),
        (
            "clean_boundary_valid_count",
            clean_result[
                "boundary_valid_count"
            ],
            np.int32,
        ),
        (
            "clean_boundary_anomaly_count",
            clean_result[
                "boundary_anomaly_count"
            ],
            np.int32,
        ),
        (
            "clean_all_valid_count",
            clean_result[
                "all_valid_count"
            ],
            np.int32,
        ),
        (
            "clean_all_anomaly_count",
            clean_result[
                "all_anomaly_count"
            ],
            np.int32,
        ),
        (
            "injected_center_valid_count",
            injected_result[
                "center_valid_count"
            ],
            np.int32,
        ),
        (
            "injected_center_anomaly_count",
            injected_result[
                "center_anomaly_count"
            ],
            np.int32,
        ),
        (
            "injected_boundary_valid_count",
            injected_result[
                "boundary_valid_count"
            ],
            np.int32,
        ),
        (
            "injected_boundary_anomaly_count",
            injected_result[
                "boundary_anomaly_count"
            ],
            np.int32,
        ),
        (
            "injected_all_valid_count",
            injected_result[
                "all_valid_count"
            ],
            np.int32,
        ),
        (
            "injected_all_anomaly_count",
            injected_result[
                "all_anomaly_count"
            ],
            np.int32,
        ),
        (
            "reference_valid_count",
            arrays[
                "reference_valid_count"
            ],
            np.int32,
        ),
    )

    for column, expected, dtype in (
        exact_columns
    ):
        assert_exact_array(
            pd.to_numeric(
                ordered[
                    column
                ],
                errors="raise",
            ).to_numpy(
                dtype=dtype
            ),
            expected,
            f"time-table {column}",
        )

    bool_columns = (
        (
            "clean_parcel_prediction",
            clean_result[
                "parcel_prediction"
            ],
        ),
        (
            "injected_parcel_prediction",
            injected_result[
                "parcel_prediction"
            ],
        ),
        (
            "reference_time_valid",
            clean_result[
                "reference_time_valid"
            ],
        ),
        (
            "evaluation_time_valid",
            clean_result[
                "reference_time_valid"
            ],
        ),
    )

    for column, expected in (
        bool_columns
    ):
        assert_exact_array(
            ordered[
                column
            ].astype(bool).to_numpy(),
            expected,
            f"time-table {column}",
        )

    float_columns = (
        (
            "clean_center_anomaly_rate",
            clean_result[
                "center_anomaly_rate"
            ],
        ),
        (
            "clean_boundary_anomaly_rate",
            clean_result[
                "boundary_anomaly_rate"
            ],
        ),
        (
            "clean_all_anomaly_rate",
            clean_result[
                "all_anomaly_rate"
            ],
        ),
        (
            "injected_center_anomaly_rate",
            injected_result[
                "center_anomaly_rate"
            ],
        ),
        (
            "injected_boundary_anomaly_rate",
            injected_result[
                "boundary_anomaly_rate"
            ],
        ),
        (
            "injected_all_anomaly_rate",
            injected_result[
                "all_anomaly_rate"
            ],
        ),
        (
            "reference_median",
            arrays[
                "reference_median"
            ],
        ),
        (
            "reference_sigma_raw",
            arrays[
                "reference_sigma"
            ],
        ),
    )

    maximum = 0.0

    for column, expected in (
        float_columns
    ):
        difference = assert_close(
            pd.to_numeric(
                ordered[
                    column
                ],
                errors="coerce",
            ).to_numpy(
                dtype=np.float64
            ),
            expected,
            f"time-table {column}",
        )

        maximum = max(
            maximum,
            difference,
        )

    return maximum


def compare_case_summary(
    *,
    case_row: pd.Series,
    arrays: dict[str, Any],
    clean_result: dict[str, np.ndarray],
    injected_result: dict[str, np.ndarray],
) -> float:
    event_mask = arrays[
        "injection_time_gt"
    ]
    non_event_mask = (
        ~event_mask
    )

    clean_event = (
        clean_result[
            "parcel_prediction"
        ][
            event_mask
        ]
    )

    injected_event = (
        injected_result[
            "parcel_prediction"
        ][
            event_mask
        ]
    )

    zero_to_one = int(
        np.sum(
            ~clean_event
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
            ~clean_event
            & ~injected_event
        )
    )
    one_to_zero = int(
        np.sum(
            clean_event
            & ~injected_event
        )
    )

    reference_valid = clean_result[
        "reference_time_valid"
    ]

    phenology_flat = arrays[
        "phenological_pixel_gt"
    ].reshape(-1)

    injected_pixel_flat = (
        injected_result[
            "pixel_anomaly"
        ].reshape(-1)
    )

    valid_flat = arrays[
        "valid_mask"
    ].reshape(-1)

    reference_flat = np.broadcast_to(
        reference_valid[
            None,
            :
        ],
        arrays[
            "valid_mask"
        ].shape,
    ).reshape(-1)

    evaluation_flat = (
        valid_flat
        & reference_flat
    )

    pixel_metrics = binary_metrics(
        phenology_flat[
            evaluation_flat
        ],
        injected_pixel_flat[
            evaluation_flat
        ],
    )

    expected_integer = {
        "time_count": int(
            len(
                arrays[
                    "time_columns"
                ]
            )
        ),
        "event_time_count": int(
            event_mask.sum()
        ),
        "reference_valid_time_count": int(
            reference_valid.sum()
        ),
        "reference_invalid_time_count": int(
            (
                ~reference_valid
            ).sum()
        ),
        "parcel_positive_gt_count": int(
            arrays[
                "parcel_time_gt"
            ].sum()
        ),
        "clean_parcel_positive_count": int(
            clean_result[
                "parcel_prediction"
            ].sum()
        ),
        "injected_parcel_positive_count": int(
            injected_result[
                "parcel_prediction"
            ].sum()
        ),
        "clean_event_positive_count": int(
            clean_event.sum()
        ),
        "injected_event_positive_count": int(
            injected_event.sum()
        ),
        "paired_event_zero_to_one": (
            zero_to_one
        ),
        "paired_event_one_to_one": (
            one_to_one
        ),
        "paired_event_zero_to_zero": (
            zero_to_zero
        ),
        "paired_event_one_to_zero": (
            one_to_zero
        ),
        "clean_non_event_positive_count": int(
            clean_result[
                "parcel_prediction"
            ][
                non_event_mask
            ].sum()
        ),
        "injected_non_event_positive_count": int(
            injected_result[
                "parcel_prediction"
            ][
                non_event_mask
            ].sum()
        ),
        "clean_max_parcel_segment_length": (
            longest_true_run(
                clean_result[
                    "parcel_prediction"
                ]
            )
        ),
        "injected_max_parcel_segment_length": (
            longest_true_run(
                injected_result[
                    "parcel_prediction"
                ]
            )
        ),
        "pixel_tp": int(
            pixel_metrics[
                "tp"
            ]
        ),
        "pixel_fp": int(
            pixel_metrics[
                "fp"
            ]
        ),
        "pixel_fn": int(
            pixel_metrics[
                "fn"
            ]
        ),
        "pixel_tn": int(
            pixel_metrics[
                "tn"
            ]
        ),
    }

    for column, expected in (
        expected_integer.items()
    ):
        observed = int(
            pd.to_numeric(
                pd.Series(
                    [
                        case_row[
                            column
                        ]
                    ]
                ),
                errors="raise",
            ).iloc[0]
        )

        if observed != expected:
            raise AssertionError(
                f"case-summary {column}: "
                f"{observed} != {expected}"
            )

    expected_bool = {
        "event_reference_all_valid": (
            bool(
                reference_valid[
                    event_mask
                ].all()
            )
            if event_mask.any()
            else True
        ),
        "event_detected_any": (
            bool(
                injected_event.any()
            )
            if event_mask.any()
            else False
        ),
        "event_detected_all": (
            bool(
                injected_event.all()
            )
            if event_mask.any()
            else False
        ),
    }

    for column, expected in (
        expected_bool.items()
    ):
        observed = bool(
            case_row[
                column
            ]
        )

        if observed != expected:
            raise AssertionError(
                f"case-summary {column}: "
                f"{observed} != {expected}"
            )

    expected_float = {
        "event_detection_fraction": (
            float(
                injected_event.mean()
            )
            if event_mask.any()
            else np.nan
        ),
        "clean_max_center_anomaly_rate": (
            nanmax_or_nan(
                clean_result[
                    "center_anomaly_rate"
                ]
            )
        ),
        "injected_max_center_anomaly_rate": (
            nanmax_or_nan(
                injected_result[
                    "center_anomaly_rate"
                ]
            )
        ),
        "clean_max_boundary_anomaly_rate": (
            nanmax_or_nan(
                clean_result[
                    "boundary_anomaly_rate"
                ]
            )
        ),
        "injected_max_boundary_anomaly_rate": (
            nanmax_or_nan(
                injected_result[
                    "boundary_anomaly_rate"
                ]
            )
        ),
        "pixel_precision": float(
            pixel_metrics[
                "precision"
            ]
        ),
        "pixel_recall": float(
            pixel_metrics[
                "recall"
            ]
        ),
        "pixel_f1": float(
            pixel_metrics[
                "f1"
            ]
        ),
    }

    maximum = 0.0

    for column, expected in (
        expected_float.items()
    ):
        difference = assert_close(
            float(
                case_row[
                    column
                ]
            ),
            expected,
            f"case-summary {column}",
        )

        maximum = max(
            maximum,
            difference,
        )

    return maximum


def audit_k_case(
    *,
    k_value: float,
    generated_row: pd.Series,
    case_row: pd.Series,
    time_rows: pd.DataFrame,
    arrays: dict[str, Any],
) -> dict[str, Any]:
    case_uid = str(
        generated_row[
            "case_uid"
        ]
    )

    errors: list[str] = []

    checks = {
        "source_hashes_match": False,
        "mask_hash_match": False,
        "mask_parameters_match": False,
        "mask_arrays_match": False,
        "time_table_match": False,
        "case_summary_match": False,
        "positive_gt_reference_valid": False,
    }

    metrics = {
        "maximum_mask_score_abs_difference": (
            np.nan
        ),
        "maximum_time_table_abs_difference": (
            np.nan
        ),
        "maximum_case_summary_abs_difference": (
            np.nan
        ),
        "clean_pixel_anomaly_count": (
            np.nan
        ),
        "injected_pixel_anomaly_count": (
            np.nan
        ),
        "clean_parcel_positive_count_recomputed": (
            np.nan
        ),
        "injected_parcel_positive_count_recomputed": (
            np.nan
        ),
        "reference_valid_time_count_recomputed": (
            np.nan
        ),
    }

    try:
        checks[
            "source_hashes_match"
        ] = True

        if str(
            case_row[
                "case_uid"
            ]
        ) != case_uid:
            raise AssertionError(
                "Case-summary case UID differs."
            )

        if int(
            float(
                case_row[
                    "parcel_id"
                ]
            )
        ) != int(
            float(
                generated_row[
                    "parcel_id"
                ]
            )
        ):
            raise AssertionError(
                "Case-summary parcel ID differs."
            )

        if not np.isclose(
            float(
                case_row[
                    "k"
                ]
            ),
            k_value,
            rtol=0.0,
            atol=1e-12,
        ):
            raise AssertionError(
                "Case-summary K differs."
            )

        if not np.isclose(
            float(
                case_row[
                    "tau"
                ]
            ),
            TAU,
            rtol=0.0,
            atol=1e-12,
        ):
            raise AssertionError(
                "Case-summary tau differs."
            )

        mask_path = Path(
            str(
                case_row[
                    "prediction_mask_path"
                ]
            )
        )

        require_path(
            mask_path
        )

        expected_mask_name = (
            safe_mask_filename(
                case_uid
            )
        )

        if mask_path.name != (
            expected_mask_name
        ):
            raise AssertionError(
                "Prediction mask filename differs."
            )

        actual_mask_hash = (
            sha256_file(
                mask_path
            )
        )

        if actual_mask_hash != str(
            case_row[
                "prediction_mask_sha256"
            ]
        ):
            raise AssertionError(
                "Prediction mask hash differs."
            )

        checks[
            "mask_hash_match"
        ] = True

        clean_result = independent_predictions(
            ndvi=arrays[
                "ndvi_clean"
            ],
            center_mask=arrays[
                "center_mask"
            ],
            boundary_mask=arrays[
                "boundary_mask"
            ],
            reference_median=arrays[
                "reference_median"
            ],
            reference_sigma=arrays[
                "reference_sigma"
            ],
            reference_valid_count=arrays[
                "reference_valid_count"
            ],
            k_value=k_value,
        )

        injected_result = independent_predictions(
            ndvi=arrays[
                "ndvi_injected"
            ],
            center_mask=arrays[
                "center_mask"
            ],
            boundary_mask=arrays[
                "boundary_mask"
            ],
            reference_median=arrays[
                "reference_median"
            ],
            reference_sigma=arrays[
                "reference_sigma"
            ],
            reference_valid_count=arrays[
                "reference_valid_count"
            ],
            k_value=k_value,
        )

        if not np.array_equal(
            clean_result[
                "reference_time_valid"
            ],
            injected_result[
                "reference_time_valid"
            ],
        ):
            raise AssertionError(
                "Clean/injected reference validity differs."
            )

        positive_gt_invalid = int(
            (
                arrays[
                    "parcel_time_gt"
                ]
                & ~clean_result[
                    "reference_time_valid"
                ]
            ).sum()
        )

        injection_gt_invalid = int(
            (
                arrays[
                    "injection_time_gt"
                ]
                & ~clean_result[
                    "reference_time_valid"
                ]
            ).sum()
        )

        if (
            positive_gt_invalid
            or injection_gt_invalid
        ):
            raise AssertionError(
                "Positive GT occurs at invalid references."
            )

        checks[
            "positive_gt_reference_valid"
        ] = True

        with np.load(
            mask_path,
            allow_pickle=False,
        ) as mask_npz:
            for key in (
                "clean_pixel_anomaly",
                "injected_pixel_anomaly",
                "clean_anomaly_score",
                "injected_anomaly_score",
                "clean_parcel_prediction",
                "injected_parcel_prediction",
                "parcel_time_gt",
                "injection_time_gt",
                "phenological_pixel_gt",
                "center_mask",
                "boundary_mask",
                "valid_mask",
                "time_columns",
                "reference_median",
                "reference_sigma_raw",
                "reference_valid_count",
                "reference_time_valid",
                "k",
                "tau",
                "center_weight",
                "boundary_weight",
                "parcel_uid",
                "case_uid",
                "pilot_case_type",
            ):
                if key not in mask_npz.files:
                    raise KeyError(
                        f"Prediction mask missing key: {key}"
                    )

            mask_k = float(
                scalar(
                    mask_npz,
                    "k",
                )
            )
            mask_tau = float(
                scalar(
                    mask_npz,
                    "tau",
                )
            )
            mask_center_weight = float(
                scalar(
                    mask_npz,
                    "center_weight",
                )
            )
            mask_boundary_weight = float(
                scalar(
                    mask_npz,
                    "boundary_weight",
                )
            )

            if not np.isclose(
                mask_k,
                k_value,
                rtol=0.0,
                atol=1e-12,
            ):
                raise AssertionError(
                    "Prediction mask K differs."
                )

            if not np.isclose(
                mask_tau,
                TAU,
                rtol=0.0,
                atol=1e-12,
            ):
                raise AssertionError(
                    "Prediction mask tau differs."
                )

            if not np.isclose(
                mask_center_weight,
                CENTER_WEIGHT,
                rtol=0.0,
                atol=1e-12,
            ):
                raise AssertionError(
                    "Prediction mask center weight differs."
                )

            if not np.isclose(
                mask_boundary_weight,
                BOUNDARY_WEIGHT,
                rtol=0.0,
                atol=1e-12,
            ):
                raise AssertionError(
                    "Prediction mask boundary weight differs."
                )

            if str(
                scalar(
                    mask_npz,
                    "case_uid",
                )
            ) != case_uid:
                raise AssertionError(
                    "Prediction mask case UID differs."
                )

            if str(
                scalar(
                    mask_npz,
                    "parcel_uid",
                )
            ) != str(
                generated_row[
                    "parcel_uid"
                ]
            ):
                raise AssertionError(
                    "Prediction mask parcel UID differs."
                )

            if str(
                scalar(
                    mask_npz,
                    "pilot_case_type",
                )
            ) != str(
                generated_row[
                    "case_type"
                ]
            ):
                raise AssertionError(
                    "Prediction mask case type differs."
                )

            checks[
                "mask_parameters_match"
            ] = True

            assert_exact_array(
                mask_npz[
                    "clean_pixel_anomaly"
                ],
                clean_result[
                    "pixel_anomaly"
                ],
                "mask clean pixel anomaly",
            )

            assert_exact_array(
                mask_npz[
                    "injected_pixel_anomaly"
                ],
                injected_result[
                    "pixel_anomaly"
                ],
                "mask injected pixel anomaly",
            )

            clean_score_difference = assert_close(
                np.asarray(
                    mask_npz[
                        "clean_anomaly_score"
                    ],
                    dtype=np.float32,
                ),
                clean_result[
                    "anomaly_score"
                ].astype(
                    np.float32
                ),
                "mask clean anomaly score",
                atol=SCORE_ATOL,
                rtol=SCORE_RTOL,
            )

            injected_score_difference = assert_close(
                np.asarray(
                    mask_npz[
                        "injected_anomaly_score"
                    ],
                    dtype=np.float32,
                ),
                injected_result[
                    "anomaly_score"
                ].astype(
                    np.float32
                ),
                "mask injected anomaly score",
                atol=SCORE_ATOL,
                rtol=SCORE_RTOL,
            )

            metrics[
                "maximum_mask_score_abs_difference"
            ] = max(
                clean_score_difference,
                injected_score_difference,
            )

            assert_exact_array(
                mask_npz[
                    "clean_parcel_prediction"
                ],
                clean_result[
                    "parcel_prediction"
                ],
                "mask clean parcel prediction",
            )

            assert_exact_array(
                mask_npz[
                    "injected_parcel_prediction"
                ],
                injected_result[
                    "parcel_prediction"
                ],
                "mask injected parcel prediction",
            )

            assert_exact_array(
                mask_npz[
                    "parcel_time_gt"
                ],
                arrays[
                    "parcel_time_gt"
                ],
                "mask parcel GT",
            )

            assert_exact_array(
                mask_npz[
                    "injection_time_gt"
                ],
                arrays[
                    "injection_time_gt"
                ],
                "mask injection GT",
            )

            assert_exact_array(
                mask_npz[
                    "phenological_pixel_gt"
                ],
                arrays[
                    "phenological_pixel_gt"
                ],
                "mask phenological pixel GT",
            )

            assert_exact_array(
                mask_npz[
                    "center_mask"
                ],
                arrays[
                    "center_mask"
                ],
                "mask center mask",
            )

            assert_exact_array(
                mask_npz[
                    "boundary_mask"
                ],
                arrays[
                    "boundary_mask"
                ],
                "mask boundary mask",
            )

            assert_exact_array(
                mask_npz[
                    "valid_mask"
                ],
                arrays[
                    "valid_mask"
                ],
                "mask valid mask",
            )

            if [
                str(value)
                for value in np.asarray(
                    mask_npz[
                        "time_columns"
                    ]
                ).tolist()
            ] != arrays[
                "time_columns"
            ]:
                raise AssertionError(
                    "Prediction mask time columns differ."
                )

            assert_exact_array(
                np.asarray(
                    mask_npz[
                        "reference_median"
                    ],
                    dtype=np.float32,
                ),
                arrays[
                    "reference_median"
                ].astype(
                    np.float32
                ),
                "mask reference median",
            )

            assert_exact_array(
                np.asarray(
                    mask_npz[
                        "reference_sigma_raw"
                    ],
                    dtype=np.float32,
                ),
                arrays[
                    "reference_sigma"
                ].astype(
                    np.float32
                ),
                "mask reference sigma",
            )

            assert_exact_array(
                mask_npz[
                    "reference_valid_count"
                ],
                arrays[
                    "reference_valid_count"
                ],
                "mask reference valid count",
            )

            assert_exact_array(
                mask_npz[
                    "reference_time_valid"
                ],
                clean_result[
                    "reference_time_valid"
                ],
                "mask reference-time validity",
            )

        checks[
            "mask_arrays_match"
        ] = True

        metrics[
            "maximum_time_table_abs_difference"
        ] = compare_time_table(
            time_rows=time_rows,
            arrays=arrays,
            clean_result=clean_result,
            injected_result=injected_result,
        )

        checks[
            "time_table_match"
        ] = True

        metrics[
            "maximum_case_summary_abs_difference"
        ] = compare_case_summary(
            case_row=case_row,
            arrays=arrays,
            clean_result=clean_result,
            injected_result=injected_result,
        )

        checks[
            "case_summary_match"
        ] = True

        metrics.update(
            {
                "clean_pixel_anomaly_count": int(
                    clean_result[
                        "pixel_anomaly"
                    ].sum()
                ),
                "injected_pixel_anomaly_count": int(
                    injected_result[
                        "pixel_anomaly"
                    ].sum()
                ),
                "clean_parcel_positive_count_recomputed": int(
                    clean_result[
                        "parcel_prediction"
                    ].sum()
                ),
                "injected_parcel_positive_count_recomputed": int(
                    injected_result[
                        "parcel_prediction"
                    ].sum()
                ),
                "reference_valid_time_count_recomputed": int(
                    clean_result[
                        "reference_time_valid"
                    ].sum()
                ),
            }
        )

    except Exception as exc:
        errors.append(
            f"{type(exc).__name__}: {exc}"
        )

    passed = (
        len(errors) == 0
        and all(
            bool(value)
            for value in checks.values()
        )
    )

    return {
        "year": str(
            generated_row[
                "year"
            ]
        ),
        "region": str(
            generated_row[
                "region"
            ]
        ),
        "experiment_id": (
            f"{generated_row['year']}_"
            f"{generated_row['region']}"
        ),
        "k": float(
            k_value
        ),
        "k_tag": k_tag(
            k_value
        ),
        "case_uid": case_uid,
        "parcel_uid": str(
            generated_row[
                "parcel_uid"
            ]
        ),
        "case_type": str(
            generated_row[
                "case_type"
            ]
        ),
        "passed": bool(
            passed
        ),
        "error_count": int(
            len(errors)
        ),
        "errors": " | ".join(
            errors
        ),
        **checks,
        **metrics,
    }


def unit_paths(
    unit_name: str,
) -> dict[str, Path]:
    directory = (
        UNIT_ROOT
        / unit_name
    )

    return {
        "dir": directory,
        "detail": (
            directory
            / "independent_audit_detail.npy"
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

    shutil.move(
        str(directory),
        str(destination),
    )


def checkpoint_is_valid(
    *,
    unit_name: str,
    combined_time_sha256: str,
    combined_case_sha256: str,
    generated_index_sha256: str,
) -> bool:
    if unit_name in FORCE_UNITS:
        return False

    paths = unit_paths(
        unit_name
    )

    if not (
        paths[
            "detail"
        ].exists()
        and paths[
            "manifest"
        ].exists()
    ):
        return False

    try:
        manifest = load_json(
            paths[
                "manifest"
            ]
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
            "combined_time_sha256"
        ) != combined_time_sha256:
            return False

        if manifest.get(
            "combined_case_sha256"
        ) != combined_case_sha256:
            return False

        if manifest.get(
            "generated_index_sha256"
        ) != generated_index_sha256:
            return False

        detail = read_table(
            paths[
                "detail"
            ]
        )

        if len(detail) != (
            EXPECTED_CASES_PER_UNIT
            * len(
                K_VALUES
            )
        ):
            return False

        if not detail[
            "passed"
        ].astype(bool).all():
            return False

        if sha256_file(
            paths[
                "detail"
            ]
        ) != manifest.get(
            "detail_sha256"
        ):
            return False

        return True

    except Exception:
        return False


def audit_unit(
    *,
    year: str,
    region: str,
    generated_index: pd.DataFrame,
    combined_time: pd.DataFrame,
    combined_case: pd.DataFrame,
    combined_time_sha256: str,
    combined_case_sha256: str,
    generated_index_sha256: str,
) -> tuple[
    pd.DataFrame,
    dict[str, Any],
]:
    unit_name = (
        f"{year}_{region}"
    )

    paths = unit_paths(
        unit_name
    )

    if paths[
        "dir"
    ].exists():
        archive_incomplete_unit(
            paths[
                "dir"
            ]
        )

    paths[
        "dir"
    ].mkdir(
        parents=True,
        exist_ok=True,
    )

    unit_generated = generated_index[
        generated_index[
            "year"
        ].astype(str).eq(
            year
        )
        & generated_index[
            "region"
        ].astype(str).eq(
            region
        )
    ].copy().sort_values(
        "case_uid"
    ).reset_index(
        drop=True
    )

    if len(unit_generated) != (
        EXPECTED_CASES_PER_UNIT
    ):
        raise AssertionError(
            f"{unit_name}: generated cases="
            f"{len(unit_generated)}, expected="
            f"{EXPECTED_CASES_PER_UNIT}"
        )

    unit_time = combined_time[
        combined_time[
            "year"
        ].astype(str).eq(
            year
        )
        & combined_time[
            "region"
        ].astype(str).eq(
            region
        )
    ].copy()

    unit_case = combined_case[
        combined_case[
            "year"
        ].astype(str).eq(
            year
        )
        & combined_case[
            "region"
        ].astype(str).eq(
            region
        )
    ].copy()

    detail_rows: list[
        dict[str, Any]
    ] = []

    for position, generated_row in (
        unit_generated.iterrows()
    ):
        case_uid = str(
            generated_row[
                "case_uid"
            ]
        )

        arrays = load_frozen_case_arrays(
            generated_row
        )

        for k_value in (
            K_VALUES
        ):
            k_case = unit_case[
                np.isclose(
                    pd.to_numeric(
                        unit_case[
                            "k"
                        ],
                        errors="raise",
                    ).to_numpy(
                        dtype=np.float64
                    ),
                    k_value,
                    rtol=0.0,
                    atol=1e-12,
                )
                & unit_case[
                    "case_uid"
                ].astype(str).eq(
                    case_uid
                )
            ]

            if len(k_case) != 1:
                raise AssertionError(
                    f"{unit_name}/{case_uid}/K={k_value}: "
                    f"case rows={len(k_case)}"
                )

            k_time = unit_time[
                np.isclose(
                    pd.to_numeric(
                        unit_time[
                            "k"
                        ],
                        errors="raise",
                    ).to_numpy(
                        dtype=np.float64
                    ),
                    k_value,
                    rtol=0.0,
                    atol=1e-12,
                )
                & unit_time[
                    "case_uid"
                ].astype(str).eq(
                    case_uid
                )
            ]

            detail_rows.append(
                audit_k_case(
                    k_value=k_value,
                    generated_row=(
                        generated_row
                    ),
                    case_row=(
                        k_case.iloc[0]
                    ),
                    time_rows=k_time,
                    arrays=arrays,
                )
            )

        print(
            f"[{unit_name}] "
            f"[{position + 1:03d}/"
            f"{EXPECTED_CASES_PER_UNIT:03d}] "
            f"audited {len(K_VALUES)} K values "
            f"{case_uid}"
        )

        del arrays
        gc.collect()

    detail = pd.DataFrame(
        detail_rows
    ).sort_values(
        [
            "k",
            "case_type",
            "case_uid",
        ]
    ).reset_index(
        drop=True
    )

    expected_rows = (
        EXPECTED_CASES_PER_UNIT
        * len(
            K_VALUES
        )
    )

    if len(detail) != (
        expected_rows
    ):
        raise AssertionError(
            f"{unit_name}: detail rows="
            f"{len(detail)}, expected="
            f"{expected_rows}"
        )

    failed = int(
        (
            ~detail[
                "passed"
            ].astype(bool)
        ).sum()
    )

    save_table(
        detail,
        paths[
            "detail"
        ],
        paths[
            "detail"
        ].with_suffix(
            ".csv"
        ),
    )

    manifest = {
        "status": (
            "passed"
            if failed == 0
            else "failed"
        ),
        "created_at": datetime.now().isoformat(
            timespec="seconds"
        ),
        "unit": unit_name,
        "combined_time_sha256": (
            combined_time_sha256
        ),
        "combined_case_sha256": (
            combined_case_sha256
        ),
        "generated_index_sha256": (
            generated_index_sha256
        ),
        "case_count": int(
            unit_generated[
                "case_uid"
            ].nunique()
        ),
        "k_count": int(
            detail[
                "k"
            ].nunique()
        ),
        "detail_rows": int(
            len(detail)
        ),
        "passed_rows": int(
            detail[
                "passed"
            ].sum()
        ),
        "failed_rows": failed,
        "detail_sha256": sha256_file(
            paths[
                "detail"
            ]
        ),
    }

    paths[
        "manifest"
    ].write_text(
        json.dumps(
            manifest,
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    return (
        detail,
        manifest,
    )


def validate_k2_formal_equality(
    *,
    combined_time: pd.DataFrame,
    combined_case: pd.DataFrame,
) -> dict[str, Any]:
    formal_time = read_table(
        FORMAL_K2_TIME_PATH
    )
    formal_case = read_table(
        FORMAL_K2_CASE_PATH
    )

    k2_time = combined_time[
        np.isclose(
            pd.to_numeric(
                combined_time[
                    "k"
                ],
                errors="raise",
            ).to_numpy(
                dtype=np.float64
            ),
            MAIN_K,
            rtol=0.0,
            atol=1e-12,
        )
    ].copy()

    k2_case = combined_case[
        np.isclose(
            pd.to_numeric(
                combined_case[
                    "k"
                ],
                errors="raise",
            ).to_numpy(
                dtype=np.float64
            ),
            MAIN_K,
            rtol=0.0,
            atol=1e-12,
        )
    ].copy()

    time_common = [
        column
        for column in formal_time.columns
        if column in k2_time.columns
    ]

    case_common = [
        column
        for column in formal_case.columns
        if column in k2_case.columns
    ]

    formal_time_compare = (
        formal_time[
            time_common
        ]
        .sort_values(
            [
                "case_uid",
                "t_index_zero_based",
            ]
        )
        .reset_index(
            drop=True
        )
    )

    k2_time_compare = (
        k2_time[
            time_common
        ]
        .sort_values(
            [
                "case_uid",
                "t_index_zero_based",
            ]
        )
        .reset_index(
            drop=True
        )
    )

    formal_case_compare = (
        formal_case[
            case_common
        ]
        .sort_values(
            "case_uid"
        )
        .reset_index(
            drop=True
        )
    )

    k2_case_compare = (
        k2_case[
            case_common
        ]
        .sort_values(
            "case_uid"
        )
        .reset_index(
            drop=True
        )
    )

    if not formal_time_compare.equals(
        k2_time_compare
    ):
        raise AssertionError(
            "Combined K=2.00 time table does not exactly "
            "equal the formal Stage-16b time table."
        )

    if not formal_case_compare.equals(
        k2_case_compare
    ):
        raise AssertionError(
            "Combined K=2.00 case table does not exactly "
            "equal the formal Stage-16b case table."
        )

    return {
        "formal_time_rows": int(
            len(formal_time_compare)
        ),
        "formal_case_rows": int(
            len(formal_case_compare)
        ),
        "common_time_columns": int(
            len(time_common)
        ),
        "common_case_columns": int(
            len(case_common)
        ),
        "time_exact_equal": True,
        "case_exact_equal": True,
    }


def build_overall_summary(
    combined_time: pd.DataFrame,
    combined_case: pd.DataFrame,
) -> pd.DataFrame:
    rows: list[
        dict[str, Any]
    ] = []

    for k_value in (
        K_VALUES
    ):
        time_frame = combined_time[
            np.isclose(
                pd.to_numeric(
                    combined_time[
                        "k"
                    ],
                    errors="raise",
                ).to_numpy(
                    dtype=np.float64
                ),
                k_value,
                rtol=0.0,
                atol=1e-12,
            )
        ].copy()

        case_frame = combined_case[
            np.isclose(
                pd.to_numeric(
                    combined_case[
                        "k"
                    ],
                    errors="raise",
                ).to_numpy(
                    dtype=np.float64
                ),
                k_value,
                rtol=0.0,
                atol=1e-12,
            )
        ].copy()

        valid = (
            time_frame[
                "reference_time_valid"
            ].astype(bool)
        )

        core_cases = case_frame[
            case_frame[
                "pilot_case_type"
            ].eq(
                "core_level_shift"
            )
        ]

        boundary_cases = case_frame[
            case_frame[
                "pilot_case_type"
            ].eq(
                "boundary_only"
            )
        ]

        clean_cases = case_frame[
            case_frame[
                "pilot_case_type"
            ].eq(
                "clean_control"
            )
        ]

        core_times = time_frame[
            time_frame[
                "pilot_case_type"
            ].eq(
                "core_level_shift"
            )
            & time_frame[
                "injection_time_gt"
            ].astype(bool)
        ]

        clean_times = time_frame[
            time_frame[
                "pilot_case_type"
            ].eq(
                "clean_control"
            )
            & valid
        ]

        all_clean = time_frame[
            valid
        ]

        boundary_z01 = int(
            boundary_cases[
                "paired_event_zero_to_one"
            ].sum()
        )

        boundary_clean_negative = int(
            (
                boundary_cases[
                    "paired_event_zero_to_one"
                ]
                + boundary_cases[
                    "paired_event_zero_to_zero"
                ]
            ).sum()
        )

        rows.append(
            {
                "k": float(
                    k_value
                ),
                "core_event_time_detection_rate": (
                    safe_ratio(
                        int(
                            core_times[
                                "injected_parcel_prediction"
                            ].astype(bool).sum()
                        ),
                        len(core_times),
                    )
                ),
                "core_event_any_detection_rate": (
                    safe_ratio(
                        int(
                            core_cases[
                                "injected_event_positive_count"
                            ].gt(0).sum()
                        ),
                        len(core_cases),
                    )
                ),
                "core_event_majority_detection_rate": (
                    safe_ratio(
                        int(
                            (
                                core_cases[
                                    "injected_event_positive_count"
                                ]
                                >= np.ceil(
                                    core_cases[
                                        "event_time_count"
                                    ] / 2.0
                                )
                            ).sum()
                        ),
                        len(core_cases),
                    )
                ),
                "core_event_complete_detection_rate": (
                    safe_ratio(
                        int(
                            (
                                core_cases[
                                    "injected_event_positive_count"
                                ]
                                == core_cases[
                                    "event_time_count"
                                ]
                            ).sum()
                        ),
                        len(core_cases),
                    )
                ),
                "boundary_conditional_incremental_trigger_rate": (
                    safe_ratio(
                        boundary_z01,
                        boundary_clean_negative,
                    )
                ),
                "boundary_event_any_incremental_trigger_rate": (
                    safe_ratio(
                        int(
                            boundary_cases[
                                "paired_event_zero_to_one"
                            ].gt(0).sum()
                        ),
                        len(boundary_cases),
                    )
                ),
                "clean_control_background_alert_rate": (
                    safe_ratio(
                        int(
                            clean_times[
                                "injected_parcel_prediction"
                            ].astype(bool).sum()
                        ),
                        len(clean_times),
                    )
                ),
                "clean_control_case_any_alert_rate": (
                    safe_ratio(
                        int(
                            clean_times.groupby(
                                "case_uid"
                            )[
                                "injected_parcel_prediction"
                            ].any().sum()
                        ),
                        len(clean_cases),
                    )
                ),
                "all_clean_copy_background_alert_rate": (
                    safe_ratio(
                        int(
                            all_clean[
                                "clean_parcel_prediction"
                            ].astype(bool).sum()
                        ),
                        len(all_clean),
                    )
                ),
                "reference_evaluable_time_rows": int(
                    valid.sum()
                ),
                "reference_invalid_time_rows": int(
                    (
                        ~valid
                    ).sum()
                ),
                "cases_with_invalid_reference_times": int(
                    case_frame[
                        "reference_invalid_time_count"
                    ].gt(0).sum()
                ),
                "positive_parcel_gt_at_invalid_rows": int(
                    (
                        time_frame[
                            "parcel_time_gt"
                        ].astype(bool)
                        & ~valid
                    ).sum()
                ),
                "injection_gt_at_invalid_rows": int(
                    (
                        time_frame[
                            "injection_time_gt"
                        ].astype(bool)
                        & ~valid
                    ).sum()
                ),
            }
        )

    return pd.DataFrame(
        rows
    ).sort_values(
        "k"
    ).reset_index(
        drop=True
    )


def build_unit_summary(
    combined_time: pd.DataFrame,
    combined_case: pd.DataFrame,
) -> pd.DataFrame:
    rows: list[
        dict[str, Any]
    ] = []

    for k_value in (
        K_VALUES
    ):
        k_time = combined_time[
            np.isclose(
                pd.to_numeric(
                    combined_time[
                        "k"
                    ],
                    errors="raise",
                ).to_numpy(
                    dtype=np.float64
                ),
                k_value,
                rtol=0.0,
                atol=1e-12,
            )
        ]

        k_case = combined_case[
            np.isclose(
                pd.to_numeric(
                    combined_case[
                        "k"
                    ],
                    errors="raise",
                ).to_numpy(
                    dtype=np.float64
                ),
                k_value,
                rtol=0.0,
                atol=1e-12,
            )
        ]

        for year, region in (
            UNITS
        ):
            unit_name = (
                f"{year}_{region}"
            )

            time_frame = k_time[
                k_time[
                    "experiment_id"
                ].astype(str).eq(
                    unit_name
                )
            ]

            case_frame = k_case[
                k_case[
                    "experiment_id"
                ].astype(str).eq(
                    unit_name
                )
            ]

            valid = (
                time_frame[
                    "reference_time_valid"
                ].astype(bool)
            )

            core_cases = case_frame[
                case_frame[
                    "pilot_case_type"
                ].eq(
                    "core_level_shift"
                )
            ]

            boundary_cases = case_frame[
                case_frame[
                    "pilot_case_type"
                ].eq(
                    "boundary_only"
                )
            ]

            clean_cases = case_frame[
                case_frame[
                    "pilot_case_type"
                ].eq(
                    "clean_control"
                )
            ]

            core_times = time_frame[
                time_frame[
                    "pilot_case_type"
                ].eq(
                    "core_level_shift"
                )
                & time_frame[
                    "injection_time_gt"
                ].astype(bool)
            ]

            clean_times = time_frame[
                time_frame[
                    "pilot_case_type"
                ].eq(
                    "clean_control"
                )
                & valid
            ]

            boundary_z01 = int(
                boundary_cases[
                    "paired_event_zero_to_one"
                ].sum()
            )

            boundary_clean_negative = int(
                (
                    boundary_cases[
                        "paired_event_zero_to_one"
                    ]
                    + boundary_cases[
                        "paired_event_zero_to_zero"
                    ]
                ).sum()
            )

            rows.append(
                {
                    "k": float(
                        k_value
                    ),
                    "year": year,
                    "region": region,
                    "experiment_id": (
                        unit_name
                    ),
                    "case_count": int(
                        len(case_frame)
                    ),
                    "core_case_count": int(
                        len(core_cases)
                    ),
                    "boundary_case_count": int(
                        len(boundary_cases)
                    ),
                    "clean_case_count": int(
                        len(clean_cases)
                    ),
                    "core_event_time_detection_rate": (
                        safe_ratio(
                            int(
                                core_times[
                                    "injected_parcel_prediction"
                                ].astype(bool).sum()
                            ),
                            len(core_times),
                        )
                    ),
                    "core_event_any_detected": int(
                        core_cases[
                            "injected_event_positive_count"
                        ].gt(0).sum()
                    ),
                    "core_event_majority_detected": int(
                        (
                            core_cases[
                                "injected_event_positive_count"
                            ]
                            >= np.ceil(
                                core_cases[
                                    "event_time_count"
                                ] / 2.0
                            )
                        ).sum()
                    ),
                    "boundary_conditional_incremental_trigger_rate": (
                        safe_ratio(
                            boundary_z01,
                            boundary_clean_negative,
                        )
                    ),
                    "clean_control_background_alert_rate": (
                        safe_ratio(
                            int(
                                clean_times[
                                    "injected_parcel_prediction"
                                ].astype(bool).sum()
                            ),
                            len(clean_times),
                        )
                    ),
                    "reference_invalid_time_rows": int(
                        (
                            ~valid
                        ).sum()
                    ),
                }
            )

    return pd.DataFrame(
        rows
    ).sort_values(
        [
            "k",
            "experiment_id",
        ]
    ).reset_index(
        drop=True
    )


def compare_summary_tables(
    *,
    recomputed: pd.DataFrame,
    input_table: pd.DataFrame,
    key_columns: list[str],
    label: str,
) -> float:
    left = recomputed.sort_values(
        key_columns
    ).reset_index(
        drop=True
    )

    right = input_table.sort_values(
        key_columns
    ).reset_index(
        drop=True
    )

    if len(left) != len(right):
        raise AssertionError(
            f"{label}: row counts differ."
        )

    common_columns = [
        column
        for column in left.columns
        if column in right.columns
    ]

    maximum = 0.0

    for column in (
        common_columns
    ):
        if column in (
            key_columns
        ):
            if not left[
                column
            ].astype(str).equals(
                right[
                    column
                ].astype(str)
            ):
                raise AssertionError(
                    f"{label}: key differs: {column}"
                )
            continue

        left_numeric = pd.to_numeric(
            left[
                column
            ],
            errors="coerce",
        )
        right_numeric = pd.to_numeric(
            right[
                column
            ],
            errors="coerce",
        )

        if (
            left_numeric.notna().any()
            or right_numeric.notna().any()
        ):
            difference = assert_close(
                left_numeric.to_numpy(
                    dtype=np.float64
                ),
                right_numeric.to_numpy(
                    dtype=np.float64
                ),
                f"{label} {column}",
            )

            maximum = max(
                maximum,
                difference,
            )

        else:
            if not left[
                column
            ].astype(str).equals(
                right[
                    column
                ].astype(str)
            ):
                raise AssertionError(
                    f"{label}: text differs: {column}"
                )

    return maximum


def build_monotonicity_violations(
    combined_time: pd.DataFrame,
    combined_case: pd.DataFrame,
) -> pd.DataFrame:
    violations: list[
        dict[str, Any]
    ] = []

    time_keys = [
        "case_uid",
        "t_index_zero_based",
        "time_column",
    ]

    for value_column in (
        "clean_parcel_prediction",
        "injected_parcel_prediction",
    ):
        wide = combined_time.pivot(
            index=time_keys,
            columns="k",
            values=value_column,
        ).reindex(
            columns=K_VALUES
        )

        if wide.isna().any().any():
            raise AssertionError(
                f"Monotonicity matrix missing values: "
                f"{value_column}"
            )

        values = wide.astype(
            np.int8
        ).to_numpy()

        increase = (
            np.diff(
                values,
                axis=1,
            )
            > 0
        )

        row_indices, interval_indices = (
            np.where(
                increase
            )
        )

        index_frame = wide.index.to_frame(
            index=False
        )

        for row_index, interval_index in zip(
            row_indices,
            interval_indices,
        ):
            key = index_frame.iloc[
                row_index
            ]

            violations.append(
                {
                    "level": "parcel_time",
                    "field": value_column,
                    "case_uid": str(
                        key[
                            "case_uid"
                        ]
                    ),
                    "t_index_zero_based": int(
                        key[
                            "t_index_zero_based"
                        ]
                    ),
                    "time_column": str(
                        key[
                            "time_column"
                        ]
                    ),
                    "k_lower": float(
                        K_VALUES[
                            interval_index
                        ]
                    ),
                    "k_upper": float(
                        K_VALUES[
                            interval_index
                            + 1
                        ]
                    ),
                    "lower_value": int(
                        values[
                            row_index,
                            interval_index,
                        ]
                    ),
                    "upper_value": int(
                        values[
                            row_index,
                            interval_index
                            + 1,
                        ]
                    ),
                    "error": (
                        "Parcel prediction increased "
                        "as K increased."
                    ),
                }
            )

    for value_column in (
        "clean_center_anomaly_rate",
        "injected_center_anomaly_rate",
        "clean_boundary_anomaly_rate",
        "injected_boundary_anomaly_rate",
        "clean_all_anomaly_rate",
        "injected_all_anomaly_rate",
    ):
        wide = combined_time.pivot(
            index=time_keys,
            columns="k",
            values=value_column,
        ).reindex(
            columns=K_VALUES
        )

        values = wide.to_numpy(
            dtype=np.float64
        )

        finite_pairs = (
            np.isfinite(
                values[
                    :,
                    :-1,
                ]
            )
            & np.isfinite(
                values[
                    :,
                    1:,
                ]
            )
        )

        increase = (
            finite_pairs
            & (
                values[
                    :,
                    1:,
                ]
                > values[
                    :,
                    :-1,
                ]
                + MONOTONIC_ATOL
            )
        )

        row_indices, interval_indices = (
            np.where(
                increase
            )
        )

        index_frame = wide.index.to_frame(
            index=False
        )

        for row_index, interval_index in zip(
            row_indices,
            interval_indices,
        ):
            key = index_frame.iloc[
                row_index
            ]

            violations.append(
                {
                    "level": "parcel_time",
                    "field": value_column,
                    "case_uid": str(
                        key[
                            "case_uid"
                        ]
                    ),
                    "t_index_zero_based": int(
                        key[
                            "t_index_zero_based"
                        ]
                    ),
                    "time_column": str(
                        key[
                            "time_column"
                        ]
                    ),
                    "k_lower": float(
                        K_VALUES[
                            interval_index
                        ]
                    ),
                    "k_upper": float(
                        K_VALUES[
                            interval_index
                            + 1
                        ]
                    ),
                    "lower_value": float(
                        values[
                            row_index,
                            interval_index,
                        ]
                    ),
                    "upper_value": float(
                        values[
                            row_index,
                            interval_index
                            + 1,
                        ]
                    ),
                    "error": (
                        "Anomaly rate increased "
                        "as K increased."
                    ),
                }
            )

    for value_column in (
        "clean_parcel_positive_count",
        "injected_parcel_positive_count",
        "clean_event_positive_count",
        "injected_event_positive_count",
        "clean_non_event_positive_count",
        "injected_non_event_positive_count",
        "pixel_tp",
        "pixel_fp",
    ):
        wide = combined_case.pivot(
            index="case_uid",
            columns="k",
            values=value_column,
        ).reindex(
            columns=K_VALUES
        )

        if wide.isna().any().any():
            raise AssertionError(
                f"Case monotonicity matrix missing values: "
                f"{value_column}"
            )

        values = wide.to_numpy(
            dtype=np.float64
        )

        increase = (
            np.diff(
                values,
                axis=1,
            )
            > MONOTONIC_ATOL
        )

        row_indices, interval_indices = (
            np.where(
                increase
            )
        )

        case_uids = wide.index.to_numpy()

        for row_index, interval_index in zip(
            row_indices,
            interval_indices,
        ):
            violations.append(
                {
                    "level": "case",
                    "field": value_column,
                    "case_uid": str(
                        case_uids[
                            row_index
                        ]
                    ),
                    "t_index_zero_based": (
                        np.nan
                    ),
                    "time_column": "",
                    "k_lower": float(
                        K_VALUES[
                            interval_index
                        ]
                    ),
                    "k_upper": float(
                        K_VALUES[
                            interval_index
                            + 1
                        ]
                    ),
                    "lower_value": float(
                        values[
                            row_index,
                            interval_index,
                        ]
                    ),
                    "upper_value": float(
                        values[
                            row_index,
                            interval_index
                            + 1,
                        ]
                    ),
                    "error": (
                        "Case-level positive count "
                        "increased as K increased."
                    ),
                }
            )

    columns = [
        "level",
        "field",
        "case_uid",
        "t_index_zero_based",
        "time_column",
        "k_lower",
        "k_upper",
        "lower_value",
        "upper_value",
        "error",
    ]

    if not violations:
        return pd.DataFrame(
            columns=columns
        )

    return pd.DataFrame(
        violations
    )[
        columns
    ]


def main() -> None:
    print("=" * 120)
    print(
        "STAGE 17B — INDEPENDENT AUDIT OF "
        "FULL-BENCHMARK K SENSITIVITY"
    )
    print("=" * 120)
    print(f"Project root  : {PROJECT_ROOT}")
    print(f"Stage-17a dir : {RESULT_DIR}")
    print(f"Audit dir     : {AUDIT_DIR}")
    print(f"K values      : {list(K_VALUES)}")
    print(f"Force final   : {FORCE_FINAL}")
    print(f"Force units   : {sorted(FORCE_UNITS)}")
    print("=" * 120)

    input_paths = (
        STAGE17A_PATH,
        FROZEN_RUNNER_PATH,
        GENERATED_CASE_INDEX_PATH,
        BENCHMARK_AUDIT_PATH,
        FORMAL_K2_TIME_PATH,
        FORMAL_K2_CASE_PATH,
        FORMAL_K2_AUDIT_PATH,
        COMBINED_TIME_PATH,
        COMBINED_CASE_PATH,
        INPUT_SUMMARY_PATH,
        INPUT_UNIT_SUMMARY_PATH,
        RUN_MANIFEST_PATH,
    )

    for path in input_paths:
        require_path(
            path
        )

    if sha256_file(
        STAGE17A_PATH
    ) != STAGE17A_SHA256:
        raise AssertionError(
            "Stage-17a script hash changed."
        )

    if sha256_file(
        FROZEN_RUNNER_PATH
    ) != FROZEN_RUNNER_SHA256:
        raise AssertionError(
            "Frozen Stage-16b runner hash changed."
        )

    benchmark_audit = load_json(
        BENCHMARK_AUDIT_PATH
    )
    formal_k2_audit = load_json(
        FORMAL_K2_AUDIT_PATH
    )
    run_manifest = load_json(
        RUN_MANIFEST_PATH
    )

    for label, audit in (
        (
            "benchmark audit",
            benchmark_audit,
        ),
        (
            "formal K=2 audit",
            formal_k2_audit,
        ),
        (
            "Stage-17a manifest",
            run_manifest,
        ),
    ):
        if audit.get(
            "status"
        ) != "passed":
            raise AssertionError(
                f"{label} did not pass."
            )

    if bool(
        run_manifest.get(
            "benchmark_regenerated",
            True,
        )
    ):
        raise AssertionError(
            "Stage-17a indicates benchmark regeneration."
        )

    if bool(
        run_manifest.get(
            "injection_regenerated",
            True,
        )
    ):
        raise AssertionError(
            "Stage-17a indicates injection regeneration."
        )

    manifest_hashes = (
        run_manifest.get(
            "output_hashes",
            {}
        )
    )

    expected_output_mapping = {
        "combined_time": (
            COMBINED_TIME_PATH
        ),
        "combined_case": (
            COMBINED_CASE_PATH
        ),
        "overall_summary": (
            INPUT_SUMMARY_PATH
        ),
        "unit_summary": (
            INPUT_UNIT_SUMMARY_PATH
        ),
    }

    for key, path in (
        expected_output_mapping.items()
    ):
        expected = (
            manifest_hashes.get(
                key
            )
        )

        if not expected:
            raise KeyError(
                f"Stage-17a manifest missing hash: {key}"
            )

        actual = sha256_file(
            path
        )

        if actual != expected:
            raise AssertionError(
                f"Stage-17a output hash mismatch: {key}"
            )

    final_outputs = (
        DETAIL_NPY,
        DETAIL_CSV,
        FAILURE_NPY,
        FAILURE_CSV,
        SUMMARY_NPY,
        SUMMARY_CSV,
        UNIT_SUMMARY_NPY,
        UNIT_SUMMARY_CSV,
        MONOTONIC_NPY,
        MONOTONIC_CSV,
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
            "Stage-17b final outputs already exist. "
            "Unit checkpoints are preserved. Move only the final "
            "combined audit files before rebuilding:\n"
            + "\n".join(
                str(path)
                for path in existing_final
            )
        )

    if FORCE_FINAL:
        for path in existing_final:
            path.unlink()

    generated_index = read_table(
        GENERATED_CASE_INDEX_PATH
    )
    combined_time = read_table(
        COMBINED_TIME_PATH
    )
    combined_case = read_table(
        COMBINED_CASE_PATH
    )
    input_summary = read_table(
        INPUT_SUMMARY_PATH
    )
    input_unit_summary = read_table(
        INPUT_UNIT_SUMMARY_PATH
    )

    require_columns(
        generated_index,
        {
            "year",
            "region",
            "case_uid",
            "parcel_uid",
            "case_type",
            "file",
            "parcel_id",
            "clean_case_path",
            "clean_case_sha256",
            "reference_path",
            "reference_sha256",
            "injected_case_path",
            "injected_case_sha256",
        },
        "generated case index",
    )

    require_columns(
        combined_time,
        {
            "k",
            "year",
            "region",
            "experiment_id",
            "case_uid",
            "parcel_uid",
            "pilot_case_type",
            "t_index_zero_based",
            "time_column",
            "injection_time_gt",
            "parcel_time_gt",
            "reference_time_valid",
            "clean_parcel_prediction",
            "injected_parcel_prediction",
        },
        "combined K time table",
    )

    require_columns(
        combined_case,
        {
            "k",
            "year",
            "region",
            "experiment_id",
            "case_uid",
            "parcel_uid",
            "pilot_case_type",
            "prediction_mask_path",
            "prediction_mask_sha256",
            "time_count",
            "event_time_count",
            "reference_valid_time_count",
            "reference_invalid_time_count",
        },
        "combined K case table",
    )

    if len(
        generated_index
    ) != EXPECTED_CASES:
        raise AssertionError(
            "Generated case index does not contain 576 rows."
        )

    if len(
        combined_time
    ) != EXPECTED_K_TIME_ROWS:
        raise AssertionError(
            f"Combined K time rows={len(combined_time)}, "
            f"expected={EXPECTED_K_TIME_ROWS}"
        )

    if len(
        combined_case
    ) != EXPECTED_K_CASE_ROWS:
        raise AssertionError(
            f"Combined K case rows={len(combined_case)}, "
            f"expected={EXPECTED_K_CASE_ROWS}"
        )

    if combined_time[
        [
            "k",
            "case_uid",
            "t_index_zero_based",
        ]
    ].duplicated().any():
        raise AssertionError(
            "Combined K time keys are duplicated."
        )

    if combined_case[
        [
            "k",
            "case_uid",
        ]
    ].duplicated().any():
        raise AssertionError(
            "Combined K case keys are duplicated."
        )

    observed_k = sorted(
        pd.to_numeric(
            combined_case[
                "k"
            ],
            errors="raise",
        ).unique().tolist()
    )

    if not np.allclose(
        observed_k,
        K_VALUES,
        rtol=0.0,
        atol=1e-12,
    ):
        raise AssertionError(
            f"Observed K values differ: {observed_k}"
        )

    k2_equality = validate_k2_formal_equality(
        combined_time=combined_time,
        combined_case=combined_case,
    )

    AUDIT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )
    UNIT_ROOT.mkdir(
        parents=True,
        exist_ok=True,
    )

    combined_time_sha256 = sha256_file(
        COMBINED_TIME_PATH
    )
    combined_case_sha256 = sha256_file(
        COMBINED_CASE_PATH
    )
    generated_index_sha256 = sha256_file(
        GENERATED_CASE_INDEX_PATH
    )

    detail_parts: list[
        pd.DataFrame
    ] = []

    unit_manifests: list[
        dict[str, Any]
    ] = []

    for year, region in (
        UNITS
    ):
        unit_name = (
            f"{year}_{region}"
        )

        paths = unit_paths(
            unit_name
        )

        if checkpoint_is_valid(
            unit_name=unit_name,
            combined_time_sha256=(
                combined_time_sha256
            ),
            combined_case_sha256=(
                combined_case_sha256
            ),
            generated_index_sha256=(
                generated_index_sha256
            ),
        ):
            detail = read_table(
                paths[
                    "detail"
                ]
            )
            manifest = load_json(
                paths[
                    "manifest"
                ]
            )

            print(
                f"[{unit_name}] valid independent-audit "
                "checkpoint reused"
            )

        else:
            print("\n" + "#" * 120)
            print(
                f"AUDIT K SENSITIVITY UNIT: {unit_name}"
            )
            print("#" * 120)

            (
                detail,
                manifest,
            ) = audit_unit(
                year=year,
                region=region,
                generated_index=generated_index,
                combined_time=combined_time,
                combined_case=combined_case,
                combined_time_sha256=(
                    combined_time_sha256
                ),
                combined_case_sha256=(
                    combined_case_sha256
                ),
                generated_index_sha256=(
                    generated_index_sha256
                ),
            )

            if manifest[
                "status"
            ] == "passed":
                print(
                    f"[{unit_name}] UNIT K-SENSITIVITY "
                    "INDEPENDENT AUDIT PASSED"
                )
            else:
                print(
                    f"[{unit_name}] UNIT K-SENSITIVITY "
                    "INDEPENDENT AUDIT FAILED"
                )

        detail_parts.append(
            detail
        )
        unit_manifests.append(
            manifest
        )

    detail_all = pd.concat(
        detail_parts,
        ignore_index=True,
    ).sort_values(
        [
            "k",
            "experiment_id",
            "case_type",
            "case_uid",
        ]
    ).reset_index(
        drop=True
    )

    if len(detail_all) != (
        EXPECTED_DETAIL_ROWS
    ):
        raise AssertionError(
            f"Audit detail rows={len(detail_all)}, "
            f"expected={EXPECTED_DETAIL_ROWS}"
        )

    failures = detail_all[
        ~detail_all[
            "passed"
        ].astype(bool)
    ].copy().reset_index(
        drop=True
    )

    recomputed_summary = (
        build_overall_summary(
            combined_time,
            combined_case,
        )
    )

    recomputed_unit_summary = (
        build_unit_summary(
            combined_time,
            combined_case,
        )
    )

    summary_max_difference = (
        compare_summary_tables(
            recomputed=recomputed_summary,
            input_table=input_summary,
            key_columns=[
                "k",
            ],
            label="overall K summary",
        )
    )

    unit_summary_max_difference = (
        compare_summary_tables(
            recomputed=(
                recomputed_unit_summary
            ),
            input_table=(
                input_unit_summary
            ),
            key_columns=[
                "k",
                "experiment_id",
            ],
            label="unit K summary",
        )
    )

    monotonicity_violations = (
        build_monotonicity_violations(
            combined_time,
            combined_case,
        )
    )

    save_table(
        detail_all,
        DETAIL_NPY,
        DETAIL_CSV,
    )

    save_table(
        failures,
        FAILURE_NPY,
        FAILURE_CSV,
    )

    save_table(
        recomputed_summary,
        SUMMARY_NPY,
        SUMMARY_CSV,
    )

    save_table(
        recomputed_unit_summary,
        UNIT_SUMMARY_NPY,
        UNIT_SUMMARY_CSV,
    )

    save_table(
        monotonicity_violations,
        MONOTONIC_NPY,
        MONOTONIC_CSV,
    )

    status = (
        "passed"
        if (
            failures.empty
            and monotonicity_violations.empty
        )
        else "failed"
    )

    maximum_mask_score_difference = pd.to_numeric(
        detail_all[
            "maximum_mask_score_abs_difference"
        ],
        errors="coerce",
    ).max()

    maximum_time_table_difference = pd.to_numeric(
        detail_all[
            "maximum_time_table_abs_difference"
        ],
        errors="coerce",
    ).max()

    maximum_case_summary_difference = pd.to_numeric(
        detail_all[
            "maximum_case_summary_abs_difference"
        ],
        errors="coerce",
    ).max()

    audit_payload = {
        "status": status,
        "created_at": datetime.now().isoformat(
            timespec="seconds"
        ),
        "project_root": str(
            PROJECT_ROOT
        ),
        "stage17a_result_directory": str(
            RESULT_DIR
        ),
        "audit_directory": str(
            AUDIT_DIR
        ),
        "k_values": [
            float(value)
            for value in K_VALUES
        ],
        "fixed_parameters": {
            "tau": TAU,
            "center_weight": (
                CENTER_WEIGHT
            ),
            "boundary_weight": (
                BOUNDARY_WEIGHT
            ),
            "minimum_reference_valid_count": (
                MIN_REFERENCE_VALID_COUNT
            ),
        },
        "input_hashes": {
            "stage17a_script": sha256_file(
                STAGE17A_PATH
            ),
            "frozen_stage16b_runner": sha256_file(
                FROZEN_RUNNER_PATH
            ),
            "generated_case_index": (
                generated_index_sha256
            ),
            "benchmark_audit": sha256_file(
                BENCHMARK_AUDIT_PATH
            ),
            "formal_k2_time": sha256_file(
                FORMAL_K2_TIME_PATH
            ),
            "formal_k2_case": sha256_file(
                FORMAL_K2_CASE_PATH
            ),
            "formal_k2_audit": sha256_file(
                FORMAL_K2_AUDIT_PATH
            ),
            "combined_time": (
                combined_time_sha256
            ),
            "combined_case": (
                combined_case_sha256
            ),
            "stage17a_summary": sha256_file(
                INPUT_SUMMARY_PATH
            ),
            "stage17a_unit_summary": sha256_file(
                INPUT_UNIT_SUMMARY_PATH
            ),
            "stage17a_manifest": sha256_file(
                RUN_MANIFEST_PATH
            ),
        },
        "counts": {
            "audited_cases": int(
                generated_index[
                    "case_uid"
                ].nunique()
            ),
            "audited_k_values": int(
                detail_all[
                    "k"
                ].nunique()
            ),
            "audited_k_case_rows": int(
                len(detail_all)
            ),
            "passed_k_case_rows": int(
                detail_all[
                    "passed"
                ].sum()
            ),
            "failed_k_case_rows": int(
                len(failures)
            ),
            "prediction_masks_audited": int(
                len(detail_all)
            ),
            "combined_time_rows": int(
                len(combined_time)
            ),
            "overall_summary_rows": int(
                len(recomputed_summary)
            ),
            "unit_summary_rows": int(
                len(
                    recomputed_unit_summary
                )
            ),
            "monotonicity_violations": int(
                len(
                    monotonicity_violations
                )
            ),
        },
        "maximum_differences": {
            "mask_anomaly_score": (
                float(
                    maximum_mask_score_difference
                )
                if np.isfinite(
                    maximum_mask_score_difference
                )
                else np.nan
            ),
            "time_table": (
                float(
                    maximum_time_table_difference
                )
                if np.isfinite(
                    maximum_time_table_difference
                )
                else np.nan
            ),
            "case_summary": (
                float(
                    maximum_case_summary_difference
                )
                if np.isfinite(
                    maximum_case_summary_difference
                )
                else np.nan
            ),
            "overall_summary": float(
                summary_max_difference
            ),
            "unit_summary": float(
                unit_summary_max_difference
            ),
        },
        "formal_k2_exact_equality": (
            k2_equality
        ),
        "verification": {
            "benchmark_regenerated": False,
            "detector_rerun_in_audit": False,
            "all_source_hashes_match": bool(
                detail_all[
                    "source_hashes_match"
                ].astype(bool).all()
            ),
            "all_mask_hashes_match": bool(
                detail_all[
                    "mask_hash_match"
                ].astype(bool).all()
            ),
            "all_mask_parameters_match": bool(
                detail_all[
                    "mask_parameters_match"
                ].astype(bool).all()
            ),
            "all_mask_arrays_match": bool(
                detail_all[
                    "mask_arrays_match"
                ].astype(bool).all()
            ),
            "all_time_tables_match": bool(
                detail_all[
                    "time_table_match"
                ].astype(bool).all()
            ),
            "all_case_summaries_match": bool(
                detail_all[
                    "case_summary_match"
                ].astype(bool).all()
            ),
            "all_positive_gt_reference_valid": bool(
                detail_all[
                    "positive_gt_reference_valid"
                ].astype(bool).all()
            ),
            "same_reference_validity_across_k": bool(
                recomputed_summary[
                    "reference_invalid_time_rows"
                ].nunique()
                == 1
            ),
            "prediction_monotonicity_verified": bool(
                monotonicity_violations.empty
            ),
            "formal_k2_exactly_reused": True,
        },
        "unit_manifests": (
            unit_manifests
        ),
        "output_hashes": {
            "detail": sha256_file(
                DETAIL_NPY
            ),
            "failures": sha256_file(
                FAILURE_NPY
            ),
            "overall_summary": sha256_file(
                SUMMARY_NPY
            ),
            "unit_summary": sha256_file(
                UNIT_SUMMARY_NPY
            ),
            "monotonicity_violations": sha256_file(
                MONOTONIC_NPY
            ),
        },
        "next_required_step": (
            "Quantify local stability around K=2.0, generate "
            "K-sensitivity figures and freeze manuscript claim "
            "guardrails."
            if status == "passed"
            else (
                "Resolve all independent-audit failures and "
                "monotonicity violations before interpreting K."
            )
        ),
    }

    AUDIT_JSON.write_text(
        json.dumps(
            audit_payload,
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    print("\n" + "=" * 120)
    print(
        "STAGE 17B K-SENSITIVITY INDEPENDENT AUDIT "
        f"{status.upper()}"
    )
    print("=" * 120)
    print(
        f"Audited unique cases         : "
        f"{generated_index['case_uid'].nunique():,}"
    )
    print(
        f"Audited K values             : "
        f"{detail_all['k'].nunique():,}"
    )
    print(
        f"Audited K-case rows          : "
        f"{len(detail_all):,}"
    )
    print(
        f"Prediction masks audited     : "
        f"{len(detail_all):,}"
    )
    print(
        f"Passed K-case rows           : "
        f"{int(detail_all['passed'].sum()):,}"
    )
    print(
        f"Failed K-case rows           : "
        f"{len(failures):,}"
    )
    print(
        f"Monotonicity violations      : "
        f"{len(monotonicity_violations):,}"
    )
    print(
        f"Maximum mask score difference: "
        f"{maximum_mask_score_difference}"
    )
    print(
        f"Maximum time-table difference: "
        f"{maximum_time_table_difference}"
    )
    print(
        f"Maximum case-table difference: "
        f"{maximum_case_summary_difference}"
    )
    print(
        "Formal K=2 exact equality    : True"
    )
    print(
        f"Failure table                : "
        f"{FAILURE_NPY}"
    )
    print(
        f"Audit JSON                   : "
        f"{AUDIT_JSON}"
    )

    if not failures.empty:
        print(
            "\nFAILURE PREVIEW"
        )
        print(
            failures[
                [
                    "experiment_id",
                    "k",
                    "case_uid",
                    "case_type",
                    "errors",
                ]
            ].head(30).to_string(
                index=False
            )
        )

    if not monotonicity_violations.empty:
        print(
            "\nMONOTONICITY VIOLATION PREVIEW"
        )
        print(
            monotonicity_violations.head(
                30
            ).to_string(
                index=False
            )
        )

    if status != "passed":
        raise RuntimeError(
            "Stage-17b independent audit failed. "
            "Do not interpret K sensitivity."
        )


if __name__ == "__main__":
    main()
