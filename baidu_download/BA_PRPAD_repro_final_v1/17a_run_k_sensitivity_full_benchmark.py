# -*- coding: utf-8 -*-
"""Stage 17a: run full-benchmark BA-PRPAD K sensitivity.

The 576-case semisynthetic benchmark is already frozen and independently
audited. This stage does NOT regenerate any clean, reference, injected or
ground-truth file.

K grid
------
1.00, 1.50, 1.75, 2.00, 2.25, 2.50, 3.00

Fixed settings
--------------
tau = 0.40
center weight = 1.0
boundary weight = 1.5
minimum reference valid count = 10
benchmark membership = frozen 576 cases
injection settings = frozen Stage-15e files

K=2.00 is reused from the passed formal Stage-16b run. The other six K values
are executed through the exact frozen Stage-16b implementation after changing
only the global K value and versioned result directory.

Outputs
-------
output_npy_v1/17_k_sensitivity_v1/
    runs/k1p00/
    runs/k1p50/
    runs/k1p75/
    runs/k2p25/
    runs/k2p50/
    runs/k3p00/
    k_sensitivity_full_time_predictions.npy/.csv
    k_sensitivity_full_case_diagnostics.npy/.csv
    k_sensitivity_overall_summary.npy/.csv
    k_sensitivity_unit_summary.npy/.csv
    k_sensitivity_run_manifest.json

This stage includes run-integrity checks but is followed by a separate
independent audit stage.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import shutil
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
EXPECTED_TIME_ROWS = 21333
EXPECTED_CASE_TYPES = {
    "core_level_shift": 192,
    "boundary_only": 192,
    "clean_control": 192,
}
EXPECTED_UNITS = (
    "2019_TCG",
    "2019_TCF",
    "2019_TDG",
    "2020_TCG",
    "2020_TCF",
    "2020_TDG",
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
FORCE_K_VALUES: set[float] = set()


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

RUNNER_PATH = (
    PROJECT_ROOT
    / FROZEN_RUNNER_FILENAME
)

BENCHMARK_DIR = (
    OUTPUT_ROOT
    / "12_semisynthetic_benchmark_v1"
)
CASE_INDEX_PATH = (
    BENCHMARK_DIR
    / "generated_cases_v1"
    / "full_generated_case_index.npy"
)
TIME_GT_PATH = (
    BENCHMARK_DIR
    / "generated_cases_v1"
    / "full_parcel_time_ground_truth.npy"
)
EVENT_GT_PATH = (
    BENCHMARK_DIR
    / "generated_cases_v1"
    / "full_event_ground_truth.npy"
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
PREFLIGHT_PATH = (
    FORMAL_ROOT
    / "preflight"
    / "full_five_method_preflight_manifest.json"
)
FORMAL_K2_DIR = (
    FORMAL_ROOT
    / "ba_prpad_k2p0_tau0p4_bw1p5"
)
FORMAL_K2_TIME = (
    FORMAL_K2_DIR
    / "ba_prpad_full_time_predictions.npy"
)
FORMAL_K2_CASE = (
    FORMAL_K2_DIR
    / "ba_prpad_full_case_summary.npy"
)
FORMAL_K2_AUDIT = (
    FORMAL_K2_DIR
    / "ba_prpad_full_run_audit.json"
)
FINAL_FREEZE_AUDIT = (
    FORMAL_ROOT
    / "final_result_freeze_v1"
    / "final_result_freeze_audit.json"
)

RESULT_DIR = (
    OUTPUT_ROOT
    / "17_k_sensitivity_v1"
)
RUNS_DIR = RESULT_DIR / "runs"
INCOMPLETE_DIR = (
    RESULT_DIR
    / "_incomplete_or_invalid_outputs"
)

TIME_NPY = (
    RESULT_DIR
    / "k_sensitivity_full_time_predictions.npy"
)
TIME_CSV = (
    RESULT_DIR
    / "k_sensitivity_full_time_predictions.csv"
)

CASE_NPY = (
    RESULT_DIR
    / "k_sensitivity_full_case_diagnostics.npy"
)
CASE_CSV = (
    RESULT_DIR
    / "k_sensitivity_full_case_diagnostics.csv"
)

SUMMARY_NPY = (
    RESULT_DIR
    / "k_sensitivity_overall_summary.npy"
)
SUMMARY_CSV = (
    RESULT_DIR
    / "k_sensitivity_overall_summary.csv"
)

UNIT_NPY = (
    RESULT_DIR
    / "k_sensitivity_unit_summary.npy"
)
UNIT_CSV = (
    RESULT_DIR
    / "k_sensitivity_unit_summary.csv"
)

MANIFEST_JSON = (
    RESULT_DIR
    / "k_sensitivity_run_manifest.json"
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


def archive_path(
    path: Path,
    *,
    category: str,
) -> None:
    if not path.exists():
        return

    INCOMPLETE_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    stamp = datetime.now().strftime(
        "%Y%m%d_%H%M%S_%f"
    )

    destination = (
        INCOMPLETE_DIR
        / f"{category}_{path.name}_{stamp}"
    )

    shutil.move(
        str(path),
        str(destination),
    )


def import_frozen_runner() -> Any:
    require_path(
        RUNNER_PATH
    )

    actual_hash = sha256_file(
        RUNNER_PATH
    )

    if actual_hash != (
        FROZEN_RUNNER_SHA256
    ):
        raise AssertionError(
            "Frozen Stage-16b runner hash changed.\n"
            f"expected={FROZEN_RUNNER_SHA256}\n"
            f"actual={actual_hash}"
        )

    spec = (
        importlib.util.spec_from_file_location(
            "frozen_stage16b_runner",
            RUNNER_PATH,
        )
    )

    if (
        spec is None
        or spec.loader is None
    ):
        raise ImportError(
            f"Could not import {RUNNER_PATH}"
        )

    module = (
        importlib.util.module_from_spec(
            spec
        )
    )

    spec.loader.exec_module(
        module
    )

    return module


def configure_runner(
    module: Any,
    *,
    k_value: float,
    run_dir: Path,
) -> None:
    module.K = float(
        k_value
    )
    module.TAU = float(
        TAU
    )
    module.CENTER_WEIGHT = float(
        CENTER_WEIGHT
    )
    module.BOUNDARY_WEIGHT = float(
        BOUNDARY_WEIGHT
    )
    module.MIN_REFERENCE_VALID_COUNT = int(
        MIN_REFERENCE_VALID_COUNT
    )

    module.RESULT_DIR = run_dir
    module.UNIT_ROOT = (
        run_dir
        / "unit_runs"
    )
    module.MASK_DIR = (
        run_dir
        / "prediction_masks"
    )
    module.INCOMPLETE_ROOT = (
        run_dir
        / "_incomplete_unit_runs"
    )

    module.TIME_NPY = (
        run_dir
        / "ba_prpad_full_time_predictions.npy"
    )
    module.TIME_CSV = (
        run_dir
        / "ba_prpad_full_time_predictions.csv"
    )

    module.CASE_NPY = (
        run_dir
        / "ba_prpad_full_case_summary.npy"
    )
    module.CASE_CSV = (
        run_dir
        / "ba_prpad_full_case_summary.csv"
    )

    module.METRICS_NPY = (
        run_dir
        / "ba_prpad_full_raw_metrics.npy"
    )
    module.METRICS_CSV = (
        run_dir
        / "ba_prpad_full_raw_metrics.csv"
    )

    module.AUDIT_NPY = (
        run_dir
        / "ba_prpad_full_run_audit.npy"
    )
    module.AUDIT_CSV = (
        run_dir
        / "ba_prpad_full_run_audit.csv"
    )
    module.AUDIT_JSON = (
        run_dir
        / "ba_prpad_full_run_audit.json"
    )

    module.FORCE_FINAL = False
    module.FORCE_UNITS = set()


def validate_run(
    *,
    run_dir: Path,
    expected_k: float,
) -> tuple[
    pd.DataFrame,
    pd.DataFrame,
    dict[str, Any],
]:
    time_path = (
        run_dir
        / "ba_prpad_full_time_predictions.npy"
    )
    case_path = (
        run_dir
        / "ba_prpad_full_case_summary.npy"
    )
    audit_path = (
        run_dir
        / "ba_prpad_full_run_audit.json"
    )

    for path in (
        time_path,
        case_path,
        audit_path,
    ):
        require_path(path)

    audit = load_json(
        audit_path
    )

    if audit.get(
        "status"
    ) != "passed":
        raise AssertionError(
            f"{run_dir}: audit status is not passed."
        )

    parameters = audit.get(
        "parameters",
        {}
    )

    if not np.isclose(
        float(
            parameters.get(
                "k",
                np.nan,
            )
        ),
        expected_k,
        rtol=0.0,
        atol=1e-12,
    ):
        raise AssertionError(
            f"{run_dir}: audit K differs from {expected_k}."
        )

    if int(
        audit.get(
            "case_rows",
            -1,
        )
    ) != EXPECTED_CASES:
        raise AssertionError(
            f"{run_dir}: case count differs."
        )

    if int(
        audit.get(
            "time_rows",
            -1,
        )
    ) != EXPECTED_TIME_ROWS:
        raise AssertionError(
            f"{run_dir}: time row count differs."
        )

    if int(
        audit.get(
            "failed_audit_rows",
            -1,
        )
    ) != 0:
        raise AssertionError(
            f"{run_dir}: failed audit rows are not zero."
        )

    output_hashes = audit.get(
        "output_hashes",
        {}
    )

    if sha256_file(
        time_path
    ) != output_hashes.get(
        "time_predictions"
    ):
        raise AssertionError(
            f"{run_dir}: time-table hash mismatch."
        )

    if sha256_file(
        case_path
    ) != output_hashes.get(
        "case_summary"
    ):
        raise AssertionError(
            f"{run_dir}: case-table hash mismatch."
        )

    time_frame = read_table(
        time_path
    )
    case_frame = read_table(
        case_path
    )

    if len(time_frame) != EXPECTED_TIME_ROWS:
        raise AssertionError(
            f"{run_dir}: loaded time rows differ."
        )

    if len(case_frame) != EXPECTED_CASES:
        raise AssertionError(
            f"{run_dir}: loaded case rows differ."
        )

    if not np.allclose(
        pd.to_numeric(
            time_frame[
                "k"
            ],
            errors="raise",
        ).to_numpy(
            dtype=np.float64
        ),
        expected_k,
        rtol=0.0,
        atol=1e-12,
    ):
        raise AssertionError(
            f"{run_dir}: time-table K differs."
        )

    if not np.allclose(
        pd.to_numeric(
            case_frame[
                "k"
            ],
            errors="raise",
        ).to_numpy(
            dtype=np.float64
        ),
        expected_k,
        rtol=0.0,
        atol=1e-12,
    ):
        raise AssertionError(
            f"{run_dir}: case-table K differs."
        )

    if time_frame[
        [
            "case_uid",
            "t_index_zero_based",
        ]
    ].duplicated().any():
        raise AssertionError(
            f"{run_dir}: duplicate case/time keys."
        )

    if case_frame[
        "case_uid"
    ].duplicated().any():
        raise AssertionError(
            f"{run_dir}: duplicate case keys."
        )

    return (
        time_frame,
        case_frame,
        audit,
    )


def run_is_valid(
    *,
    run_dir: Path,
    expected_k: float,
) -> bool:
    try:
        validate_run(
            run_dir=run_dir,
            expected_k=expected_k,
        )
        return True

    except Exception:
        return False


def archive_invalid_final_outputs(
    run_dir: Path,
) -> None:
    final_names = (
        "ba_prpad_full_time_predictions.npy",
        "ba_prpad_full_time_predictions.csv",
        "ba_prpad_full_case_summary.npy",
        "ba_prpad_full_case_summary.csv",
        "ba_prpad_full_raw_metrics.npy",
        "ba_prpad_full_raw_metrics.csv",
        "ba_prpad_full_run_audit.npy",
        "ba_prpad_full_run_audit.csv",
        "ba_prpad_full_run_audit.json",
    )

    existing = [
        run_dir / name
        for name in final_names
        if (
            run_dir
            / name
        ).exists()
    ]

    if not existing:
        return

    archive_dir = (
        run_dir
        / "_invalid_final_outputs"
        / datetime.now().strftime(
            "%Y%m%d_%H%M%S_%f"
        )
    )

    archive_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    for path in existing:
        shutil.move(
            str(path),
            str(
                archive_dir
                / path.name
            ),
        )


def validate_common_keys(
    frames: list[
        tuple[
            float,
            pd.DataFrame,
            pd.DataFrame,
        ]
    ],
) -> None:
    first_k, first_time, first_case = (
        frames[0]
    )

    time_keys = (
        first_time[
            [
                "case_uid",
                "t_index_zero_based",
                "time_column",
                "injection_time_gt",
                "parcel_time_gt",
            ]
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

    case_keys = (
        first_case[
            [
                "case_uid",
                "parcel_uid",
                "year",
                "region",
                "pilot_case_type",
                "time_count",
                "event_time_count",
            ]
        ]
        .sort_values(
            "case_uid"
        )
        .reset_index(
            drop=True
        )
    )

    for k_value, time_frame, case_frame in (
        frames[1:]
    ):
        candidate_time = (
            time_frame[
                [
                    "case_uid",
                    "t_index_zero_based",
                    "time_column",
                    "injection_time_gt",
                    "parcel_time_gt",
                ]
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

        candidate_case = (
            case_frame[
                [
                    "case_uid",
                    "parcel_uid",
                    "year",
                    "region",
                    "pilot_case_type",
                    "time_count",
                    "event_time_count",
                ]
            ]
            .sort_values(
                "case_uid"
            )
            .reset_index(
                drop=True
            )
        )

        if not time_keys.equals(
            candidate_time
        ):
            raise AssertionError(
                f"K={k_value}: case/time keys or GT differ "
                f"from K={first_k}."
            )

        if not case_keys.equals(
            candidate_case
        ):
            raise AssertionError(
                f"K={k_value}: case metadata differs "
                f"from K={first_k}."
            )


def build_summary_row(
    *,
    k_value: float,
    time_frame: pd.DataFrame,
    case_frame: pd.DataFrame,
    source_kind: str,
    source_dir: Path,
) -> dict[str, Any]:
    reference_valid = (
        time_frame[
            "reference_time_valid"
        ].astype(bool)
    )

    positive_gt_invalid = int(
        (
            time_frame[
                "parcel_time_gt"
            ].astype(bool)
            & ~reference_valid
        ).sum()
    )

    injection_gt_invalid = int(
        (
            time_frame[
                "injection_time_gt"
            ].astype(bool)
            & ~reference_valid
        ).sum()
    )

    if (
        positive_gt_invalid
        or injection_gt_invalid
    ):
        raise AssertionError(
            f"K={k_value}: positive GT occurs at "
            "invalid reference times."
        )

    core_cases = case_frame[
        case_frame[
            "pilot_case_type"
        ].eq(
            "core_level_shift"
        )
    ].copy()

    boundary_cases = case_frame[
        case_frame[
            "pilot_case_type"
        ].eq(
            "boundary_only"
        )
    ].copy()

    clean_cases = case_frame[
        case_frame[
            "pilot_case_type"
        ].eq(
            "clean_control"
        )
    ].copy()

    for label, frame in (
        (
            "core",
            core_cases,
        ),
        (
            "boundary",
            boundary_cases,
        ),
        (
            "clean",
            clean_cases,
        ),
    ):
        expected = (
            EXPECTED_CASE_TYPES[
                {
                    "core": "core_level_shift",
                    "boundary": "boundary_only",
                    "clean": "clean_control",
                }[
                    label
                ]
            ]
        )

        if len(frame) != expected:
            raise AssertionError(
                f"K={k_value}: {label} cases="
                f"{len(frame)}, expected={expected}"
            )

    core_times = time_frame[
        time_frame[
            "pilot_case_type"
        ].eq(
            "core_level_shift"
        )
        & time_frame[
            "injection_time_gt"
        ].astype(bool)
    ].copy()

    boundary_times = time_frame[
        time_frame[
            "pilot_case_type"
        ].eq(
            "boundary_only"
        )
        & time_frame[
            "injection_time_gt"
        ].astype(bool)
    ].copy()

    clean_control_times = time_frame[
        time_frame[
            "pilot_case_type"
        ].eq(
            "clean_control"
        )
        & reference_valid
    ].copy()

    all_clean_copy = time_frame[
        reference_valid
    ].copy()

    core_detected_times = int(
        core_times[
            "injected_parcel_prediction"
        ].astype(bool).sum()
    )

    core_event_any = int(
        core_cases[
            "injected_event_positive_count"
        ].gt(0).sum()
    )

    core_event_majority = int(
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
    )

    core_event_complete = int(
        (
            core_cases[
                "injected_event_positive_count"
            ]
            == core_cases[
                "event_time_count"
            ]
        ).sum()
    )

    core_z01 = int(
        core_cases[
            "paired_event_zero_to_one"
        ].sum()
    )

    core_clean_negative = int(
        (
            core_cases[
                "paired_event_zero_to_one"
            ]
            + core_cases[
                "paired_event_zero_to_zero"
            ]
        ).sum()
    )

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

    boundary_event_any_incremental = int(
        boundary_cases[
            "paired_event_zero_to_one"
        ].gt(0).sum()
    )

    clean_alert_times = int(
        clean_control_times[
            "injected_parcel_prediction"
        ].astype(bool).sum()
    )

    clean_case_any = int(
        clean_control_times.groupby(
            "case_uid"
        )[
            "injected_parcel_prediction"
        ].any().sum()
    )

    all_clean_alert_times = int(
        all_clean_copy[
            "clean_parcel_prediction"
        ].astype(bool).sum()
    )

    return {
        "k": float(
            k_value
        ),
        "k_tag": k_tag(
            k_value
        ),
        "is_main_k": bool(
            np.isclose(
                k_value,
                MAIN_K,
                rtol=0.0,
                atol=1e-12,
            )
        ),
        "source_kind": (
            source_kind
        ),
        "source_directory": str(
            source_dir
        ),
        "case_count": int(
            len(case_frame)
        ),
        "time_row_count": int(
            len(time_frame)
        ),
        "reference_evaluable_time_rows": int(
            reference_valid.sum()
        ),
        "reference_invalid_time_rows": int(
            (
                ~reference_valid
            ).sum()
        ),
        "cases_with_invalid_reference_times": int(
            case_frame[
                "reference_invalid_time_count"
            ].gt(0).sum()
        ),
        "positive_parcel_gt_at_invalid_rows": (
            positive_gt_invalid
        ),
        "injection_gt_at_invalid_rows": (
            injection_gt_invalid
        ),
        "core_event_time_detected": (
            core_detected_times
        ),
        "core_event_time_total": int(
            len(core_times)
        ),
        "core_event_time_detection_rate": (
            safe_ratio(
                core_detected_times,
                len(core_times),
            )
        ),
        "core_event_any_detected": (
            core_event_any
        ),
        "core_event_any_total": int(
            len(core_cases)
        ),
        "core_event_any_detection_rate": (
            safe_ratio(
                core_event_any,
                len(core_cases),
            )
        ),
        "core_event_majority_detected": (
            core_event_majority
        ),
        "core_event_majority_detection_rate": (
            safe_ratio(
                core_event_majority,
                len(core_cases),
            )
        ),
        "core_event_complete_detected": (
            core_event_complete
        ),
        "core_event_complete_detection_rate": (
            safe_ratio(
                core_event_complete,
                len(core_cases),
            )
        ),
        "core_new_activation_times": (
            core_z01
        ),
        "core_clean_negative_event_times": (
            core_clean_negative
        ),
        "core_conditional_new_activation_rate": (
            safe_ratio(
                core_z01,
                core_clean_negative,
            )
        ),
        "boundary_incremental_trigger_times": (
            boundary_z01
        ),
        "boundary_clean_negative_event_times": (
            boundary_clean_negative
        ),
        "boundary_conditional_incremental_trigger_rate": (
            safe_ratio(
                boundary_z01,
                boundary_clean_negative,
            )
        ),
        "boundary_cases_with_incremental_trigger": (
            boundary_event_any_incremental
        ),
        "boundary_event_any_incremental_trigger_rate": (
            safe_ratio(
                boundary_event_any_incremental,
                len(boundary_cases),
            )
        ),
        "clean_control_evaluable_time_rows": int(
            len(clean_control_times)
        ),
        "clean_control_alert_times": (
            clean_alert_times
        ),
        "clean_control_background_alert_rate": (
            safe_ratio(
                clean_alert_times,
                len(clean_control_times),
            )
        ),
        "clean_control_cases_with_any_alert": (
            clean_case_any
        ),
        "clean_control_case_any_alert_rate": (
            safe_ratio(
                clean_case_any,
                len(clean_cases),
            )
        ),
        "all_clean_copy_evaluable_time_rows": int(
            len(all_clean_copy)
        ),
        "all_clean_copy_alert_times": (
            all_clean_alert_times
        ),
        "all_clean_copy_background_alert_rate": (
            safe_ratio(
                all_clean_alert_times,
                len(all_clean_copy),
            )
        ),
    }


def build_unit_summary(
    *,
    k_value: float,
    time_frame: pd.DataFrame,
    case_frame: pd.DataFrame,
) -> pd.DataFrame:
    rows: list[
        dict[str, Any]
    ] = []

    for unit_name in (
        EXPECTED_UNITS
    ):
        unit_time = time_frame[
            time_frame[
                "experiment_id"
            ].astype(str).eq(
                unit_name
            )
        ].copy()

        unit_case = case_frame[
            case_frame[
                "experiment_id"
            ].astype(str).eq(
                unit_name
            )
        ].copy()

        if len(unit_case) != 96:
            raise AssertionError(
                f"K={k_value}/{unit_name}: "
                f"cases={len(unit_case)}, expected=96"
            )

        core_case = unit_case[
            unit_case[
                "pilot_case_type"
            ].eq(
                "core_level_shift"
            )
        ]

        boundary_case = unit_case[
            unit_case[
                "pilot_case_type"
            ].eq(
                "boundary_only"
            )
        ]

        clean_case = unit_case[
            unit_case[
                "pilot_case_type"
            ].eq(
                "clean_control"
            )
        ]

        if (
            len(core_case) != 32
            or len(boundary_case) != 32
            or len(clean_case) != 32
        ):
            raise AssertionError(
                f"K={k_value}/{unit_name}: "
                "case-type balance differs."
            )

        valid = (
            unit_time[
                "reference_time_valid"
            ].astype(bool)
        )

        core_event_times = unit_time[
            unit_time[
                "pilot_case_type"
            ].eq(
                "core_level_shift"
            )
            & unit_time[
                "injection_time_gt"
            ].astype(bool)
        ]

        clean_times = unit_time[
            unit_time[
                "pilot_case_type"
            ].eq(
                "clean_control"
            )
            & valid
        ]

        boundary_z01 = int(
            boundary_case[
                "paired_event_zero_to_one"
            ].sum()
        )

        boundary_clean_negative = int(
            (
                boundary_case[
                    "paired_event_zero_to_one"
                ]
                + boundary_case[
                    "paired_event_zero_to_zero"
                ]
            ).sum()
        )

        rows.append(
            {
                "k": float(
                    k_value
                ),
                "k_tag": k_tag(
                    k_value
                ),
                "year": str(
                    unit_case[
                        "year"
                    ].iloc[0]
                ),
                "region": str(
                    unit_case[
                        "region"
                    ].iloc[0]
                ),
                "experiment_id": (
                    unit_name
                ),
                "case_count": int(
                    len(unit_case)
                ),
                "core_case_count": int(
                    len(core_case)
                ),
                "core_event_time_detected": int(
                    core_event_times[
                        "injected_parcel_prediction"
                    ].astype(bool).sum()
                ),
                "core_event_time_total": int(
                    len(core_event_times)
                ),
                "core_event_time_detection_rate": (
                    safe_ratio(
                        int(
                            core_event_times[
                                "injected_parcel_prediction"
                            ].astype(bool).sum()
                        ),
                        len(core_event_times),
                    )
                ),
                "core_event_any_detected": int(
                    core_case[
                        "injected_event_positive_count"
                    ].gt(0).sum()
                ),
                "core_event_majority_detected": int(
                    (
                        core_case[
                            "injected_event_positive_count"
                        ]
                        >= np.ceil(
                            core_case[
                                "event_time_count"
                            ] / 2.0
                        )
                    ).sum()
                ),
                "boundary_incremental_trigger_times": (
                    boundary_z01
                ),
                "boundary_clean_negative_event_times": (
                    boundary_clean_negative
                ),
                "boundary_conditional_incremental_trigger_rate": (
                    safe_ratio(
                        boundary_z01,
                        boundary_clean_negative,
                    )
                ),
                "clean_control_evaluable_time_rows": int(
                    len(clean_times)
                ),
                "clean_control_alert_times": int(
                    clean_times[
                        "injected_parcel_prediction"
                    ].astype(bool).sum()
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
    )


def main() -> None:
    print("=" * 120)
    print(
        "STAGE 17A — FULL-BENCHMARK BA-PRPAD K SENSITIVITY"
    )
    print("=" * 120)
    print(f"Project root       : {PROJECT_ROOT}")
    print(f"Frozen runner      : {RUNNER_PATH}")
    print(f"K grid             : {list(K_VALUES)}")
    print(f"Fixed tau          : {TAU}")
    print(f"Fixed center weight: {CENTER_WEIGHT}")
    print(f"Fixed boundary wt. : {BOUNDARY_WEIGHT}")
    print(f"Result directory   : {RESULT_DIR}")
    print("=" * 120)

    for path in (
        CASE_INDEX_PATH,
        TIME_GT_PATH,
        EVENT_GT_PATH,
        BENCHMARK_AUDIT_PATH,
        PREFLIGHT_PATH,
        FORMAL_K2_TIME,
        FORMAL_K2_CASE,
        FORMAL_K2_AUDIT,
        FINAL_FREEZE_AUDIT,
        RUNNER_PATH,
    ):
        require_path(path)

    benchmark_audit = load_json(
        BENCHMARK_AUDIT_PATH
    )
    preflight = load_json(
        PREFLIGHT_PATH
    )
    formal_k2_audit = load_json(
        FORMAL_K2_AUDIT
    )
    final_freeze_audit = load_json(
        FINAL_FREEZE_AUDIT
    )

    for label, audit in (
        (
            "benchmark independent audit",
            benchmark_audit,
        ),
        (
            "five-method preflight",
            preflight,
        ),
        (
            "formal K=2.0 run audit",
            formal_k2_audit,
        ),
        (
            "final five-method freeze audit",
            final_freeze_audit,
        ),
    ):
        if audit.get(
            "status"
        ) != "passed":
            raise AssertionError(
                f"{label} did not pass."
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
            "Benchmark audited-case count is not 576."
        )

    if int(
        benchmark_counts.get(
            "failed_cases",
            -1,
        )
    ) != 0:
        raise AssertionError(
            "Benchmark audit contains failures."
        )

    if int(
        formal_k2_audit.get(
            "case_rows",
            -1,
        )
    ) != EXPECTED_CASES:
        raise AssertionError(
            "Formal K=2.0 run case count differs."
        )

    if int(
        formal_k2_audit.get(
            "failed_audit_rows",
            -1,
        )
    ) != 0:
        raise AssertionError(
            "Formal K=2.0 run audit contains failures."
        )

    final_outputs = (
        TIME_NPY,
        TIME_CSV,
        CASE_NPY,
        CASE_CSV,
        SUMMARY_NPY,
        SUMMARY_CSV,
        UNIT_NPY,
        UNIT_CSV,
        MANIFEST_JSON,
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
            "Stage-17a combined outputs already exist. "
            "Per-K run checkpoints are preserved. Move only "
            "the combined files before rebuilding:\n"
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
    RUNS_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    runner = import_frozen_runner()

    all_runs: list[
        tuple[
            float,
            pd.DataFrame,
            pd.DataFrame,
        ]
    ] = []

    run_manifests: list[
        dict[str, Any]
    ] = []

    time_parts: list[
        pd.DataFrame
    ] = []

    case_parts: list[
        pd.DataFrame
    ] = []

    summary_rows: list[
        dict[str, Any]
    ] = []

    unit_parts: list[
        pd.DataFrame
    ] = []

    for k_value in K_VALUES:
        tag = k_tag(
            k_value
        )

        print("\n" + "#" * 120)
        print(
            f"K SENSITIVITY VALUE: K={k_value:.2f} ({tag})"
        )
        print("#" * 120)

        if np.isclose(
            k_value,
            MAIN_K,
            rtol=0.0,
            atol=1e-12,
        ):
            run_dir = (
                FORMAL_K2_DIR
            )
            source_kind = (
                "reused_frozen_stage16b_main_run"
            )

            (
                time_frame,
                case_frame,
                audit,
            ) = validate_run(
                run_dir=run_dir,
                expected_k=k_value,
            )

            print(
                "[K=2.00] passed frozen formal Stage-16b "
                "result reused; no detector rerun."
            )

        else:
            run_dir = (
                RUNS_DIR
                / tag
            )
            source_kind = (
                "new_stage17a_sensitivity_run"
            )

            if (
                k_value not in FORCE_K_VALUES
                and run_is_valid(
                    run_dir=run_dir,
                    expected_k=k_value,
                )
            ):
                (
                    time_frame,
                    case_frame,
                    audit,
                ) = validate_run(
                    run_dir=run_dir,
                    expected_k=k_value,
                )

                print(
                    f"[K={k_value:.2f}] valid completed "
                    "run reused."
                )

            else:
                if k_value in (
                    FORCE_K_VALUES
                ):
                    archive_path(
                        run_dir,
                        category=(
                            f"forced_{tag}"
                        ),
                    )

                elif run_dir.exists():
                    archive_invalid_final_outputs(
                        run_dir
                    )

                configure_runner(
                    runner,
                    k_value=k_value,
                    run_dir=run_dir,
                )

                runner.main()

                (
                    time_frame,
                    case_frame,
                    audit,
                ) = validate_run(
                    run_dir=run_dir,
                    expected_k=k_value,
                )

                print(
                    f"[K={k_value:.2f}] full run and "
                    "integrity checks passed."
                )

        time_frame = (
            time_frame.copy()
        )
        case_frame = (
            case_frame.copy()
        )

        time_frame.insert(
            0,
            "k_sensitivity_tag",
            tag,
        )
        time_frame.insert(
            1,
            "k_sensitivity_source",
            source_kind,
        )

        case_frame.insert(
            0,
            "k_sensitivity_tag",
            tag,
        )
        case_frame.insert(
            1,
            "k_sensitivity_source",
            source_kind,
        )

        all_runs.append(
            (
                k_value,
                time_frame,
                case_frame,
            )
        )

        time_parts.append(
            time_frame
        )
        case_parts.append(
            case_frame
        )

        summary_rows.append(
            build_summary_row(
                k_value=k_value,
                time_frame=time_frame,
                case_frame=case_frame,
                source_kind=source_kind,
                source_dir=run_dir,
            )
        )

        unit_parts.append(
            build_unit_summary(
                k_value=k_value,
                time_frame=time_frame,
                case_frame=case_frame,
            )
        )

        run_manifests.append(
            {
                "k": float(
                    k_value
                ),
                "k_tag": tag,
                "source_kind": (
                    source_kind
                ),
                "source_directory": str(
                    run_dir
                ),
                "audit_path": str(
                    run_dir
                    / "ba_prpad_full_run_audit.json"
                ),
                "audit_sha256": sha256_file(
                    run_dir
                    / "ba_prpad_full_run_audit.json"
                ),
                "time_table_sha256": sha256_file(
                    run_dir
                    / "ba_prpad_full_time_predictions.npy"
                ),
                "case_table_sha256": sha256_file(
                    run_dir
                    / "ba_prpad_full_case_summary.npy"
                ),
                "prediction_mask_files": int(
                    len(
                        list(
                            (
                                run_dir
                                / "prediction_masks"
                            ).glob(
                                "**/ba_prpad_*.npz"
                            )
                        )
                    )
                ),
            }
        )

    validate_common_keys(
        all_runs
    )

    combined_time = pd.concat(
        time_parts,
        ignore_index=True,
    ).sort_values(
        [
            "k",
            "year",
            "region",
            "pilot_case_type",
            "case_uid",
            "t_index_zero_based",
        ]
    ).reset_index(
        drop=True
    )

    combined_case = pd.concat(
        case_parts,
        ignore_index=True,
    ).sort_values(
        [
            "k",
            "year",
            "region",
            "pilot_case_type",
            "case_uid",
        ]
    ).reset_index(
        drop=True
    )

    summary = pd.DataFrame(
        summary_rows
    ).sort_values(
        "k"
    ).reset_index(
        drop=True
    )

    unit_summary = pd.concat(
        unit_parts,
        ignore_index=True,
    ).sort_values(
        [
            "k",
            "experiment_id",
        ]
    ).reset_index(
        drop=True
    )

    expected_total_time = (
        len(
            K_VALUES
        )
        * EXPECTED_TIME_ROWS
    )
    expected_total_cases = (
        len(
            K_VALUES
        )
        * EXPECTED_CASES
    )

    if len(combined_time) != (
        expected_total_time
    ):
        raise AssertionError(
            f"Combined time rows={len(combined_time)}, "
            f"expected={expected_total_time}"
        )

    if len(combined_case) != (
        expected_total_cases
    ):
        raise AssertionError(
            f"Combined case rows={len(combined_case)}, "
            f"expected={expected_total_cases}"
        )

    if len(summary) != len(
        K_VALUES
    ):
        raise AssertionError(
            "Overall summary row count differs."
        )

    if len(unit_summary) != (
        len(
            K_VALUES
        )
        * len(
            EXPECTED_UNITS
        )
    ):
        raise AssertionError(
            "Unit summary row count differs."
        )

    if combined_time[
        [
            "k",
            "case_uid",
            "t_index_zero_based",
        ]
    ].duplicated().any():
        raise AssertionError(
            "Combined K/case/time keys are duplicated."
        )

    if combined_case[
        [
            "k",
            "case_uid",
        ]
    ].duplicated().any():
        raise AssertionError(
            "Combined K/case keys are duplicated."
        )

    if not (
        summary[
            "positive_parcel_gt_at_invalid_rows"
        ].eq(0).all()
        and summary[
            "injection_gt_at_invalid_rows"
        ].eq(0).all()
    ):
        raise AssertionError(
            "Positive GT occurs at invalid references."
        )

    if not summary[
        "reference_evaluable_time_rows"
    ].nunique() == 1:
        raise AssertionError(
            "Reference-valid time count changed across K."
        )

    if not summary[
        "reference_invalid_time_rows"
    ].nunique() == 1:
        raise AssertionError(
            "Reference-invalid time count changed across K."
        )

    save_table(
        combined_time,
        TIME_NPY,
        TIME_CSV,
    )

    save_table(
        combined_case,
        CASE_NPY,
        CASE_CSV,
    )

    save_table(
        summary,
        SUMMARY_NPY,
        SUMMARY_CSV,
    )

    save_table(
        unit_summary,
        UNIT_NPY,
        UNIT_CSV,
    )

    manifest = {
        "status": "passed",
        "created_at": datetime.now().isoformat(
            timespec="seconds"
        ),
        "project_root": str(
            PROJECT_ROOT
        ),
        "result_directory": str(
            RESULT_DIR
        ),
        "benchmark_regenerated": False,
        "injection_regenerated": False,
        "reference_regenerated": False,
        "ground_truth_regenerated": False,
        "frozen_benchmark_case_count": (
            EXPECTED_CASES
        ),
        "k_values": [
            float(value)
            for value in K_VALUES
        ],
        "main_k": MAIN_K,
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
        "frozen_runner": {
            "path": str(
                RUNNER_PATH
            ),
            "sha256": sha256_file(
                RUNNER_PATH
            ),
        },
        "input_hashes": {
            "case_index": sha256_file(
                CASE_INDEX_PATH
            ),
            "time_ground_truth": sha256_file(
                TIME_GT_PATH
            ),
            "event_ground_truth": sha256_file(
                EVENT_GT_PATH
            ),
            "benchmark_audit": sha256_file(
                BENCHMARK_AUDIT_PATH
            ),
            "preflight": sha256_file(
                PREFLIGHT_PATH
            ),
            "formal_k2_audit": sha256_file(
                FORMAL_K2_AUDIT
            ),
            "final_freeze_audit": sha256_file(
                FINAL_FREEZE_AUDIT
            ),
        },
        "counts": {
            "k_values": int(
                len(
                    K_VALUES
                )
            ),
            "new_detector_runs": int(
                len(
                    K_VALUES
                )
                - 1
            ),
            "reused_main_runs": 1,
            "combined_time_rows": int(
                len(combined_time)
            ),
            "combined_case_rows": int(
                len(combined_case)
            ),
            "overall_summary_rows": int(
                len(summary)
            ),
            "unit_summary_rows": int(
                len(unit_summary)
            ),
        },
        "run_manifests": (
            run_manifests
        ),
        "verification": {
            "same_case_keys_across_k": True,
            "same_time_keys_across_k": True,
            "same_ground_truth_across_k": True,
            "same_reference_validity_across_k": True,
            "positive_gt_at_invalid_reference_times": 0,
            "main_k_reused_without_rerun": True,
        },
        "output_hashes": {
            "combined_time": sha256_file(
                TIME_NPY
            ),
            "combined_case": sha256_file(
                CASE_NPY
            ),
            "overall_summary": sha256_file(
                SUMMARY_NPY
            ),
            "unit_summary": sha256_file(
                UNIT_NPY
            ),
        },
        "next_required_step": (
            "Independently audit all K-specific predictions and "
            "quantify local stability around K=2.0 before using "
            "the K-sensitivity result in the manuscript."
        ),
    }

    MANIFEST_JSON.write_text(
        json.dumps(
            manifest,
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    print("\n" + "=" * 120)
    print(
        "STAGE 17A FULL-BENCHMARK K SENSITIVITY PASSED"
    )
    print("=" * 120)
    print(
        f"K values              : "
        f"{list(K_VALUES)}"
    )
    print(
        f"New detector runs     : "
        f"{len(K_VALUES) - 1}"
    )
    print(
        "K=2.00 formal run     : reused"
    )
    print(
        f"Combined case rows    : "
        f"{len(combined_case):,}"
    )
    print(
        f"Combined time rows    : "
        f"{len(combined_time):,}"
    )
    print(
        f"Overall summary rows  : "
        f"{len(summary):,}"
    )
    print(
        f"Unit summary rows     : "
        f"{len(unit_summary):,}"
    )

    display_columns = [
        "k",
        "core_event_time_detection_rate",
        "core_event_any_detection_rate",
        "core_event_majority_detection_rate",
        "boundary_conditional_incremental_trigger_rate",
        "clean_control_background_alert_rate",
        "all_clean_copy_background_alert_rate",
        "reference_invalid_time_rows",
    ]

    print(
        "\nK SENSITIVITY OVERALL SUMMARY"
    )

    print(
        summary[
            display_columns
        ].to_string(
            index=False
        )
    )

    print(
        f"\nSummary NPY  : {SUMMARY_NPY}"
    )
    print(
        f"Manifest JSON: {MANIFEST_JSON}"
    )


if __name__ == "__main__":
    main()
