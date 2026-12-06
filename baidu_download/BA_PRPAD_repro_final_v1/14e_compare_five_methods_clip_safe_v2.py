# -*- coding: utf-8 -*-
"""Build the unified five-method comparison on clip-safe pilot v2.

Methods
-------
MeanSTD, MedianMAD, ParcelMeanSTD, IForestTime, BA-PRPAD.

This script does not rerun any detector. It combines:
- the independently audited four-baseline outputs;
- the audited BA-PRPAD clip-safe-v2 outputs.

It verifies identical case/time keys and ground truth across all five methods,
then writes:
- a unified long time-prediction table;
- a five-method wide prediction matrix;
- a unified case-level diagnostic table;
- the complete 23-metric table for all five methods;
- a compact primary comparison table;
- unified unit-level summaries;
- paired transition summaries;
- exploratory paired exact McNemar tests on 48 core events.

Important interpretation
------------------------
Boundary specificity is measured with clean 0 -> injected 1 transitions.
Clean 1 -> injected 1 alerts are pre-existing background alerts.
Clean-control alert rates are background burden, not confirmed FPR.
The exact McNemar tests are exploratory because the 48 pilot events are a
stratified benchmark sample rather than a random population sample.

Run from project root:
    python .\14e_compare_five_methods_clip_safe_v2.py
"""

from __future__ import annotations

import hashlib
import itertools
import json
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import binomtest

from npy_table_io import read_table, save_dataframe_npy


FORCE = False

METHODS = (
    "MeanSTD",
    "MedianMAD",
    "ParcelMeanSTD",
    "IForestTime",
    "BA-PRPAD",
)

PRIMARY_METRICS = (
    "event_time_detection_rate",
    "event_any_detection_rate",
    "event_majority_detection_rate",
    "event_complete_detection_rate",
    "new_activation_rate_clean_negative_times",
    "event_any_new_activation_rate",
    "incremental_event_time_false_trigger_rate",
    "conditional_clean_negative_false_trigger_rate",
    "event_any_incremental_false_trigger_rate",
    "clean_control_case_any_alert_rate",
    "clean_control_time_alert_rate",
    "all_clean_copy_time_alert_rate",
)

EVENT_ENDPOINTS = (
    "event_detected_any",
    "event_detected_majority",
    "event_detected_all",
)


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
RESULTS_ROOT = (
    PROJECT_ROOT
    / "output_npy_v1"
    / "13_semisynthetic_results_v1"
)

BASELINE_DIR = RESULTS_ROOT / "pilot_clip_safe_v2_four_baselines"
BA_DIR = (
    RESULTS_ROOT
    / "pilot_clip_safe_v2_ba_prpad_k2p0_tau0p4_bw1p5"
)
OUTPUT_DIR = RESULTS_ROOT / "pilot_clip_safe_v2_five_method_comparison"

BASELINE_TIME_PATH = BASELINE_DIR / "four_baseline_time_predictions.npy"
BASELINE_CASE_PATH = BASELINE_DIR / "four_baseline_case_summary.npy"
BASELINE_METRICS_PATH = (
    BASELINE_DIR / "four_baseline_interpretable_metrics.npy"
)
BASELINE_INTERPRET_AUDIT_PATH = (
    BASELINE_DIR / "four_baseline_interpretation_audit.json"
)
BASELINE_INDEPENDENT_AUDIT_PATH = (
    BASELINE_DIR / "four_baseline_independent_audit.json"
)

BA_TIME_PATH = BA_DIR / "ba_prpad_clip_safe_v2_time_predictions.npy"
BA_CASE_PATH = BA_DIR / "ba_prpad_clip_safe_v2_case_summary.npy"
BA_METRICS_PATH = (
    BA_DIR / "ba_prpad_clip_safe_v2_interpretable_metrics.npy"
)
BA_RUN_AUDIT_PATH = BA_DIR / "ba_prpad_clip_safe_v2_run_audit.json"
BA_INTERPRET_AUDIT_PATH = (
    BA_DIR / "ba_prpad_clip_safe_v2_interpretation_audit.json"
)

LONG_TIME_NPY = OUTPUT_DIR / "five_method_time_predictions.npy"
LONG_TIME_CSV = OUTPUT_DIR / "five_method_time_predictions.csv"

WIDE_TIME_NPY = OUTPUT_DIR / "five_method_time_prediction_matrix.npy"
WIDE_TIME_CSV = OUTPUT_DIR / "five_method_time_prediction_matrix.csv"

CASE_NPY = OUTPUT_DIR / "five_method_case_diagnostics.npy"
CASE_CSV = OUTPUT_DIR / "five_method_case_diagnostics.csv"

METRICS_NPY = OUTPUT_DIR / "five_method_interpretable_metrics.npy"
METRICS_CSV = OUTPUT_DIR / "five_method_interpretable_metrics.csv"

PRIMARY_NPY = OUTPUT_DIR / "five_method_primary_comparison.npy"
PRIMARY_CSV = OUTPUT_DIR / "five_method_primary_comparison.csv"

UNIT_NPY = OUTPUT_DIR / "five_method_unit_summary.npy"
UNIT_CSV = OUTPUT_DIR / "five_method_unit_summary.csv"

TRANSITION_NPY = OUTPUT_DIR / "five_method_transition_summary.npy"
TRANSITION_CSV = OUTPUT_DIR / "five_method_transition_summary.csv"

PAIRWISE_NPY = OUTPUT_DIR / "five_method_pairwise_event_tests.npy"
PAIRWISE_CSV = OUTPUT_DIR / "five_method_pairwise_event_tests.csv"

AUDIT_JSON = OUTPUT_DIR / "five_method_comparison_audit.json"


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


def safe_ratio(
    numerator: int | float,
    denominator: int | float,
) -> float:
    if not denominator:
        return np.nan
    return float(numerator) / float(denominator)


def event_status(
    detected: int,
    duration: int,
) -> str:
    if duration <= 0:
        return "not_applicable"
    if detected == duration:
        return "complete"
    if detected >= int(np.ceil(duration / 2.0)):
        return "majority_partial"
    if detected > 0:
        return "minor_partial"
    return "missed"


def holm_adjust(
    p_values: list[float],
) -> list[float]:
    values = np.asarray(p_values, dtype=np.float64)
    order = np.argsort(values)
    adjusted = np.empty_like(values)

    running = 0.0
    total = len(values)

    for rank, index in enumerate(order):
        candidate = min(
            1.0,
            (total - rank) * values[index],
        )
        running = max(running, candidate)
        adjusted[index] = running

    return adjusted.tolist()


def normalize_time_table(
    frame: pd.DataFrame,
    expected_methods: set[str],
    label: str,
) -> pd.DataFrame:
    required = {
        "method",
        "year",
        "region",
        "experiment_id",
        "file",
        "parcel_id",
        "crop_label",
        "parcel_uid",
        "case_uid",
        "pilot_case_type",
        "t_index_zero_based",
        "time_column",
        "injection_time_gt",
        "parcel_time_gt",
        "clean_center_anomaly_rate",
        "injected_center_anomaly_rate",
        "clean_boundary_anomaly_rate",
        "injected_boundary_anomaly_rate",
        "clean_parcel_prediction",
        "injected_parcel_prediction",
    }
    require_columns(frame, required, label)

    methods = set(frame["method"].astype(str).unique())
    if methods != expected_methods:
        raise AssertionError(
            f"{label}: methods={sorted(methods)}, "
            f"expected={sorted(expected_methods)}"
        )

    columns = [
        "method",
        "year",
        "region",
        "experiment_id",
        "file",
        "parcel_id",
        "crop_label",
        "parcel_uid",
        "case_uid",
        "pilot_case_type",
        "t_index_zero_based",
        "time_column",
        "injection_time_gt",
        "parcel_time_gt",
        "clean_center_anomaly_rate",
        "injected_center_anomaly_rate",
        "clean_boundary_anomaly_rate",
        "injected_boundary_anomaly_rate",
        "clean_parcel_prediction",
        "injected_parcel_prediction",
    ]
    output = frame[columns].copy()

    output["method"] = output["method"].astype(str)
    output["year"] = output["year"].astype(str)
    output["region"] = output["region"].astype(str)
    output["experiment_id"] = output["experiment_id"].astype(str)
    output["file"] = output["file"].astype(str)
    output["parcel_id"] = pd.to_numeric(
        output["parcel_id"],
        errors="raise",
    ).astype(np.int64)
    output["crop_label"] = pd.to_numeric(
        output["crop_label"],
        errors="raise",
    ).astype(np.int64)
    output["parcel_uid"] = output["parcel_uid"].astype(str)
    output["case_uid"] = output["case_uid"].astype(str)
    output["pilot_case_type"] = output[
        "pilot_case_type"
    ].astype(str)
    output["t_index_zero_based"] = pd.to_numeric(
        output["t_index_zero_based"],
        errors="raise",
    ).astype(np.int64)
    output["time_column"] = output["time_column"].astype(str)
    output["injection_time_gt"] = output[
        "injection_time_gt"
    ].astype(bool)
    output["parcel_time_gt"] = output[
        "parcel_time_gt"
    ].astype(bool)
    output["clean_parcel_prediction"] = output[
        "clean_parcel_prediction"
    ].astype(bool)
    output["injected_parcel_prediction"] = output[
        "injected_parcel_prediction"
    ].astype(bool)

    for column in (
        "clean_center_anomaly_rate",
        "injected_center_anomaly_rate",
        "clean_boundary_anomaly_rate",
        "injected_boundary_anomaly_rate",
    ):
        output[column] = pd.to_numeric(
            output[column],
            errors="coerce",
        )

    return output


def normalize_case_table(
    frame: pd.DataFrame,
    expected_methods: set[str],
    label: str,
) -> pd.DataFrame:
    required = {
        "method",
        "year",
        "region",
        "experiment_id",
        "file",
        "parcel_id",
        "crop_label",
        "parcel_uid",
        "case_uid",
        "pilot_case_type",
        "time_count",
        "event_time_count",
        "clean_parcel_positive_count",
        "injected_parcel_positive_count",
        "clean_event_positive_count",
        "injected_event_positive_count",
        "paired_event_zero_to_one",
        "paired_event_one_to_one",
        "paired_event_zero_to_zero",
        "paired_event_one_to_zero",
    }
    require_columns(frame, required, label)

    methods = set(frame["method"].astype(str).unique())
    if methods != expected_methods:
        raise AssertionError(
            f"{label}: methods={sorted(methods)}, "
            f"expected={sorted(expected_methods)}"
        )

    columns = [
        "method",
        "year",
        "region",
        "experiment_id",
        "file",
        "parcel_id",
        "crop_label",
        "parcel_uid",
        "case_uid",
        "pilot_case_type",
        "time_count",
        "event_time_count",
        "clean_parcel_positive_count",
        "injected_parcel_positive_count",
        "clean_event_positive_count",
        "injected_event_positive_count",
        "paired_event_zero_to_one",
        "paired_event_one_to_one",
        "paired_event_zero_to_zero",
        "paired_event_one_to_zero",
    ]
    output = frame[columns].copy()

    output["method"] = output["method"].astype(str)
    output["year"] = output["year"].astype(str)
    output["region"] = output["region"].astype(str)
    output["experiment_id"] = output["experiment_id"].astype(str)
    output["file"] = output["file"].astype(str)
    output["parcel_uid"] = output["parcel_uid"].astype(str)
    output["case_uid"] = output["case_uid"].astype(str)
    output["pilot_case_type"] = output[
        "pilot_case_type"
    ].astype(str)

    integer_columns = [
        "parcel_id",
        "crop_label",
        "time_count",
        "event_time_count",
        "clean_parcel_positive_count",
        "injected_parcel_positive_count",
        "clean_event_positive_count",
        "injected_event_positive_count",
        "paired_event_zero_to_one",
        "paired_event_one_to_one",
        "paired_event_zero_to_zero",
        "paired_event_one_to_zero",
    ]
    for column in integer_columns:
        output[column] = pd.to_numeric(
            output[column],
            errors="raise",
        ).astype(np.int64)

    output["event_detected_any"] = (
        output["injected_event_positive_count"] > 0
    )
    output["event_detected_majority"] = (
        output["event_time_count"] > 0
    ) & (
        output["injected_event_positive_count"]
        >= np.ceil(output["event_time_count"] / 2.0)
    )
    output["event_detected_all"] = (
        output["event_time_count"] > 0
    ) & (
        output["injected_event_positive_count"]
        == output["event_time_count"]
    )
    output["event_new_activation_any"] = (
        output["paired_event_zero_to_one"] > 0
    )
    output["event_new_activation_majority"] = (
        output["event_time_count"] > 0
    ) & (
        output["paired_event_zero_to_one"]
        >= np.ceil(output["event_time_count"] / 2.0)
    )
    output["event_new_activation_all"] = (
        output["event_time_count"] > 0
    ) & (
        output["paired_event_zero_to_one"]
        == output["event_time_count"]
    )

    output["event_status"] = [
        event_status(int(detected), int(duration))
        for detected, duration in zip(
            output["injected_event_positive_count"],
            output["event_time_count"],
        )
    ]
    output["new_activation_status"] = [
        event_status(int(detected), int(duration))
        for detected, duration in zip(
            output["paired_event_zero_to_one"],
            output["event_time_count"],
        )
    ]

    return output


def validate_common_time_keys(
    time_table: pd.DataFrame,
) -> pd.DataFrame:
    key_columns = [
        "case_uid",
        "t_index_zero_based",
        "time_column",
    ]
    metadata_columns = [
        "year",
        "region",
        "experiment_id",
        "file",
        "parcel_id",
        "crop_label",
        "parcel_uid",
        "pilot_case_type",
        "injection_time_gt",
        "parcel_time_gt",
    ]

    if time_table[
        ["method", *key_columns]
    ].duplicated().any():
        raise AssertionError(
            "Duplicate method/case/time rows in unified time table."
        )

    reference_method = METHODS[0]
    reference = (
        time_table[
            time_table["method"].eq(reference_method)
        ][key_columns + metadata_columns]
        .sort_values(key_columns)
        .reset_index(drop=True)
    )

    if len(reference) != 4569:
        raise AssertionError(
            f"Reference method time rows={len(reference)}, expected=4569."
        )

    for method in METHODS[1:]:
        candidate = (
            time_table[
                time_table["method"].eq(method)
            ][key_columns + metadata_columns]
            .sort_values(key_columns)
            .reset_index(drop=True)
        )

        if len(candidate) != 4569:
            raise AssertionError(
                f"{method}: time rows={len(candidate)}, expected=4569."
            )
        if not reference[key_columns].equals(
            candidate[key_columns]
        ):
            raise AssertionError(
                f"{method}: time-key set/order differs from {reference_method}."
            )

        for column in metadata_columns:
            left = reference[column]
            right = candidate[column]
            if column in {
                "injection_time_gt",
                "parcel_time_gt",
            }:
                equal = np.array_equal(
                    left.astype(bool).to_numpy(),
                    right.astype(bool).to_numpy(),
                )
            else:
                equal = left.astype(str).equals(
                    right.astype(str)
                )
            if not equal:
                raise AssertionError(
                    f"{method}: metadata/GT column differs: {column}"
                )

    return reference


def validate_common_case_keys(
    case_table: pd.DataFrame,
) -> None:
    if case_table[
        ["method", "case_uid"]
    ].duplicated().any():
        raise AssertionError(
            "Duplicate method/case rows in unified case table."
        )

    reference = set(
        case_table.loc[
            case_table["method"].eq(METHODS[0]),
            "case_uid",
        ].astype(str)
    )
    if len(reference) != 120:
        raise AssertionError(
            "Reference method does not contain 120 unique cases."
        )

    for method in METHODS[1:]:
        candidate = set(
            case_table.loc[
                case_table["method"].eq(method),
                "case_uid",
            ].astype(str)
        )
        if candidate != reference:
            raise AssertionError(
                f"{method}: case UID set differs."
            )


def build_wide_time_matrix(
    time_table: pd.DataFrame,
    common_metadata: pd.DataFrame,
) -> pd.DataFrame:
    key_columns = [
        "case_uid",
        "t_index_zero_based",
        "time_column",
    ]

    matrix = common_metadata.copy()

    for value_column in (
        "clean_parcel_prediction",
        "injected_parcel_prediction",
        "clean_center_anomaly_rate",
        "injected_center_anomaly_rate",
        "clean_boundary_anomaly_rate",
        "injected_boundary_anomaly_rate",
    ):
        pivoted = time_table.pivot(
            index=key_columns,
            columns="method",
            values=value_column,
        ).reindex(columns=METHODS)

        pivoted.columns = [
            f"{value_column}__{method}"
            for method in pivoted.columns
        ]
        pivoted = pivoted.reset_index()

        matrix = matrix.merge(
            pivoted,
            on=key_columns,
            how="left",
            validate="one_to_one",
        )

    if len(matrix) != 4569:
        raise AssertionError(
            f"Wide time matrix rows={len(matrix)}, expected=4569."
        )
    return matrix


def normalize_metrics(
    baseline_metrics: pd.DataFrame,
    ba_metrics: pd.DataFrame,
) -> pd.DataFrame:
    required = {
        "method",
        "metric_group",
        "metric_name",
        "numerator",
        "denominator",
        "value",
        "is_primary",
        "interpretation",
    }
    require_columns(
        baseline_metrics,
        required,
        "four-baseline metrics",
    )
    require_columns(
        ba_metrics,
        required,
        "BA-PRPAD metrics",
    )

    metrics = pd.concat(
        [
            baseline_metrics[list(required)].copy(),
            ba_metrics[list(required)].copy(),
        ],
        ignore_index=True,
    )

    metrics["method"] = metrics["method"].astype(str)
    metrics["metric_group"] = metrics[
        "metric_group"
    ].astype(str)
    metrics["metric_name"] = metrics["metric_name"].astype(str)
    metrics["numerator"] = pd.to_numeric(
        metrics["numerator"],
        errors="coerce",
    )
    metrics["denominator"] = pd.to_numeric(
        metrics["denominator"],
        errors="coerce",
    )
    metrics["value"] = pd.to_numeric(
        metrics["value"],
        errors="coerce",
    )
    metrics["is_primary"] = metrics[
        "is_primary"
    ].astype(bool)
    metrics["interpretation"] = metrics[
        "interpretation"
    ].astype(str)

    if metrics[
        ["method", "metric_name"]
    ].duplicated().any():
        raise AssertionError(
            "Duplicate method/metric rows."
        )

    expected_names: set[str] | None = None
    for method in METHODS:
        method_rows = metrics[
            metrics["method"].eq(method)
        ]
        if len(method_rows) != 23:
            raise AssertionError(
                f"{method}: metric rows={len(method_rows)}, expected=23."
            )
        names = set(method_rows["metric_name"])
        if expected_names is None:
            expected_names = names
        elif names != expected_names:
            raise AssertionError(
                f"{method}: metric-name set differs."
            )

    return metrics.sort_values(
        ["metric_group", "metric_name", "method"]
    ).reset_index(drop=True)


def build_primary_comparison(
    metrics: pd.DataFrame,
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []

    for method in METHODS:
        method_metrics = metrics[
            metrics["method"].eq(method)
        ].set_index("metric_name")

        row: dict[str, Any] = {
            "method": method,
        }

        for metric_name in PRIMARY_METRICS:
            if metric_name not in method_metrics.index:
                raise KeyError(
                    f"{method}: missing primary comparison metric "
                    f"{metric_name}"
                )

            metric = method_metrics.loc[metric_name]
            row[f"{metric_name}__numerator"] = float(
                metric["numerator"]
            )
            row[f"{metric_name}__denominator"] = float(
                metric["denominator"]
            )
            row[f"{metric_name}__value"] = float(
                metric["value"]
            )

        rows.append(row)

    comparison = pd.DataFrame(rows)

    comparison["event_time_sensitivity_rank"] = (
        comparison[
            "event_time_detection_rate__value"
        ].rank(
            method="min",
            ascending=False,
        ).astype(np.int64)
    )
    comparison["event_any_sensitivity_rank"] = (
        comparison[
            "event_any_detection_rate__value"
        ].rank(
            method="min",
            ascending=False,
        ).astype(np.int64)
    )
    comparison["event_majority_sensitivity_rank"] = (
        comparison[
            "event_majority_detection_rate__value"
        ].rank(
            method="min",
            ascending=False,
        ).astype(np.int64)
    )
    comparison["boundary_incremental_rank"] = (
        comparison[
            "conditional_clean_negative_false_trigger_rate__value"
        ].rank(
            method="min",
            ascending=True,
        ).astype(np.int64)
    )
    comparison["clean_background_burden_rank"] = (
        comparison[
            "clean_control_time_alert_rate__value"
        ].rank(
            method="min",
            ascending=True,
        ).astype(np.int64)
    )

    sensitivity = comparison[
        "event_time_detection_rate__value"
    ].to_numpy(dtype=np.float64)
    background = comparison[
        "clean_control_time_alert_rate__value"
    ].to_numpy(dtype=np.float64)
    boundary = comparison[
        "conditional_clean_negative_false_trigger_rate__value"
    ].to_numpy(dtype=np.float64)

    pareto = np.ones(len(comparison), dtype=bool)

    for index in range(len(comparison)):
        for other in range(len(comparison)):
            if index == other:
                continue

            no_worse = (
                sensitivity[other] >= sensitivity[index]
                and background[other] <= background[index]
                and boundary[other] <= boundary[index]
            )
            strictly_better = (
                sensitivity[other] > sensitivity[index]
                or background[other] < background[index]
                or boundary[other] < boundary[index]
            )
            if no_worse and strictly_better:
                pareto[index] = False
                break

    comparison[
        "pareto_efficient_sensitivity_background_boundary"
    ] = pareto

    return comparison


def build_transition_summary(
    case_table: pd.DataFrame,
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []

    for method in METHODS:
        method_cases = case_table[
            case_table["method"].eq(method)
        ]

        for case_type in (
            "core_level_shift",
            "boundary_only",
        ):
            subset = method_cases[
                method_cases["pilot_case_type"].eq(case_type)
            ]
            if case_type == "core_level_shift":
                expected_cases = 48
                expected_times = 144
            else:
                expected_cases = 36
                expected_times = 108

            if len(subset) != expected_cases:
                raise AssertionError(
                    f"{method}/{case_type}: cases={len(subset)}, "
                    f"expected={expected_cases}"
                )

            zero_to_one = int(
                subset["paired_event_zero_to_one"].sum()
            )
            one_to_one = int(
                subset["paired_event_one_to_one"].sum()
            )
            zero_to_zero = int(
                subset["paired_event_zero_to_zero"].sum()
            )
            one_to_zero = int(
                subset["paired_event_one_to_zero"].sum()
            )

            total = (
                zero_to_one
                + one_to_one
                + zero_to_zero
                + one_to_zero
            )
            if total != expected_times:
                raise AssertionError(
                    f"{method}/{case_type}: transition total={total}, "
                    f"expected={expected_times}"
                )

            clean_negative = zero_to_one + zero_to_zero

            rows.append(
                {
                    "method": method,
                    "pilot_case_type": case_type,
                    "case_count": int(len(subset)),
                    "event_time_count": total,
                    "zero_to_one": zero_to_one,
                    "one_to_one": one_to_one,
                    "zero_to_zero": zero_to_zero,
                    "one_to_zero": one_to_zero,
                    "clean_negative_opportunities": clean_negative,
                    "incremental_zero_to_one_rate_all_times": safe_ratio(
                        zero_to_one,
                        total,
                    ),
                    "conditional_zero_to_one_rate": safe_ratio(
                        zero_to_one,
                        clean_negative,
                    ),
                }
            )

    return pd.DataFrame(rows)


def build_unit_summary(
    time_table: pd.DataFrame,
    case_table: pd.DataFrame,
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []

    for method in METHODS:
        method_times = time_table[
            time_table["method"].eq(method)
        ]
        method_cases = case_table[
            case_table["method"].eq(method)
        ]

        for experiment_id in sorted(
            method_cases["experiment_id"].unique()
        ):
            unit_times = method_times[
                method_times["experiment_id"].eq(experiment_id)
            ]
            unit_cases = method_cases[
                method_cases["experiment_id"].eq(experiment_id)
            ]

            core_cases = unit_cases[
                unit_cases["pilot_case_type"].eq("core_level_shift")
            ]
            boundary_cases = unit_cases[
                unit_cases["pilot_case_type"].eq("boundary_only")
            ]
            clean_cases = unit_cases[
                unit_cases["pilot_case_type"].eq("clean_control")
            ]

            core_times = unit_times[
                unit_times["pilot_case_type"].eq("core_level_shift")
                & unit_times["injection_time_gt"].astype(bool)
            ]
            boundary_times = unit_times[
                unit_times["pilot_case_type"].eq("boundary_only")
                & unit_times["injection_time_gt"].astype(bool)
            ]
            clean_times = unit_times[
                unit_times["pilot_case_type"].eq("clean_control")
            ]

            if (
                len(core_cases) != 8
                or len(boundary_cases) != 6
                or len(clean_cases) != 6
            ):
                raise AssertionError(
                    f"{method}/{experiment_id}: unit case composition differs."
                )

            boundary_z01 = int(
                boundary_cases["paired_event_zero_to_one"].sum()
            )
            boundary_clean_negative = int(
                (
                    boundary_cases["paired_event_zero_to_one"]
                    + boundary_cases["paired_event_zero_to_zero"]
                ).sum()
            )

            rows.append(
                {
                    "method": method,
                    "year": str(unit_cases["year"].iloc[0]),
                    "region": str(unit_cases["region"].iloc[0]),
                    "experiment_id": str(experiment_id),
                    "core_case_count": int(len(core_cases)),
                    "core_event_time_detected": int(
                        core_times[
                            "injected_parcel_prediction"
                        ].astype(bool).sum()
                    ),
                    "core_event_time_total": int(len(core_times)),
                    "core_event_time_detection_rate": safe_ratio(
                        int(
                            core_times[
                                "injected_parcel_prediction"
                            ].astype(bool).sum()
                        ),
                        len(core_times),
                    ),
                    "core_event_any_detected": int(
                        core_cases["event_detected_any"].sum()
                    ),
                    "core_event_majority_detected": int(
                        core_cases["event_detected_majority"].sum()
                    ),
                    "core_event_complete_detected": int(
                        core_cases["event_detected_all"].sum()
                    ),
                    "core_event_time_newly_activated": int(
                        core_cases["paired_event_zero_to_one"].sum()
                    ),
                    "boundary_case_count": int(len(boundary_cases)),
                    "boundary_event_time_incremental_triggered": (
                        boundary_z01
                    ),
                    "boundary_event_time_total": int(len(boundary_times)),
                    "boundary_clean_negative_opportunities": (
                        boundary_clean_negative
                    ),
                    "boundary_conditional_trigger_rate": safe_ratio(
                        boundary_z01,
                        boundary_clean_negative,
                    ),
                    "boundary_preexisting_clean_alerts": int(
                        boundary_times[
                            "clean_parcel_prediction"
                        ].astype(bool).sum()
                    ),
                    "clean_control_case_count": int(len(clean_cases)),
                    "clean_control_cases_with_any_alert": int(
                        clean_cases[
                            "injected_parcel_positive_count"
                        ].gt(0).sum()
                    ),
                    "clean_control_alert_times": int(
                        clean_times[
                            "injected_parcel_prediction"
                        ].astype(bool).sum()
                    ),
                    "clean_control_time_total": int(len(clean_times)),
                    "clean_control_time_alert_rate": safe_ratio(
                        int(
                            clean_times[
                                "injected_parcel_prediction"
                            ].astype(bool).sum()
                        ),
                        len(clean_times),
                    ),
                }
            )

    result = pd.DataFrame(rows)

    if len(result) != 30:
        raise AssertionError(
            f"Five-method unit rows={len(result)}, expected=30."
        )
    if result[
        ["method", "experiment_id"]
    ].duplicated().any():
        raise AssertionError(
            "Duplicate method/unit rows."
        )

    return result


def build_pairwise_event_tests(
    case_table: pd.DataFrame,
) -> pd.DataFrame:
    core = case_table[
        case_table["pilot_case_type"].eq("core_level_shift")
    ].copy()

    rows: list[dict[str, Any]] = []

    for endpoint in EVENT_ENDPOINTS:
        wide = core.pivot(
            index="case_uid",
            columns="method",
            values=endpoint,
        ).reindex(columns=METHODS)

        if len(wide) != 48:
            raise AssertionError(
                f"{endpoint}: paired core cases={len(wide)}, expected=48."
            )
        if wide.isna().any().any():
            raise AssertionError(
                f"{endpoint}: missing paired method predictions."
            )

        for method_a, method_b in itertools.combinations(
            METHODS,
            2,
        ):
            a = wide[method_a].astype(bool).to_numpy()
            b = wide[method_b].astype(bool).to_numpy()

            both_positive = int(np.sum(a & b))
            a_only = int(np.sum(a & ~b))
            b_only = int(np.sum(~a & b))
            both_negative = int(np.sum(~a & ~b))
            discordant = a_only + b_only

            p_value = (
                float(
                    binomtest(
                        min(a_only, b_only),
                        discordant,
                        p=0.5,
                        alternative="two-sided",
                    ).pvalue
                )
                if discordant
                else 1.0
            )

            rows.append(
                {
                    "endpoint": endpoint,
                    "method_a": method_a,
                    "method_b": method_b,
                    "case_count": 48,
                    "method_a_positive": int(a.sum()),
                    "method_b_positive": int(b.sum()),
                    "both_positive": both_positive,
                    "method_a_only": a_only,
                    "method_b_only": b_only,
                    "both_negative": both_negative,
                    "discordant_pairs": discordant,
                    "absolute_rate_difference_a_minus_b": (
                        float(a.mean() - b.mean())
                    ),
                    "mcnemar_exact_p_raw": p_value,
                    "interpretation_scope": (
                        "Exploratory paired exact McNemar test on 48 "
                        "stratified core events."
                    ),
                }
            )

    result = pd.DataFrame(rows)

    adjusted_parts: list[pd.DataFrame] = []
    for endpoint, group in result.groupby(
        "endpoint",
        sort=False,
    ):
        group = group.copy()
        group["mcnemar_exact_p_holm"] = holm_adjust(
            group["mcnemar_exact_p_raw"].tolist()
        )
        group["holm_reject_0p05"] = (
            group["mcnemar_exact_p_holm"] < 0.05
        )
        adjusted_parts.append(group)

    return pd.concat(
        adjusted_parts,
        ignore_index=True,
    )


def main() -> None:
    print("=" * 120)
    print("UNIFIED FIVE-METHOD COMPARISON — CLIP-SAFE PILOT V2")
    print("=" * 120)
    print(f"Project root  : {PROJECT_ROOT}")
    print(f"Baseline dir  : {BASELINE_DIR}")
    print(f"BA-PRPAD dir  : {BA_DIR}")
    print(f"Output dir    : {OUTPUT_DIR}")
    print(f"Force         : {FORCE}")
    print("=" * 120)

    input_paths = (
        BASELINE_TIME_PATH,
        BASELINE_CASE_PATH,
        BASELINE_METRICS_PATH,
        BASELINE_INTERPRET_AUDIT_PATH,
        BASELINE_INDEPENDENT_AUDIT_PATH,
        BA_TIME_PATH,
        BA_CASE_PATH,
        BA_METRICS_PATH,
        BA_RUN_AUDIT_PATH,
        BA_INTERPRET_AUDIT_PATH,
    )
    for path in input_paths:
        require_path(path)

    baseline_interpret_audit = json.loads(
        BASELINE_INTERPRET_AUDIT_PATH.read_text(encoding="utf-8")
    )
    baseline_independent_audit = json.loads(
        BASELINE_INDEPENDENT_AUDIT_PATH.read_text(encoding="utf-8")
    )
    ba_run_audit = json.loads(
        BA_RUN_AUDIT_PATH.read_text(encoding="utf-8")
    )
    ba_interpret_audit = json.loads(
        BA_INTERPRET_AUDIT_PATH.read_text(encoding="utf-8")
    )

    audits = {
        "baseline_interpretation": baseline_interpret_audit,
        "baseline_independent": baseline_independent_audit,
        "ba_run": ba_run_audit,
        "ba_interpretation": ba_interpret_audit,
    }
    for name, audit in audits.items():
        if audit.get("status") != "passed":
            raise AssertionError(
                f"Required audit did not pass: {name}"
            )

    if bool(
        baseline_independent_audit.get(
            "reference_fitted_from_injected",
            True,
        )
    ):
        raise AssertionError(
            "Baseline independent audit indicates injected fitting leakage."
        )

    output_paths = (
        LONG_TIME_NPY,
        LONG_TIME_CSV,
        WIDE_TIME_NPY,
        WIDE_TIME_CSV,
        CASE_NPY,
        CASE_CSV,
        METRICS_NPY,
        METRICS_CSV,
        PRIMARY_NPY,
        PRIMARY_CSV,
        UNIT_NPY,
        UNIT_CSV,
        TRANSITION_NPY,
        TRANSITION_CSV,
        PAIRWISE_NPY,
        PAIRWISE_CSV,
        AUDIT_JSON,
    )
    existing = [
        path for path in output_paths
        if path.exists()
    ]
    if existing and not FORCE:
        raise FileExistsError(
            "14e outputs already exist. Move or remove only these files "
            "before rerunning:\n"
            + "\n".join(str(path) for path in existing)
        )
    if FORCE:
        for path in existing:
            path.unlink()

    baseline_time = normalize_time_table(
        read_table(BASELINE_TIME_PATH),
        set(METHODS[:4]),
        "four-baseline time table",
    )
    ba_time = normalize_time_table(
        read_table(BA_TIME_PATH),
        {"BA-PRPAD"},
        "BA-PRPAD time table",
    )
    time_table = pd.concat(
        [baseline_time, ba_time],
        ignore_index=True,
    ).sort_values(
        [
            "method",
            "year",
            "region",
            "pilot_case_type",
            "case_uid",
            "t_index_zero_based",
        ]
    ).reset_index(drop=True)

    if len(time_table) != 22845:
        raise AssertionError(
            f"Five-method time rows={len(time_table)}, expected=22845."
        )

    common_metadata = validate_common_time_keys(
        time_table
    )

    baseline_case = normalize_case_table(
        read_table(BASELINE_CASE_PATH),
        set(METHODS[:4]),
        "four-baseline case table",
    )
    ba_case = normalize_case_table(
        read_table(BA_CASE_PATH),
        {"BA-PRPAD"},
        "BA-PRPAD case table",
    )
    case_table = pd.concat(
        [baseline_case, ba_case],
        ignore_index=True,
    ).sort_values(
        [
            "method",
            "year",
            "region",
            "pilot_case_type",
            "case_uid",
        ]
    ).reset_index(drop=True)

    if len(case_table) != 600:
        raise AssertionError(
            f"Five-method case rows={len(case_table)}, expected=600."
        )
    validate_common_case_keys(case_table)

    transition_total = case_table[
        [
            "paired_event_zero_to_one",
            "paired_event_one_to_one",
            "paired_event_zero_to_zero",
            "paired_event_one_to_zero",
        ]
    ].sum(axis=1)
    if not np.array_equal(
        transition_total.to_numpy(dtype=np.int64),
        case_table["event_time_count"].to_numpy(dtype=np.int64),
    ):
        raise AssertionError(
            "Five-method case transition closure failed."
        )

    metrics = normalize_metrics(
        read_table(BASELINE_METRICS_PATH),
        read_table(BA_METRICS_PATH),
    )
    if len(metrics) != 115:
        raise AssertionError(
            f"Five-method metric rows={len(metrics)}, expected=115."
        )

    wide_time = build_wide_time_matrix(
        time_table,
        common_metadata,
    )
    primary = build_primary_comparison(metrics)
    transition_summary = build_transition_summary(case_table)
    unit_summary = build_unit_summary(
        time_table,
        case_table,
    )
    pairwise_tests = build_pairwise_event_tests(
        case_table
    )

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    save_dataframe_npy(time_table, LONG_TIME_NPY)
    time_table.to_csv(
        LONG_TIME_CSV,
        index=False,
        encoding="utf-8-sig",
    )

    save_dataframe_npy(wide_time, WIDE_TIME_NPY)
    wide_time.to_csv(
        WIDE_TIME_CSV,
        index=False,
        encoding="utf-8-sig",
    )

    save_dataframe_npy(case_table, CASE_NPY)
    case_table.to_csv(
        CASE_CSV,
        index=False,
        encoding="utf-8-sig",
    )

    save_dataframe_npy(metrics, METRICS_NPY)
    metrics.to_csv(
        METRICS_CSV,
        index=False,
        encoding="utf-8-sig",
    )

    save_dataframe_npy(primary, PRIMARY_NPY)
    primary.to_csv(
        PRIMARY_CSV,
        index=False,
        encoding="utf-8-sig",
    )

    save_dataframe_npy(unit_summary, UNIT_NPY)
    unit_summary.to_csv(
        UNIT_CSV,
        index=False,
        encoding="utf-8-sig",
    )

    save_dataframe_npy(
        transition_summary,
        TRANSITION_NPY,
    )
    transition_summary.to_csv(
        TRANSITION_CSV,
        index=False,
        encoding="utf-8-sig",
    )

    save_dataframe_npy(
        pairwise_tests,
        PAIRWISE_NPY,
    )
    pairwise_tests.to_csv(
        PAIRWISE_CSV,
        index=False,
        encoding="utf-8-sig",
    )

    audit_payload = {
        "status": "passed",
        "created_at": datetime.now().isoformat(
            timespec="seconds"
        ),
        "project_root": str(PROJECT_ROOT),
        "baseline_directory": str(BASELINE_DIR),
        "ba_prpad_directory": str(BA_DIR),
        "output_directory": str(OUTPUT_DIR),
        "methods": list(METHODS),
        "input_audits": {
            name: {
                "status": audit.get("status"),
            }
            for name, audit in audits.items()
        },
        "input_hashes": {
            str(path): sha256_file(path)
            for path in input_paths
        },
        "five_method_time_rows": int(len(time_table)),
        "time_rows_per_method": 4569,
        "wide_time_rows": int(len(wide_time)),
        "five_method_case_rows": int(len(case_table)),
        "cases_per_method": 120,
        "metric_rows": int(len(metrics)),
        "metrics_per_method": 23,
        "unit_rows": int(len(unit_summary)),
        "transition_rows": int(len(transition_summary)),
        "pairwise_test_rows": int(len(pairwise_tests)),
        "common_case_keys_verified": True,
        "common_time_keys_verified": True,
        "ground_truth_verified_equal": True,
        "transition_closure_verified": True,
        "reference_fitted_from_injected": False,
        "statistical_scope": (
            "Paired exact McNemar tests are exploratory and use 48 "
            "stratified core events. Holm correction is applied separately "
            "within each event endpoint."
        ),
        "important_interpretation": (
            "Boundary specificity uses clean 0 -> injected 1 transitions. "
            "Clean 1 -> injected 1 alerts are pre-existing background alerts. "
            "Clean-control alert rates are background burden, not confirmed FPR."
        ),
        "output_hashes": {
            "long_time": sha256_file(LONG_TIME_NPY),
            "wide_time": sha256_file(WIDE_TIME_NPY),
            "case_diagnostics": sha256_file(CASE_NPY),
            "metrics": sha256_file(METRICS_NPY),
            "primary_comparison": sha256_file(PRIMARY_NPY),
            "unit_summary": sha256_file(UNIT_NPY),
            "transition_summary": sha256_file(TRANSITION_NPY),
            "pairwise_tests": sha256_file(PAIRWISE_NPY),
        },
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
    print("FIVE-METHOD COMPARISON PASSED")
    print("=" * 120)
    print(f"Methods             : {list(METHODS)}")
    print("Cases per method    : 120")
    print("Time rows per method: 4,569")
    print(f"Total case rows     : {len(case_table):,}")
    print(f"Total time rows     : {len(time_table):,}")
    print(f"Metric rows         : {len(metrics):,}")
    print(f"Unit rows           : {len(unit_summary):,}")
    print(f"Pairwise test rows  : {len(pairwise_tests):,}")

    display_columns = [
        "method",
        "event_time_detection_rate__value",
        "event_any_detection_rate__value",
        "event_majority_detection_rate__value",
        "conditional_clean_negative_false_trigger_rate__value",
        "clean_control_time_alert_rate__value",
        "event_time_sensitivity_rank",
        "clean_background_burden_rank",
        "pareto_efficient_sensitivity_background_boundary",
    ]

    print("\nPRIMARY FIVE-METHOD COMPARISON")
    print(
        primary[display_columns]
        .to_string(index=False)
    )

    print(f"\nPrimary comparison NPY: {PRIMARY_NPY}")
    print(f"Time matrix NPY       : {WIDE_TIME_NPY}")
    print(f"Pairwise tests NPY    : {PAIRWISE_NPY}")
    print(f"Audit JSON            : {AUDIT_JSON}")


if __name__ == "__main__":
    main()
