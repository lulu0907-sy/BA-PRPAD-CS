# -*- coding: utf-8 -*-
"""Stage 16e: build and audit the final five-method full-benchmark comparison.

Methods
-------
MeanSTD, MedianMAD, ParcelMeanSTD, IForestTime and BA-PRPAD.

This script does not rerun any detector. It combines only passed outputs from:

- Stage 16b: BA-PRPAD full-benchmark run;
- Stage 16c: four frozen formal baselines;
- Stage 16d: independent four-baseline audit;
- Stage 15f: independent audit of the generated benchmark.

It independently verifies:

1. all required audits passed;
2. five methods contain the same 576 case keys;
3. five methods contain the same 21,333 case-time keys and ground truth;
4. method-specific evaluability flags are respected;
5. no positive injection or parcel ground truth falls on an invalid method-time;
6. event transition counts close exactly;
7. every method has 192 core, 192 boundary-only and 192 clean-control cases;
8. all six year-region units contain 32 cases of each type for every method;
9. all final comparison tables have exact expected row counts.

Interpretation
--------------
Core sensitivity is evaluated on 192 injected core events and 576 event-times.

Boundary robustness is evaluated with paired clean-to-injected transitions.
Only clean 0 -> injected 1 transitions are attributable to the boundary-only
perturbation. Clean 1 -> injected 1 alerts are pre-existing background alerts.

Clean-control alert rates are unmodified background alert burden, not a
confirmed false-positive rate because naturally occurring anomalies are not
exhaustively labeled.

Method-specific invalid time rows are retained in the long and wide tables but
are excluded from time-rate denominators. Every positive event and parcel
ground-truth time must remain evaluable for all five methods.

Paired exact McNemar tests are exploratory. The 192 core events form a
deterministic stratified holdout benchmark rather than a random population
sample.

Outputs
-------
output_npy_v1/16_full_benchmark_results_v1/full_benchmark_five_methods/
    five_method_comparison/
        five_method_full_time_predictions.npy/.csv
        five_method_full_time_prediction_matrix.npy/.csv
        five_method_full_case_diagnostics.npy/.csv
        five_method_full_interpretable_metrics.npy/.csv
        five_method_full_primary_comparison.npy/.csv
        five_method_full_unit_summary.npy/.csv
        five_method_full_transition_summary.npy/.csv
        five_method_full_pairwise_event_tests.npy/.csv
        five_method_full_validity_summary.npy/.csv
        five_method_full_comparison_audit.json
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

BASELINE_METHODS = (
    "MeanSTD",
    "MedianMAD",
    "ParcelMeanSTD",
    "IForestTime",
)

CASE_TYPES = (
    "core_level_shift",
    "boundary_only",
    "clean_control",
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

EXPECTED_CASES_PER_METHOD = 576
EXPECTED_TIME_ROWS_PER_METHOD = 21333
EXPECTED_TOTAL_CASE_ROWS = 2880
EXPECTED_TOTAL_TIME_ROWS = 106665
EXPECTED_WIDE_TIME_ROWS = 21333
EXPECTED_METRIC_ROWS_PER_METHOD = 23
EXPECTED_TOTAL_METRIC_ROWS = 115
EXPECTED_UNIT_ROWS = 30
EXPECTED_TRANSITION_ROWS = 10
EXPECTED_PAIRWISE_ROWS = 30
EXPECTED_CORE_CASES_PER_METHOD = 192
EXPECTED_BOUNDARY_CASES_PER_METHOD = 192
EXPECTED_CLEAN_CASES_PER_METHOD = 192
EXPECTED_EVENT_TIMES_PER_TYPE_PER_METHOD = 576
EXPECTED_INJECTION_POSITIVE_TIMES_PER_METHOD = 1152
EXPECTED_PARCEL_POSITIVE_TIMES_PER_METHOD = 576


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
        "Could not locate project root. Store this script in the project "
        "root or its semisynthetic subdirectory."
    )


PROJECT_ROOT = resolve_project_root()

RESULT_ROOT = (
    PROJECT_ROOT
    / "output_npy_v1"
    / "16_full_benchmark_results_v1"
    / "full_benchmark_five_methods"
)

BENCHMARK_DIR = (
    PROJECT_ROOT
    / "output_npy_v1"
    / "12_semisynthetic_benchmark_v1"
)

PREFLIGHT_PATH = (
    RESULT_ROOT
    / "preflight"
    / "full_five_method_preflight_manifest.json"
)

BENCHMARK_AUDIT_PATH = (
    BENCHMARK_DIR
    / "independent_audit_full_v1"
    / "full_benchmark_independent_audit.json"
)

BA_DIR = (
    RESULT_ROOT
    / "ba_prpad_k2p0_tau0p4_bw1p5"
)

BA_TIME_PATH = (
    BA_DIR
    / "ba_prpad_full_time_predictions.npy"
)
BA_CASE_PATH = (
    BA_DIR
    / "ba_prpad_full_case_summary.npy"
)
BA_RUN_AUDIT_PATH = (
    BA_DIR
    / "ba_prpad_full_run_audit.json"
)

BASELINE_DIR = (
    RESULT_ROOT
    / "four_baselines"
)

BASELINE_TIME_PATH = (
    BASELINE_DIR
    / "four_baseline_full_time_predictions.npy"
)
BASELINE_CASE_PATH = (
    BASELINE_DIR
    / "four_baseline_full_case_summary.npy"
)
BASELINE_RUN_AUDIT_PATH = (
    BASELINE_DIR
    / "four_baseline_full_run_audit.json"
)
BASELINE_INDEPENDENT_AUDIT_PATH = (
    BASELINE_DIR
    / "independent_audit"
    / "four_baseline_full_independent_audit.json"
)

OUTPUT_DIR = (
    RESULT_ROOT
    / "five_method_comparison"
)

LONG_TIME_NPY = (
    OUTPUT_DIR
    / "five_method_full_time_predictions.npy"
)
LONG_TIME_CSV = (
    OUTPUT_DIR
    / "five_method_full_time_predictions.csv"
)

WIDE_TIME_NPY = (
    OUTPUT_DIR
    / "five_method_full_time_prediction_matrix.npy"
)
WIDE_TIME_CSV = (
    OUTPUT_DIR
    / "five_method_full_time_prediction_matrix.csv"
)

CASE_NPY = (
    OUTPUT_DIR
    / "five_method_full_case_diagnostics.npy"
)
CASE_CSV = (
    OUTPUT_DIR
    / "five_method_full_case_diagnostics.csv"
)

METRICS_NPY = (
    OUTPUT_DIR
    / "five_method_full_interpretable_metrics.npy"
)
METRICS_CSV = (
    OUTPUT_DIR
    / "five_method_full_interpretable_metrics.csv"
)

PRIMARY_NPY = (
    OUTPUT_DIR
    / "five_method_full_primary_comparison.npy"
)
PRIMARY_CSV = (
    OUTPUT_DIR
    / "five_method_full_primary_comparison.csv"
)

UNIT_NPY = (
    OUTPUT_DIR
    / "five_method_full_unit_summary.npy"
)
UNIT_CSV = (
    OUTPUT_DIR
    / "five_method_full_unit_summary.csv"
)

TRANSITION_NPY = (
    OUTPUT_DIR
    / "five_method_full_transition_summary.npy"
)
TRANSITION_CSV = (
    OUTPUT_DIR
    / "five_method_full_transition_summary.csv"
)

PAIRWISE_NPY = (
    OUTPUT_DIR
    / "five_method_full_pairwise_event_tests.npy"
)
PAIRWISE_CSV = (
    OUTPUT_DIR
    / "five_method_full_pairwise_event_tests.csv"
)

VALIDITY_NPY = (
    OUTPUT_DIR
    / "five_method_full_validity_summary.npy"
)
VALIDITY_CSV = (
    OUTPUT_DIR
    / "five_method_full_validity_summary.csv"
)

AUDIT_JSON = (
    OUTPUT_DIR
    / "five_method_full_comparison_audit.json"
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


def event_status(
    detected: int,
    duration: int,
) -> str:
    if duration <= 0:
        return "not_applicable"

    if detected == duration:
        return "complete"

    if detected >= int(
        np.ceil(
            duration / 2.0
        )
    ):
        return "majority_partial"

    if detected > 0:
        return "minor_partial"

    return "missed"


def holm_adjust(
    p_values: list[float],
) -> list[float]:
    values = np.asarray(
        p_values,
        dtype=np.float64,
    )

    order = np.argsort(
        values
    )

    adjusted = np.empty_like(
        values
    )

    running = 0.0
    total = len(values)

    for rank, index in enumerate(
        order
    ):
        candidate = min(
            1.0,
            (total - rank)
            * values[index],
        )

        running = max(
            running,
            candidate,
        )

        adjusted[index] = running

    return adjusted.tolist()


def normalize_year(
    series: pd.Series,
) -> pd.Series:
    return (
        series.astype(str)
        .str.replace(
            r"\.0$",
            "",
            regex=True,
        )
    )


def normalize_time_table(
    frame: pd.DataFrame,
    *,
    expected_methods: set[str],
    label: str,
    source_type: str,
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

    require_columns(
        frame,
        required,
        label,
    )

    methods = set(
        frame[
            "method"
        ].astype(str).unique()
    )

    if methods != expected_methods:
        raise AssertionError(
            f"{label}: methods={sorted(methods)}, "
            f"expected={sorted(expected_methods)}"
        )

    output = frame.copy()

    output["method"] = (
        output[
            "method"
        ].astype(str)
    )
    output["year"] = normalize_year(
        output[
            "year"
        ]
    )
    output["region"] = (
        output[
            "region"
        ].astype(str)
    )
    output["experiment_id"] = (
        output[
            "experiment_id"
        ].astype(str)
    )
    output["file"] = (
        output[
            "file"
        ].astype(str)
    )
    output["parcel_id"] = pd.to_numeric(
        output[
            "parcel_id"
        ],
        errors="raise",
    ).astype(np.int64)
    output["crop_label"] = pd.to_numeric(
        output[
            "crop_label"
        ],
        errors="raise",
    ).astype(np.int64)
    output["parcel_uid"] = (
        output[
            "parcel_uid"
        ].astype(str)
    )
    output["case_uid"] = (
        output[
            "case_uid"
        ].astype(str)
    )
    output["pilot_case_type"] = (
        output[
            "pilot_case_type"
        ].astype(str)
    )
    output["case_type"] = (
        output[
            "case_type"
        ].astype(str)
        if "case_type" in output.columns
        else output[
            "pilot_case_type"
        ].astype(str)
    )
    output["t_index_zero_based"] = (
        pd.to_numeric(
            output[
                "t_index_zero_based"
            ],
            errors="raise",
        ).astype(np.int64)
    )
    output["time_column"] = (
        output[
            "time_column"
        ].astype(str)
    )

    for column in (
        "injection_time_gt",
        "parcel_time_gt",
        "clean_parcel_prediction",
        "injected_parcel_prediction",
    ):
        output[column] = (
            output[
                column
            ].astype(bool)
        )

    for column in (
        "clean_center_anomaly_rate",
        "injected_center_anomaly_rate",
        "clean_boundary_anomaly_rate",
        "injected_boundary_anomaly_rate",
    ):
        output[column] = pd.to_numeric(
            output[
                column
            ],
            errors="coerce",
        )

    if source_type == "ba_prpad":
        require_columns(
            output,
            {
                "reference_time_valid",
            },
            label,
        )

        output[
            "clean_prediction_valid"
        ] = (
            output[
                "reference_time_valid"
            ].astype(bool)
        )

        output[
            "injected_prediction_valid"
        ] = (
            output[
                "reference_time_valid"
            ].astype(bool)
        )

        output[
            "evaluation_time_valid"
        ] = (
            output[
                "reference_time_valid"
            ].astype(bool)
        )

        output[
            "validity_source"
        ] = "reference_time_valid"

    elif source_type == "baselines":
        require_columns(
            output,
            {
                "clean_parcel_prediction_valid",
                "injected_parcel_prediction_valid",
            },
            label,
        )

        output[
            "clean_prediction_valid"
        ] = (
            output[
                "clean_parcel_prediction_valid"
            ].astype(bool)
        )

        output[
            "injected_prediction_valid"
        ] = (
            output[
                "injected_parcel_prediction_valid"
            ].astype(bool)
        )

        if not np.array_equal(
            output[
                "clean_prediction_valid"
            ].to_numpy(),
            output[
                "injected_prediction_valid"
            ].to_numpy(),
        ):
            mismatch = int(
                (
                    output[
                        "clean_prediction_valid"
                    ]
                    != output[
                        "injected_prediction_valid"
                    ]
                ).sum()
            )

            raise AssertionError(
                f"{label}: clean/injected validity differs "
                f"for {mismatch} rows."
            )

        output[
            "evaluation_time_valid"
        ] = (
            output[
                "clean_prediction_valid"
            ]
            & output[
                "injected_prediction_valid"
            ]
        )

        output[
            "validity_source"
        ] = (
            "clean_and_injected_prediction_valid"
        )

    else:
        raise ValueError(
            f"Unknown source type: {source_type}"
        )

    invalid_positive_parcel = int(
        (
            output[
                "parcel_time_gt"
            ]
            & ~output[
                "evaluation_time_valid"
            ]
        ).sum()
    )

    invalid_positive_injection = int(
        (
            output[
                "injection_time_gt"
            ]
            & ~output[
                "evaluation_time_valid"
            ]
        ).sum()
    )

    if invalid_positive_parcel:
        raise AssertionError(
            f"{label}: parcel-positive GT at invalid "
            f"rows={invalid_positive_parcel}"
        )

    if invalid_positive_injection:
        raise AssertionError(
            f"{label}: injection-positive GT at invalid "
            f"rows={invalid_positive_injection}"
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
        "case_type",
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
        "clean_prediction_valid",
        "injected_prediction_valid",
        "evaluation_time_valid",
        "validity_source",
    ]

    return output[
        columns
    ].copy()


def normalize_case_table(
    frame: pd.DataFrame,
    *,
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

    require_columns(
        frame,
        required,
        label,
    )

    methods = set(
        frame[
            "method"
        ].astype(str).unique()
    )

    if methods != expected_methods:
        raise AssertionError(
            f"{label}: methods={sorted(methods)}, "
            f"expected={sorted(expected_methods)}"
        )

    output = frame.copy()

    output["method"] = (
        output[
            "method"
        ].astype(str)
    )
    output["year"] = normalize_year(
        output[
            "year"
        ]
    )
    output["region"] = (
        output[
            "region"
        ].astype(str)
    )
    output["experiment_id"] = (
        output[
            "experiment_id"
        ].astype(str)
    )
    output["file"] = (
        output[
            "file"
        ].astype(str)
    )
    output["parcel_uid"] = (
        output[
            "parcel_uid"
        ].astype(str)
    )
    output["case_uid"] = (
        output[
            "case_uid"
        ].astype(str)
    )
    output["pilot_case_type"] = (
        output[
            "pilot_case_type"
        ].astype(str)
    )
    output["case_type"] = (
        output[
            "case_type"
        ].astype(str)
        if "case_type" in output.columns
        else output[
            "pilot_case_type"
        ].astype(str)
    )

    integer_columns = (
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
    )

    for column in integer_columns:
        output[column] = pd.to_numeric(
            output[
                column
            ],
            errors="raise",
        ).astype(np.int64)

    output[
        "event_detected_any"
    ] = (
        output[
            "injected_event_positive_count"
        ] > 0
    )

    output[
        "event_detected_majority"
    ] = (
        output[
            "event_time_count"
        ] > 0
    ) & (
        output[
            "injected_event_positive_count"
        ]
        >= np.ceil(
            output[
                "event_time_count"
            ] / 2.0
        )
    )

    output[
        "event_detected_all"
    ] = (
        output[
            "event_time_count"
        ] > 0
    ) & (
        output[
            "injected_event_positive_count"
        ]
        == output[
            "event_time_count"
        ]
    )

    output[
        "event_new_activation_any"
    ] = (
        output[
            "paired_event_zero_to_one"
        ] > 0
    )

    output[
        "event_new_activation_majority"
    ] = (
        output[
            "event_time_count"
        ] > 0
    ) & (
        output[
            "paired_event_zero_to_one"
        ]
        >= np.ceil(
            output[
                "event_time_count"
            ] / 2.0
        )
    )

    output[
        "event_new_activation_all"
    ] = (
        output[
            "event_time_count"
        ] > 0
    ) & (
        output[
            "paired_event_zero_to_one"
        ]
        == output[
            "event_time_count"
        ]
    )

    output[
        "event_status"
    ] = [
        event_status(
            int(detected),
            int(duration),
        )
        for detected, duration in zip(
            output[
                "injected_event_positive_count"
            ],
            output[
                "event_time_count"
            ],
        )
    ]

    output[
        "new_activation_status"
    ] = [
        event_status(
            int(detected),
            int(duration),
        )
        for detected, duration in zip(
            output[
                "paired_event_zero_to_one"
            ],
            output[
                "event_time_count"
            ],
        )
    ]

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
        "case_type",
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
        "event_detected_any",
        "event_detected_majority",
        "event_detected_all",
        "event_new_activation_any",
        "event_new_activation_majority",
        "event_new_activation_all",
        "event_status",
        "new_activation_status",
    ]

    return output[
        columns
    ].copy()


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
        "case_type",
        "injection_time_gt",
        "parcel_time_gt",
    ]

    if time_table[
        [
            "method",
            *key_columns,
        ]
    ].duplicated().any():
        raise AssertionError(
            "Duplicate method/case/time rows."
        )

    reference_method = (
        METHODS[0]
    )

    reference = (
        time_table[
            time_table[
                "method"
            ].eq(
                reference_method
            )
        ][
            key_columns
            + metadata_columns
        ]
        .sort_values(
            key_columns
        )
        .reset_index(
            drop=True
        )
    )

    if len(reference) != (
        EXPECTED_TIME_ROWS_PER_METHOD
    ):
        raise AssertionError(
            f"{reference_method}: time rows="
            f"{len(reference)}, expected="
            f"{EXPECTED_TIME_ROWS_PER_METHOD}"
        )

    for method in METHODS[
        1:
    ]:
        candidate = (
            time_table[
                time_table[
                    "method"
                ].eq(
                    method
                )
            ][
                key_columns
                + metadata_columns
            ]
            .sort_values(
                key_columns
            )
            .reset_index(
                drop=True
            )
        )

        if len(candidate) != (
            EXPECTED_TIME_ROWS_PER_METHOD
        ):
            raise AssertionError(
                f"{method}: time rows="
                f"{len(candidate)}, expected="
                f"{EXPECTED_TIME_ROWS_PER_METHOD}"
            )

        if not reference[
            key_columns
        ].equals(
            candidate[
                key_columns
            ]
        ):
            raise AssertionError(
                f"{method}: time-key set/order "
                f"differs from {reference_method}."
            )

        for column in (
            metadata_columns
        ):
            left = reference[
                column
            ]
            right = candidate[
                column
            ]

            if column in {
                "injection_time_gt",
                "parcel_time_gt",
            }:
                equal = np.array_equal(
                    left.astype(
                        bool
                    ).to_numpy(),
                    right.astype(
                        bool
                    ).to_numpy(),
                )
            else:
                equal = (
                    left.astype(str)
                    .equals(
                        right.astype(str)
                    )
                )

            if not equal:
                raise AssertionError(
                    f"{method}: metadata/GT "
                    f"differs: {column}"
                )

    return reference


def validate_common_case_keys(
    case_table: pd.DataFrame,
) -> None:
    if case_table[
        [
            "method",
            "case_uid",
        ]
    ].duplicated().any():
        raise AssertionError(
            "Duplicate method/case rows."
        )

    reference = set(
        case_table.loc[
            case_table[
                "method"
            ].eq(
                METHODS[0]
            ),
            "case_uid",
        ].astype(str)
    )

    if len(reference) != (
        EXPECTED_CASES_PER_METHOD
    ):
        raise AssertionError(
            "Reference method does not contain "
            "576 unique cases."
        )

    for method in METHODS[
        1:
    ]:
        candidate = set(
            case_table.loc[
                case_table[
                    "method"
                ].eq(
                    method
                ),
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

    value_columns = (
        "clean_parcel_prediction",
        "injected_parcel_prediction",
        "clean_center_anomaly_rate",
        "injected_center_anomaly_rate",
        "clean_boundary_anomaly_rate",
        "injected_boundary_anomaly_rate",
        "clean_prediction_valid",
        "injected_prediction_valid",
        "evaluation_time_valid",
    )

    for value_column in (
        value_columns
    ):
        pivoted = (
            time_table.pivot(
                index=key_columns,
                columns="method",
                values=value_column,
            )
            .reindex(
                columns=METHODS
            )
        )

        pivoted.columns = [
            f"{value_column}__{method}"
            for method in (
                pivoted.columns
            )
        ]

        pivoted = (
            pivoted.reset_index()
        )

        matrix = matrix.merge(
            pivoted,
            on=key_columns,
            how="left",
            validate="one_to_one",
        )

    if len(matrix) != (
        EXPECTED_WIDE_TIME_ROWS
    ):
        raise AssertionError(
            f"Wide matrix rows={len(matrix)}, "
            f"expected={EXPECTED_WIDE_TIME_ROWS}"
        )

    return matrix


def add_metric(
    rows: list[dict[str, Any]],
    *,
    method: str,
    metric_group: str,
    metric_name: str,
    numerator: int | float,
    denominator: int | float,
    interpretation: str,
    is_primary: bool,
) -> None:
    rows.append(
        {
            "method": method,
            "metric_group": metric_group,
            "metric_name": metric_name,
            "numerator": numerator,
            "denominator": denominator,
            "value": safe_ratio(
                numerator,
                denominator,
            ),
            "is_primary": bool(
                is_primary
            ),
            "interpretation": (
                interpretation
            ),
        }
    )


def assert_transition_accounting(
    *,
    label: str,
    total: int,
    clean_positive: int,
    injected_positive: int,
    zero_to_one: int,
    one_to_one: int,
    zero_to_zero: int,
    one_to_zero: int,
) -> None:
    transition_total = (
        zero_to_one
        + one_to_one
        + zero_to_zero
        + one_to_zero
    )

    if transition_total != total:
        raise AssertionError(
            f"{label}: transition total "
            f"{transition_total} != {total}"
        )

    if clean_positive != (
        one_to_one
        + one_to_zero
    ):
        raise AssertionError(
            f"{label}: clean positives do not "
            "equal 1->1 + 1->0."
        )

    if injected_positive != (
        zero_to_one
        + one_to_one
    ):
        raise AssertionError(
            f"{label}: injected positives do not "
            "equal 0->1 + 1->1."
        )

    if total - clean_positive != (
        zero_to_one
        + zero_to_zero
    ):
        raise AssertionError(
            f"{label}: clean negatives do not "
            "equal 0->1 + 0->0."
        )

    if total - injected_positive != (
        zero_to_zero
        + one_to_zero
    ):
        raise AssertionError(
            f"{label}: injected negatives do not "
            "equal 0->0 + 1->0."
        )


def build_method_metrics(
    *,
    method: str,
    times: pd.DataFrame,
    cases: pd.DataFrame,
) -> pd.DataFrame:
    core_times = times[
        times[
            "pilot_case_type"
        ].eq(
            "core_level_shift"
        )
        & times[
            "injection_time_gt"
        ].astype(bool)
    ].copy()

    boundary_times = times[
        times[
            "pilot_case_type"
        ].eq(
            "boundary_only"
        )
        & times[
            "injection_time_gt"
        ].astype(bool)
    ].copy()

    clean_control_times = times[
        times[
            "pilot_case_type"
        ].eq(
            "clean_control"
        )
        & times[
            "evaluation_time_valid"
        ].astype(bool)
    ].copy()

    core_non_event_times = times[
        times[
            "pilot_case_type"
        ].eq(
            "core_level_shift"
        )
        & ~times[
            "injection_time_gt"
        ].astype(bool)
        & times[
            "evaluation_time_valid"
        ].astype(bool)
    ].copy()

    all_clean_copy = times[
        times[
            "clean_prediction_valid"
        ].astype(bool)
    ].copy()

    if len(core_times) != (
        EXPECTED_EVENT_TIMES_PER_TYPE_PER_METHOD
    ):
        raise AssertionError(
            f"{method}: core event rows="
            f"{len(core_times)}, expected="
            f"{EXPECTED_EVENT_TIMES_PER_TYPE_PER_METHOD}"
        )

    if len(boundary_times) != (
        EXPECTED_EVENT_TIMES_PER_TYPE_PER_METHOD
    ):
        raise AssertionError(
            f"{method}: boundary event rows="
            f"{len(boundary_times)}, expected="
            f"{EXPECTED_EVENT_TIMES_PER_TYPE_PER_METHOD}"
        )

    if not core_times[
        "evaluation_time_valid"
    ].astype(bool).all():
        raise AssertionError(
            f"{method}: invalid core event time."
        )

    if not boundary_times[
        "evaluation_time_valid"
    ].astype(bool).all():
        raise AssertionError(
            f"{method}: invalid boundary event time."
        )

    core_cases = cases[
        cases[
            "pilot_case_type"
        ].eq(
            "core_level_shift"
        )
    ].copy()

    boundary_cases = cases[
        cases[
            "pilot_case_type"
        ].eq(
            "boundary_only"
        )
    ].copy()

    clean_cases = cases[
        cases[
            "pilot_case_type"
        ].eq(
            "clean_control"
        )
    ].copy()

    expected_counts = (
        (
            "core",
            len(core_cases),
            EXPECTED_CORE_CASES_PER_METHOD,
        ),
        (
            "boundary",
            len(boundary_cases),
            EXPECTED_BOUNDARY_CASES_PER_METHOD,
        ),
        (
            "clean",
            len(clean_cases),
            EXPECTED_CLEAN_CASES_PER_METHOD,
        ),
    )

    for label, observed, expected in (
        expected_counts
    ):
        if observed != expected:
            raise AssertionError(
                f"{method}: {label} cases="
                f"{observed}, expected={expected}"
            )

    core_detected_times = int(
        core_times[
            "injected_parcel_prediction"
        ].astype(bool).sum()
    )

    core_clean_detected_times = int(
        core_times[
            "clean_parcel_prediction"
        ].astype(bool).sum()
    )

    boundary_detected_times = int(
        boundary_times[
            "injected_parcel_prediction"
        ].astype(bool).sum()
    )

    boundary_clean_detected_times = int(
        boundary_times[
            "clean_parcel_prediction"
        ].astype(bool).sum()
    )

    core_any = int(
        core_cases[
            "injected_event_positive_count"
        ].gt(0).sum()
    )

    core_majority = int(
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

    core_all = int(
        (
            core_cases[
                "injected_event_positive_count"
            ]
            == core_cases[
                "event_time_count"
            ]
        ).sum()
    )

    clean_case_alerts = (
        clean_control_times.groupby(
            "case_uid"
        )[
            "injected_parcel_prediction"
        ].any()
    )

    if len(
        clean_case_alerts
    ) != EXPECTED_CLEAN_CASES_PER_METHOD:
        raise AssertionError(
            f"{method}: clean-control cases represented "
            f"in valid times={len(clean_case_alerts)}"
        )

    clean_cases_with_any_alert = int(
        clean_case_alerts.sum()
    )

    clean_control_alert_times = int(
        clean_control_times[
            "injected_parcel_prediction"
        ].astype(bool).sum()
    )

    all_clean_copy_alert_times = int(
        all_clean_copy[
            "clean_parcel_prediction"
        ].astype(bool).sum()
    )

    core_non_event_alert_times = int(
        core_non_event_times[
            "clean_parcel_prediction"
        ].astype(bool).sum()
    )

    core_transition = {
        "zero_to_one": int(
            core_cases[
                "paired_event_zero_to_one"
            ].sum()
        ),
        "one_to_one": int(
            core_cases[
                "paired_event_one_to_one"
            ].sum()
        ),
        "zero_to_zero": int(
            core_cases[
                "paired_event_zero_to_zero"
            ].sum()
        ),
        "one_to_zero": int(
            core_cases[
                "paired_event_one_to_zero"
            ].sum()
        ),
    }

    boundary_transition = {
        "zero_to_one": int(
            boundary_cases[
                "paired_event_zero_to_one"
            ].sum()
        ),
        "one_to_one": int(
            boundary_cases[
                "paired_event_one_to_one"
            ].sum()
        ),
        "zero_to_zero": int(
            boundary_cases[
                "paired_event_zero_to_zero"
            ].sum()
        ),
        "one_to_zero": int(
            boundary_cases[
                "paired_event_one_to_zero"
            ].sum()
        ),
    }

    assert_transition_accounting(
        label=(
            f"{method} core event windows"
        ),
        total=len(core_times),
        clean_positive=(
            core_clean_detected_times
        ),
        injected_positive=(
            core_detected_times
        ),
        **core_transition,
    )

    assert_transition_accounting(
        label=(
            f"{method} boundary event windows"
        ),
        total=len(boundary_times),
        clean_positive=(
            boundary_clean_detected_times
        ),
        injected_positive=(
            boundary_detected_times
        ),
        **boundary_transition,
    )

    core_clean_negative_times = (
        core_transition[
            "zero_to_one"
        ]
        + core_transition[
            "zero_to_zero"
        ]
    )

    boundary_clean_negative_times = (
        boundary_transition[
            "zero_to_one"
        ]
        + boundary_transition[
            "zero_to_zero"
        ]
    )

    core_incremental_any = int(
        core_cases[
            "paired_event_zero_to_one"
        ].gt(0).sum()
    )

    core_incremental_majority = int(
        (
            core_cases[
                "paired_event_zero_to_one"
            ]
            >= np.ceil(
                core_cases[
                    "event_time_count"
                ] / 2.0
            )
        ).sum()
    )

    core_incremental_all = int(
        (
            core_cases[
                "paired_event_zero_to_one"
            ]
            == core_cases[
                "event_time_count"
            ]
        ).sum()
    )

    boundary_incremental_any = int(
        boundary_cases[
            "paired_event_zero_to_one"
        ].gt(0).sum()
    )

    boundary_incremental_majority = int(
        (
            boundary_cases[
                "paired_event_zero_to_one"
            ]
            >= np.ceil(
                boundary_cases[
                    "event_time_count"
                ] / 2.0
            )
        ).sum()
    )

    boundary_incremental_all = int(
        (
            boundary_cases[
                "paired_event_zero_to_one"
            ]
            == boundary_cases[
                "event_time_count"
            ]
        ).sum()
    )

    rows: list[dict[str, Any]] = []

    add_metric(
        rows,
        method=method,
        metric_group=(
            "core_post_injection_detection"
        ),
        metric_name=(
            "event_time_detection_rate"
        ),
        numerator=(
            core_detected_times
        ),
        denominator=len(
            core_times
        ),
        interpretation=(
            "Post-injection parcel-positive rate over "
            "576 core event-times. Includes newly activated "
            "0->1 and persistent 1->1 alerts."
        ),
        is_primary=True,
    )

    add_metric(
        rows,
        method=method,
        metric_group=(
            "core_post_injection_detection"
        ),
        metric_name=(
            "event_any_detection_rate"
        ),
        numerator=core_any,
        denominator=len(
            core_cases
        ),
        interpretation=(
            "Core events with at least one "
            "post-injection parcel alert."
        ),
        is_primary=True,
    )

    add_metric(
        rows,
        method=method,
        metric_group=(
            "core_post_injection_detection"
        ),
        metric_name=(
            "event_majority_detection_rate"
        ),
        numerator=core_majority,
        denominator=len(
            core_cases
        ),
        interpretation=(
            "Core events with at least two of three "
            "post-injection event-times detected."
        ),
        is_primary=True,
    )

    add_metric(
        rows,
        method=method,
        metric_group=(
            "core_post_injection_detection"
        ),
        metric_name=(
            "event_complete_detection_rate"
        ),
        numerator=core_all,
        denominator=len(
            core_cases
        ),
        interpretation=(
            "Core events with all three "
            "post-injection event-times detected."
        ),
        is_primary=False,
    )

    add_metric(
        rows,
        method=method,
        metric_group=(
            "core_paired_injection_effect"
        ),
        metric_name=(
            "new_activation_rate_all_event_times"
        ),
        numerator=(
            core_transition[
                "zero_to_one"
            ]
        ),
        denominator=len(
            core_times
        ),
        interpretation=(
            "Clean 0 -> injected 1 transitions "
            "over all core event-times."
        ),
        is_primary=True,
    )

    add_metric(
        rows,
        method=method,
        metric_group=(
            "core_paired_injection_effect"
        ),
        metric_name=(
            "new_activation_rate_clean_negative_times"
        ),
        numerator=(
            core_transition[
                "zero_to_one"
            ]
        ),
        denominator=(
            core_clean_negative_times
        ),
        interpretation=(
            "Clean 0 -> injected 1 transitions "
            "conditional on clean-negative core event-times."
        ),
        is_primary=True,
    )

    add_metric(
        rows,
        method=method,
        metric_group=(
            "core_paired_injection_effect"
        ),
        metric_name=(
            "event_any_new_activation_rate"
        ),
        numerator=(
            core_incremental_any
        ),
        denominator=len(
            core_cases
        ),
        interpretation=(
            "Core events containing at least one "
            "clean 0 -> injected 1 transition."
        ),
        is_primary=True,
    )

    add_metric(
        rows,
        method=method,
        metric_group=(
            "core_paired_injection_effect"
        ),
        metric_name=(
            "event_majority_new_activation_rate"
        ),
        numerator=(
            core_incremental_majority
        ),
        denominator=len(
            core_cases
        ),
        interpretation=(
            "Core events containing at least two "
            "clean 0 -> injected 1 transitions."
        ),
        is_primary=False,
    )

    add_metric(
        rows,
        method=method,
        metric_group=(
            "core_paired_injection_effect"
        ),
        metric_name=(
            "event_complete_new_activation_rate"
        ),
        numerator=(
            core_incremental_all
        ),
        denominator=len(
            core_cases
        ),
        interpretation=(
            "Core events with all three event-times "
            "changing from clean negative to injected positive."
        ),
        is_primary=False,
    )

    add_metric(
        rows,
        method=method,
        metric_group=(
            "core_paired_injection_effect"
        ),
        metric_name=(
            "preexisting_clean_event_alert_rate"
        ),
        numerator=(
            core_clean_detected_times
        ),
        denominator=len(
            core_times
        ),
        interpretation=(
            "Core event-times already parcel-positive "
            "in the unmodified copy."
        ),
        is_primary=False,
    )

    add_metric(
        rows,
        method=method,
        metric_group=(
            "boundary_negative_control"
        ),
        metric_name=(
            "incremental_event_time_false_trigger_rate"
        ),
        numerator=(
            boundary_transition[
                "zero_to_one"
            ]
        ),
        denominator=len(
            boundary_times
        ),
        interpretation=(
            "Boundary-only event-times changing from "
            "clean parcel-negative to injected parcel-positive."
        ),
        is_primary=True,
    )

    add_metric(
        rows,
        method=method,
        metric_group=(
            "boundary_negative_control"
        ),
        metric_name=(
            "conditional_clean_negative_false_trigger_rate"
        ),
        numerator=(
            boundary_transition[
                "zero_to_one"
            ]
        ),
        denominator=(
            boundary_clean_negative_times
        ),
        interpretation=(
            "Boundary-induced 0->1 transitions "
            "conditional on clean-negative event-times."
        ),
        is_primary=True,
    )

    add_metric(
        rows,
        method=method,
        metric_group=(
            "boundary_negative_control"
        ),
        metric_name=(
            "event_any_incremental_false_trigger_rate"
        ),
        numerator=(
            boundary_incremental_any
        ),
        denominator=len(
            boundary_cases
        ),
        interpretation=(
            "Boundary-only cases with at least one "
            "clean 0 -> injected 1 transition."
        ),
        is_primary=True,
    )

    add_metric(
        rows,
        method=method,
        metric_group=(
            "boundary_negative_control"
        ),
        metric_name=(
            "event_majority_incremental_false_trigger_rate"
        ),
        numerator=(
            boundary_incremental_majority
        ),
        denominator=len(
            boundary_cases
        ),
        interpretation=(
            "Boundary-only cases with at least two "
            "clean 0 -> injected 1 transitions."
        ),
        is_primary=False,
    )

    add_metric(
        rows,
        method=method,
        metric_group=(
            "boundary_negative_control"
        ),
        metric_name=(
            "event_complete_incremental_false_trigger_rate"
        ),
        numerator=(
            boundary_incremental_all
        ),
        denominator=len(
            boundary_cases
        ),
        interpretation=(
            "Boundary-only cases with three "
            "clean 0 -> injected 1 transitions."
        ),
        is_primary=False,
    )

    add_metric(
        rows,
        method=method,
        metric_group=(
            "boundary_negative_control"
        ),
        metric_name=(
            "raw_post_injection_event_time_alert_rate"
        ),
        numerator=(
            boundary_detected_times
        ),
        denominator=len(
            boundary_times
        ),
        interpretation=(
            "All post-injection parcel alerts in "
            "boundary-only windows, including persistent 1->1 alerts."
        ),
        is_primary=False,
    )

    add_metric(
        rows,
        method=method,
        metric_group=(
            "boundary_negative_control"
        ),
        metric_name=(
            "preexisting_clean_event_time_alert_rate"
        ),
        numerator=(
            boundary_clean_detected_times
        ),
        denominator=len(
            boundary_times
        ),
        interpretation=(
            "Boundary event-times already parcel-positive "
            "before injection."
        ),
        is_primary=False,
    )

    add_metric(
        rows,
        method=method,
        metric_group=(
            "boundary_negative_control"
        ),
        metric_name=(
            "persistent_one_to_one_rate"
        ),
        numerator=(
            boundary_transition[
                "one_to_one"
            ]
        ),
        denominator=len(
            boundary_times
        ),
        interpretation=(
            "Pre-existing clean alerts that remained "
            "positive after boundary-only injection."
        ),
        is_primary=False,
    )

    add_metric(
        rows,
        method=method,
        metric_group=(
            "boundary_negative_control"
        ),
        metric_name=(
            "one_to_zero_rate"
        ),
        numerator=(
            boundary_transition[
                "one_to_zero"
            ]
        ),
        denominator=len(
            boundary_times
        ),
        interpretation=(
            "Pre-existing clean alerts that became "
            "negative after boundary-only injection."
        ),
        is_primary=False,
    )

    add_metric(
        rows,
        method=method,
        metric_group=(
            "unmodified_background_burden"
        ),
        metric_name=(
            "clean_control_case_any_alert_rate"
        ),
        numerator=(
            clean_cases_with_any_alert
        ),
        denominator=len(
            clean_cases
        ),
        interpretation=(
            "Unmodified real parcels with at least one "
            "alert at an evaluable time. This is background "
            "burden, not a confirmed false-positive rate."
        ),
        is_primary=False,
    )

    add_metric(
        rows,
        method=method,
        metric_group=(
            "unmodified_background_burden"
        ),
        metric_name=(
            "clean_control_time_alert_rate"
        ),
        numerator=(
            clean_control_alert_times
        ),
        denominator=len(
            clean_control_times
        ),
        interpretation=(
            "Alert-time burden over evaluable times in "
            "unmodified clean controls."
        ),
        is_primary=False,
    )

    add_metric(
        rows,
        method=method,
        metric_group=(
            "unmodified_background_burden"
        ),
        metric_name=(
            "all_clean_copy_time_alert_rate"
        ),
        numerator=(
            all_clean_copy_alert_times
        ),
        denominator=len(
            all_clean_copy
        ),
        interpretation=(
            "Alert-time burden across all evaluable "
            "clean-copy method-times."
        ),
        is_primary=False,
    )

    add_metric(
        rows,
        method=method,
        metric_group=(
            "unmodified_background_burden"
        ),
        metric_name=(
            "core_case_non_event_clean_alert_rate"
        ),
        numerator=(
            core_non_event_alert_times
        ),
        denominator=len(
            core_non_event_times
        ),
        interpretation=(
            "Background alert burden at evaluable non-event "
            "times in core-case clean copies."
        ),
        is_primary=False,
    )

    result = pd.DataFrame(
        rows
    )

    if len(result) != (
        EXPECTED_METRIC_ROWS_PER_METHOD
    ):
        raise AssertionError(
            f"{method}: metrics={len(result)}, "
            f"expected={EXPECTED_METRIC_ROWS_PER_METHOD}"
        )

    return result


def build_all_metrics(
    time_table: pd.DataFrame,
    case_table: pd.DataFrame,
) -> pd.DataFrame:
    frames: list[
        pd.DataFrame
    ] = []

    expected_names: set[str] | None = None

    for method in METHODS:
        method_times = time_table[
            time_table[
                "method"
            ].eq(
                method
            )
        ].copy()

        method_cases = case_table[
            case_table[
                "method"
            ].eq(
                method
            )
        ].copy()

        metrics = build_method_metrics(
            method=method,
            times=method_times,
            cases=method_cases,
        )

        names = set(
            metrics[
                "metric_name"
            ]
        )

        if expected_names is None:
            expected_names = names
        elif names != expected_names:
            raise AssertionError(
                f"{method}: metric-name set differs."
            )

        frames.append(
            metrics
        )

    result = pd.concat(
        frames,
        ignore_index=True,
    ).sort_values(
        [
            "metric_group",
            "metric_name",
            "method",
        ]
    ).reset_index(
        drop=True
    )

    if len(result) != (
        EXPECTED_TOTAL_METRIC_ROWS
    ):
        raise AssertionError(
            f"Five-method metric rows={len(result)}, "
            f"expected={EXPECTED_TOTAL_METRIC_ROWS}"
        )

    if result[
        [
            "method",
            "metric_name",
        ]
    ].duplicated().any():
        raise AssertionError(
            "Duplicate method/metric rows."
        )

    return result


def build_primary_comparison(
    metrics: pd.DataFrame,
    validity: pd.DataFrame,
) -> pd.DataFrame:
    rows: list[
        dict[str, Any]
    ] = []

    validity_lookup = (
        validity.set_index(
            "method",
            verify_integrity=True,
        )
    )

    for method in METHODS:
        method_metrics = (
            metrics[
                metrics[
                    "method"
                ].eq(
                    method
                )
            ]
            .set_index(
                "metric_name"
            )
        )

        row: dict[str, Any] = {
            "method": method,
        }

        for metric_name in (
            PRIMARY_METRICS
        ):
            if metric_name not in (
                method_metrics.index
            ):
                raise KeyError(
                    f"{method}: missing metric "
                    f"{metric_name}"
                )

            metric = (
                method_metrics.loc[
                    metric_name
                ]
            )

            row[
                f"{metric_name}__numerator"
            ] = float(
                metric[
                    "numerator"
                ]
            )

            row[
                f"{metric_name}__denominator"
            ] = float(
                metric[
                    "denominator"
                ]
            )

            row[
                f"{metric_name}__value"
            ] = float(
                metric[
                    "value"
                ]
            )

        validity_row = (
            validity_lookup.loc[
                method
            ]
        )

        row[
            "evaluable_time_rows"
        ] = int(
            validity_row[
                "evaluable_time_rows"
            ]
        )

        row[
            "invalid_time_rows"
        ] = int(
            validity_row[
                "invalid_time_rows"
            ]
        )

        row[
            "cases_with_invalid_times"
        ] = int(
            validity_row[
                "cases_with_invalid_times"
            ]
        )

        rows.append(
            row
        )

    comparison = pd.DataFrame(
        rows
    )

    comparison[
        "event_time_sensitivity_rank"
    ] = (
        comparison[
            "event_time_detection_rate__value"
        ].rank(
            method="min",
            ascending=False,
        ).astype(np.int64)
    )

    comparison[
        "event_any_sensitivity_rank"
    ] = (
        comparison[
            "event_any_detection_rate__value"
        ].rank(
            method="min",
            ascending=False,
        ).astype(np.int64)
    )

    comparison[
        "event_majority_sensitivity_rank"
    ] = (
        comparison[
            "event_majority_detection_rate__value"
        ].rank(
            method="min",
            ascending=False,
        ).astype(np.int64)
    )

    comparison[
        "boundary_incremental_rank"
    ] = (
        comparison[
            "conditional_clean_negative_false_trigger_rate__value"
        ].rank(
            method="min",
            ascending=True,
        ).astype(np.int64)
    )

    comparison[
        "clean_background_burden_rank"
    ] = (
        comparison[
            "clean_control_time_alert_rate__value"
        ].rank(
            method="min",
            ascending=True,
        ).astype(np.int64)
    )

    sensitivity = comparison[
        "event_time_detection_rate__value"
    ].to_numpy(
        dtype=np.float64
    )

    background = comparison[
        "clean_control_time_alert_rate__value"
    ].to_numpy(
        dtype=np.float64
    )

    boundary = comparison[
        "conditional_clean_negative_false_trigger_rate__value"
    ].to_numpy(
        dtype=np.float64
    )

    pareto = np.ones(
        len(comparison),
        dtype=bool,
    )

    for index in range(
        len(comparison)
    ):
        for other in range(
            len(comparison)
        ):
            if index == other:
                continue

            no_worse = (
                sensitivity[other]
                >= sensitivity[index]
                and background[other]
                <= background[index]
                and boundary[other]
                <= boundary[index]
            )

            strictly_better = (
                sensitivity[other]
                > sensitivity[index]
                or background[other]
                < background[index]
                or boundary[other]
                < boundary[index]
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
    rows: list[
        dict[str, Any]
    ] = []

    for method in METHODS:
        method_cases = case_table[
            case_table[
                "method"
            ].eq(
                method
            )
        ]

        for case_type in (
            "core_level_shift",
            "boundary_only",
        ):
            subset = method_cases[
                method_cases[
                    "pilot_case_type"
                ].eq(
                    case_type
                )
            ]

            expected_cases = 192
            expected_times = 576

            if len(subset) != (
                expected_cases
            ):
                raise AssertionError(
                    f"{method}/{case_type}: cases="
                    f"{len(subset)}, expected="
                    f"{expected_cases}"
                )

            zero_to_one = int(
                subset[
                    "paired_event_zero_to_one"
                ].sum()
            )
            one_to_one = int(
                subset[
                    "paired_event_one_to_one"
                ].sum()
            )
            zero_to_zero = int(
                subset[
                    "paired_event_zero_to_zero"
                ].sum()
            )
            one_to_zero = int(
                subset[
                    "paired_event_one_to_zero"
                ].sum()
            )

            total = (
                zero_to_one
                + one_to_one
                + zero_to_zero
                + one_to_zero
            )

            if total != (
                expected_times
            ):
                raise AssertionError(
                    f"{method}/{case_type}: "
                    f"transition total={total}, "
                    f"expected={expected_times}"
                )

            clean_negative = (
                zero_to_one
                + zero_to_zero
            )

            rows.append(
                {
                    "method": method,
                    "case_type": (
                        case_type
                    ),
                    "case_count": int(
                        len(subset)
                    ),
                    "event_time_count": (
                        total
                    ),
                    "zero_to_one": (
                        zero_to_one
                    ),
                    "one_to_one": (
                        one_to_one
                    ),
                    "zero_to_zero": (
                        zero_to_zero
                    ),
                    "one_to_zero": (
                        one_to_zero
                    ),
                    "clean_negative_opportunities": (
                        clean_negative
                    ),
                    "incremental_zero_to_one_rate_all_times": (
                        safe_ratio(
                            zero_to_one,
                            total,
                        )
                    ),
                    "conditional_zero_to_one_rate": (
                        safe_ratio(
                            zero_to_one,
                            clean_negative,
                        )
                    ),
                }
            )

    result = pd.DataFrame(
        rows
    )

    if len(result) != (
        EXPECTED_TRANSITION_ROWS
    ):
        raise AssertionError(
            f"Transition rows={len(result)}, "
            f"expected={EXPECTED_TRANSITION_ROWS}"
        )

    return result


def build_unit_summary(
    time_table: pd.DataFrame,
    case_table: pd.DataFrame,
) -> pd.DataFrame:
    rows: list[
        dict[str, Any]
    ] = []

    for method in METHODS:
        method_times = time_table[
            time_table[
                "method"
            ].eq(
                method
            )
        ]

        method_cases = case_table[
            case_table[
                "method"
            ].eq(
                method
            )
        ]

        for experiment_id in sorted(
            method_cases[
                "experiment_id"
            ].unique()
        ):
            unit_times = method_times[
                method_times[
                    "experiment_id"
                ].eq(
                    experiment_id
                )
            ]

            unit_cases = method_cases[
                method_cases[
                    "experiment_id"
                ].eq(
                    experiment_id
                )
            ]

            core_cases = unit_cases[
                unit_cases[
                    "pilot_case_type"
                ].eq(
                    "core_level_shift"
                )
            ]

            boundary_cases = unit_cases[
                unit_cases[
                    "pilot_case_type"
                ].eq(
                    "boundary_only"
                )
            ]

            clean_cases = unit_cases[
                unit_cases[
                    "pilot_case_type"
                ].eq(
                    "clean_control"
                )
            ]

            core_times = unit_times[
                unit_times[
                    "pilot_case_type"
                ].eq(
                    "core_level_shift"
                )
                & unit_times[
                    "injection_time_gt"
                ].astype(bool)
            ]

            boundary_times = unit_times[
                unit_times[
                    "pilot_case_type"
                ].eq(
                    "boundary_only"
                )
                & unit_times[
                    "injection_time_gt"
                ].astype(bool)
            ]

            clean_times = unit_times[
                unit_times[
                    "pilot_case_type"
                ].eq(
                    "clean_control"
                )
                & unit_times[
                    "evaluation_time_valid"
                ].astype(bool)
            ]

            if (
                len(core_cases) != 32
                or len(boundary_cases) != 32
                or len(clean_cases) != 32
            ):
                raise AssertionError(
                    f"{method}/{experiment_id}: "
                    "unit composition differs."
                )

            if len(core_times) != 96:
                raise AssertionError(
                    f"{method}/{experiment_id}: "
                    f"core event times={len(core_times)}"
                )

            if len(boundary_times) != 96:
                raise AssertionError(
                    f"{method}/{experiment_id}: "
                    f"boundary event times="
                    f"{len(boundary_times)}"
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

            rows.append(
                {
                    "method": method,
                    "year": str(
                        unit_cases[
                            "year"
                        ].iloc[0]
                    ),
                    "region": str(
                        unit_cases[
                            "region"
                        ].iloc[0]
                    ),
                    "experiment_id": str(
                        experiment_id
                    ),
                    "core_case_count": int(
                        len(core_cases)
                    ),
                    "core_event_time_detected": int(
                        core_times[
                            "injected_parcel_prediction"
                        ].astype(bool).sum()
                    ),
                    "core_event_time_total": int(
                        len(core_times)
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
                            "event_detected_any"
                        ].sum()
                    ),
                    "core_event_majority_detected": int(
                        core_cases[
                            "event_detected_majority"
                        ].sum()
                    ),
                    "core_event_complete_detected": int(
                        core_cases[
                            "event_detected_all"
                        ].sum()
                    ),
                    "core_event_time_newly_activated": int(
                        core_cases[
                            "paired_event_zero_to_one"
                        ].sum()
                    ),
                    "boundary_case_count": int(
                        len(boundary_cases)
                    ),
                    "boundary_event_time_incremental_triggered": (
                        boundary_z01
                    ),
                    "boundary_event_time_total": int(
                        len(boundary_times)
                    ),
                    "boundary_clean_negative_opportunities": (
                        boundary_clean_negative
                    ),
                    "boundary_conditional_trigger_rate": (
                        safe_ratio(
                            boundary_z01,
                            boundary_clean_negative,
                        )
                    ),
                    "boundary_preexisting_clean_alerts": int(
                        boundary_times[
                            "clean_parcel_prediction"
                        ].astype(bool).sum()
                    ),
                    "clean_control_case_count": int(
                        len(clean_cases)
                    ),
                    "clean_control_evaluable_time_count": int(
                        len(clean_times)
                    ),
                    "clean_control_invalid_time_count": int(
                        (
                            unit_times[
                                "pilot_case_type"
                            ].eq(
                                "clean_control"
                            )
                            & ~unit_times[
                                "evaluation_time_valid"
                            ].astype(bool)
                        ).sum()
                    ),
                    "clean_control_cases_with_any_alert": int(
                        clean_times.groupby(
                            "case_uid"
                        )[
                            "injected_parcel_prediction"
                        ].any().sum()
                    ),
                    "clean_control_alert_times": int(
                        clean_times[
                            "injected_parcel_prediction"
                        ].astype(bool).sum()
                    ),
                    "clean_control_time_alert_rate": (
                        safe_ratio(
                            int(
                                clean_times[
                                    "injected_parcel_prediction"
                                ].astype(bool).sum()
                            ),
                            len(clean_times),
                        )
                    ),
                    "all_evaluable_time_count": int(
                        unit_times[
                            "evaluation_time_valid"
                        ].sum()
                    ),
                    "all_invalid_time_count": int(
                        (
                            ~unit_times[
                                "evaluation_time_valid"
                            ].astype(bool)
                        ).sum()
                    ),
                }
            )

    result = pd.DataFrame(
        rows
    )

    if len(result) != (
        EXPECTED_UNIT_ROWS
    ):
        raise AssertionError(
            f"Unit rows={len(result)}, "
            f"expected={EXPECTED_UNIT_ROWS}"
        )

    if result[
        [
            "method",
            "experiment_id",
        ]
    ].duplicated().any():
        raise AssertionError(
            "Duplicate method/unit rows."
        )

    return result


def build_pairwise_event_tests(
    case_table: pd.DataFrame,
) -> pd.DataFrame:
    core = case_table[
        case_table[
            "pilot_case_type"
        ].eq(
            "core_level_shift"
        )
    ].copy()

    rows: list[
        dict[str, Any]
    ] = []

    for endpoint in (
        EVENT_ENDPOINTS
    ):
        wide = (
            core.pivot(
                index="case_uid",
                columns="method",
                values=endpoint,
            )
            .reindex(
                columns=METHODS
            )
        )

        if len(wide) != (
            EXPECTED_CORE_CASES_PER_METHOD
        ):
            raise AssertionError(
                f"{endpoint}: paired core cases="
                f"{len(wide)}, expected="
                f"{EXPECTED_CORE_CASES_PER_METHOD}"
            )

        if wide.isna().any().any():
            raise AssertionError(
                f"{endpoint}: missing paired method "
                "predictions."
            )

        for (
            method_a,
            method_b,
        ) in itertools.combinations(
            METHODS,
            2,
        ):
            a = wide[
                method_a
            ].astype(bool).to_numpy()

            b = wide[
                method_b
            ].astype(bool).to_numpy()

            both_positive = int(
                np.sum(
                    a & b
                )
            )

            a_only = int(
                np.sum(
                    a & ~b
                )
            )

            b_only = int(
                np.sum(
                    ~a & b
                )
            )

            both_negative = int(
                np.sum(
                    ~a & ~b
                )
            )

            discordant = (
                a_only
                + b_only
            )

            p_value = (
                float(
                    binomtest(
                        min(
                            a_only,
                            b_only,
                        ),
                        discordant,
                        p=0.5,
                        alternative=(
                            "two-sided"
                        ),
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
                    "case_count": (
                        EXPECTED_CORE_CASES_PER_METHOD
                    ),
                    "method_a_positive": int(
                        a.sum()
                    ),
                    "method_b_positive": int(
                        b.sum()
                    ),
                    "both_positive": (
                        both_positive
                    ),
                    "method_a_only": (
                        a_only
                    ),
                    "method_b_only": (
                        b_only
                    ),
                    "both_negative": (
                        both_negative
                    ),
                    "discordant_pairs": (
                        discordant
                    ),
                    "absolute_rate_difference_a_minus_b": float(
                        a.mean()
                        - b.mean()
                    ),
                    "mcnemar_exact_p_raw": (
                        p_value
                    ),
                    "interpretation_scope": (
                        "Exploratory paired exact "
                        "McNemar test on 192 deterministic "
                        "stratified core holdout events."
                    ),
                }
            )

    result = pd.DataFrame(
        rows
    )

    adjusted_parts: list[
        pd.DataFrame
    ] = []

    for endpoint, group in (
        result.groupby(
            "endpoint",
            sort=False,
        )
    ):
        group = group.copy()

        group[
            "mcnemar_exact_p_holm"
        ] = holm_adjust(
            group[
                "mcnemar_exact_p_raw"
            ].tolist()
        )

        group[
            "holm_reject_0p05"
        ] = (
            group[
                "mcnemar_exact_p_holm"
            ] < 0.05
        )

        adjusted_parts.append(
            group
        )

    output = pd.concat(
        adjusted_parts,
        ignore_index=True,
    )

    if len(output) != (
        EXPECTED_PAIRWISE_ROWS
    ):
        raise AssertionError(
            f"Pairwise rows={len(output)}, "
            f"expected={EXPECTED_PAIRWISE_ROWS}"
        )

    return output


def build_validity_summary(
    time_table: pd.DataFrame,
) -> pd.DataFrame:
    rows: list[
        dict[str, Any]
    ] = []

    for method in METHODS:
        method_times = time_table[
            time_table[
                "method"
            ].eq(
                method
            )
        ].copy()

        evaluation_valid = (
            method_times[
                "evaluation_time_valid"
            ].astype(bool)
        )

        clean_valid = (
            method_times[
                "clean_prediction_valid"
            ].astype(bool)
        )

        injected_valid = (
            method_times[
                "injected_prediction_valid"
            ].astype(bool)
        )

        core_event_mask = (
            method_times[
                "pilot_case_type"
            ].eq(
                "core_level_shift"
            )
            & method_times[
                "injection_time_gt"
            ].astype(bool)
        )

        boundary_event_mask = (
            method_times[
                "pilot_case_type"
            ].eq(
                "boundary_only"
            )
            & method_times[
                "injection_time_gt"
            ].astype(bool)
        )

        invalid_parcel_gt = int(
            (
                method_times[
                    "parcel_time_gt"
                ].astype(bool)
                & ~evaluation_valid
            ).sum()
        )

        invalid_injection_gt = int(
            (
                method_times[
                    "injection_time_gt"
                ].astype(bool)
                & ~evaluation_valid
            ).sum()
        )

        if (
            invalid_parcel_gt
            or invalid_injection_gt
        ):
            raise AssertionError(
                f"{method}: positive GT at invalid "
                "method-times."
            )

        rows.append(
            {
                "method": method,
                "total_time_rows": int(
                    len(method_times)
                ),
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
                "evaluable_time_rows": int(
                    evaluation_valid.sum()
                ),
                "invalid_time_rows": int(
                    (
                        ~evaluation_valid
                    ).sum()
                ),
                "cases_with_invalid_times": int(
                    method_times.assign(
                        invalid=(
                            ~evaluation_valid
                        )
                    ).groupby(
                        "case_uid"
                    )[
                        "invalid"
                    ].any().sum()
                ),
                "core_event_time_rows": int(
                    core_event_mask.sum()
                ),
                "invalid_core_event_time_rows": int(
                    (
                        core_event_mask
                        & ~evaluation_valid
                    ).sum()
                ),
                "boundary_event_time_rows": int(
                    boundary_event_mask.sum()
                ),
                "invalid_boundary_event_time_rows": int(
                    (
                        boundary_event_mask
                        & ~evaluation_valid
                    ).sum()
                ),
                "injection_positive_time_rows": int(
                    method_times[
                        "injection_time_gt"
                    ].sum()
                ),
                "parcel_positive_time_rows": int(
                    method_times[
                        "parcel_time_gt"
                    ].sum()
                ),
                "injection_positive_at_invalid_rows": (
                    invalid_injection_gt
                ),
                "parcel_positive_at_invalid_rows": (
                    invalid_parcel_gt
                ),
                "validity_source": str(
                    method_times[
                        "validity_source"
                    ].iloc[0]
                ),
            }
        )

    result = pd.DataFrame(
        rows
    )

    if len(result) != len(
        METHODS
    ):
        raise AssertionError(
            "Validity summary does not contain "
            "five methods."
        )

    for _, row in (
        result.iterrows()
    ):
        method = str(
            row[
                "method"
            ]
        )

        if int(
            row[
                "total_time_rows"
            ]
        ) != (
            EXPECTED_TIME_ROWS_PER_METHOD
        ):
            raise AssertionError(
                f"{method}: total time rows differ."
            )

        if int(
            row[
                "core_event_time_rows"
            ]
        ) != (
            EXPECTED_EVENT_TIMES_PER_TYPE_PER_METHOD
        ):
            raise AssertionError(
                f"{method}: core event time count differs."
            )

        if int(
            row[
                "boundary_event_time_rows"
            ]
        ) != (
            EXPECTED_EVENT_TIMES_PER_TYPE_PER_METHOD
        ):
            raise AssertionError(
                f"{method}: boundary event time count differs."
            )

        if int(
            row[
                "injection_positive_time_rows"
            ]
        ) != (
            EXPECTED_INJECTION_POSITIVE_TIMES_PER_METHOD
        ):
            raise AssertionError(
                f"{method}: injection-positive "
                "time count differs."
            )

        if int(
            row[
                "parcel_positive_time_rows"
            ]
        ) != (
            EXPECTED_PARCEL_POSITIVE_TIMES_PER_METHOD
        ):
            raise AssertionError(
                f"{method}: parcel-positive "
                "time count differs."
            )

        for column in (
            "invalid_core_event_time_rows",
            "invalid_boundary_event_time_rows",
            "injection_positive_at_invalid_rows",
            "parcel_positive_at_invalid_rows",
        ):
            if int(
                row[
                    column
                ]
            ) != 0:
                raise AssertionError(
                    f"{method}: {column} is not zero."
                )

    return result


def main() -> None:
    print("=" * 120)
    print(
        "STAGE 16E — FINAL FIVE-METHOD "
        "FULL-BENCHMARK COMPARISON"
    )
    print("=" * 120)
    print(f"Project root : {PROJECT_ROOT}")
    print(f"BA-PRPAD dir : {BA_DIR}")
    print(f"Baseline dir : {BASELINE_DIR}")
    print(f"Output dir   : {OUTPUT_DIR}")
    print(f"Force        : {FORCE}")
    print("=" * 120)

    input_paths = (
        PREFLIGHT_PATH,
        BENCHMARK_AUDIT_PATH,
        BA_TIME_PATH,
        BA_CASE_PATH,
        BA_RUN_AUDIT_PATH,
        BASELINE_TIME_PATH,
        BASELINE_CASE_PATH,
        BASELINE_RUN_AUDIT_PATH,
        BASELINE_INDEPENDENT_AUDIT_PATH,
    )

    for path in input_paths:
        require_path(
            path
        )

    preflight = load_json(
        PREFLIGHT_PATH
    )
    benchmark_audit = load_json(
        BENCHMARK_AUDIT_PATH
    )
    ba_audit = load_json(
        BA_RUN_AUDIT_PATH
    )
    baseline_run_audit = load_json(
        BASELINE_RUN_AUDIT_PATH
    )
    baseline_independent_audit = (
        load_json(
            BASELINE_INDEPENDENT_AUDIT_PATH
        )
    )

    audits = {
        "preflight": preflight,
        "benchmark_independent": (
            benchmark_audit
        ),
        "ba_prpad_run": ba_audit,
        "four_baseline_run": (
            baseline_run_audit
        ),
        "four_baseline_independent": (
            baseline_independent_audit
        ),
    }

    for name, audit in (
        audits.items()
    ):
        if audit.get(
            "status"
        ) != "passed":
            raise AssertionError(
                f"Required audit did not pass: {name}"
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
    ) != (
        EXPECTED_CASES_PER_METHOD
    ):
        raise AssertionError(
            "Benchmark independent audit does not "
            "contain 576 cases."
        )

    if int(
        benchmark_counts.get(
            "failed_cases",
            -1,
        )
    ) != 0:
        raise AssertionError(
            "Benchmark independent audit contains failures."
        )

    if int(
        ba_audit.get(
            "case_rows",
            -1,
        )
    ) != (
        EXPECTED_CASES_PER_METHOD
    ):
        raise AssertionError(
            "BA-PRPAD run does not contain 576 cases."
        )

    if int(
        ba_audit.get(
            "failed_audit_rows",
            -1,
        )
    ) != 0:
        raise AssertionError(
            "BA-PRPAD run audit contains failures."
        )

    if not bool(
        baseline_independent_audit.get(
            "four_baselines_independently_audited",
            False,
        )
    ):
        raise AssertionError(
            "Four baselines are not marked as "
            "independently audited."
        )

    if bool(
        baseline_independent_audit.get(
            "reference_fitted_from_injected",
            True,
        )
    ):
        raise AssertionError(
            "Four-baseline audit indicates "
            "injected fitting leakage."
        )

    if int(
        baseline_independent_audit.get(
            "audited_cases_per_method",
            -1,
        )
    ) != (
        EXPECTED_CASES_PER_METHOD
    ):
        raise AssertionError(
            "Four-baseline audit does not contain "
            "576 cases per method."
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
        VALIDITY_NPY,
        VALIDITY_CSV,
        AUDIT_JSON,
    )

    existing = [
        path
        for path in (
            output_paths
        )
        if path.exists()
    ]

    if existing and not FORCE:
        raise FileExistsError(
            "Stage-16e outputs already exist. "
            "Move or remove only these files before rerunning:\n"
            + "\n".join(
                str(path)
                for path in existing
            )
        )

    if FORCE:
        for path in existing:
            path.unlink()

    baseline_time = normalize_time_table(
        read_table(
            BASELINE_TIME_PATH
        ),
        expected_methods=set(
            BASELINE_METHODS
        ),
        label=(
            "four-baseline full time table"
        ),
        source_type="baselines",
    )

    ba_time = normalize_time_table(
        read_table(
            BA_TIME_PATH
        ),
        expected_methods={
            "BA-PRPAD"
        },
        label=(
            "BA-PRPAD full time table"
        ),
        source_type="ba_prpad",
    )

    time_table = pd.concat(
        [
            baseline_time,
            ba_time,
        ],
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
    ).reset_index(
        drop=True
    )

    if len(time_table) != (
        EXPECTED_TOTAL_TIME_ROWS
    ):
        raise AssertionError(
            f"Five-method time rows="
            f"{len(time_table)}, expected="
            f"{EXPECTED_TOTAL_TIME_ROWS}"
        )

    common_metadata = (
        validate_common_time_keys(
            time_table
        )
    )

    baseline_case = normalize_case_table(
        read_table(
            BASELINE_CASE_PATH
        ),
        expected_methods=set(
            BASELINE_METHODS
        ),
        label=(
            "four-baseline full case table"
        ),
    )

    ba_case = normalize_case_table(
        read_table(
            BA_CASE_PATH
        ),
        expected_methods={
            "BA-PRPAD"
        },
        label=(
            "BA-PRPAD full case table"
        ),
    )

    case_table = pd.concat(
        [
            baseline_case,
            ba_case,
        ],
        ignore_index=True,
    ).sort_values(
        [
            "method",
            "year",
            "region",
            "pilot_case_type",
            "case_uid",
        ]
    ).reset_index(
        drop=True
    )

    if len(case_table) != (
        EXPECTED_TOTAL_CASE_ROWS
    ):
        raise AssertionError(
            f"Five-method case rows="
            f"{len(case_table)}, expected="
            f"{EXPECTED_TOTAL_CASE_ROWS}"
        )

    validate_common_case_keys(
        case_table
    )

    for method in METHODS:
        method_cases = case_table[
            case_table[
                "method"
            ].eq(
                method
            )
        ]

        if len(method_cases) != (
            EXPECTED_CASES_PER_METHOD
        ):
            raise AssertionError(
                f"{method}: cases="
                f"{len(method_cases)}"
            )

        counts = (
            method_cases[
                "pilot_case_type"
            ].value_counts()
        )

        expected_counts = {
            "core_level_shift": (
                EXPECTED_CORE_CASES_PER_METHOD
            ),
            "boundary_only": (
                EXPECTED_BOUNDARY_CASES_PER_METHOD
            ),
            "clean_control": (
                EXPECTED_CLEAN_CASES_PER_METHOD
            ),
        }

        if counts.to_dict() != (
            expected_counts
        ):
            raise AssertionError(
                f"{method}: case-type counts="
                f"{counts.to_dict()}, expected="
                f"{expected_counts}"
            )

    transition_total = case_table[
        [
            "paired_event_zero_to_one",
            "paired_event_one_to_one",
            "paired_event_zero_to_zero",
            "paired_event_one_to_zero",
        ]
    ].sum(
        axis=1
    )

    if not np.array_equal(
        transition_total.to_numpy(
            dtype=np.int64
        ),
        case_table[
            "event_time_count"
        ].to_numpy(
            dtype=np.int64
        ),
    ):
        raise AssertionError(
            "Five-method transition closure failed."
        )

    validity = build_validity_summary(
        time_table
    )

    metrics = build_all_metrics(
        time_table,
        case_table,
    )

    wide_time = (
        build_wide_time_matrix(
            time_table,
            common_metadata,
        )
    )

    primary = (
        build_primary_comparison(
            metrics,
            validity,
        )
    )

    transition_summary = (
        build_transition_summary(
            case_table
        )
    )

    unit_summary = (
        build_unit_summary(
            time_table,
            case_table,
        )
    )

    pairwise_tests = (
        build_pairwise_event_tests(
            case_table
        )
    )

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    save_table(
        time_table,
        LONG_TIME_NPY,
        LONG_TIME_CSV,
    )

    save_table(
        wide_time,
        WIDE_TIME_NPY,
        WIDE_TIME_CSV,
    )

    save_table(
        case_table,
        CASE_NPY,
        CASE_CSV,
    )

    save_table(
        metrics,
        METRICS_NPY,
        METRICS_CSV,
    )

    save_table(
        primary,
        PRIMARY_NPY,
        PRIMARY_CSV,
    )

    save_table(
        unit_summary,
        UNIT_NPY,
        UNIT_CSV,
    )

    save_table(
        transition_summary,
        TRANSITION_NPY,
        TRANSITION_CSV,
    )

    save_table(
        pairwise_tests,
        PAIRWISE_NPY,
        PAIRWISE_CSV,
    )

    save_table(
        validity,
        VALIDITY_NPY,
        VALIDITY_CSV,
    )

    audit_payload = {
        "status": "passed",
        "created_at": datetime.now().isoformat(
            timespec="seconds"
        ),
        "project_root": str(
            PROJECT_ROOT
        ),
        "ba_prpad_directory": str(
            BA_DIR
        ),
        "four_baseline_directory": str(
            BASELINE_DIR
        ),
        "output_directory": str(
            OUTPUT_DIR
        ),
        "methods": list(
            METHODS
        ),
        "input_audits": {
            name: {
                "status": audit.get(
                    "status"
                ),
            }
            for name, audit in (
                audits.items()
            )
        },
        "input_hashes": {
            str(path): sha256_file(
                path
            )
            for path in (
                input_paths
            )
        },
        "counts": {
            "time_rows": int(
                len(time_table)
            ),
            "time_rows_per_method": (
                EXPECTED_TIME_ROWS_PER_METHOD
            ),
            "wide_time_rows": int(
                len(wide_time)
            ),
            "case_rows": int(
                len(case_table)
            ),
            "cases_per_method": (
                EXPECTED_CASES_PER_METHOD
            ),
            "metric_rows": int(
                len(metrics)
            ),
            "metrics_per_method": (
                EXPECTED_METRIC_ROWS_PER_METHOD
            ),
            "primary_rows": int(
                len(primary)
            ),
            "unit_rows": int(
                len(unit_summary)
            ),
            "transition_rows": int(
                len(
                    transition_summary
                )
            ),
            "pairwise_test_rows": int(
                len(pairwise_tests)
            ),
            "validity_rows": int(
                len(validity)
            ),
        },
        "verification": {
            "common_case_keys_verified": True,
            "common_time_keys_verified": True,
            "ground_truth_verified_equal": True,
            "transition_closure_verified": True,
            "method_specific_validity_applied": True,
            "positive_gt_at_invalid_rows": 0,
            "reference_fitted_from_injected": False,
            "four_baselines_independently_audited": True,
            "benchmark_independently_audited": True,
        },
        "statistical_scope": (
            "Paired exact McNemar tests are exploratory and use "
            "192 deterministic stratified core holdout events. "
            "Holm correction is applied separately within each "
            "event endpoint."
        ),
        "important_interpretation": (
            "Boundary specificity uses clean 0 -> injected 1 "
            "transitions. Clean 1 -> injected 1 alerts are "
            "pre-existing background alerts. Clean-control alert "
            "rates are background burden, not confirmed FPR. "
            "Invalid method-times are excluded from time-rate "
            "denominators."
        ),
        "output_hashes": {
            "long_time": sha256_file(
                LONG_TIME_NPY
            ),
            "wide_time": sha256_file(
                WIDE_TIME_NPY
            ),
            "case_diagnostics": sha256_file(
                CASE_NPY
            ),
            "metrics": sha256_file(
                METRICS_NPY
            ),
            "primary_comparison": sha256_file(
                PRIMARY_NPY
            ),
            "unit_summary": sha256_file(
                UNIT_NPY
            ),
            "transition_summary": sha256_file(
                TRANSITION_NPY
            ),
            "pairwise_tests": sha256_file(
                PAIRWISE_NPY
            ),
            "validity_summary": sha256_file(
                VALIDITY_NPY
            ),
        },
        "next_required_step": (
            "Inspect and freeze the final comparison tables. "
            "Only after numerical review should publication-ready "
            "tables, figures and manuscript claims be produced."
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
        "STAGE 16E FINAL FIVE-METHOD "
        "FULL-BENCHMARK COMPARISON PASSED"
    )
    print("=" * 120)
    print(
        f"Methods             : "
        f"{list(METHODS)}"
    )
    print(
        f"Cases per method    : "
        f"{EXPECTED_CASES_PER_METHOD:,}"
    )
    print(
        f"Time rows per method: "
        f"{EXPECTED_TIME_ROWS_PER_METHOD:,}"
    )
    print(
        f"Total case rows     : "
        f"{len(case_table):,}"
    )
    print(
        f"Total time rows     : "
        f"{len(time_table):,}"
    )
    print(
        f"Wide time rows      : "
        f"{len(wide_time):,}"
    )
    print(
        f"Metric rows         : "
        f"{len(metrics):,}"
    )
    print(
        f"Unit rows           : "
        f"{len(unit_summary):,}"
    )
    print(
        f"Transition rows     : "
        f"{len(transition_summary):,}"
    )
    print(
        f"Pairwise test rows  : "
        f"{len(pairwise_tests):,}"
    )

    display_columns = [
        "method",
        "event_time_detection_rate__value",
        "event_any_detection_rate__value",
        "event_majority_detection_rate__value",
        "conditional_clean_negative_false_trigger_rate__value",
        "clean_control_time_alert_rate__value",
        "invalid_time_rows",
        "event_time_sensitivity_rank",
        "clean_background_burden_rank",
        "pareto_efficient_sensitivity_background_boundary",
    ]

    print(
        "\nPRIMARY FIVE-METHOD COMPARISON"
    )

    print(
        primary[
            display_columns
        ].to_string(
            index=False
        )
    )

    print(
        "\nMETHOD VALIDITY SUMMARY"
    )

    print(
        validity.to_string(
            index=False
        )
    )

    print(
        f"\nPrimary comparison NPY: "
        f"{PRIMARY_NPY}"
    )
    print(
        f"Wide time matrix NPY  : "
        f"{WIDE_TIME_NPY}"
    )
    print(
        f"Pairwise tests NPY     : "
        f"{PAIRWISE_NPY}"
    )
    print(
        f"Audit JSON             : "
        f"{AUDIT_JSON}"
    )


if __name__ == "__main__":
    main()
