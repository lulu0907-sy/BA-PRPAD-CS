# -*- coding: utf-8 -*-
"""Stage 16f: freeze and interpret the final five-method benchmark results.

This script does not rerun any detector. It reopens the passed Stage-16e
comparison tables and produces a final, validity-aware result package for
numerical review and manuscript preparation.

Key additions
-------------
1. Verifies every Stage-16e output hash recorded in the comparison audit.
2. Recomputes the intersection of evaluable time rows across all five methods.
3. Recalculates background-alert burden on exactly the same common-valid rows.
4. Adds Wilson 95% confidence intervals to the principal proportions.
5. Summarizes six-unit stability.
6. Re-expresses paired McNemar results with effect direction and claim status.
7. Generates claim guardrails that distinguish supported findings from claims
   that should not be made.

Interpretation rules
--------------------
- Clean-control alert rates are background alert burden, not confirmed FPR.
- Boundary specificity is based on clean 0 -> injected 1 transitions.
- Clean 1 -> injected 1 boundary alerts are pre-existing alerts.
- McNemar tests are exploratory because the 192 core events are a deterministic
  stratified holdout benchmark rather than a random population sample.
- Method-specific validity is reported, while cross-method background burden is
  additionally evaluated on the common-valid time-row intersection.

Outputs
-------
output_npy_v1/16_full_benchmark_results_v1/full_benchmark_five_methods/
    final_result_freeze_v1/
        final_five_method_primary_with_ci.npy/.csv
        final_common_validity_background_burden.npy/.csv
        final_method_validity_and_common_coverage.npy/.csv
        final_unit_stability_summary.npy/.csv
        final_pairwise_core_event_tests.npy/.csv
        final_claim_guardrails.npy/.csv
        final_result_freeze_audit.json
"""

from __future__ import annotations

import json
import math
import hashlib
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from npy_table_io import read_table, save_dataframe_npy


FORCE = False

METHODS = (
    "MeanSTD",
    "MedianMAD",
    "ParcelMeanSTD",
    "IForestTime",
    "BA-PRPAD",
)

EXPECTED_METHODS = 5
EXPECTED_CASES_PER_METHOD = 576
EXPECTED_TIME_ROWS_PER_METHOD = 21333
EXPECTED_TOTAL_TIME_ROWS = 106665
EXPECTED_TOTAL_CASE_ROWS = 2880
EXPECTED_PRIMARY_ROWS = 5
EXPECTED_UNIT_ROWS = 30
EXPECTED_PAIRWISE_ROWS = 30
EXPECTED_VALIDITY_ROWS = 5

Z_95 = 1.959963984540054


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

COMPARISON_DIR = (
    PROJECT_ROOT
    / "output_npy_v1"
    / "16_full_benchmark_results_v1"
    / "full_benchmark_five_methods"
    / "five_method_comparison"
)

TIME_PATH = (
    COMPARISON_DIR
    / "five_method_full_time_predictions.npy"
)
CASE_PATH = (
    COMPARISON_DIR
    / "five_method_full_case_diagnostics.npy"
)
METRICS_PATH = (
    COMPARISON_DIR
    / "five_method_full_interpretable_metrics.npy"
)
PRIMARY_PATH = (
    COMPARISON_DIR
    / "five_method_full_primary_comparison.npy"
)
UNIT_PATH = (
    COMPARISON_DIR
    / "five_method_full_unit_summary.npy"
)
TRANSITION_PATH = (
    COMPARISON_DIR
    / "five_method_full_transition_summary.npy"
)
PAIRWISE_PATH = (
    COMPARISON_DIR
    / "five_method_full_pairwise_event_tests.npy"
)
VALIDITY_PATH = (
    COMPARISON_DIR
    / "five_method_full_validity_summary.npy"
)
COMPARISON_AUDIT_PATH = (
    COMPARISON_DIR
    / "five_method_full_comparison_audit.json"
)

OUT_DIR = (
    COMPARISON_DIR.parent
    / "final_result_freeze_v1"
)

PRIMARY_CI_NPY = (
    OUT_DIR
    / "final_five_method_primary_with_ci.npy"
)
PRIMARY_CI_CSV = (
    OUT_DIR
    / "final_five_method_primary_with_ci.csv"
)

COMMON_BACKGROUND_NPY = (
    OUT_DIR
    / "final_common_validity_background_burden.npy"
)
COMMON_BACKGROUND_CSV = (
    OUT_DIR
    / "final_common_validity_background_burden.csv"
)

VALIDITY_COVERAGE_NPY = (
    OUT_DIR
    / "final_method_validity_and_common_coverage.npy"
)
VALIDITY_COVERAGE_CSV = (
    OUT_DIR
    / "final_method_validity_and_common_coverage.csv"
)

UNIT_STABILITY_NPY = (
    OUT_DIR
    / "final_unit_stability_summary.npy"
)
UNIT_STABILITY_CSV = (
    OUT_DIR
    / "final_unit_stability_summary.csv"
)

PAIRWISE_FINAL_NPY = (
    OUT_DIR
    / "final_pairwise_core_event_tests.npy"
)
PAIRWISE_FINAL_CSV = (
    OUT_DIR
    / "final_pairwise_core_event_tests.csv"
)

CLAIMS_NPY = (
    OUT_DIR
    / "final_claim_guardrails.npy"
)
CLAIMS_CSV = (
    OUT_DIR
    / "final_claim_guardrails.csv"
)

AUDIT_JSON = (
    OUT_DIR
    / "final_result_freeze_audit.json"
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


def wilson_interval(
    numerator: int,
    denominator: int,
    *,
    z: float = Z_95,
) -> tuple[float, float]:
    if denominator <= 0:
        return np.nan, np.nan

    proportion = (
        numerator
        / denominator
    )

    z_squared = (
        z * z
    )

    denominator_term = (
        1.0
        + z_squared
        / denominator
    )

    center = (
        proportion
        + z_squared
        / (
            2.0
            * denominator
        )
    ) / denominator_term

    half_width = (
        z
        * math.sqrt(
            proportion
            * (
                1.0
                - proportion
            )
            / denominator
            + z_squared
            / (
                4.0
                * denominator
                * denominator
            )
        )
        / denominator_term
    )

    return (
        max(
            0.0,
            center
            - half_width,
        ),
        min(
            1.0,
            center
            + half_width,
        ),
    )


def ci_columns(
    frame: pd.DataFrame,
    *,
    prefix: str,
) -> pd.DataFrame:
    output = frame.copy()

    numerator_column = (
        f"{prefix}__numerator"
    )
    denominator_column = (
        f"{prefix}__denominator"
    )

    intervals = [
        wilson_interval(
            int(round(numerator)),
            int(round(denominator)),
        )
        for numerator, denominator in zip(
            output[
                numerator_column
            ],
            output[
                denominator_column
            ],
        )
    ]

    output[
        f"{prefix}__ci95_low"
    ] = [
        value[0]
        for value in intervals
    ]

    output[
        f"{prefix}__ci95_high"
    ] = [
        value[1]
        for value in intervals
    ]

    return output


def verify_output_hashes(
    audit: dict[str, Any],
) -> dict[str, str]:
    expected_hashes = audit.get(
        "output_hashes",
        {},
    )

    mapping = {
        "long_time": TIME_PATH,
        "case_diagnostics": CASE_PATH,
        "metrics": METRICS_PATH,
        "primary_comparison": PRIMARY_PATH,
        "unit_summary": UNIT_PATH,
        "transition_summary": TRANSITION_PATH,
        "pairwise_tests": PAIRWISE_PATH,
        "validity_summary": VALIDITY_PATH,
    }

    actual_hashes: dict[
        str,
        str,
    ] = {}

    for key, path in (
        mapping.items()
    ):
        expected = (
            expected_hashes.get(
                key
            )
        )

        if not expected:
            raise KeyError(
                f"Comparison audit missing output hash: {key}"
            )

        actual = sha256_file(
            path
        )

        actual_hashes[
            key
        ] = actual

        if actual != expected:
            raise AssertionError(
                f"Stage-16e output hash mismatch: {key}\n"
                f"expected={expected}\n"
                f"actual={actual}"
            )

    return actual_hashes


def build_common_valid_keys(
    time_table: pd.DataFrame,
) -> pd.DataFrame:
    key_columns = [
        "case_uid",
        "t_index_zero_based",
        "time_column",
    ]

    validity_matrix = (
        time_table.pivot(
            index=key_columns,
            columns="method",
            values="evaluation_time_valid",
        )
        .reindex(
            columns=METHODS
        )
    )

    if validity_matrix.isna().any().any():
        raise AssertionError(
            "Common-validity matrix has missing method rows."
        )

    if len(
        validity_matrix
    ) != EXPECTED_TIME_ROWS_PER_METHOD:
        raise AssertionError(
            f"Common-validity keys={len(validity_matrix)}, "
            f"expected={EXPECTED_TIME_ROWS_PER_METHOD}"
        )

    validity_matrix = (
        validity_matrix.astype(bool)
    )

    common_valid = (
        validity_matrix.all(
            axis=1
        )
    )

    result = (
        common_valid.rename(
            "common_valid_all_five_methods"
        ).reset_index()
    )

    return result


def build_common_background(
    time_table: pd.DataFrame,
    common_keys: pd.DataFrame,
) -> pd.DataFrame:
    key_columns = [
        "case_uid",
        "t_index_zero_based",
        "time_column",
    ]

    merged = time_table.merge(
        common_keys,
        on=key_columns,
        how="left",
        validate="many_to_one",
    )

    if merged[
        "common_valid_all_five_methods"
    ].isna().any():
        raise AssertionError(
            "Missing common-validity flags after merge."
        )

    rows: list[
        dict[str, Any]
    ] = []

    for method in METHODS:
        method_frame = merged[
            merged[
                "method"
            ].eq(
                method
            )
            & merged[
                "common_valid_all_five_methods"
            ].astype(bool)
        ].copy()

        clean_controls = method_frame[
            method_frame[
                "pilot_case_type"
            ].eq(
                "clean_control"
            )
        ]

        all_clean_copy = (
            method_frame
        )

        core_non_event = method_frame[
            method_frame[
                "pilot_case_type"
            ].eq(
                "core_level_shift"
            )
            & ~method_frame[
                "injection_time_gt"
            ].astype(bool)
        ]

        boundary_event = method_frame[
            method_frame[
                "pilot_case_type"
            ].eq(
                "boundary_only"
            )
            & method_frame[
                "injection_time_gt"
            ].astype(bool)
        ]

        clean_control_alerts = int(
            clean_controls[
                "injected_parcel_prediction"
            ].astype(bool).sum()
        )
        all_clean_alerts = int(
            all_clean_copy[
                "clean_parcel_prediction"
            ].astype(bool).sum()
        )
        core_non_event_alerts = int(
            core_non_event[
                "clean_parcel_prediction"
            ].astype(bool).sum()
        )
        boundary_preexisting_alerts = int(
            boundary_event[
                "clean_parcel_prediction"
            ].astype(bool).sum()
        )

        clean_ci = wilson_interval(
            clean_control_alerts,
            len(clean_controls),
        )
        all_clean_ci = wilson_interval(
            all_clean_alerts,
            len(all_clean_copy),
        )
        core_non_event_ci = wilson_interval(
            core_non_event_alerts,
            len(core_non_event),
        )
        boundary_preexisting_ci = (
            wilson_interval(
                boundary_preexisting_alerts,
                len(boundary_event),
            )
        )

        rows.append(
            {
                "method": method,
                "common_valid_time_rows_all_cases": int(
                    len(method_frame)
                ),
                "common_valid_clean_control_time_rows": int(
                    len(clean_controls)
                ),
                "common_valid_clean_control_alert_times": (
                    clean_control_alerts
                ),
                "common_valid_clean_control_alert_rate": (
                    safe_ratio(
                        clean_control_alerts,
                        len(clean_controls),
                    )
                ),
                "common_valid_clean_control_alert_rate_ci95_low": (
                    clean_ci[0]
                ),
                "common_valid_clean_control_alert_rate_ci95_high": (
                    clean_ci[1]
                ),
                "common_valid_all_clean_copy_alert_times": (
                    all_clean_alerts
                ),
                "common_valid_all_clean_copy_alert_rate": (
                    safe_ratio(
                        all_clean_alerts,
                        len(all_clean_copy),
                    )
                ),
                "common_valid_all_clean_copy_alert_rate_ci95_low": (
                    all_clean_ci[0]
                ),
                "common_valid_all_clean_copy_alert_rate_ci95_high": (
                    all_clean_ci[1]
                ),
                "common_valid_core_non_event_time_rows": int(
                    len(core_non_event)
                ),
                "common_valid_core_non_event_alert_times": (
                    core_non_event_alerts
                ),
                "common_valid_core_non_event_alert_rate": (
                    safe_ratio(
                        core_non_event_alerts,
                        len(core_non_event),
                    )
                ),
                "common_valid_core_non_event_alert_rate_ci95_low": (
                    core_non_event_ci[0]
                ),
                "common_valid_core_non_event_alert_rate_ci95_high": (
                    core_non_event_ci[1]
                ),
                "common_valid_boundary_event_time_rows": int(
                    len(boundary_event)
                ),
                "common_valid_boundary_preexisting_clean_alert_times": (
                    boundary_preexisting_alerts
                ),
                "common_valid_boundary_preexisting_clean_alert_rate": (
                    safe_ratio(
                        boundary_preexisting_alerts,
                        len(boundary_event),
                    )
                ),
                "common_valid_boundary_preexisting_clean_alert_rate_ci95_low": (
                    boundary_preexisting_ci[0]
                ),
                "common_valid_boundary_preexisting_clean_alert_rate_ci95_high": (
                    boundary_preexisting_ci[1]
                ),
                "interpretation": (
                    "All rates use the exact same time-row "
                    "intersection evaluable by all five methods. "
                    "They remain background alert burden, not "
                    "confirmed false-positive rates."
                ),
            }
        )

    result = pd.DataFrame(
        rows
    )

    if len(result) != EXPECTED_METHODS:
        raise AssertionError(
            "Common-background table does not contain five methods."
        )

    common_counts = (
        result[
            "common_valid_time_rows_all_cases"
        ].unique()
    )

    if len(common_counts) != 1:
        raise AssertionError(
            "Common-valid denominators differ across methods."
        )

    return result


def build_primary_with_ci(
    primary: pd.DataFrame,
    common_background: pd.DataFrame,
) -> pd.DataFrame:
    require_columns(
        primary,
        {
            "method",
            "event_time_detection_rate__numerator",
            "event_time_detection_rate__denominator",
            "event_time_detection_rate__value",
            "event_any_detection_rate__numerator",
            "event_any_detection_rate__denominator",
            "event_any_detection_rate__value",
            "event_majority_detection_rate__numerator",
            "event_majority_detection_rate__denominator",
            "event_majority_detection_rate__value",
            "conditional_clean_negative_false_trigger_rate__numerator",
            "conditional_clean_negative_false_trigger_rate__denominator",
            "conditional_clean_negative_false_trigger_rate__value",
            "clean_control_time_alert_rate__numerator",
            "clean_control_time_alert_rate__denominator",
            "clean_control_time_alert_rate__value",
            "invalid_time_rows",
        },
        "Stage-16e primary comparison",
    )

    output = primary.copy()

    for prefix in (
        "event_time_detection_rate",
        "event_any_detection_rate",
        "event_majority_detection_rate",
        "conditional_clean_negative_false_trigger_rate",
        "clean_control_time_alert_rate",
    ):
        output = ci_columns(
            output,
            prefix=prefix,
        )

    common_columns = [
        "method",
        "common_valid_clean_control_time_rows",
        "common_valid_clean_control_alert_times",
        "common_valid_clean_control_alert_rate",
        "common_valid_clean_control_alert_rate_ci95_low",
        "common_valid_clean_control_alert_rate_ci95_high",
        "common_valid_all_clean_copy_alert_rate",
        "common_valid_core_non_event_alert_rate",
    ]

    output = output.merge(
        common_background[
            common_columns
        ],
        on="method",
        how="left",
        validate="one_to_one",
    )

    output[
        "event_time_sensitivity_rank_recomputed"
    ] = (
        output[
            "event_time_detection_rate__value"
        ].rank(
            method="min",
            ascending=False,
        ).astype(np.int64)
    )

    output[
        "common_valid_clean_background_rank"
    ] = (
        output[
            "common_valid_clean_control_alert_rate"
        ].rank(
            method="min",
            ascending=True,
        ).astype(np.int64)
    )

    return output.sort_values(
        "event_time_sensitivity_rank_recomputed"
    ).reset_index(
        drop=True
    )


def build_validity_coverage(
    validity: pd.DataFrame,
    common_keys: pd.DataFrame,
) -> pd.DataFrame:
    common_valid_count = int(
        common_keys[
            "common_valid_all_five_methods"
        ].sum()
    )

    common_invalid_count = int(
        (
            ~common_keys[
                "common_valid_all_five_methods"
            ].astype(bool)
        ).sum()
    )

    output = validity.copy()

    output[
        "common_valid_time_rows_all_five_methods"
    ] = (
        common_valid_count
    )

    output[
        "common_invalid_time_rows_union"
    ] = (
        common_invalid_count
    )

    output[
        "method_specific_evaluable_coverage"
    ] = (
        output[
            "evaluable_time_rows"
        ]
        / output[
            "total_time_rows"
        ]
    )

    output[
        "common_evaluable_coverage"
    ] = (
        common_valid_count
        / EXPECTED_TIME_ROWS_PER_METHOD
    )

    output[
        "method_specific_rows_not_in_common_intersection"
    ] = (
        output[
            "evaluable_time_rows"
        ]
        - common_valid_count
    )

    return output


def build_unit_stability(
    unit_summary: pd.DataFrame,
) -> pd.DataFrame:
    require_columns(
        unit_summary,
        {
            "method",
            "experiment_id",
            "core_event_time_detection_rate",
            "core_event_any_detected",
            "core_event_majority_detected",
            "boundary_conditional_trigger_rate",
            "clean_control_time_alert_rate",
            "all_invalid_time_count",
        },
        "Stage-16e unit summary",
    )

    rows: list[
        dict[str, Any]
    ] = []

    for method in METHODS:
        subset = unit_summary[
            unit_summary[
                "method"
            ].eq(
                method
            )
        ].copy()

        if len(subset) != 6:
            raise AssertionError(
                f"{method}: unit rows={len(subset)}, expected=6"
            )

        core_rates = pd.to_numeric(
            subset[
                "core_event_time_detection_rate"
            ],
            errors="raise",
        ).to_numpy(
            dtype=np.float64
        )

        background_rates = pd.to_numeric(
            subset[
                "clean_control_time_alert_rate"
            ],
            errors="raise",
        ).to_numpy(
            dtype=np.float64
        )

        boundary_rates = pd.to_numeric(
            subset[
                "boundary_conditional_trigger_rate"
            ],
            errors="raise",
        ).to_numpy(
            dtype=np.float64
        )

        rows.append(
            {
                "method": method,
                "unit_count": int(
                    len(subset)
                ),
                "core_event_time_rate_mean": float(
                    core_rates.mean()
                ),
                "core_event_time_rate_std_population": float(
                    core_rates.std(
                        ddof=0
                    )
                ),
                "core_event_time_rate_min": float(
                    core_rates.min()
                ),
                "core_event_time_rate_max": float(
                    core_rates.max()
                ),
                "core_event_time_rate_range": float(
                    core_rates.max()
                    - core_rates.min()
                ),
                "core_event_any_detected_total": int(
                    subset[
                        "core_event_any_detected"
                    ].sum()
                ),
                "core_event_majority_detected_total": int(
                    subset[
                        "core_event_majority_detected"
                    ].sum()
                ),
                "boundary_conditional_trigger_rate_mean": float(
                    boundary_rates.mean()
                ),
                "boundary_conditional_trigger_rate_max": float(
                    boundary_rates.max()
                ),
                "clean_control_time_alert_rate_mean": float(
                    background_rates.mean()
                ),
                "clean_control_time_alert_rate_std_population": float(
                    background_rates.std(
                        ddof=0
                    )
                ),
                "clean_control_time_alert_rate_min": float(
                    background_rates.min()
                ),
                "clean_control_time_alert_rate_max": float(
                    background_rates.max()
                ),
                "clean_control_time_alert_rate_range": float(
                    background_rates.max()
                    - background_rates.min()
                ),
                "invalid_time_rows_total": int(
                    subset[
                        "all_invalid_time_count"
                    ].sum()
                ),
            }
        )

    return pd.DataFrame(
        rows
    )


def normalize_pairwise(
    pairwise: pd.DataFrame,
) -> pd.DataFrame:
    require_columns(
        pairwise,
        {
            "endpoint",
            "method_a",
            "method_b",
            "method_a_positive",
            "method_b_positive",
            "method_a_only",
            "method_b_only",
            "discordant_pairs",
            "absolute_rate_difference_a_minus_b",
            "mcnemar_exact_p_raw",
            "mcnemar_exact_p_holm",
            "holm_reject_0p05",
        },
        "Stage-16e pairwise tests",
    )

    output = pairwise.copy()

    output[
        "rate_difference_percentage_points_a_minus_b"
    ] = (
        output[
            "absolute_rate_difference_a_minus_b"
        ]
        * 100.0
    )

    output[
        "higher_method"
    ] = np.where(
        output[
            "method_a_positive"
        ]
        > output[
            "method_b_positive"
        ],
        output[
            "method_a"
        ],
        np.where(
            output[
                "method_b_positive"
            ]
            > output[
                "method_a_positive"
            ],
            output[
                "method_b"
            ],
            "tie",
        ),
    )

    output[
        "paired_difference_significant_after_holm"
    ] = (
        output[
            "holm_reject_0p05"
        ].astype(bool)
    )

    output[
        "claim_scope"
    ] = (
        "Exploratory endpoint-specific paired comparison "
        "on 192 deterministic stratified core events; "
        "Holm correction applied within endpoint."
    )

    return output.sort_values(
        [
            "endpoint",
            "mcnemar_exact_p_holm",
            "method_a",
            "method_b",
        ]
    ).reset_index(
        drop=True
    )


def pairwise_lookup(
    pairwise: pd.DataFrame,
    *,
    endpoint: str,
    method_one: str,
    method_two: str,
) -> pd.Series:
    subset = pairwise[
        pairwise[
            "endpoint"
        ].eq(
            endpoint
        )
        & (
            (
                pairwise[
                    "method_a"
                ].eq(
                    method_one
                )
                & pairwise[
                    "method_b"
                ].eq(
                    method_two
                )
            )
            | (
                pairwise[
                    "method_a"
                ].eq(
                    method_two
                )
                & pairwise[
                    "method_b"
                ].eq(
                    method_one
                )
            )
        )
    ]

    if len(subset) != 1:
        raise AssertionError(
            f"Pairwise lookup failed: {endpoint}, "
            f"{method_one}, {method_two}"
        )

    return subset.iloc[0]


def build_claim_guardrails(
    primary: pd.DataFrame,
    common_background: pd.DataFrame,
    pairwise: pd.DataFrame,
) -> pd.DataFrame:
    primary_lookup = (
        primary.set_index(
            "method",
            verify_integrity=True,
        )
    )

    common_lookup = (
        common_background.set_index(
            "method",
            verify_integrity=True,
        )
    )

    event_time_values = (
        primary_lookup[
            "event_time_detection_rate__value"
        ]
    )

    event_any_values = (
        primary_lookup[
            "event_any_detection_rate__value"
        ]
    )

    boundary_values = (
        primary_lookup[
            "conditional_clean_negative_false_trigger_rate__value"
        ]
    )

    common_background_values = (
        common_lookup[
            "common_valid_clean_control_alert_rate"
        ]
    )

    ba_event_time_highest = bool(
        event_time_values.idxmax()
        == "BA-PRPAD"
    )

    ba_event_any_highest = bool(
        event_any_values.idxmax()
        == "BA-PRPAD"
    )

    all_boundary_zero = bool(
        np.allclose(
            boundary_values.to_numpy(
                dtype=np.float64
            ),
            0.0,
            rtol=0.0,
            atol=1e-15,
        )
    )

    parcel_lowest_common_background = bool(
        common_background_values.idxmin()
        == "ParcelMeanSTD"
    )

    ba_highest_common_background = bool(
        common_background_values.idxmax()
        == "BA-PRPAD"
    )

    meanstd_dominated_by_parcel = bool(
        primary_lookup.loc[
            "ParcelMeanSTD",
            "event_time_detection_rate__value",
        ]
        >= primary_lookup.loc[
            "MeanSTD",
            "event_time_detection_rate__value",
        ]
        and common_lookup.loc[
            "ParcelMeanSTD",
            "common_valid_clean_control_alert_rate",
        ]
        <= common_lookup.loc[
            "MeanSTD",
            "common_valid_clean_control_alert_rate",
        ]
        and primary_lookup.loc[
            "ParcelMeanSTD",
            "conditional_clean_negative_false_trigger_rate__value",
        ]
        <= primary_lookup.loc[
            "MeanSTD",
            "conditional_clean_negative_false_trigger_rate__value",
        ]
        and (
            primary_lookup.loc[
                "ParcelMeanSTD",
                "event_time_detection_rate__value",
            ]
            > primary_lookup.loc[
                "MeanSTD",
                "event_time_detection_rate__value",
            ]
            or common_lookup.loc[
                "ParcelMeanSTD",
                "common_valid_clean_control_alert_rate",
            ]
            < common_lookup.loc[
                "MeanSTD",
                "common_valid_clean_control_alert_rate",
            ]
            or primary_lookup.loc[
                "ParcelMeanSTD",
                "conditional_clean_negative_false_trigger_rate__value",
            ]
            < primary_lookup.loc[
                "MeanSTD",
                "conditional_clean_negative_false_trigger_rate__value",
            ]
        )
    )

    ba_vs_median_any = pairwise_lookup(
        pairwise,
        endpoint="event_detected_any",
        method_one="BA-PRPAD",
        method_two="MedianMAD",
    )

    ba_vs_iforest_any = pairwise_lookup(
        pairwise,
        endpoint="event_detected_any",
        method_one="BA-PRPAD",
        method_two="IForestTime",
    )

    ba_vs_median_majority = pairwise_lookup(
        pairwise,
        endpoint="event_detected_majority",
        method_one="BA-PRPAD",
        method_two="MedianMAD",
    )

    rows = [
        {
            "claim_id": "C01",
            "claim_topic": "core_sensitivity",
            "candidate_claim": (
                "BA-PRPAD achieved the highest core "
                "event-time detection rate among the five methods."
            ),
            "status": (
                "supported"
                if ba_event_time_highest
                else "not_supported"
            ),
            "evidence": (
                f"BA-PRPAD="
                f"{event_time_values['BA-PRPAD']:.6f}; "
                f"next_best="
                f"{event_time_values.drop('BA-PRPAD').max():.6f}"
            ),
            "recommended_wording": (
                "On this deterministic stratified holdout benchmark, "
                "BA-PRPAD produced the highest observed core "
                "event-time detection rate."
            ),
            "prohibited_or_caution": (
                "Do not generalize this observed ranking to an "
                "unseen random population without external validation."
            ),
        },
        {
            "claim_id": "C02",
            "claim_topic": "event_any_sensitivity",
            "candidate_claim": (
                "BA-PRPAD achieved the highest observed "
                "core event-any detection rate."
            ),
            "status": (
                "supported"
                if ba_event_any_highest
                else "not_supported"
            ),
            "evidence": (
                f"BA-PRPAD="
                f"{event_any_values['BA-PRPAD']:.6f}; "
                f"MedianMAD="
                f"{event_any_values['MedianMAD']:.6f}"
            ),
            "recommended_wording": (
                "BA-PRPAD had the highest observed event-any "
                "detection rate, although the margin over "
                "MedianMAD was small."
            ),
            "prohibited_or_caution": (
                "Do not describe the small BA-PRPAD versus "
                "MedianMAD event-any difference as statistically "
                "significant unless the paired Holm-adjusted test supports it."
            ),
        },
        {
            "claim_id": "C03",
            "claim_topic": "boundary_robustness",
            "candidate_claim": (
                "No method produced a boundary-induced "
                "clean-negative 0->1 parcel trigger."
            ),
            "status": (
                "supported"
                if all_boundary_zero
                else "not_supported"
            ),
            "evidence": (
                "Conditional clean-negative boundary trigger "
                f"rates={boundary_values.to_dict()}"
            ),
            "recommended_wording": (
                "Across the frozen boundary-only controls, all five "
                "methods showed zero incremental clean 0->injected 1 "
                "parcel-level triggers."
            ),
            "prohibited_or_caution": (
                "Do not treat persistent clean 1->injected 1 alerts "
                "as boundary-induced false triggers."
            ),
        },
        {
            "claim_id": "C04",
            "claim_topic": "background_burden",
            "candidate_claim": (
                "ParcelMeanSTD had the lowest clean-control "
                "background alert burden on common-valid times."
            ),
            "status": (
                "supported"
                if parcel_lowest_common_background
                else "not_supported"
            ),
            "evidence": (
                f"Common-valid rates="
                f"{common_background_values.to_dict()}"
            ),
            "recommended_wording": (
                "Using the same common-valid time-row denominator "
                "for all methods, ParcelMeanSTD had the lowest "
                "clean-control background alert burden."
            ),
            "prohibited_or_caution": (
                "Background alert burden is not a confirmed "
                "false-positive rate."
            ),
        },
        {
            "claim_id": "C05",
            "claim_topic": "sensitivity_burden_tradeoff",
            "candidate_claim": (
                "BA-PRPAD's leading sensitivity was accompanied "
                "by the highest common-valid clean-control burden."
            ),
            "status": (
                "supported"
                if (
                    ba_event_time_highest
                    and ba_highest_common_background
                )
                else "not_supported"
            ),
            "evidence": (
                f"BA sensitivity="
                f"{event_time_values['BA-PRPAD']:.6f}; "
                f"BA common-valid burden="
                f"{common_background_values['BA-PRPAD']:.6f}"
            ),
            "recommended_wording": (
                "BA-PRPAD offered the highest observed core "
                "sensitivity, but also the highest clean-control "
                "background alert burden on common-valid rows."
            ),
            "prohibited_or_caution": (
                "Do not claim universal superiority from sensitivity "
                "alone; report the burden trade-off."
            ),
        },
        {
            "claim_id": "C06",
            "claim_topic": "method_dominance",
            "candidate_claim": (
                "ParcelMeanSTD weakly dominated MeanSTD on "
                "event-time sensitivity, boundary triggering and "
                "common-valid clean-control burden."
            ),
            "status": (
                "supported"
                if meanstd_dominated_by_parcel
                else "not_supported"
            ),
            "evidence": (
                "MeanSTD and ParcelMeanSTD had equal observed "
                "event-time sensitivity and zero boundary triggering; "
                "ParcelMeanSTD had lower common-valid background burden."
            ),
            "recommended_wording": (
                "Within the selected primary dimensions, "
                "ParcelMeanSTD matched MeanSTD's sensitivity and "
                "boundary robustness while reducing background burden."
            ),
            "prohibited_or_caution": (
                "This statement is restricted to the selected benchmark "
                "dimensions and does not imply computational or universal dominance."
            ),
        },
        {
            "claim_id": "C07",
            "claim_topic": "paired_significance",
            "candidate_claim": (
                "BA-PRPAD significantly outperformed MedianMAD "
                "for event-any detection after Holm correction."
            ),
            "status": (
                "supported"
                if bool(
                    ba_vs_median_any[
                        "holm_reject_0p05"
                    ]
                )
                and str(
                    ba_vs_median_any[
                        "higher_method"
                    ]
                ) == "BA-PRPAD"
                else "not_supported"
            ),
            "evidence": (
                f"Holm p="
                f"{float(ba_vs_median_any['mcnemar_exact_p_holm']):.6g}; "
                f"higher={ba_vs_median_any['higher_method']}"
            ),
            "recommended_wording": (
                "Report the observed BA-PRPAD and MedianMAD rates "
                "and the endpoint-specific paired Holm-adjusted p-value."
            ),
            "prohibited_or_caution": (
                "Do not claim significant event-any superiority "
                "when the adjusted test does not reject."
            ),
        },
        {
            "claim_id": "C08",
            "claim_topic": "paired_significance",
            "candidate_claim": (
                "BA-PRPAD significantly outperformed IForestTime "
                "for event-any detection after Holm correction."
            ),
            "status": (
                "supported"
                if bool(
                    ba_vs_iforest_any[
                        "holm_reject_0p05"
                    ]
                )
                and str(
                    ba_vs_iforest_any[
                        "higher_method"
                    ]
                ) == "BA-PRPAD"
                else "not_supported"
            ),
            "evidence": (
                f"Holm p="
                f"{float(ba_vs_iforest_any['mcnemar_exact_p_holm']):.6g}; "
                f"higher={ba_vs_iforest_any['higher_method']}"
            ),
            "recommended_wording": (
                "Describe significance only for this paired endpoint "
                "and retain the deterministic-holdout qualification."
            ),
            "prohibited_or_caution": (
                "Do not extend endpoint-specific significance to "
                "all metrics or to a random target population."
            ),
        },
        {
            "claim_id": "C09",
            "claim_topic": "paired_significance",
            "candidate_claim": (
                "BA-PRPAD significantly outperformed MedianMAD "
                "for majority event detection after Holm correction."
            ),
            "status": (
                "supported"
                if bool(
                    ba_vs_median_majority[
                        "holm_reject_0p05"
                    ]
                )
                and str(
                    ba_vs_median_majority[
                        "higher_method"
                    ]
                ) == "BA-PRPAD"
                else "not_supported"
            ),
            "evidence": (
                f"Holm p="
                f"{float(ba_vs_median_majority['mcnemar_exact_p_holm']):.6g}; "
                f"higher={ba_vs_median_majority['higher_method']}"
            ),
            "recommended_wording": (
                "Use endpoint-specific language and provide both "
                "paired counts and Holm-adjusted p-value."
            ),
            "prohibited_or_caution": (
                "Do not replace endpoint-specific evidence with a "
                "generic claim of overall statistical superiority."
            ),
        },
        {
            "claim_id": "C10",
            "claim_topic": "false_positive_language",
            "candidate_claim": (
                "Clean-control alert rate is the method's false-positive rate."
            ),
            "status": "prohibited",
            "evidence": (
                "Clean controls are unmodified real parcels and may "
                "contain naturally occurring anomalies that are not "
                "exhaustively labeled."
            ),
            "recommended_wording": (
                "Use 'clean-control background alert burden' or "
                "'unmodified-copy alert burden'."
            ),
            "prohibited_or_caution": (
                "Do not call this quantity FPR, specificity, or "
                "confirmed false-positive probability."
            ),
        },
    ]

    return pd.DataFrame(
        rows
    )


def main() -> None:
    print("=" * 120)
    print(
        "STAGE 16F — FREEZE FINAL FIVE-METHOD RESULTS "
        "WITH COMMON-VALIDITY ANALYSIS"
    )
    print("=" * 120)
    print(f"Project root   : {PROJECT_ROOT}")
    print(f"Comparison dir : {COMPARISON_DIR}")
    print(f"Output dir     : {OUT_DIR}")
    print(f"Force          : {FORCE}")
    print("=" * 120)

    input_paths = (
        TIME_PATH,
        CASE_PATH,
        METRICS_PATH,
        PRIMARY_PATH,
        UNIT_PATH,
        TRANSITION_PATH,
        PAIRWISE_PATH,
        VALIDITY_PATH,
        COMPARISON_AUDIT_PATH,
    )

    for path in input_paths:
        require_path(
            path
        )

    comparison_audit = load_json(
        COMPARISON_AUDIT_PATH
    )

    if comparison_audit.get(
        "status"
    ) != "passed":
        raise AssertionError(
            "Stage-16e comparison audit did not pass."
        )

    actual_hashes = verify_output_hashes(
        comparison_audit
    )

    final_outputs = (
        PRIMARY_CI_NPY,
        PRIMARY_CI_CSV,
        COMMON_BACKGROUND_NPY,
        COMMON_BACKGROUND_CSV,
        VALIDITY_COVERAGE_NPY,
        VALIDITY_COVERAGE_CSV,
        UNIT_STABILITY_NPY,
        UNIT_STABILITY_CSV,
        PAIRWISE_FINAL_NPY,
        PAIRWISE_FINAL_CSV,
        CLAIMS_NPY,
        CLAIMS_CSV,
        AUDIT_JSON,
    )

    existing = [
        path
        for path in final_outputs
        if path.exists()
    ]

    if existing and not FORCE:
        raise FileExistsError(
            "Stage-16f outputs already exist. Move only these "
            "final freeze files before rerunning:\n"
            + "\n".join(
                str(path)
                for path in existing
            )
        )

    if FORCE:
        for path in existing:
            path.unlink()

    time_table = read_table(
        TIME_PATH
    )
    case_table = read_table(
        CASE_PATH
    )
    metrics = read_table(
        METRICS_PATH
    )
    primary = read_table(
        PRIMARY_PATH
    )
    unit_summary = read_table(
        UNIT_PATH
    )
    transitions = read_table(
        TRANSITION_PATH
    )
    pairwise = read_table(
        PAIRWISE_PATH
    )
    validity = read_table(
        VALIDITY_PATH
    )

    if len(time_table) != (
        EXPECTED_TOTAL_TIME_ROWS
    ):
        raise AssertionError(
            f"Time rows={len(time_table)}, "
            f"expected={EXPECTED_TOTAL_TIME_ROWS}"
        )

    if len(case_table) != (
        EXPECTED_TOTAL_CASE_ROWS
    ):
        raise AssertionError(
            f"Case rows={len(case_table)}, "
            f"expected={EXPECTED_TOTAL_CASE_ROWS}"
        )

    if len(primary) != (
        EXPECTED_PRIMARY_ROWS
    ):
        raise AssertionError(
            f"Primary rows={len(primary)}, "
            f"expected={EXPECTED_PRIMARY_ROWS}"
        )

    if len(unit_summary) != (
        EXPECTED_UNIT_ROWS
    ):
        raise AssertionError(
            f"Unit rows={len(unit_summary)}, "
            f"expected={EXPECTED_UNIT_ROWS}"
        )

    if len(pairwise) != (
        EXPECTED_PAIRWISE_ROWS
    ):
        raise AssertionError(
            f"Pairwise rows={len(pairwise)}, "
            f"expected={EXPECTED_PAIRWISE_ROWS}"
        )

    if len(validity) != (
        EXPECTED_VALIDITY_ROWS
    ):
        raise AssertionError(
            f"Validity rows={len(validity)}, "
            f"expected={EXPECTED_VALIDITY_ROWS}"
        )

    method_sets = {
        "time": set(
            time_table[
                "method"
            ].astype(str).unique()
        ),
        "case": set(
            case_table[
                "method"
            ].astype(str).unique()
        ),
        "primary": set(
            primary[
                "method"
            ].astype(str).unique()
        ),
        "unit": set(
            unit_summary[
                "method"
            ].astype(str).unique()
        ),
        "validity": set(
            validity[
                "method"
            ].astype(str).unique()
        ),
    }

    for label, methods in (
        method_sets.items()
    ):
        if methods != set(
            METHODS
        ):
            raise AssertionError(
                f"{label}: method set differs: {methods}"
            )

    require_columns(
        time_table,
        {
            "method",
            "case_uid",
            "t_index_zero_based",
            "time_column",
            "pilot_case_type",
            "injection_time_gt",
            "parcel_time_gt",
            "clean_parcel_prediction",
            "injected_parcel_prediction",
            "evaluation_time_valid",
        },
        "Stage-16e long time table",
    )

    common_keys = build_common_valid_keys(
        time_table
    )

    common_valid_count = int(
        common_keys[
            "common_valid_all_five_methods"
        ].sum()
    )

    if common_valid_count <= 0:
        raise AssertionError(
            "The five-method common-valid intersection is empty."
        )

    common_background = build_common_background(
        time_table,
        common_keys,
    )

    primary_with_ci = build_primary_with_ci(
        primary,
        common_background,
    )

    validity_coverage = (
        build_validity_coverage(
            validity,
            common_keys,
        )
    )

    unit_stability = build_unit_stability(
        unit_summary
    )

    pairwise_final = normalize_pairwise(
        pairwise
    )

    claims = build_claim_guardrails(
        primary_with_ci,
        common_background,
        pairwise_final,
    )

    positive_gt_invalid_common = (
        time_table.merge(
            common_keys,
            on=[
                "case_uid",
                "t_index_zero_based",
                "time_column",
            ],
            how="left",
            validate="many_to_one",
        )
    )

    positive_parcel_gt_not_common = int(
        (
            positive_gt_invalid_common[
                "parcel_time_gt"
            ].astype(bool)
            & ~positive_gt_invalid_common[
                "common_valid_all_five_methods"
            ].astype(bool)
        ).sum()
    )

    positive_injection_gt_not_common = int(
        (
            positive_gt_invalid_common[
                "injection_time_gt"
            ].astype(bool)
            & ~positive_gt_invalid_common[
                "common_valid_all_five_methods"
            ].astype(bool)
        ).sum()
    )

    if positive_parcel_gt_not_common:
        raise AssertionError(
            "Parcel-positive GT falls outside common-valid rows."
        )

    if positive_injection_gt_not_common:
        raise AssertionError(
            "Injection-positive GT falls outside common-valid rows."
        )

    OUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    save_table(
        primary_with_ci,
        PRIMARY_CI_NPY,
        PRIMARY_CI_CSV,
    )

    save_table(
        common_background,
        COMMON_BACKGROUND_NPY,
        COMMON_BACKGROUND_CSV,
    )

    save_table(
        validity_coverage,
        VALIDITY_COVERAGE_NPY,
        VALIDITY_COVERAGE_CSV,
    )

    save_table(
        unit_stability,
        UNIT_STABILITY_NPY,
        UNIT_STABILITY_CSV,
    )

    save_table(
        pairwise_final,
        PAIRWISE_FINAL_NPY,
        PAIRWISE_FINAL_CSV,
    )

    save_table(
        claims,
        CLAIMS_NPY,
        CLAIMS_CSV,
    )

    audit_payload = {
        "status": "passed",
        "created_at": datetime.now().isoformat(
            timespec="seconds"
        ),
        "project_root": str(
            PROJECT_ROOT
        ),
        "comparison_directory": str(
            COMPARISON_DIR
        ),
        "output_directory": str(
            OUT_DIR
        ),
        "methods": list(
            METHODS
        ),
        "input_hashes_verified_against_stage16e_audit": (
            actual_hashes
        ),
        "counts": {
            "total_time_rows": int(
                len(time_table)
            ),
            "total_case_rows": int(
                len(case_table)
            ),
            "primary_rows": int(
                len(primary_with_ci)
            ),
            "common_background_rows": int(
                len(common_background)
            ),
            "validity_rows": int(
                len(validity_coverage)
            ),
            "unit_stability_rows": int(
                len(unit_stability)
            ),
            "pairwise_rows": int(
                len(pairwise_final)
            ),
            "claim_guardrail_rows": int(
                len(claims)
            ),
        },
        "common_validity": {
            "total_unique_time_keys": int(
                len(common_keys)
            ),
            "common_valid_time_keys": (
                common_valid_count
            ),
            "common_invalid_union_time_keys": int(
                (
                    ~common_keys[
                        "common_valid_all_five_methods"
                    ].astype(bool)
                ).sum()
            ),
            "common_valid_coverage": (
                common_valid_count
                / EXPECTED_TIME_ROWS_PER_METHOD
            ),
            "parcel_positive_gt_outside_common_valid_rows": (
                positive_parcel_gt_not_common
            ),
            "injection_positive_gt_outside_common_valid_rows": (
                positive_injection_gt_not_common
            ),
        },
        "interpretation_rules": {
            "clean_control_rate_name": (
                "background alert burden"
            ),
            "clean_control_is_confirmed_fpr": False,
            "boundary_incremental_trigger_definition": (
                "clean 0 -> injected 1"
            ),
            "persistent_boundary_one_to_one_is_incremental": False,
            "pairwise_tests": (
                "exploratory exact McNemar with endpoint-wise Holm correction"
            ),
            "holdout_is_random_population_sample": False,
        },
        "claim_status_counts": (
            claims[
                "status"
            ].value_counts().to_dict()
        ),
        "output_hashes": {
            "primary_with_ci": sha256_file(
                PRIMARY_CI_NPY
            ),
            "common_background": sha256_file(
                COMMON_BACKGROUND_NPY
            ),
            "validity_coverage": sha256_file(
                VALIDITY_COVERAGE_NPY
            ),
            "unit_stability": sha256_file(
                UNIT_STABILITY_NPY
            ),
            "pairwise_tests": sha256_file(
                PAIRWISE_FINAL_NPY
            ),
            "claim_guardrails": sha256_file(
                CLAIMS_NPY
            ),
        },
        "next_required_step": (
            "Review the frozen numerical tables and claim guardrails. "
            "After review, generate publication-ready tables and figures "
            "without changing detector outputs or benchmark membership."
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
        "STAGE 16F FINAL FIVE-METHOD RESULT FREEZE PASSED"
    )
    print("=" * 120)
    print(
        f"Methods                         : "
        f"{list(METHODS)}"
    )
    print(
        f"Unique time keys                : "
        f"{len(common_keys):,}"
    )
    print(
        f"Common-valid time keys          : "
        f"{common_valid_count:,}"
    )
    print(
        f"Common-invalid union time keys  : "
        f"{int((~common_keys['common_valid_all_five_methods'].astype(bool)).sum()):,}"
    )
    print(
        f"Positive parcel GT outside common valid: "
        f"{positive_parcel_gt_not_common}"
    )
    print(
        f"Positive injection GT outside common valid: "
        f"{positive_injection_gt_not_common}"
    )

    display_columns = [
        "method",
        "event_time_detection_rate__value",
        "event_time_detection_rate__ci95_low",
        "event_time_detection_rate__ci95_high",
        "event_any_detection_rate__value",
        "event_majority_detection_rate__value",
        "conditional_clean_negative_false_trigger_rate__value",
        "common_valid_clean_control_alert_rate",
        "common_valid_clean_background_rank",
        "invalid_time_rows",
    ]

    print(
        "\nFINAL PRIMARY RESULTS WITH COMMON-VALID BACKGROUND"
    )

    print(
        primary_with_ci[
            display_columns
        ].to_string(
            index=False
        )
    )

    print(
        "\nFINAL CLAIM GUARDRAILS"
    )

    print(
        claims[
            [
                "claim_id",
                "claim_topic",
                "status",
                "candidate_claim",
            ]
        ].to_string(
            index=False
        )
    )

    print(
        f"\nPrimary with CI NPY : "
        f"{PRIMARY_CI_NPY}"
    )
    print(
        f"Common burden NPY   : "
        f"{COMMON_BACKGROUND_NPY}"
    )
    print(
        f"Claim guardrails NPY: "
        f"{CLAIMS_NPY}"
    )
    print(
        f"Audit JSON          : "
        f"{AUDIT_JSON}"
    )


if __name__ == "__main__":
    main()
