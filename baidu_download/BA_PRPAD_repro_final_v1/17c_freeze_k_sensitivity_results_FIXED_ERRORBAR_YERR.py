# -*- coding: utf-8 -*-
"""Stage 17c fixed: freeze and interpret independently audited K sensitivity.

Fixes
-----
1. Clips only floating-point roundoff in asymmetric matplotlib error bars.
   For a rate of exactly 1.0, Wilson upper bound can differ from the point
   estimate by approximately -1e-14 after multiplication by 100, which
   matplotlib rejects as a negative yerr.
2. Automatically archives an incomplete final_freeze_v1 directory when the
   previous run stopped before writing the passed audit JSON.

This stage does not rerun BA-PRPAD and does not regenerate the frozen
semisynthetic benchmark. It reads only passed Stage-17a/17b outputs.

Analyses
--------
1. Wilson 95% confidence intervals for principal proportions.
2. Adjacent-K sensitivity-loss versus background-burden reduction.
3. Local stability around the frozen main value K=2.00.
4. Six-unit stability for every K.
5. Exploratory paired exact McNemar tests comparing K=2.00 with every
   alternative K on case-level core-event endpoints.
6. Claim guardrails for manuscript writing.
7. Publication-ready K-sensitivity figures.

Interpretation constraints
--------------------------
- K=2.00 remains the pre-frozen main parameter.
- This stage does not search for or replace the main K.
- Clean-control alert rate is background alert burden, not confirmed FPR.
- Boundary robustness is defined by clean 0 -> injected 1 transitions.
- Pairwise tests are exploratory because the 192 core cases are a
  deterministic stratified holdout rather than a random population sample.
- The observed K curve supports an empirical trade-off interpretation, not a
  claim of a mathematically unique or universally optimal threshold.

Outputs
-------
output_npy_v1/17_k_sensitivity_v1/final_freeze_v1/
    k_sensitivity_primary_with_ci.npy/.csv
    k_sensitivity_adjacent_tradeoff.npy/.csv
    k_sensitivity_local_k2_stability.npy/.csv
    k_sensitivity_unit_stability.npy/.csv
    k_sensitivity_pairwise_k2_tests.npy/.csv
    k_sensitivity_claim_guardrails.npy/.csv
    figure1_k_sensitivity_background.png/.pdf
    figure2_k_tradeoff_curve.png/.pdf
    figure3_k_unit_sensitivity.png/.pdf
    k_sensitivity_final_freeze_audit.json
"""

from __future__ import annotations

import hashlib
import json
import math
import shutil
from datetime import datetime
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import binomtest

from npy_table_io import read_table, save_dataframe_npy


FORCE = False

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
LOCAL_LOWER_K = 1.75
LOCAL_UPPER_K = 2.25

EXPECTED_CASES = 576
EXPECTED_CORE_CASES = 192
EXPECTED_CORE_EVENT_TIMES = 576
EXPECTED_TIME_ROWS = 21333
EXPECTED_VALID_TIME_ROWS = 20693
EXPECTED_INVALID_TIME_ROWS = 640
EXPECTED_OVERALL_ROWS = 7
EXPECTED_UNIT_ROWS = 42
EXPECTED_PAIRWISE_ROWS = 18

EVENT_ENDPOINTS = (
    "event_detected_any",
    "event_detected_majority",
    "event_detected_all",
)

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

RESULT_DIR = (
    PROJECT_ROOT
    / "output_npy_v1"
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
STAGE17A_SUMMARY_PATH = (
    RESULT_DIR
    / "k_sensitivity_overall_summary.npy"
)
STAGE17A_UNIT_PATH = (
    RESULT_DIR
    / "k_sensitivity_unit_summary.npy"
)
STAGE17A_MANIFEST_PATH = (
    RESULT_DIR
    / "k_sensitivity_run_manifest.json"
)

AUDIT_DIR = (
    RESULT_DIR
    / "independent_audit_v1"
)
AUDITED_SUMMARY_PATH = (
    AUDIT_DIR
    / "k_sensitivity_independent_overall_summary.npy"
)
AUDITED_UNIT_PATH = (
    AUDIT_DIR
    / "k_sensitivity_independent_unit_summary.npy"
)
FAILURE_PATH = (
    AUDIT_DIR
    / "k_sensitivity_independent_audit_failures.npy"
)
MONOTONIC_PATH = (
    AUDIT_DIR
    / "k_sensitivity_monotonicity_violations.npy"
)
STAGE17B_AUDIT_PATH = (
    AUDIT_DIR
    / "k_sensitivity_independent_audit.json"
)

OUT_DIR = (
    RESULT_DIR
    / "final_freeze_v1"
)
INCOMPLETE_OUT_ROOT = (
    RESULT_DIR
    / "_incomplete_final_freeze_v1"
)

PRIMARY_NPY = (
    OUT_DIR
    / "k_sensitivity_primary_with_ci.npy"
)
PRIMARY_CSV = (
    OUT_DIR
    / "k_sensitivity_primary_with_ci.csv"
)

ADJACENT_NPY = (
    OUT_DIR
    / "k_sensitivity_adjacent_tradeoff.npy"
)
ADJACENT_CSV = (
    OUT_DIR
    / "k_sensitivity_adjacent_tradeoff.csv"
)

LOCAL_NPY = (
    OUT_DIR
    / "k_sensitivity_local_k2_stability.npy"
)
LOCAL_CSV = (
    OUT_DIR
    / "k_sensitivity_local_k2_stability.csv"
)

UNIT_STABILITY_NPY = (
    OUT_DIR
    / "k_sensitivity_unit_stability.npy"
)
UNIT_STABILITY_CSV = (
    OUT_DIR
    / "k_sensitivity_unit_stability.csv"
)

PAIRWISE_NPY = (
    OUT_DIR
    / "k_sensitivity_pairwise_k2_tests.npy"
)
PAIRWISE_CSV = (
    OUT_DIR
    / "k_sensitivity_pairwise_k2_tests.csv"
)

CLAIMS_NPY = (
    OUT_DIR
    / "k_sensitivity_claim_guardrails.npy"
)
CLAIMS_CSV = (
    OUT_DIR
    / "k_sensitivity_claim_guardrails.csv"
)

FIG1_PNG = (
    OUT_DIR
    / "figure1_k_sensitivity_background.png"
)
FIG1_PDF = (
    OUT_DIR
    / "figure1_k_sensitivity_background.pdf"
)

FIG2_PNG = (
    OUT_DIR
    / "figure2_k_tradeoff_curve.png"
)
FIG2_PDF = (
    OUT_DIR
    / "figure2_k_tradeoff_curve.pdf"
)

FIG3_PNG = (
    OUT_DIR
    / "figure3_k_unit_sensitivity.png"
)
FIG3_PDF = (
    OUT_DIR
    / "figure3_k_unit_sensitivity.pdf"
)

AUDIT_JSON = (
    OUT_DIR
    / "k_sensitivity_final_freeze_audit.json"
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


def archive_incomplete_output_directory() -> Path | None:
    if not OUT_DIR.exists():
        return None

    if AUDIT_JSON.exists():
        return None

    existing_entries = list(
        OUT_DIR.iterdir()
    )

    if not existing_entries:
        OUT_DIR.rmdir()
        return None

    INCOMPLETE_OUT_ROOT.mkdir(
        parents=True,
        exist_ok=True,
    )

    stamp = datetime.now().strftime(
        "%Y%m%d_%H%M%S_%f"
    )

    destination = (
        INCOMPLETE_OUT_ROOT
        / f"final_freeze_v1_{stamp}"
    )

    shutil.move(
        str(OUT_DIR),
        str(destination),
    )

    return destination


def nonnegative_asymmetric_yerr(
    values: np.ndarray,
    lows: np.ndarray,
    highs: np.ndarray,
    *,
    label: str,
    tolerance: float = 1e-9,
) -> np.ndarray:
    values = np.asarray(
        values,
        dtype=np.float64,
    )
    lows = np.asarray(
        lows,
        dtype=np.float64,
    )
    highs = np.asarray(
        highs,
        dtype=np.float64,
    )

    if not (
        values.shape
        == lows.shape
        == highs.shape
    ):
        raise AssertionError(
            f"{label}: point/interval shapes differ."
        )

    lower_error = (
        values
        - lows
    )
    upper_error = (
        highs
        - values
    )

    minimum = float(
        min(
            np.nanmin(
                lower_error
            ),
            np.nanmin(
                upper_error
            ),
        )
    )

    if minimum < (
        -tolerance
    ):
        raise AssertionError(
            f"{label}: confidence interval does not contain "
            f"the point estimate; minimum error={minimum}"
        )

    # Only numerical roundoff is clipped. Materially negative values
    # are rejected above.
    lower_error = np.maximum(
        lower_error,
        0.0,
    )
    upper_error = np.maximum(
        upper_error,
        0.0,
    )

    return np.vstack(
        [
            lower_error,
            upper_error,
        ]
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
    z2 = z * z
    scale = (
        1.0
        + z2
        / denominator
    )

    center = (
        proportion
        + z2
        / (
            2.0
            * denominator
        )
    ) / scale

    half = (
        z
        * math.sqrt(
            proportion
            * (
                1.0
                - proportion
            )
            / denominator
            + z2
            / (
                4.0
                * denominator
                * denominator
            )
        )
        / scale
    )

    return (
        max(
            0.0,
            center - half,
        ),
        min(
            1.0,
            center + half,
        ),
    )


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
            (
                total - rank
            )
            * values[index],
        )
        running = max(
            running,
            candidate,
        )
        adjusted[index] = running

    return adjusted.tolist()


def verify_stage17b_hashes(
    audit: dict[str, Any],
) -> dict[str, str]:
    expected = audit.get(
        "output_hashes",
        {},
    )

    mapping = {
        "failures": FAILURE_PATH,
        "overall_summary": (
            AUDITED_SUMMARY_PATH
        ),
        "unit_summary": (
            AUDITED_UNIT_PATH
        ),
        "monotonicity_violations": (
            MONOTONIC_PATH
        ),
    }

    actual: dict[str, str] = {}

    for key, path in mapping.items():
        expected_hash = expected.get(
            key
        )

        if not expected_hash:
            raise KeyError(
                f"Stage-17b audit missing hash: {key}"
            )

        actual_hash = sha256_file(
            path
        )
        actual[key] = actual_hash

        if actual_hash != expected_hash:
            raise AssertionError(
                f"Stage-17b output hash mismatch: {key}"
            )

    return actual


def add_ci_columns(
    frame: pd.DataFrame,
    *,
    prefix: str,
) -> pd.DataFrame:
    output = frame.copy()

    numerator_column = (
        f"{prefix}_numerator"
    )
    denominator_column = (
        f"{prefix}_denominator"
    )

    intervals = [
        wilson_interval(
            int(numerator),
            int(denominator),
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
        f"{prefix}_ci95_low"
    ] = [
        interval[0]
        for interval in intervals
    ]
    output[
        f"{prefix}_ci95_high"
    ] = [
        interval[1]
        for interval in intervals
    ]

    return output


def build_primary_with_ci(
    summary: pd.DataFrame,
    combined_time: pd.DataFrame,
) -> pd.DataFrame:
    require_columns(
        summary,
        {
            "k",
            "core_event_time_detection_rate",
            "core_event_any_detection_rate",
            "core_event_majority_detection_rate",
            "core_event_complete_detection_rate",
            "boundary_conditional_incremental_trigger_rate",
            "clean_control_background_alert_rate",
            "all_clean_copy_background_alert_rate",
            "reference_evaluable_time_rows",
            "reference_invalid_time_rows",
            "cases_with_invalid_reference_times",
        },
        "audited K summary",
    )

    output = summary.copy().sort_values(
        "k"
    ).reset_index(
        drop=True
    )

    output[
        "is_frozen_main_k"
    ] = np.isclose(
        pd.to_numeric(
            output[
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

    output[
        "core_event_time_detection_numerator"
    ] = np.rint(
        output[
            "core_event_time_detection_rate"
        ]
        * EXPECTED_CORE_EVENT_TIMES
    ).astype(np.int64)
    output[
        "core_event_time_detection_denominator"
    ] = EXPECTED_CORE_EVENT_TIMES

    output[
        "core_event_any_detection_numerator"
    ] = np.rint(
        output[
            "core_event_any_detection_rate"
        ]
        * EXPECTED_CORE_CASES
    ).astype(np.int64)
    output[
        "core_event_any_detection_denominator"
    ] = EXPECTED_CORE_CASES

    output[
        "core_event_majority_detection_numerator"
    ] = np.rint(
        output[
            "core_event_majority_detection_rate"
        ]
        * EXPECTED_CORE_CASES
    ).astype(np.int64)
    output[
        "core_event_majority_detection_denominator"
    ] = EXPECTED_CORE_CASES

    output[
        "core_event_complete_detection_numerator"
    ] = np.rint(
        output[
            "core_event_complete_detection_rate"
        ]
        * EXPECTED_CORE_CASES
    ).astype(np.int64)
    output[
        "core_event_complete_detection_denominator"
    ] = EXPECTED_CORE_CASES

    require_columns(
        combined_time,
        {
            "k",
            "pilot_case_type",
            "reference_time_valid",
            "injected_parcel_prediction",
        },
        "combined K time table",
    )

    clean_numerators: list[int] = []
    clean_denominators: list[int] = []

    for k_value in pd.to_numeric(
        output[
            "k"
        ],
        errors="raise",
    ).to_numpy(
        dtype=np.float64
    ):
        subset = combined_time[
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
            & combined_time[
                "pilot_case_type"
            ].eq(
                "clean_control"
            )
            & combined_time[
                "reference_time_valid"
            ].astype(bool)
        ]

        denominator = int(
            len(subset)
        )
        numerator = int(
            subset[
                "injected_parcel_prediction"
            ].astype(bool).sum()
        )

        if denominator <= 0:
            raise AssertionError(
                f"K={k_value}: no evaluable clean-control time rows."
            )

        observed_rate = safe_ratio(
            numerator,
            denominator,
        )

        summary_rate = float(
            output.loc[
                np.isclose(
                    pd.to_numeric(
                        output[
                            "k"
                        ],
                        errors="raise",
                    ).to_numpy(
                        dtype=np.float64
                    ),
                    k_value,
                    rtol=0.0,
                    atol=1e-12,
                ),
                "clean_control_background_alert_rate",
            ].iloc[0]
        )

        if not np.isclose(
            observed_rate,
            summary_rate,
            rtol=1e-12,
            atol=1e-12,
        ):
            raise AssertionError(
                f"K={k_value}: clean-control rate differs "
                "between the audited summary and combined time table."
            )

        clean_numerators.append(
            numerator
        )
        clean_denominators.append(
            denominator
        )

    output[
        "clean_control_background_alert_numerator"
    ] = np.asarray(
        clean_numerators,
        dtype=np.int64,
    )
    output[
        "clean_control_background_alert_denominator"
    ] = np.asarray(
        clean_denominators,
        dtype=np.int64,
    )

    for prefix in (
        "core_event_time_detection",
        "core_event_any_detection",
        "core_event_majority_detection",
        "core_event_complete_detection",
        "clean_control_background_alert",
    ):
        output = add_ci_columns(
            output,
            prefix=prefix,
        )

    return output


def build_adjacent_tradeoff(
    primary: pd.DataFrame,
) -> pd.DataFrame:
    ordered = primary.sort_values(
        "k"
    ).reset_index(
        drop=True
    )

    rows: list[
        dict[str, Any]
    ] = []

    for index in range(
        len(ordered) - 1
    ):
        lower = ordered.iloc[
            index
        ]
        upper = ordered.iloc[
            index + 1
        ]

        k_lower = float(
            lower[
                "k"
            ]
        )
        k_upper = float(
            upper[
                "k"
            ]
        )
        delta_k = (
            k_upper
            - k_lower
        )

        sensitivity_loss = (
            float(
                lower[
                    "core_event_time_detection_rate"
                ]
            )
            - float(
                upper[
                    "core_event_time_detection_rate"
                ]
            )
        )

        burden_reduction = (
            float(
                lower[
                    "clean_control_background_alert_rate"
                ]
            )
            - float(
                upper[
                    "clean_control_background_alert_rate"
                ]
            )
        )

        all_clean_reduction = (
            float(
                lower[
                    "all_clean_copy_background_alert_rate"
                ]
            )
            - float(
                upper[
                    "all_clean_copy_background_alert_rate"
                ]
            )
        )

        rows.append(
            {
                "k_lower": k_lower,
                "k_upper": k_upper,
                "delta_k": delta_k,
                "contains_main_k_as_lower": bool(
                    np.isclose(
                        k_lower,
                        MAIN_K,
                    )
                ),
                "contains_main_k_as_upper": bool(
                    np.isclose(
                        k_upper,
                        MAIN_K,
                    )
                ),
                "core_event_time_sensitivity_loss": (
                    sensitivity_loss
                ),
                "core_event_time_sensitivity_loss_percentage_points": (
                    100.0
                    * sensitivity_loss
                ),
                "clean_control_burden_reduction": (
                    burden_reduction
                ),
                "clean_control_burden_reduction_percentage_points": (
                    100.0
                    * burden_reduction
                ),
                "all_clean_copy_burden_reduction": (
                    all_clean_reduction
                ),
                "all_clean_copy_burden_reduction_percentage_points": (
                    100.0
                    * all_clean_reduction
                ),
                "sensitivity_loss_per_0p25_k": (
                    sensitivity_loss
                    / delta_k
                    * 0.25
                ),
                "burden_reduction_per_0p25_k": (
                    burden_reduction
                    / delta_k
                    * 0.25
                ),
                "burden_reduction_per_sensitivity_loss": (
                    safe_ratio(
                        burden_reduction,
                        sensitivity_loss,
                    )
                ),
                "interpretation": (
                    "Positive sensitivity loss and burden reduction "
                    "mean that increasing K reduced both detection "
                    "and background alert burden."
                ),
            }
        )

    return pd.DataFrame(
        rows
    )


def build_local_k2_stability(
    primary: pd.DataFrame,
    adjacent: pd.DataFrame,
) -> pd.DataFrame:
    lookup = primary.set_index(
        "k",
        verify_integrity=True,
    )

    for k_value in (
        LOCAL_LOWER_K,
        MAIN_K,
        LOCAL_UPPER_K,
    ):
        if k_value not in lookup.index:
            raise KeyError(
                f"Missing local K value: {k_value}"
            )

    main = lookup.loc[
        MAIN_K
    ]
    lower = lookup.loc[
        LOCAL_LOWER_K
    ]
    upper = lookup.loc[
        LOCAL_UPPER_K
    ]

    lower_interval = adjacent[
        np.isclose(
            adjacent[
                "k_lower"
            ],
            LOCAL_LOWER_K,
        )
        & np.isclose(
            adjacent[
                "k_upper"
            ],
            MAIN_K,
        )
    ]

    upper_interval = adjacent[
        np.isclose(
            adjacent[
                "k_lower"
            ],
            MAIN_K,
        )
        & np.isclose(
            adjacent[
                "k_upper"
            ],
            LOCAL_UPPER_K,
        )
    ]

    if (
        len(lower_interval) != 1
        or len(upper_interval) != 1
    ):
        raise AssertionError(
            "Could not identify local K intervals."
        )

    lower_interval = (
        lower_interval.iloc[0]
    )
    upper_interval = (
        upper_interval.iloc[0]
    )

    sensitivity_drop_below_to_main = (
        float(
            lower[
                "core_event_time_detection_rate"
            ]
        )
        - float(
            main[
                "core_event_time_detection_rate"
            ]
        )
    )

    burden_drop_below_to_main = (
        float(
            lower[
                "clean_control_background_alert_rate"
            ]
        )
        - float(
            main[
                "clean_control_background_alert_rate"
            ]
        )
    )

    sensitivity_drop_main_to_above = (
        float(
            main[
                "core_event_time_detection_rate"
            ]
        )
        - float(
            upper[
                "core_event_time_detection_rate"
            ]
        )
    )

    burden_drop_main_to_above = (
        float(
            main[
                "clean_control_background_alert_rate"
            ]
        )
        - float(
            upper[
                "clean_control_background_alert_rate"
            ]
        )
    )

    acceleration_ratio = safe_ratio(
        sensitivity_drop_main_to_above,
        sensitivity_drop_below_to_main,
    )

    tradeoff_efficiency_ratio = safe_ratio(
        float(
            lower_interval[
                "burden_reduction_per_sensitivity_loss"
            ]
        ),
        float(
            upper_interval[
                "burden_reduction_per_sensitivity_loss"
            ]
        ),
    )

    return pd.DataFrame(
        [
            {
                "main_k": MAIN_K,
                "local_lower_k": (
                    LOCAL_LOWER_K
                ),
                "local_upper_k": (
                    LOCAL_UPPER_K
                ),
                "main_core_event_time_detection_rate": float(
                    main[
                        "core_event_time_detection_rate"
                    ]
                ),
                "main_core_event_any_detection_rate": float(
                    main[
                        "core_event_any_detection_rate"
                    ]
                ),
                "main_core_event_majority_detection_rate": float(
                    main[
                        "core_event_majority_detection_rate"
                    ]
                ),
                "main_clean_control_background_alert_rate": float(
                    main[
                        "clean_control_background_alert_rate"
                    ]
                ),
                "main_boundary_incremental_trigger_rate": float(
                    main[
                        "boundary_conditional_incremental_trigger_rate"
                    ]
                ),
                "lower_to_main_sensitivity_loss": (
                    sensitivity_drop_below_to_main
                ),
                "lower_to_main_sensitivity_loss_percentage_points": (
                    100.0
                    * sensitivity_drop_below_to_main
                ),
                "lower_to_main_burden_reduction": (
                    burden_drop_below_to_main
                ),
                "lower_to_main_burden_reduction_percentage_points": (
                    100.0
                    * burden_drop_below_to_main
                ),
                "main_to_upper_sensitivity_loss": (
                    sensitivity_drop_main_to_above
                ),
                "main_to_upper_sensitivity_loss_percentage_points": (
                    100.0
                    * sensitivity_drop_main_to_above
                ),
                "main_to_upper_burden_reduction": (
                    burden_drop_main_to_above
                ),
                "main_to_upper_burden_reduction_percentage_points": (
                    100.0
                    * burden_drop_main_to_above
                ),
                "sensitivity_loss_acceleration_ratio_after_k2": (
                    acceleration_ratio
                ),
                "burden_reduction_per_sensitivity_loss_below_k2": float(
                    lower_interval[
                        "burden_reduction_per_sensitivity_loss"
                    ]
                ),
                "burden_reduction_per_sensitivity_loss_above_k2": float(
                    upper_interval[
                        "burden_reduction_per_sensitivity_loss"
                    ]
                ),
                "tradeoff_efficiency_ratio_below_vs_above_k2": (
                    tradeoff_efficiency_ratio
                ),
                "boundary_incremental_trigger_zero_for_all_k": bool(
                    np.allclose(
                        primary[
                            "boundary_conditional_incremental_trigger_rate"
                        ].to_numpy(
                            dtype=np.float64
                        ),
                        0.0,
                        atol=0.0,
                        rtol=0.0,
                    )
                ),
                "local_interpretation": (
                    "K=2.00 is retained as the frozen main value. "
                    "The local curve is asymmetric: increasing K "
                    "from 2.00 to 2.25 causes a substantially larger "
                    "sensitivity loss than the decrease from 1.75 to "
                    "2.00, while producing a smaller background-burden "
                    "reduction. This supports an empirical compromise "
                    "interpretation, not a unique optimum claim."
                ),
            }
        ]
    )


def build_unit_stability(
    unit_summary: pd.DataFrame,
) -> pd.DataFrame:
    require_columns(
        unit_summary,
        {
            "k",
            "experiment_id",
            "core_event_time_detection_rate",
            "core_event_any_detected",
            "core_event_majority_detected",
            "boundary_conditional_incremental_trigger_rate",
            "clean_control_background_alert_rate",
            "reference_invalid_time_rows",
        },
        "audited K unit summary",
    )

    rows: list[
        dict[str, Any]
    ] = []

    for k_value in K_VALUES:
        subset = unit_summary[
            np.isclose(
                pd.to_numeric(
                    unit_summary[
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

        if len(subset) != 6:
            raise AssertionError(
                f"K={k_value}: unit rows="
                f"{len(subset)}, expected=6"
            )

        sensitivity = pd.to_numeric(
            subset[
                "core_event_time_detection_rate"
            ],
            errors="raise",
        ).to_numpy(
            dtype=np.float64
        )

        burden = pd.to_numeric(
            subset[
                "clean_control_background_alert_rate"
            ],
            errors="raise",
        ).to_numpy(
            dtype=np.float64
        )

        boundary = pd.to_numeric(
            subset[
                "boundary_conditional_incremental_trigger_rate"
            ],
            errors="raise",
        ).to_numpy(
            dtype=np.float64
        )

        rows.append(
            {
                "k": float(
                    k_value
                ),
                "is_frozen_main_k": bool(
                    np.isclose(
                        k_value,
                        MAIN_K,
                    )
                ),
                "unit_count": int(
                    len(subset)
                ),
                "core_event_time_rate_mean": float(
                    sensitivity.mean()
                ),
                "core_event_time_rate_std_population": float(
                    sensitivity.std(
                        ddof=0
                    )
                ),
                "core_event_time_rate_min": float(
                    sensitivity.min()
                ),
                "core_event_time_rate_max": float(
                    sensitivity.max()
                ),
                "core_event_time_rate_range": float(
                    sensitivity.max()
                    - sensitivity.min()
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
                "clean_control_burden_mean": float(
                    burden.mean()
                ),
                "clean_control_burden_std_population": float(
                    burden.std(
                        ddof=0
                    )
                ),
                "clean_control_burden_min": float(
                    burden.min()
                ),
                "clean_control_burden_max": float(
                    burden.max()
                ),
                "clean_control_burden_range": float(
                    burden.max()
                    - burden.min()
                ),
                "boundary_incremental_rate_mean": float(
                    boundary.mean()
                ),
                "boundary_incremental_rate_max": float(
                    boundary.max()
                ),
                "reference_invalid_time_rows_total": int(
                    subset[
                        "reference_invalid_time_rows"
                    ].sum()
                ),
            }
        )

    return pd.DataFrame(
        rows
    )


def endpoint_array(
    core_cases: pd.DataFrame,
    *,
    k_value: float,
    endpoint: str,
) -> pd.Series:
    subset = core_cases[
        np.isclose(
            pd.to_numeric(
                core_cases[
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
    ][
        [
            "case_uid",
            endpoint,
        ]
    ].copy()

    if len(subset) != EXPECTED_CORE_CASES:
        raise AssertionError(
            f"K={k_value}/{endpoint}: core rows="
            f"{len(subset)}"
        )

    if subset[
        "case_uid"
    ].duplicated().any():
        raise AssertionError(
            f"K={k_value}/{endpoint}: duplicate case UID."
        )

    return (
        subset.set_index(
            "case_uid",
            verify_integrity=True,
        )[
            endpoint
        ].astype(bool)
    )


def build_pairwise_k2_tests(
    case_table: pd.DataFrame,
) -> pd.DataFrame:
    require_columns(
        case_table,
        {
            "k",
            "case_uid",
            "pilot_case_type",
            "injected_event_positive_count",
            "event_time_count",
        },
        "combined K case table",
    )

    core = case_table[
        case_table[
            "pilot_case_type"
        ].eq(
            "core_level_shift"
        )
    ].copy()

    core[
        "event_detected_any"
    ] = (
        core[
            "injected_event_positive_count"
        ] > 0
    )
    core[
        "event_detected_majority"
    ] = (
        core[
            "injected_event_positive_count"
        ]
        >= np.ceil(
            core[
                "event_time_count"
            ]
            / 2.0
        )
    )
    core[
        "event_detected_all"
    ] = (
        core[
            "injected_event_positive_count"
        ]
        == core[
            "event_time_count"
        ]
    )

    rows: list[
        dict[str, Any]
    ] = []

    alternatives = [
        value
        for value in K_VALUES
        if not np.isclose(
            value,
            MAIN_K,
        )
    ]

    for endpoint in EVENT_ENDPOINTS:
        main = endpoint_array(
            core,
            k_value=MAIN_K,
            endpoint=endpoint,
        )

        endpoint_rows: list[
            dict[str, Any]
        ] = []

        for alternative_k in alternatives:
            alternative = endpoint_array(
                core,
                k_value=alternative_k,
                endpoint=endpoint,
            )

            if not main.index.equals(
                alternative.index
            ):
                raise AssertionError(
                    f"{endpoint}/K={alternative_k}: "
                    "paired case order differs."
                )

            main_values = main.to_numpy(
                dtype=bool
            )
            alternative_values = (
                alternative.to_numpy(
                    dtype=bool
                )
            )

            both_positive = int(
                np.sum(
                    main_values
                    & alternative_values
                )
            )
            main_only = int(
                np.sum(
                    main_values
                    & ~alternative_values
                )
            )
            alternative_only = int(
                np.sum(
                    ~main_values
                    & alternative_values
                )
            )
            both_negative = int(
                np.sum(
                    ~main_values
                    & ~alternative_values
                )
            )

            discordant = (
                main_only
                + alternative_only
            )

            p_value = (
                float(
                    binomtest(
                        min(
                            main_only,
                            alternative_only,
                        ),
                        discordant,
                        p=0.5,
                        alternative="two-sided",
                    ).pvalue
                )
                if discordant
                else 1.0
            )

            endpoint_rows.append(
                {
                    "endpoint": endpoint,
                    "main_k": MAIN_K,
                    "alternative_k": float(
                        alternative_k
                    ),
                    "case_count": (
                        EXPECTED_CORE_CASES
                    ),
                    "main_k_positive": int(
                        main_values.sum()
                    ),
                    "alternative_k_positive": int(
                        alternative_values.sum()
                    ),
                    "both_positive": (
                        both_positive
                    ),
                    "main_k_only": (
                        main_only
                    ),
                    "alternative_k_only": (
                        alternative_only
                    ),
                    "both_negative": (
                        both_negative
                    ),
                    "discordant_pairs": (
                        discordant
                    ),
                    "rate_difference_main_minus_alternative": float(
                        main_values.mean()
                        - alternative_values.mean()
                    ),
                    "mcnemar_exact_p_raw": (
                        p_value
                    ),
                }
            )

        adjusted = holm_adjust(
            [
                row[
                    "mcnemar_exact_p_raw"
                ]
                for row in endpoint_rows
            ]
        )

        for row, adjusted_p in zip(
            endpoint_rows,
            adjusted,
        ):
            row[
                "mcnemar_exact_p_holm_within_endpoint"
            ] = float(
                adjusted_p
            )
            row[
                "holm_reject_0p05"
            ] = bool(
                adjusted_p < 0.05
            )
            row[
                "higher_k_result"
            ] = (
                "main_k"
                if row[
                    "main_k_positive"
                ] > row[
                    "alternative_k_positive"
                ]
                else (
                    "alternative_k"
                    if row[
                        "alternative_k_positive"
                    ] > row[
                        "main_k_positive"
                    ]
                    else "tie"
                )
            )
            row[
                "interpretation_scope"
            ] = (
                "Exploratory exact paired McNemar test "
                "on 192 deterministic stratified core cases; "
                "Holm correction applied within endpoint."
            )

        rows.extend(
            endpoint_rows
        )

    output = pd.DataFrame(
        rows
    )

    if len(output) != EXPECTED_PAIRWISE_ROWS:
        raise AssertionError(
            f"Pairwise rows={len(output)}, "
            f"expected={EXPECTED_PAIRWISE_ROWS}"
        )

    return output.sort_values(
        [
            "endpoint",
            "alternative_k",
        ]
    ).reset_index(
        drop=True
    )


def pairwise_row(
    pairwise: pd.DataFrame,
    *,
    endpoint: str,
    alternative_k: float,
) -> pd.Series:
    subset = pairwise[
        pairwise[
            "endpoint"
        ].eq(
            endpoint
        )
        & np.isclose(
            pairwise[
                "alternative_k"
            ],
            alternative_k,
        )
    ]

    if len(subset) != 1:
        raise AssertionError(
            f"Pairwise result not unique: "
            f"{endpoint}, K={alternative_k}"
        )

    return subset.iloc[0]


def build_claim_guardrails(
    primary: pd.DataFrame,
    local: pd.DataFrame,
    pairwise: pd.DataFrame,
) -> pd.DataFrame:
    lookup = primary.set_index(
        "k",
        verify_integrity=True,
    )

    main = lookup.loc[
        MAIN_K
    ]
    lower = lookup.loc[
        LOCAL_LOWER_K
    ]
    upper = lookup.loc[
        LOCAL_UPPER_K
    ]
    local_row = local.iloc[0]

    all_boundary_zero = bool(
        np.allclose(
            primary[
                "boundary_conditional_incremental_trigger_rate"
            ].to_numpy(
                dtype=np.float64
            ),
            0.0,
            atol=0.0,
            rtol=0.0,
        )
    )

    monotonic_sensitivity = bool(
        np.all(
            np.diff(
                primary.sort_values(
                    "k"
                )[
                    "core_event_time_detection_rate"
                ].to_numpy(
                    dtype=np.float64
                )
            )
            <= 1e-12
        )
    )

    monotonic_burden = bool(
        np.all(
            np.diff(
                primary.sort_values(
                    "k"
                )[
                    "clean_control_background_alert_rate"
                ].to_numpy(
                    dtype=np.float64
                )
            )
            <= 1e-12
        )
    )

    k2_vs_225_majority = pairwise_row(
        pairwise,
        endpoint=(
            "event_detected_majority"
        ),
        alternative_k=2.25,
    )

    rows = [
        {
            "claim_id": "K01",
            "claim_topic": "benchmark_reuse",
            "status": "supported",
            "candidate_claim": (
                "The K-sensitivity experiment used the same "
                "frozen 576-case benchmark and did not regenerate "
                "the semisynthetic injections."
            ),
            "evidence": (
                "Stage-17a manifest and Stage-17b independent "
                "audit both record benchmark_regenerated=False; "
                "K=2.00 exactly equals the formal Stage-16b result."
            ),
            "recommended_wording": (
                "All K values were evaluated on the identical "
                "frozen benchmark, with only K varied."
            ),
            "caution": (
                "Do not describe the seven K settings as "
                "independent datasets."
            ),
        },
        {
            "claim_id": "K02",
            "claim_topic": "monotonicity",
            "status": (
                "supported"
                if (
                    monotonic_sensitivity
                    and monotonic_burden
                )
                else "not_supported"
            ),
            "candidate_claim": (
                "Increasing K monotonically reduced both "
                "core-event sensitivity and background alert burden."
            ),
            "evidence": (
                "Stage-17b found zero prediction monotonicity "
                "violations across 4,032 K-case results."
            ),
            "recommended_wording": (
                "Across the tested grid, larger K values "
                "produced a monotonic sensitivity–burden trade-off."
            ),
            "caution": (
                "Monotonicity on the tested grid does not prove "
                "the same behavior for every untested real-valued K."
            ),
        },
        {
            "claim_id": "K03",
            "claim_topic": "boundary_robustness",
            "status": (
                "supported"
                if all_boundary_zero
                else "not_supported"
            ),
            "candidate_claim": (
                "Boundary-only perturbations produced zero "
                "incremental clean 0->injected 1 parcel triggers "
                "for every tested K."
            ),
            "evidence": (
                "Boundary conditional incremental trigger rate "
                "was 0 for all seven K values."
            ),
            "recommended_wording": (
                "Boundary-level robustness was preserved throughout "
                "the tested K range."
            ),
            "caution": (
                "This conclusion is restricted to the frozen "
                "boundary-only perturbation design."
            ),
        },
        {
            "claim_id": "K04",
            "claim_topic": "main_parameter",
            "status": "supported_with_qualification",
            "candidate_claim": (
                "K=2.00 is a defensible empirical compromise "
                "between sensitivity and background alert burden."
            ),
            "evidence": (
                f"K=1.75->2.00 sensitivity loss="
                f"{100.0 * float(local_row['lower_to_main_sensitivity_loss']):.2f} pp, "
                f"burden reduction="
                f"{100.0 * float(local_row['lower_to_main_burden_reduction']):.2f} pp; "
                f"K=2.00->2.25 sensitivity loss="
                f"{100.0 * float(local_row['main_to_upper_sensitivity_loss']):.2f} pp, "
                f"burden reduction="
                f"{100.0 * float(local_row['main_to_upper_burden_reduction']):.2f} pp."
            ),
            "recommended_wording": (
                "The frozen K=2.00 setting lies near an empirical "
                "trade-off knee: increasing K beyond 2.00 caused "
                "a markedly larger sensitivity loss for a smaller "
                "additional burden reduction."
            ),
            "caution": (
                "Do not call K=2.00 mathematically unique, globally "
                "optimal, or selected by post-hoc maximization."
            ),
        },
        {
            "claim_id": "K05",
            "claim_topic": "local_stability",
            "status": "not_supported",
            "candidate_claim": (
                "Performance is nearly unchanged throughout "
                "K=1.75 to K=2.25."
            ),
            "evidence": (
                f"Core event-time detection changed from "
                f"{100.0 * float(lower['core_event_time_detection_rate']):.2f}% "
                f"to {100.0 * float(main['core_event_time_detection_rate']):.2f}% "
                f"to {100.0 * float(upper['core_event_time_detection_rate']):.2f}%."
            ),
            "recommended_wording": (
                "Sensitivity remained high below K=2.00 but declined "
                "substantially at K=2.25; the curve is not a broad plateau."
            ),
            "caution": (
                "Do not use 'insensitive to K' or 'stable across "
                "1.75–2.25' without qualification."
            ),
        },
        {
            "claim_id": "K06",
            "claim_topic": "paired_significance",
            "status": (
                "supported"
                if (
                    bool(
                        k2_vs_225_majority[
                            "holm_reject_0p05"
                        ]
                    )
                    and str(
                        k2_vs_225_majority[
                            "higher_k_result"
                        ]
                    ) == "main_k"
                )
                else "not_supported"
            ),
            "candidate_claim": (
                "K=2.00 significantly outperformed K=2.25 "
                "for majority core-event detection after "
                "endpoint-wise Holm correction."
            ),
            "evidence": (
                f"Holm-adjusted p="
                f"{float(k2_vs_225_majority['mcnemar_exact_p_holm_within_endpoint']):.6g}; "
                f"K=2 positives={int(k2_vs_225_majority['main_k_positive'])}; "
                f"K=2.25 positives={int(k2_vs_225_majority['alternative_k_positive'])}."
            ),
            "recommended_wording": (
                "Use endpoint-specific paired language and report "
                "the adjusted p-value and paired positive counts."
            ),
            "caution": (
                "Do not generalize one endpoint-specific test into "
                "a universal statistical superiority claim."
            ),
        },
        {
            "claim_id": "K07",
            "claim_topic": "background_language",
            "status": "prohibited",
            "candidate_claim": (
                "The clean-control alert rate is a false-positive rate."
            ),
            "evidence": (
                "Clean controls are unmodified real parcels and may "
                "contain naturally occurring unlabeled anomalies."
            ),
            "recommended_wording": (
                "Use 'clean-control background alert burden'."
            ),
            "caution": (
                "Do not call this FPR, specificity, or confirmed "
                "false-positive probability."
            ),
        },
    ]

    return pd.DataFrame(
        rows
    )


def create_figure1(
    primary: pd.DataFrame,
) -> None:
    ordered = primary.sort_values(
        "k"
    )

    k_values = pd.to_numeric(
        ordered[
            "k"
        ],
        errors="raise",
    ).to_numpy(
        dtype=np.float64
    )

    sensitivity = (
        100.0
        * pd.to_numeric(
            ordered[
                "core_event_time_detection_rate"
            ],
            errors="raise",
        ).to_numpy(
            dtype=np.float64
        )
    )

    sensitivity_low = (
        100.0
        * pd.to_numeric(
            ordered[
                "core_event_time_detection_ci95_low"
            ],
            errors="raise",
        ).to_numpy(
            dtype=np.float64
        )
    )

    sensitivity_high = (
        100.0
        * pd.to_numeric(
            ordered[
                "core_event_time_detection_ci95_high"
            ],
            errors="raise",
        ).to_numpy(
            dtype=np.float64
        )
    )

    burden = (
        100.0
        * pd.to_numeric(
            ordered[
                "clean_control_background_alert_rate"
            ],
            errors="raise",
        ).to_numpy(
            dtype=np.float64
        )
    )

    burden_low = (
        100.0
        * pd.to_numeric(
            ordered[
                "clean_control_background_alert_ci95_low"
            ],
            errors="raise",
        ).to_numpy(
            dtype=np.float64
        )
    )

    burden_high = (
        100.0
        * pd.to_numeric(
            ordered[
                "clean_control_background_alert_ci95_high"
            ],
            errors="raise",
        ).to_numpy(
            dtype=np.float64
        )
    )

    fig, ax = plt.subplots(
        figsize=(8.8, 5.8)
    )

    ax.errorbar(
        k_values,
        sensitivity,
        yerr=nonnegative_asymmetric_yerr(
            sensitivity,
            sensitivity_low,
            sensitivity_high,
            label=(
                "core event-time detection Wilson interval"
            ),
        ),
        marker="o",
        capsize=3,
        linewidth=1.5,
        label=(
            "Core event-time detection"
        ),
    )

    ax.errorbar(
        k_values,
        burden,
        yerr=nonnegative_asymmetric_yerr(
            burden,
            burden_low,
            burden_high,
            label=(
                "clean-control background Wilson interval"
            ),
        ),
        marker="s",
        capsize=3,
        linewidth=1.5,
        label=(
            "Clean-control background burden"
        ),
    )

    ax.axvline(
        MAIN_K,
        linestyle="--",
        linewidth=1.0,
        label="Frozen main K=2.00",
    )

    ax.set_xlabel(
        "Threshold multiplier K"
    )
    ax.set_ylabel(
        "Rate (%)"
    )
    ax.set_xticks(
        k_values
    )
    ax.set_ylim(
        0.0,
        105.0,
    )
    ax.grid(
        linestyle="--",
        linewidth=0.6,
        alpha=0.5,
    )
    ax.legend()

    fig.tight_layout()
    fig.savefig(
        FIG1_PNG,
        dpi=600,
        bbox_inches="tight",
    )
    fig.savefig(
        FIG1_PDF,
        bbox_inches="tight",
    )
    plt.close(fig)


def create_figure2(
    primary: pd.DataFrame,
) -> None:
    ordered = primary.sort_values(
        "k"
    )

    x = (
        100.0
        * pd.to_numeric(
            ordered[
                "clean_control_background_alert_rate"
            ],
            errors="raise",
        ).to_numpy(
            dtype=np.float64
        )
    )

    y = (
        100.0
        * pd.to_numeric(
            ordered[
                "core_event_time_detection_rate"
            ],
            errors="raise",
        ).to_numpy(
            dtype=np.float64
        )
    )

    k_values = pd.to_numeric(
        ordered[
            "k"
        ],
        errors="raise",
    ).to_numpy(
        dtype=np.float64
    )

    fig, ax = plt.subplots(
        figsize=(7.6, 6.1)
    )

    ax.plot(
        x,
        y,
        marker="o",
        linewidth=1.3,
    )

    for x_value, y_value, k_value in zip(
        x,
        y,
        k_values,
    ):
        ax.annotate(
            f"K={k_value:g}",
            (
                x_value,
                y_value,
            ),
            xytext=(5, 5),
            textcoords="offset points",
            fontsize=9,
        )

    main_index = int(
        np.flatnonzero(
            np.isclose(
                k_values,
                MAIN_K,
            )
        )[0]
    )

    ax.scatter(
        [
            x[
                main_index
            ]
        ],
        [
            y[
                main_index
            ]
        ],
        s=100,
        marker="D",
        label="Frozen main K=2.00",
    )

    ax.set_xlabel(
        "Clean-control background alert burden (%)"
    )
    ax.set_ylabel(
        "Core event-time detection rate (%)"
    )
    ax.grid(
        linestyle="--",
        linewidth=0.6,
        alpha=0.5,
    )
    ax.legend()

    fig.tight_layout()
    fig.savefig(
        FIG2_PNG,
        dpi=600,
        bbox_inches="tight",
    )
    fig.savefig(
        FIG2_PDF,
        bbox_inches="tight",
    )
    plt.close(fig)


def create_figure3(
    unit_summary: pd.DataFrame,
) -> None:
    fig, ax = plt.subplots(
        figsize=(9.0, 5.8)
    )

    units = sorted(
        unit_summary[
            "experiment_id"
        ].astype(str).unique()
    )

    markers = (
        "o",
        "s",
        "^",
        "D",
        "P",
        "X",
    )

    for index, unit_name in enumerate(
        units
    ):
        subset = unit_summary[
            unit_summary[
                "experiment_id"
            ].astype(str).eq(
                unit_name
            )
        ].sort_values(
            "k"
        )

        ax.plot(
            pd.to_numeric(
                subset[
                    "k"
                ],
                errors="raise",
            ),
            100.0
            * pd.to_numeric(
                subset[
                    "core_event_time_detection_rate"
                ],
                errors="raise",
            ),
            marker=markers[
                index
                % len(markers)
            ],
            linewidth=1.0,
            label=unit_name,
        )

    ax.axvline(
        MAIN_K,
        linestyle="--",
        linewidth=1.0,
        label="Frozen main K=2.00",
    )
    ax.set_xlabel(
        "Threshold multiplier K"
    )
    ax.set_ylabel(
        "Unit core event-time detection rate (%)"
    )
    ax.set_xticks(
        K_VALUES
    )
    ax.set_ylim(
        0.0,
        105.0,
    )
    ax.grid(
        axis="y",
        linestyle="--",
        linewidth=0.6,
        alpha=0.5,
    )
    ax.legend(
        ncol=2,
        fontsize=8,
    )

    fig.tight_layout()
    fig.savefig(
        FIG3_PNG,
        dpi=600,
        bbox_inches="tight",
    )
    fig.savefig(
        FIG3_PDF,
        bbox_inches="tight",
    )
    plt.close(fig)


def main() -> None:
    print("=" * 120)
    print(
        "STAGE 17C — FREEZE AND INTERPRET "
        "INDEPENDENTLY AUDITED K SENSITIVITY"
    )
    print("=" * 120)
    print(f"Project root : {PROJECT_ROOT}")
    print(f"Result dir   : {RESULT_DIR}")
    print(f"Output dir   : {OUT_DIR}")
    print(f"Main K       : {MAIN_K}")
    print(f"Force        : {FORCE}")
    print("=" * 120)

    input_paths = (
        COMBINED_TIME_PATH,
        COMBINED_CASE_PATH,
        STAGE17A_SUMMARY_PATH,
        STAGE17A_UNIT_PATH,
        STAGE17A_MANIFEST_PATH,
        AUDITED_SUMMARY_PATH,
        AUDITED_UNIT_PATH,
        FAILURE_PATH,
        MONOTONIC_PATH,
        STAGE17B_AUDIT_PATH,
    )

    for path in input_paths:
        require_path(
            path
        )

    stage17a_manifest = load_json(
        STAGE17A_MANIFEST_PATH
    )
    stage17b_audit = load_json(
        STAGE17B_AUDIT_PATH
    )

    if stage17a_manifest.get(
        "status"
    ) != "passed":
        raise AssertionError(
            "Stage-17a manifest did not pass."
        )

    if stage17b_audit.get(
        "status"
    ) != "passed":
        raise AssertionError(
            "Stage-17b independent audit did not pass."
        )

    if not bool(
        stage17b_audit.get(
            "verification",
            {},
        ).get(
            "formal_k2_exactly_reused",
            False,
        )
    ):
        raise AssertionError(
            "Stage-17b did not verify exact K=2 reuse."
        )

    if not bool(
        stage17b_audit.get(
            "verification",
            {},
        ).get(
            "prediction_monotonicity_verified",
            False,
        )
    ):
        raise AssertionError(
            "Stage-17b did not verify monotonicity."
        )

    failures = read_table(
        FAILURE_PATH
    )
    monotonicity = read_table(
        MONOTONIC_PATH
    )

    if not failures.empty:
        raise AssertionError(
            "Stage-17b failure table is not empty."
        )

    if not monotonicity.empty:
        raise AssertionError(
            "Stage-17b monotonicity table is not empty."
        )

    verified_hashes = (
        verify_stage17b_hashes(
            stage17b_audit
        )
    )

    archived_incomplete_output = (
        archive_incomplete_output_directory()
    )

    if archived_incomplete_output is not None:
        print(
            "Archived incomplete prior output: "
            f"{archived_incomplete_output}"
        )

    output_paths = (
        PRIMARY_NPY,
        PRIMARY_CSV,
        ADJACENT_NPY,
        ADJACENT_CSV,
        LOCAL_NPY,
        LOCAL_CSV,
        UNIT_STABILITY_NPY,
        UNIT_STABILITY_CSV,
        PAIRWISE_NPY,
        PAIRWISE_CSV,
        CLAIMS_NPY,
        CLAIMS_CSV,
        FIG1_PNG,
        FIG1_PDF,
        FIG2_PNG,
        FIG2_PDF,
        FIG3_PNG,
        FIG3_PDF,
        AUDIT_JSON,
    )

    existing = [
        path
        for path in output_paths
        if path.exists()
    ]

    if existing and not FORCE:
        raise FileExistsError(
            "Stage-17c outputs already exist. "
            "Move only these final-freeze files before rerunning:\n"
            + "\n".join(
                str(path)
                for path in existing
            )
        )

    if FORCE:
        for path in existing:
            path.unlink()

    audited_summary = read_table(
        AUDITED_SUMMARY_PATH
    )
    audited_unit = read_table(
        AUDITED_UNIT_PATH
    )
    combined_time = read_table(
        COMBINED_TIME_PATH
    )
    combined_case = read_table(
        COMBINED_CASE_PATH
    )
    stage17a_summary = read_table(
        STAGE17A_SUMMARY_PATH
    )
    stage17a_unit = read_table(
        STAGE17A_UNIT_PATH
    )

    if len(
        combined_time
    ) != (
        len(
            K_VALUES
        )
        * EXPECTED_TIME_ROWS
    ):
        raise AssertionError(
            f"Combined K time rows={len(combined_time)}, "
            f"expected={len(K_VALUES) * EXPECTED_TIME_ROWS}"
        )

    if len(
        audited_summary
    ) != EXPECTED_OVERALL_ROWS:
        raise AssertionError(
            f"Audited summary rows="
            f"{len(audited_summary)}, expected="
            f"{EXPECTED_OVERALL_ROWS}"
        )

    if len(
        audited_unit
    ) != EXPECTED_UNIT_ROWS:
        raise AssertionError(
            f"Audited unit rows="
            f"{len(audited_unit)}, expected="
            f"{EXPECTED_UNIT_ROWS}"
        )

    if not audited_summary.sort_values(
        "k"
    ).reset_index(
        drop=True
    ).equals(
        stage17a_summary[
            audited_summary.columns
        ].sort_values(
            "k"
        ).reset_index(
            drop=True
        )
    ):
        raise AssertionError(
            "Audited overall summary differs from Stage-17a."
        )

    common_unit_columns = [
        column
        for column in audited_unit.columns
        if column in stage17a_unit.columns
    ]

    if not audited_unit[
        common_unit_columns
    ].sort_values(
        [
            "k",
            "experiment_id",
        ]
    ).reset_index(
        drop=True
    ).equals(
        stage17a_unit[
            common_unit_columns
        ].sort_values(
            [
                "k",
                "experiment_id",
            ]
        ).reset_index(
            drop=True
        )
    ):
        raise AssertionError(
            "Audited unit summary differs from Stage-17a."
        )

    primary = build_primary_with_ci(
        audited_summary,
        combined_time,
    )

    if not primary[
        "reference_evaluable_time_rows"
    ].eq(
        EXPECTED_VALID_TIME_ROWS
    ).all():
        raise AssertionError(
            "Reference-evaluable time rows changed across K."
        )

    if not primary[
        "reference_invalid_time_rows"
    ].eq(
        EXPECTED_INVALID_TIME_ROWS
    ).all():
        raise AssertionError(
            "Reference-invalid time rows changed across K."
        )

    adjacent = build_adjacent_tradeoff(
        primary
    )

    local = build_local_k2_stability(
        primary,
        adjacent,
    )

    unit_stability = build_unit_stability(
        audited_unit
    )

    pairwise = build_pairwise_k2_tests(
        combined_case
    )

    claims = build_claim_guardrails(
        primary,
        local,
        pairwise,
    )

    OUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    save_table(
        primary,
        PRIMARY_NPY,
        PRIMARY_CSV,
    )
    save_table(
        adjacent,
        ADJACENT_NPY,
        ADJACENT_CSV,
    )
    save_table(
        local,
        LOCAL_NPY,
        LOCAL_CSV,
    )
    save_table(
        unit_stability,
        UNIT_STABILITY_NPY,
        UNIT_STABILITY_CSV,
    )
    save_table(
        pairwise,
        PAIRWISE_NPY,
        PAIRWISE_CSV,
    )
    save_table(
        claims,
        CLAIMS_NPY,
        CLAIMS_CSV,
    )

    create_figure1(
        primary
    )
    create_figure2(
        primary
    )
    create_figure3(
        audited_unit
    )

    audit_payload = {
        "status": "passed",
        "created_at": datetime.now().isoformat(
            timespec="seconds"
        ),
        "project_root": str(
            PROJECT_ROOT
        ),
        "stage17a_result_directory": str(
            RESULT_DIR
        ),
        "stage17b_audit_directory": str(
            AUDIT_DIR
        ),
        "output_directory": str(
            OUT_DIR
        ),
        "main_k": MAIN_K,
        "k_values": [
            float(
                value
            )
            for value in K_VALUES
        ],
        "stage17b_hashes_verified": (
            verified_hashes
        ),
        "additional_input_hashes": {
            "combined_time": sha256_file(
                COMBINED_TIME_PATH
            ),
            "combined_case": sha256_file(
                COMBINED_CASE_PATH
            ),
            "stage17a_manifest": sha256_file(
                STAGE17A_MANIFEST_PATH
            ),
        },
        "counts": {
            "primary_rows": int(
                len(primary)
            ),
            "adjacent_interval_rows": int(
                len(adjacent)
            ),
            "local_stability_rows": int(
                len(local)
            ),
            "unit_stability_rows": int(
                len(unit_stability)
            ),
            "pairwise_rows": int(
                len(pairwise)
            ),
            "claim_guardrail_rows": int(
                len(claims)
            ),
            "figure_count": 3,
        },
        "fixed_script_notes": {
            "matplotlib_negative_yerr_roundoff_clipped": True,
            "material_negative_yerr_rejected": True,
            "incomplete_prior_output_archived": (
                str(
                    archived_incomplete_output
                )
                if archived_incomplete_output is not None
                else None
            ),
        },
        "verification": {
            "detector_rerun": False,
            "benchmark_regenerated": False,
            "stage17a_summary_equals_audited_summary": True,
            "stage17a_unit_equals_audited_unit": True,
            "failure_table_empty": True,
            "monotonicity_violation_table_empty": True,
            "formal_k2_exactly_reused": True,
            "reference_validity_constant_across_k": True,
            "boundary_incremental_trigger_zero_all_k": bool(
                local.iloc[0][
                    "boundary_incremental_trigger_zero_for_all_k"
                ]
            ),
        },
        "interpretation": {
            "main_k_reselected_post_hoc": False,
            "main_k_is_mathematically_unique_optimum": False,
            "main_k_description": (
                "pre-frozen empirical sensitivity-background "
                "trade-off compromise"
            ),
            "clean_control_is_confirmed_fpr": False,
            "pairwise_tests": (
                "exploratory exact McNemar with "
                "endpoint-wise Holm correction"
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
                PRIMARY_NPY
            ),
            "adjacent_tradeoff": sha256_file(
                ADJACENT_NPY
            ),
            "local_k2_stability": sha256_file(
                LOCAL_NPY
            ),
            "unit_stability": sha256_file(
                UNIT_STABILITY_NPY
            ),
            "pairwise_tests": sha256_file(
                PAIRWISE_NPY
            ),
            "claim_guardrails": sha256_file(
                CLAIMS_NPY
            ),
            "figure1_png": sha256_file(
                FIG1_PNG
            ),
            "figure1_pdf": sha256_file(
                FIG1_PDF
            ),
            "figure2_png": sha256_file(
                FIG2_PNG
            ),
            "figure2_pdf": sha256_file(
                FIG2_PDF
            ),
            "figure3_png": sha256_file(
                FIG3_PNG
            ),
            "figure3_pdf": sha256_file(
                FIG3_PDF
            ),
        },
        "next_required_step": (
            "Freeze the K-sensitivity result and proceed to the "
            "complete component-ablation experiment on the same "
            "576-case benchmark."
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

    local_row = local.iloc[0]

    print("\n" + "=" * 120)
    print(
        "STAGE 17C K-SENSITIVITY FINAL FREEZE PASSED"
    )
    print("=" * 120)
    print(
        f"K values                         : "
        f"{list(K_VALUES)}"
    )
    print(
        f"Primary rows                     : "
        f"{len(primary)}"
    )
    print(
        f"Adjacent trade-off rows          : "
        f"{len(adjacent)}"
    )
    print(
        f"Unit stability rows              : "
        f"{len(unit_stability)}"
    )
    print(
        f"Pairwise test rows               : "
        f"{len(pairwise)}"
    )
    print(
        f"Claim guardrail rows             : "
        f"{len(claims)}"
    )
    print(
        f"K=1.75 -> 2.00 sensitivity loss : "
        f"{float(local_row['lower_to_main_sensitivity_loss_percentage_points']):.4f} pp"
    )
    print(
        f"K=1.75 -> 2.00 burden reduction : "
        f"{float(local_row['lower_to_main_burden_reduction_percentage_points']):.4f} pp"
    )
    print(
        f"K=2.00 -> 2.25 sensitivity loss : "
        f"{float(local_row['main_to_upper_sensitivity_loss_percentage_points']):.4f} pp"
    )
    print(
        f"K=2.00 -> 2.25 burden reduction : "
        f"{float(local_row['main_to_upper_burden_reduction_percentage_points']):.4f} pp"
    )
    print(
        f"Boundary incremental zero all K : "
        f"{bool(local_row['boundary_incremental_trigger_zero_for_all_k'])}"
    )

    display_columns = [
        "k",
        "core_event_time_detection_rate",
        "core_event_time_detection_ci95_low",
        "core_event_time_detection_ci95_high",
        "core_event_any_detection_rate",
        "core_event_majority_detection_rate",
        "clean_control_background_alert_rate",
        "boundary_conditional_incremental_trigger_rate",
    ]

    print(
        "\nFINAL K-SENSITIVITY PRIMARY TABLE"
    )
    print(
        primary[
            display_columns
        ].to_string(
            index=False
        )
    )

    print(
        "\nK-SENSITIVITY CLAIM GUARDRAILS"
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
        f"\nPrimary NPY : {PRIMARY_NPY}"
    )
    print(
        f"Local NPY   : {LOCAL_NPY}"
    )
    print(
        f"Claims NPY  : {CLAIMS_NPY}"
    )
    print(
        f"Audit JSON  : {AUDIT_JSON}"
    )


if __name__ == "__main__":
    main()
