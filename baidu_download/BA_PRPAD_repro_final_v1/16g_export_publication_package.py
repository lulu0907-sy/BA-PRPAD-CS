# -*- coding: utf-8 -*-
"""Stage 16g: export manuscript-ready tables and figures from frozen results.

This script does not rerun any detector and does not alter any frozen result.
It reads only the passed Stage-16f result-freeze package.

Outputs
-------
output_npy_v1/16_full_benchmark_results_v1/full_benchmark_five_methods/
    publication_package_v1/
        table1_main_performance.csv/.tex
        table2_validity_background.csv/.tex
        table3_unit_stability.csv/.tex
        table4_pairwise_core_event_tests.csv/.tex
        table5_claim_guardrails.csv
        figure1_event_time_sensitivity_ci.png/.pdf
        figure2_sensitivity_background_tradeoff.png/.pdf
        figure3_unit_sensitivity_stability.png/.pdf
        publication_package_audit.json

Interpretation
--------------
- Main sensitivity uses the frozen 192 core cases and 576 core event-times.
- Background burden uses the common-valid time-row intersection.
- Boundary specificity uses clean 0 -> injected 1 transitions.
- Clean-control burden is not a confirmed false-positive rate.
- Pairwise McNemar tests remain exploratory.
"""

from __future__ import annotations

import hashlib
import json
from datetime import datetime
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from npy_table_io import read_table


FORCE = False

METHOD_ORDER = (
    "BA-PRPAD",
    "MedianMAD",
    "IForestTime",
    "MeanSTD",
    "ParcelMeanSTD",
)

METHOD_LABELS = {
    "BA-PRPAD": "BA-PRPAD",
    "MedianMAD": "MedianMAD",
    "IForestTime": "IForestTime",
    "MeanSTD": "MeanSTD",
    "ParcelMeanSTD": "ParcelMeanSTD",
}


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

RESULT_ROOT = (
    PROJECT_ROOT
    / "output_npy_v1"
    / "16_full_benchmark_results_v1"
    / "full_benchmark_five_methods"
)

FREEZE_DIR = (
    RESULT_ROOT
    / "final_result_freeze_v1"
)

PRIMARY_PATH = (
    FREEZE_DIR
    / "final_five_method_primary_with_ci.npy"
)
COMMON_BACKGROUND_PATH = (
    FREEZE_DIR
    / "final_common_validity_background_burden.npy"
)
VALIDITY_PATH = (
    FREEZE_DIR
    / "final_method_validity_and_common_coverage.npy"
)
UNIT_STABILITY_PATH = (
    FREEZE_DIR
    / "final_unit_stability_summary.npy"
)
PAIRWISE_PATH = (
    FREEZE_DIR
    / "final_pairwise_core_event_tests.npy"
)
CLAIMS_PATH = (
    FREEZE_DIR
    / "final_claim_guardrails.npy"
)
FREEZE_AUDIT_PATH = (
    FREEZE_DIR
    / "final_result_freeze_audit.json"
)

UNIT_RAW_PATH = (
    RESULT_ROOT
    / "five_method_comparison"
    / "five_method_full_unit_summary.npy"
)

OUT_DIR = (
    RESULT_ROOT
    / "publication_package_v1"
)

TABLE1_CSV = (
    OUT_DIR
    / "table1_main_performance.csv"
)
TABLE1_TEX = (
    OUT_DIR
    / "table1_main_performance.tex"
)

TABLE2_CSV = (
    OUT_DIR
    / "table2_validity_background.csv"
)
TABLE2_TEX = (
    OUT_DIR
    / "table2_validity_background.tex"
)

TABLE3_CSV = (
    OUT_DIR
    / "table3_unit_stability.csv"
)
TABLE3_TEX = (
    OUT_DIR
    / "table3_unit_stability.tex"
)

TABLE4_CSV = (
    OUT_DIR
    / "table4_pairwise_core_event_tests.csv"
)
TABLE4_TEX = (
    OUT_DIR
    / "table4_pairwise_core_event_tests.tex"
)

TABLE5_CSV = (
    OUT_DIR
    / "table5_claim_guardrails.csv"
)

FIG1_PNG = (
    OUT_DIR
    / "figure1_event_time_sensitivity_ci.png"
)
FIG1_PDF = (
    OUT_DIR
    / "figure1_event_time_sensitivity_ci.pdf"
)

FIG2_PNG = (
    OUT_DIR
    / "figure2_sensitivity_background_tradeoff.png"
)
FIG2_PDF = (
    OUT_DIR
    / "figure2_sensitivity_background_tradeoff.pdf"
)

FIG3_PNG = (
    OUT_DIR
    / "figure3_unit_sensitivity_stability.png"
)
FIG3_PDF = (
    OUT_DIR
    / "figure3_unit_sensitivity_stability.pdf"
)

AUDIT_JSON = (
    OUT_DIR
    / "publication_package_audit.json"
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


def verify_freeze_hashes(
    audit: dict[str, Any],
) -> dict[str, str]:
    expected = audit.get(
        "output_hashes",
        {},
    )

    mapping = {
        "primary_with_ci": PRIMARY_PATH,
        "common_background": COMMON_BACKGROUND_PATH,
        "validity_coverage": VALIDITY_PATH,
        "unit_stability": UNIT_STABILITY_PATH,
        "pairwise_tests": PAIRWISE_PATH,
        "claim_guardrails": CLAIMS_PATH,
    }

    actual: dict[str, str] = {}

    for key, path in mapping.items():
        expected_hash = expected.get(key)

        if not expected_hash:
            raise KeyError(
                f"Freeze audit missing hash: {key}"
            )

        actual_hash = sha256_file(path)
        actual[key] = actual_hash

        if actual_hash != expected_hash:
            raise AssertionError(
                f"Frozen result hash mismatch: {key}\n"
                f"expected={expected_hash}\n"
                f"actual={actual_hash}"
            )

    return actual


def percent(
    values: pd.Series,
    decimals: int = 2,
) -> pd.Series:
    return (
        100.0
        * pd.to_numeric(
            values,
            errors="raise",
        )
    ).round(decimals)


def ci_text(
    value: float,
    low: float,
    high: float,
) -> str:
    return (
        f"{100.0 * value:.2f} "
        f"[{100.0 * low:.2f}, "
        f"{100.0 * high:.2f}]"
    )


def sort_methods(
    frame: pd.DataFrame,
) -> pd.DataFrame:
    output = frame.copy()

    output["method"] = pd.Categorical(
        output["method"],
        categories=METHOD_ORDER,
        ordered=True,
    )

    return output.sort_values(
        "method"
    ).reset_index(drop=True)


def escape_latex_text(
    value: Any,
) -> str:
    text = str(value)

    replacements = {
        "\\": r"\textbackslash{}",
        "&": r"\&",
        "%": r"\%",
        "$": r"\$",
        "#": r"\#",
        "_": r"\_",
        "{": r"\{",
        "}": r"\}",
        "~": r"\textasciitilde{}",
        "^": r"\textasciicircum{}",
    }

    for source, target in replacements.items():
        text = text.replace(
            source,
            target,
        )

    return text


def write_latex_table(
    frame: pd.DataFrame,
    path: Path,
    *,
    caption: str,
    label: str,
    column_format: str | None = None,
) -> None:
    latex_frame = frame.copy()

    for column in latex_frame.columns:
        if latex_frame[column].dtype == object:
            latex_frame[column] = (
                latex_frame[column]
                .map(escape_latex_text)
            )

    latex = latex_frame.to_latex(
        index=False,
        escape=False,
        caption=caption,
        label=label,
        column_format=column_format,
        longtable=False,
        multicolumn=False,
        multicolumn_format="c",
        bold_rows=False,
    )

    path.write_text(
        latex,
        encoding="utf-8",
    )


def build_table1(
    primary: pd.DataFrame,
) -> pd.DataFrame:
    required = {
        "method",
        "event_time_detection_rate__value",
        "event_time_detection_rate__ci95_low",
        "event_time_detection_rate__ci95_high",
        "event_any_detection_rate__value",
        "event_any_detection_rate__ci95_low",
        "event_any_detection_rate__ci95_high",
        "event_majority_detection_rate__value",
        "event_majority_detection_rate__ci95_low",
        "event_majority_detection_rate__ci95_high",
        "conditional_clean_negative_false_trigger_rate__value",
        "common_valid_clean_control_alert_rate",
        "common_valid_clean_control_alert_rate_ci95_low",
        "common_valid_clean_control_alert_rate_ci95_high",
        "invalid_time_rows",
    }

    require_columns(
        primary,
        required,
        "frozen primary results",
    )

    primary = sort_methods(primary)

    rows: list[dict[str, Any]] = []

    for _, row in primary.iterrows():
        rows.append(
            {
                "Method": METHOD_LABELS[
                    str(row["method"])
                ],
                "Core event-time detection, % [95% CI]": (
                    ci_text(
                        float(
                            row[
                                "event_time_detection_rate__value"
                            ]
                        ),
                        float(
                            row[
                                "event_time_detection_rate__ci95_low"
                            ]
                        ),
                        float(
                            row[
                                "event_time_detection_rate__ci95_high"
                            ]
                        ),
                    )
                ),
                "Core event-any detection, % [95% CI]": (
                    ci_text(
                        float(
                            row[
                                "event_any_detection_rate__value"
                            ]
                        ),
                        float(
                            row[
                                "event_any_detection_rate__ci95_low"
                            ]
                        ),
                        float(
                            row[
                                "event_any_detection_rate__ci95_high"
                            ]
                        ),
                    )
                ),
                "Core majority detection, % [95% CI]": (
                    ci_text(
                        float(
                            row[
                                "event_majority_detection_rate__value"
                            ]
                        ),
                        float(
                            row[
                                "event_majority_detection_rate__ci95_low"
                            ]
                        ),
                        float(
                            row[
                                "event_majority_detection_rate__ci95_high"
                            ]
                        ),
                    )
                ),
                "Boundary incremental trigger, %": round(
                    100.0
                    * float(
                        row[
                            "conditional_clean_negative_false_trigger_rate__value"
                        ]
                    ),
                    2,
                ),
                "Common-valid clean-control burden, % [95% CI]": (
                    ci_text(
                        float(
                            row[
                                "common_valid_clean_control_alert_rate"
                            ]
                        ),
                        float(
                            row[
                                "common_valid_clean_control_alert_rate_ci95_low"
                            ]
                        ),
                        float(
                            row[
                                "common_valid_clean_control_alert_rate_ci95_high"
                            ]
                        ),
                    )
                ),
                "Invalid method-time rows": int(
                    row[
                        "invalid_time_rows"
                    ]
                ),
            }
        )

    return pd.DataFrame(rows)


def build_table2(
    validity: pd.DataFrame,
    common_background: pd.DataFrame,
) -> pd.DataFrame:
    merged = validity.merge(
        common_background,
        on="method",
        how="left",
        validate="one_to_one",
    )

    merged = sort_methods(merged)

    output = pd.DataFrame(
        {
            "Method": merged[
                "method"
            ].astype(str),
            "Method-specific evaluable rows": pd.to_numeric(
                merged[
                    "evaluable_time_rows"
                ],
                errors="raise",
            ).astype(np.int64),
            "Method-specific invalid rows": pd.to_numeric(
                merged[
                    "invalid_time_rows"
                ],
                errors="raise",
            ).astype(np.int64),
            "Cases with invalid times": pd.to_numeric(
                merged[
                    "cases_with_invalid_times"
                ],
                errors="raise",
            ).astype(np.int64),
            "Common-valid rows": pd.to_numeric(
                merged[
                    "common_valid_time_rows_all_cases"
                ],
                errors="raise",
            ).astype(np.int64),
            "Common-valid coverage, %": (
                100.0
                * pd.to_numeric(
                    merged[
                        "common_valid_time_rows_all_cases"
                    ],
                    errors="raise",
                )
                / 21333.0
            ).round(2),
            "Common-valid clean-control burden, %": percent(
                merged[
                    "common_valid_clean_control_alert_rate"
                ]
            ),
            "Common-valid all-clean-copy burden, %": percent(
                merged[
                    "common_valid_all_clean_copy_alert_rate"
                ]
            ),
            "Common-valid core non-event burden, %": percent(
                merged[
                    "common_valid_core_non_event_alert_rate"
                ]
            ),
        }
    )

    return output


def build_table3(
    stability: pd.DataFrame,
) -> pd.DataFrame:
    stability = sort_methods(stability)

    return pd.DataFrame(
        {
            "Method": stability[
                "method"
            ].astype(str),
            "Unit mean core event-time detection, %": percent(
                stability[
                    "core_event_time_rate_mean"
                ]
            ),
            "Unit SD, percentage points": (
                100.0
                * pd.to_numeric(
                    stability[
                        "core_event_time_rate_std_population"
                    ],
                    errors="raise",
                )
            ).round(2),
            "Unit minimum, %": percent(
                stability[
                    "core_event_time_rate_min"
                ]
            ),
            "Unit maximum, %": percent(
                stability[
                    "core_event_time_rate_max"
                ]
            ),
            "Unit range, percentage points": (
                100.0
                * pd.to_numeric(
                    stability[
                        "core_event_time_rate_range"
                    ],
                    errors="raise",
                )
            ).round(2),
            "Unit mean clean-control burden, %": percent(
                stability[
                    "clean_control_time_alert_rate_mean"
                ]
            ),
            "Clean-control burden SD, percentage points": (
                100.0
                * pd.to_numeric(
                    stability[
                        "clean_control_time_alert_rate_std_population"
                    ],
                    errors="raise",
                )
            ).round(2),
            "Invalid rows across six units": pd.to_numeric(
                stability[
                    "invalid_time_rows_total"
                ],
                errors="raise",
            ).astype(np.int64),
        }
    )


def build_table4(
    pairwise: pd.DataFrame,
) -> pd.DataFrame:
    endpoint_names = {
        "event_detected_any": "Event-any detection",
        "event_detected_majority": "Majority event detection",
        "event_detected_all": "Complete event detection",
    }

    output = pairwise.copy()

    output["Endpoint"] = (
        output[
            "endpoint"
        ].map(endpoint_names)
    )

    output["Comparison"] = (
        output[
            "method_a"
        ].astype(str)
        + " vs "
        + output[
            "method_b"
        ].astype(str)
    )

    output["Positive counts"] = (
        output[
            "method_a_positive"
        ].astype(str)
        + " vs "
        + output[
            "method_b_positive"
        ].astype(str)
    )

    output["Discordant pairs"] = (
        output[
            "discordant_pairs"
        ].astype(np.int64)
    )

    output["Difference, percentage points"] = (
        pd.to_numeric(
            output[
                "rate_difference_percentage_points_a_minus_b"
            ],
            errors="raise",
        ).round(2)
    )

    output["Raw p"] = (
        pd.to_numeric(
            output[
                "mcnemar_exact_p_raw"
            ],
            errors="raise",
        ).map(
            lambda value: f"{value:.6g}"
        )
    )

    output["Holm-adjusted p"] = (
        pd.to_numeric(
            output[
                "mcnemar_exact_p_holm"
            ],
            errors="raise",
        ).map(
            lambda value: f"{value:.6g}"
        )
    )

    output["Holm significant"] = np.where(
        output[
            "holm_reject_0p05"
        ].astype(bool),
        "Yes",
        "No",
    )

    return output[
        [
            "Endpoint",
            "Comparison",
            "Positive counts",
            "Discordant pairs",
            "Difference, percentage points",
            "Raw p",
            "Holm-adjusted p",
            "Holm significant",
        ]
    ].copy()


def create_figure1(
    primary: pd.DataFrame,
) -> None:
    primary = sort_methods(primary)

    values = pd.to_numeric(
        primary[
            "event_time_detection_rate__value"
        ],
        errors="raise",
    ).to_numpy(
        dtype=np.float64
    )

    lows = pd.to_numeric(
        primary[
            "event_time_detection_rate__ci95_low"
        ],
        errors="raise",
    ).to_numpy(
        dtype=np.float64
    )

    highs = pd.to_numeric(
        primary[
            "event_time_detection_rate__ci95_high"
        ],
        errors="raise",
    ).to_numpy(
        dtype=np.float64
    )

    errors = np.vstack(
        [
            values - lows,
            highs - values,
        ]
    )

    labels = [
        METHOD_LABELS[
            str(method)
        ]
        for method in primary[
            "method"
        ]
    ]

    positions = np.arange(
        len(labels)
    )

    fig, ax = plt.subplots(
        figsize=(9.0, 5.8)
    )

    ax.bar(
        positions,
        100.0 * values,
        yerr=100.0 * errors,
        capsize=4,
        linewidth=1.0,
        edgecolor="black",
    )

    ax.set_xticks(
        positions
    )
    ax.set_xticklabels(
        labels,
        rotation=20,
        ha="right",
    )

    ax.set_ylabel(
        "Core event-time detection rate (%)"
    )
    ax.set_xlabel(
        "Method"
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

    for position, value in zip(
        positions,
        values,
    ):
        ax.text(
            position,
            100.0 * value + 2.0,
            f"{100.0 * value:.1f}",
            ha="center",
            va="bottom",
            fontsize=9,
        )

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
    primary = sort_methods(primary)

    x = pd.to_numeric(
        primary[
            "common_valid_clean_control_alert_rate"
        ],
        errors="raise",
    ).to_numpy(
        dtype=np.float64
    )

    y = pd.to_numeric(
        primary[
            "event_time_detection_rate__value"
        ],
        errors="raise",
    ).to_numpy(
        dtype=np.float64
    )

    y_low = pd.to_numeric(
        primary[
            "event_time_detection_rate__ci95_low"
        ],
        errors="raise",
    ).to_numpy(
        dtype=np.float64
    )

    y_high = pd.to_numeric(
        primary[
            "event_time_detection_rate__ci95_high"
        ],
        errors="raise",
    ).to_numpy(
        dtype=np.float64
    )

    markers = (
        "o",
        "s",
        "^",
        "D",
        "P",
    )

    fig, ax = plt.subplots(
        figsize=(8.2, 6.2)
    )

    for index, method in enumerate(
        primary[
            "method"
        ].astype(str)
    ):
        ax.errorbar(
            100.0 * x[index],
            100.0 * y[index],
            yerr=np.asarray(
                [
                    [
                        100.0
                        * (
                            y[index]
                            - y_low[index]
                        )
                    ],
                    [
                        100.0
                        * (
                            y_high[index]
                            - y[index]
                        )
                    ],
                ]
            ),
            marker=markers[index],
            markersize=8,
            capsize=3,
            linestyle="none",
            label=METHOD_LABELS[
                method
            ],
        )

        ax.annotate(
            METHOD_LABELS[
                method
            ],
            (
                100.0 * x[index],
                100.0 * y[index],
            ),
            xytext=(6, 5),
            textcoords="offset points",
            fontsize=9,
        )

    ax.set_xlabel(
        "Common-valid clean-control background alert burden (%)"
    )
    ax.set_ylabel(
        "Core event-time detection rate (%)"
    )
    ax.grid(
        linestyle="--",
        linewidth=0.6,
        alpha=0.5,
    )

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
    unit_raw: pd.DataFrame,
) -> None:
    require_columns(
        unit_raw,
        {
            "method",
            "experiment_id",
            "core_event_time_detection_rate",
        },
        "raw unit summary",
    )

    unit_raw = unit_raw.copy()

    unit_raw["method"] = pd.Categorical(
        unit_raw[
            "method"
        ],
        categories=METHOD_ORDER,
        ordered=True,
    )

    positions = {
        method: index
        for index, method in enumerate(
            METHOD_ORDER
        )
    }

    fig, ax = plt.subplots(
        figsize=(9.0, 5.8)
    )

    markers = (
        "o",
        "s",
        "^",
        "D",
        "P",
        "X",
    )

    units = sorted(
        unit_raw[
            "experiment_id"
        ].astype(str).unique()
    )

    for unit_index, unit in enumerate(
        units
    ):
        subset = (
            unit_raw[
                unit_raw[
                    "experiment_id"
                ].astype(str).eq(
                    unit
                )
            ]
            .sort_values(
                "method"
            )
        )

        x_values = np.asarray(
            [
                positions[
                    str(method)
                ]
                for method in subset[
                    "method"
                ].astype(str)
            ],
            dtype=np.float64,
        )

        y_values = (
            100.0
            * pd.to_numeric(
                subset[
                    "core_event_time_detection_rate"
                ],
                errors="raise",
            ).to_numpy(
                dtype=np.float64
            )
        )

        ax.plot(
            x_values,
            y_values,
            marker=markers[
                unit_index
                % len(markers)
            ],
            linewidth=1.0,
            label=unit,
        )

    ax.set_xticks(
        np.arange(
            len(METHOD_ORDER)
        )
    )
    ax.set_xticklabels(
        METHOD_ORDER,
        rotation=20,
        ha="right",
    )
    ax.set_ylabel(
        "Unit core event-time detection rate (%)"
    )
    ax.set_xlabel(
        "Method"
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
        title="Year-region unit",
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
        "STAGE 16G — EXPORT MANUSCRIPT-READY TABLES AND FIGURES"
    )
    print("=" * 120)
    print(f"Project root : {PROJECT_ROOT}")
    print(f"Freeze dir   : {FREEZE_DIR}")
    print(f"Output dir   : {OUT_DIR}")
    print(f"Force        : {FORCE}")
    print("=" * 120)

    input_paths = (
        PRIMARY_PATH,
        COMMON_BACKGROUND_PATH,
        VALIDITY_PATH,
        UNIT_STABILITY_PATH,
        PAIRWISE_PATH,
        CLAIMS_PATH,
        FREEZE_AUDIT_PATH,
        UNIT_RAW_PATH,
    )

    for path in input_paths:
        require_path(
            path
        )

    freeze_audit = load_json(
        FREEZE_AUDIT_PATH
    )

    if freeze_audit.get(
        "status"
    ) != "passed":
        raise AssertionError(
            "Stage-16f result freeze audit did not pass."
        )

    verified_hashes = verify_freeze_hashes(
        freeze_audit
    )

    output_paths = (
        TABLE1_CSV,
        TABLE1_TEX,
        TABLE2_CSV,
        TABLE2_TEX,
        TABLE3_CSV,
        TABLE3_TEX,
        TABLE4_CSV,
        TABLE4_TEX,
        TABLE5_CSV,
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
            "Stage-16g outputs already exist. Move only these "
            "publication files before rerunning:\n"
            + "\n".join(
                str(path)
                for path in existing
            )
        )

    if FORCE:
        for path in existing:
            path.unlink()

    primary = read_table(
        PRIMARY_PATH
    )
    common_background = read_table(
        COMMON_BACKGROUND_PATH
    )
    validity = read_table(
        VALIDITY_PATH
    )
    stability = read_table(
        UNIT_STABILITY_PATH
    )
    pairwise = read_table(
        PAIRWISE_PATH
    )
    claims = read_table(
        CLAIMS_PATH
    )
    unit_raw = read_table(
        UNIT_RAW_PATH
    )

    table1 = build_table1(
        primary
    )
    table2 = build_table2(
        validity,
        common_background,
    )
    table3 = build_table3(
        stability
    )
    table4 = build_table4(
        pairwise
    )

    table5 = claims[
        [
            "claim_id",
            "claim_topic",
            "status",
            "candidate_claim",
            "evidence",
            "recommended_wording",
            "prohibited_or_caution",
        ]
    ].copy()

    OUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    table1.to_csv(
        TABLE1_CSV,
        index=False,
        encoding="utf-8-sig",
    )

    write_latex_table(
        table1,
        TABLE1_TEX,
        caption=(
            "Five-method full-benchmark performance. "
            "Background burden uses the common-valid "
            "time-row intersection."
        ),
        label=(
            "tab:five_method_main"
        ),
    )

    table2.to_csv(
        TABLE2_CSV,
        index=False,
        encoding="utf-8-sig",
    )

    write_latex_table(
        table2,
        TABLE2_TEX,
        caption=(
            "Method-specific validity and common-valid "
            "background alert burden."
        ),
        label=(
            "tab:five_method_validity"
        ),
    )

    table3.to_csv(
        TABLE3_CSV,
        index=False,
        encoding="utf-8-sig",
    )

    write_latex_table(
        table3,
        TABLE3_TEX,
        caption=(
            "Stability across the six year-region units."
        ),
        label=(
            "tab:five_method_unit_stability"
        ),
    )

    table4.to_csv(
        TABLE4_CSV,
        index=False,
        encoding="utf-8-sig",
    )

    write_latex_table(
        table4,
        TABLE4_TEX,
        caption=(
            "Exploratory paired exact McNemar tests "
            "for core-event endpoints."
        ),
        label=(
            "tab:five_method_pairwise"
        ),
    )

    table5.to_csv(
        TABLE5_CSV,
        index=False,
        encoding="utf-8-sig",
    )

    create_figure1(
        primary
    )
    create_figure2(
        primary
    )
    create_figure3(
        unit_raw
    )

    audit_payload = {
        "status": "passed",
        "created_at": datetime.now().isoformat(
            timespec="seconds"
        ),
        "project_root": str(
            PROJECT_ROOT
        ),
        "freeze_directory": str(
            FREEZE_DIR
        ),
        "output_directory": str(
            OUT_DIR
        ),
        "freeze_hashes_verified": (
            verified_hashes
        ),
        "counts": {
            "table1_rows": int(
                len(table1)
            ),
            "table2_rows": int(
                len(table2)
            ),
            "table3_rows": int(
                len(table3)
            ),
            "table4_rows": int(
                len(table4)
            ),
            "table5_rows": int(
                len(table5)
            ),
            "figure_count": 3,
        },
        "interpretation_rules": {
            "clean_control_is_confirmed_fpr": False,
            "boundary_incremental_definition": (
                "clean 0 -> injected 1"
            ),
            "common_valid_background_used": True,
            "pairwise_tests_exploratory": True,
            "holdout_is_random_population_sample": False,
        },
        "output_hashes": {
            str(path.name): sha256_file(
                path
            )
            for path in output_paths
            if path != AUDIT_JSON
        },
        "next_required_step": (
            "Review the publication tables and figures. "
            "After numerical approval, insert them into the manuscript "
            "without changing frozen benchmark membership or detector outputs."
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
        "STAGE 16G PUBLICATION PACKAGE EXPORT PASSED"
    )
    print("=" * 120)
    print(
        f"Main table rows      : {len(table1)}"
    )
    print(
        f"Validity table rows  : {len(table2)}"
    )
    print(
        f"Stability table rows : {len(table3)}"
    )
    print(
        f"Pairwise table rows  : {len(table4)}"
    )
    print(
        f"Claim rows           : {len(table5)}"
    )
    print(
        f"Figures              : 3 PNG + 3 PDF"
    )
    print(
        f"Output directory     : {OUT_DIR}"
    )
    print(
        f"Audit JSON           : {AUDIT_JSON}"
    )


if __name__ == "__main__":
    main()
