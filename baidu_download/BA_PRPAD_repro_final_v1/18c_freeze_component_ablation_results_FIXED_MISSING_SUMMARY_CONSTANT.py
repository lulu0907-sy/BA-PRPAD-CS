# -*- coding: utf-8 -*-
"""Stage 18c fixed: freeze independently audited component-ablation results.

Fix
---
Defines the previously omitted ``EXPECTED_SUMMARY_ROWS = 6`` constant used by
the audited-overall-summary row-count preflight. No analysis formula, paired
test, confidence interval, claim rule, figure, or frozen input is changed.

This stage does not rerun any detector and does not modify Stage-18a or
Stage-18b outputs. It reads only the repaired, independently audited six-
variant component-ablation tables.

Analyses
--------
1. Principal component-ablation metrics with Wilson 95% confidence intervals.
2. Common-valid clean-control and all-clean-copy background alert burdens.
3. Effects of every ablation relative to the frozen full method.
4. Six-unit stability.
5. Exploratory paired tests:
   - core event detection fraction: paired Wilcoxon across 192 core cases;
   - core event-any detection: exact McNemar across 192 core cases;
   - core event-majority detection: exact McNemar across 192 core cases;
   - boundary case-any incremental trigger: exact McNemar across 192 cases;
   - clean-control case background rate: paired Wilcoxon across 192 cases.
   Holm correction is applied within each endpoint across five ablations.
6. Manuscript claim guardrails.
7. Publication-ready tables and figures.

Interpretation constraints
--------------------------
- A0 is the frozen complete BA-PRPAD configuration.
- A1 changes only boundary pixel weighting while retaining center-only parcel
  voting. Equality of A0/A1 parcel predictions does not imply that boundary
  weighting has no pixel-level effect.
- Clean-control alert rate is background alert burden, not confirmed FPR.
- The deterministic stratified holdout is not a random population sample.
- Ablations support conclusions only for the tested benchmark, parameter
  values and component substitutions.
- Lower background burden obtained by an ablation is not automatically an
  improvement if event sensitivity also falls.

Outputs
-------
output_npy_v1/18_component_ablation_v1/final_freeze_v1/
    component_ablation_primary_with_ci.npy/.csv/.tex
    component_ablation_effects_vs_full.npy/.csv/.tex
    component_ablation_common_valid_background.npy/.csv/.tex
    component_ablation_pairwise_tests.npy/.csv/.tex
    component_ablation_unit_stability.npy/.csv
    component_ablation_claim_guardrails.npy/.csv
    figure1_component_sensitivity_background.png/.pdf
    figure2_component_tradeoff.png/.pdf
    figure3_boundary_incremental_trigger.png/.pdf
    figure4_unit_sensitivity_stability.png/.pdf
    component_ablation_final_freeze_audit.json
"""

from __future__ import annotations

import hashlib
import json
import math
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import binomtest, wilcoxon

from npy_table_io import read_table, save_dataframe_npy


EXPECTED_CASES = 576
EXPECTED_CASES_PER_TYPE = 192
EXPECTED_EVENT_TIMES = 576
EXPECTED_TIME_KEYS = 21333
EXPECTED_VARIANTS = 6
EXPECTED_CASE_ROWS = 3456
EXPECTED_TIME_ROWS = 127998
EXPECTED_UNIT_ROWS = 36
EXPECTED_SUMMARY_ROWS = 6
EXPECTED_AUDIT_ROWS = 3456
EXPECTED_PAIRWISE_ROWS = 25

Z_95 = 1.959963984540054
MAIN_VARIANT = "A0_full"

VARIANT_ORDER = (
    "A0_full",
    "A1_no_boundary_weight",
    "A2_all_pixel_vote",
    "A3_no_boundary_awareness",
    "A4_meanstd_reference",
    "A5_direct_center_curve",
)

VARIANT_LABELS = {
    "A0_full": "Full BA-PRPAD",
    "A1_no_boundary_weight": "No boundary weight",
    "A2_all_pixel_vote": "All-pixel vote",
    "A3_no_boundary_awareness": "No boundary awareness",
    "A4_meanstd_reference": "Mean/std reference",
    "A5_direct_center_curve": "Direct center curve",
}

ABLATION_COMPONENTS = {
    "A1_no_boundary_weight": "boundary pixel weighting",
    "A2_all_pixel_vote": "center-only parcel voting",
    "A3_no_boundary_awareness": (
        "boundary weighting and center-only voting"
    ),
    "A4_meanstd_reference": "robust median/MAD reference",
    "A5_direct_center_curve": "pixel-to-parcel anomaly-fraction voting",
}

STAGE18A_SCRIPT_NAME = (
    "18a_run_component_ablation_full_benchmark.py"
)
STAGE18A_SCRIPT_SHA256 = (
    "37515f65a2366005b3d3d9e5e1aecd50"
    "c1b1339f731ec79def4e4d23ad204be7"
)

STAGE18B_SCRIPT_NAME = (
    "18b_audit_component_ablation_full_benchmark_"
    "FIXED_BOOLEAN_NORMALIZATION.py"
)
STAGE18B_SCRIPT_SHA256 = (
    "832102d05a6004546e5bf46afde297538"
    "ee41d1df63a68ffee36dc35da9e9d0e"
)

REPAIR_ID = "R18A_A0_CLEAN_CONTROL_MAJORITY_V1"
FORCE = False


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


ROOT = resolve_project_root()
OUTPUT_ROOT = ROOT / "output_npy_v1"

STAGE18A_SCRIPT = ROOT / STAGE18A_SCRIPT_NAME
STAGE18B_SCRIPT = ROOT / STAGE18B_SCRIPT_NAME

RESULT_DIR = (
    OUTPUT_ROOT
    / "18_component_ablation_v1"
)

TIME_PATH = (
    RESULT_DIR
    / "component_ablation_full_time_predictions.npy"
)
CASE_PATH = (
    RESULT_DIR
    / "component_ablation_full_case_diagnostics.npy"
)
RUN_MANIFEST_PATH = (
    RESULT_DIR
    / "component_ablation_run_manifest.json"
)

AUDIT_DIR = (
    RESULT_DIR
    / "independent_audit_v1"
)
AUDIT_DETAIL_PATH = (
    AUDIT_DIR
    / "component_ablation_independent_audit_detail.npy"
)
AUDIT_FAILURE_PATH = (
    AUDIT_DIR
    / "component_ablation_independent_audit_failures.npy"
)
AUDITED_SUMMARY_PATH = (
    AUDIT_DIR
    / "component_ablation_independent_overall_summary.npy"
)
AUDITED_UNIT_PATH = (
    AUDIT_DIR
    / "component_ablation_independent_unit_summary.npy"
)
STRUCTURAL_PATH = (
    AUDIT_DIR
    / "component_ablation_structural_checks.npy"
)
AUDIT_JSON_PATH = (
    AUDIT_DIR
    / "component_ablation_independent_audit.json"
)

OUT_DIR = (
    RESULT_DIR
    / "final_freeze_v1"
)

PRIMARY_NPY = (
    OUT_DIR
    / "component_ablation_primary_with_ci.npy"
)
PRIMARY_CSV = (
    OUT_DIR
    / "component_ablation_primary_with_ci.csv"
)
PRIMARY_TEX = (
    OUT_DIR
    / "component_ablation_primary_with_ci.tex"
)

EFFECT_NPY = (
    OUT_DIR
    / "component_ablation_effects_vs_full.npy"
)
EFFECT_CSV = (
    OUT_DIR
    / "component_ablation_effects_vs_full.csv"
)
EFFECT_TEX = (
    OUT_DIR
    / "component_ablation_effects_vs_full.tex"
)

BACKGROUND_NPY = (
    OUT_DIR
    / "component_ablation_common_valid_background.npy"
)
BACKGROUND_CSV = (
    OUT_DIR
    / "component_ablation_common_valid_background.csv"
)
BACKGROUND_TEX = (
    OUT_DIR
    / "component_ablation_common_valid_background.tex"
)

PAIRWISE_NPY = (
    OUT_DIR
    / "component_ablation_pairwise_tests.npy"
)
PAIRWISE_CSV = (
    OUT_DIR
    / "component_ablation_pairwise_tests.csv"
)
PAIRWISE_TEX = (
    OUT_DIR
    / "component_ablation_pairwise_tests.tex"
)

UNIT_NPY = (
    OUT_DIR
    / "component_ablation_unit_stability.npy"
)
UNIT_CSV = (
    OUT_DIR
    / "component_ablation_unit_stability.csv"
)

CLAIM_NPY = (
    OUT_DIR
    / "component_ablation_claim_guardrails.npy"
)
CLAIM_CSV = (
    OUT_DIR
    / "component_ablation_claim_guardrails.csv"
)

FIG1_PNG = (
    OUT_DIR
    / "figure1_component_sensitivity_background.png"
)
FIG1_PDF = (
    OUT_DIR
    / "figure1_component_sensitivity_background.pdf"
)
FIG2_PNG = (
    OUT_DIR
    / "figure2_component_tradeoff.png"
)
FIG2_PDF = (
    OUT_DIR
    / "figure2_component_tradeoff.pdf"
)
FIG3_PNG = (
    OUT_DIR
    / "figure3_boundary_incremental_trigger.png"
)
FIG3_PDF = (
    OUT_DIR
    / "figure3_boundary_incremental_trigger.pdf"
)
FIG4_PNG = (
    OUT_DIR
    / "figure4_unit_sensitivity_stability.png"
)
FIG4_PDF = (
    OUT_DIR
    / "figure4_unit_sensitivity_stability.pdf"
)

FINAL_AUDIT_JSON = (
    OUT_DIR
    / "component_ablation_final_freeze_audit.json"
)


TRUE_TEXT = {
    "true",
    "t",
    "1",
    "yes",
    "y",
}
FALSE_TEXT = {
    "false",
    "f",
    "0",
    "no",
    "n",
}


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


def parse_bool(
    value: Any,
    *,
    label: str,
) -> bool:
    if isinstance(
        value,
        (
            bool,
            np.bool_,
        ),
    ):
        return bool(value)

    if isinstance(
        value,
        (
            int,
            np.integer,
        ),
    ):
        if int(value) in (
            0,
            1,
        ):
            return bool(
                int(value)
            )

    if isinstance(
        value,
        (
            float,
            np.floating,
        ),
    ):
        if np.isfinite(
            float(value)
        ) and float(value) in (
            0.0,
            1.0,
        ):
            return bool(
                int(
                    float(value)
                )
            )

    if isinstance(
        value,
        str,
    ):
        normalized = (
            value.strip().lower()
        )

        if normalized in TRUE_TEXT:
            return True

        if normalized in FALSE_TEXT:
            return False

    raise ValueError(
        f"{label}: unsupported boolean value {value!r}"
    )


def normalize_bool_column(
    frame: pd.DataFrame,
    column: str,
    *,
    frame_label: str,
) -> None:
    if column not in frame.columns:
        return

    frame[
        column
    ] = np.asarray(
        [
            parse_bool(
                value,
                label=(
                    f"{frame_label}.{column}"
                ),
            )
            for value in frame[
                column
            ].tolist()
        ],
        dtype=np.bool_,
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
    p_values: Iterable[float],
) -> list[float]:
    values = np.asarray(
        list(
            p_values
        ),
        dtype=np.float64,
    )
    order = np.argsort(
        values
    )
    adjusted = np.empty_like(
        values
    )
    running = 0.0
    total = len(
        values
    )

    for rank, index in enumerate(
        order
    ):
        candidate = min(
            1.0,
            (
                total - rank
            )
            * values[
                index
            ],
        )
        running = max(
            running,
            candidate,
        )
        adjusted[
            index
        ] = running

    return adjusted.tolist()


def paired_mcnemar(
    main_values: np.ndarray,
    ablation_values: np.ndarray,
) -> dict[str, Any]:
    main_values = np.asarray(
        main_values,
        dtype=bool,
    )
    ablation_values = np.asarray(
        ablation_values,
        dtype=bool,
    )

    if main_values.shape != (
        ablation_values.shape
    ):
        raise AssertionError(
            "Paired endpoint shapes differ."
        )

    both_positive = int(
        np.sum(
            main_values
            & ablation_values
        )
    )
    main_only = int(
        np.sum(
            main_values
            & ~ablation_values
        )
    )
    ablation_only = int(
        np.sum(
            ~main_values
            & ablation_values
        )
    )
    both_negative = int(
        np.sum(
            ~main_values
            & ~ablation_values
        )
    )
    discordant = (
        main_only
        + ablation_only
    )

    p_value = (
        float(
            binomtest(
                min(
                    main_only,
                    ablation_only,
                ),
                discordant,
                p=0.5,
                alternative="two-sided",
            ).pvalue
        )
        if discordant
        else 1.0
    )

    return {
        "sample_size": int(
            len(
                main_values
            )
        ),
        "main_positive": int(
            main_values.sum()
        ),
        "ablation_positive": int(
            ablation_values.sum()
        ),
        "both_positive": (
            both_positive
        ),
        "main_only": (
            main_only
        ),
        "ablation_only": (
            ablation_only
        ),
        "both_negative": (
            both_negative
        ),
        "discordant_pairs": (
            discordant
        ),
        "effect_main_minus_ablation": float(
            main_values.mean()
            - ablation_values.mean()
        ),
        "p_raw": p_value,
        "test_name": (
            "exact McNemar"
        ),
    }


def paired_wilcoxon(
    main_values: np.ndarray,
    ablation_values: np.ndarray,
) -> dict[str, Any]:
    main_values = np.asarray(
        main_values,
        dtype=np.float64,
    )
    ablation_values = np.asarray(
        ablation_values,
        dtype=np.float64,
    )

    if main_values.shape != (
        ablation_values.shape
    ):
        raise AssertionError(
            "Paired continuous endpoint shapes differ."
        )

    valid = (
        np.isfinite(
            main_values
        )
        & np.isfinite(
            ablation_values
        )
    )
    main_values = main_values[
        valid
    ]
    ablation_values = (
        ablation_values[
            valid
        ]
    )
    difference = (
        main_values
        - ablation_values
    )

    if len(
        difference
    ) == 0:
        raise AssertionError(
            "No paired valid observations."
        )

    if np.allclose(
        difference,
        0.0,
        atol=0.0,
        rtol=0.0,
    ):
        statistic = 0.0
        p_value = 1.0
    else:
        result = wilcoxon(
            main_values,
            ablation_values,
            zero_method="pratt",
            correction=False,
            alternative="two-sided",
            method="auto",
        )
        statistic = float(
            result.statistic
        )
        p_value = float(
            result.pvalue
        )

    return {
        "sample_size": int(
            len(
                difference
            )
        ),
        "main_positive": np.nan,
        "ablation_positive": np.nan,
        "both_positive": np.nan,
        "main_only": np.nan,
        "ablation_only": np.nan,
        "both_negative": np.nan,
        "discordant_pairs": int(
            np.sum(
                difference
                != 0
            )
        ),
        "effect_main_minus_ablation": float(
            difference.mean()
        ),
        "median_paired_difference": float(
            np.median(
                difference
            )
        ),
        "test_statistic": (
            statistic
        ),
        "p_raw": p_value,
        "test_name": (
            "paired Wilcoxon signed-rank"
        ),
    }


def latex_escape(value: Any) -> str:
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

    # Character-by-character replacement avoids recursively escaping
    # braces and backslashes introduced by the LaTeX replacement strings.
    return "".join(
        replacements.get(
            character,
            character,
        )
        for character in text
    )


def write_latex_table(
    frame: pd.DataFrame,
    path: Path,
    *,
    float_digits: int = 4,
) -> None:
    columns = [
        str(
            column
        )
        for column in frame.columns
    ]
    alignment = (
        "l"
        + "r"
        * (
            len(
                columns
            )
            - 1
        )
    )
    lines = [
        r"\begin{tabular}{"
        + alignment
        + "}",
        r"\toprule",
        " & ".join(
            latex_escape(
                column
            )
            for column in columns
        )
        + r" \\",
        r"\midrule",
    ]

    for _, row in (
        frame.iterrows()
    ):
        values: list[
            str
        ] = []

        for column in columns:
            value = row[
                column
            ]

            if pd.isna(
                value
            ):
                formatted = "--"
            elif isinstance(
                value,
                (
                    float,
                    np.floating,
                ),
            ):
                formatted = f"{float(value):.{float_digits}f}"
            else:
                formatted = str(
                    value
                )

            values.append(
                latex_escape(
                    formatted
                )
            )

        lines.append(
            " & ".join(
                values
            )
            + r" \\"
        )

    lines.extend(
        [
            r"\bottomrule",
            r"\end{tabular}",
            "",
        ]
    )
    path.write_text(
        "\n".join(
            lines
        ),
        encoding="utf-8",
    )


def nonnegative_yerr(
    values: np.ndarray,
    lows: np.ndarray,
    highs: np.ndarray,
    *,
    label: str,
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

    lower = (
        values - lows
    )
    upper = (
        highs - values
    )
    minimum = float(
        min(
            np.nanmin(
                lower
            ),
            np.nanmin(
                upper
            ),
        )
    )

    if minimum < (
        -1e-9
    ):
        raise AssertionError(
            f"{label}: interval does not contain estimate; "
            f"minimum error={minimum}"
        )

    return np.vstack(
        [
            np.maximum(
                lower,
                0.0,
            ),
            np.maximum(
                upper,
                0.0,
            ),
        ]
    )


def verify_inputs(
    run_manifest: dict[str, Any],
    audit: dict[str, Any],
) -> None:
    if sha256_file(
        STAGE18A_SCRIPT
    ) != STAGE18A_SCRIPT_SHA256:
        raise AssertionError(
            "Frozen Stage-18a script hash changed."
        )

    if sha256_file(
        STAGE18B_SCRIPT
    ) != STAGE18B_SCRIPT_SHA256:
        raise AssertionError(
            "Passed Stage-18b script hash changed."
        )

    if run_manifest.get(
        "status"
    ) != "passed":
        raise AssertionError(
            "Stage-18a manifest did not pass."
        )

    if audit.get(
        "status"
    ) != "passed":
        raise AssertionError(
            "Stage-18b audit did not pass."
        )

    repair_history = (
        run_manifest.get(
            "repair_history",
            []
        )
    )

    if not any(
        record.get(
            "repair_id"
        ) == REPAIR_ID
        for record in repair_history
    ):
        raise AssertionError(
            "Required A0 clean-control majority repair "
            "is not recorded in the Stage-18a manifest."
        )

    counts = audit.get(
        "counts",
        {}
    )

    expected_counts = {
        "unique_cases": (
            EXPECTED_CASES
        ),
        "variants": (
            EXPECTED_VARIANTS
        ),
        "audited_variant_case_rows": (
            EXPECTED_AUDIT_ROWS
        ),
        "passed_variant_case_rows": (
            EXPECTED_AUDIT_ROWS
        ),
        "failed_variant_case_rows": 0,
        "prediction_masks_audited": (
            EXPECTED_AUDIT_ROWS
        ),
        "combined_time_rows": (
            EXPECTED_TIME_ROWS
        ),
        "overall_summary_rows": (
            EXPECTED_VARIANTS
        ),
        "unit_summary_rows": (
            EXPECTED_UNIT_ROWS
        ),
    }

    for key, expected in (
        expected_counts.items()
    ):
        observed = int(
            counts.get(
                key,
                -1,
            )
        )

        if observed != expected:
            raise AssertionError(
                f"Stage-18b count {key}="
                f"{observed}, expected={expected}"
            )

    verification = audit.get(
        "verification",
        {}
    )

    required_true = (
        "formal_A0_exactly_reused",
        "A0_A1_parcel_results_exactly_equal",
        "meanstd_reference_from_original_stage4",
        "all_positive_gt_valid",
        "all_variant_case_audits_pass",
    )

    for key in required_true:
        if not bool(
            verification.get(
                key,
                False,
            )
        ):
            raise AssertionError(
                f"Stage-18b verification failed: {key}"
            )

    stage18a_hashes = (
        run_manifest.get(
            "output_hashes",
            {}
        )
    )
    current_stage18a = {
        "combined_time": (
            TIME_PATH
        ),
        "combined_case": (
            CASE_PATH
        ),
    }

    for key, path in (
        current_stage18a.items()
    ):
        if sha256_file(
            path
        ) != stage18a_hashes.get(
            key
        ):
            raise AssertionError(
                f"Stage-18a output hash mismatch: {key}"
            )

    audit_hashes = audit.get(
        "output_hashes",
        {}
    )
    audit_mapping = {
        "detail": (
            AUDIT_DETAIL_PATH
        ),
        "failures": (
            AUDIT_FAILURE_PATH
        ),
        "overall_summary": (
            AUDITED_SUMMARY_PATH
        ),
        "unit_summary": (
            AUDITED_UNIT_PATH
        ),
        "structural_checks": (
            STRUCTURAL_PATH
        ),
    }

    for key, path in (
        audit_mapping.items()
    ):
        if sha256_file(
            path
        ) != audit_hashes.get(
            key
        ):
            raise AssertionError(
                f"Stage-18b output hash mismatch: {key}"
            )

    input_hashes = audit.get(
        "input_hashes",
        {}
    )

    if sha256_file(
        TIME_PATH
    ) != input_hashes.get(
        "combined_time"
    ):
        raise AssertionError(
            "Stage-18b combined-time input hash changed."
        )

    if sha256_file(
        CASE_PATH
    ) != input_hashes.get(
        "combined_case"
    ):
        raise AssertionError(
            "Stage-18b combined-case input hash changed."
        )

    if sha256_file(
        RUN_MANIFEST_PATH
    ) != input_hashes.get(
        "stage18a_manifest"
    ):
        raise AssertionError(
            "Stage-18b Stage-18a manifest input hash changed."
        )


def prepare_tables() -> tuple[
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame,
]:
    time_frame = read_table(
        TIME_PATH
    )
    case_frame = read_table(
        CASE_PATH
    )
    audited_summary = read_table(
        AUDITED_SUMMARY_PATH
    )
    audited_unit = read_table(
        AUDITED_UNIT_PATH
    )

    if len(
        time_frame
    ) != EXPECTED_TIME_ROWS:
        raise AssertionError(
            f"Time rows={len(time_frame)}, "
            f"expected={EXPECTED_TIME_ROWS}"
        )

    if len(
        case_frame
    ) != EXPECTED_CASE_ROWS:
        raise AssertionError(
            f"Case rows={len(case_frame)}, "
            f"expected={EXPECTED_CASE_ROWS}"
        )

    if len(
        audited_summary
    ) != EXPECTED_SUMMARY_ROWS:
        raise AssertionError(
            "Audited summary row count differs."
        )

    if len(
        audited_unit
    ) != EXPECTED_UNIT_ROWS:
        raise AssertionError(
            "Audited unit row count differs."
        )

    require_columns(
        time_frame,
        {
            "variant_id",
            "case_uid",
            "experiment_id",
            "pilot_case_type",
            "t_index_zero_based",
            "injection_time_gt",
            "parcel_time_gt",
            "evaluation_time_valid",
            "clean_parcel_prediction",
            "injected_parcel_prediction",
        },
        "component-ablation time table",
    )
    require_columns(
        case_frame,
        {
            "variant_id",
            "case_uid",
            "experiment_id",
            "pilot_case_type",
            "event_time_count",
            "event_detection_fraction",
            "event_detected_any",
            "event_detected_majority",
            "paired_event_zero_to_one",
        },
        "component-ablation case table",
    )

    for column in (
        "injection_time_gt",
        "parcel_time_gt",
        "evaluation_time_valid",
        "clean_parcel_prediction",
        "injected_parcel_prediction",
    ):
        normalize_bool_column(
            time_frame,
            column,
            frame_label="time",
        )

    for column in (
        "event_detected_any",
        "event_detected_majority",
    ):
        normalize_bool_column(
            case_frame,
            column,
            frame_label="case",
        )

    observed_variants = tuple(
        sorted(
            case_frame[
                "variant_id"
            ].astype(str).unique(),
            key=(
                lambda value: (
                    VARIANT_ORDER.index(
                        value
                    )
                    if value in VARIANT_ORDER
                    else 999
                )
            ),
        )
    )

    if observed_variants != (
        VARIANT_ORDER
    ):
        raise AssertionError(
            f"Variant set/order differs: {observed_variants}"
        )

    if time_frame[
        [
            "variant_id",
            "case_uid",
            "t_index_zero_based",
        ]
    ].duplicated().any():
        raise AssertionError(
            "Duplicate variant/time keys."
        )

    if case_frame[
        [
            "variant_id",
            "case_uid",
        ]
    ].duplicated().any():
        raise AssertionError(
            "Duplicate variant/case keys."
        )

    return (
        time_frame,
        case_frame,
        audited_summary,
        audited_unit,
    )


def build_common_valid_wide(
    time_frame: pd.DataFrame,
) -> pd.DataFrame:
    key_columns = [
        "case_uid",
        "experiment_id",
        "pilot_case_type",
        "t_index_zero_based",
        "injection_time_gt",
        "parcel_time_gt",
    ]

    validity = time_frame.pivot(
        index=key_columns,
        columns="variant_id",
        values="evaluation_time_valid",
    )

    clean_predictions = (
        time_frame.pivot(
            index=key_columns,
            columns="variant_id",
            values="clean_parcel_prediction",
        )
    )
    injected_predictions = (
        time_frame.pivot(
            index=key_columns,
            columns="variant_id",
            values="injected_parcel_prediction",
        )
    )

    for variant_id in (
        VARIANT_ORDER
    ):
        if variant_id not in (
            validity.columns
        ):
            raise AssertionError(
                f"Missing validity variant: {variant_id}"
            )

    common_valid = validity[
        list(
            VARIANT_ORDER
        )
    ].astype(bool).all(
        axis=1
    )

    wide = validity.reset_index()[
        key_columns
    ].copy()
    wide[
        "common_valid"
    ] = common_valid.to_numpy(
        dtype=bool
    )

    for variant_id in (
        VARIANT_ORDER
    ):
        wide[
            f"clean__{variant_id}"
        ] = clean_predictions[
            variant_id
        ].to_numpy(
            dtype=bool
        )
        wide[
            f"injected__{variant_id}"
        ] = injected_predictions[
            variant_id
        ].to_numpy(
            dtype=bool
        )

    if len(
        wide
    ) != EXPECTED_TIME_KEYS:
        raise AssertionError(
            f"Unique time keys={len(wide)}, "
            f"expected={EXPECTED_TIME_KEYS}"
        )

    positive_invalid = int(
        (
            (
                wide[
                    "parcel_time_gt"
                ].astype(bool)
                | wide[
                    "injection_time_gt"
                ].astype(bool)
            )
            & ~wide[
                "common_valid"
            ]
        ).sum()
    )

    if positive_invalid:
        raise AssertionError(
            f"Positive GT outside common-valid set="
            f"{positive_invalid}"
        )

    return wide


def add_wilson_columns(
    frame: pd.DataFrame,
    *,
    prefix: str,
) -> pd.DataFrame:
    output = frame.copy()
    intervals = [
        wilson_interval(
            int(
                numerator
            ),
            int(
                denominator
            ),
        )
        for numerator, denominator in zip(
            output[
                f"{prefix}_numerator"
            ],
            output[
                f"{prefix}_denominator"
            ],
        )
    ]
    output[
        f"{prefix}_ci95_low"
    ] = [
        item[
            0
        ]
        for item in intervals
    ]
    output[
        f"{prefix}_ci95_high"
    ] = [
        item[
            1
        ]
        for item in intervals
    ]

    return output


def build_primary(
    audited_summary: pd.DataFrame,
    wide: pd.DataFrame,
) -> pd.DataFrame:
    summary = (
        audited_summary.set_index(
            "variant_id",
            verify_integrity=True,
        )
    )
    rows: list[
        dict[str, Any]
    ] = []

    common = wide[
        wide[
            "common_valid"
        ]
    ]

    core_event = common[
        common[
            "pilot_case_type"
        ].eq(
            "core_level_shift"
        )
        & common[
            "injection_time_gt"
        ].astype(bool)
    ]
    boundary_event = common[
        common[
            "pilot_case_type"
        ].eq(
            "boundary_only"
        )
        & common[
            "injection_time_gt"
        ].astype(bool)
    ]
    clean_control = common[
        common[
            "pilot_case_type"
        ].eq(
            "clean_control"
        )
    ]

    for variant_id in (
        VARIANT_ORDER
    ):
        row = summary.loc[
            variant_id
        ]

        injected_column = (
            f"injected__{variant_id}"
        )
        clean_column = (
            f"clean__{variant_id}"
        )

        event_detected = int(
            core_event[
                injected_column
            ].astype(bool).sum()
        )

        clean_control_alerts = int(
            clean_control[
                injected_column
            ].astype(bool).sum()
        )

        all_clean_alerts = int(
            common[
                clean_column
            ].astype(bool).sum()
        )

        boundary_clean_negative = (
            ~boundary_event[
                clean_column
            ].astype(bool)
        )
        boundary_incremental = (
            boundary_clean_negative
            & boundary_event[
                injected_column
            ].astype(bool)
        )

        core_cases = (
            int(
                row[
                    "core_event_any_detected"
                ]
            )
            if "core_event_any_detected"
            in row.index
            else int(
                round(
                    float(
                        row[
                            "core_event_any_detection_rate"
                        ]
                    )
                    * EXPECTED_CASES_PER_TYPE
                )
            )
        )
        majority_cases = (
            int(
                row[
                    "core_event_majority_detected"
                ]
            )
            if "core_event_majority_detected"
            in row.index
            else int(
                round(
                    float(
                        row[
                            "core_event_majority_detection_rate"
                        ]
                    )
                    * EXPECTED_CASES_PER_TYPE
                )
            )
        )

        rows.append(
            {
                "variant_id": (
                    variant_id
                ),
                "variant_label": (
                    VARIANT_LABELS[
                        variant_id
                    ]
                ),
                "is_full_method": (
                    variant_id
                    == MAIN_VARIANT
                ),
                "core_event_time_detection_numerator": (
                    event_detected
                ),
                "core_event_time_detection_denominator": int(
                    len(
                        core_event
                    )
                ),
                "core_event_time_detection_rate": safe_ratio(
                    event_detected,
                    len(
                        core_event
                    ),
                ),
                "core_event_any_detection_numerator": (
                    core_cases
                ),
                "core_event_any_detection_denominator": (
                    EXPECTED_CASES_PER_TYPE
                ),
                "core_event_any_detection_rate": safe_ratio(
                    core_cases,
                    EXPECTED_CASES_PER_TYPE,
                ),
                "core_event_majority_detection_numerator": (
                    majority_cases
                ),
                "core_event_majority_detection_denominator": (
                    EXPECTED_CASES_PER_TYPE
                ),
                "core_event_majority_detection_rate": safe_ratio(
                    majority_cases,
                    EXPECTED_CASES_PER_TYPE,
                ),
                "boundary_incremental_numerator": int(
                    boundary_incremental.sum()
                ),
                "boundary_incremental_denominator": int(
                    boundary_clean_negative.sum()
                ),
                "boundary_conditional_incremental_trigger_rate": safe_ratio(
                    int(
                        boundary_incremental.sum()
                    ),
                    int(
                        boundary_clean_negative.sum()
                    ),
                ),
                "common_valid_clean_control_alert_numerator": (
                    clean_control_alerts
                ),
                "common_valid_clean_control_alert_denominator": int(
                    len(
                        clean_control
                    )
                ),
                "common_valid_clean_control_background_alert_rate": safe_ratio(
                    clean_control_alerts,
                    len(
                        clean_control
                    ),
                ),
                "common_valid_all_clean_alert_numerator": (
                    all_clean_alerts
                ),
                "common_valid_all_clean_alert_denominator": int(
                    len(
                        common
                    )
                ),
                "common_valid_all_clean_background_alert_rate": safe_ratio(
                    all_clean_alerts,
                    len(
                        common
                    ),
                ),
                "method_valid_time_rows": int(
                    row[
                        "evaluable_time_rows"
                    ]
                ),
                "method_invalid_time_rows": int(
                    row[
                        "invalid_time_rows"
                    ]
                ),
                "cases_with_invalid_times": int(
                    row[
                        "cases_with_invalid_times"
                    ]
                ),
            }
        )

    output = pd.DataFrame(
        rows
    )

    for prefix in (
        "core_event_time_detection",
        "core_event_any_detection",
        "core_event_majority_detection",
        "boundary_incremental",
        "common_valid_clean_control_alert",
        "common_valid_all_clean_alert",
    ):
        output = add_wilson_columns(
            output,
            prefix=prefix,
        )

    return output


def build_background_table(
    primary: pd.DataFrame,
    wide: pd.DataFrame,
) -> pd.DataFrame:
    common_valid_rows = int(
        wide[
            "common_valid"
        ].sum()
    )
    common_invalid_rows = int(
        (
            ~wide[
                "common_valid"
            ]
        ).sum()
    )
    clean_control_rows = int(
        (
            wide[
                "common_valid"
            ]
            & wide[
                "pilot_case_type"
            ].eq(
                "clean_control"
            )
        ).sum()
    )

    output = primary[
        [
            "variant_id",
            "variant_label",
            "method_valid_time_rows",
            "method_invalid_time_rows",
            "common_valid_clean_control_alert_numerator",
            "common_valid_clean_control_alert_denominator",
            "common_valid_clean_control_background_alert_rate",
            "common_valid_clean_control_alert_ci95_low",
            "common_valid_clean_control_alert_ci95_high",
            "common_valid_all_clean_alert_numerator",
            "common_valid_all_clean_alert_denominator",
            "common_valid_all_clean_background_alert_rate",
            "common_valid_all_clean_alert_ci95_low",
            "common_valid_all_clean_alert_ci95_high",
        ]
    ].copy()

    output[
        "common_valid_time_keys"
    ] = common_valid_rows
    output[
        "common_invalid_union_time_keys"
    ] = common_invalid_rows
    output[
        "common_valid_clean_control_time_keys"
    ] = clean_control_rows

    return output


def build_effects(
    primary: pd.DataFrame,
) -> pd.DataFrame:
    lookup = primary.set_index(
        "variant_id",
        verify_integrity=True,
    )
    full = lookup.loc[
        MAIN_VARIANT
    ]
    rows: list[
        dict[str, Any]
    ] = []

    for variant_id in (
        VARIANT_ORDER[
            1:
        ]
    ):
        ablation = lookup.loc[
            variant_id
        ]

        sensitivity_difference = (
            float(
                full[
                    "core_event_time_detection_rate"
                ]
            )
            - float(
                ablation[
                    "core_event_time_detection_rate"
                ]
            )
        )
        any_difference = (
            float(
                full[
                    "core_event_any_detection_rate"
                ]
            )
            - float(
                ablation[
                    "core_event_any_detection_rate"
                ]
            )
        )
        majority_difference = (
            float(
                full[
                    "core_event_majority_detection_rate"
                ]
            )
            - float(
                ablation[
                    "core_event_majority_detection_rate"
                ]
            )
        )
        burden_difference = (
            float(
                full[
                    "common_valid_clean_control_background_alert_rate"
                ]
            )
            - float(
                ablation[
                    "common_valid_clean_control_background_alert_rate"
                ]
            )
        )
        boundary_difference = (
            float(
                full[
                    "boundary_conditional_incremental_trigger_rate"
                ]
            )
            - float(
                ablation[
                    "boundary_conditional_incremental_trigger_rate"
                ]
            )
        )

        if (
            abs(
                sensitivity_difference
            )
            <= 1e-15
            and abs(
                burden_difference
            )
            <= 1e-15
            and abs(
                boundary_difference
            )
            <= 1e-15
        ):
            effect_pattern = (
                "parcel-level neutral under center-only voting"
            )
        elif (
            sensitivity_difference
            > 0
            and burden_difference
            > 0
        ):
            effect_pattern = (
                "full method gains sensitivity with higher background burden"
            )
        elif (
            sensitivity_difference
            > 0
            and burden_difference
            <= 0
        ):
            effect_pattern = (
                "full method gains sensitivity without higher background burden"
            )
        elif (
            sensitivity_difference
            <= 0
            and burden_difference
            > 0
        ):
            effect_pattern = (
                "ablation lowers burden without observed sensitivity loss"
            )
        else:
            effect_pattern = (
                "mixed or negligible effect"
            )

        rows.append(
            {
                "ablation_variant_id": (
                    variant_id
                ),
                "ablation_label": (
                    VARIANT_LABELS[
                        variant_id
                    ]
                ),
                "tested_component": (
                    ABLATION_COMPONENTS[
                        variant_id
                    ]
                ),
                "full_minus_ablation_core_event_time_rate": (
                    sensitivity_difference
                ),
                "full_minus_ablation_core_event_time_percentage_points": (
                    100.0
                    * sensitivity_difference
                ),
                "full_minus_ablation_event_any_rate": (
                    any_difference
                ),
                "full_minus_ablation_event_any_percentage_points": (
                    100.0
                    * any_difference
                ),
                "full_minus_ablation_event_majority_rate": (
                    majority_difference
                ),
                "full_minus_ablation_event_majority_percentage_points": (
                    100.0
                    * majority_difference
                ),
                "full_minus_ablation_clean_control_burden": (
                    burden_difference
                ),
                "full_minus_ablation_clean_control_burden_percentage_points": (
                    100.0
                    * burden_difference
                ),
                "full_minus_ablation_boundary_incremental_rate": (
                    boundary_difference
                ),
                "full_minus_ablation_boundary_incremental_percentage_points": (
                    100.0
                    * boundary_difference
                ),
                "effect_pattern": (
                    effect_pattern
                ),
            }
        )

    return pd.DataFrame(
        rows
    )


def case_series(
    case_frame: pd.DataFrame,
    *,
    variant_id: str,
    case_type: str,
    column: str,
) -> pd.Series:
    subset = case_frame[
        case_frame[
            "variant_id"
        ].eq(
            variant_id
        )
        & case_frame[
            "pilot_case_type"
        ].eq(
            case_type
        )
    ][
        [
            "case_uid",
            column,
        ]
    ].copy()

    if len(
        subset
    ) != EXPECTED_CASES_PER_TYPE:
        raise AssertionError(
            f"{variant_id}/{case_type}/{column}: "
            f"rows={len(subset)}"
        )

    if subset[
        "case_uid"
    ].duplicated().any():
        raise AssertionError(
            "Duplicate case series key."
        )

    return subset.set_index(
        "case_uid",
        verify_integrity=True,
    )[
        column
    ]


def common_case_rates(
    wide: pd.DataFrame,
    *,
    variant_id: str,
    case_type: str,
    prediction_kind: str,
    event_only: bool,
) -> pd.Series:
    subset = wide[
        wide[
            "common_valid"
        ]
        & wide[
            "pilot_case_type"
        ].eq(
            case_type
        )
    ].copy()

    if event_only:
        subset = subset[
            subset[
                "injection_time_gt"
            ].astype(bool)
        ]

    column = (
        f"{prediction_kind}__"
        f"{variant_id}"
    )

    rates = subset.groupby(
        "case_uid"
    )[
        column
    ].mean()

    if len(
        rates
    ) != EXPECTED_CASES_PER_TYPE:
        raise AssertionError(
            f"{variant_id}/{case_type} case rates="
            f"{len(rates)}"
        )

    return rates.sort_index()


def build_pairwise_tests(
    case_frame: pd.DataFrame,
    wide: pd.DataFrame,
) -> pd.DataFrame:
    rows: list[
        dict[str, Any]
    ] = []

    for ablation_id in (
        VARIANT_ORDER[
            1:
        ]
    ):
        main_fraction = common_case_rates(
            wide,
            variant_id=MAIN_VARIANT,
            case_type="core_level_shift",
            prediction_kind="injected",
            event_only=True,
        )
        ablation_fraction = (
            common_case_rates(
                wide,
                variant_id=ablation_id,
                case_type="core_level_shift",
                prediction_kind="injected",
                event_only=True,
            )
        )

        if not main_fraction.index.equals(
            ablation_fraction.index
        ):
            raise AssertionError(
                "Core event fraction case keys differ."
            )

        result = paired_wilcoxon(
            main_fraction.to_numpy(
                dtype=np.float64
            ),
            ablation_fraction.to_numpy(
                dtype=np.float64
            ),
        )
        rows.append(
            {
                "endpoint": (
                    "core_event_detection_fraction"
                ),
                "endpoint_level": (
                    "192 paired core cases"
                ),
                "main_variant_id": (
                    MAIN_VARIANT
                ),
                "ablation_variant_id": (
                    ablation_id
                ),
                **result,
            }
        )

        for endpoint, column in (
            (
                "core_event_any",
                "event_detected_any",
            ),
            (
                "core_event_majority",
                "event_detected_majority",
            ),
        ):
            main_series = case_series(
                case_frame,
                variant_id=(
                    MAIN_VARIANT
                ),
                case_type=(
                    "core_level_shift"
                ),
                column=column,
            ).astype(bool).sort_index()
            ablation_series = case_series(
                case_frame,
                variant_id=(
                    ablation_id
                ),
                case_type=(
                    "core_level_shift"
                ),
                column=column,
            ).astype(bool).sort_index()

            if not main_series.index.equals(
                ablation_series.index
            ):
                raise AssertionError(
                    f"{endpoint}: case keys differ."
                )

            result = paired_mcnemar(
                main_series.to_numpy(
                    dtype=bool
                ),
                ablation_series.to_numpy(
                    dtype=bool
                ),
            )
            rows.append(
                {
                    "endpoint": (
                        endpoint
                    ),
                    "endpoint_level": (
                        "192 paired core cases"
                    ),
                    "main_variant_id": (
                        MAIN_VARIANT
                    ),
                    "ablation_variant_id": (
                        ablation_id
                    ),
                    "median_paired_difference": np.nan,
                    "test_statistic": np.nan,
                    **result,
                }
            )

        main_boundary = (
            case_series(
                case_frame,
                variant_id=(
                    MAIN_VARIANT
                ),
                case_type=(
                    "boundary_only"
                ),
                column=(
                    "paired_event_zero_to_one"
                ),
            )
            .gt(0)
            .sort_index()
        )
        ablation_boundary = (
            case_series(
                case_frame,
                variant_id=(
                    ablation_id
                ),
                case_type=(
                    "boundary_only"
                ),
                column=(
                    "paired_event_zero_to_one"
                ),
            )
            .gt(0)
            .sort_index()
        )

        if not main_boundary.index.equals(
            ablation_boundary.index
        ):
            raise AssertionError(
                "Boundary case keys differ."
            )

        result = paired_mcnemar(
            main_boundary.to_numpy(
                dtype=bool
            ),
            ablation_boundary.to_numpy(
                dtype=bool
            ),
        )
        rows.append(
            {
                "endpoint": (
                    "boundary_case_any_incremental_trigger"
                ),
                "endpoint_level": (
                    "192 paired boundary cases"
                ),
                "main_variant_id": (
                    MAIN_VARIANT
                ),
                "ablation_variant_id": (
                    ablation_id
                ),
                "median_paired_difference": np.nan,
                "test_statistic": np.nan,
                **result,
            }
        )

        main_clean_rate = (
            common_case_rates(
                wide,
                variant_id=(
                    MAIN_VARIANT
                ),
                case_type=(
                    "clean_control"
                ),
                prediction_kind=(
                    "injected"
                ),
                event_only=False,
            )
        )
        ablation_clean_rate = (
            common_case_rates(
                wide,
                variant_id=(
                    ablation_id
                ),
                case_type=(
                    "clean_control"
                ),
                prediction_kind=(
                    "injected"
                ),
                event_only=False,
            )
        )

        if not main_clean_rate.index.equals(
            ablation_clean_rate.index
        ):
            raise AssertionError(
                "Clean-control case keys differ."
            )

        result = paired_wilcoxon(
            main_clean_rate.to_numpy(
                dtype=np.float64
            ),
            ablation_clean_rate.to_numpy(
                dtype=np.float64
            ),
        )
        rows.append(
            {
                "endpoint": (
                    "clean_control_case_background_rate"
                ),
                "endpoint_level": (
                    "192 paired clean-control cases"
                ),
                "main_variant_id": (
                    MAIN_VARIANT
                ),
                "ablation_variant_id": (
                    ablation_id
                ),
                **result,
            }
        )

    output = pd.DataFrame(
        rows
    )

    if len(
        output
    ) != EXPECTED_PAIRWISE_ROWS:
        raise AssertionError(
            f"Pairwise rows={len(output)}, "
            f"expected={EXPECTED_PAIRWISE_ROWS}"
        )

    output[
        "p_holm_within_endpoint"
    ] = np.nan
    output[
        "holm_reject_0p05"
    ] = False

    for endpoint, indices in (
        output.groupby(
            "endpoint"
        ).groups.items()
    ):
        index_list = list(
            indices
        )
        adjusted = holm_adjust(
            output.loc[
                index_list,
                "p_raw",
            ].to_numpy(
                dtype=np.float64
            )
        )
        output.loc[
            index_list,
            "p_holm_within_endpoint",
        ] = adjusted
        output.loc[
            index_list,
            "holm_reject_0p05",
        ] = (
            np.asarray(
                adjusted
            )
            < 0.05
        )

    output[
        "direction"
    ] = np.where(
        output[
            "effect_main_minus_ablation"
        ] > 0,
        "full_higher",
        np.where(
            output[
                "effect_main_minus_ablation"
            ] < 0,
            "ablation_higher",
            "tie",
        ),
    )
    output[
        "interpretation_scope"
    ] = (
        "Exploratory paired analysis on a deterministic "
        "stratified holdout; repeated time observations are "
        "aggregated to case-level rates for Wilcoxon endpoints."
    )

    return output.sort_values(
        [
            "endpoint",
            "ablation_variant_id",
        ]
    ).reset_index(
        drop=True
    )


def build_unit_stability(
    audited_unit: pd.DataFrame,
) -> pd.DataFrame:
    rows: list[
        dict[str, Any]
    ] = []

    for variant_id in (
        VARIANT_ORDER
    ):
        subset = audited_unit[
            audited_unit[
                "variant_id"
            ].eq(
                variant_id
            )
        ].copy()

        if len(
            subset
        ) != 6:
            raise AssertionError(
                f"{variant_id}: unit rows="
                f"{len(subset)}"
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
                "variant_id": (
                    variant_id
                ),
                "variant_label": (
                    VARIANT_LABELS[
                        variant_id
                    ]
                ),
                "unit_count": int(
                    len(
                        subset
                    )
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
                "invalid_time_rows_total": int(
                    subset[
                        "invalid_time_rows"
                    ].sum()
                ),
            }
        )

    return pd.DataFrame(
        rows
    )


def pairwise_lookup(
    pairwise: pd.DataFrame,
    endpoint: str,
    ablation_id: str,
) -> pd.Series:
    subset = pairwise[
        pairwise[
            "endpoint"
        ].eq(
            endpoint
        )
        & pairwise[
            "ablation_variant_id"
        ].eq(
            ablation_id
        )
    ]

    if len(
        subset
    ) != 1:
        raise AssertionError(
            f"Pairwise lookup not unique: "
            f"{endpoint}/{ablation_id}"
        )

    return subset.iloc[
        0
    ]


def build_claims(
    primary: pd.DataFrame,
    effects: pd.DataFrame,
    pairwise: pd.DataFrame,
) -> pd.DataFrame:
    primary_lookup = (
        primary.set_index(
            "variant_id",
            verify_integrity=True,
        )
    )
    effect_lookup = (
        effects.set_index(
            "ablation_variant_id",
            verify_integrity=True,
        )
    )

    a0 = primary_lookup.loc[
        "A0_full"
    ]
    a1 = primary_lookup.loc[
        "A1_no_boundary_weight"
    ]
    a2 = primary_lookup.loc[
        "A2_all_pixel_vote"
    ]
    a3 = primary_lookup.loc[
        "A3_no_boundary_awareness"
    ]
    a4 = primary_lookup.loc[
        "A4_meanstd_reference"
    ]
    a5 = primary_lookup.loc[
        "A5_direct_center_curve"
    ]

    a4_majority_test = pairwise_lookup(
        pairwise,
        "core_event_majority",
        "A4_meanstd_reference",
    )
    a2_boundary_test = pairwise_lookup(
        pairwise,
        "boundary_case_any_incremental_trigger",
        "A2_all_pixel_vote",
    )
    a3_boundary_test = pairwise_lookup(
        pairwise,
        "boundary_case_any_incremental_trigger",
        "A3_no_boundary_awareness",
    )

    rows = [
        {
            "claim_id": "A01",
            "claim_topic": "A0_A1_parcel_equality",
            "status": "supported",
            "candidate_claim": (
                "Removing only the boundary pixel weight did not "
                "change parcel-level predictions on this benchmark."
            ),
            "evidence": (
                "Stage-18b verified exact A0/A1 parcel equality "
                "for 21,333 time keys and 576 cases."
            ),
            "recommended_wording": (
                "Under the frozen center-only parcel vote, boundary "
                "weighting was parcel-level neutral."
            ),
            "caution": (
                "Do not infer that boundary weighting has no "
                "pixel-level or boundary-diagnostic effect."
            ),
        },
        {
            "claim_id": "A02",
            "claim_topic": "center_only_vote",
            "status": "supported",
            "candidate_claim": (
                "Center-only voting improved core event-time "
                "sensitivity relative to all-pixel voting and "
                "maintained zero boundary incremental triggers."
            ),
            "evidence": (
                f"Full={100.0 * float(a0['core_event_time_detection_rate']):.2f}% "
                f"versus all-pixel={100.0 * float(a2['core_event_time_detection_rate']):.2f}%; "
                f"boundary rates={100.0 * float(a0['boundary_conditional_incremental_trigger_rate']):.3f}% "
                f"versus {100.0 * float(a2['boundary_conditional_incremental_trigger_rate']):.3f}%."
            ),
            "recommended_wording": (
                "The center-only vote reduced contamination from "
                "boundary responses in the tested perturbation design."
            ),
            "caution": (
                "The sensitivity gain is accompanied by a higher "
                "clean-control background burden."
            ),
        },
        {
            "claim_id": "A03",
            "claim_topic": "joint_boundary_awareness",
            "status": "supported",
            "candidate_claim": (
                "The complete boundary-aware design was more robust "
                "to boundary-only perturbations than the joint "
                "no-boundary-awareness variant."
            ),
            "evidence": (
                f"Boundary incremental rate: full="
                f"{100.0 * float(a0['boundary_conditional_incremental_trigger_rate']):.3f}% "
                f"and A3={100.0 * float(a3['boundary_conditional_incremental_trigger_rate']):.3f}%; "
                f"paired Holm p={float(a3_boundary_test['p_holm_within_endpoint']):.6g}."
            ),
            "recommended_wording": (
                "Joint center-boundary treatment suppressed "
                "boundary-induced parcel activations."
            ),
            "caution": (
                "This is a joint ablation and does not isolate a "
                "single subcomponent."
            ),
        },
        {
            "claim_id": "A04",
            "claim_topic": "robust_reference",
            "status": "supported",
            "candidate_claim": (
                "Robust median/MAD references preserved substantially "
                "more injected-event sensitivity than mean/std references."
            ),
            "evidence": (
                f"Core event-time rate: full="
                f"{100.0 * float(a0['core_event_time_detection_rate']):.2f}% "
                f"versus mean/std={100.0 * float(a4['core_event_time_detection_rate']):.2f}%; "
                f"majority Holm p={float(a4_majority_test['p_holm_within_endpoint']):.6g}."
            ),
            "recommended_wording": (
                "The robust reference was the largest observed "
                "contributor to event sensitivity among the tested ablations."
            ),
            "caution": (
                "The robust reference also produced a higher "
                "background alert burden than mean/std."
            ),
        },
        {
            "claim_id": "A05",
            "claim_topic": "pixel_vote",
            "status": "supported",
            "candidate_claim": (
                "Pixel anomaly-fraction voting provided a modest "
                "event-time sensitivity gain over direct center-curve decisions."
            ),
            "evidence": (
                f"Full={100.0 * float(a0['core_event_time_detection_rate']):.2f}% "
                f"versus direct center curve="
                f"{100.0 * float(a5['core_event_time_detection_rate']):.2f}%."
            ),
            "recommended_wording": (
                "Spatial voting added a modest sensitivity benefit "
                "while increasing background burden."
            ),
            "caution": (
                "Do not describe the direct curve baseline as invalid; "
                "it represents a different sensitivity-burden operating point."
            ),
        },
        {
            "claim_id": "A06",
            "claim_topic": "best_every_metric",
            "status": "not_supported",
            "candidate_claim": (
                "The full method is best on every reported metric."
            ),
            "evidence": (
                "A4 and A5 have lower clean-control background burdens "
                "than the full configuration."
            ),
            "recommended_wording": (
                "The full method prioritizes event sensitivity and "
                "boundary robustness rather than minimum background burden."
            ),
            "caution": (
                "Report the trade-off instead of a universal-best claim."
            ),
        },
        {
            "claim_id": "A07",
            "claim_topic": "boundary_weight_useless",
            "status": "prohibited",
            "candidate_claim": (
                "A0/A1 equality proves that boundary weighting is useless."
            ),
            "evidence": (
                "A0/A1 equality is structurally expected because the "
                "frozen parcel vote uses center pixels only."
            ),
            "recommended_wording": (
                "Boundary weighting is neutral for parcel decisions "
                "under center-only voting but remains relevant to "
                "pixel and boundary diagnostics."
            ),
            "caution": (
                "Do not delete or dismiss the component using only "
                "parcel-level equality."
            ),
        },
        {
            "claim_id": "A08",
            "claim_topic": "background_language",
            "status": "prohibited",
            "candidate_claim": (
                "Clean-control background alert rate is a false-positive rate."
            ),
            "evidence": (
                "Unmodified real parcels may contain unlabeled natural anomalies."
            ),
            "recommended_wording": (
                "Use clean-control background alert burden."
            ),
            "caution": (
                "Do not use FPR, specificity or confirmed false positives."
            ),
        },
        {
            "claim_id": "A09",
            "claim_topic": "causal_scope",
            "status": "supported_with_qualification",
            "candidate_claim": (
                "The ablation establishes the universal causal necessity "
                "of every component."
            ),
            "evidence": (
                "Results arise from one frozen deterministic benchmark, "
                "one primary parameter setting and specified substitutions."
            ),
            "recommended_wording": (
                "The ablation provides benchmark-specific component evidence."
            ),
            "caution": (
                "Do not generalize to all crops, sensors or anomaly types."
            ),
        },
        {
            "claim_id": "A10",
            "claim_topic": "paired_significance",
            "status": (
                "supported"
                if (
                    bool(
                        a4_majority_test[
                            "holm_reject_0p05"
                        ]
                    )
                    and float(
                        a4_majority_test[
                            "effect_main_minus_ablation"
                        ]
                    )
                    > 0
                )
                else "not_supported"
            ),
            "candidate_claim": (
                "The full method significantly exceeded the mean/std "
                "ablation for majority core-event detection after Holm correction."
            ),
            "evidence": (
                f"Adjusted p="
                f"{float(a4_majority_test['p_holm_within_endpoint']):.6g}; "
                f"paired difference="
                f"{100.0 * float(a4_majority_test['effect_main_minus_ablation']):.2f} pp."
            ),
            "recommended_wording": (
                "Use endpoint-specific paired wording and report "
                "the adjusted p-value."
            ),
            "caution": (
                "Do not convert this endpoint-specific result into "
                "population-wide superiority."
            ),
        },
    ]

    # Enforce the key observed descriptive relations used above.
    if not (
        np.isclose(
            float(
                a0[
                    "core_event_time_detection_rate"
                ]
            ),
            float(
                a1[
                    "core_event_time_detection_rate"
                ]
            ),
            atol=0.0,
            rtol=0.0,
        )
        and np.isclose(
            float(
                a0[
                    "common_valid_clean_control_background_alert_rate"
                ]
            ),
            float(
                a1[
                    "common_valid_clean_control_background_alert_rate"
                ]
            ),
            atol=0.0,
            rtol=0.0,
        )
    ):
        raise AssertionError(
            "A0/A1 descriptive equality changed."
        )

    if not (
        float(
            effect_lookup.loc[
                "A4_meanstd_reference",
                "full_minus_ablation_core_event_time_rate",
            ]
        )
        > 0
    ):
        raise AssertionError(
            "A4 sensitivity effect direction changed."
        )

    if not (
        float(
            a2[
                "boundary_conditional_incremental_trigger_rate"
            ]
        )
        >= float(
            a0[
                "boundary_conditional_incremental_trigger_rate"
            ]
        )
        and float(
            a3[
                "boundary_conditional_incremental_trigger_rate"
            ]
        )
        >= float(
            a0[
                "boundary_conditional_incremental_trigger_rate"
            ]
        )
    ):
        raise AssertionError(
            "Boundary robustness relation changed."
        )

    return pd.DataFrame(
        rows
    )


def create_figures(
    primary: pd.DataFrame,
    audited_unit: pd.DataFrame,
) -> None:
    ordered = (
        primary.set_index(
            "variant_id"
        ).loc[
            list(
                VARIANT_ORDER
            )
        ].reset_index()
    )
    labels = [
        VARIANT_LABELS[
            variant_id
        ]
        for variant_id in (
            VARIANT_ORDER
        )
    ]
    x = np.arange(
        len(
            labels
        )
    )

    sensitivity = (
        100.0
        * ordered[
            "core_event_time_detection_rate"
        ].to_numpy(
            dtype=np.float64
        )
    )
    sensitivity_low = (
        100.0
        * ordered[
            "core_event_time_detection_ci95_low"
        ].to_numpy(
            dtype=np.float64
        )
    )
    sensitivity_high = (
        100.0
        * ordered[
            "core_event_time_detection_ci95_high"
        ].to_numpy(
            dtype=np.float64
        )
    )
    burden = (
        100.0
        * ordered[
            "common_valid_clean_control_background_alert_rate"
        ].to_numpy(
            dtype=np.float64
        )
    )
    burden_low = (
        100.0
        * ordered[
            "common_valid_clean_control_alert_ci95_low"
        ].to_numpy(
            dtype=np.float64
        )
    )
    burden_high = (
        100.0
        * ordered[
            "common_valid_clean_control_alert_ci95_high"
        ].to_numpy(
            dtype=np.float64
        )
    )

    fig, ax = plt.subplots(
        figsize=(10.8, 6.2)
    )
    width = 0.34
    ax.errorbar(
        x - width / 2.0,
        sensitivity,
        yerr=nonnegative_yerr(
            sensitivity,
            sensitivity_low,
            sensitivity_high,
            label="sensitivity CI",
        ),
        marker="o",
        linestyle="none",
        capsize=3,
        label="Core event-time detection",
    )
    ax.errorbar(
        x + width / 2.0,
        burden,
        yerr=nonnegative_yerr(
            burden,
            burden_low,
            burden_high,
            label="background CI",
        ),
        marker="s",
        linestyle="none",
        capsize=3,
        label="Clean-control background burden",
    )
    ax.set_xticks(
        x,
        labels,
        rotation=24,
        ha="right",
    )
    ax.set_ylabel(
        "Rate (%)"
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
    plt.close(
        fig
    )

    fig, ax = plt.subplots(
        figsize=(7.8, 6.2)
    )
    ax.plot(
        burden,
        sensitivity,
        marker="o",
        linewidth=1.2,
    )

    for x_value, y_value, variant_id in zip(
        burden,
        sensitivity,
        VARIANT_ORDER,
    ):
        ax.annotate(
            variant_id.split(
                "_"
            )[
                0
            ],
            (
                x_value,
                y_value,
            ),
            xytext=(5, 5),
            textcoords="offset points",
        )

    ax.set_xlabel(
        "Common-valid clean-control background burden (%)"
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
    plt.close(
        fig
    )

    boundary = (
        100.0
        * ordered[
            "boundary_conditional_incremental_trigger_rate"
        ].to_numpy(
            dtype=np.float64
        )
    )
    boundary_low = (
        100.0
        * ordered[
            "boundary_incremental_ci95_low"
        ].to_numpy(
            dtype=np.float64
        )
    )
    boundary_high = (
        100.0
        * ordered[
            "boundary_incremental_ci95_high"
        ].to_numpy(
            dtype=np.float64
        )
    )

    fig, ax = plt.subplots(
        figsize=(10.2, 5.8)
    )
    ax.bar(
        x,
        boundary,
    )
    ax.errorbar(
        x,
        boundary,
        yerr=nonnegative_yerr(
            boundary,
            boundary_low,
            boundary_high,
            label="boundary CI",
        ),
        fmt="none",
        capsize=3,
    )
    ax.set_xticks(
        x,
        labels,
        rotation=24,
        ha="right",
    )
    ax.set_ylabel(
        "Boundary incremental trigger rate (%)"
    )
    ax.grid(
        axis="y",
        linestyle="--",
        linewidth=0.6,
        alpha=0.5,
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
    plt.close(
        fig
    )

    fig, ax = plt.subplots(
        figsize=(10.0, 6.2)
    )
    units = sorted(
        audited_unit[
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

    for unit_index, unit_name in enumerate(
        units
    ):
        subset = (
            audited_unit[
                audited_unit[
                    "experiment_id"
                ].astype(str).eq(
                    unit_name
                )
            ]
            .set_index(
                "variant_id"
            )
            .loc[
                list(
                    VARIANT_ORDER
                )
            ]
        )
        values = (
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
            x,
            values,
            marker=markers[
                unit_index
                % len(
                    markers
                )
            ],
            linewidth=1.0,
            label=unit_name,
        )

    ax.set_xticks(
        x,
        [
            variant_id.split(
                "_"
            )[
                0
            ]
            for variant_id in (
                VARIANT_ORDER
            )
        ],
    )
    ax.set_xlabel(
        "Ablation configuration"
    )
    ax.set_ylabel(
        "Unit core event-time detection rate (%)"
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
        FIG4_PNG,
        dpi=600,
        bbox_inches="tight",
    )
    fig.savefig(
        FIG4_PDF,
        bbox_inches="tight",
    )
    plt.close(
        fig
    )


def manuscript_table_views(
    primary: pd.DataFrame,
    effects: pd.DataFrame,
    background: pd.DataFrame,
    pairwise: pd.DataFrame,
) -> tuple[
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame,
]:
    primary_view = primary[
        [
            "variant_label",
            "core_event_time_detection_rate",
            "core_event_time_detection_ci95_low",
            "core_event_time_detection_ci95_high",
            "core_event_any_detection_rate",
            "core_event_majority_detection_rate",
            "boundary_conditional_incremental_trigger_rate",
            "common_valid_clean_control_background_alert_rate",
        ]
    ].copy()

    for column in (
        "core_event_time_detection_rate",
        "core_event_time_detection_ci95_low",
        "core_event_time_detection_ci95_high",
        "core_event_any_detection_rate",
        "core_event_majority_detection_rate",
        "boundary_conditional_incremental_trigger_rate",
        "common_valid_clean_control_background_alert_rate",
    ):
        primary_view[
            column
        ] = (
            100.0
            * primary_view[
                column
            ]
        )

    primary_view = primary_view.rename(
        columns={
            "variant_label": (
                "Configuration"
            ),
            "core_event_time_detection_rate": (
                "Event-time (%)"
            ),
            "core_event_time_detection_ci95_low": (
                "Event-time CI low (%)"
            ),
            "core_event_time_detection_ci95_high": (
                "Event-time CI high (%)"
            ),
            "core_event_any_detection_rate": (
                "Event-any (%)"
            ),
            "core_event_majority_detection_rate": (
                "Event-majority (%)"
            ),
            "boundary_conditional_incremental_trigger_rate": (
                "Boundary increment (%)"
            ),
            "common_valid_clean_control_background_alert_rate": (
                "Background burden (%)"
            ),
        }
    )

    effect_view = effects[
        [
            "ablation_label",
            "tested_component",
            "full_minus_ablation_core_event_time_percentage_points",
            "full_minus_ablation_event_majority_percentage_points",
            "full_minus_ablation_clean_control_burden_percentage_points",
            "full_minus_ablation_boundary_incremental_percentage_points",
            "effect_pattern",
        ]
    ].rename(
        columns={
            "ablation_label": (
                "Ablation"
            ),
            "tested_component": (
                "Tested component"
            ),
            "full_minus_ablation_core_event_time_percentage_points": (
                "Event-time delta (pp)"
            ),
            "full_minus_ablation_event_majority_percentage_points": (
                "Majority delta (pp)"
            ),
            "full_minus_ablation_clean_control_burden_percentage_points": (
                "Burden delta (pp)"
            ),
            "full_minus_ablation_boundary_incremental_percentage_points": (
                "Boundary delta (pp)"
            ),
            "effect_pattern": (
                "Effect pattern"
            ),
        }
    )

    background_view = background[
        [
            "variant_label",
            "method_invalid_time_rows",
            "common_valid_clean_control_alert_numerator",
            "common_valid_clean_control_alert_denominator",
            "common_valid_clean_control_background_alert_rate",
            "common_valid_all_clean_background_alert_rate",
        ]
    ].copy()
    background_view[
        "common_valid_clean_control_background_alert_rate"
    ] *= 100.0
    background_view[
        "common_valid_all_clean_background_alert_rate"
    ] *= 100.0
    background_view = background_view.rename(
        columns={
            "variant_label": (
                "Configuration"
            ),
            "method_invalid_time_rows": (
                "Invalid time rows"
            ),
            "common_valid_clean_control_alert_numerator": (
                "Clean alerts"
            ),
            "common_valid_clean_control_alert_denominator": (
                "Clean evaluable"
            ),
            "common_valid_clean_control_background_alert_rate": (
                "Clean burden (%)"
            ),
            "common_valid_all_clean_background_alert_rate": (
                "All-clean burden (%)"
            ),
        }
    )

    pairwise_view = pairwise[
        [
            "endpoint",
            "ablation_variant_id",
            "test_name",
            "sample_size",
            "effect_main_minus_ablation",
            "p_raw",
            "p_holm_within_endpoint",
            "holm_reject_0p05",
        ]
    ].copy()
    pairwise_view[
        "effect_main_minus_ablation"
    ] *= 100.0
    pairwise_view = pairwise_view.rename(
        columns={
            "endpoint": (
                "Endpoint"
            ),
            "ablation_variant_id": (
                "Ablation"
            ),
            "test_name": (
                "Paired test"
            ),
            "sample_size": (
                "N"
            ),
            "effect_main_minus_ablation": (
                "Full-ablation delta (pp)"
            ),
            "p_raw": (
                "Raw p"
            ),
            "p_holm_within_endpoint": (
                "Holm p"
            ),
            "holm_reject_0p05": (
                "Holm significant"
            ),
        }
    )

    return (
        primary_view,
        effect_view,
        background_view,
        pairwise_view,
    )


def main() -> None:
    print("=" * 120)
    print(
        "STAGE 18C — FREEZE AND INTERPRET "
        "INDEPENDENTLY AUDITED COMPONENT ABLATION"
    )
    print("=" * 120)
    print(f"Project root : {ROOT}")
    print(f"Result dir   : {RESULT_DIR}")
    print(f"Audit dir    : {AUDIT_DIR}")
    print(f"Output dir   : {OUT_DIR}")
    print(f"Force        : {FORCE}")
    print("=" * 120)

    input_paths = (
        STAGE18A_SCRIPT,
        STAGE18B_SCRIPT,
        TIME_PATH,
        CASE_PATH,
        RUN_MANIFEST_PATH,
        AUDIT_DETAIL_PATH,
        AUDIT_FAILURE_PATH,
        AUDITED_SUMMARY_PATH,
        AUDITED_UNIT_PATH,
        STRUCTURAL_PATH,
        AUDIT_JSON_PATH,
    )

    for path in input_paths:
        require_path(
            path
        )

    run_manifest = load_json(
        RUN_MANIFEST_PATH
    )
    audit = load_json(
        AUDIT_JSON_PATH
    )

    verify_inputs(
        run_manifest,
        audit,
    )

    failure_table = read_table(
        AUDIT_FAILURE_PATH
    )
    structural = read_table(
        STRUCTURAL_PATH
    )
    audit_detail = read_table(
        AUDIT_DETAIL_PATH
    )

    if not failure_table.empty:
        raise AssertionError(
            "Stage-18b failure table is not empty."
        )

    normalize_bool_column(
        structural,
        "passed",
        frame_label="structural",
    )
    normalize_bool_column(
        audit_detail,
        "passed",
        frame_label="audit_detail",
    )

    if not structural[
        "passed"
    ].all():
        raise AssertionError(
            "A Stage-18b structural check failed."
        )

    if len(
        audit_detail
    ) != EXPECTED_AUDIT_ROWS:
        raise AssertionError(
            "Audit detail row count differs."
        )

    if not audit_detail[
        "passed"
    ].all():
        raise AssertionError(
            "A variant-case audit row failed."
        )

    outputs = (
        PRIMARY_NPY,
        PRIMARY_CSV,
        PRIMARY_TEX,
        EFFECT_NPY,
        EFFECT_CSV,
        EFFECT_TEX,
        BACKGROUND_NPY,
        BACKGROUND_CSV,
        BACKGROUND_TEX,
        PAIRWISE_NPY,
        PAIRWISE_CSV,
        PAIRWISE_TEX,
        UNIT_NPY,
        UNIT_CSV,
        CLAIM_NPY,
        CLAIM_CSV,
        FIG1_PNG,
        FIG1_PDF,
        FIG2_PNG,
        FIG2_PDF,
        FIG3_PNG,
        FIG3_PDF,
        FIG4_PNG,
        FIG4_PDF,
        FINAL_AUDIT_JSON,
    )

    existing = [
        path
        for path in outputs
        if path.exists()
    ]

    if existing and not FORCE:
        raise FileExistsError(
            "Stage-18c outputs already exist. "
            "Move only these final-freeze files before rerunning:\n"
            + "\n".join(
                str(
                    path
                )
                for path in existing
            )
        )

    if FORCE:
        for path in existing:
            path.unlink()

    (
        time_frame,
        case_frame,
        audited_summary,
        audited_unit,
    ) = prepare_tables()

    wide = build_common_valid_wide(
        time_frame
    )
    primary = build_primary(
        audited_summary,
        wide,
    )
    background = build_background_table(
        primary,
        wide,
    )
    effects = build_effects(
        primary
    )
    pairwise = build_pairwise_tests(
        case_frame,
        wide,
    )
    unit_stability = (
        build_unit_stability(
            audited_unit
        )
    )
    claims = build_claims(
        primary,
        effects,
        pairwise,
    )

    if len(
        primary
    ) != EXPECTED_VARIANTS:
        raise AssertionError(
            "Primary row count differs."
        )

    if len(
        effects
    ) != (
        EXPECTED_VARIANTS - 1
    ):
        raise AssertionError(
            "Effect row count differs."
        )

    if len(
        background
    ) != EXPECTED_VARIANTS:
        raise AssertionError(
            "Background row count differs."
        )

    if len(
        unit_stability
    ) != EXPECTED_VARIANTS:
        raise AssertionError(
            "Unit-stability row count differs."
        )

    if len(
        claims
    ) != 10:
        raise AssertionError(
            "Claim row count differs."
        )

    common_valid_count = int(
        wide[
            "common_valid"
        ].sum()
    )
    common_invalid_count = int(
        (
            ~wide[
                "common_valid"
            ]
        ).sum()
    )

    if common_valid_count + common_invalid_count != (
        EXPECTED_TIME_KEYS
    ):
        raise AssertionError(
            "Common-valid partition does not cover all time keys."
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
        effects,
        EFFECT_NPY,
        EFFECT_CSV,
    )
    save_table(
        background,
        BACKGROUND_NPY,
        BACKGROUND_CSV,
    )
    save_table(
        pairwise,
        PAIRWISE_NPY,
        PAIRWISE_CSV,
    )
    save_table(
        unit_stability,
        UNIT_NPY,
        UNIT_CSV,
    )
    save_table(
        claims,
        CLAIM_NPY,
        CLAIM_CSV,
    )

    (
        primary_view,
        effect_view,
        background_view,
        pairwise_view,
    ) = manuscript_table_views(
        primary,
        effects,
        background,
        pairwise,
    )

    write_latex_table(
        primary_view,
        PRIMARY_TEX,
    )
    write_latex_table(
        effect_view,
        EFFECT_TEX,
    )
    write_latex_table(
        background_view,
        BACKGROUND_TEX,
    )
    write_latex_table(
        pairwise_view,
        PAIRWISE_TEX,
        float_digits=6,
    )

    create_figures(
        primary,
        audited_unit,
    )

    a0 = primary.set_index(
        "variant_id"
    ).loc[
        MAIN_VARIANT
    ]

    audit_payload = {
        "status": "passed",
        "created_at": datetime.now().isoformat(
            timespec="seconds"
        ),
        "project_root": str(
            ROOT
        ),
        "stage18a_result_directory": str(
            RESULT_DIR
        ),
        "stage18b_audit_directory": str(
            AUDIT_DIR
        ),
        "output_directory": str(
            OUT_DIR
        ),
        "variants": list(
            VARIANT_ORDER
        ),
        "full_variant": (
            MAIN_VARIANT
        ),
        "input_hashes": {
            "stage18a_script": sha256_file(
                STAGE18A_SCRIPT
            ),
            "stage18b_script": sha256_file(
                STAGE18B_SCRIPT
            ),
            "stage18a_time": sha256_file(
                TIME_PATH
            ),
            "stage18a_case": sha256_file(
                CASE_PATH
            ),
            "stage18a_manifest": sha256_file(
                RUN_MANIFEST_PATH
            ),
            "stage18b_detail": sha256_file(
                AUDIT_DETAIL_PATH
            ),
            "stage18b_failures": sha256_file(
                AUDIT_FAILURE_PATH
            ),
            "stage18b_summary": sha256_file(
                AUDITED_SUMMARY_PATH
            ),
            "stage18b_unit_summary": sha256_file(
                AUDITED_UNIT_PATH
            ),
            "stage18b_structural": sha256_file(
                STRUCTURAL_PATH
            ),
            "stage18b_audit": sha256_file(
                AUDIT_JSON_PATH
            ),
        },
        "counts": {
            "unique_time_keys": int(
                len(
                    wide
                )
            ),
            "common_valid_time_keys": (
                common_valid_count
            ),
            "common_invalid_union_time_keys": (
                common_invalid_count
            ),
            "positive_gt_outside_common_valid": 0,
            "primary_rows": int(
                len(
                    primary
                )
            ),
            "effect_rows": int(
                len(
                    effects
                )
            ),
            "background_rows": int(
                len(
                    background
                )
            ),
            "pairwise_rows": int(
                len(
                    pairwise
                )
            ),
            "unit_stability_rows": int(
                len(
                    unit_stability
                )
            ),
            "claim_rows": int(
                len(
                    claims
                )
            ),
            "figures_png": 4,
            "figures_pdf": 4,
        },
        "full_method_primary": {
            "core_event_time_detection_rate": float(
                a0[
                    "core_event_time_detection_rate"
                ]
            ),
            "core_event_any_detection_rate": float(
                a0[
                    "core_event_any_detection_rate"
                ]
            ),
            "core_event_majority_detection_rate": float(
                a0[
                    "core_event_majority_detection_rate"
                ]
            ),
            "boundary_conditional_incremental_trigger_rate": float(
                a0[
                    "boundary_conditional_incremental_trigger_rate"
                ]
            ),
            "common_valid_clean_control_background_alert_rate": float(
                a0[
                    "common_valid_clean_control_background_alert_rate"
                ]
            ),
        },
        "verification": {
            "detector_rerun": False,
            "benchmark_regenerated": False,
            "stage18b_audit_passed": True,
            "stage18b_failure_table_empty": True,
            "all_stage18b_structural_checks_passed": True,
            "A0_A1_parcel_exact_equality": True,
            "A0_majority_repair_verified": True,
            "positive_gt_outside_common_valid_zero": True,
            "clean_control_metric_is_confirmed_fpr": False,
            "holdout_is_random_population_sample": False,
        },
        "statistical_scope": {
            "paired_tests_are_exploratory": True,
            "holm_correction": (
                "within each endpoint across five ablations"
            ),
            "continuous_case_endpoints": (
                "paired Wilcoxon signed-rank"
            ),
            "binary_case_endpoints": (
                "exact McNemar"
            ),
        },
        "claim_status_counts": (
            claims[
                "status"
            ].value_counts().to_dict()
        ),
        "output_hashes": {
            "primary": sha256_file(
                PRIMARY_NPY
            ),
            "effects": sha256_file(
                EFFECT_NPY
            ),
            "background": sha256_file(
                BACKGROUND_NPY
            ),
            "pairwise": sha256_file(
                PAIRWISE_NPY
            ),
            "unit_stability": sha256_file(
                UNIT_NPY
            ),
            "claim_guardrails": sha256_file(
                CLAIM_NPY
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
            "figure4_png": sha256_file(
                FIG4_PNG
            ),
            "figure4_pdf": sha256_file(
                FIG4_PDF
            ),
        },
        "next_required_step": (
            "Proceed to the remaining benchmark robustness analyses "
            "or consolidate the completed main comparison, K sensitivity "
            "and component ablation into the manuscript result section."
        ),
    }

    FINAL_AUDIT_JSON.write_text(
        json.dumps(
            audit_payload,
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    display_columns = [
        "variant_id",
        "core_event_time_detection_rate",
        "core_event_any_detection_rate",
        "core_event_majority_detection_rate",
        "boundary_conditional_incremental_trigger_rate",
        "common_valid_clean_control_background_alert_rate",
        "method_invalid_time_rows",
    ]

    print("\n" + "=" * 120)
    print(
        "STAGE 18C COMPONENT-ABLATION FINAL FREEZE PASSED"
    )
    print("=" * 120)
    print(
        f"Unique time keys             : "
        f"{len(wide):,}"
    )
    print(
        f"Common-valid time keys       : "
        f"{common_valid_count:,}"
    )
    print(
        f"Common-invalid union         : "
        f"{common_invalid_count:,}"
    )
    print(
        f"Primary rows                 : "
        f"{len(primary)}"
    )
    print(
        f"Effect rows                  : "
        f"{len(effects)}"
    )
    print(
        f"Pairwise test rows           : "
        f"{len(pairwise)}"
    )
    print(
        f"Unit-stability rows          : "
        f"{len(unit_stability)}"
    )
    print(
        f"Claim rows                   : "
        f"{len(claims)}"
    )
    print(
        "Figures                      : 4 PNG + 4 PDF"
    )

    print(
        "\nFINAL COMPONENT-ABLATION PRIMARY TABLE"
    )
    print(
        primary[
            display_columns
        ].to_string(
            index=False
        )
    )

    print(
        "\nCOMPONENT EFFECTS VERSUS FULL METHOD"
    )
    print(
        effects[
            [
                "ablation_variant_id",
                "full_minus_ablation_core_event_time_percentage_points",
                "full_minus_ablation_clean_control_burden_percentage_points",
                "full_minus_ablation_boundary_incremental_percentage_points",
                "effect_pattern",
            ]
        ].to_string(
            index=False
        )
    )

    print(
        "\nCLAIM GUARDRAILS"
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
        f"Effects NPY : {EFFECT_NPY}"
    )
    print(
        f"Pairwise NPY: {PAIRWISE_NPY}"
    )
    print(
        f"Audit JSON  : {FINAL_AUDIT_JSON}"
    )


if __name__ == "__main__":
    main()
