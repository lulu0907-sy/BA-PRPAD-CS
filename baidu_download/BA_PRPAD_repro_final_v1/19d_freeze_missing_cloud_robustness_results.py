# -*- coding: utf-8 -*-
"""Stage 19d: final freeze for missing-date/cloud-occlusion robustness.

This stage consumes only the independently audited Stage-19 outputs. It does
not rerun BA-PRPAD, regenerate benchmark cases, rebuild perturbations, or
rewrite prediction masks.

Primary outputs
---------------
1. Replicate-level results with Wilson confidence intervals.
2. Severity-level descriptive summaries across the three deterministic
   perturbation replicates.
3. Paired tests against the frozen unperturbed baseline:
   - observed event-time detection: exact McNemar on the scenario-observed
     core event dates, with the baseline restricted to those same dates;
   - end-to-end event-any detection: exact McNemar on the same 192 core cases;
   - clean-control background burden: paired Wilcoxon on per-case alert rates,
     with the baseline restricted to the scenario-valid dates.
4. Holm correction separately within each endpoint across 21 scenarios.
5. Six-unit stability summaries, claim guardrails, publication tables and
   four publication figures.

Interpretation constraints
--------------------------
- The cloud experiment is a deterministic center/boundary-stratified
  valid-pixel occlusion proxy. It is not a real cloud-mask experiment.
- Missing dates may remove event observations. Conditional performance and
  end-to-end performance are therefore reported separately.
- Replicates are deterministic perturbation realizations of the same cases;
  they are not treated as independent biological or population samples.
- Clean-control alert rate is background alert burden, not confirmed FPR.
- The frozen semisynthetic holdout does not establish population-wide or
  universal superiority.
"""

from __future__ import annotations

import hashlib
import json
import math
from datetime import datetime
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import binomtest, wilcoxon

from npy_table_io import read_table, save_dataframe_npy


EXPECTED_CASES = 576
EXPECTED_CORE_CASES = 192
EXPECTED_CLEAN_CONTROL_CASES = 192
EXPECTED_SCENARIOS = 22
EXPECTED_NONBASELINE_SCENARIOS = 21
EXPECTED_AUDIT_ROWS = 12672
EXPECTED_NEW_MASKS = 12096
EXPECTED_FORMAL_MASKS = 576
EXPECTED_UNIT_ROWS = 132
EXPECTED_SEVERITY_ROWS = 8
EXPECTED_UNIT_SEVERITY_ROWS = 48
EXPECTED_PAIRED_TEST_ROWS = 63
EXPECTED_CLAIM_ROWS = 12

BASELINE_ID = "R00_BASELINE"
ALPHA = 0.05

STAGE19A_FILENAME = (
    "19a_preflight_and_freeze_missing_cloud_robustness_design.py"
)
STAGE19A_SHA256 = (
    "fce3b218d7c94f18d4a73f784645d409"
    "8b0bcd82112e26a599d37fa9967e40e9"
)

STAGE19B_FILENAME = (
    "19b_run_missing_cloud_robustness_benchmark.py"
)
STAGE19B_SHA256 = (
    "21b9b35a7d16a8d1d088a0b6442cad2c"
    "cdd3bdd98518904f3540ddcb17506a3e"
)

STAGE19C_FILENAME = (
    "19c_audit_missing_cloud_robustness_benchmark_"
    "FIXED_RESTORE_INDEX_KEYS.py"
)
STAGE19C_SHA256 = (
    "658a5c301265507aa53749ee4a7bda436"
    "7d652f2a450991db36e7e5bd2732951"
)

FORCE = False

TRUE_VALUES = {"true", "t", "1", "yes", "y"}
FALSE_VALUES = {"false", "f", "0", "no", "n"}


def resolve_root() -> Path:
    here = Path(__file__).resolve()
    for candidate in (here.parent, here.parents[1]):
        if (
            (candidate / "output_npy_v1").exists()
            and (candidate / "npy_table_io.py").exists()
        ):
            return candidate
    raise FileNotFoundError("Project root not found.")


ROOT = resolve_root()
OUTPUT_ROOT = ROOT / "output_npy_v1"

STAGE19A_PATH = ROOT / STAGE19A_FILENAME
STAGE19B_PATH = ROOT / STAGE19B_FILENAME
STAGE19C_PATH = ROOT / STAGE19C_FILENAME

STAGE19_ROOT = OUTPUT_ROOT / "19_missing_cloud_robustness_v1"

RUN_DIR = STAGE19_ROOT / "run_v1"
RUN_TIME_PATH = RUN_DIR / "robustness_full_time_predictions.npy"
RUN_CASE_PATH = RUN_DIR / "robustness_full_case_diagnostics.npy"
RUN_SUMMARY_PATH = RUN_DIR / "robustness_scenario_summary.npy"
RUN_UNIT_SUMMARY_PATH = RUN_DIR / "robustness_unit_summary.npy"
RUN_MANIFEST_PATH = RUN_DIR / "robustness_run_manifest.json"

AUDIT_DIR = STAGE19_ROOT / "independent_audit_v1"
AUDIT_DETAIL_PATH = (
    AUDIT_DIR / "robustness_independent_audit_detail.npy"
)
AUDIT_FAILURE_PATH = (
    AUDIT_DIR / "robustness_independent_audit_failures.npy"
)
AUDIT_SUMMARY_PATH = (
    AUDIT_DIR / "robustness_independent_scenario_summary.npy"
)
AUDIT_UNIT_SUMMARY_PATH = (
    AUDIT_DIR / "robustness_independent_unit_summary.npy"
)
AUDIT_STRUCTURAL_PATH = (
    AUDIT_DIR / "robustness_structural_checks.npy"
)
AUDIT_JSON_PATH = (
    AUDIT_DIR / "robustness_independent_audit.json"
)

OUT_DIR = STAGE19_ROOT / "final_freeze_v1"

REPLICATE_NPY = OUT_DIR / "robustness_replicate_primary_with_ci.npy"
REPLICATE_CSV = OUT_DIR / "robustness_replicate_primary_with_ci.csv"
REPLICATE_TEX = OUT_DIR / "robustness_replicate_primary_with_ci.tex"

SEVERITY_NPY = OUT_DIR / "robustness_severity_summary.npy"
SEVERITY_CSV = OUT_DIR / "robustness_severity_summary.csv"
SEVERITY_TEX = OUT_DIR / "robustness_severity_summary.tex"

PAIRED_NPY = OUT_DIR / "robustness_paired_tests.npy"
PAIRED_CSV = OUT_DIR / "robustness_paired_tests.csv"
PAIRED_TEX = OUT_DIR / "robustness_paired_tests.tex"

UNIT_NPY = OUT_DIR / "robustness_unit_stability.npy"
UNIT_CSV = OUT_DIR / "robustness_unit_stability.csv"

CLAIM_NPY = OUT_DIR / "robustness_claim_guardrails.npy"
CLAIM_CSV = OUT_DIR / "robustness_claim_guardrails.csv"

FIGURE1_PNG = OUT_DIR / "figure1_missing_date_profile.png"
FIGURE1_PDF = OUT_DIR / "figure1_missing_date_profile.pdf"
FIGURE2_PNG = OUT_DIR / "figure2_cloud_occlusion_profile.png"
FIGURE2_PDF = OUT_DIR / "figure2_cloud_occlusion_profile.pdf"
FIGURE3_PNG = OUT_DIR / "figure3_retention_end_to_end_tradeoff.png"
FIGURE3_PDF = OUT_DIR / "figure3_retention_end_to_end_tradeoff.pdf"
FIGURE4_PNG = OUT_DIR / "figure4_unit_end_to_end_stability.png"
FIGURE4_PDF = OUT_DIR / "figure4_unit_end_to_end_stability.pdf"

FINAL_AUDIT_JSON = OUT_DIR / "robustness_final_freeze_audit.json"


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


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def save_table(
    frame: pd.DataFrame,
    npy_path: Path,
    csv_path: Path,
) -> None:
    save_dataframe_npy(frame, npy_path)
    frame.to_csv(csv_path, index=False, encoding="utf-8-sig")


def parse_bool(value: Any, *, label: str) -> bool:
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, np.integer)) and int(value) in (0, 1):
        return bool(int(value))
    if isinstance(value, (float, np.floating)):
        numeric = float(value)
        if np.isfinite(numeric) and numeric in (0.0, 1.0):
            return bool(int(numeric))
    if isinstance(value, str):
        text = value.strip().lower()
        if text in TRUE_VALUES:
            return True
        if text in FALSE_VALUES:
            return False
    raise ValueError(f"{label}: unsupported boolean value {value!r}")


def bool_array(series: pd.Series, *, label: str) -> np.ndarray:
    return np.asarray(
        [parse_bool(value, label=label) for value in series.tolist()],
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
    successes: int,
    total: int,
    *,
    alpha: float = ALPHA,
) -> tuple[float, float]:
    if total <= 0:
        return np.nan, np.nan

    # 95% two-sided normal critical value. The workflow fixes alpha=0.05.
    if not math.isclose(alpha, 0.05, rel_tol=0.0, abs_tol=1e-12):
        raise ValueError("Only alpha=0.05 is supported.")
    z = 1.959963984540054

    proportion = successes / total
    denominator = 1.0 + (z * z / total)
    center = (
        proportion
        + z * z / (2.0 * total)
    ) / denominator
    margin = (
        z
        * math.sqrt(
            proportion * (1.0 - proportion) / total
            + z * z / (4.0 * total * total)
        )
        / denominator
    )
    return max(0.0, center - margin), min(1.0, center + margin)


def exact_mcnemar(
    baseline: np.ndarray,
    scenario: np.ndarray,
) -> dict[str, Any]:
    baseline = np.asarray(baseline, dtype=bool)
    scenario = np.asarray(scenario, dtype=bool)

    if baseline.shape != scenario.shape:
        raise AssertionError("McNemar pair shapes differ.")

    baseline_only = int(np.sum(baseline & ~scenario))
    scenario_only = int(np.sum(~baseline & scenario))
    concordant_positive = int(np.sum(baseline & scenario))
    concordant_negative = int(np.sum(~baseline & ~scenario))
    discordant = baseline_only + scenario_only

    if discordant == 0:
        p_value = 1.0
    else:
        p_value = float(
            binomtest(
                min(baseline_only, scenario_only),
                n=discordant,
                p=0.5,
                alternative="two-sided",
            ).pvalue
        )

    return {
        "sample_size": int(baseline.size),
        "baseline_only": baseline_only,
        "scenario_only": scenario_only,
        "concordant_positive": concordant_positive,
        "concordant_negative": concordant_negative,
        "discordant_pairs": discordant,
        "p_value_raw": p_value,
    }


def paired_wilcoxon(
    baseline: np.ndarray,
    scenario: np.ndarray,
) -> dict[str, Any]:
    baseline = np.asarray(baseline, dtype=np.float64)
    scenario = np.asarray(scenario, dtype=np.float64)

    if baseline.shape != scenario.shape:
        raise AssertionError("Wilcoxon pair shapes differ.")

    valid = np.isfinite(baseline) & np.isfinite(scenario)
    baseline = baseline[valid]
    scenario = scenario[valid]

    if baseline.size == 0:
        return {
            "sample_size": 0,
            "nonzero_pairs": 0,
            "statistic": np.nan,
            "p_value_raw": np.nan,
        }

    differences = scenario - baseline
    nonzero = int(np.sum(~np.isclose(differences, 0.0)))

    if nonzero == 0:
        statistic = 0.0
        p_value = 1.0
    else:
        result = wilcoxon(
            scenario,
            baseline,
            zero_method="pratt",
            alternative="two-sided",
            method="auto",
        )
        statistic = float(result.statistic)
        p_value = float(result.pvalue)

    return {
        "sample_size": int(baseline.size),
        "nonzero_pairs": nonzero,
        "statistic": statistic,
        "p_value_raw": p_value,
    }


def holm_adjust(p_values: pd.Series) -> pd.Series:
    values = pd.to_numeric(
        p_values,
        errors="coerce",
    ).to_numpy(dtype=np.float64)

    adjusted = np.full(values.shape, np.nan, dtype=np.float64)
    finite_indices = np.flatnonzero(np.isfinite(values))

    if finite_indices.size == 0:
        return pd.Series(adjusted, index=p_values.index)

    order = finite_indices[
        np.argsort(values[finite_indices])
    ]
    m = len(order)
    running_max = 0.0

    for rank, index in enumerate(order):
        candidate = min(
            1.0,
            (m - rank) * values[index],
        )
        running_max = max(running_max, candidate)
        adjusted[index] = running_max

    return pd.Series(adjusted, index=p_values.index)


def severity_group_id(scenario_id: str) -> str:
    if scenario_id == BASELINE_ID:
        return BASELINE_ID
    return scenario_id.rsplit("_R", 1)[0]


def severity_order(group_id: str) -> int:
    order = {
        BASELINE_ID: 0,
        "D10": 1,
        "D20": 2,
        "D30": 3,
        "C10": 4,
        "C20": 5,
        "C30": 6,
        "DC20C20": 7,
    }
    if group_id not in order:
        raise KeyError(f"Unknown severity group: {group_id}")
    return order[group_id]


def severity_label(group_id: str) -> str:
    labels = {
        BASELINE_ID: "Baseline",
        "D10": "10% dates removed",
        "D20": "20% dates removed",
        "D30": "30% dates removed",
        "C10": "10% pixels occluded",
        "C20": "20% pixels occluded",
        "C30": "30% pixels occluded",
        "DC20C20": "20% dates + 20% pixels",
    }
    return labels[group_id]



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
    return "".join(
        replacements.get(character, character)
        for character in text
    )


def write_latex_table(
    frame: pd.DataFrame,
    path: Path,
    *,
    columns: list[str],
    float_digits: int = 4,
) -> None:
    lines = [
        r"\begin{tabular}{"
        + "l" * len(columns)
        + "}",
        r"\toprule",
        " & ".join(latex_escape(column) for column in columns)
        + r" \\",
        r"\midrule",
    ]

    for _, row in frame[columns].iterrows():
        cells = []
        for column in columns:
            value = row[column]
            if isinstance(value, (float, np.floating)):
                if np.isfinite(float(value)):
                    cells.append(f"{float(value):.{float_digits}f}")
                else:
                    cells.append("--")
            else:
                cells.append(latex_escape(value))
        lines.append(" & ".join(cells) + r" \\")

    lines.extend([r"\bottomrule", r"\end{tabular}"])
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def build_replicate_primary(
    independent_summary: pd.DataFrame,
) -> pd.DataFrame:
    required = {
        "scenario_id",
        "family",
        "severity_label",
        "replicate",
        "missing_date_rate",
        "cloud_pixel_rate",
        "case_count",
        "time_row_count",
        "evaluable_time_rows",
        "invalid_time_rows",
        "core_event_time_original",
        "core_event_time_observed",
        "core_observed_event_detected",
        "core_cases_observable",
        "core_event_any_detected_observable",
        "core_event_any_detected_end_to_end",
        "core_event_majority_detected_observable",
        "boundary_incremental_trigger_times",
        "boundary_clean_negative_observed_event_times",
        "clean_control_evaluable_time_rows",
        "clean_control_alert_times",
        "core_event_observation_retention_fraction",
        "core_observed_event_detection_rate",
        "core_event_any_detection_rate_observable",
        "core_event_any_detection_rate_end_to_end",
        "core_event_majority_detection_rate_observable",
        "boundary_conditional_incremental_trigger_rate",
        "clean_control_background_alert_rate",
    }
    require_columns(
        independent_summary,
        required,
        "independent scenario summary",
    )

    rows: list[dict[str, Any]] = []
    baseline = independent_summary[
        independent_summary["scenario_id"].astype(str).eq(BASELINE_ID)
    ]
    if len(baseline) != 1:
        raise AssertionError("Baseline scenario is not unique.")

    baseline_row = baseline.iloc[0]
    baseline_event_rate = float(
        baseline_row["core_observed_event_detection_rate"]
    )
    baseline_any_rate = float(
        baseline_row["core_event_any_detection_rate_end_to_end"]
    )
    baseline_burden = float(
        baseline_row["clean_control_background_alert_rate"]
    )

    for _, row in independent_summary.iterrows():
        scenario_id = str(row["scenario_id"])
        group_id = severity_group_id(scenario_id)

        event_low, event_high = wilson_interval(
            int(row["core_observed_event_detected"]),
            int(row["core_event_time_observed"]),
        )
        any_obs_low, any_obs_high = wilson_interval(
            int(row["core_event_any_detected_observable"]),
            int(row["core_cases_observable"]),
        )
        any_e2e_low, any_e2e_high = wilson_interval(
            int(row["core_event_any_detected_end_to_end"]),
            EXPECTED_CORE_CASES,
        )
        majority_low, majority_high = wilson_interval(
            int(row["core_event_majority_detected_observable"]),
            int(row["core_cases_observable"]),
        )
        burden_low, burden_high = wilson_interval(
            int(row["clean_control_alert_times"]),
            int(row["clean_control_evaluable_time_rows"]),
        )

        rows.append(
            {
                "scenario_id": scenario_id,
                "severity_group_id": group_id,
                "severity_order": severity_order(group_id),
                "severity_group_label": severity_label(group_id),
                "family": str(row["family"]),
                "replicate": int(row["replicate"]),
                "missing_date_rate": float(row["missing_date_rate"]),
                "cloud_pixel_rate": float(row["cloud_pixel_rate"]),
                "case_count": int(row["case_count"]),
                "time_row_count": int(row["time_row_count"]),
                "evaluable_time_rows": int(row["evaluable_time_rows"]),
                "invalid_time_rows": int(row["invalid_time_rows"]),
                "core_event_time_original": int(
                    row["core_event_time_original"]
                ),
                "core_event_time_observed": int(
                    row["core_event_time_observed"]
                ),
                "core_event_observation_retention_fraction": float(
                    row[
                        "core_event_observation_retention_fraction"
                    ]
                ),
                "core_observed_event_detected": int(
                    row["core_observed_event_detected"]
                ),
                "core_observed_event_detection_rate": float(
                    row["core_observed_event_detection_rate"]
                ),
                "core_observed_event_detection_ci_low": event_low,
                "core_observed_event_detection_ci_high": event_high,
                "core_cases_observable": int(
                    row["core_cases_observable"]
                ),
                "core_event_any_detection_rate_observable": float(
                    row[
                        "core_event_any_detection_rate_observable"
                    ]
                ),
                "core_event_any_observable_ci_low": any_obs_low,
                "core_event_any_observable_ci_high": any_obs_high,
                "core_event_any_detection_rate_end_to_end": float(
                    row[
                        "core_event_any_detection_rate_end_to_end"
                    ]
                ),
                "core_event_any_end_to_end_ci_low": any_e2e_low,
                "core_event_any_end_to_end_ci_high": any_e2e_high,
                "core_event_majority_detection_rate_observable": float(
                    row[
                        "core_event_majority_detection_rate_observable"
                    ]
                ),
                "core_event_majority_observable_ci_low": majority_low,
                "core_event_majority_observable_ci_high": majority_high,
                "boundary_conditional_incremental_trigger_rate": float(
                    row[
                        "boundary_conditional_incremental_trigger_rate"
                    ]
                ),
                "clean_control_background_alert_rate": float(
                    row["clean_control_background_alert_rate"]
                ),
                "clean_control_background_alert_ci_low": burden_low,
                "clean_control_background_alert_ci_high": burden_high,
                "delta_observed_event_detection_vs_baseline_pp": (
                    100.0
                    * (
                        float(
                            row["core_observed_event_detection_rate"]
                        )
                        - baseline_event_rate
                    )
                ),
                "delta_end_to_end_any_vs_baseline_pp": (
                    100.0
                    * (
                        float(
                            row[
                                "core_event_any_detection_rate_end_to_end"
                            ]
                        )
                        - baseline_any_rate
                    )
                ),
                "delta_clean_control_burden_vs_baseline_pp": (
                    100.0
                    * (
                        float(
                            row[
                                "clean_control_background_alert_rate"
                            ]
                        )
                        - baseline_burden
                    )
                ),
            }
        )

    result = pd.DataFrame(rows).sort_values(
        ["severity_order", "replicate", "scenario_id"]
    ).reset_index(drop=True)

    if len(result) != EXPECTED_SCENARIOS:
        raise AssertionError("Replicate primary row count differs.")
    return result


SEVERITY_METRICS = (
    "core_event_observation_retention_fraction",
    "core_observed_event_detection_rate",
    "core_event_any_detection_rate_observable",
    "core_event_any_detection_rate_end_to_end",
    "core_event_majority_detection_rate_observable",
    "boundary_conditional_incremental_trigger_rate",
    "clean_control_background_alert_rate",
    "invalid_time_rows",
)


def build_severity_summary(
    replicate_primary: pd.DataFrame,
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []

    for group_id, subset in replicate_primary.groupby(
        "severity_group_id",
        sort=False,
    ):
        subset = subset.sort_values("replicate")
        expected_replicates = 1 if group_id == BASELINE_ID else 3
        if len(subset) != expected_replicates:
            raise AssertionError(
                f"{group_id}: replicate count={len(subset)}, "
                f"expected={expected_replicates}"
            )

        row: dict[str, Any] = {
            "severity_group_id": group_id,
            "severity_order": severity_order(group_id),
            "severity_group_label": severity_label(group_id),
            "family": str(subset["family"].iloc[0]),
            "replicate_count": int(len(subset)),
            "missing_date_rate": float(
                subset["missing_date_rate"].iloc[0]
            ),
            "cloud_pixel_rate": float(
                subset["cloud_pixel_rate"].iloc[0]
            ),
            "scenario_ids": ",".join(
                subset["scenario_id"].astype(str).tolist()
            ),
        }

        for metric in SEVERITY_METRICS:
            values = pd.to_numeric(
                subset[metric],
                errors="coerce",
            ).to_numpy(dtype=np.float64)
            row[f"{metric}_mean"] = float(np.nanmean(values))
            row[f"{metric}_min"] = float(np.nanmin(values))
            row[f"{metric}_max"] = float(np.nanmax(values))
            row[f"{metric}_std"] = (
                float(np.nanstd(values, ddof=1))
                if len(values) > 1
                else 0.0
            )

        rows.append(row)

    result = pd.DataFrame(rows).sort_values(
        "severity_order"
    ).reset_index(drop=True)

    if len(result) != EXPECTED_SEVERITY_ROWS:
        raise AssertionError(
            f"Severity summary rows={len(result)}, "
            f"expected={EXPECTED_SEVERITY_ROWS}"
        )

    return result


def case_alert_rates_on_scenario_valid_dates(
    merged_time: pd.DataFrame,
) -> tuple[np.ndarray, np.ndarray]:
    scenario_valid = bool_array(
        merged_time["evaluation_time_valid_scenario"],
        label="paired.background.scenario_valid",
    )
    scenario_prediction = bool_array(
        merged_time["injected_parcel_prediction_scenario"],
        label="paired.background.scenario_prediction",
    )
    baseline_prediction = bool_array(
        merged_time["injected_parcel_prediction_baseline"],
        label="paired.background.baseline_prediction",
    )
    clean_control = merged_time[
        "pilot_case_type"
    ].astype(str).eq(
        "clean_control"
    ).to_numpy(dtype=bool)

    subset = merged_time[
        scenario_valid & clean_control
    ].copy()

    if subset.empty:
        raise AssertionError(
            "No valid clean-control rows for paired burden comparison."
        )

    baseline_rates: list[float] = []
    scenario_rates: list[float] = []

    for _, group in subset.groupby("case_uid", sort=False):
        baseline_rates.append(
            float(
                bool_array(
                    group[
                        "injected_parcel_prediction_baseline"
                    ],
                    label="paired.background.group.baseline",
                ).mean()
            )
        )
        scenario_rates.append(
            float(
                bool_array(
                    group[
                        "injected_parcel_prediction_scenario"
                    ],
                    label="paired.background.group.scenario",
                ).mean()
            )
        )

    if len(baseline_rates) != EXPECTED_CLEAN_CONTROL_CASES:
        raise AssertionError(
            f"Paired clean-control cases={len(baseline_rates)}, "
            f"expected={EXPECTED_CLEAN_CONTROL_CASES}"
        )

    return (
        np.asarray(baseline_rates, dtype=np.float64),
        np.asarray(scenario_rates, dtype=np.float64),
    )


def build_paired_tests(
    run_time: pd.DataFrame,
    run_case: pd.DataFrame,
    scenario_order: list[str],
) -> pd.DataFrame:
    time_required = {
        "scenario_id",
        "case_uid",
        "t_index_zero_based",
        "pilot_case_type",
        "injection_time_gt",
        "evaluation_time_valid",
        "injected_parcel_prediction",
    }
    case_required = {
        "scenario_id",
        "case_uid",
        "pilot_case_type",
        "event_detected_any_end_to_end",
    }
    require_columns(run_time, time_required, "run time")
    require_columns(run_case, case_required, "run case")

    baseline_time = run_time[
        run_time["scenario_id"].astype(str).eq(BASELINE_ID)
    ].copy()
    baseline_case = run_case[
        run_case["scenario_id"].astype(str).eq(BASELINE_ID)
    ].copy()

    if baseline_case["case_uid"].nunique() != EXPECTED_CASES:
        raise AssertionError("Baseline case count differs.")

    rows: list[dict[str, Any]] = []

    for scenario_id in scenario_order:
        if scenario_id == BASELINE_ID:
            continue

        scenario_time = run_time[
            run_time["scenario_id"].astype(str).eq(scenario_id)
        ].copy()
        scenario_case = run_case[
            run_case["scenario_id"].astype(str).eq(scenario_id)
        ].copy()

        merged_time = scenario_time.merge(
            baseline_time[
                [
                    "case_uid",
                    "t_index_zero_based",
                    "injected_parcel_prediction",
                    "evaluation_time_valid",
                ]
            ],
            on=["case_uid", "t_index_zero_based"],
            how="inner",
            suffixes=("_scenario", "_baseline"),
            validate="one_to_one",
        )

        if len(merged_time) != len(scenario_time):
            raise AssertionError(
                f"{scenario_id}: paired time rows differ."
            )

        scenario_valid = bool_array(
            merged_time["evaluation_time_valid_scenario"],
            label=f"{scenario_id}.scenario_valid",
        )
        injection_gt = bool_array(
            merged_time["injection_time_gt"],
            label=f"{scenario_id}.injection_gt",
        )
        core = merged_time["pilot_case_type"].astype(str).eq(
            "core_level_shift"
        ).to_numpy(dtype=bool)

        observed_core = scenario_valid & injection_gt & core
        scenario_event_prediction = bool_array(
            merged_time["injected_parcel_prediction_scenario"],
            label=f"{scenario_id}.event_prediction_scenario",
        )[observed_core]
        baseline_event_prediction = bool_array(
            merged_time["injected_parcel_prediction_baseline"],
            label=f"{scenario_id}.event_prediction_baseline",
        )[observed_core]

        event_test = exact_mcnemar(
            baseline_event_prediction,
            scenario_event_prediction,
        )
        rows.append(
            {
                "scenario_id": scenario_id,
                "severity_group_id": severity_group_id(scenario_id),
                "endpoint_id": "observed_event_time_detection",
                "endpoint_label": (
                    "Observed core event-time detection"
                ),
                "test_name": "exact_mcnemar",
                "comparison_unit": "retained core event dates",
                "sample_size": event_test["sample_size"],
                "baseline_rate_on_common_unit": float(
                    baseline_event_prediction.mean()
                ),
                "scenario_rate_on_common_unit": float(
                    scenario_event_prediction.mean()
                ),
                "scenario_minus_baseline_percentage_points": (
                    100.0
                    * (
                        float(scenario_event_prediction.mean())
                        - float(baseline_event_prediction.mean())
                    )
                ),
                "baseline_only": event_test["baseline_only"],
                "scenario_only": event_test["scenario_only"],
                "discordant_pairs": event_test["discordant_pairs"],
                "nonzero_pairs": np.nan,
                "test_statistic": np.nan,
                "p_value_raw": event_test["p_value_raw"],
            }
        )

        merged_case = scenario_case.merge(
            baseline_case[
                [
                    "case_uid",
                    "event_detected_any_end_to_end",
                ]
            ],
            on="case_uid",
            how="inner",
            suffixes=("_scenario", "_baseline"),
            validate="one_to_one",
        )
        core_cases = merged_case[
            merged_case["pilot_case_type"].astype(str).eq(
                "core_level_shift"
            )
        ]
        if len(core_cases) != EXPECTED_CORE_CASES:
            raise AssertionError(
                f"{scenario_id}: paired core cases differ."
            )

        baseline_any = bool_array(
            core_cases["event_detected_any_end_to_end_baseline"],
            label=f"{scenario_id}.baseline_any",
        )
        scenario_any = bool_array(
            core_cases["event_detected_any_end_to_end_scenario"],
            label=f"{scenario_id}.scenario_any",
        )
        any_test = exact_mcnemar(baseline_any, scenario_any)

        rows.append(
            {
                "scenario_id": scenario_id,
                "severity_group_id": severity_group_id(scenario_id),
                "endpoint_id": "end_to_end_event_any",
                "endpoint_label": (
                    "End-to-end core event-any detection"
                ),
                "test_name": "exact_mcnemar",
                "comparison_unit": "core cases",
                "sample_size": any_test["sample_size"],
                "baseline_rate_on_common_unit": float(
                    baseline_any.mean()
                ),
                "scenario_rate_on_common_unit": float(
                    scenario_any.mean()
                ),
                "scenario_minus_baseline_percentage_points": (
                    100.0
                    * (
                        float(scenario_any.mean())
                        - float(baseline_any.mean())
                    )
                ),
                "baseline_only": any_test["baseline_only"],
                "scenario_only": any_test["scenario_only"],
                "discordant_pairs": any_test["discordant_pairs"],
                "nonzero_pairs": np.nan,
                "test_statistic": np.nan,
                "p_value_raw": any_test["p_value_raw"],
            }
        )

        baseline_burden, scenario_burden = (
            case_alert_rates_on_scenario_valid_dates(merged_time)
        )
        burden_test = paired_wilcoxon(
            baseline_burden,
            scenario_burden,
        )
        rows.append(
            {
                "scenario_id": scenario_id,
                "severity_group_id": severity_group_id(scenario_id),
                "endpoint_id": "clean_control_background_burden",
                "endpoint_label": (
                    "Clean-control case background alert burden"
                ),
                "test_name": "paired_wilcoxon_pratt",
                "comparison_unit": (
                    "clean-control cases on scenario-valid dates"
                ),
                "sample_size": burden_test["sample_size"],
                "baseline_rate_on_common_unit": float(
                    baseline_burden.mean()
                ),
                "scenario_rate_on_common_unit": float(
                    scenario_burden.mean()
                ),
                "scenario_minus_baseline_percentage_points": (
                    100.0
                    * (
                        float(scenario_burden.mean())
                        - float(baseline_burden.mean())
                    )
                ),
                "baseline_only": np.nan,
                "scenario_only": np.nan,
                "discordant_pairs": np.nan,
                "nonzero_pairs": burden_test["nonzero_pairs"],
                "test_statistic": burden_test["statistic"],
                "p_value_raw": burden_test["p_value_raw"],
            }
        )

    result = pd.DataFrame(rows)
    if len(result) != EXPECTED_PAIRED_TEST_ROWS:
        raise AssertionError(
            f"Paired-test rows={len(result)}, "
            f"expected={EXPECTED_PAIRED_TEST_ROWS}"
        )

    result["p_value_holm"] = np.nan
    for endpoint_id, indices in result.groupby(
        "endpoint_id"
    ).groups.items():
        adjusted = holm_adjust(
            result.loc[indices, "p_value_raw"]
        )
        result.loc[indices, "p_value_holm"] = adjusted.to_numpy()

    result["significant_after_holm_0p05"] = (
        pd.to_numeric(
            result["p_value_holm"],
            errors="coerce",
        )
        < ALPHA
    )

    return result.sort_values(
        ["endpoint_id", "severity_group_id", "scenario_id"]
    ).reset_index(drop=True)



def build_unit_stability(
    independent_unit_summary: pd.DataFrame,
) -> pd.DataFrame:
    required = {
        "experiment_id",
        "scenario_id",
        "family",
        "severity_label",
        "replicate",
        "core_event_observation_retention_fraction",
        "core_observed_event_detection_rate",
        "core_event_any_detection_rate_end_to_end",
        "clean_control_background_alert_rate",
        "invalid_time_rows",
    }
    require_columns(
        independent_unit_summary,
        required,
        "independent unit summary",
    )

    frame = independent_unit_summary.copy()
    frame["severity_group_id"] = frame["scenario_id"].astype(
        str
    ).map(severity_group_id)
    frame["severity_order"] = frame["severity_group_id"].map(
        severity_order
    )
    frame["severity_group_label"] = frame[
        "severity_group_id"
    ].map(severity_label)

    rows: list[dict[str, Any]] = []

    for (
        experiment_id,
        group_id,
    ), subset in frame.groupby(
        ["experiment_id", "severity_group_id"],
        sort=False,
    ):
        expected_replicates = 1 if group_id == BASELINE_ID else 3
        if len(subset) != expected_replicates:
            raise AssertionError(
                f"{experiment_id}/{group_id}: "
                f"replicate count={len(subset)}"
            )

        row: dict[str, Any] = {
            "experiment_id": str(experiment_id),
            "severity_group_id": str(group_id),
            "severity_order": severity_order(str(group_id)),
            "severity_group_label": severity_label(str(group_id)),
            "family": str(subset["family"].iloc[0]),
            "replicate_count": int(len(subset)),
            "scenario_ids": ",".join(
                subset["scenario_id"].astype(str).tolist()
            ),
        }

        for metric in (
            "core_event_observation_retention_fraction",
            "core_observed_event_detection_rate",
            "core_event_any_detection_rate_end_to_end",
            "clean_control_background_alert_rate",
            "invalid_time_rows",
        ):
            values = pd.to_numeric(
                subset[metric],
                errors="coerce",
            ).to_numpy(dtype=np.float64)
            row[f"{metric}_mean"] = float(np.nanmean(values))
            row[f"{metric}_min"] = float(np.nanmin(values))
            row[f"{metric}_max"] = float(np.nanmax(values))

        rows.append(row)

    result = pd.DataFrame(rows).sort_values(
        ["severity_order", "experiment_id"]
    ).reset_index(drop=True)

    if len(result) != EXPECTED_UNIT_SEVERITY_ROWS:
        raise AssertionError(
            f"Unit-stability rows={len(result)}, "
            f"expected={EXPECTED_UNIT_SEVERITY_ROWS}"
        )

    return result


def claim_row(
    claim_id: str,
    topic: str,
    status: str,
    candidate_claim: str,
    evidence: str,
) -> dict[str, Any]:
    return {
        "claim_id": claim_id,
        "claim_topic": topic,
        "status": status,
        "candidate_claim": candidate_claim,
        "evidence_or_constraint": evidence,
    }


def build_claim_guardrails(
    replicate_primary: pd.DataFrame,
    severity_summary: pd.DataFrame,
    paired_tests: pd.DataFrame,
    audit_payload: dict[str, Any],
) -> pd.DataFrame:
    baseline = replicate_primary[
        replicate_primary["scenario_id"].eq(BASELINE_ID)
    ].iloc[0]
    nonbaseline = replicate_primary[
        ~replicate_primary["scenario_id"].eq(BASELINE_ID)
    ]
    cloud = replicate_primary[
        replicate_primary["family"].eq("cloud_occlusion_proxy")
    ]
    missing = replicate_primary[
        replicate_primary["family"].eq("missing_dates")
    ]
    combined = replicate_primary[
        replicate_primary["family"].eq(
            "combined_missing_cloud"
        )
    ]

    audit_complete = (
        audit_payload.get("status") == "passed"
        and int(
            audit_payload.get("counts", {}).get(
                "passed_case_scenario_rows",
                -1,
            )
        )
        == EXPECTED_AUDIT_ROWS
        and int(
            audit_payload.get("counts", {}).get(
                "failed_case_scenario_rows",
                -1,
            )
        )
        == 0
    )

    cloud_retention_exact = bool(
        np.allclose(
            pd.to_numeric(
                cloud[
                    "core_event_observation_retention_fraction"
                ],
                errors="raise",
            ).to_numpy(dtype=np.float64),
            1.0,
            atol=0.0,
            rtol=0.0,
        )
    )
    cloud_any_equal = bool(
        np.allclose(
            pd.to_numeric(
                cloud[
                    "core_event_any_detection_rate_end_to_end"
                ],
                errors="raise",
            ).to_numpy(dtype=np.float64),
            float(
                baseline[
                    "core_event_any_detection_rate_end_to_end"
                ]
            ),
            atol=0.0,
            rtol=0.0,
        )
    )

    baseline_event_rate = float(
        baseline["core_observed_event_detection_rate"]
    )
    missing_event_deviation = np.abs(
        pd.to_numeric(
            missing["core_observed_event_detection_rate"],
            errors="raise",
        ).to_numpy(dtype=np.float64)
        - baseline_event_rate
    )
    missing_within_one_pp = bool(
        np.max(missing_event_deviation) <= 0.01 + 1e-12
    )

    missing_means = severity_summary[
        severity_summary["severity_group_id"].isin(
            ["D10", "D20", "D30"]
        )
    ].sort_values("severity_order")
    missing_e2e = pd.to_numeric(
        missing_means[
            "core_event_any_detection_rate_end_to_end_mean"
        ],
        errors="raise",
    ).to_numpy(dtype=np.float64)
    missing_monotonic = bool(
        np.all(np.diff(missing_e2e) <= 1e-12)
    )

    combined_lower = bool(
        (
            pd.to_numeric(
                combined[
                    "core_event_any_detection_rate_end_to_end"
                ],
                errors="raise",
            )
            < float(
                baseline[
                    "core_event_any_detection_rate_end_to_end"
                ]
            )
        ).any()
    )

    boundary_zero = bool(
        np.allclose(
            pd.to_numeric(
                replicate_primary[
                    "boundary_conditional_incremental_trigger_rate"
                ],
                errors="coerce",
            ).fillna(0.0).to_numpy(dtype=np.float64),
            0.0,
            atol=0.0,
            rtol=0.0,
        )
    )

    burden_deviation = np.abs(
        pd.to_numeric(
            nonbaseline[
                "clean_control_background_alert_rate"
            ],
            errors="raise",
        ).to_numpy(dtype=np.float64)
        - float(
            baseline[
                "clean_control_background_alert_rate"
            ]
        )
    )
    burden_within_half_pp = bool(
        np.max(burden_deviation) <= 0.005 + 1e-12
    )

    significant_end_to_end = paired_tests[
        paired_tests["endpoint_id"].eq("end_to_end_event_any")
        & paired_tests["significant_after_holm_0p05"].astype(bool)
    ]

    rows = [
        claim_row(
            "R01",
            "independent_audit",
            "supported" if audit_complete else "not_supported",
            (
                "All 12,672 case-scenario results and 12,096 new "
                "prediction masks passed independent audit."
            ),
            (
                f"passed={audit_payload.get('counts', {}).get('passed_case_scenario_rows')}; "
                f"failed={audit_payload.get('counts', {}).get('failed_case_scenario_rows')}"
            ),
        ),
        claim_row(
            "R02",
            "cloud_event_observation",
            "supported" if cloud_retention_exact else "not_supported",
            (
                "The 10%-30% valid-pixel occlusion proxy preserved "
                "all core event-date observations."
            ),
            (
                "All nine cloud replicates have event-observation "
                "retention equal to 1.0."
            ),
        ),
        claim_row(
            "R03",
            "cloud_end_to_end_detection",
            "supported" if cloud_any_equal else "not_supported",
            (
                "Across the tested 10%-30% pixel-occlusion proxy, "
                "event-any end-to-end detection matched the baseline."
            ),
            (
                "All nine cloud replicates are compared with the "
                "frozen R00 baseline."
            ),
        ),
        claim_row(
            "R04",
            "missing_date_conditional_detection",
            (
                "supported_with_qualification"
                if missing_within_one_pp
                else "not_supported"
            ),
            (
                "Conditional on retained event observations, detection "
                "changed by no more than one percentage point under "
                "10%-30% date removal."
            ),
            (
                f"maximum absolute replicate deviation="
                f"{100.0 * float(np.max(missing_event_deviation)):.4f} pp"
            ),
        ),
        claim_row(
            "R05",
            "missing_date_end_to_end",
            "supported" if missing_monotonic else "not_supported",
            (
                "Mean end-to-end event-any detection declined "
                "monotonically as date removal increased from 10% "
                "to 30%."
            ),
            (
                "Severity means: "
                + ", ".join(f"{value:.6f}" for value in missing_e2e)
            ),
        ),
        claim_row(
            "R06",
            "combined_stress",
            (
                "supported_with_qualification"
                if combined_lower
                else "not_supported"
            ),
            (
                "The combined 20% date-removal and 20% pixel-occlusion "
                "condition reduced end-to-end detection in at least "
                "one deterministic replicate."
            ),
            (
                "Replicate-level descriptive result; not a population "
                "or universal claim."
            ),
        ),
        claim_row(
            "R07",
            "boundary_robustness",
            "supported" if boundary_zero else "not_supported",
            (
                "Boundary-only perturbations produced zero incremental "
                "parcel triggers in all 22 robustness conditions."
            ),
            "Conditional 0-to-1 boundary trigger endpoint.",
        ),
        claim_row(
            "R08",
            "background_burden_stability",
            (
                "supported_with_qualification"
                if burden_within_half_pp
                else "not_supported"
            ),
            (
                "Clean-control background alert burden remained within "
                "0.5 percentage points of the baseline across all "
                "nonbaseline conditions."
            ),
            (
                f"maximum absolute replicate deviation="
                f"{100.0 * float(np.max(burden_deviation)):.4f} pp"
            ),
        ),
        claim_row(
            "R09",
            "no_missing_date_effect",
            "not_supported",
            "Missing dates do not affect robustness performance.",
            (
                "Observation retention and end-to-end detection decline "
                "at stronger date-removal levels."
            ),
        ),
        claim_row(
            "R10",
            "real_cloud_language",
            "prohibited",
            "BA-PRPAD is proven robust to real cloud masks.",
            (
                "The experiment uses synthetic valid-pixel occlusion, "
                "not observed cloud geometry or radiometry."
            ),
        ),
        claim_row(
            "R11",
            "false_positive_language",
            "prohibited",
            (
                "The clean-control background alert rate is the "
                "false-positive rate."
            ),
            (
                "Clean controls are not confirmed real-world negatives; "
                "the endpoint is background alert burden."
            ),
        ),
        claim_row(
            "R12",
            "population_generalization",
            "prohibited",
            (
                "The deterministic semisynthetic holdout proves "
                "population-wide superiority."
            ),
            (
                f"Holm-significant end-to-end scenario comparisons="
                f"{len(significant_end_to_end)}; regardless, the "
                "holdout is not a random population sample."
            ),
        ),
    ]

    result = pd.DataFrame(rows)
    if len(result) != EXPECTED_CLAIM_ROWS:
        raise AssertionError("Claim-guardrail row count differs.")
    return result


def save_figure(
    figure: plt.Figure,
    png_path: Path,
    pdf_path: Path,
) -> None:
    figure.tight_layout()
    figure.savefig(
        png_path,
        dpi=600,
        bbox_inches="tight",
    )
    figure.savefig(
        pdf_path,
        bbox_inches="tight",
    )
    plt.close(figure)


def make_figures(
    severity_summary: pd.DataFrame,
    replicate_primary: pd.DataFrame,
    unit_stability: pd.DataFrame,
) -> None:
    baseline = severity_summary[
        severity_summary["severity_group_id"].eq(BASELINE_ID)
    ].iloc[0]

    missing = severity_summary[
        severity_summary["severity_group_id"].isin(
            ["D10", "D20", "D30"]
        )
    ].sort_values("severity_order")

    x_missing = np.asarray(
        [
            0.0,
            *(
                100.0
                * pd.to_numeric(
                    missing["missing_date_rate"],
                    errors="raise",
                ).to_numpy(dtype=np.float64)
            ).tolist(),
        ],
        dtype=np.float64,
    )
    retention_missing = np.asarray(
        [
            float(
                baseline[
                    "core_event_observation_retention_fraction_mean"
                ]
            ),
            *pd.to_numeric(
                missing[
                    "core_event_observation_retention_fraction_mean"
                ],
                errors="raise",
            ).to_numpy(dtype=np.float64).tolist(),
        ]
    )
    conditional_missing = np.asarray(
        [
            float(
                baseline[
                    "core_observed_event_detection_rate_mean"
                ]
            ),
            *pd.to_numeric(
                missing[
                    "core_observed_event_detection_rate_mean"
                ],
                errors="raise",
            ).to_numpy(dtype=np.float64).tolist(),
        ]
    )
    end_to_end_missing = np.asarray(
        [
            float(
                baseline[
                    "core_event_any_detection_rate_end_to_end_mean"
                ]
            ),
            *pd.to_numeric(
                missing[
                    "core_event_any_detection_rate_end_to_end_mean"
                ],
                errors="raise",
            ).to_numpy(dtype=np.float64).tolist(),
        ]
    )

    figure, axis = plt.subplots()
    axis.plot(
        x_missing,
        retention_missing,
        label="Event-observation retention",
    )
    axis.plot(
        x_missing,
        conditional_missing,
        label="Observed event-time detection",
    )
    axis.plot(
        x_missing,
        end_to_end_missing,
        label="End-to-end event-any detection",
    )
    axis.set_xlabel("Removed parcel dates (%)")
    axis.set_ylabel("Rate")
    axis.set_ylim(0.0, 1.03)
    axis.set_title("Missing-date robustness")
    axis.legend()
    axis.grid(True)
    save_figure(figure, FIGURE1_PNG, FIGURE1_PDF)

    cloud = severity_summary[
        severity_summary["severity_group_id"].isin(
            ["C10", "C20", "C30"]
        )
    ].sort_values("severity_order")
    x_cloud = np.asarray(
        [
            0.0,
            *(
                100.0
                * pd.to_numeric(
                    cloud["cloud_pixel_rate"],
                    errors="raise",
                ).to_numpy(dtype=np.float64)
            ).tolist(),
        ],
        dtype=np.float64,
    )
    cloud_conditional = np.asarray(
        [
            float(
                baseline[
                    "core_observed_event_detection_rate_mean"
                ]
            ),
            *pd.to_numeric(
                cloud[
                    "core_observed_event_detection_rate_mean"
                ],
                errors="raise",
            ).to_numpy(dtype=np.float64).tolist(),
        ]
    )
    cloud_end_to_end = np.asarray(
        [
            float(
                baseline[
                    "core_event_any_detection_rate_end_to_end_mean"
                ]
            ),
            *pd.to_numeric(
                cloud[
                    "core_event_any_detection_rate_end_to_end_mean"
                ],
                errors="raise",
            ).to_numpy(dtype=np.float64).tolist(),
        ]
    )
    cloud_burden = np.asarray(
        [
            float(
                baseline[
                    "clean_control_background_alert_rate_mean"
                ]
            ),
            *pd.to_numeric(
                cloud[
                    "clean_control_background_alert_rate_mean"
                ],
                errors="raise",
            ).to_numpy(dtype=np.float64).tolist(),
        ]
    )

    figure, axis = plt.subplots()
    axis.plot(
        x_cloud,
        cloud_conditional,
        label="Observed event-time detection",
    )
    axis.plot(
        x_cloud,
        cloud_end_to_end,
        label="End-to-end event-any detection",
    )
    axis.plot(
        x_cloud,
        cloud_burden,
        label="Clean-control background burden",
    )
    axis.set_xlabel("Occluded valid target-parcel pixels (%)")
    axis.set_ylabel("Rate")
    axis.set_ylim(0.0, 1.03)
    axis.set_title("Valid-pixel occlusion proxy robustness")
    axis.legend()
    axis.grid(True)
    save_figure(figure, FIGURE2_PNG, FIGURE2_PDF)

    nonbaseline = replicate_primary[
        ~replicate_primary["scenario_id"].eq(BASELINE_ID)
    ].copy()
    x = pd.to_numeric(
        nonbaseline[
            "core_event_observation_retention_fraction"
        ],
        errors="raise",
    ).to_numpy(dtype=np.float64)
    y = pd.to_numeric(
        nonbaseline[
            "core_event_any_detection_rate_end_to_end"
        ],
        errors="raise",
    ).to_numpy(dtype=np.float64)

    figure, axis = plt.subplots()
    axis.scatter(x, y)
    for x_value, y_value, scenario_id in zip(
        x,
        y,
        nonbaseline["scenario_id"].astype(str),
    ):
        axis.annotate(
            scenario_id,
            (x_value, y_value),
            fontsize=7,
        )
    axis.set_xlabel("Core event-observation retention")
    axis.set_ylabel("End-to-end event-any detection")
    axis.set_title("Observation retention and end-to-end detection")
    axis.grid(True)
    save_figure(figure, FIGURE3_PNG, FIGURE3_PDF)

    pivot = unit_stability.pivot(
        index="severity_group_label",
        columns="experiment_id",
        values=(
            "core_event_any_detection_rate_end_to_end_mean"
        ),
    )
    order_labels = [
        severity_label(group_id)
        for group_id in (
            BASELINE_ID,
            "D10",
            "D20",
            "D30",
            "C10",
            "C20",
            "C30",
            "DC20C20",
        )
    ]
    pivot = pivot.reindex(order_labels)

    figure, axis = plt.subplots(
        figsize=(9, 6)
    )
    image = axis.imshow(
        pivot.to_numpy(dtype=np.float64),
        aspect="auto",
        vmin=0.0,
        vmax=1.0,
    )
    axis.set_xticks(np.arange(len(pivot.columns)))
    axis.set_xticklabels(pivot.columns, rotation=45, ha="right")
    axis.set_yticks(np.arange(len(pivot.index)))
    axis.set_yticklabels(pivot.index)
    axis.set_title("Six-unit end-to-end event-any stability")

    values = pivot.to_numpy(dtype=np.float64)
    for row_index in range(values.shape[0]):
        for column_index in range(values.shape[1]):
            axis.text(
                column_index,
                row_index,
                f"{values[row_index, column_index]:.3f}",
                ha="center",
                va="center",
                fontsize=7,
            )
    figure.colorbar(image, ax=axis, label="Detection rate")
    save_figure(figure, FIGURE4_PNG, FIGURE4_PDF)



def main() -> None:
    print("=" * 120)
    print(
        "STAGE 19D — FINAL FREEZE OF MISSING-DATE / "
        "CLOUD-OCCLUSION ROBUSTNESS"
    )
    print("=" * 120)
    print(f"Project root : {ROOT}")
    print(f"Run dir      : {RUN_DIR}")
    print(f"Audit dir    : {AUDIT_DIR}")
    print(f"Output dir   : {OUT_DIR}")
    print(f"Force        : {FORCE}")
    print("=" * 120)

    inputs = (
        STAGE19A_PATH,
        STAGE19B_PATH,
        STAGE19C_PATH,
        RUN_TIME_PATH,
        RUN_CASE_PATH,
        RUN_SUMMARY_PATH,
        RUN_UNIT_SUMMARY_PATH,
        RUN_MANIFEST_PATH,
        AUDIT_DETAIL_PATH,
        AUDIT_FAILURE_PATH,
        AUDIT_SUMMARY_PATH,
        AUDIT_UNIT_SUMMARY_PATH,
        AUDIT_STRUCTURAL_PATH,
        AUDIT_JSON_PATH,
    )
    for input_path in inputs:
        require_path(input_path)

    expected_script_hashes = {
        STAGE19A_PATH: STAGE19A_SHA256,
        STAGE19B_PATH: STAGE19B_SHA256,
        STAGE19C_PATH: STAGE19C_SHA256,
    }
    for script_path, expected_hash in expected_script_hashes.items():
        actual_hash = sha256_file(script_path)
        if actual_hash != expected_hash:
            raise AssertionError(
                f"Frozen script hash changed: {script_path.name}\n"
                f"actual={actual_hash}\nexpected={expected_hash}"
            )

    run_manifest = load_json(RUN_MANIFEST_PATH)
    audit_payload = load_json(AUDIT_JSON_PATH)

    if run_manifest.get("status") != "passed":
        raise AssertionError("Stage-19b run manifest did not pass.")
    if audit_payload.get("status") != "passed":
        raise AssertionError("Stage-19c independent audit did not pass.")

    run_hash_mapping = {
        "combined_time": RUN_TIME_PATH,
        "combined_case": RUN_CASE_PATH,
        "scenario_summary": RUN_SUMMARY_PATH,
        "unit_summary": RUN_UNIT_SUMMARY_PATH,
    }
    for key, input_path in run_hash_mapping.items():
        expected_hash = run_manifest.get(
            "output_hashes",
            {},
        ).get(key)
        actual_hash = sha256_file(input_path)
        if actual_hash != expected_hash:
            raise AssertionError(
                f"Stage-19b output hash mismatch: {key}"
            )

    audit_hash_mapping = {
        "detail": AUDIT_DETAIL_PATH,
        "failures": AUDIT_FAILURE_PATH,
        "scenario_summary": AUDIT_SUMMARY_PATH,
        "unit_summary": AUDIT_UNIT_SUMMARY_PATH,
        "structural_checks": AUDIT_STRUCTURAL_PATH,
    }
    for key, input_path in audit_hash_mapping.items():
        expected_hash = audit_payload.get(
            "output_hashes",
            {},
        ).get(key)
        actual_hash = sha256_file(input_path)
        if actual_hash != expected_hash:
            raise AssertionError(
                f"Stage-19c output hash mismatch: {key}"
            )

    audit_counts = audit_payload.get("counts", {})
    expected_audit_counts = {
        "unique_cases": EXPECTED_CASES,
        "scenarios": EXPECTED_SCENARIOS,
        "audited_case_scenario_rows": EXPECTED_AUDIT_ROWS,
        "passed_case_scenario_rows": EXPECTED_AUDIT_ROWS,
        "failed_case_scenario_rows": 0,
        "new_prediction_masks_audited": EXPECTED_NEW_MASKS,
        "formal_baseline_masks_verified": EXPECTED_FORMAL_MASKS,
        "scenario_summary_rows": EXPECTED_SCENARIOS,
        "unit_summary_rows": EXPECTED_UNIT_ROWS,
    }
    for key, expected in expected_audit_counts.items():
        observed = int(audit_counts.get(key, -1))
        if observed != expected:
            raise AssertionError(
                f"Stage-19c count {key}={observed}, "
                f"expected={expected}"
            )

    final_outputs = (
        REPLICATE_NPY,
        REPLICATE_CSV,
        REPLICATE_TEX,
        SEVERITY_NPY,
        SEVERITY_CSV,
        SEVERITY_TEX,
        PAIRED_NPY,
        PAIRED_CSV,
        PAIRED_TEX,
        UNIT_NPY,
        UNIT_CSV,
        CLAIM_NPY,
        CLAIM_CSV,
        FIGURE1_PNG,
        FIGURE1_PDF,
        FIGURE2_PNG,
        FIGURE2_PDF,
        FIGURE3_PNG,
        FIGURE3_PDF,
        FIGURE4_PNG,
        FIGURE4_PDF,
        FINAL_AUDIT_JSON,
    )
    existing = [path for path in final_outputs if path.exists()]
    if existing and not FORCE:
        raise FileExistsError(
            "Stage-19d final outputs already exist. "
            "Move only these files before rebuilding:\n"
            + "\n".join(str(path) for path in existing)
        )
    if FORCE:
        for output_path in existing:
            output_path.unlink()

    run_time = read_table(RUN_TIME_PATH)
    run_case = read_table(RUN_CASE_PATH)
    run_summary = read_table(RUN_SUMMARY_PATH)
    run_unit_summary = read_table(RUN_UNIT_SUMMARY_PATH)

    audit_detail = read_table(AUDIT_DETAIL_PATH)
    audit_failures = read_table(AUDIT_FAILURE_PATH)
    independent_summary = read_table(AUDIT_SUMMARY_PATH)
    independent_unit_summary = read_table(
        AUDIT_UNIT_SUMMARY_PATH
    )
    structural = read_table(AUDIT_STRUCTURAL_PATH)

    if len(run_time) != int(
        run_manifest.get("counts", {}).get(
            "combined_time_rows",
            -1,
        )
    ):
        raise AssertionError("Run time-row count differs.")
    if len(run_case) != EXPECTED_AUDIT_ROWS:
        raise AssertionError("Run case-row count differs.")
    if len(run_summary) != EXPECTED_SCENARIOS:
        raise AssertionError("Run summary-row count differs.")
    if len(run_unit_summary) != EXPECTED_UNIT_ROWS:
        raise AssertionError("Run unit-summary row count differs.")
    if len(audit_detail) != EXPECTED_AUDIT_ROWS:
        raise AssertionError("Audit-detail row count differs.")
    if not audit_failures.empty:
        raise AssertionError(
            f"Independent audit failure rows={len(audit_failures)}"
        )
    if len(independent_summary) != EXPECTED_SCENARIOS:
        raise AssertionError(
            "Independent summary-row count differs."
        )
    if len(independent_unit_summary) != EXPECTED_UNIT_ROWS:
        raise AssertionError(
            "Independent unit-summary row count differs."
        )

    if not bool_array(
        audit_detail["audit_passed"],
        label="audit_detail.audit_passed",
    ).all():
        raise AssertionError("An independent audit row failed.")
    if not bool_array(
        structural["passed"],
        label="structural.passed",
    ).all():
        raise AssertionError("A structural audit check failed.")

    scenario_order = (
        independent_summary["scenario_id"].astype(str).tolist()
    )
    if len(scenario_order) != len(set(scenario_order)):
        raise AssertionError("Independent summary scenario IDs repeat.")
    if BASELINE_ID not in scenario_order:
        raise AssertionError("Baseline scenario is missing.")

    replicate_primary = build_replicate_primary(
        independent_summary
    )
    severity_summary = build_severity_summary(
        replicate_primary
    )
    paired_tests = build_paired_tests(
        run_time,
        run_case,
        scenario_order,
    )
    unit_stability = build_unit_stability(
        independent_unit_summary
    )
    claim_guardrails = build_claim_guardrails(
        replicate_primary,
        severity_summary,
        paired_tests,
        audit_payload,
    )

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    save_table(
        replicate_primary,
        REPLICATE_NPY,
        REPLICATE_CSV,
    )
    save_table(
        severity_summary,
        SEVERITY_NPY,
        SEVERITY_CSV,
    )
    save_table(
        paired_tests,
        PAIRED_NPY,
        PAIRED_CSV,
    )
    save_table(
        unit_stability,
        UNIT_NPY,
        UNIT_CSV,
    )
    save_table(
        claim_guardrails,
        CLAIM_NPY,
        CLAIM_CSV,
    )

    write_latex_table(
        replicate_primary,
        REPLICATE_TEX,
        columns=[
            "scenario_id",
            "core_event_observation_retention_fraction",
            "core_observed_event_detection_rate",
            "core_event_any_detection_rate_end_to_end",
            "boundary_conditional_incremental_trigger_rate",
            "clean_control_background_alert_rate",
        ],
    )
    write_latex_table(
        severity_summary,
        SEVERITY_TEX,
        columns=[
            "severity_group_label",
            "replicate_count",
            "core_event_observation_retention_fraction_mean",
            "core_observed_event_detection_rate_mean",
            "core_event_any_detection_rate_end_to_end_mean",
            "clean_control_background_alert_rate_mean",
        ],
    )
    write_latex_table(
        paired_tests,
        PAIRED_TEX,
        columns=[
            "scenario_id",
            "endpoint_id",
            "scenario_minus_baseline_percentage_points",
            "p_value_raw",
            "p_value_holm",
            "significant_after_holm_0p05",
        ],
        float_digits=6,
    )

    make_figures(
        severity_summary,
        replicate_primary,
        unit_stability,
    )

    figure_paths = (
        FIGURE1_PNG,
        FIGURE1_PDF,
        FIGURE2_PNG,
        FIGURE2_PDF,
        FIGURE3_PNG,
        FIGURE3_PDF,
        FIGURE4_PNG,
        FIGURE4_PDF,
    )
    for figure_path in figure_paths:
        require_path(figure_path)
        if figure_path.stat().st_size <= 0:
            raise AssertionError(
                f"Figure is empty: {figure_path}"
            )

    significant_counts = (
        paired_tests[
            paired_tests[
                "significant_after_holm_0p05"
            ].astype(bool)
        ]
        .groupby("endpoint_id")
        .size()
        .to_dict()
    )

    baseline = replicate_primary[
        replicate_primary["scenario_id"].eq(BASELINE_ID)
    ].iloc[0]
    d30 = severity_summary[
        severity_summary["severity_group_id"].eq("D30")
    ].iloc[0]
    cloud30 = severity_summary[
        severity_summary["severity_group_id"].eq("C30")
    ].iloc[0]
    combined = severity_summary[
        severity_summary["severity_group_id"].eq("DC20C20")
    ].iloc[0]

    final_audit = {
        "status": "passed",
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "project_root": str(ROOT),
        "output_directory": str(OUT_DIR),
        "input_hashes": {
            "stage19a_script": sha256_file(STAGE19A_PATH),
            "stage19b_script": sha256_file(STAGE19B_PATH),
            "stage19c_script": sha256_file(STAGE19C_PATH),
            "run_time": sha256_file(RUN_TIME_PATH),
            "run_case": sha256_file(RUN_CASE_PATH),
            "run_summary": sha256_file(RUN_SUMMARY_PATH),
            "run_unit_summary": sha256_file(
                RUN_UNIT_SUMMARY_PATH
            ),
            "run_manifest": sha256_file(RUN_MANIFEST_PATH),
            "audit_detail": sha256_file(AUDIT_DETAIL_PATH),
            "audit_failures": sha256_file(AUDIT_FAILURE_PATH),
            "audit_summary": sha256_file(AUDIT_SUMMARY_PATH),
            "audit_unit_summary": sha256_file(
                AUDIT_UNIT_SUMMARY_PATH
            ),
            "audit_structural": sha256_file(
                AUDIT_STRUCTURAL_PATH
            ),
            "audit_json": sha256_file(AUDIT_JSON_PATH),
        },
        "counts": {
            "replicate_primary_rows": int(len(replicate_primary)),
            "severity_summary_rows": int(len(severity_summary)),
            "paired_test_rows": int(len(paired_tests)),
            "unit_stability_rows": int(len(unit_stability)),
            "claim_guardrail_rows": int(len(claim_guardrails)),
            "publication_figures_png": 4,
            "publication_figures_pdf": 4,
        },
        "paired_testing": {
            "observed_event_time_detection": (
                "Exact McNemar on scenario-observed core event dates; "
                "baseline restricted to the same dates."
            ),
            "end_to_end_event_any": (
                "Exact McNemar on the same 192 core cases."
            ),
            "clean_control_background_burden": (
                "Paired Wilcoxon-Pratt on per-case alert rates; "
                "baseline restricted to scenario-valid dates."
            ),
            "holm_scope": (
                "Separately within each endpoint across 21 "
                "nonbaseline scenarios."
            ),
            "alpha": ALPHA,
            "significant_after_holm_counts": significant_counts,
        },
        "headline_descriptive_results": {
            "baseline": {
                "event_observation_retention": float(
                    baseline[
                        "core_event_observation_retention_fraction"
                    ]
                ),
                "observed_event_time_detection": float(
                    baseline[
                        "core_observed_event_detection_rate"
                    ]
                ),
                "end_to_end_event_any_detection": float(
                    baseline[
                        "core_event_any_detection_rate_end_to_end"
                    ]
                ),
                "clean_control_background_burden": float(
                    baseline[
                        "clean_control_background_alert_rate"
                    ]
                ),
            },
            "d30_replicate_mean": {
                "event_observation_retention": float(
                    d30[
                        "core_event_observation_retention_fraction_mean"
                    ]
                ),
                "observed_event_time_detection": float(
                    d30[
                        "core_observed_event_detection_rate_mean"
                    ]
                ),
                "end_to_end_event_any_detection": float(
                    d30[
                        "core_event_any_detection_rate_end_to_end_mean"
                    ]
                ),
                "clean_control_background_burden": float(
                    d30[
                        "clean_control_background_alert_rate_mean"
                    ]
                ),
            },
            "c30_replicate_mean": {
                "event_observation_retention": float(
                    cloud30[
                        "core_event_observation_retention_fraction_mean"
                    ]
                ),
                "observed_event_time_detection": float(
                    cloud30[
                        "core_observed_event_detection_rate_mean"
                    ]
                ),
                "end_to_end_event_any_detection": float(
                    cloud30[
                        "core_event_any_detection_rate_end_to_end_mean"
                    ]
                ),
                "clean_control_background_burden": float(
                    cloud30[
                        "clean_control_background_alert_rate_mean"
                    ]
                ),
            },
            "combined_20_20_replicate_mean": {
                "event_observation_retention": float(
                    combined[
                        "core_event_observation_retention_fraction_mean"
                    ]
                ),
                "observed_event_time_detection": float(
                    combined[
                        "core_observed_event_detection_rate_mean"
                    ]
                ),
                "end_to_end_event_any_detection": float(
                    combined[
                        "core_event_any_detection_rate_end_to_end_mean"
                    ]
                ),
                "clean_control_background_burden": float(
                    combined[
                        "clean_control_background_alert_rate_mean"
                    ]
                ),
            },
        },
        "verification": {
            "detector_rerun": False,
            "benchmark_regenerated": False,
            "perturbations_regenerated": False,
            "prediction_masks_rewritten": False,
            "independent_audit_required_and_passed": True,
            "replicate_realizations_treated_as_independent_population_samples": False,
            "cloud_proxy_is_real_cloud_mask": False,
            "clean_control_metric_is_confirmed_fpr": False,
            "population_superiority_claim_permitted": False,
        },
        "output_hashes": {
            "replicate_primary": sha256_file(REPLICATE_NPY),
            "severity_summary": sha256_file(SEVERITY_NPY),
            "paired_tests": sha256_file(PAIRED_NPY),
            "unit_stability": sha256_file(UNIT_NPY),
            "claim_guardrails": sha256_file(CLAIM_NPY),
            "figure1_png": sha256_file(FIGURE1_PNG),
            "figure1_pdf": sha256_file(FIGURE1_PDF),
            "figure2_png": sha256_file(FIGURE2_PNG),
            "figure2_pdf": sha256_file(FIGURE2_PDF),
            "figure3_png": sha256_file(FIGURE3_PNG),
            "figure3_pdf": sha256_file(FIGURE3_PDF),
            "figure4_png": sha256_file(FIGURE4_PNG),
            "figure4_pdf": sha256_file(FIGURE4_PDF),
        },
    }

    FINAL_AUDIT_JSON.write_text(
        json.dumps(
            final_audit,
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    display_severity_columns = [
        "severity_group_id",
        "core_event_observation_retention_fraction_mean",
        "core_observed_event_detection_rate_mean",
        "core_event_any_detection_rate_end_to_end_mean",
        "boundary_conditional_incremental_trigger_rate_mean",
        "clean_control_background_alert_rate_mean",
    ]

    print("\n" + "=" * 120)
    print(
        "STAGE 19D ROBUSTNESS FINAL FREEZE PASSED"
    )
    print("=" * 120)
    print(f"Replicate primary rows : {len(replicate_primary):,}")
    print(f"Severity summary rows  : {len(severity_summary):,}")
    print(f"Paired test rows       : {len(paired_tests):,}")
    print(f"Unit-stability rows    : {len(unit_stability):,}")
    print(f"Claim rows             : {len(claim_guardrails):,}")
    print("Figures                : 4 PNG + 4 PDF")
    print("\nSEVERITY-LEVEL ROBUSTNESS SUMMARY")
    print(
        severity_summary[
            display_severity_columns
        ].to_string(index=False)
    )
    print("\nCLAIM GUARDRAILS")
    print(
        claim_guardrails[
            [
                "claim_id",
                "claim_topic",
                "status",
                "candidate_claim",
            ]
        ].to_string(index=False)
    )
    print(f"\nReplicate NPY : {REPLICATE_NPY}")
    print(f"Severity NPY  : {SEVERITY_NPY}")
    print(f"Paired NPY    : {PAIRED_NPY}")
    print(f"Audit JSON    : {FINAL_AUDIT_JSON}")


if __name__ == "__main__":
    main()
