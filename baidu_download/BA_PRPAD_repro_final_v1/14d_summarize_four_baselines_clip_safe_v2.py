# -*- coding: utf-8 -*-
"""Summarize four audited formal baselines on clip-safe pilot v2.

This script does not rerun any baseline. It requires the completed 14b run and
the passed 14c independent audit, then computes metrics with the same paired
interpretation used for BA-PRPAD:

- core post-injection detection;
- core clean 0 -> injected 1 attributable activation;
- boundary-only clean 0 -> injected 1 incremental false triggers;
- pre-existing clean 1 -> injected 1 alerts reported separately;
- clean-control alerts reported as background alert burden, not confirmed FPR.

Outputs
-------
output_npy_v1/13_semisynthetic_results_v1/
    pilot_clip_safe_v2_four_baselines/
        four_baseline_interpretable_metrics.npy/.csv
        four_baseline_event_diagnostics.npy/.csv
        four_baseline_unit_interpretable_summary.npy/.csv
        four_baseline_interpretation_audit.json

Run from project root:
    python .\14d_summarize_four_baselines_clip_safe_v2.py
"""

from __future__ import annotations

import hashlib
import json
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
        "Could not locate project root. Store this script in the project root "
        "or in its semisynthetic subdirectory."
    )


PROJECT_ROOT = resolve_project_root()
RESULT_DIR = (
    PROJECT_ROOT
    / "output_npy_v1"
    / "13_semisynthetic_results_v1"
    / "pilot_clip_safe_v2_four_baselines"
)

TIME_PATH = RESULT_DIR / "four_baseline_time_predictions.npy"
CASE_PATH = RESULT_DIR / "four_baseline_case_summary.npy"
RUN_AUDIT_PATH = RESULT_DIR / "four_baseline_run_audit.json"
INDEPENDENT_AUDIT_PATH = RESULT_DIR / "four_baseline_independent_audit.json"

METRICS_NPY = RESULT_DIR / "four_baseline_interpretable_metrics.npy"
METRICS_CSV = RESULT_DIR / "four_baseline_interpretable_metrics.csv"

DIAGNOSTICS_NPY = RESULT_DIR / "four_baseline_event_diagnostics.npy"
DIAGNOSTICS_CSV = RESULT_DIR / "four_baseline_event_diagnostics.csv"

UNIT_NPY = RESULT_DIR / "four_baseline_unit_interpretable_summary.npy"
UNIT_CSV = RESULT_DIR / "four_baseline_unit_interpretable_summary.csv"

AUDIT_JSON = RESULT_DIR / "four_baseline_interpretation_audit.json"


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


def require_columns(
    frame: pd.DataFrame,
    required: set[str],
    label: str,
) -> None:
    missing = sorted(required - set(frame.columns))
    if missing:
        raise KeyError(f"{label} missing columns: {missing}")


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
            "value": safe_ratio(numerator, denominator),
            "is_primary": bool(is_primary),
            "interpretation": interpretation,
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
    if (
        zero_to_one
        + one_to_one
        + zero_to_zero
        + one_to_zero
        != total
    ):
        raise AssertionError(
            f"{label}: transition total does not equal event-time total."
        )
    if clean_positive != one_to_one + one_to_zero:
        raise AssertionError(
            f"{label}: clean positives != 1->1 + 1->0."
        )
    if injected_positive != zero_to_one + one_to_one:
        raise AssertionError(
            f"{label}: injected positives != 0->1 + 1->1."
        )
    if total - clean_positive != zero_to_one + zero_to_zero:
        raise AssertionError(
            f"{label}: clean negatives != 0->1 + 0->0."
        )
    if total - injected_positive != zero_to_zero + one_to_zero:
        raise AssertionError(
            f"{label}: injected negatives != 0->0 + 1->0."
        )


def summarize_method(
    method: str,
    times: pd.DataFrame,
    cases: pd.DataFrame,
) -> tuple[
    list[dict[str, Any]],
    list[dict[str, Any]],
    list[dict[str, Any]],
    dict[str, Any],
]:
    method_times = times[
        times["method"].eq(method)
    ].copy()
    method_cases = cases[
        cases["method"].eq(method)
    ].copy()

    if len(method_cases) != 120:
        raise AssertionError(
            f"{method}: case rows={len(method_cases)}, expected=120"
        )
    if len(method_times) != 4569:
        raise AssertionError(
            f"{method}: time rows={len(method_times)}, expected=4569"
        )
    if method_cases["case_uid"].nunique() != 120:
        raise AssertionError(
            f"{method}: case_uid count is not 120."
        )

    core_times = method_times[
        method_times["pilot_case_type"].eq("core_level_shift")
        & method_times["injection_time_gt"].astype(bool)
    ].copy()
    boundary_times = method_times[
        method_times["pilot_case_type"].eq("boundary_only")
        & method_times["injection_time_gt"].astype(bool)
    ].copy()
    clean_control_times = method_times[
        method_times["pilot_case_type"].eq("clean_control")
    ].copy()
    core_non_event_times = method_times[
        method_times["pilot_case_type"].eq("core_level_shift")
        & ~method_times["injection_time_gt"].astype(bool)
    ].copy()
    all_clean_copy_times = method_times.copy()

    core_cases = method_cases[
        method_cases["pilot_case_type"].eq("core_level_shift")
    ].copy()
    boundary_cases = method_cases[
        method_cases["pilot_case_type"].eq("boundary_only")
    ].copy()
    clean_cases = method_cases[
        method_cases["pilot_case_type"].eq("clean_control")
    ].copy()

    if len(core_times) != 144:
        raise AssertionError(
            f"{method}: core event rows={len(core_times)}, expected=144"
        )
    if len(boundary_times) != 108:
        raise AssertionError(
            f"{method}: boundary event rows={len(boundary_times)}, expected=108"
        )
    if len(core_cases) != 48:
        raise AssertionError(
            f"{method}: core cases={len(core_cases)}, expected=48"
        )
    if len(boundary_cases) != 36:
        raise AssertionError(
            f"{method}: boundary cases={len(boundary_cases)}, expected=36"
        )
    if len(clean_cases) != 36:
        raise AssertionError(
            f"{method}: clean cases={len(clean_cases)}, expected=36"
        )
    if not clean_control_times[
        "injection_time_gt"
    ].astype(bool).eq(False).all():
        raise AssertionError(
            f"{method}: clean controls unexpectedly contain injection windows."
        )

    core_detected_times = int(
        core_times["injected_parcel_prediction"].astype(bool).sum()
    )
    core_clean_detected_times = int(
        core_times["clean_parcel_prediction"].astype(bool).sum()
    )
    boundary_detected_times = int(
        boundary_times["injected_parcel_prediction"].astype(bool).sum()
    )
    boundary_clean_detected_times = int(
        boundary_times["clean_parcel_prediction"].astype(bool).sum()
    )

    core_any = int(
        core_cases["injected_event_positive_count"].gt(0).sum()
    )
    core_majority = int(
        (
            core_cases["injected_event_positive_count"]
            >= np.ceil(core_cases["event_time_count"] / 2.0)
        ).sum()
    )
    core_complete = int(
        (
            core_cases["injected_event_positive_count"]
            == core_cases["event_time_count"]
        ).sum()
    )

    z01_core = int(core_cases["paired_event_zero_to_one"].sum())
    o11_core = int(core_cases["paired_event_one_to_one"].sum())
    z00_core = int(core_cases["paired_event_zero_to_zero"].sum())
    o10_core = int(core_cases["paired_event_one_to_zero"].sum())

    z01_boundary = int(
        boundary_cases["paired_event_zero_to_one"].sum()
    )
    o11_boundary = int(
        boundary_cases["paired_event_one_to_one"].sum()
    )
    z00_boundary = int(
        boundary_cases["paired_event_zero_to_zero"].sum()
    )
    o10_boundary = int(
        boundary_cases["paired_event_one_to_zero"].sum()
    )

    assert_transition_accounting(
        label=f"{method} core windows",
        total=len(core_times),
        clean_positive=core_clean_detected_times,
        injected_positive=core_detected_times,
        zero_to_one=z01_core,
        one_to_one=o11_core,
        zero_to_zero=z00_core,
        one_to_zero=o10_core,
    )
    assert_transition_accounting(
        label=f"{method} boundary windows",
        total=len(boundary_times),
        clean_positive=boundary_clean_detected_times,
        injected_positive=boundary_detected_times,
        zero_to_one=z01_boundary,
        one_to_one=o11_boundary,
        zero_to_zero=z00_boundary,
        one_to_zero=o10_boundary,
    )

    core_clean_negative_times = z01_core + z00_core
    boundary_clean_negative_times = z01_boundary + z00_boundary

    core_incremental_any = int(
        core_cases["paired_event_zero_to_one"].gt(0).sum()
    )
    core_incremental_majority = int(
        (
            core_cases["paired_event_zero_to_one"]
            >= np.ceil(core_cases["event_time_count"] / 2.0)
        ).sum()
    )
    core_incremental_complete = int(
        (
            core_cases["paired_event_zero_to_one"]
            == core_cases["event_time_count"]
        ).sum()
    )

    boundary_incremental_any = int(
        boundary_cases["paired_event_zero_to_one"].gt(0).sum()
    )
    boundary_incremental_majority = int(
        (
            boundary_cases["paired_event_zero_to_one"]
            >= np.ceil(boundary_cases["event_time_count"] / 2.0)
        ).sum()
    )
    boundary_incremental_complete = int(
        (
            boundary_cases["paired_event_zero_to_one"]
            == boundary_cases["event_time_count"]
        ).sum()
    )

    clean_cases_with_any_alert = int(
        clean_cases["injected_parcel_positive_count"].gt(0).sum()
    )
    clean_control_alert_times = int(
        clean_control_times["injected_parcel_prediction"].astype(bool).sum()
    )
    all_clean_copy_alert_times = int(
        all_clean_copy_times["clean_parcel_prediction"].astype(bool).sum()
    )
    core_non_event_alert_times = int(
        core_non_event_times["clean_parcel_prediction"].astype(bool).sum()
    )

    metric_rows: list[dict[str, Any]] = []

    add_metric(
        metric_rows,
        method=method,
        metric_group="core_post_injection_detection",
        metric_name="event_time_detection_rate",
        numerator=core_detected_times,
        denominator=len(core_times),
        interpretation=(
            "Post-injection parcel-positive rate over 144 core event-times; "
            "includes newly activated 0->1 and persistent 1->1 alerts."
        ),
        is_primary=True,
    )
    add_metric(
        metric_rows,
        method=method,
        metric_group="core_post_injection_detection",
        metric_name="event_any_detection_rate",
        numerator=core_any,
        denominator=len(core_cases),
        interpretation=(
            "Core events with at least one post-injection parcel alert."
        ),
        is_primary=True,
    )
    add_metric(
        metric_rows,
        method=method,
        metric_group="core_post_injection_detection",
        metric_name="event_majority_detection_rate",
        numerator=core_majority,
        denominator=len(core_cases),
        interpretation=(
            "Core events with at least two of three post-injection event-times detected."
        ),
        is_primary=True,
    )
    add_metric(
        metric_rows,
        method=method,
        metric_group="core_post_injection_detection",
        metric_name="event_complete_detection_rate",
        numerator=core_complete,
        denominator=len(core_cases),
        interpretation=(
            "Core events with all three post-injection event-times detected."
        ),
        is_primary=False,
    )

    add_metric(
        metric_rows,
        method=method,
        metric_group="core_paired_injection_effect",
        metric_name="new_activation_rate_all_event_times",
        numerator=z01_core,
        denominator=len(core_times),
        interpretation=(
            "Clean 0 -> injected 1 transitions over all core event-times."
        ),
        is_primary=True,
    )
    add_metric(
        metric_rows,
        method=method,
        metric_group="core_paired_injection_effect",
        metric_name="new_activation_rate_clean_negative_times",
        numerator=z01_core,
        denominator=core_clean_negative_times,
        interpretation=(
            "Core clean 0 -> injected 1 transitions conditional on clean-negative opportunities."
        ),
        is_primary=True,
    )
    add_metric(
        metric_rows,
        method=method,
        metric_group="core_paired_injection_effect",
        metric_name="event_any_new_activation_rate",
        numerator=core_incremental_any,
        denominator=len(core_cases),
        interpretation=(
            "Core events containing at least one attributable 0->1 activation."
        ),
        is_primary=True,
    )
    add_metric(
        metric_rows,
        method=method,
        metric_group="core_paired_injection_effect",
        metric_name="event_majority_new_activation_rate",
        numerator=core_incremental_majority,
        denominator=len(core_cases),
        interpretation=(
            "Core events containing at least two attributable 0->1 activations."
        ),
        is_primary=False,
    )
    add_metric(
        metric_rows,
        method=method,
        metric_group="core_paired_injection_effect",
        metric_name="event_complete_new_activation_rate",
        numerator=core_incremental_complete,
        denominator=len(core_cases),
        interpretation=(
            "Core events with all three event-times changing clean 0 -> injected 1."
        ),
        is_primary=False,
    )
    add_metric(
        metric_rows,
        method=method,
        metric_group="core_paired_injection_effect",
        metric_name="preexisting_clean_event_alert_rate",
        numerator=core_clean_detected_times,
        denominator=len(core_times),
        interpretation=(
            "Core event-times already parcel-positive before injection."
        ),
        is_primary=False,
    )

    add_metric(
        metric_rows,
        method=method,
        metric_group="boundary_negative_control",
        metric_name="incremental_event_time_false_trigger_rate",
        numerator=z01_boundary,
        denominator=len(boundary_times),
        interpretation=(
            "Boundary-only event-times changing clean parcel-negative to injected parcel-positive."
        ),
        is_primary=True,
    )
    add_metric(
        metric_rows,
        method=method,
        metric_group="boundary_negative_control",
        metric_name="conditional_clean_negative_false_trigger_rate",
        numerator=z01_boundary,
        denominator=boundary_clean_negative_times,
        interpretation=(
            "Boundary-induced 0->1 transitions conditional on clean-negative opportunities."
        ),
        is_primary=True,
    )
    add_metric(
        metric_rows,
        method=method,
        metric_group="boundary_negative_control",
        metric_name="event_any_incremental_false_trigger_rate",
        numerator=boundary_incremental_any,
        denominator=len(boundary_cases),
        interpretation=(
            "Boundary-only cases containing at least one attributable 0->1 trigger."
        ),
        is_primary=True,
    )
    add_metric(
        metric_rows,
        method=method,
        metric_group="boundary_negative_control",
        metric_name="event_majority_incremental_false_trigger_rate",
        numerator=boundary_incremental_majority,
        denominator=len(boundary_cases),
        interpretation=(
            "Boundary-only cases containing at least two attributable 0->1 triggers."
        ),
        is_primary=False,
    )
    add_metric(
        metric_rows,
        method=method,
        metric_group="boundary_negative_control",
        metric_name="event_complete_incremental_false_trigger_rate",
        numerator=boundary_incremental_complete,
        denominator=len(boundary_cases),
        interpretation=(
            "Boundary-only cases containing three attributable 0->1 triggers."
        ),
        is_primary=False,
    )
    add_metric(
        metric_rows,
        method=method,
        metric_group="boundary_negative_control",
        metric_name="raw_post_injection_event_time_alert_rate",
        numerator=boundary_detected_times,
        denominator=len(boundary_times),
        interpretation=(
            "All post-injection boundary-window alerts, including persistent 1->1 alerts."
        ),
        is_primary=False,
    )
    add_metric(
        metric_rows,
        method=method,
        metric_group="boundary_negative_control",
        metric_name="preexisting_clean_event_time_alert_rate",
        numerator=boundary_clean_detected_times,
        denominator=len(boundary_times),
        interpretation=(
            "Boundary event-times already parcel-positive before injection."
        ),
        is_primary=False,
    )
    add_metric(
        metric_rows,
        method=method,
        metric_group="boundary_negative_control",
        metric_name="persistent_one_to_one_rate",
        numerator=o11_boundary,
        denominator=len(boundary_times),
        interpretation=(
            "Pre-existing boundary-window alerts that remained positive."
        ),
        is_primary=False,
    )
    add_metric(
        metric_rows,
        method=method,
        metric_group="boundary_negative_control",
        metric_name="one_to_zero_rate",
        numerator=o10_boundary,
        denominator=len(boundary_times),
        interpretation=(
            "Pre-existing boundary-window alerts that became negative after injection."
        ),
        is_primary=False,
    )

    add_metric(
        metric_rows,
        method=method,
        metric_group="unmodified_background_burden",
        metric_name="clean_control_case_any_alert_rate",
        numerator=clean_cases_with_any_alert,
        denominator=len(clean_cases),
        interpretation=(
            "Unmodified real control parcels with at least one alert; descriptive background burden."
        ),
        is_primary=False,
    )
    add_metric(
        metric_rows,
        method=method,
        metric_group="unmodified_background_burden",
        metric_name="clean_control_time_alert_rate",
        numerator=clean_control_alert_times,
        denominator=len(clean_control_times),
        interpretation=(
            "Alert-time burden in unmodified control parcels; not confirmed FPR."
        ),
        is_primary=False,
    )
    add_metric(
        metric_rows,
        method=method,
        metric_group="unmodified_background_burden",
        metric_name="all_clean_copy_time_alert_rate",
        numerator=all_clean_copy_alert_times,
        denominator=len(all_clean_copy_times),
        interpretation=(
            "Alert-time burden across all 120 clean copies before injection."
        ),
        is_primary=False,
    )
    add_metric(
        metric_rows,
        method=method,
        metric_group="unmodified_background_burden",
        metric_name="core_case_non_event_clean_alert_rate",
        numerator=core_non_event_alert_times,
        denominator=len(core_non_event_times),
        interpretation=(
            "Clean-copy alert burden outside injected windows in core cases."
        ),
        is_primary=False,
    )

    diagnostics_rows: list[dict[str, Any]] = []

    for _, case_row in method_cases.sort_values(
        ["year", "region", "pilot_case_type", "case_uid"]
    ).iterrows():
        case_uid = str(case_row["case_uid"])
        case_times = method_times[
            method_times["case_uid"].astype(str).eq(case_uid)
        ].copy()
        event_times = case_times[
            case_times["injection_time_gt"].astype(bool)
        ].copy()

        duration = int(case_row["event_time_count"])
        detected = int(
            event_times["injected_parcel_prediction"].astype(bool).sum()
        )
        newly_activated = int(case_row["paired_event_zero_to_one"])

        def event_mean(column: str) -> float:
            if event_times.empty:
                return np.nan
            return float(
                pd.to_numeric(
                    event_times[column],
                    errors="coerce",
                ).mean()
            )

        diagnostics_rows.append(
            {
                "method": method,
                "year": str(case_row["year"]),
                "region": str(case_row["region"]),
                "experiment_id": str(case_row["experiment_id"]),
                "file": str(case_row["file"]),
                "parcel_id": int(case_row["parcel_id"]),
                "crop_label": int(case_row["crop_label"]),
                "parcel_uid": str(case_row["parcel_uid"]),
                "case_uid": case_uid,
                "pilot_case_type": str(case_row["pilot_case_type"]),
                "event_time_count": duration,
                "clean_event_positive_count": int(
                    case_row["clean_event_positive_count"]
                ),
                "injected_event_positive_count": detected,
                "newly_activated_event_count": newly_activated,
                "persistent_event_positive_count": int(
                    case_row["paired_event_one_to_one"]
                ),
                "suppressed_event_positive_count": int(
                    case_row["paired_event_one_to_zero"]
                ),
                "event_status": event_status(detected, duration),
                "new_activation_status": event_status(
                    newly_activated,
                    duration,
                ),
                "event_detected_any": bool(detected > 0),
                "event_detected_majority": bool(
                    duration > 0
                    and detected >= int(np.ceil(duration / 2.0))
                ),
                "event_detected_all": bool(
                    duration > 0 and detected == duration
                ),
                "event_new_activation_any": bool(newly_activated > 0),
                "event_new_activation_majority": bool(
                    duration > 0
                    and newly_activated >= int(np.ceil(duration / 2.0))
                ),
                "event_new_activation_all": bool(
                    duration > 0 and newly_activated == duration
                ),
                "clean_total_positive_times": int(
                    case_row["clean_parcel_positive_count"]
                ),
                "injected_total_positive_times": int(
                    case_row["injected_parcel_positive_count"]
                ),
                "paired_event_zero_to_one": int(
                    case_row["paired_event_zero_to_one"]
                ),
                "paired_event_one_to_one": int(
                    case_row["paired_event_one_to_one"]
                ),
                "paired_event_zero_to_zero": int(
                    case_row["paired_event_zero_to_zero"]
                ),
                "paired_event_one_to_zero": int(
                    case_row["paired_event_one_to_zero"]
                ),
                "clean_event_center_rate_mean": event_mean(
                    "clean_center_anomaly_rate"
                ),
                "injected_event_center_rate_mean": event_mean(
                    "injected_center_anomaly_rate"
                ),
                "event_center_rate_delta_mean": (
                    event_mean("injected_center_anomaly_rate")
                    - event_mean("clean_center_anomaly_rate")
                    if not event_times.empty
                    else np.nan
                ),
                "clean_event_boundary_rate_mean": event_mean(
                    "clean_boundary_anomaly_rate"
                ),
                "injected_event_boundary_rate_mean": event_mean(
                    "injected_boundary_anomaly_rate"
                ),
            }
        )

    diagnostics = pd.DataFrame(diagnostics_rows)

    unit_rows: list[dict[str, Any]] = []
    for (year, region), unit_cases in diagnostics.groupby(
        ["year", "region"],
        sort=True,
    ):
        unit_core = unit_cases[
            unit_cases["pilot_case_type"].eq("core_level_shift")
        ]
        unit_boundary = unit_cases[
            unit_cases["pilot_case_type"].eq("boundary_only")
        ]
        unit_clean = unit_cases[
            unit_cases["pilot_case_type"].eq("clean_control")
        ]

        unit_core_times = core_times[
            core_times["year"].astype(str).eq(str(year))
            & core_times["region"].astype(str).eq(str(region))
        ]
        unit_boundary_times = boundary_times[
            boundary_times["year"].astype(str).eq(str(year))
            & boundary_times["region"].astype(str).eq(str(region))
        ]
        unit_clean_times = clean_control_times[
            clean_control_times["year"].astype(str).eq(str(year))
            & clean_control_times["region"].astype(str).eq(str(region))
        ]

        unit_core_z01 = int(
            unit_core["paired_event_zero_to_one"].sum()
        )
        unit_boundary_z01 = int(
            unit_boundary["paired_event_zero_to_one"].sum()
        )
        unit_boundary_clean_negative = int(
            (
                unit_boundary["paired_event_zero_to_one"]
                + unit_boundary["paired_event_zero_to_zero"]
            ).sum()
        )

        unit_rows.append(
            {
                "method": method,
                "year": str(year),
                "region": str(region),
                "experiment_id": f"{year}_{region}",
                "core_case_count": int(len(unit_core)),
                "core_event_any_detected": int(
                    unit_core["event_detected_any"].sum()
                ),
                "core_event_majority_detected": int(
                    unit_core["event_detected_majority"].sum()
                ),
                "core_event_all_detected": int(
                    unit_core["event_detected_all"].sum()
                ),
                "core_post_injection_event_time_detected": int(
                    unit_core_times[
                        "injected_parcel_prediction"
                    ].astype(bool).sum()
                ),
                "core_event_time_total": int(len(unit_core_times)),
                "core_post_injection_event_time_detection_rate": safe_ratio(
                    int(
                        unit_core_times[
                            "injected_parcel_prediction"
                        ].astype(bool).sum()
                    ),
                    len(unit_core_times),
                ),
                "core_event_time_newly_activated": unit_core_z01,
                "core_event_any_new_activation": int(
                    unit_core["event_new_activation_any"].sum()
                ),
                "boundary_case_count": int(len(unit_boundary)),
                "boundary_event_time_incremental_triggered": unit_boundary_z01,
                "boundary_event_time_total": int(len(unit_boundary_times)),
                "boundary_clean_negative_opportunities": (
                    unit_boundary_clean_negative
                ),
                "boundary_conditional_incremental_trigger_rate": safe_ratio(
                    unit_boundary_z01,
                    unit_boundary_clean_negative,
                ),
                "boundary_event_any_incremental_triggered": int(
                    unit_boundary["event_new_activation_any"].sum()
                ),
                "boundary_event_time_preexisting_clean_alerted": int(
                    unit_boundary_times[
                        "clean_parcel_prediction"
                    ].astype(bool).sum()
                ),
                "boundary_event_time_raw_post_injection_alerted": int(
                    unit_boundary_times[
                        "injected_parcel_prediction"
                    ].astype(bool).sum()
                ),
                "clean_control_case_count": int(len(unit_clean)),
                "clean_control_cases_with_any_alert": int(
                    unit_clean["injected_total_positive_times"].gt(0).sum()
                ),
                "clean_control_time_alerted": int(
                    unit_clean_times[
                        "injected_parcel_prediction"
                    ].astype(bool).sum()
                ),
                "clean_control_time_total": int(len(unit_clean_times)),
                "clean_control_time_alert_rate": safe_ratio(
                    int(
                        unit_clean_times[
                            "injected_parcel_prediction"
                        ].astype(bool).sum()
                    ),
                    len(unit_clean_times),
                ),
            }
        )

    method_audit = {
        "method": method,
        "time_rows": int(len(method_times)),
        "case_rows": int(len(method_cases)),
        "core_event_time_rows": int(len(core_times)),
        "boundary_event_time_rows": int(len(boundary_times)),
        "clean_control_time_rows": int(len(clean_control_times)),
        "core_post_injection_detected": core_detected_times,
        "core_preexisting_clean_alerted": core_clean_detected_times,
        "core_zero_to_one": z01_core,
        "core_one_to_one": o11_core,
        "core_zero_to_zero": z00_core,
        "core_one_to_zero": o10_core,
        "boundary_post_injection_alerted": boundary_detected_times,
        "boundary_preexisting_clean_alerted": boundary_clean_detected_times,
        "boundary_zero_to_one": z01_boundary,
        "boundary_one_to_one": o11_boundary,
        "boundary_zero_to_zero": z00_boundary,
        "boundary_one_to_zero": o10_boundary,
        "clean_control_cases_with_any_alert": clean_cases_with_any_alert,
        "clean_control_alert_times": clean_control_alert_times,
        "transition_accounting_passed": True,
    }

    return metric_rows, diagnostics_rows, unit_rows, method_audit


def main() -> None:
    print("=" * 120)
    print("SUMMARIZE FOUR AUDITED BASELINES — CLIP-SAFE PILOT V2")
    print("=" * 120)
    print(f"Project root : {PROJECT_ROOT}")
    print(f"Result dir   : {RESULT_DIR}")
    print(f"Force        : {FORCE}")
    print("=" * 120)

    for path in (
        TIME_PATH,
        CASE_PATH,
        RUN_AUDIT_PATH,
        INDEPENDENT_AUDIT_PATH,
    ):
        require_path(path)

    run_audit = json.loads(
        RUN_AUDIT_PATH.read_text(encoding="utf-8")
    )
    independent_audit = json.loads(
        INDEPENDENT_AUDIT_PATH.read_text(encoding="utf-8")
    )

    if run_audit.get("status") != "passed":
        raise AssertionError("14b run audit did not pass.")
    if independent_audit.get("status") != "passed":
        raise AssertionError("14c independent audit did not pass.")
    if int(
        independent_audit.get("audited_method_case_rows", -1)
    ) != 480:
        raise AssertionError(
            "14c audited method-case count is not 480."
        )
    if bool(
        independent_audit.get("reference_fitted_from_injected", True)
    ):
        raise AssertionError(
            "14c audit indicates injected data were used for fitting."
        )

    existing = [
        path
        for path in (
            METRICS_NPY,
            METRICS_CSV,
            DIAGNOSTICS_NPY,
            DIAGNOSTICS_CSV,
            UNIT_NPY,
            UNIT_CSV,
            AUDIT_JSON,
        )
        if path.exists()
    ]
    if existing and not FORCE:
        raise FileExistsError(
            "14d outputs already exist. Move or remove only these files "
            "before rerunning:\n"
            + "\n".join(str(path) for path in existing)
        )
    if FORCE:
        for path in existing:
            path.unlink()

    times = read_table(TIME_PATH)
    cases = read_table(CASE_PATH)

    require_columns(
        times,
        {
            "method",
            "year",
            "region",
            "experiment_id",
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
        },
        "four-baseline time predictions",
    )
    require_columns(
        cases,
        {
            "method",
            "year",
            "region",
            "experiment_id",
            "file",
            "parcel_id",
            "crop_label",
            "case_uid",
            "parcel_uid",
            "pilot_case_type",
            "event_time_count",
            "clean_event_positive_count",
            "injected_event_positive_count",
            "clean_parcel_positive_count",
            "injected_parcel_positive_count",
            "paired_event_zero_to_one",
            "paired_event_one_to_one",
            "paired_event_zero_to_zero",
            "paired_event_one_to_zero",
        },
        "four-baseline case summary",
    )

    if len(times) != 18276:
        raise AssertionError(
            f"Time rows={len(times)}, expected=18276."
        )
    if len(cases) != 480:
        raise AssertionError(
            f"Case rows={len(cases)}, expected=480."
        )

    all_metrics: list[dict[str, Any]] = []
    all_diagnostics: list[dict[str, Any]] = []
    all_units: list[dict[str, Any]] = []
    method_audits: list[dict[str, Any]] = []

    for method in METHODS:
        (
            metric_rows,
            diagnostic_rows,
            unit_rows,
            method_audit,
        ) = summarize_method(
            method,
            times,
            cases,
        )
        all_metrics.extend(metric_rows)
        all_diagnostics.extend(diagnostic_rows)
        all_units.extend(unit_rows)
        method_audits.append(method_audit)

    metrics = pd.DataFrame(all_metrics)
    diagnostics = pd.DataFrame(all_diagnostics)
    unit_summary = pd.DataFrame(all_units)

    if diagnostics.shape[0] != 480:
        raise AssertionError(
            f"Diagnostics rows={len(diagnostics)}, expected=480."
        )
    if unit_summary.shape[0] != 24:
        raise AssertionError(
            f"Unit-summary rows={len(unit_summary)}, expected=24."
        )
    if diagnostics[
        ["method", "case_uid"]
    ].duplicated().any():
        raise AssertionError(
            "Duplicate method/case diagnostic rows."
        )
    if unit_summary[
        ["method", "experiment_id"]
    ].duplicated().any():
        raise AssertionError(
            "Duplicate method/unit summary rows."
        )

    primary_required = {
        "event_time_detection_rate",
        "event_any_detection_rate",
        "event_majority_detection_rate",
        "new_activation_rate_all_event_times",
        "new_activation_rate_clean_negative_times",
        "event_any_new_activation_rate",
        "incremental_event_time_false_trigger_rate",
        "conditional_clean_negative_false_trigger_rate",
        "event_any_incremental_false_trigger_rate",
    }
    for method in METHODS:
        names = set(
            metrics.loc[
                metrics["method"].eq(method)
                & metrics["is_primary"].astype(bool),
                "metric_name",
            ].astype(str)
        )
        if not primary_required.issubset(names):
            raise AssertionError(
                f"{method}: missing primary metrics "
                f"{sorted(primary_required - names)}"
            )

    save_dataframe_npy(metrics, METRICS_NPY)
    metrics.to_csv(
        METRICS_CSV,
        index=False,
        encoding="utf-8-sig",
    )

    save_dataframe_npy(diagnostics, DIAGNOSTICS_NPY)
    diagnostics.to_csv(
        DIAGNOSTICS_CSV,
        index=False,
        encoding="utf-8-sig",
    )

    save_dataframe_npy(unit_summary, UNIT_NPY)
    unit_summary.to_csv(
        UNIT_CSV,
        index=False,
        encoding="utf-8-sig",
    )

    audit_payload = {
        "status": "passed",
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "project_root": str(PROJECT_ROOT),
        "result_directory": str(RESULT_DIR),
        "methods": list(METHODS),
        "run_audit": {
            "path": str(RUN_AUDIT_PATH),
            "sha256": sha256_file(RUN_AUDIT_PATH),
            "status": run_audit.get("status"),
        },
        "independent_audit": {
            "path": str(INDEPENDENT_AUDIT_PATH),
            "sha256": sha256_file(INDEPENDENT_AUDIT_PATH),
            "status": independent_audit.get("status"),
            "audited_method_case_rows": independent_audit.get(
                "audited_method_case_rows"
            ),
            "reference_fitted_from_injected": independent_audit.get(
                "reference_fitted_from_injected"
            ),
        },
        "time_rows": int(len(times)),
        "case_rows": int(len(cases)),
        "metric_rows": int(len(metrics)),
        "diagnostic_rows": int(len(diagnostics)),
        "unit_summary_rows": int(len(unit_summary)),
        "method_audits": method_audits,
        "important_interpretation": (
            "Only clean 0 -> injected 1 transitions are attributed to the "
            "semi-synthetic injection. Boundary clean 1 -> injected 1 alerts "
            "are pre-existing background alerts. Clean-control alerts are "
            "background alert burden, not confirmed false positives."
        ),
        "output_hashes": {
            "metrics": sha256_file(METRICS_NPY),
            "diagnostics": sha256_file(DIAGNOSTICS_NPY),
            "unit_summary": sha256_file(UNIT_NPY),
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
    print("INTERPRETABLE FOUR-BASELINE SUMMARY PASSED")
    print("=" * 120)

    for method in METHODS:
        audit = next(
            item for item in method_audits
            if item["method"] == method
        )
        method_metrics = metrics[
            metrics["method"].eq(method)
        ].set_index("metric_name")

        def value(name: str) -> float:
            return float(method_metrics.loc[name, "value"])

        print(f"\n{method}")
        print(
            "  Core post-injection time detection : "
            f"{audit['core_post_injection_detected']}/144 "
            f"({value('event_time_detection_rate'):.4f})"
        )
        print(
            "  Core event-any detection           : "
            f"{int(method_metrics.loc['event_any_detection_rate', 'numerator'])}/48 "
            f"({value('event_any_detection_rate'):.4f})"
        )
        print(
            "  Core event-majority detection      : "
            f"{int(method_metrics.loc['event_majority_detection_rate', 'numerator'])}/48 "
            f"({value('event_majority_detection_rate'):.4f})"
        )
        print(
            "  Core newly activated times         : "
            f"{audit['core_zero_to_one']}/"
            f"{audit['core_zero_to_one'] + audit['core_zero_to_zero']} "
            "clean-negative opportunities "
            f"({value('new_activation_rate_clean_negative_times'):.4f})"
        )
        print(
            "  Boundary incremental triggers      : "
            f"{audit['boundary_zero_to_one']}/108 "
            f"({value('incremental_event_time_false_trigger_rate'):.4f})"
        )
        print(
            "  Boundary conditional triggers      : "
            f"{audit['boundary_zero_to_one']}/"
            f"{audit['boundary_zero_to_one'] + audit['boundary_zero_to_zero']} "
            "clean-negative opportunities "
            f"({value('conditional_clean_negative_false_trigger_rate'):.4f})"
        )
        print(
            "  Boundary pre-existing alerts       : "
            f"{audit['boundary_preexisting_clean_alerted']}/108"
        )
        print(
            "  Clean-control alert times          : "
            f"{audit['clean_control_alert_times']}/"
            f"{int(method_metrics.loc['clean_control_time_alert_rate', 'denominator'])} "
            f"({value('clean_control_time_alert_rate'):.4f})"
        )
        print(
            "  Core transitions                   : "
            f"0->1={audit['core_zero_to_one']}, "
            f"0->0={audit['core_zero_to_zero']}, "
            f"1->1={audit['core_one_to_one']}, "
            f"1->0={audit['core_one_to_zero']}"
        )
        print(
            "  Boundary transitions               : "
            f"0->1={audit['boundary_zero_to_one']}, "
            f"0->0={audit['boundary_zero_to_zero']}, "
            f"1->1={audit['boundary_one_to_one']}, "
            f"1->0={audit['boundary_one_to_zero']}"
        )

    print(f"\nMetrics NPY     : {METRICS_NPY}")
    print(f"Diagnostics NPY : {DIAGNOSTICS_NPY}")
    print(f"Unit summary NPY: {UNIT_NPY}")
    print(f"Audit JSON      : {AUDIT_JSON}")


if __name__ == "__main__":
    main()
