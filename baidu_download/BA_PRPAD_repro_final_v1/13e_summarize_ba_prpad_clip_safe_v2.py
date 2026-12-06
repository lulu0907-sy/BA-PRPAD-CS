# -*- coding: utf-8 -*-
"""Create interpretable BA-PRPAD metrics from the completed clip-safe-v2 run.

This script does not rerun BA-PRPAD and does not modify existing predictions.
It separates three concepts that must not be mixed:

1. Injected core-event sensitivity
   - 48 positive events, 144 positive event-times.

2. Boundary-only robustness
   - 36 negative-control events, 108 negative event-times.
   - Core pixels are unchanged.
   - Only clean 0 -> injected 1 transitions are attributable boundary-induced
     false triggers. Clean 1 -> injected 1 alerts are pre-existing background
     alerts and must not be counted as injection-caused false triggers.

3. Unmodified background alert burden
   - Clean controls are real, unlabeled observations.
   - Their alerts are reported as background alert burden, NOT as confirmed
     false positives.

Outputs
-------
output_npy_v1/13_semisynthetic_results_v1/
    pilot_clip_safe_v2_ba_prpad_k2p0_tau0p4_bw1p5/
        ba_prpad_clip_safe_v2_interpretable_metrics.npy/.csv
        ba_prpad_clip_safe_v2_event_diagnostics.npy/.csv
        ba_prpad_clip_safe_v2_unit_interpretable_summary.npy/.csv
        ba_prpad_clip_safe_v2_interpretation_audit.json

Run from the project root:
    python .\13e_summarize_ba_prpad_clip_safe_v2.py
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from npy_table_io import read_table, save_dataframe_npy


FORCE = False


def resolve_project_root() -> Path:
    here = Path(__file__).resolve()
    for candidate in (here.parent, here.parents[1]):
        if (
            (candidate / "output_npy_v1").exists()
            and (candidate / "npy_table_io.py").exists()
        ):
            return candidate
    raise FileNotFoundError(
        "Could not locate the project root. Store this script either in "
        "the project root or in its semisynthetic subdirectory."
    )


PROJECT_ROOT = resolve_project_root()
RESULT_DIR = (
    PROJECT_ROOT
    / "output_npy_v1"
    / "13_semisynthetic_results_v1"
    / "pilot_clip_safe_v2_ba_prpad_k2p0_tau0p4_bw1p5"
)

TIME_PATH = RESULT_DIR / "ba_prpad_clip_safe_v2_time_predictions.npy"
CASE_PATH = RESULT_DIR / "ba_prpad_clip_safe_v2_case_summary.npy"

METRICS_NPY = (
    RESULT_DIR / "ba_prpad_clip_safe_v2_interpretable_metrics.npy"
)
METRICS_CSV = (
    RESULT_DIR / "ba_prpad_clip_safe_v2_interpretable_metrics.csv"
)

DIAGNOSTICS_NPY = (
    RESULT_DIR / "ba_prpad_clip_safe_v2_event_diagnostics.npy"
)
DIAGNOSTICS_CSV = (
    RESULT_DIR / "ba_prpad_clip_safe_v2_event_diagnostics.csv"
)

UNIT_NPY = (
    RESULT_DIR / "ba_prpad_clip_safe_v2_unit_interpretable_summary.npy"
)
UNIT_CSV = (
    RESULT_DIR / "ba_prpad_clip_safe_v2_unit_interpretable_summary.csv"
)

AUDIT_JSON = (
    RESULT_DIR / "ba_prpad_clip_safe_v2_interpretation_audit.json"
)


def validate_required_columns(
    frame: pd.DataFrame,
    required: set[str],
    label: str,
) -> None:
    missing = sorted(required - set(frame.columns))
    if missing:
        raise KeyError(f"{label} missing columns: {missing}")


def safe_ratio(numerator: int | float, denominator: int | float) -> float:
    return (
        float(numerator) / float(denominator)
        if denominator
        else np.nan
    )


def add_metric(
    rows: list[dict[str, Any]],
    *,
    metric_group: str,
    metric_name: str,
    numerator: int | float,
    denominator: int | float,
    interpretation: str,
    is_primary: bool,
) -> None:
    rows.append(
        {
            "method": "BA-PRPAD",
            "metric_group": metric_group,
            "metric_name": metric_name,
            "numerator": numerator,
            "denominator": denominator,
            "value": safe_ratio(numerator, denominator),
            "is_primary": is_primary,
            "interpretation": interpretation,
        }
    )


def event_status(detected: int, duration: int) -> str:
    if duration <= 0:
        return "not_applicable"
    if detected == duration:
        return "complete"
    if detected >= int(np.ceil(duration / 2.0)):
        return "majority_partial"
    if detected > 0:
        return "minor_partial"
    return "missed"


def main() -> None:
    print("=" * 120)
    print("SUMMARIZE BA-PRPAD CLIP-SAFE PILOT V2 WITH INTERPRETABLE METRICS")
    print("=" * 120)
    print(f"Project root : {PROJECT_ROOT}")
    print(f"Result dir   : {RESULT_DIR}")
    print(f"Force        : {FORCE}")
    print("=" * 120)

    for path in (TIME_PATH, CASE_PATH):
        if not path.exists():
            raise FileNotFoundError(path)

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
            "13e outputs already exist. Rename or remove only these files "
            "before rerunning:\n"
            + "\n".join(str(path) for path in existing)
        )

    times = read_table(TIME_PATH)
    cases = read_table(CASE_PATH)

    validate_required_columns(
        times,
        {
            "year",
            "region",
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
        "BA-PRPAD time predictions",
    )

    validate_required_columns(
        cases,
        {
            "year",
            "region",
            "file",
            "parcel_id",
            "crop_label",
            "case_uid",
            "parcel_uid",
            "pilot_case_type",
            "event_time_count",
            "clean_event_positive_count",
            "injected_event_positive_count",
            "event_detected_any",
            "event_detected_all",
            "event_detection_fraction",
            "clean_parcel_positive_count",
            "injected_parcel_positive_count",
            "paired_event_zero_to_one",
            "paired_event_one_to_one",
            "paired_event_zero_to_zero",
            "paired_event_one_to_zero",
        },
        "BA-PRPAD case summary",
    )

    if len(cases) != 120:
        raise AssertionError(
            f"Expected 120 case rows, found {len(cases)}"
        )

    core_times = times[
        times["pilot_case_type"].eq("core_level_shift")
        & times["injection_time_gt"].astype(bool)
    ].copy()

    boundary_times = times[
        times["pilot_case_type"].eq("boundary_only")
        & times["injection_time_gt"].astype(bool)
    ].copy()

    clean_control_times = times[
        times["pilot_case_type"].eq("clean_control")
    ].copy()

    core_non_event_times = times[
        times["pilot_case_type"].eq("core_level_shift")
        & ~times["injection_time_gt"].astype(bool)
    ].copy()

    all_clean_copy = times.copy()

    if len(core_times) != 144:
        raise AssertionError(
            f"Core event-time rows={len(core_times)}, expected=144"
        )
    if len(boundary_times) != 108:
        raise AssertionError(
            f"Boundary event-time rows={len(boundary_times)}, expected=108"
        )
    if not clean_control_times[
        "injection_time_gt"
    ].astype(bool).eq(False).all():
        raise AssertionError(
            "Clean controls unexpectedly contain injection windows."
        )

    core_cases = cases[
        cases["pilot_case_type"].eq("core_level_shift")
    ].copy()
    boundary_cases = cases[
        cases["pilot_case_type"].eq("boundary_only")
    ].copy()
    clean_cases = cases[
        cases["pilot_case_type"].eq("clean_control")
    ].copy()

    if len(core_cases) != 48:
        raise AssertionError(
            f"Core case rows={len(core_cases)}, expected=48"
        )
    if len(boundary_cases) != 36:
        raise AssertionError(
            f"Boundary case rows={len(boundary_cases)}, expected=36"
        )
    if len(clean_cases) != 36:
        raise AssertionError(
            f"Clean-control rows={len(clean_cases)}, expected=36"
        )

    core_detected_times = int(
        core_times["injected_parcel_prediction"]
        .astype(bool)
        .sum()
    )
    core_clean_detected_times = int(
        core_times["clean_parcel_prediction"]
        .astype(bool)
        .sum()
    )

    boundary_detected_times = int(
        boundary_times["injected_parcel_prediction"]
        .astype(bool)
        .sum()
    )
    boundary_clean_detected_times = int(
        boundary_times["clean_parcel_prediction"]
        .astype(bool)
        .sum()
    )

    # Raw post-injection event coverage. These values include persistent
    # clean 1 -> injected 1 alerts and therefore are not, by themselves,
    # attributable injection effects.
    core_any = int(
        core_cases["injected_event_positive_count"].gt(0).sum()
    )
    core_majority = int(
        (
            core_cases["injected_event_positive_count"]
            >= np.ceil(core_cases["event_time_count"] / 2.0)
        ).sum()
    )
    core_all = int(
        (
            core_cases["injected_event_positive_count"]
            == core_cases["event_time_count"]
        ).sum()
    )

    clean_cases_with_any_alert = int(
        clean_cases["injected_parcel_positive_count"].gt(0).sum()
    )
    clean_control_alert_times = int(
        clean_control_times["injected_parcel_prediction"]
        .astype(bool)
        .sum()
    )

    all_clean_copy_alert_times = int(
        all_clean_copy["clean_parcel_prediction"]
        .astype(bool)
        .sum()
    )

    core_non_event_alert_times = int(
        core_non_event_times["clean_parcel_prediction"]
        .astype(bool)
        .sum()
    )

    paired_zero_to_one_core = int(
        core_cases["paired_event_zero_to_one"].sum()
    )
    paired_one_to_one_core = int(
        core_cases["paired_event_one_to_one"].sum()
    )
    paired_zero_to_zero_core = int(
        core_cases["paired_event_zero_to_zero"].sum()
    )
    paired_one_to_zero_core = int(
        core_cases["paired_event_one_to_zero"].sum()
    )

    paired_zero_to_one_boundary = int(
        boundary_cases["paired_event_zero_to_one"].sum()
    )
    paired_one_to_one_boundary = int(
        boundary_cases["paired_event_one_to_one"].sum()
    )
    paired_zero_to_zero_boundary = int(
        boundary_cases["paired_event_zero_to_zero"].sum()
    )
    paired_one_to_zero_boundary = int(
        boundary_cases["paired_event_one_to_zero"].sum()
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
                f"{label}: transition total {transition_total} != {total}"
            )
        if clean_positive != one_to_one + one_to_zero:
            raise AssertionError(
                f"{label}: clean positives do not equal 1->1 + 1->0."
            )
        if injected_positive != zero_to_one + one_to_one:
            raise AssertionError(
                f"{label}: injected positives do not equal 0->1 + 1->1."
            )
        if total - clean_positive != zero_to_one + zero_to_zero:
            raise AssertionError(
                f"{label}: clean negatives do not equal 0->1 + 0->0."
            )
        if total - injected_positive != zero_to_zero + one_to_zero:
            raise AssertionError(
                f"{label}: injected negatives do not equal 0->0 + 1->0."
            )

    assert_transition_accounting(
        label="Core event windows",
        total=len(core_times),
        clean_positive=core_clean_detected_times,
        injected_positive=core_detected_times,
        zero_to_one=paired_zero_to_one_core,
        one_to_one=paired_one_to_one_core,
        zero_to_zero=paired_zero_to_zero_core,
        one_to_zero=paired_one_to_zero_core,
    )
    assert_transition_accounting(
        label="Boundary event windows",
        total=len(boundary_times),
        clean_positive=boundary_clean_detected_times,
        injected_positive=boundary_detected_times,
        zero_to_one=paired_zero_to_one_boundary,
        one_to_one=paired_one_to_one_boundary,
        zero_to_zero=paired_zero_to_zero_boundary,
        one_to_zero=paired_one_to_zero_boundary,
    )

    core_clean_negative_times = (
        paired_zero_to_one_core + paired_zero_to_zero_core
    )
    boundary_clean_negative_times = (
        paired_zero_to_one_boundary + paired_zero_to_zero_boundary
    )

    core_incremental_any = int(
        core_cases["paired_event_zero_to_one"].gt(0).sum()
    )
    core_incremental_majority = int(
        (
            core_cases["paired_event_zero_to_one"]
            >= np.ceil(core_cases["event_time_count"] / 2.0)
        ).sum()
    )
    core_incremental_all = int(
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
    boundary_incremental_all = int(
        (
            boundary_cases["paired_event_zero_to_one"]
            == boundary_cases["event_time_count"]
        ).sum()
    )

    metric_rows: list[dict[str, Any]] = []

    # Raw post-injection sensitivity: useful for describing final detection
    # coverage, but it may contain persistent clean 1 -> injected 1 alerts.
    add_metric(
        metric_rows,
        metric_group="core_post_injection_detection",
        metric_name="event_time_detection_rate",
        numerator=core_detected_times,
        denominator=len(core_times),
        interpretation=(
            "Post-injection parcel-positive rate over the 144 core event-times. "
            "Includes both newly activated 0->1 and persistent 1->1 alerts."
        ),
        is_primary=True,
    )
    add_metric(
        metric_rows,
        metric_group="core_post_injection_detection",
        metric_name="event_any_detection_rate",
        numerator=core_any,
        denominator=len(core_cases),
        interpretation=(
            "Positive core events with at least one post-injection parcel alert."
        ),
        is_primary=True,
    )
    add_metric(
        metric_rows,
        metric_group="core_post_injection_detection",
        metric_name="event_majority_detection_rate",
        numerator=core_majority,
        denominator=len(core_cases),
        interpretation=(
            "Positive core events with at least two of three post-injection "
            "event-times detected."
        ),
        is_primary=True,
    )
    add_metric(
        metric_rows,
        metric_group="core_post_injection_detection",
        metric_name="event_complete_detection_rate",
        numerator=core_all,
        denominator=len(core_cases),
        interpretation=(
            "Positive core events with all three post-injection event-times "
            "detected."
        ),
        is_primary=False,
    )

    # Paired attributable sensitivity.
    add_metric(
        metric_rows,
        metric_group="core_paired_injection_effect",
        metric_name="new_activation_rate_all_event_times",
        numerator=paired_zero_to_one_core,
        denominator=len(core_times),
        interpretation=(
            "Clean 0 -> injected 1 transitions over all core event-times."
        ),
        is_primary=True,
    )
    add_metric(
        metric_rows,
        metric_group="core_paired_injection_effect",
        metric_name="new_activation_rate_clean_negative_times",
        numerator=paired_zero_to_one_core,
        denominator=core_clean_negative_times,
        interpretation=(
            "Clean 0 -> injected 1 transitions conditional on event-times "
            "that were negative before injection."
        ),
        is_primary=True,
    )
    add_metric(
        metric_rows,
        metric_group="core_paired_injection_effect",
        metric_name="event_any_new_activation_rate",
        numerator=core_incremental_any,
        denominator=len(core_cases),
        interpretation=(
            "Core events containing at least one clean 0 -> injected 1 "
            "transition."
        ),
        is_primary=True,
    )
    add_metric(
        metric_rows,
        metric_group="core_paired_injection_effect",
        metric_name="event_majority_new_activation_rate",
        numerator=core_incremental_majority,
        denominator=len(core_cases),
        interpretation=(
            "Core events containing at least two clean 0 -> injected 1 "
            "transitions."
        ),
        is_primary=False,
    )
    add_metric(
        metric_rows,
        metric_group="core_paired_injection_effect",
        metric_name="event_complete_new_activation_rate",
        numerator=core_incremental_all,
        denominator=len(core_cases),
        interpretation=(
            "Core events in which all three event-times changed from "
            "clean negative to injected positive."
        ),
        is_primary=False,
    )
    add_metric(
        metric_rows,
        metric_group="core_paired_injection_effect",
        metric_name="preexisting_clean_event_alert_rate",
        numerator=core_clean_detected_times,
        denominator=len(core_times),
        interpretation=(
            "Core event-times already parcel-positive in the unmodified copy."
        ),
        is_primary=False,
    )

    # Boundary-only negative control. Only 0 -> 1 is attributable to the
    # injected boundary perturbation.
    add_metric(
        metric_rows,
        metric_group="boundary_negative_control",
        metric_name="incremental_event_time_false_trigger_rate",
        numerator=paired_zero_to_one_boundary,
        denominator=len(boundary_times),
        interpretation=(
            "Boundary-only event-times changing from clean parcel-negative "
            "to injected parcel-positive."
        ),
        is_primary=True,
    )
    add_metric(
        metric_rows,
        metric_group="boundary_negative_control",
        metric_name="conditional_clean_negative_false_trigger_rate",
        numerator=paired_zero_to_one_boundary,
        denominator=boundary_clean_negative_times,
        interpretation=(
            "Boundary-induced 0->1 transitions conditional on a clean-negative "
            "event-time."
        ),
        is_primary=True,
    )
    add_metric(
        metric_rows,
        metric_group="boundary_negative_control",
        metric_name="event_any_incremental_false_trigger_rate",
        numerator=boundary_incremental_any,
        denominator=len(boundary_cases),
        interpretation=(
            "Boundary-only cases with at least one clean 0 -> injected 1 "
            "parcel transition."
        ),
        is_primary=True,
    )
    add_metric(
        metric_rows,
        metric_group="boundary_negative_control",
        metric_name="event_majority_incremental_false_trigger_rate",
        numerator=boundary_incremental_majority,
        denominator=len(boundary_cases),
        interpretation=(
            "Boundary-only cases with at least two clean 0 -> injected 1 "
            "transitions."
        ),
        is_primary=False,
    )
    add_metric(
        metric_rows,
        metric_group="boundary_negative_control",
        metric_name="event_complete_incremental_false_trigger_rate",
        numerator=boundary_incremental_all,
        denominator=len(boundary_cases),
        interpretation=(
            "Boundary-only cases with three clean 0 -> injected 1 transitions."
        ),
        is_primary=False,
    )
    add_metric(
        metric_rows,
        metric_group="boundary_negative_control",
        metric_name="raw_post_injection_event_time_alert_rate",
        numerator=boundary_detected_times,
        denominator=len(boundary_times),
        interpretation=(
            "All post-injection parcel alerts in boundary-only windows, "
            "including persistent pre-existing 1->1 alerts."
        ),
        is_primary=False,
    )
    add_metric(
        metric_rows,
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
        metric_group="boundary_negative_control",
        metric_name="persistent_one_to_one_rate",
        numerator=paired_one_to_one_boundary,
        denominator=len(boundary_times),
        interpretation=(
            "Pre-existing clean alerts that remained positive after "
            "boundary-only injection."
        ),
        is_primary=False,
    )
    add_metric(
        metric_rows,
        metric_group="boundary_negative_control",
        metric_name="one_to_zero_rate",
        numerator=paired_one_to_zero_boundary,
        denominator=len(boundary_times),
        interpretation=(
            "Pre-existing clean alerts that became negative after "
            "boundary-only injection."
        ),
        is_primary=False,
    )

    add_metric(
        metric_rows,
        metric_group="unmodified_background_burden",
        metric_name="clean_control_case_any_alert_rate",
        numerator=clean_cases_with_any_alert,
        denominator=len(clean_cases),
        interpretation=(
            "Unmodified real parcels with at least one alert anywhere "
            "in the time series. This is NOT a confirmed false-positive "
            "rate because natural anomalies are unlabeled."
        ),
        is_primary=False,
    )
    add_metric(
        metric_rows,
        metric_group="unmodified_background_burden",
        metric_name="clean_control_time_alert_rate",
        numerator=clean_control_alert_times,
        denominator=len(clean_control_times),
        interpretation=(
            "Alert-time burden in unmodified control parcels. This is "
            "descriptive, not an absolute false-positive rate."
        ),
        is_primary=False,
    )
    add_metric(
        metric_rows,
        metric_group="unmodified_background_burden",
        metric_name="all_clean_copy_time_alert_rate",
        numerator=all_clean_copy_alert_times,
        denominator=len(all_clean_copy),
        interpretation=(
            "Alert-time burden across all 120 clean copies before any "
            "injection."
        ),
        is_primary=False,
    )
    add_metric(
        metric_rows,
        metric_group="unmodified_background_burden",
        metric_name="core_case_non_event_clean_alert_rate",
        numerator=core_non_event_alert_times,
        denominator=len(core_non_event_times),
        interpretation=(
            "Background alert-time burden outside injection windows in "
            "the 48 positive-case clean copies."
        ),
        is_primary=False,
    )

    metrics = pd.DataFrame(metric_rows)

    diagnostics_rows: list[dict[str, Any]] = []

    for _, case_row in cases.sort_values(
        ["year", "region", "pilot_case_type", "case_uid"]
    ).iterrows():
        case_uid = str(case_row["case_uid"])
        case_type = str(case_row["pilot_case_type"])

        case_times = times[
            times["case_uid"].astype(str).eq(case_uid)
        ].copy()
        event_times = case_times[
            case_times["injection_time_gt"].astype(bool)
        ].copy()

        duration = int(case_row["event_time_count"])
        detected = int(
            event_times["injected_parcel_prediction"]
            .astype(bool)
            .sum()
        )

        if len(event_times):
            clean_center_rate_mean = float(
                event_times["clean_center_anomaly_rate"].mean()
            )
            injected_center_rate_mean = float(
                event_times["injected_center_anomaly_rate"].mean()
            )
            center_rate_delta_mean = float(
                (
                    event_times["injected_center_anomaly_rate"]
                    - event_times["clean_center_anomaly_rate"]
                ).mean()
            )
            clean_boundary_rate_mean = float(
                event_times["clean_boundary_anomaly_rate"].mean()
            )
            injected_boundary_rate_mean = float(
                event_times[
                    "injected_boundary_anomaly_rate"
                ].mean()
            )
        else:
            clean_center_rate_mean = np.nan
            injected_center_rate_mean = np.nan
            center_rate_delta_mean = np.nan
            clean_boundary_rate_mean = np.nan
            injected_boundary_rate_mean = np.nan

        diagnostics_rows.append(
            {
                "year": str(case_row["year"]),
                "region": str(case_row["region"]),
                "experiment_id": (
                    f"{case_row['year']}_{case_row['region']}"
                ),
                "file": str(case_row["file"]),
                "parcel_id": int(case_row["parcel_id"]),
                "crop_label": int(case_row["crop_label"]),
                "parcel_uid": str(case_row["parcel_uid"]),
                "case_uid": case_uid,
                "pilot_case_type": case_type,
                "event_time_count": duration,
                "clean_event_positive_count": int(
                    case_row["clean_event_positive_count"]
                ),
                "injected_event_positive_count": detected,
                "newly_activated_event_count": int(
                    case_row["paired_event_zero_to_one"]
                ),
                "persistent_event_positive_count": int(
                    case_row["paired_event_one_to_one"]
                ),
                "suppressed_event_positive_count": int(
                    case_row["paired_event_one_to_zero"]
                ),
                "event_status": event_status(detected, duration),
                "new_activation_status": event_status(
                    int(case_row["paired_event_zero_to_one"]),
                    duration,
                ),
                "event_detected_any": bool(detected > 0),
                "event_new_activation_any": bool(
                    int(case_row["paired_event_zero_to_one"]) > 0
                ),
                "event_detected_majority": bool(
                    duration > 0
                    and detected >= int(np.ceil(duration / 2.0))
                ),
                "event_detected_all": bool(
                    duration > 0 and detected == duration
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
                "clean_event_center_rate_mean": (
                    clean_center_rate_mean
                ),
                "injected_event_center_rate_mean": (
                    injected_center_rate_mean
                ),
                "event_center_rate_delta_mean": (
                    center_rate_delta_mean
                ),
                "clean_event_boundary_rate_mean": (
                    clean_boundary_rate_mean
                ),
                "injected_event_boundary_rate_mean": (
                    injected_boundary_rate_mean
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

        unit_rows.append(
            {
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
                "core_event_time_total": int(
                    len(unit_core_times)
                ),
                "core_post_injection_event_time_detection_rate": safe_ratio(
                    int(
                        unit_core_times[
                            "injected_parcel_prediction"
                        ].astype(bool).sum()
                    ),
                    len(unit_core_times),
                ),
                "core_event_time_newly_activated": int(
                    (
                        ~unit_core_times[
                            "clean_parcel_prediction"
                        ].astype(bool)
                        & unit_core_times[
                            "injected_parcel_prediction"
                        ].astype(bool)
                    ).sum()
                ),
                "core_event_any_new_activation": int(
                    unit_core[
                        "event_new_activation_any"
                    ].sum()
                ),
                "boundary_case_count": int(len(unit_boundary)),
                "boundary_event_any_incremental_triggered": int(
                    unit_boundary[
                        "event_new_activation_any"
                    ].sum()
                ),
                "boundary_event_time_incremental_triggered": int(
                    (
                        ~unit_boundary_times[
                            "clean_parcel_prediction"
                        ].astype(bool)
                        & unit_boundary_times[
                            "injected_parcel_prediction"
                        ].astype(bool)
                    ).sum()
                ),
                "boundary_event_time_raw_post_injection_alerted": int(
                    unit_boundary_times[
                        "injected_parcel_prediction"
                    ].astype(bool).sum()
                ),
                "boundary_event_time_preexisting_clean_alerted": int(
                    unit_boundary_times[
                        "clean_parcel_prediction"
                    ].astype(bool).sum()
                ),
                "boundary_event_time_total": int(
                    len(unit_boundary_times)
                ),
                "clean_control_case_count": int(len(unit_clean)),
                "clean_control_cases_with_any_alert": int(
                    unit_clean[
                        "injected_total_positive_times"
                    ].gt(0).sum()
                ),
                "clean_control_alert_times": int(
                    unit_clean_times[
                        "injected_parcel_prediction"
                    ].astype(bool).sum()
                ),
                "clean_control_time_total": int(
                    len(unit_clean_times)
                ),
            }
        )

    unit_summary = pd.DataFrame(unit_rows)

    metrics = metrics.sort_values(
        ["metric_group", "metric_name"]
    ).reset_index(drop=True)
    diagnostics = diagnostics.sort_values(
        ["year", "region", "pilot_case_type", "case_uid"]
    ).reset_index(drop=True)
    unit_summary = unit_summary.sort_values(
        ["year", "region"]
    ).reset_index(drop=True)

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
        "created_at": datetime.now().isoformat(
            timespec="seconds"
        ),
        "project_root": str(PROJECT_ROOT),
        "result_directory": str(RESULT_DIR),
        "core_event_time_rows": int(len(core_times)),
        "boundary_event_time_rows": int(len(boundary_times)),
        "clean_control_time_rows": int(
            len(clean_control_times)
        ),
        "core_post_injection_event_time_detected": core_detected_times,
        "core_clean_event_time_detected": core_clean_detected_times,
        "core_event_any_post_injection_detected": core_any,
        "core_event_majority_post_injection_detected": core_majority,
        "core_event_complete_post_injection_detected": core_all,
        "core_event_time_newly_activated": paired_zero_to_one_core,
        "core_event_any_newly_activated": core_incremental_any,
        "boundary_event_time_raw_post_injection_alerted": (
            boundary_detected_times
        ),
        "boundary_event_time_preexisting_clean_alerted": (
            boundary_clean_detected_times
        ),
        "boundary_event_time_incremental_triggered": (
            paired_zero_to_one_boundary
        ),
        "boundary_event_any_incremental_triggered": (
            boundary_incremental_any
        ),
        "clean_control_cases_with_any_alert": (
            clean_cases_with_any_alert
        ),
        "clean_control_alert_times": (
            clean_control_alert_times
        ),
        "all_clean_copy_alert_times": (
            all_clean_copy_alert_times
        ),
        "paired_transitions_core": {
            "zero_to_one": paired_zero_to_one_core,
            "one_to_one": paired_one_to_one_core,
            "zero_to_zero": paired_zero_to_zero_core,
            "one_to_zero": paired_one_to_zero_core,
        },
        "paired_transitions_boundary": {
            "zero_to_one": paired_zero_to_one_boundary,
            "one_to_one": paired_one_to_one_boundary,
            "zero_to_zero": paired_zero_to_zero_boundary,
            "one_to_zero": paired_one_to_zero_boundary,
        },
        "important_interpretation": (
            "Clean-control alerts are background alert burden, not confirmed "
            "false positives. In boundary-only windows, only clean 0 -> "
            "injected 1 transitions are attributable false triggers; clean "
            "1 -> injected 1 alerts are pre-existing and are reported "
            "separately."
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
    print("INTERPRETABLE BA-PRPAD CLIP-SAFE PILOT V2 SUMMARY PASSED")
    print("=" * 120)
    print(
        f"Core post-injection time det.: "
        f"{core_detected_times}/{len(core_times)} "
        f"({safe_ratio(core_detected_times, len(core_times)):.4f})"
    )
    print(
        f"Core post-injection event-any: "
        f"{core_any}/{len(core_cases)} "
        f"({safe_ratio(core_any, len(core_cases)):.4f})"
    )
    print(
        f"Core event-majority detected : "
        f"{core_majority}/{len(core_cases)} "
        f"({safe_ratio(core_majority, len(core_cases)):.4f})"
    )
    print(
        f"Core event-complete detected : "
        f"{core_all}/{len(core_cases)} "
        f"({safe_ratio(core_all, len(core_cases)):.4f})"
    )
    print(
        f"Core newly activated times   : "
        f"{paired_zero_to_one_core}/{core_clean_negative_times} "
        f"clean-negative opportunities "
        f"({safe_ratio(paired_zero_to_one_core, core_clean_negative_times):.4f})"
    )
    print(
        f"Core events newly activated  : "
        f"{core_incremental_any}/{len(core_cases)}"
    )
    print(
        f"Boundary incremental triggers: "
        f"{paired_zero_to_one_boundary}/{len(boundary_times)}"
    )
    print(
        f"Boundary conditional triggers: "
        f"{paired_zero_to_one_boundary}/{boundary_clean_negative_times} "
        f"clean-negative opportunities "
        f"({safe_ratio(paired_zero_to_one_boundary, boundary_clean_negative_times):.4f})"
    )
    print(
        f"Boundary events incrementally: "
        f"{boundary_incremental_any}/{len(boundary_cases)}"
    )
    print(
        f"Boundary pre-existing alerts : "
        f"{boundary_clean_detected_times}/{len(boundary_times)}"
    )
    print(
        f"Boundary raw injected alerts : "
        f"{boundary_detected_times}/{len(boundary_times)}"
    )
    print(
        f"Clean controls with alerts  : "
        f"{clean_cases_with_any_alert}/{len(clean_cases)} "
        f"(background burden; not confirmed FPR)"
    )
    print(
        f"Clean-control alert times   : "
        f"{clean_control_alert_times}/{len(clean_control_times)} "
        f"({safe_ratio(clean_control_alert_times, len(clean_control_times)):.4f})"
    )
    print(
        f"Core paired transitions     : "
        f"0->1={paired_zero_to_one_core}, "
        f"0->0={paired_zero_to_zero_core}, "
        f"1->1={paired_one_to_one_core}, "
        f"1->0={paired_one_to_zero_core}"
    )
    print(
        f"Boundary paired transitions : "
        f"0->1={paired_zero_to_one_boundary}, "
        f"0->0={paired_zero_to_zero_boundary}, "
        f"1->1={paired_one_to_one_boundary}, "
        f"1->0={paired_one_to_zero_boundary}"
    )
    print(f"Metrics NPY                 : {METRICS_NPY}")
    print(f"Diagnostics NPY             : {DIAGNOSTICS_NPY}")
    print(f"Unit summary NPY            : {UNIT_NPY}")
    print(f"Audit JSON                  : {AUDIT_JSON}")


if __name__ == "__main__":
    main()
