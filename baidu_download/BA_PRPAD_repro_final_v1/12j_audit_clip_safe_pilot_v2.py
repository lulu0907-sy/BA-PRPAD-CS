# -*- coding: utf-8 -*-
"""Independent audit of the 120-case clip-safe semi-synthetic pilot v2.

This script does not generate or modify cases. It independently reopens:
- pilot_generated_case_index.npy
- pilot_parcel_time_ground_truth.npy
- pilot_event_ground_truth.npy
- clean NPZ files
- reference NPZ files
- injected NPZ files

It verifies:
1. key uniqueness and case counts;
2. file existence and SHA256 consistency;
3. metadata and array-shape consistency;
4. clean/injected valid-mask invariance;
5. exact injection formula:
       injected = clip(clean - severity * reference_sigma[t], NDVI_MIN, NDVI_MAX)
6. target-region exclusivity;
7. pixel-, parcel-time-, and event-level ground-truth consistency;
8. case-index/table/NPZ count consistency;
9. expected pilot totals.

Outputs are written only under:
    output_npy_v1/12_semisynthetic_pilot_clip_safe_v2/

Run from the project root:
    python .\12j_audit_clip_safe_pilot_v2.py

The script also works when stored under ./semisynthetic/.
"""

from __future__ import annotations

import hashlib
import json
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from config import NDVI_MAX, NDVI_MIN
from npy_table_io import read_table, save_dataframe_npy


ATOL = 1e-7
RTOL = 1e-6
EXPECTED_CASES = 120
EXPECTED_CASE_COUNTS = {
    "core_level_shift": 48,
    "boundary_only": 36,
    "clean_control": 36,
}
EXPECTED_PARCEL_POSITIVE_TIMES = 48 * 3
MAX_CASE_CLIP_RATIO = 0.05
MAX_TIME_CLIP_RATIO = 0.10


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
PILOT_DIR = (
    PROJECT_ROOT
    / "output_npy_v1"
    / "12_semisynthetic_pilot_clip_safe_v2"
)

CASE_INDEX_PATH = PILOT_DIR / "pilot_generated_case_index.npy"
TIME_GT_PATH = PILOT_DIR / "pilot_parcel_time_ground_truth.npy"
EVENT_GT_PATH = PILOT_DIR / "pilot_event_ground_truth.npy"

DETAIL_NPY = PILOT_DIR / "clip_safe_v2_independent_audit_detail.npy"
DETAIL_CSV = PILOT_DIR / "clip_safe_v2_independent_audit_detail.csv"
SUMMARY_NPY = PILOT_DIR / "clip_safe_v2_independent_audit_summary.npy"
SUMMARY_CSV = PILOT_DIR / "clip_safe_v2_independent_audit_summary.csv"
AUDIT_JSON = PILOT_DIR / "clip_safe_v2_independent_audit.json"


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            block = handle.read(chunk_size)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


def validate_required_columns(
    frame: pd.DataFrame,
    required: set[str],
    label: str,
) -> None:
    missing = sorted(required - set(frame.columns))
    if missing:
        raise KeyError(f"{label} missing columns: {missing}")


def scalar(data: np.lib.npyio.NpzFile, key: str) -> Any:
    return data[key].item()


def assert_close_array(
    actual: np.ndarray,
    expected: np.ndarray,
    *,
    label: str,
) -> None:
    if not np.allclose(
        actual,
        expected,
        rtol=RTOL,
        atol=ATOL,
        equal_nan=True,
    ):
        finite = (
            np.isfinite(actual)
            & np.isfinite(expected)
        )
        max_diff = (
            float(np.max(np.abs(actual[finite] - expected[finite])))
            if finite.any()
            else np.nan
        )
        raise AssertionError(
            f"{label}: arrays differ; max_abs_diff={max_diff}"
        )


def main() -> None:
    print("=" * 120)
    print("INDEPENDENT AUDIT — CLIP-SAFE SEMI-SYNTHETIC PILOT V2")
    print("=" * 120)
    print(f"Project root : {PROJECT_ROOT}")
    print(f"Pilot dir    : {PILOT_DIR}")
    print("=" * 120)

    for path in (
        CASE_INDEX_PATH,
        TIME_GT_PATH,
        EVENT_GT_PATH,
    ):
        if not path.exists():
            raise FileNotFoundError(path)

    cases = read_table(CASE_INDEX_PATH)
    time_gt = read_table(TIME_GT_PATH)
    events = read_table(EVENT_GT_PATH)

    validate_required_columns(
        cases,
        {
            "year",
            "region",
            "file",
            "parcel_id",
            "crop_label",
            "parcel_uid",
            "case_uid",
            "pilot_case_type",
            "severity_sigma",
            "duration_valid_times",
            "event_start_index",
            "event_end_index",
            "phenological_event_gt",
            "boundary_artifact_control",
            "clean_negative_control",
            "clean_case_path",
            "clean_case_sha256",
            "reference_path",
            "reference_sha256",
            "injected_case_path",
            "injected_case_sha256",
            "intended_injection_observation_count",
            "actual_changed_observation_count",
            "floor_clipped_observation_count",
            "phenological_pixel_gt_count",
            "outside_target_change_count",
            "time_count",
        },
        "pilot_generated_case_index",
    )

    validate_required_columns(
        time_gt,
        {
            "case_uid",
            "pilot_case_type",
            "t_index_zero_based",
            "time_column",
            "injection_time_gt",
            "parcel_time_gt",
            "intended_injection_pixel_count",
            "actual_changed_pixel_count",
            "floor_clipped_pixel_count",
            "phenological_pixel_gt_count",
        },
        "pilot_parcel_time_ground_truth",
    )

    validate_required_columns(
        events,
        {
            "case_uid",
            "pilot_case_type",
            "injection_event_present",
            "phenological_event_gt",
            "boundary_artifact_control",
            "clean_negative_control",
            "event_start_index",
            "event_end_index",
            "duration_valid_times",
        },
        "pilot_event_ground_truth",
    )

    if len(cases) != EXPECTED_CASES:
        raise AssertionError(
            f"Case-index rows={len(cases)}, expected={EXPECTED_CASES}"
        )

    for frame, label, keys in (
        (cases, "case index", ["case_uid"]),
        (events, "event table", ["case_uid"]),
        (
            time_gt,
            "parcel-time table",
            ["case_uid", "t_index_zero_based"],
        ),
    ):
        duplicates = int(
            frame.duplicated(keys, keep=False).sum()
        )
        if duplicates:
            raise AssertionError(
                f"{label}: duplicate key rows={duplicates}"
            )

    injected_cases_for_clip = cases[
        cases["pilot_case_type"].isin(
            ["core_level_shift", "boundary_only"]
        )
    ].copy()

    if len(injected_cases_for_clip) != 84:
        raise AssertionError(
            "Injected case rows="
            f"{len(injected_cases_for_clip)}, expected=84"
        )

    injected_cases_for_clip[
        "independent_case_clip_ratio"
    ] = np.where(
        injected_cases_for_clip[
            "intended_injection_observation_count"
        ].astype(float)
        > 0,
        injected_cases_for_clip[
            "floor_clipped_observation_count"
        ].astype(float)
        / injected_cases_for_clip[
            "intended_injection_observation_count"
        ].astype(float),
        np.nan,
    )

    independent_max_case_clip_ratio = float(
        injected_cases_for_clip[
            "independent_case_clip_ratio"
        ].max()
    )

    event_times_for_clip = time_gt[
        time_gt["injection_time_gt"].astype(bool)
    ].copy()

    if len(event_times_for_clip) != 84 * 3:
        raise AssertionError(
            "Injected event-time rows="
            f"{len(event_times_for_clip)}, expected={84 * 3}"
        )

    event_times_for_clip[
        "independent_time_clip_ratio"
    ] = np.where(
        event_times_for_clip[
            "intended_injection_pixel_count"
        ].astype(float)
        > 0,
        event_times_for_clip[
            "floor_clipped_pixel_count"
        ].astype(float)
        / event_times_for_clip[
            "intended_injection_pixel_count"
        ].astype(float),
        np.nan,
    )

    independent_max_time_clip_ratio = float(
        event_times_for_clip[
            "independent_time_clip_ratio"
        ].max()
    )

    if (
        independent_max_case_clip_ratio
        > MAX_CASE_CLIP_RATIO + 1e-12
    ):
        raise AssertionError(
            "Maximum independent case clip ratio "
            f"{independent_max_case_clip_ratio:.12f} "
            f"> {MAX_CASE_CLIP_RATIO:.12f}"
        )

    if (
        independent_max_time_clip_ratio
        > MAX_TIME_CLIP_RATIO + 1e-12
    ):
        raise AssertionError(
            "Maximum independent event-time clip ratio "
            f"{independent_max_time_clip_ratio:.12f} "
            f"> {MAX_TIME_CLIP_RATIO:.12f}"
        )

    actual_case_counts = (
        cases["pilot_case_type"]
        .value_counts()
        .to_dict()
    )
    if actual_case_counts != EXPECTED_CASE_COUNTS:
        raise AssertionError(
            f"Case counts={actual_case_counts}, "
            f"expected={EXPECTED_CASE_COUNTS}"
        )

    expected_time_rows = int(cases["time_count"].sum())
    if len(time_gt) != expected_time_rows:
        raise AssertionError(
            f"Parcel-time rows={len(time_gt)}, "
            f"expected={expected_time_rows}"
        )

    case_uids = set(cases["case_uid"].astype(str))
    if set(events["case_uid"].astype(str)) != case_uids:
        raise AssertionError(
            "Event-table case_uid set differs from case index."
        )
    if set(time_gt["case_uid"].astype(str)) != case_uids:
        raise AssertionError(
            "Parcel-time case_uid set differs from case index."
        )

    detail_rows: list[dict[str, Any]] = []

    ordered = cases.sort_values(
        ["year", "region", "pilot_case_type", "case_uid"]
    ).reset_index(drop=True)

    for position, row in ordered.iterrows():
        case_uid = str(row["case_uid"])
        parcel_uid = str(row["parcel_uid"])
        case_type = str(row["pilot_case_type"])

        clean_path = Path(str(row["clean_case_path"]))
        reference_path = Path(str(row["reference_path"]))
        injected_path = Path(str(row["injected_case_path"]))

        for path in (clean_path, reference_path, injected_path):
            if not path.exists():
                raise FileNotFoundError(path)

        clean_hash = sha256_file(clean_path)
        reference_hash = sha256_file(reference_path)
        injected_hash = sha256_file(injected_path)

        if clean_hash != str(row["clean_case_sha256"]):
            raise AssertionError(
                f"{case_uid}: clean-case SHA256 mismatch"
            )
        if reference_hash != str(row["reference_sha256"]):
            raise AssertionError(
                f"{case_uid}: reference SHA256 mismatch"
            )
        if injected_hash != str(row["injected_case_sha256"]):
            raise AssertionError(
                f"{case_uid}: injected-case SHA256 mismatch"
            )

        with np.load(clean_path, allow_pickle=False) as clean:
            clean_ndvi = clean["ndvi_clean"].astype(
                np.float64,
                copy=True,
            )
            clean_valid = clean["valid_mask"].astype(
                bool,
                copy=True,
            )
            clean_center = clean["center_mask"].astype(
                bool,
                copy=True,
            )
            clean_boundary = clean["boundary_mask"].astype(
                bool,
                copy=True,
            )
            clean_times = clean["time_columns"].astype(str)

            if str(scalar(clean, "case_uid")) != case_uid:
                raise AssertionError(
                    f"{case_uid}: clean NPZ case_uid mismatch"
                )
            if str(scalar(clean, "parcel_uid")) != parcel_uid:
                raise AssertionError(
                    f"{case_uid}: clean NPZ parcel_uid mismatch"
                )

        with np.load(reference_path, allow_pickle=False) as ref:
            ref_times = ref["time_columns"].astype(str)
            ref_median = ref["reference_median"].astype(
                np.float64,
                copy=True,
            )
            ref_sigma = ref["reference_sigma_raw"].astype(
                np.float64,
                copy=True,
            )
            ref_valid_count = ref["reference_valid_count"].astype(
                np.int32,
                copy=True,
            )

            if str(scalar(ref, "case_uid")) != case_uid:
                raise AssertionError(
                    f"{case_uid}: reference NPZ case_uid mismatch"
                )
            if str(scalar(ref, "parcel_uid")) != parcel_uid:
                raise AssertionError(
                    f"{case_uid}: reference NPZ parcel_uid mismatch"
                )

        with np.load(injected_path, allow_pickle=False) as inj:
            injected_ndvi = inj["ndvi_injected"].astype(
                np.float64,
                copy=True,
            )
            injected_valid = inj["valid_mask"].astype(
                bool,
                copy=True,
            )
            injected_center = inj["center_mask"].astype(
                bool,
                copy=True,
            )
            injected_boundary = inj["boundary_mask"].astype(
                bool,
                copy=True,
            )
            injected_times = inj["time_columns"].astype(str)
            intended_mask = inj[
                "injection_intended_mask"
            ].astype(bool, copy=True)
            actual_change_mask = inj[
                "actual_change_mask"
            ].astype(bool, copy=True)
            floor_clipped_mask = inj[
                "floor_clipped_mask"
            ].astype(bool, copy=True)
            phenological_pixel_gt = inj[
                "phenological_pixel_gt"
            ].astype(bool, copy=True)
            injection_time_gt = inj[
                "injection_time_gt"
            ].astype(bool, copy=True)
            parcel_time_gt_npz = inj[
                "parcel_time_gt"
            ].astype(bool, copy=True)

            if str(scalar(inj, "case_uid")) != case_uid:
                raise AssertionError(
                    f"{case_uid}: injected NPZ case_uid mismatch"
                )
            if str(scalar(inj, "parcel_uid")) != parcel_uid:
                raise AssertionError(
                    f"{case_uid}: injected NPZ parcel_uid mismatch"
                )
            if str(scalar(inj, "pilot_case_type")) != case_type:
                raise AssertionError(
                    f"{case_uid}: injected NPZ case type mismatch"
                )

        if clean_ndvi.shape != injected_ndvi.shape:
            raise AssertionError(
                f"{case_uid}: clean/injected NDVI shapes differ"
            )

        pixel_count, time_count = clean_ndvi.shape

        expected_shapes = {
            "clean_valid": clean_valid.shape,
            "injected_valid": injected_valid.shape,
            "intended_mask": intended_mask.shape,
            "actual_change_mask": actual_change_mask.shape,
            "floor_clipped_mask": floor_clipped_mask.shape,
            "phenological_pixel_gt": phenological_pixel_gt.shape,
        }
        for label, shape in expected_shapes.items():
            if shape != clean_ndvi.shape:
                raise AssertionError(
                    f"{case_uid}: {label} shape={shape}, "
                    f"expected={clean_ndvi.shape}"
                )

        for label, mask in (
            ("clean_center", clean_center),
            ("clean_boundary", clean_boundary),
            ("injected_center", injected_center),
            ("injected_boundary", injected_boundary),
        ):
            if mask.shape != (pixel_count,):
                raise AssertionError(
                    f"{case_uid}: {label} shape={mask.shape}"
                )

        if injection_time_gt.shape != (time_count,):
            raise AssertionError(
                f"{case_uid}: injection_time_gt shape mismatch"
            )
        if parcel_time_gt_npz.shape != (time_count,):
            raise AssertionError(
                f"{case_uid}: parcel_time_gt shape mismatch"
            )

        if not np.array_equal(clean_times, ref_times):
            raise AssertionError(
                f"{case_uid}: clean/reference time columns differ"
            )
        if not np.array_equal(clean_times, injected_times):
            raise AssertionError(
                f"{case_uid}: clean/injected time columns differ"
            )

        if not np.array_equal(clean_valid, injected_valid):
            raise AssertionError(
                f"{case_uid}: valid mask changed"
            )
        if not np.array_equal(
            clean_valid,
            np.isfinite(clean_ndvi),
        ):
            raise AssertionError(
                f"{case_uid}: clean valid mask inconsistent"
            )
        finite_clean = clean_ndvi[np.isfinite(clean_ndvi)]
        if finite_clean.min() < NDVI_MIN - ATOL:
            raise AssertionError(
                f"{case_uid}: clean NDVI below {NDVI_MIN}"
            )
        if finite_clean.max() > NDVI_MAX + ATOL:
            raise AssertionError(
                f"{case_uid}: clean NDVI above {NDVI_MAX}"
            )
        if not np.array_equal(
            injected_valid,
            np.isfinite(injected_ndvi),
        ):
            raise AssertionError(
                f"{case_uid}: injected valid mask inconsistent"
            )

        if not np.array_equal(clean_center, injected_center):
            raise AssertionError(
                f"{case_uid}: center mask changed"
            )
        if not np.array_equal(clean_boundary, injected_boundary):
            raise AssertionError(
                f"{case_uid}: boundary mask changed"
            )
        if np.any(clean_center & clean_boundary):
            raise AssertionError(
                f"{case_uid}: center/boundary masks overlap"
            )
        if not np.all(clean_center | clean_boundary):
            raise AssertionError(
                f"{case_uid}: unclassified pixels exist"
            )

        recomputed_actual_change = (
            np.isfinite(clean_ndvi)
            & np.isfinite(injected_ndvi)
            & (
                np.abs(injected_ndvi - clean_ndvi)
                > 1e-12
            )
        )
        if not np.array_equal(
            actual_change_mask,
            recomputed_actual_change,
        ):
            raise AssertionError(
                f"{case_uid}: actual_change_mask mismatch"
            )

        if np.any(actual_change_mask & ~intended_mask):
            raise AssertionError(
                f"{case_uid}: actual changes outside intended mask"
            )
        if np.any(floor_clipped_mask & ~intended_mask):
            raise AssertionError(
                f"{case_uid}: floor-clipped values outside intended mask"
            )
        if np.any(intended_mask & ~clean_valid):
            raise AssertionError(
                f"{case_uid}: intended mask includes invalid values"
            )

        time_table = (
            time_gt[
                time_gt["case_uid"].astype(str).eq(case_uid)
            ]
            .sort_values("t_index_zero_based")
            .reset_index(drop=True)
        )

        if len(time_table) != time_count:
            raise AssertionError(
                f"{case_uid}: time-table rows={len(time_table)}, "
                f"expected={time_count}"
            )

        if not np.array_equal(
            time_table["t_index_zero_based"].to_numpy(
                dtype=int
            ),
            np.arange(time_count),
        ):
            raise AssertionError(
                f"{case_uid}: time-table indices are not 0...T-1"
            )

        if not np.array_equal(
            time_table["time_column"].astype(str).to_numpy(),
            clean_times,
        ):
            raise AssertionError(
                f"{case_uid}: time-table columns differ from NPZ"
            )

        if not np.array_equal(
            time_table["injection_time_gt"].astype(bool).to_numpy(),
            injection_time_gt,
        ):
            raise AssertionError(
                f"{case_uid}: injection-time GT table/NPZ mismatch"
            )

        if not np.array_equal(
            time_table["parcel_time_gt"].astype(bool).to_numpy(),
            parcel_time_gt_npz,
        ):
            raise AssertionError(
                f"{case_uid}: parcel-time GT table/NPZ mismatch"
            )

        if not np.array_equal(
            time_table[
                "intended_injection_pixel_count"
            ].to_numpy(dtype=int),
            intended_mask.sum(axis=0).astype(int),
        ):
            raise AssertionError(
                f"{case_uid}: intended pixel counts mismatch"
            )

        if not np.array_equal(
            time_table[
                "actual_changed_pixel_count"
            ].to_numpy(dtype=int),
            actual_change_mask.sum(axis=0).astype(int),
        ):
            raise AssertionError(
                f"{case_uid}: actual changed counts mismatch"
            )

        if not np.array_equal(
            time_table[
                "floor_clipped_pixel_count"
            ].to_numpy(dtype=int),
            floor_clipped_mask.sum(axis=0).astype(int),
        ):
            raise AssertionError(
                f"{case_uid}: floor-clipped counts mismatch"
            )

        if not np.array_equal(
            time_table[
                "phenological_pixel_gt_count"
            ].to_numpy(dtype=int),
            phenological_pixel_gt.sum(axis=0).astype(int),
        ):
            raise AssertionError(
                f"{case_uid}: phenological pixel counts mismatch"
            )

        event_row = events[
            events["case_uid"].astype(str).eq(case_uid)
        ]
        if len(event_row) != 1:
            raise AssertionError(
                f"{case_uid}: event-table rows={len(event_row)}"
            )
        event_row = event_row.iloc[0]

        duration = int(row["duration_valid_times"])
        severity = float(row["severity_sigma"])
        start = int(row["event_start_index"])
        end = int(row["event_end_index"])

        if int(event_row["event_start_index"]) != start:
            raise AssertionError(
                f"{case_uid}: event start mismatch"
            )
        if int(event_row["event_end_index"]) != end:
            raise AssertionError(
                f"{case_uid}: event end mismatch"
            )
        if int(event_row["duration_valid_times"]) != duration:
            raise AssertionError(
                f"{case_uid}: event duration mismatch"
            )

        target_region = np.zeros(pixel_count, dtype=bool)

        if case_type == "core_level_shift":
            target_region = clean_center

            if duration != 3 or severity != 2.5:
                raise AssertionError(
                    f"{case_uid}: core pilot parameters mismatch"
                )
            if start < 0 or end != start + duration - 1:
                raise AssertionError(
                    f"{case_uid}: invalid core event indices"
                )

            expected_time_gt = np.zeros(time_count, dtype=bool)
            expected_time_gt[start : end + 1] = True

            if not np.array_equal(
                injection_time_gt,
                expected_time_gt,
            ):
                raise AssertionError(
                    f"{case_uid}: core injection-time GT mismatch"
                )
            if not np.array_equal(
                parcel_time_gt_npz,
                expected_time_gt,
            ):
                raise AssertionError(
                    f"{case_uid}: core parcel-time GT mismatch"
                )
            if not np.array_equal(
                phenological_pixel_gt,
                intended_mask,
            ):
                raise AssertionError(
                    f"{case_uid}: core phenological pixel GT "
                    f"must equal intended mask"
                )
            if actual_change_mask[clean_boundary, :].any():
                raise AssertionError(
                    f"{case_uid}: core case changed boundary pixels"
                )
            if not bool(row["phenological_event_gt"]):
                raise AssertionError(
                    f"{case_uid}: core event label must be true"
                )
            if bool(row["boundary_artifact_control"]):
                raise AssertionError(
                    f"{case_uid}: core case marked as boundary control"
                )
            if bool(row["clean_negative_control"]):
                raise AssertionError(
                    f"{case_uid}: core case marked as clean control"
                )

        elif case_type == "boundary_only":
            target_region = clean_boundary

            if duration != 3 or severity != 2.5:
                raise AssertionError(
                    f"{case_uid}: boundary pilot parameters mismatch"
                )
            if start < 0 or end != start + duration - 1:
                raise AssertionError(
                    f"{case_uid}: invalid boundary event indices"
                )

            expected_time_gt = np.zeros(time_count, dtype=bool)
            expected_time_gt[start : end + 1] = True

            if not np.array_equal(
                injection_time_gt,
                expected_time_gt,
            ):
                raise AssertionError(
                    f"{case_uid}: boundary injection-time GT mismatch"
                )
            if parcel_time_gt_npz.any():
                raise AssertionError(
                    f"{case_uid}: boundary parcel-time GT must be zero"
                )
            if phenological_pixel_gt.any():
                raise AssertionError(
                    f"{case_uid}: boundary phenological pixel GT "
                    f"must be zero"
                )
            if actual_change_mask[clean_center, :].any():
                raise AssertionError(
                    f"{case_uid}: boundary case changed center pixels"
                )
            if bool(row["phenological_event_gt"]):
                raise AssertionError(
                    f"{case_uid}: boundary event label must be false"
                )
            if not bool(row["boundary_artifact_control"]):
                raise AssertionError(
                    f"{case_uid}: boundary control label must be true"
                )
            if bool(row["clean_negative_control"]):
                raise AssertionError(
                    f"{case_uid}: boundary case marked as clean control"
                )

        elif case_type == "clean_control":
            if duration != 0 or severity != 0.0:
                raise AssertionError(
                    f"{case_uid}: clean-control parameters mismatch"
                )
            if start != -1 or end != -1:
                raise AssertionError(
                    f"{case_uid}: clean-control event indices mismatch"
                )
            if (
                intended_mask.any()
                or actual_change_mask.any()
                or floor_clipped_mask.any()
                or phenological_pixel_gt.any()
                or injection_time_gt.any()
                or parcel_time_gt_npz.any()
            ):
                raise AssertionError(
                    f"{case_uid}: clean-control masks are not zero"
                )
            assert_close_array(
                injected_ndvi,
                clean_ndvi,
                label=f"{case_uid}: clean-control NDVI",
            )
            if bool(row["phenological_event_gt"]):
                raise AssertionError(
                    f"{case_uid}: clean event label must be false"
                )
            if bool(row["boundary_artifact_control"]):
                raise AssertionError(
                    f"{case_uid}: clean case marked as boundary control"
                )
            if not bool(row["clean_negative_control"]):
                raise AssertionError(
                    f"{case_uid}: clean-control label must be true"
                )

        else:
            raise ValueError(
                f"{case_uid}: unknown case type={case_type!r}"
            )

        if case_type != "clean_control":
            expected_intended = np.zeros_like(
                intended_mask,
                dtype=bool,
            )
            for time_index in range(start, end + 1):
                expected_intended[:, time_index] = (
                    target_region
                    & clean_valid[:, time_index]
                )

            if not np.array_equal(
                intended_mask,
                expected_intended,
            ):
                raise AssertionError(
                    f"{case_uid}: intended injection mask mismatch"
                )

            expected_injected = clean_ndvi.copy()
            expected_floor_clipped = np.zeros_like(
                intended_mask,
                dtype=bool,
            )
            for time_index in range(start, end + 1):
                pixels = expected_intended[:, time_index]
                shift = severity * ref_sigma[time_index]
                raw_after = clean_ndvi[pixels, time_index] - shift
                expected_floor_clipped_indices = np.flatnonzero(
                    pixels
                )[raw_after < NDVI_MIN]
                expected_floor_clipped[
                    expected_floor_clipped_indices,
                    time_index,
                ] = True
                expected_injected[pixels, time_index] = np.clip(
                    raw_after,
                    NDVI_MIN,
                    NDVI_MAX,
                )

            if not np.array_equal(
                floor_clipped_mask,
                expected_floor_clipped,
            ):
                raise AssertionError(
                    f"{case_uid}: floor-clipped mask mismatch"
                )

            assert_close_array(
                injected_ndvi,
                expected_injected,
                label=f"{case_uid}: injection formula",
            )

        intended_count = int(intended_mask.sum())
        changed_count = int(actual_change_mask.sum())
        floor_clipped_count = int(floor_clipped_mask.sum())
        phenology_count = int(phenological_pixel_gt.sum())
        outside_target_count = int(
            actual_change_mask[~target_region, :].sum()
        ) if case_type != "clean_control" else 0

        if intended_count != int(
            row["intended_injection_observation_count"]
        ):
            raise AssertionError(
                f"{case_uid}: intended total mismatch"
            )
        if changed_count != int(
            row["actual_changed_observation_count"]
        ):
            raise AssertionError(
                f"{case_uid}: changed total mismatch"
            )
        if floor_clipped_count != int(
            row["floor_clipped_observation_count"]
        ):
            raise AssertionError(
                f"{case_uid}: floor-clipped total mismatch"
            )
        if phenology_count != int(
            row["phenological_pixel_gt_count"]
        ):
            raise AssertionError(
                f"{case_uid}: phenological pixel total mismatch"
            )
        if outside_target_count != int(
            row["outside_target_change_count"]
        ):
            raise AssertionError(
                f"{case_uid}: outside-target total mismatch"
            )

        finite_injected = injected_ndvi[np.isfinite(injected_ndvi)]
        if finite_injected.min() < NDVI_MIN - ATOL:
            raise AssertionError(
                f"{case_uid}: injected NDVI below {NDVI_MIN}"
            )
        if finite_injected.max() > NDVI_MAX + ATOL:
            raise AssertionError(
                f"{case_uid}: injected NDVI above {NDVI_MAX}"
            )

        detail_rows.append(
            {
                "year": str(row["year"]),
                "region": str(row["region"]),
                "experiment_id": f"{row['year']}_{row['region']}",
                "file": str(row["file"]),
                "parcel_id": int(row["parcel_id"]),
                "crop_label": int(row["crop_label"]),
                "parcel_uid": parcel_uid,
                "case_uid": case_uid,
                "pilot_case_type": case_type,
                "pixel_count": pixel_count,
                "time_count": time_count,
                "severity_sigma": severity,
                "duration_valid_times": duration,
                "event_start_index": start,
                "event_end_index": end,
                "intended_observation_count": intended_count,
                "actual_changed_observation_count": changed_count,
                "floor_clipped_observation_count": floor_clipped_count,
                "phenological_pixel_gt_count": phenology_count,
                "outside_target_change_count": outside_target_count,
                "parcel_positive_time_count": int(
                    parcel_time_gt_npz.sum()
                ),
                "injection_positive_time_count": int(
                    injection_time_gt.sum()
                ),
                "reference_min_valid_count": int(
                    ref_valid_count.min()
                ),
                "reference_zero_sigma_count": int(
                    (ref_sigma == 0).sum()
                ),
                "clean_sha256_match": True,
                "reference_sha256_match": True,
                "injected_sha256_match": True,
                "formula_match": True,
                "mask_consistency_passed": True,
                "ground_truth_consistency_passed": True,
                "audit_passed": True,
            }
        )

        print(
            f"[{position + 1:03d}/120] "
            f"{str(row['year'])}_{str(row['region'])} "
            f"{case_type:16s} "
            f"intended={intended_count:,} "
            f"changed={changed_count:,} "
            f"parcel_pos={int(parcel_time_gt_npz.sum())}"
        )

    detail = pd.DataFrame(detail_rows)

    if len(detail) != EXPECTED_CASES:
        raise AssertionError(
            f"Audit detail rows={len(detail)}, expected={EXPECTED_CASES}"
        )

    if not detail["audit_passed"].all():
        raise AssertionError(
            "Some pilot cases did not pass the independent audit."
        )

    total_parcel_positive_times = int(
        detail["parcel_positive_time_count"].sum()
    )
    if (
        total_parcel_positive_times
        != EXPECTED_PARCEL_POSITIVE_TIMES
    ):
        raise AssertionError(
            f"Total parcel-positive times="
            f"{total_parcel_positive_times}, "
            f"expected={EXPECTED_PARCEL_POSITIVE_TIMES}"
        )

    boundary_parcel_positive_times = int(
        detail.loc[
            detail["pilot_case_type"].eq("boundary_only"),
            "parcel_positive_time_count",
        ].sum()
    )
    clean_parcel_positive_times = int(
        detail.loc[
            detail["pilot_case_type"].eq("clean_control"),
            "parcel_positive_time_count",
        ].sum()
    )

    if boundary_parcel_positive_times != 0:
        raise AssertionError(
            "Boundary controls have positive parcel-time labels."
        )
    if clean_parcel_positive_times != 0:
        raise AssertionError(
            "Clean controls have positive parcel-time labels."
        )

    if int(detail["outside_target_change_count"].sum()) != 0:
        raise AssertionError(
            "Outside-target changes were found."
        )

    summary = (
        detail.groupby(
            ["year", "region", "experiment_id", "pilot_case_type"],
            as_index=False,
        )
        .agg(
            case_rows=("case_uid", "size"),
            unique_parcels=("parcel_uid", "nunique"),
            total_pixels=("pixel_count", "sum"),
            total_intended_observations=(
                "intended_observation_count",
                "sum",
            ),
            total_actual_changed_observations=(
                "actual_changed_observation_count",
                "sum",
            ),
            total_floor_clipped_observations=(
                "floor_clipped_observation_count",
                "sum",
            ),
            total_phenological_pixel_gt=(
                "phenological_pixel_gt_count",
                "sum",
            ),
            total_outside_target_changes=(
                "outside_target_change_count",
                "sum",
            ),
            total_parcel_positive_times=(
                "parcel_positive_time_count",
                "sum",
            ),
            total_injection_positive_times=(
                "injection_positive_time_count",
                "sum",
            ),
            minimum_reference_valid_count=(
                "reference_min_valid_count",
                "min",
            ),
            total_zero_sigma_times=(
                "reference_zero_sigma_count",
                "sum",
            ),
            failed_rows=(
                "audit_passed",
                lambda values: int((~values).sum()),
            ),
        )
    )

    save_dataframe_npy(detail, DETAIL_NPY)
    detail.to_csv(
        DETAIL_CSV,
        index=False,
        encoding="utf-8-sig",
    )

    save_dataframe_npy(summary, SUMMARY_NPY)
    summary.to_csv(
        SUMMARY_CSV,
        index=False,
        encoding="utf-8-sig",
    )

    payload = {
        "status": "passed",
        "created_at": datetime.now().isoformat(
            timespec="seconds"
        ),
        "project_root": str(PROJECT_ROOT),
        "pilot_directory": str(PILOT_DIR),
        "audited_cases": int(len(detail)),
        "case_counts": {
            str(key): int(value)
            for key, value in (
                detail["pilot_case_type"]
                .value_counts()
                .to_dict()
                .items()
            )
        },
        "parcel_time_rows": int(len(time_gt)),
        "event_rows": int(len(events)),
        "total_parcel_positive_times": (
            total_parcel_positive_times
        ),
        "boundary_parcel_positive_times": (
            boundary_parcel_positive_times
        ),
        "clean_parcel_positive_times": (
            clean_parcel_positive_times
        ),
        "outside_target_change_count": int(
            detail["outside_target_change_count"].sum()
        ),
        "sha256_mismatch_rows": int(
            (
                ~detail[
                    [
                        "clean_sha256_match",
                        "reference_sha256_match",
                        "injected_sha256_match",
                    ]
                ].all(axis=1)
            ).sum()
        ),
        "formula_mismatch_rows": int(
            (~detail["formula_match"]).sum()
        ),
        "mask_mismatch_rows": int(
            (~detail["mask_consistency_passed"]).sum()
        ),
        "ground_truth_mismatch_rows": int(
            (~detail[
                "ground_truth_consistency_passed"
            ]).sum()
        ),
        "failed_case_rows": int(
            (~detail["audit_passed"]).sum()
        ),
        "total_intended_observations": int(
            detail["intended_observation_count"].sum()
        ),
        "total_actual_changed_observations": int(
            detail[
                "actual_changed_observation_count"
            ].sum()
        ),
        "total_floor_clipped_observations": int(
            detail[
                "floor_clipped_observation_count"
            ].sum()
        ),
        "floor_clipped_observation_ratio": float(
            detail["floor_clipped_observation_count"].sum()
            / detail["intended_observation_count"].sum()
        )
        if int(detail["intended_observation_count"].sum())
        else 0.0,
        "clip_safe_v2_criterion": {
            "maximum_case_clip_ratio": MAX_CASE_CLIP_RATIO,
            "maximum_event_time_clip_ratio": MAX_TIME_CLIP_RATIO,
        },
        "independent_maximum_case_clip_ratio": (
            independent_max_case_clip_ratio
        ),
        "independent_maximum_event_time_clip_ratio": (
            independent_max_time_clip_ratio
        ),
        "ndvi_min": NDVI_MIN,
        "ndvi_max": NDVI_MAX,
        "total_phenological_pixel_gt": int(
            detail["phenological_pixel_gt_count"].sum()
        ),
        "minimum_reference_valid_count": int(
            detail["reference_min_valid_count"].min()
        ),
        "total_zero_sigma_times": int(
            detail["reference_zero_sigma_count"].sum()
        ),
    }

    AUDIT_JSON.write_text(
        json.dumps(
            payload,
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    print("\n" + "=" * 120)
    print("INDEPENDENT CLIP-SAFE PILOT V2 AUDIT PASSED")
    print("=" * 120)
    print(f"Audited cases             : {len(detail):,}")
    print(f"Failed cases              : 0")
    print(f"SHA256 mismatch rows      : 0")
    print(f"Formula mismatch rows     : 0")
    print(f"Mask mismatch rows        : 0")
    print(f"Ground-truth mismatch rows: 0")
    print(
        f"Parcel-positive times     : "
        f"{total_parcel_positive_times:,}"
    )
    print(
        f"Boundary positive times   : "
        f"{boundary_parcel_positive_times:,}"
    )
    print(
        f"Clean positive times      : "
        f"{clean_parcel_positive_times:,}"
    )
    print(
        f"Outside-target changes    : "
        f"{int(detail['outside_target_change_count'].sum()):,}"
    )
    total_floor_clipped = int(
        detail["floor_clipped_observation_count"].sum()
    )
    total_intended = int(
        detail["intended_observation_count"].sum()
    )
    floor_ratio = (
        total_floor_clipped / total_intended
        if total_intended
        else 0.0
    )
    print(
        f"Floor-clipped observations: "
        f"{total_floor_clipped:,}/{total_intended:,} "
        f"({floor_ratio:.6f})"
    )
    print(
        f"Maximum case clip ratio   : "
        f"{independent_max_case_clip_ratio:.6f}"
    )
    print(
        f"Maximum event-time clip   : "
        f"{independent_max_time_clip_ratio:.6f}"
    )
    print(
        f"Clip thresholds           : "
        f"case<={MAX_CASE_CLIP_RATIO:.2f}, "
        f"time<={MAX_TIME_CLIP_RATIO:.2f}"
    )
    print(
        f"Total zero-sigma times    : "
        f"{int(detail['reference_zero_sigma_count'].sum()):,}"
    )
    print(f"Detail NPY                : {DETAIL_NPY}")
    print(f"Summary NPY               : {SUMMARY_NPY}")
    print(f"Audit JSON                : {AUDIT_JSON}")


if __name__ == "__main__":
    main()
