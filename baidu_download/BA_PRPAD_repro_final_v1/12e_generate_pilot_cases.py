# -*- coding: utf-8 -*-
"""Generate the 120-case semi-synthetic pilot benchmark and ground truth.

Inputs
------
output_npy_v1/12_semisynthetic_pilot_v1/
    pilot_parcel_manifest.npy
    clean_case_index.npy
    clean_reference_index.npy
    clean_cases/*.npz
    clean_reference_cache/*.npz

Outputs
-------
output_npy_v1/12_semisynthetic_pilot_v1/
    injected_cases/*.npz
    pilot_generated_case_index.npy / .csv
    pilot_parcel_time_ground_truth.npy / .csv
    pilot_event_ground_truth.npy / .csv
    pilot_case_generation_audit.npy / .csv / .json

Pilot design
------------
Per year-region:
- 8 core_level_shift cases
- 6 boundary_only negative controls
- 6 clean_control negative controls

Injection settings:
- negative shift
- severity = 2.5 * leave-one-out reference sigma at each event time
- duration = 3 consecutive observation indices
- 100% of valid pixels in the target region
- core_level_shift: only center pixels are modified
- boundary_only: only boundary pixels are modified
- clean_control: no modification

Window selection:
- reference median/sigma must be finite and sigma > 0
- at least 10 valid reference parcels
- target clean core curve should be relatively normal against the external
  reference; thresholds are tried in order: |z| <= 1.0, 1.5, then 2.0
- valid-pixel fraction is required to be >= 0.80 for the first two tiers,
  then >= 0.70 for the final fallback tier
- early/middle/late stages are balanced within each unit and case type
- every relaxation or stage fallback is explicitly recorded

This script never modifies Stage-3, Stage-4, Stage-6, clean-case, or
clean-reference files.

Run from the project root:
    python .\12e_generate_pilot_cases.py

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


FORCE = False

INJECTION_SEED = 42
MIN_REFERENCE_VALID_COUNT = 10
CHANGE_TOLERANCE = 1e-12

WINDOW_TIERS = (
    # tier_name, maximum absolute target-core z score, minimum valid-pixel ratio
    ("strict", 1.0, 0.80),
    ("relaxed_1p5", 1.5, 0.80),
    ("relaxed_2p0", 2.0, 0.70),
)

STAGES = ("early", "middle", "late")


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
OUTPUT_ROOT = PROJECT_ROOT / "output_npy_v1"
PILOT_DIR = OUTPUT_ROOT / "12_semisynthetic_pilot_v1"

PILOT_MANIFEST_PATH = PILOT_DIR / "pilot_parcel_manifest.npy"
CLEAN_INDEX_PATH = PILOT_DIR / "clean_case_index.npy"
REFERENCE_INDEX_PATH = PILOT_DIR / "clean_reference_index.npy"

INJECTED_DIR = PILOT_DIR / "injected_cases"

CASE_INDEX_NPY = PILOT_DIR / "pilot_generated_case_index.npy"
CASE_INDEX_CSV = PILOT_DIR / "pilot_generated_case_index.csv"

PARCEL_TIME_GT_NPY = PILOT_DIR / "pilot_parcel_time_ground_truth.npy"
PARCEL_TIME_GT_CSV = PILOT_DIR / "pilot_parcel_time_ground_truth.csv"

EVENT_GT_NPY = PILOT_DIR / "pilot_event_ground_truth.npy"
EVENT_GT_CSV = PILOT_DIR / "pilot_event_ground_truth.csv"

AUDIT_NPY = PILOT_DIR / "pilot_case_generation_audit.npy"
AUDIT_CSV = PILOT_DIR / "pilot_case_generation_audit.csv"
AUDIT_JSON = PILOT_DIR / "pilot_case_generation_audit.json"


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


def safe_case_filename(case_uid: str) -> str:
    token = hashlib.sha256(case_uid.encode("utf-8")).hexdigest()[:24]
    return f"injected_{token}.npz"


def stable_rng(seed: int, text: str) -> np.random.Generator:
    digest = hashlib.sha256(
        f"{seed}|{text}".encode("utf-8")
    ).digest()
    derived_seed = int.from_bytes(digest[:8], byteorder="little", signed=False)
    return np.random.default_rng(derived_seed)


def stage_of_window(start: int, duration: int, time_count: int) -> str:
    midpoint = start + (duration - 1) / 2.0
    relative = (midpoint + 0.5) / float(time_count)

    if relative < 1.0 / 3.0:
        return "early"
    if relative < 2.0 / 3.0:
        return "middle"
    return "late"


def assign_desired_stages(targets: pd.DataFrame) -> pd.DataFrame:
    targets = targets.copy()
    targets["desired_event_stage"] = "none"

    positive_injection = targets[
        targets["pilot_case_type"].isin(
            ["core_level_shift", "boundary_only"]
        )
    ]

    for (_, _, case_type), group in positive_injection.groupby(
        ["year", "region", "pilot_case_type"],
        sort=True,
    ):
        ordered_indices = (
            group.sort_values(["parcel_uid", "case_uid"]).index.to_list()
        )
        sequence = [
            STAGES[position % len(STAGES)]
            for position in range(len(ordered_indices))
        ]
        targets.loc[ordered_indices, "desired_event_stage"] = sequence

    return targets


def candidate_windows(
    eligible: np.ndarray,
    duration: int,
) -> list[int]:
    if duration < 1:
        raise ValueError(f"duration must be >= 1, got {duration}")

    starts: list[int] = []
    stop = len(eligible) - duration + 1
    for start in range(max(0, stop)):
        if bool(np.all(eligible[start : start + duration])):
            starts.append(start)
    return starts


def choose_event_window(
    *,
    parcel_uid: str,
    desired_stage: str,
    duration: int,
    target_core_curve: np.ndarray,
    reference_median: np.ndarray,
    reference_sigma: np.ndarray,
    reference_valid_count: np.ndarray,
    center_valid_ratio: np.ndarray,
    target_region_valid_ratio: np.ndarray,
) -> dict[str, Any]:
    finite = (
        np.isfinite(target_core_curve)
        & np.isfinite(reference_median)
        & np.isfinite(reference_sigma)
        & (reference_sigma > 0)
        & (reference_valid_count >= MIN_REFERENCE_VALID_COUNT)
    )

    z_score = np.full(
        target_core_curve.shape,
        np.nan,
        dtype=np.float64,
    )
    z_score[finite] = np.abs(
        target_core_curve[finite] - reference_median[finite]
    ) / reference_sigma[finite]

    rng = stable_rng(
        INJECTION_SEED,
        f"{parcel_uid}|window|{desired_stage}|{duration}",
    )

    for tier_index, (tier_name, max_abs_z, min_valid_ratio) in enumerate(
        WINDOW_TIERS,
        start=1,
    ):
        eligible = (
            finite
            & (z_score <= max_abs_z)
            & (center_valid_ratio >= min_valid_ratio)
            & (target_region_valid_ratio >= min_valid_ratio)
        )

        starts = candidate_windows(eligible, duration)
        if not starts:
            continue

        preferred_starts = [
            start
            for start in starts
            if stage_of_window(
                start,
                duration,
                len(eligible),
            )
            == desired_stage
        ]

        stage_fallback_used = len(preferred_starts) == 0
        available = preferred_starts if preferred_starts else starts

        chosen_start = int(
            available[int(rng.integers(0, len(available)))]
        )
        chosen_indices = np.arange(
            chosen_start,
            chosen_start + duration,
            dtype=np.int32,
        )
        actual_stage = stage_of_window(
            chosen_start,
            duration,
            len(eligible),
        )

        return {
            "event_start_index": chosen_start,
            "event_end_index": chosen_start + duration - 1,
            "event_indices": chosen_indices,
            "desired_event_stage": desired_stage,
            "actual_event_stage": actual_stage,
            "stage_fallback_used": stage_fallback_used,
            "window_tier": tier_name,
            "window_tier_index": tier_index,
            "window_max_abs_z_limit": max_abs_z,
            "window_min_valid_ratio": min_valid_ratio,
            "window_actual_max_abs_z": float(
                np.max(z_score[chosen_indices])
            ),
            "candidate_window_count": len(starts),
            "preferred_candidate_window_count": len(
                preferred_starts
            ),
            "z_score": z_score,
        }

    raise RuntimeError(
        f"{parcel_uid}: no eligible {duration}-time event window under "
        f"the configured tiers {WINDOW_TIERS}"
    )


def nanmedian_axis0(values: np.ndarray) -> np.ndarray:
    with np.errstate(all="ignore"):
        return np.nanmedian(values, axis=0)


def load_scalar(data: np.lib.npyio.NpzFile, key: str) -> Any:
    return data[key].item()


def main() -> None:
    print("=" * 120)
    print("GENERATE SEMI-SYNTHETIC PILOT CASES")
    print("=" * 120)
    print(f"Project root       : {PROJECT_ROOT}")
    print(f"Pilot manifest     : {PILOT_MANIFEST_PATH}")
    print(f"Clean-case index   : {CLEAN_INDEX_PATH}")
    print(f"Reference index    : {REFERENCE_INDEX_PATH}")
    print(f"Injected directory : {INJECTED_DIR}")
    print(f"Injection seed     : {INJECTION_SEED}")
    print(f"Window tiers       : {WINDOW_TIERS}")
    print(f"Force              : {FORCE}")
    print("=" * 120)

    for required_path in (
        PILOT_MANIFEST_PATH,
        CLEAN_INDEX_PATH,
        REFERENCE_INDEX_PATH,
    ):
        if not required_path.exists():
            raise FileNotFoundError(required_path)

    pilot = read_table(PILOT_MANIFEST_PATH)
    clean_index = read_table(CLEAN_INDEX_PATH)
    reference_index = read_table(REFERENCE_INDEX_PATH)

    validate_required_columns(
        pilot,
        {
            "year",
            "region",
            "file",
            "parcel_id",
            "crop_label",
            "parcel_uid",
            "case_uid",
            "pilot_case_type",
            "injection_seed",
            "severity_sigma",
            "duration_valid_times",
            "spatial_coverage",
            "time_count",
        },
        "pilot_parcel_manifest",
    )

    validate_required_columns(
        clean_index,
        {
            "parcel_uid",
            "case_uid",
            "clean_case_path",
            "clean_case_sha256",
            "pixel_count",
            "center_count",
            "boundary_count",
            "time_count",
        },
        "clean_case_index",
    )

    validate_required_columns(
        reference_index,
        {
            "parcel_uid",
            "case_uid",
            "reference_path",
            "reference_sha256",
            "reference_total_count",
            "minimum_reference_valid_count",
            "reference_count_match",
            "target_curve_match",
            "time_count",
        },
        "clean_reference_index",
    )

    targets = (
        pilot.merge(
            clean_index[
                [
                    "parcel_uid",
                    "case_uid",
                    "clean_case_path",
                    "clean_case_sha256",
                    "pixel_count",
                    "center_count",
                    "boundary_count",
                    "time_count",
                ]
            ].rename(
                columns={
                    "pixel_count": "clean_pixel_count",
                    "center_count": "clean_center_count",
                    "boundary_count": "clean_boundary_count",
                    "time_count": "clean_time_count",
                }
            ),
            on=["parcel_uid", "case_uid"],
            how="left",
            validate="one_to_one",
        )
        .merge(
            reference_index[
                [
                    "parcel_uid",
                    "case_uid",
                    "reference_path",
                    "reference_sha256",
                    "reference_total_count",
                    "minimum_reference_valid_count",
                    "reference_count_match",
                    "target_curve_match",
                    "time_count",
                ]
            ].rename(
                columns={"time_count": "reference_time_count"}
            ),
            on=["parcel_uid", "case_uid"],
            how="left",
            validate="one_to_one",
        )
    )

    if len(targets) != 120:
        raise AssertionError(
            f"Expected 120 merged targets, found {len(targets)}"
        )

    if targets[
        ["clean_case_path", "reference_path"]
    ].isna().any().any():
        raise AssertionError(
            "Some pilot rows are missing clean/reference paths."
        )

    if not targets["reference_count_match"].all():
        raise AssertionError(
            "Reference-count audit did not pass for every target."
        )

    if not targets["target_curve_match"].all():
        raise AssertionError(
            "Stage-3/Stage-4 target-curve audit did not pass."
        )

    for column in ("clean_time_count", "reference_time_count"):
        if not (
            pd.to_numeric(targets["time_count"], errors="raise").astype(int)
            == pd.to_numeric(targets[column], errors="raise").astype(int)
        ).all():
            raise AssertionError(
                f"Target time_count does not match {column}."
            )

    targets = assign_desired_stages(targets)

    expected_case_counts = {
        "core_level_shift": 48,
        "boundary_only": 36,
        "clean_control": 36,
    }
    actual_case_counts = (
        targets["pilot_case_type"].value_counts().to_dict()
    )
    if actual_case_counts != expected_case_counts:
        raise AssertionError(
            f"Unexpected case counts: {actual_case_counts}"
        )

    output_files = (
        CASE_INDEX_NPY,
        CASE_INDEX_CSV,
        PARCEL_TIME_GT_NPY,
        PARCEL_TIME_GT_CSV,
        EVENT_GT_NPY,
        EVENT_GT_CSV,
        AUDIT_NPY,
        AUDIT_CSV,
        AUDIT_JSON,
    )
    existing_outputs = [path for path in output_files if path.exists()]
    existing_cases = (
        list(INJECTED_DIR.glob("injected_*.npz"))
        if INJECTED_DIR.exists()
        else []
    )

    if (existing_outputs or existing_cases) and not FORCE:
        details = [str(path) for path in existing_outputs]
        details.extend(str(path) for path in existing_cases[:10])
        raise FileExistsError(
            "Generated pilot outputs already exist. Rename or remove only "
            "the 12e output files before rerunning:\n"
            + "\n".join(details)
        )

    INJECTED_DIR.mkdir(parents=True, exist_ok=True)

    case_rows: list[dict[str, Any]] = []
    time_rows: list[dict[str, Any]] = []
    event_rows: list[dict[str, Any]] = []

    ordered_targets = targets.sort_values(
        [
            "year",
            "region",
            "pilot_case_type",
            "parcel_uid",
        ]
    ).reset_index(drop=True)

    for case_number, row in ordered_targets.iterrows():
        parcel_uid = str(row["parcel_uid"])
        case_uid = str(row["case_uid"])
        case_type = str(row["pilot_case_type"])
        year = str(row["year"])
        region = str(row["region"])
        source_file = str(row["file"])
        parcel_id = int(row["parcel_id"])
        crop_label = int(row["crop_label"])

        clean_case_path = Path(str(row["clean_case_path"]))
        reference_path = Path(str(row["reference_path"]))

        if not clean_case_path.exists():
            raise FileNotFoundError(clean_case_path)
        if not reference_path.exists():
            raise FileNotFoundError(reference_path)

        clean_sha256 = sha256_file(clean_case_path)
        reference_sha256 = sha256_file(reference_path)

        if clean_sha256 != str(row["clean_case_sha256"]):
            raise AssertionError(
                f"{parcel_uid}: clean-case hash changed."
            )
        if reference_sha256 != str(row["reference_sha256"]):
            raise AssertionError(
                f"{parcel_uid}: reference hash changed."
            )

        with np.load(clean_case_path, allow_pickle=False) as clean_data:
            ndvi_clean = clean_data["ndvi_clean"].astype(
                np.float64,
                copy=True,
            )
            stored_valid_mask = clean_data["valid_mask"].astype(
                bool,
                copy=True,
            )
            x = clean_data["x"].copy()
            y = clean_data["y"].copy()
            center_mask = clean_data["center_mask"].astype(
                bool,
                copy=True,
            )
            boundary_mask = clean_data["boundary_mask"].astype(
                bool,
                copy=True,
            )
            time_columns = clean_data["time_columns"].astype(str)

            if str(load_scalar(clean_data, "parcel_uid")) != parcel_uid:
                raise AssertionError(
                    f"{parcel_uid}: clean NPZ parcel_uid mismatch."
                )
            if str(load_scalar(clean_data, "case_uid")) != case_uid:
                raise AssertionError(
                    f"{parcel_uid}: clean NPZ case_uid mismatch."
                )

        with np.load(reference_path, allow_pickle=False) as ref_data:
            reference_time_columns = ref_data[
                "time_columns"
            ].astype(str)
            target_core_curve = ref_data[
                "target_clean_center_curve"
            ].astype(np.float64, copy=True)
            reference_median = ref_data[
                "reference_median"
            ].astype(np.float64, copy=True)
            reference_sigma = ref_data[
                "reference_sigma_raw"
            ].astype(np.float64, copy=True)
            reference_valid_count = ref_data[
                "reference_valid_count"
            ].astype(np.int32, copy=True)
            reference_total_count = int(
                load_scalar(ref_data, "reference_total_count")
            )

            if str(load_scalar(ref_data, "parcel_uid")) != parcel_uid:
                raise AssertionError(
                    f"{parcel_uid}: reference NPZ parcel_uid mismatch."
                )
            if str(load_scalar(ref_data, "case_uid")) != case_uid:
                raise AssertionError(
                    f"{parcel_uid}: reference NPZ case_uid mismatch."
                )

        if not np.array_equal(time_columns, reference_time_columns):
            raise AssertionError(
                f"{parcel_uid}: clean/reference time columns differ."
            )

        if ndvi_clean.ndim != 2:
            raise AssertionError(
                f"{parcel_uid}: NDVI must be 2-D, got {ndvi_clean.shape}"
            )

        pixel_count, time_count = ndvi_clean.shape

        if len(time_columns) != time_count:
            raise AssertionError(
                f"{parcel_uid}: time-column length mismatch."
            )
        if target_core_curve.shape != (time_count,):
            raise AssertionError(
                f"{parcel_uid}: target core curve shape mismatch."
            )
        if reference_median.shape != (time_count,):
            raise AssertionError(
                f"{parcel_uid}: reference median shape mismatch."
            )
        if reference_sigma.shape != (time_count,):
            raise AssertionError(
                f"{parcel_uid}: reference sigma shape mismatch."
            )
        if reference_valid_count.shape != (time_count,):
            raise AssertionError(
                f"{parcel_uid}: reference-count shape mismatch."
            )
        if center_mask.shape != (pixel_count,):
            raise AssertionError(
                f"{parcel_uid}: center-mask shape mismatch."
            )
        if boundary_mask.shape != (pixel_count,):
            raise AssertionError(
                f"{parcel_uid}: boundary-mask shape mismatch."
            )

        if not np.array_equal(
            stored_valid_mask,
            np.isfinite(ndvi_clean),
        ):
            raise AssertionError(
                f"{parcel_uid}: stored valid mask disagrees with NDVI."
            )

        finite_clean = ndvi_clean[np.isfinite(ndvi_clean)]
        if finite_clean.size == 0:
            raise AssertionError(
                f"{parcel_uid}: no finite clean NDVI observations."
            )
        if finite_clean.min() < NDVI_MIN - 1e-7:
            raise AssertionError(
                f"{parcel_uid}: clean NDVI below {NDVI_MIN}."
            )
        if finite_clean.max() > NDVI_MAX + 1e-7:
            raise AssertionError(
                f"{parcel_uid}: clean NDVI above {NDVI_MAX}."
            )

        if np.any(center_mask & boundary_mask):
            raise AssertionError(
                f"{parcel_uid}: center and boundary masks overlap."
            )
        if not np.all(center_mask | boundary_mask):
            raise AssertionError(
                f"{parcel_uid}: pixels outside center/boundary masks."
            )

        if int(center_mask.sum()) != int(row["clean_center_count"]):
            raise AssertionError(
                f"{parcel_uid}: center-count mismatch."
            )
        if int(boundary_mask.sum()) != int(row["clean_boundary_count"]):
            raise AssertionError(
                f"{parcel_uid}: boundary-count mismatch."
            )
        if pixel_count != int(row["clean_pixel_count"]):
            raise AssertionError(
                f"{parcel_uid}: pixel-count mismatch."
            )
        if time_count != int(row["time_count"]):
            raise AssertionError(
                f"{parcel_uid}: time-count mismatch."
            )

        center_valid_ratio = stored_valid_mask[
            center_mask,
            :
        ].mean(axis=0)
        boundary_valid_ratio = stored_valid_mask[
            boundary_mask,
            :
        ].mean(axis=0)

        ndvi_injected = ndvi_clean.copy()
        injection_intended_mask = np.zeros_like(
            stored_valid_mask,
            dtype=bool,
        )
        actual_change_mask = np.zeros_like(
            stored_valid_mask,
            dtype=bool,
        )
        phenological_pixel_gt = np.zeros_like(
            stored_valid_mask,
            dtype=bool,
        )
        injection_time_gt = np.zeros(
            time_count,
            dtype=bool,
        )
        parcel_time_gt = np.zeros(
            time_count,
            dtype=bool,
        )
        floor_clipped_mask = np.zeros_like(
            stored_valid_mask,
            dtype=bool,
        )

        severity_sigma = float(row["severity_sigma"])
        duration = int(row["duration_valid_times"])
        spatial_coverage = float(row["spatial_coverage"])
        desired_stage = str(row["desired_event_stage"])

        if case_type == "clean_control":
            event_start_index = -1
            event_end_index = -1
            event_indices = np.asarray([], dtype=np.int32)
            actual_stage = "none"
            stage_fallback_used = False
            window_tier = "none"
            window_tier_index = 0
            window_max_abs_z_limit = np.nan
            window_min_valid_ratio = np.nan
            window_actual_max_abs_z = np.nan
            candidate_window_count = 0
            preferred_candidate_window_count = 0
            target_region_name = "none"
            target_region_mask = np.zeros(
                pixel_count,
                dtype=bool,
            )
            event_z_score = np.full(
                time_count,
                np.nan,
                dtype=np.float64,
            )

            if severity_sigma != 0.0 or duration != 0:
                raise AssertionError(
                    f"{parcel_uid}: clean control must have zero "
                    f"severity and duration."
                )
        else:
            if case_type == "core_level_shift":
                target_region_name = "center"
                target_region_mask = center_mask
                target_region_valid_ratio = center_valid_ratio
            elif case_type == "boundary_only":
                target_region_name = "boundary"
                target_region_mask = boundary_mask
                target_region_valid_ratio = boundary_valid_ratio
            else:
                raise ValueError(
                    f"{parcel_uid}: unknown case type {case_type!r}"
                )

            if severity_sigma <= 0:
                raise AssertionError(
                    f"{parcel_uid}: injection severity must be > 0."
                )
            if duration <= 0:
                raise AssertionError(
                    f"{parcel_uid}: injection duration must be > 0."
                )
            if not np.isclose(spatial_coverage, 1.0):
                raise AssertionError(
                    f"{parcel_uid}: pilot spatial coverage must equal 1."
                )

            window = choose_event_window(
                parcel_uid=parcel_uid,
                desired_stage=desired_stage,
                duration=duration,
                target_core_curve=target_core_curve,
                reference_median=reference_median,
                reference_sigma=reference_sigma,
                reference_valid_count=reference_valid_count,
                center_valid_ratio=center_valid_ratio,
                target_region_valid_ratio=target_region_valid_ratio,
            )

            event_start_index = int(
                window["event_start_index"]
            )
            event_end_index = int(
                window["event_end_index"]
            )
            event_indices = window["event_indices"]
            actual_stage = str(
                window["actual_event_stage"]
            )
            stage_fallback_used = bool(
                window["stage_fallback_used"]
            )
            window_tier = str(window["window_tier"])
            window_tier_index = int(
                window["window_tier_index"]
            )
            window_max_abs_z_limit = float(
                window["window_max_abs_z_limit"]
            )
            window_min_valid_ratio = float(
                window["window_min_valid_ratio"]
            )
            window_actual_max_abs_z = float(
                window["window_actual_max_abs_z"]
            )
            candidate_window_count = int(
                window["candidate_window_count"]
            )
            preferred_candidate_window_count = int(
                window["preferred_candidate_window_count"]
            )
            event_z_score = window["z_score"]

            injection_time_gt[event_indices] = True
            if case_type == "core_level_shift":
                parcel_time_gt[event_indices] = True

            for time_index in event_indices:
                intended_pixels = (
                    target_region_mask
                    & stored_valid_mask[:, time_index]
                )

                if not intended_pixels.any():
                    raise AssertionError(
                        f"{parcel_uid}: no valid target pixels at "
                        f"{time_columns[time_index]}"
                    )

                shift = severity_sigma * reference_sigma[time_index]
                if not np.isfinite(shift) or shift <= 0:
                    raise AssertionError(
                        f"{parcel_uid}: invalid shift={shift} at "
                        f"{time_columns[time_index]}"
                    )

                before = ndvi_clean[
                    intended_pixels,
                    time_index,
                ]
                raw_after = before - shift
                floor_clipped = raw_after < NDVI_MIN
                after = np.clip(
                    raw_after,
                    NDVI_MIN,
                    NDVI_MAX,
                )

                ndvi_injected[
                    intended_pixels,
                    time_index,
                ] = after
                injection_intended_mask[
                    intended_pixels,
                    time_index,
                ] = True

                changed = np.abs(after - before) > CHANGE_TOLERANCE
                changed_pixel_indices = np.flatnonzero(
                    intended_pixels
                )[changed]
                actual_change_mask[
                    changed_pixel_indices,
                    time_index,
                ] = True

                floor_clipped_pixel_indices = np.flatnonzero(
                    intended_pixels
                )[floor_clipped]
                floor_clipped_mask[
                    floor_clipped_pixel_indices,
                    time_index,
                ] = True

                if case_type == "core_level_shift":
                    phenological_pixel_gt[
                        intended_pixels,
                        time_index,
                    ] = True

        invalid_mask = ~stored_valid_mask
        if not np.all(
            np.isnan(ndvi_injected[invalid_mask])
            == np.isnan(ndvi_clean[invalid_mask])
        ):
            raise AssertionError(
                f"{parcel_uid}: invalid-observation mask changed."
            )

        finite_injected = ndvi_injected[np.isfinite(ndvi_injected)]
        if finite_injected.size == 0:
            raise AssertionError(
                f"{parcel_uid}: no finite injected observations."
            )
        if finite_injected.min() < NDVI_MIN - 1e-7:
            raise AssertionError(
                f"{parcel_uid}: injected NDVI below {NDVI_MIN}."
            )
        if finite_injected.max() > NDVI_MAX + 1e-7:
            raise AssertionError(
                f"{parcel_uid}: injected NDVI above {NDVI_MAX}."
            )

        outside_target_change_count = 0

        if case_type == "core_level_shift":
            outside_target_change_count = int(
                actual_change_mask[boundary_mask, :].sum()
            )
            if outside_target_change_count:
                raise AssertionError(
                    f"{parcel_uid}: core case changed boundary pixels."
                )
            if not np.array_equal(
                parcel_time_gt,
                injection_time_gt,
            ):
                raise AssertionError(
                    f"{parcel_uid}: core case parcel/time GT mismatch."
                )
        elif case_type == "boundary_only":
            outside_target_change_count = int(
                actual_change_mask[center_mask, :].sum()
            )
            if outside_target_change_count:
                raise AssertionError(
                    f"{parcel_uid}: boundary case changed center pixels."
                )
            if parcel_time_gt.any():
                raise AssertionError(
                    f"{parcel_uid}: boundary-only parcel GT must be 0."
                )
            if phenological_pixel_gt.any():
                raise AssertionError(
                    f"{parcel_uid}: boundary-only phenology pixel GT "
                    f"must be 0."
                )
        else:
            if not np.array_equal(
                ndvi_injected,
                ndvi_clean,
                equal_nan=True,
            ):
                raise AssertionError(
                    f"{parcel_uid}: clean control was modified."
                )
            if (
                injection_intended_mask.any()
                or actual_change_mask.any()
                or phenological_pixel_gt.any()
                or injection_time_gt.any()
                or parcel_time_gt.any()
                or floor_clipped_mask.any()
            ):
                raise AssertionError(
                    f"{parcel_uid}: clean-control GT is not all zero."
                )

        intended_count = int(injection_intended_mask.sum())
        actual_change_count = int(actual_change_mask.sum())
        phenological_pixel_gt_count = int(
            phenological_pixel_gt.sum()
        )
        floor_clipped_count = int(floor_clipped_mask.sum())
        clipped_count = intended_count - actual_change_count

        if np.any(floor_clipped_mask & ~injection_intended_mask):
            raise AssertionError(
                f"{parcel_uid}: floor-clipped observations outside "
                f"the intended injection mask."
            )

        if case_type != "clean_control":
            if int(injection_time_gt.sum()) != duration:
                raise AssertionError(
                    f"{parcel_uid}: event duration mismatch."
                )
            if intended_count <= 0:
                raise AssertionError(
                    f"{parcel_uid}: injection changed no intended pixels."
                )

        clean_center_curve = nanmedian_axis0(
            ndvi_clean[center_mask, :]
        )
        injected_center_curve = nanmedian_axis0(
            ndvi_injected[center_mask, :]
        )
        clean_boundary_curve = nanmedian_axis0(
            ndvi_clean[boundary_mask, :]
        )
        injected_boundary_curve = nanmedian_axis0(
            ndvi_injected[boundary_mask, :]
        )

        output_name = safe_case_filename(case_uid)
        output_path = INJECTED_DIR / output_name

        if output_path.exists() and not FORCE:
            raise FileExistsError(output_path)

        event_start_time_column = (
            str(time_columns[event_start_index])
            if event_start_index >= 0
            else ""
        )
        event_end_time_column = (
            str(time_columns[event_end_index])
            if event_end_index >= 0
            else ""
        )

        np.savez_compressed(
            output_path,
            ndvi_injected=ndvi_injected.astype(
                np.float32,
                copy=False,
            ),
            valid_mask=stored_valid_mask.astype(
                np.bool_,
                copy=False,
            ),
            x=x,
            y=y,
            center_mask=center_mask.astype(
                np.bool_,
                copy=False,
            ),
            boundary_mask=boundary_mask.astype(
                np.bool_,
                copy=False,
            ),
            time_columns=np.asarray(
                time_columns,
                dtype="U16",
            ),
            injection_intended_mask=(
                injection_intended_mask.astype(
                    np.bool_,
                    copy=False,
                )
            ),
            actual_change_mask=actual_change_mask.astype(
                np.bool_,
                copy=False,
            ),
            floor_clipped_mask=floor_clipped_mask.astype(
                np.bool_,
                copy=False,
            ),
            phenological_pixel_gt=(
                phenological_pixel_gt.astype(
                    np.bool_,
                    copy=False,
                )
            ),
            injection_time_gt=injection_time_gt.astype(
                np.bool_,
                copy=False,
            ),
            parcel_time_gt=parcel_time_gt.astype(
                np.bool_,
                copy=False,
            ),
            target_clean_center_curve=target_core_curve.astype(
                np.float32,
                copy=False,
            ),
            reference_median=reference_median.astype(
                np.float32,
                copy=False,
            ),
            reference_sigma_raw=reference_sigma.astype(
                np.float32,
                copy=False,
            ),
            reference_valid_count=reference_valid_count.astype(
                np.int32,
                copy=False,
            ),
            year=np.asarray(year, dtype="U8"),
            region=np.asarray(region, dtype="U8"),
            source_file=np.asarray(
                source_file,
                dtype="U128",
            ),
            parcel_id=np.asarray(
                parcel_id,
                dtype=np.int64,
            ),
            crop_label=np.asarray(
                crop_label,
                dtype=np.int64,
            ),
            parcel_uid=np.asarray(
                parcel_uid,
                dtype="U256",
            ),
            case_uid=np.asarray(
                case_uid,
                dtype="U384",
            ),
            pilot_case_type=np.asarray(
                case_type,
                dtype="U64",
            ),
            target_region=np.asarray(
                target_region_name,
                dtype="U16",
            ),
            severity_sigma=np.asarray(
                severity_sigma,
                dtype=np.float64,
            ),
            duration_valid_times=np.asarray(
                duration,
                dtype=np.int32,
            ),
            event_start_index=np.asarray(
                event_start_index,
                dtype=np.int32,
            ),
            event_end_index=np.asarray(
                event_end_index,
                dtype=np.int32,
            ),
            desired_event_stage=np.asarray(
                desired_stage,
                dtype="U16",
            ),
            actual_event_stage=np.asarray(
                actual_stage,
                dtype="U16",
            ),
            window_tier=np.asarray(
                window_tier,
                dtype="U32",
            ),
            phenological_event_gt=np.asarray(
                case_type == "core_level_shift",
                dtype=np.bool_,
            ),
            boundary_artifact_control=np.asarray(
                case_type == "boundary_only",
                dtype=np.bool_,
            ),
            ndvi_min=np.asarray(NDVI_MIN, dtype=np.float64),
            ndvi_max=np.asarray(NDVI_MAX, dtype=np.float64),
        )

        injected_sha256 = sha256_file(output_path)

        if event_indices.size:
            event_shifts = (
                severity_sigma
                * reference_sigma[event_indices]
            )
            minimum_event_shift = float(event_shifts.min())
            median_event_shift = float(
                np.median(event_shifts)
            )
            maximum_event_shift = float(event_shifts.max())
            minimum_event_target_valid_ratio = float(
                (
                    center_valid_ratio[event_indices]
                    if case_type == "core_level_shift"
                    else boundary_valid_ratio[event_indices]
                ).min()
            )
            minimum_event_center_valid_ratio = float(
                center_valid_ratio[event_indices].min()
            )
        else:
            minimum_event_shift = np.nan
            median_event_shift = np.nan
            maximum_event_shift = np.nan
            minimum_event_target_valid_ratio = np.nan
            minimum_event_center_valid_ratio = np.nan

        case_rows.append(
            {
                "year": year,
                "region": region,
                "experiment_id": f"{year}_{region}",
                "file": source_file,
                "parcel_id": parcel_id,
                "crop_label": crop_label,
                "parcel_uid": parcel_uid,
                "case_uid": case_uid,
                "pilot_case_type": case_type,
                "target_region": target_region_name,
                "injection_seed": INJECTION_SEED,
                "severity_sigma": severity_sigma,
                "duration_valid_times": duration,
                "spatial_coverage": spatial_coverage,
                "desired_event_stage": desired_stage,
                "actual_event_stage": actual_stage,
                "stage_fallback_used": stage_fallback_used,
                "window_tier": window_tier,
                "window_tier_index": window_tier_index,
                "window_max_abs_z_limit": (
                    window_max_abs_z_limit
                ),
                "window_min_valid_ratio": (
                    window_min_valid_ratio
                ),
                "window_actual_max_abs_z": (
                    window_actual_max_abs_z
                ),
                "candidate_window_count": (
                    candidate_window_count
                ),
                "preferred_candidate_window_count": (
                    preferred_candidate_window_count
                ),
                "event_start_index": event_start_index,
                "event_end_index": event_end_index,
                "event_start_time_column": (
                    event_start_time_column
                ),
                "event_end_time_column": (
                    event_end_time_column
                ),
                "phenological_event_gt": (
                    case_type == "core_level_shift"
                ),
                "boundary_artifact_control": (
                    case_type == "boundary_only"
                ),
                "clean_negative_control": (
                    case_type == "clean_control"
                ),
                "pixel_count": pixel_count,
                "center_count": int(center_mask.sum()),
                "boundary_count": int(
                    boundary_mask.sum()
                ),
                "time_count": time_count,
                "reference_total_count": (
                    reference_total_count
                ),
                "minimum_reference_valid_count": int(
                    reference_valid_count.min()
                ),
                "minimum_event_target_valid_ratio": (
                    minimum_event_target_valid_ratio
                ),
                "minimum_event_center_valid_ratio": (
                    minimum_event_center_valid_ratio
                ),
                "minimum_event_shift": minimum_event_shift,
                "median_event_shift": median_event_shift,
                "maximum_event_shift": maximum_event_shift,
                "intended_injection_observation_count": (
                    intended_count
                ),
                "actual_changed_observation_count": (
                    actual_change_count
                ),
                "clipped_or_unchanged_observation_count": (
                    clipped_count
                ),
                "floor_clipped_observation_count": (
                    floor_clipped_count
                ),
                "floor_clipped_observation_ratio": (
                    floor_clipped_count / intended_count
                    if intended_count
                    else 0.0
                ),
                "phenological_pixel_gt_count": (
                    phenological_pixel_gt_count
                ),
                "outside_target_change_count": (
                    outside_target_change_count
                ),
                "clean_case_path": str(
                    clean_case_path.resolve()
                ),
                "clean_case_sha256": clean_sha256,
                "reference_path": str(
                    reference_path.resolve()
                ),
                "reference_sha256": reference_sha256,
                "injected_case_file": output_name,
                "injected_case_relpath": str(
                    output_path.relative_to(PROJECT_ROOT)
                ),
                "injected_case_path": str(
                    output_path.resolve()
                ),
                "injected_case_sha256": injected_sha256,
                "injected_ndvi_min": float(
                    finite_injected.min()
                ),
                "injected_ndvi_max": float(
                    finite_injected.max()
                ),
            }
        )

        for time_index, time_column in enumerate(time_columns):
            time_rows.append(
                {
                    "year": year,
                    "region": region,
                    "experiment_id": f"{year}_{region}",
                    "file": source_file,
                    "parcel_id": parcel_id,
                    "crop_label": crop_label,
                    "parcel_uid": parcel_uid,
                    "case_uid": case_uid,
                    "pilot_case_type": case_type,
                    "t_index_zero_based": time_index,
                    "t_index_one_based": time_index + 1,
                    "time_column": str(time_column),
                    "injection_time_gt": bool(
                        injection_time_gt[time_index]
                    ),
                    "parcel_time_gt": bool(
                        parcel_time_gt[time_index]
                    ),
                    "phenological_event_gt": (
                        case_type == "core_level_shift"
                    ),
                    "intended_injection_pixel_count": int(
                        injection_intended_mask[
                            :,
                            time_index,
                        ].sum()
                    ),
                    "actual_changed_pixel_count": int(
                        actual_change_mask[
                            :,
                            time_index,
                        ].sum()
                    ),
                    "floor_clipped_pixel_count": int(
                        floor_clipped_mask[
                            :,
                            time_index,
                        ].sum()
                    ),
                    "phenological_pixel_gt_count": int(
                        phenological_pixel_gt[
                            :,
                            time_index,
                        ].sum()
                    ),
                    "clean_center_median": float(
                        clean_center_curve[time_index]
                    )
                    if np.isfinite(
                        clean_center_curve[time_index]
                    )
                    else np.nan,
                    "injected_center_median": float(
                        injected_center_curve[time_index]
                    )
                    if np.isfinite(
                        injected_center_curve[time_index]
                    )
                    else np.nan,
                    "clean_boundary_median": float(
                        clean_boundary_curve[time_index]
                    )
                    if np.isfinite(
                        clean_boundary_curve[time_index]
                    )
                    else np.nan,
                    "injected_boundary_median": float(
                        injected_boundary_curve[time_index]
                    )
                    if np.isfinite(
                        injected_boundary_curve[time_index]
                    )
                    else np.nan,
                    "reference_median": float(
                        reference_median[time_index]
                    ),
                    "reference_sigma_raw": float(
                        reference_sigma[time_index]
                    ),
                    "reference_valid_count": int(
                        reference_valid_count[time_index]
                    ),
                    "target_core_abs_z_clean": float(
                        event_z_score[time_index]
                    )
                    if np.isfinite(
                        event_z_score[time_index]
                    )
                    else np.nan,
                    "center_valid_ratio": float(
                        center_valid_ratio[time_index]
                    ),
                    "boundary_valid_ratio": float(
                        boundary_valid_ratio[time_index]
                    ),
                }
            )

        event_id = (
            f"{case_uid}|event1"
            if event_start_index >= 0
            else ""
        )

        event_rows.append(
            {
                "year": year,
                "region": region,
                "experiment_id": f"{year}_{region}",
                "file": source_file,
                "parcel_id": parcel_id,
                "crop_label": crop_label,
                "parcel_uid": parcel_uid,
                "case_uid": case_uid,
                "event_id": event_id,
                "pilot_case_type": case_type,
                "injection_event_present": (
                    event_start_index >= 0
                ),
                "phenological_event_gt": (
                    case_type == "core_level_shift"
                ),
                "boundary_artifact_control": (
                    case_type == "boundary_only"
                ),
                "clean_negative_control": (
                    case_type == "clean_control"
                ),
                "target_region": target_region_name,
                "severity_sigma": severity_sigma,
                "duration_valid_times": duration,
                "event_start_index": event_start_index,
                "event_end_index": event_end_index,
                "event_start_time_column": (
                    event_start_time_column
                ),
                "event_end_time_column": (
                    event_end_time_column
                ),
                "desired_event_stage": desired_stage,
                "actual_event_stage": actual_stage,
                "stage_fallback_used": (
                    stage_fallback_used
                ),
                "window_tier": window_tier,
                "window_actual_max_abs_z": (
                    window_actual_max_abs_z
                ),
            }
        )

        print(
            f"[{case_number + 1:03d}/120] "
            f"{year}_{region} {case_type:16s} "
            f"stage={actual_stage:6s} "
            f"tier={window_tier:12s} "
            f"event={event_start_time_column or '-'}"
            f"..{event_end_time_column or '-'} "
            f"intended={intended_count:,} "
            f"changed={actual_change_count:,}"
        )

    case_index = pd.DataFrame(case_rows)
    parcel_time_gt = pd.DataFrame(time_rows)
    event_gt = pd.DataFrame(event_rows)

    if len(case_index) != 120:
        raise AssertionError(
            f"Generated case index rows={len(case_index)}, expected 120"
        )
    if len(event_gt) != 120:
        raise AssertionError(
            f"Generated event rows={len(event_gt)}, expected 120"
        )

    for frame, label, key in (
        (case_index, "case index", "case_uid"),
        (event_gt, "event table", "case_uid"),
    ):
        duplicate_rows = int(
            frame[key].duplicated(keep=False).sum()
        )
        if duplicate_rows:
            raise AssertionError(
                f"{label} duplicate {key} rows={duplicate_rows}"
            )

    duplicate_time_rows = int(
        parcel_time_gt.duplicated(
            ["case_uid", "t_index_zero_based"],
            keep=False,
        ).sum()
    )
    if duplicate_time_rows:
        raise AssertionError(
            f"Parcel-time GT duplicate rows={duplicate_time_rows}"
        )

    expected_time_rows = int(case_index["time_count"].sum())
    if len(parcel_time_gt) != expected_time_rows:
        raise AssertionError(
            f"Parcel-time rows={len(parcel_time_gt)}, "
            f"expected={expected_time_rows}"
        )

    missing_generated_files = int(
        (~case_index["injected_case_path"].map(
            lambda value: Path(value).exists()
        )).sum()
    )
    if missing_generated_files:
        raise AssertionError(
            f"Missing generated NPZ files={missing_generated_files}"
        )

    expected_parcel_positive_times = 48 * 3
    actual_parcel_positive_times = int(
        parcel_time_gt["parcel_time_gt"].sum()
    )
    if actual_parcel_positive_times != expected_parcel_positive_times:
        raise AssertionError(
            f"Parcel-positive times={actual_parcel_positive_times}, "
            f"expected={expected_parcel_positive_times}"
        )

    boundary_positive_parcel_times = int(
        parcel_time_gt.loc[
            parcel_time_gt["pilot_case_type"].eq(
                "boundary_only"
            ),
            "parcel_time_gt",
        ].sum()
    )
    clean_positive_parcel_times = int(
        parcel_time_gt.loc[
            parcel_time_gt["pilot_case_type"].eq(
                "clean_control"
            ),
            "parcel_time_gt",
        ].sum()
    )

    if boundary_positive_parcel_times != 0:
        raise AssertionError(
            "Boundary-only cases have positive parcel-time GT."
        )
    if clean_positive_parcel_times != 0:
        raise AssertionError(
            "Clean controls have positive parcel-time GT."
        )

    if int(case_index["outside_target_change_count"].sum()) != 0:
        raise AssertionError(
            "Some cases changed pixels outside the target region."
        )

    case_index = case_index.sort_values(
        [
            "year",
            "region",
            "pilot_case_type",
            "parcel_uid",
        ]
    ).reset_index(drop=True)

    parcel_time_gt = parcel_time_gt.sort_values(
        ["year", "region", "case_uid", "t_index_zero_based"]
    ).reset_index(drop=True)

    event_gt = event_gt.sort_values(
        ["year", "region", "pilot_case_type", "parcel_uid"]
    ).reset_index(drop=True)

    audit = (
        case_index.groupby(
            [
                "year",
                "region",
                "experiment_id",
                "pilot_case_type",
            ],
            as_index=False,
        )
        .agg(
            case_rows=("case_uid", "size"),
            unique_parcels=("parcel_uid", "nunique"),
            total_intended_observations=(
                "intended_injection_observation_count",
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
            stage_fallback_rows=(
                "stage_fallback_used",
                "sum",
            ),
            strict_window_rows=(
                "window_tier",
                lambda values: int(
                    (values == "strict").sum()
                ),
            ),
            relaxed_1p5_rows=(
                "window_tier",
                lambda values: int(
                    (values == "relaxed_1p5").sum()
                ),
            ),
            relaxed_2p0_rows=(
                "window_tier",
                lambda values: int(
                    (values == "relaxed_2p0").sum()
                ),
            ),
            minimum_event_target_valid_ratio=(
                "minimum_event_target_valid_ratio",
                "min",
            ),
            maximum_window_abs_z=(
                "window_actual_max_abs_z",
                "max",
            ),
            minimum_event_shift=(
                "minimum_event_shift",
                "min",
            ),
            maximum_event_shift=(
                "maximum_event_shift",
                "max",
            ),
        )
    )

    save_dataframe_npy(case_index, CASE_INDEX_NPY)
    case_index.to_csv(
        CASE_INDEX_CSV,
        index=False,
        encoding="utf-8-sig",
    )

    save_dataframe_npy(parcel_time_gt, PARCEL_TIME_GT_NPY)
    parcel_time_gt.to_csv(
        PARCEL_TIME_GT_CSV,
        index=False,
        encoding="utf-8-sig",
    )

    save_dataframe_npy(event_gt, EVENT_GT_NPY)
    event_gt.to_csv(
        EVENT_GT_CSV,
        index=False,
        encoding="utf-8-sig",
    )

    save_dataframe_npy(audit, AUDIT_NPY)
    audit.to_csv(
        AUDIT_CSV,
        index=False,
        encoding="utf-8-sig",
    )

    payload = {
        "status": "passed",
        "created_at": datetime.now().isoformat(
            timespec="seconds"
        ),
        "project_root": str(PROJECT_ROOT),
        "pilot_manifest": str(PILOT_MANIFEST_PATH),
        "clean_case_index": str(CLEAN_INDEX_PATH),
        "reference_index": str(REFERENCE_INDEX_PATH),
        "injected_directory": str(INJECTED_DIR),
        "injection_seed": INJECTION_SEED,
        "ndvi_min": NDVI_MIN,
        "ndvi_max": NDVI_MAX,
        "window_tiers": [
            {
                "name": name,
                "max_abs_z": max_abs_z,
                "min_valid_ratio": min_valid_ratio,
            }
            for name, max_abs_z, min_valid_ratio in WINDOW_TIERS
        ],
        "generated_cases": int(len(case_index)),
        "generated_npz_files": int(
            len(list(INJECTED_DIR.glob("injected_*.npz")))
        ),
        "missing_generated_files": (
            missing_generated_files
        ),
        "parcel_time_rows": int(len(parcel_time_gt)),
        "event_rows": int(len(event_gt)),
        "case_counts": {
            str(key): int(value)
            for key, value in (
                case_index["pilot_case_type"]
                .value_counts()
                .to_dict()
                .items()
            )
        },
        "phenological_event_count": int(
            event_gt["phenological_event_gt"].sum()
        ),
        "boundary_artifact_control_count": int(
            event_gt["boundary_artifact_control"].sum()
        ),
        "clean_negative_control_count": int(
            event_gt["clean_negative_control"].sum()
        ),
        "parcel_positive_time_count": (
            actual_parcel_positive_times
        ),
        "boundary_positive_parcel_times": (
            boundary_positive_parcel_times
        ),
        "clean_positive_parcel_times": (
            clean_positive_parcel_times
        ),
        "outside_target_change_count": int(
            case_index["outside_target_change_count"].sum()
        ),
        "floor_clipped_observation_count": int(
            case_index["floor_clipped_observation_count"].sum()
        ),
        "floor_clipped_observation_ratio": float(
            case_index["floor_clipped_observation_count"].sum()
            / case_index[
                "intended_injection_observation_count"
            ].sum()
        )
        if int(
            case_index[
                "intended_injection_observation_count"
            ].sum()
        )
        else 0.0,
        "stage_fallback_rows": int(
            case_index["stage_fallback_used"].sum()
        ),
        "window_tier_counts": {
            str(key): int(value)
            for key, value in (
                case_index["window_tier"]
                .value_counts()
                .to_dict()
                .items()
            )
        },
        "injected_ndvi_min": float(
            case_index["injected_ndvi_min"].min()
        ),
        "injected_ndvi_max": float(
            case_index["injected_ndvi_max"].max()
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
    print("SEMI-SYNTHETIC PILOT GENERATION PASSED")
    print("=" * 120)
    print(f"Generated cases       : {len(case_index):,}")
    print(
        f"Generated NPZ files   : "
        f"{len(list(INJECTED_DIR.glob('injected_*.npz'))):,}"
    )
    print(f"Parcel-time rows      : {len(parcel_time_gt):,}")
    print(f"Phenology events      : {int(event_gt['phenological_event_gt'].sum()):,}")
    print(
        f"Boundary controls     : "
        f"{int(event_gt['boundary_artifact_control'].sum()):,}"
    )
    print(
        f"Clean controls        : "
        f"{int(event_gt['clean_negative_control'].sum()):,}"
    )
    print(f"Parcel-positive times : {actual_parcel_positive_times:,}")
    print(f"Outside-target changes: 0")
    total_floor_clipped = int(
        case_index["floor_clipped_observation_count"].sum()
    )
    total_intended = int(
        case_index[
            "intended_injection_observation_count"
        ].sum()
    )
    floor_ratio = (
        total_floor_clipped / total_intended
        if total_intended
        else 0.0
    )
    print(
        f"Floor-clipped obs     : "
        f"{total_floor_clipped:,}/{total_intended:,} "
        f"({floor_ratio:.6f})"
    )
    print(
        f"Stage fallbacks       : "
        f"{int(case_index['stage_fallback_used'].sum()):,}"
    )
    print(
        f"Window tiers          : "
        f"{case_index['window_tier'].value_counts().to_dict()}"
    )
    print(
        f"Injected NDVI range   : "
        f"[{case_index['injected_ndvi_min'].min():.6f}, "
        f"{case_index['injected_ndvi_max'].max():.6f}]"
    )
    print(f"Case index NPY        : {CASE_INDEX_NPY}")
    print(f"Parcel-time GT NPY    : {PARCEL_TIME_GT_NPY}")
    print(f"Event GT NPY          : {EVENT_GT_NPY}")
    print(f"Audit JSON            : {AUDIT_JSON}")


if __name__ == "__main__":
    main()
