# -*- coding: utf-8 -*-
"""Find a clip-safe replacement for the single infeasible pilot parcel.

This is a read-only search. It does not modify the current pilot manifest,
clean/reference caches, injected cases, or formal experiment outputs.

The script:
1. reads the one parcel marked replacement_required by 12g;
2. reconstructs the full eligible pool for the same year-region unit;
3. excludes all 120 current pilot parcels;
4. prioritizes the same boundary-ratio and size quartiles;
5. reconstructs candidate clean pixel arrays from Stage 3;
6. rebuilds exact leave-one-out crop-core median/MAD references from Stage 4;
7. searches middle-stage, 3-time, 2.5-sigma core-shift windows;
8. requires:
       case clip ratio <= 5%
       maximum per-time clip ratio <= 10%
9. writes a deterministic ranked replacement list.

Outputs
-------
output_npy_v1/12_semisynthetic_pilot_v1/
    clip_safe_replacement_search_v1/
        replacement_search_evaluated.npy/.csv
        replacement_search_accepted.npy/.csv
        selected_replacement.npy/.csv
        replacement_search_audit.json

Run from project root:
    python .\12h_find_clip_safe_replacement.py
"""

from __future__ import annotations

import hashlib
import json
import warnings
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from config import NDVI_MAX, NDVI_MIN
from npy_table_io import read_table, save_dataframe_npy


RANDOM_SEED = 42

MIN_CENTER_PIXELS = 30
MIN_BOUNDARY_PIXELS = 3
MIN_VALID_TIMES = 20
MIN_REFERENCE_PARCELS = 10

MAD_SCALE = 1.4826
CURVE_ATOL = 1e-6
CURVE_RTOL = 1e-5

SEVERITY_SIGMA = 2.5
DURATION = 3
DESIRED_STAGE = "middle"

PRIMARY_MAX_CASE_CLIP_RATIO = 0.05
PRIMARY_MAX_TIME_CLIP_RATIO = 0.10

WINDOW_TIERS = (
    ("strict", 1.0, 0.80),
    ("relaxed_1p5", 1.5, 0.80),
    ("relaxed_2p0", 2.0, 0.70),
)

TARGET_ACCEPTED = 30
MAX_EVALUATED = 5000


def resolve_project_root() -> Path:
    here = Path(__file__).resolve()
    for candidate in (here.parent, here.parents[1]):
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
OUTPUT_ROOT = PROJECT_ROOT / "output_npy_v1"

PILOT_DIR = OUTPUT_ROOT / "12_semisynthetic_pilot_v1"
PILOT_MANIFEST_PATH = PILOT_DIR / "pilot_parcel_manifest.npy"

FEASIBILITY_DIR = PILOT_DIR / "clip_feasibility_v1"
FEASIBILITY_CASE_PATH = (
    FEASIBILITY_DIR / "pilot_clip_feasibility_by_case.npy"
)

COMMON_DIR = (
    OUTPUT_ROOT
    / "common_set_summary_2019-2020_TCG-TCF-TDG_6units"
)
COMMON_MANIFEST_PATH = COMMON_DIR / "common_set_parcel_manifest.npy"

OUT_DIR = PILOT_DIR / "clip_safe_replacement_search_v1"

EVALUATED_NPY = OUT_DIR / "replacement_search_evaluated.npy"
EVALUATED_CSV = OUT_DIR / "replacement_search_evaluated.csv"

ACCEPTED_NPY = OUT_DIR / "replacement_search_accepted.npy"
ACCEPTED_CSV = OUT_DIR / "replacement_search_accepted.csv"

SELECTED_NPY = OUT_DIR / "selected_replacement.npy"
SELECTED_CSV = OUT_DIR / "selected_replacement.csv"

AUDIT_JSON = OUT_DIR / "replacement_search_audit.json"


def validate_required_columns(
    frame: pd.DataFrame,
    required: set[str],
    label: str,
) -> None:
    missing = sorted(required - set(frame.columns))
    if missing:
        raise KeyError(f"{label} missing columns: {missing}")


def time_columns(frame: pd.DataFrame) -> list[str]:
    columns = [
        str(column)
        for column in frame.columns
        if str(column).startswith("t")
        and str(column)[1:].isdigit()
    ]
    return sorted(columns, key=lambda value: int(value[1:]))


def choose_reference_count_column(frame: pd.DataFrame) -> str:
    for column in (
        "reference_parcel_count_y",
        "reference_parcel_count_x",
        "reference_parcel_count",
    ):
        if column in frame.columns:
            return column
    raise KeyError("No reference parcel-count column found.")


def safe_qcut(
    series: pd.Series,
    labels: list[str],
) -> pd.Series:
    numeric = pd.to_numeric(series, errors="coerce")
    try:
        result = pd.qcut(
            numeric,
            q=len(labels),
            labels=labels,
            duplicates="drop",
        )
    except ValueError:
        ranks = numeric.rank(method="first")
        result = pd.qcut(
            ranks,
            q=len(labels),
            labels=labels,
            duplicates="drop",
        )
    return result.astype("object").fillna("unknown")


def stable_priority(seed: int, text: str) -> int:
    digest = hashlib.sha256(
        f"{seed}|{text}".encode("utf-8")
    ).digest()
    return int.from_bytes(
        digest[:8],
        byteorder="little",
        signed=False,
    )


def stage_of_window(
    start: int,
    duration: int,
    time_count: int,
) -> str:
    midpoint = start + (duration - 1) / 2.0
    relative = (midpoint + 0.5) / float(time_count)
    if relative < 1.0 / 3.0:
        return "early"
    if relative < 2.0 / 3.0:
        return "middle"
    return "late"


def candidate_starts(
    eligible: np.ndarray,
    duration: int,
) -> list[int]:
    starts: list[int] = []
    stop = len(eligible) - duration + 1
    for start in range(max(0, stop)):
        if bool(np.all(eligible[start : start + duration])):
            starts.append(start)
    return starts


def nanmedian_axis0(values: np.ndarray) -> np.ndarray:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanmedian(values, axis=0)


def evaluate_clip(
    *,
    ndvi: np.ndarray,
    valid_mask: np.ndarray,
    target_mask: np.ndarray,
    reference_sigma: np.ndarray,
    event_indices: np.ndarray,
) -> dict[str, Any]:
    total_intended = 0
    total_clipped = 0
    time_ratios: list[float] = []
    time_intended: list[int] = []
    time_clipped: list[int] = []

    for time_index in event_indices:
        intended = target_mask & valid_mask[:, time_index]
        intended_count = int(intended.sum())
        if intended_count <= 0:
            raise AssertionError(
                f"No valid target pixels at t-index {time_index}"
            )

        shift = SEVERITY_SIGMA * reference_sigma[time_index]
        before = ndvi[intended, time_index]
        clipped_count = int(
            np.sum((before - shift) < NDVI_MIN)
        )

        total_intended += intended_count
        total_clipped += clipped_count
        time_intended.append(intended_count)
        time_clipped.append(clipped_count)
        time_ratios.append(clipped_count / intended_count)

    return {
        "intended_observation_count": total_intended,
        "floor_clipped_observation_count": total_clipped,
        "case_clip_ratio": (
            total_clipped / total_intended
            if total_intended
            else np.nan
        ),
        "max_time_clip_ratio": float(max(time_ratios)),
        "mean_time_clip_ratio": float(np.mean(time_ratios)),
        "per_time_intended_counts": "|".join(
            str(value) for value in time_intended
        ),
        "per_time_clipped_counts": "|".join(
            str(value) for value in time_clipped
        ),
        "per_time_clip_ratios": "|".join(
            f"{value:.8f}" for value in time_ratios
        ),
    }


def best_middle_window(
    *,
    ndvi: np.ndarray,
    valid_mask: np.ndarray,
    center_mask: np.ndarray,
    boundary_mask: np.ndarray,
    target_core_curve: np.ndarray,
    reference_median: np.ndarray,
    reference_sigma: np.ndarray,
    reference_valid_count: np.ndarray,
    time_cols: list[str],
) -> tuple[dict[str, Any] | None, dict[str, Any] | None, int]:
    center_valid_ratio = valid_mask[
        center_mask,
        :
    ].mean(axis=0)

    target_valid_ratio = center_valid_ratio

    finite = (
        np.isfinite(target_core_curve)
        & np.isfinite(reference_median)
        & np.isfinite(reference_sigma)
        & (reference_sigma > 0)
        & (
            reference_valid_count
            >= MIN_REFERENCE_PARCELS
        )
    )

    z_score = np.full(
        target_core_curve.shape,
        np.nan,
        dtype=np.float64,
    )
    z_score[finite] = np.abs(
        target_core_curve[finite]
        - reference_median[finite]
    ) / reference_sigma[finite]

    all_windows: list[dict[str, Any]] = []

    for tier_index, (
        tier_name,
        max_abs_z,
        min_valid_ratio,
    ) in enumerate(WINDOW_TIERS, start=1):
        eligible = (
            finite
            & (z_score <= max_abs_z)
            & (center_valid_ratio >= min_valid_ratio)
            & (target_valid_ratio >= min_valid_ratio)
        )

        for start in candidate_starts(eligible, DURATION):
            actual_stage = stage_of_window(
                start,
                DURATION,
                len(eligible),
            )
            if actual_stage != DESIRED_STAGE:
                continue

            indices = np.arange(
                start,
                start + DURATION,
                dtype=np.int32,
            )
            clip = evaluate_clip(
                ndvi=ndvi,
                valid_mask=valid_mask,
                target_mask=center_mask,
                reference_sigma=reference_sigma,
                event_indices=indices,
            )

            all_windows.append(
                {
                    "window_tier": tier_name,
                    "window_tier_index": tier_index,
                    "window_max_abs_z_limit": max_abs_z,
                    "window_min_valid_ratio": min_valid_ratio,
                    "window_actual_max_abs_z": float(
                        np.max(z_score[indices])
                    ),
                    "event_start_index": int(start),
                    "event_end_index": int(
                        start + DURATION - 1
                    ),
                    "event_start_time_column": str(
                        time_cols[start]
                    ),
                    "event_end_time_column": str(
                        time_cols[start + DURATION - 1]
                    ),
                    "actual_event_stage": actual_stage,
                    **clip,
                    "meets_primary_case_clip": (
                        clip["case_clip_ratio"]
                        <= PRIMARY_MAX_CASE_CLIP_RATIO
                    ),
                    "meets_primary_time_clip": (
                        clip["max_time_clip_ratio"]
                        <= PRIMARY_MAX_TIME_CLIP_RATIO
                    ),
                    "meets_primary_both": (
                        clip["case_clip_ratio"]
                        <= PRIMARY_MAX_CASE_CLIP_RATIO
                        and clip["max_time_clip_ratio"]
                        <= PRIMARY_MAX_TIME_CLIP_RATIO
                    ),
                }
            )

    if not all_windows:
        return None, None, 0

    windows = pd.DataFrame(all_windows).sort_values(
        [
            "case_clip_ratio",
            "max_time_clip_ratio",
            "window_tier_index",
            "event_start_index",
        ],
        ascending=[True, True, True, True],
    )

    best_any = windows.iloc[0].to_dict()

    accepted = windows[
        windows["meets_primary_both"]
    ]
    best_accepted = (
        accepted.iloc[0].to_dict()
        if not accepted.empty
        else None
    )

    return best_any, best_accepted, int(len(windows))


def main() -> None:
    print("=" * 120)
    print("READ-ONLY CLIP-SAFE REPLACEMENT SEARCH")
    print("=" * 120)
    print(f"Project root       : {PROJECT_ROOT}")
    print(f"Pilot manifest     : {PILOT_MANIFEST_PATH}")
    print(f"12g feasibility    : {FEASIBILITY_CASE_PATH}")
    print(f"Common manifest    : {COMMON_MANIFEST_PATH}")
    print(
        f"Criterion          : case <= "
        f"{PRIMARY_MAX_CASE_CLIP_RATIO:.0%}, "
        f"each time <= {PRIMARY_MAX_TIME_CLIP_RATIO:.0%}"
    )
    print(f"Desired stage      : {DESIRED_STAGE}")
    print(f"Target accepted    : {TARGET_ACCEPTED}")
    print(f"Maximum evaluated : {MAX_EVALUATED}")
    print("=" * 120)

    for path in (
        PILOT_MANIFEST_PATH,
        FEASIBILITY_CASE_PATH,
        COMMON_MANIFEST_PATH,
    ):
        if not path.exists():
            raise FileNotFoundError(path)

    pilot = read_table(PILOT_MANIFEST_PATH)
    feasibility = read_table(FEASIBILITY_CASE_PATH)
    common = read_table(COMMON_MANIFEST_PATH)

    validate_required_columns(
        pilot,
        {
            "year",
            "region",
            "file",
            "parcel_id",
            "parcel_uid",
            "case_uid",
            "pilot_case_type",
            "boundary_ratio_quartile",
            "size_quartile",
        },
        "pilot manifest",
    )

    validate_required_columns(
        feasibility,
        {
            "year",
            "region",
            "parcel_uid",
            "pilot_case_type",
            "desired_event_stage",
            "replacement_required",
        },
        "clip feasibility",
    )

    replacement_rows = feasibility[
        feasibility["replacement_required"].astype(bool)
    ]
    if len(replacement_rows) != 1:
        raise AssertionError(
            f"Expected exactly one replacement row, found "
            f"{len(replacement_rows)}"
        )

    failed = replacement_rows.iloc[0]
    failed_uid = str(failed["parcel_uid"])
    year = str(failed["year"])
    region = str(failed["region"])

    if str(failed["pilot_case_type"]) != "core_level_shift":
        raise AssertionError(
            "The infeasible parcel is not core_level_shift."
        )
    if str(failed["desired_event_stage"]) != DESIRED_STAGE:
        raise AssertionError(
            "The infeasible parcel is not assigned to middle stage."
        )

    failed_manifest = pilot[
        pilot["parcel_uid"].astype(str).eq(failed_uid)
    ]
    if len(failed_manifest) != 1:
        raise AssertionError(
            f"Failed parcel manifest rows={len(failed_manifest)}"
        )
    failed_manifest = failed_manifest.iloc[0]

    target_boundary_quartile = str(
        failed_manifest["boundary_ratio_quartile"]
    )
    target_size_quartile = str(
        failed_manifest["size_quartile"]
    )

    print(f"Failed parcel       : {failed_uid}")
    print(f"Unit                : {year}_{region}")
    print(f"Boundary quartile   : {target_boundary_quartile}")
    print(f"Size quartile       : {target_size_quartile}")
    print("=" * 120)

    unit = f"{year}_{region}"
    unit_dir = OUTPUT_ROOT / unit

    center_path = (
        unit_dir
        / "04_parcel_timeseries"
        / "parcel_center_timeseries_median.npy"
    )
    chunk_manifest_path = (
        unit_dir
        / "03_pixel_timeseries"
        / "chunk_manifest.npy"
    )
    ba_path = (
        unit_dir
        / "06_ba_prpad_k2p0_tau0p4_bw1p5"
        / "pixel_vs_parcel_anomaly_comparison.npy"
    )

    for path in (
        center_path,
        chunk_manifest_path,
        ba_path,
    ):
        if not path.exists():
            raise FileNotFoundError(path)

    center = read_table(center_path)
    chunk_manifest = read_table(chunk_manifest_path)
    ba = read_table(ba_path)

    center_required = {
        "year",
        "region",
        "file",
        "parcel_id",
        "crop_label",
        "pixel_count",
        "center_count",
        "boundary_count",
        "center_ratio",
        "boundary_ratio",
        "valid_time_count",
    }
    validate_required_columns(
        center,
        center_required,
        "Stage-4 center",
    )

    validate_required_columns(
        chunk_manifest,
        {
            "source_file",
            "chunk_file",
            "time_count",
            "max_time_count",
        },
        "Stage-3 chunk manifest",
    )

    ref_count_column = choose_reference_count_column(ba)

    common_unit = common[
        common["year"].astype(str).eq(year)
        & common["region"].astype(str).eq(region)
    ].copy()

    center_small = center[
        [
            "year",
            "region",
            "file",
            "parcel_id",
            "crop_label",
            "pixel_count",
            "center_count",
            "boundary_count",
            "center_ratio",
            "boundary_ratio",
            "valid_time_count",
        ]
    ].copy()

    ba_small = ba[
        [
            "year",
            "region",
            "file",
            "parcel_id",
            ref_count_column,
        ]
    ].rename(
        columns={
            ref_count_column: "reference_parcel_count"
        }
    )

    chunk_small = chunk_manifest[
        [
            "source_file",
            "chunk_file",
            "time_count",
            "max_time_count",
        ]
    ].rename(columns={"source_file": "file"})

    merged = (
        common_unit.merge(
            center_small,
            on=["year", "region", "file", "parcel_id"],
            how="left",
            validate="one_to_one",
        )
        .merge(
            ba_small,
            on=["year", "region", "file", "parcel_id"],
            how="left",
            validate="one_to_one",
        )
        .merge(
            chunk_small,
            on="file",
            how="left",
            validate="many_to_one",
        )
    )

    merged["source_stage3_path"] = merged[
        "chunk_file"
    ].map(
        lambda value: str(
            (
                unit_dir
                / "03_pixel_timeseries"
                / str(value)
            ).resolve()
        )
        if pd.notna(value)
        else ""
    )
    merged["stage3_path_exists"] = merged[
        "source_stage3_path"
    ].map(
        lambda value: Path(value).exists()
        if value
        else False
    )

    eligible_mask = (
        merged["crop_label"].notna()
        & pd.to_numeric(
            merged["center_count"],
            errors="coerce",
        ).ge(MIN_CENTER_PIXELS)
        & pd.to_numeric(
            merged["boundary_count"],
            errors="coerce",
        ).ge(MIN_BOUNDARY_PIXELS)
        & pd.to_numeric(
            merged["valid_time_count"],
            errors="coerce",
        ).ge(MIN_VALID_TIMES)
        & pd.to_numeric(
            merged["reference_parcel_count"],
            errors="coerce",
        ).ge(MIN_REFERENCE_PARCELS)
        & merged["stage3_path_exists"]
    )

    eligible = merged[eligible_mask].copy()

    eligible["boundary_ratio_quartile"] = safe_qcut(
        eligible["boundary_ratio"],
        ["Q1", "Q2", "Q3", "Q4"],
    )
    eligible["size_quartile"] = safe_qcut(
        eligible["pixel_count"],
        ["Q1", "Q2", "Q3", "Q4"],
    )

    current_uids = set(pilot["parcel_uid"].astype(str))
    candidates = eligible[
        ~eligible["parcel_uid"].astype(str).isin(
            current_uids
        )
    ].copy()

    candidates["stratum_rank"] = np.select(
        [
            candidates[
                "boundary_ratio_quartile"
            ].astype(str).eq(target_boundary_quartile)
            & candidates[
                "size_quartile"
            ].astype(str).eq(target_size_quartile),
            candidates[
                "boundary_ratio_quartile"
            ].astype(str).eq(target_boundary_quartile),
            candidates[
                "size_quartile"
            ].astype(str).eq(target_size_quartile),
        ],
        [0, 1, 2],
        default=3,
    ).astype(int)

    candidates["deterministic_priority"] = candidates[
        "parcel_uid"
    ].astype(str).map(
        lambda uid: stable_priority(
            RANDOM_SEED,
            f"replacement|{failed_uid}|{uid}",
        )
    )

    candidates = candidates.sort_values(
        [
            "stratum_rank",
            "deterministic_priority",
            "parcel_uid",
        ]
    ).reset_index(drop=True)

    stage4_times = time_columns(center)
    if not stage4_times:
        raise KeyError("No Stage-4 time columns.")

    crop_groups = {
        int(label): group.copy()
        for label, group in center.groupby(
            pd.to_numeric(
                center["crop_label"],
                errors="coerce",
            ),
            sort=False,
        )
        if pd.notna(label)
    }

    evaluated_rows: list[dict[str, Any]] = []
    accepted_rows: list[dict[str, Any]] = []

    evaluated_count = 0

    # Process by stratum and then by chunk, reading each chunk once.
    stop_search = False

    for stratum_rank in (0, 1, 2, 3):
        stratum = candidates[
            candidates["stratum_rank"].eq(stratum_rank)
        ].copy()

        if stratum.empty:
            continue

        chunk_order = (
            stratum.groupby(
                "source_stage3_path",
                as_index=False,
            )
            .agg(
                chunk_priority=(
                    "deterministic_priority",
                    "min",
                )
            )
            .sort_values(
                ["chunk_priority", "source_stage3_path"]
            )
        )

        for chunk_path_text in chunk_order[
            "source_stage3_path"
        ].astype(str):
            chunk_candidates = stratum[
                stratum["source_stage3_path"]
                .astype(str)
                .eq(chunk_path_text)
            ].sort_values(
                ["deterministic_priority", "parcel_uid"]
            )

            chunk_path = Path(chunk_path_text)
            chunk = read_table(chunk_path)
            chunk_times = time_columns(chunk)

            validate_required_columns(
                chunk,
                {
                    "year",
                    "region",
                    "file",
                    "parcel_id",
                    "crop_label",
                    "x",
                    "y",
                    "pixel_type",
                },
                f"Stage-3 chunk {chunk_path.name}",
            )

            for _, candidate in chunk_candidates.iterrows():
                if evaluated_count >= MAX_EVALUATED:
                    stop_search = True
                    break

                parcel_uid = str(candidate["parcel_uid"])
                file_name = str(candidate["file"])
                parcel_id = int(candidate["parcel_id"])
                crop_label = int(candidate["crop_label"])
                time_count = int(candidate["time_count"])

                parcel = chunk[
                    chunk["year"].astype(str).eq(year)
                    & chunk["region"].astype(str).eq(region)
                    & chunk["file"].astype(str).eq(file_name)
                    & pd.to_numeric(
                        chunk["parcel_id"],
                        errors="coerce",
                    ).eq(parcel_id)
                ].copy()

                if parcel.empty:
                    raise KeyError(
                        f"Candidate missing in Stage-3 chunk: "
                        f"{parcel_uid}"
                    )

                pixel_type = (
                    parcel["pixel_type"]
                    .astype(str)
                    .str.strip()
                    .str.lower()
                )
                center_mask = pixel_type.eq(
                    "center"
                ).to_numpy()
                boundary_mask = pixel_type.eq(
                    "boundary"
                ).to_numpy()

                if int(center_mask.sum()) != int(
                    candidate["center_count"]
                ):
                    raise AssertionError(
                        f"{parcel_uid}: center count mismatch"
                    )
                if int(boundary_mask.sum()) != int(
                    candidate["boundary_count"]
                ):
                    raise AssertionError(
                        f"{parcel_uid}: boundary count mismatch"
                    )

                if time_count > len(chunk_times):
                    raise AssertionError(
                        f"{parcel_uid}: time count exceeds chunk"
                    )

                selected_times = chunk_times[:time_count]
                ndvi = parcel[selected_times].to_numpy(
                    dtype=np.float64,
                    copy=True,
                )
                valid_mask = np.isfinite(ndvi)

                finite_values = ndvi[valid_mask]
                if finite_values.size == 0:
                    raise AssertionError(
                        f"{parcel_uid}: no finite NDVI"
                    )
                if finite_values.min() < NDVI_MIN - 1e-7:
                    raise AssertionError(
                        f"{parcel_uid}: clean NDVI below "
                        f"{NDVI_MIN}"
                    )
                if finite_values.max() > NDVI_MAX + 1e-7:
                    raise AssertionError(
                        f"{parcel_uid}: clean NDVI above "
                        f"{NDVI_MAX}"
                    )

                target_curve = nanmedian_axis0(
                    ndvi[center_mask, :]
                )

                target_stage4_rows = center[
                    center["year"].astype(str).eq(year)
                    & center["region"].astype(str).eq(region)
                    & center["file"].astype(str).eq(file_name)
                    & pd.to_numeric(
                        center["parcel_id"],
                        errors="coerce",
                    ).eq(parcel_id)
                ]
                if len(target_stage4_rows) != 1:
                    raise AssertionError(
                        f"{parcel_uid}: Stage-4 target rows="
                        f"{len(target_stage4_rows)}"
                    )

                stage4_curve = target_stage4_rows.iloc[0][
                    selected_times
                ].to_numpy(
                    dtype=np.float64,
                    copy=True,
                )

                curve_match = np.allclose(
                    target_curve,
                    stage4_curve,
                    rtol=CURVE_RTOL,
                    atol=CURVE_ATOL,
                    equal_nan=True,
                )
                if not curve_match:
                    raise AssertionError(
                        f"{parcel_uid}: Stage-3/Stage-4 "
                        f"center curve mismatch"
                    )

                crop_group = crop_groups.get(crop_label)
                if crop_group is None:
                    raise AssertionError(
                        f"{parcel_uid}: missing crop group"
                    )

                ref_group = crop_group[
                    ~(
                        crop_group["file"]
                        .astype(str)
                        .eq(file_name)
                        & pd.to_numeric(
                            crop_group["parcel_id"],
                            errors="coerce",
                        ).eq(parcel_id)
                    )
                ]

                ref_total = int(len(ref_group))
                expected_ref_total = int(
                    candidate["reference_parcel_count"]
                )
                if ref_total != expected_ref_total:
                    raise AssertionError(
                        f"{parcel_uid}: reference count "
                        f"{ref_total} != {expected_ref_total}"
                    )

                ref_values = ref_group[
                    selected_times
                ].to_numpy(
                    dtype=np.float64,
                    copy=True,
                )
                reference_valid_count = np.isfinite(
                    ref_values
                ).sum(axis=0).astype(np.int32)
                reference_median = nanmedian_axis0(
                    ref_values
                )
                reference_mad = nanmedian_axis0(
                    np.abs(
                        ref_values
                        - reference_median[None, :]
                    )
                )
                reference_sigma = (
                    MAD_SCALE * reference_mad
                )

                if (
                    not np.isfinite(
                        reference_median
                    ).all()
                    or not np.isfinite(
                        reference_sigma
                    ).all()
                ):
                    raise AssertionError(
                        f"{parcel_uid}: invalid references"
                    )

                best_any, best_accepted, window_count = (
                    best_middle_window(
                        ndvi=ndvi,
                        valid_mask=valid_mask,
                        center_mask=center_mask,
                        boundary_mask=boundary_mask,
                        target_core_curve=target_curve,
                        reference_median=reference_median,
                        reference_sigma=reference_sigma,
                        reference_valid_count=(
                            reference_valid_count
                        ),
                        time_cols=selected_times,
                    )
                )

                evaluated_count += 1

                base_row: dict[str, Any] = {
                    "failed_parcel_uid": failed_uid,
                    "year": year,
                    "region": region,
                    "experiment_id": unit,
                    "file": file_name,
                    "parcel_id": parcel_id,
                    "crop_label": crop_label,
                    "parcel_uid": parcel_uid,
                    "source_stage3_path": str(
                        chunk_path.resolve()
                    ),
                    "source_stage4_center_path": str(
                        center_path.resolve()
                    ),
                    "source_ba_result_path": str(
                        ba_path.resolve()
                    ),
                    "pixel_count": int(len(parcel)),
                    "center_count": int(
                        center_mask.sum()
                    ),
                    "boundary_count": int(
                        boundary_mask.sum()
                    ),
                    "valid_time_count": int(
                        valid_mask[
                            center_mask,
                            :
                        ].any(axis=0).sum()
                    ),
                    "time_count": time_count,
                    "reference_parcel_count": ref_total,
                    "minimum_reference_valid_count": int(
                        reference_valid_count.min()
                    ),
                    "boundary_ratio": float(
                        candidate["boundary_ratio"]
                    ),
                    "boundary_ratio_quartile": str(
                        candidate[
                            "boundary_ratio_quartile"
                        ]
                    ),
                    "size_quartile": str(
                        candidate["size_quartile"]
                    ),
                    "stratum_rank": int(
                        candidate["stratum_rank"]
                    ),
                    "same_boundary_quartile": bool(
                        str(
                            candidate[
                                "boundary_ratio_quartile"
                            ]
                        )
                        == target_boundary_quartile
                    ),
                    "same_size_quartile": bool(
                        str(
                            candidate["size_quartile"]
                        )
                        == target_size_quartile
                    ),
                    "deterministic_priority": int(
                        candidate[
                            "deterministic_priority"
                        ]
                    ),
                    "desired_event_stage": DESIRED_STAGE,
                    "candidate_middle_window_count": (
                        window_count
                    ),
                    "has_middle_window": (
                        best_any is not None
                    ),
                    "accepted": (
                        best_accepted is not None
                    ),
                }

                for prefix, selected in (
                    ("best_any", best_any),
                    ("best_accepted", best_accepted),
                ):
                    if selected is None:
                        base_row[
                            f"{prefix}_case_clip_ratio"
                        ] = np.nan
                        base_row[
                            f"{prefix}_max_time_clip_ratio"
                        ] = np.nan
                        base_row[
                            f"{prefix}_window_tier"
                        ] = ""
                        base_row[
                            f"{prefix}_window_tier_index"
                        ] = -1
                        base_row[
                            f"{prefix}_event_start_index"
                        ] = -1
                        base_row[
                            f"{prefix}_event_end_index"
                        ] = -1
                        base_row[
                            f"{prefix}_event_start_time_column"
                        ] = ""
                        base_row[
                            f"{prefix}_event_end_time_column"
                        ] = ""
                        base_row[
                            f"{prefix}_window_actual_max_abs_z"
                        ] = np.nan
                        base_row[
                            f"{prefix}_intended_observation_count"
                        ] = 0
                        base_row[
                            f"{prefix}_floor_clipped_observation_count"
                        ] = 0
                    else:
                        for key, value in selected.items():
                            base_row[f"{prefix}_{key}"] = value

                evaluated_rows.append(base_row)

                if best_accepted is not None:
                    accepted_row = base_row.copy()
                    accepted_rows.append(accepted_row)

                print(
                    f"[{evaluated_count:04d}] "
                    f"rank={int(candidate['stratum_rank'])} "
                    f"accepted={best_accepted is not None!s:5s} "
                    f"parcel={parcel_uid} "
                    f"best_clip="
                    f"{base_row['best_any_case_clip_ratio']:.4f}"
                    if np.isfinite(
                        base_row[
                            "best_any_case_clip_ratio"
                        ]
                    )
                    else (
                        f"[{evaluated_count:04d}] "
                        f"rank={int(candidate['stratum_rank'])} "
                        f"accepted=False parcel={parcel_uid} "
                        f"best_clip=NA"
                    )
                )

                if len(accepted_rows) >= TARGET_ACCEPTED:
                    stop_search = True
                    break

            if stop_search:
                break

        if stop_search:
            break

    evaluated = pd.DataFrame(evaluated_rows)
    accepted = pd.DataFrame(accepted_rows)

    if evaluated.empty:
        raise RuntimeError("No replacement candidates evaluated.")
    if accepted.empty:
        raise RuntimeError(
            "No clip-safe replacement found. Increase "
            "MAX_EVALUATED or broaden the search."
        )

    accepted = accepted.sort_values(
        [
            "stratum_rank",
            "best_accepted_case_clip_ratio",
            "best_accepted_max_time_clip_ratio",
            "best_accepted_window_tier_index",
            "deterministic_priority",
            "parcel_uid",
        ],
        ascending=[True, True, True, True, True, True],
    ).reset_index(drop=True)

    accepted["replacement_rank"] = (
        np.arange(len(accepted)) + 1
    )

    selected = accepted.iloc[[0]].copy()
    selected["new_pilot_case_type"] = (
        "core_level_shift"
    )
    selected["new_injection_seed"] = RANDOM_SEED
    selected["new_severity_sigma"] = (
        SEVERITY_SIGMA
    )
    selected["new_duration_valid_times"] = (
        DURATION
    )
    selected["new_spatial_coverage"] = 1.0
    selected["new_case_version"] = (
        "pilot_clip_safe_v2"
    )
    selected["new_case_uid"] = (
        selected["parcel_uid"].astype(str)
        + "|seed"
        + str(RANDOM_SEED)
        + "|core_level_shift|pilot_clip_safe_v2"
    )

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    evaluated = evaluated.sort_values(
        [
            "stratum_rank",
            "accepted",
            "best_any_case_clip_ratio",
            "deterministic_priority",
        ],
        ascending=[True, False, True, True],
    ).reset_index(drop=True)

    save_dataframe_npy(evaluated, EVALUATED_NPY)
    evaluated.to_csv(
        EVALUATED_CSV,
        index=False,
        encoding="utf-8-sig",
    )

    save_dataframe_npy(accepted, ACCEPTED_NPY)
    accepted.to_csv(
        ACCEPTED_CSV,
        index=False,
        encoding="utf-8-sig",
    )

    save_dataframe_npy(selected, SELECTED_NPY)
    selected.to_csv(
        SELECTED_CSV,
        index=False,
        encoding="utf-8-sig",
    )

    chosen = selected.iloc[0]

    audit = {
        "status": "passed",
        "created_at": datetime.now().isoformat(
            timespec="seconds"
        ),
        "project_root": str(PROJECT_ROOT),
        "failed_parcel_uid": failed_uid,
        "unit": unit,
        "failed_boundary_ratio_quartile": (
            target_boundary_quartile
        ),
        "failed_size_quartile": (
            target_size_quartile
        ),
        "eligible_pool_rows": int(len(eligible)),
        "nonpilot_candidate_rows": int(
            len(candidates)
        ),
        "evaluated_rows": int(len(evaluated)),
        "accepted_rows": int(len(accepted)),
        "criterion": {
            "max_case_clip_ratio": (
                PRIMARY_MAX_CASE_CLIP_RATIO
            ),
            "max_time_clip_ratio": (
                PRIMARY_MAX_TIME_CLIP_RATIO
            ),
            "desired_stage": DESIRED_STAGE,
            "severity_sigma": SEVERITY_SIGMA,
            "duration": DURATION,
        },
        "selected_replacement": {
            "parcel_uid": str(chosen["parcel_uid"]),
            "file": str(chosen["file"]),
            "parcel_id": int(chosen["parcel_id"]),
            "crop_label": int(chosen["crop_label"]),
            "stratum_rank": int(
                chosen["stratum_rank"]
            ),
            "same_boundary_quartile": bool(
                chosen["same_boundary_quartile"]
            ),
            "same_size_quartile": bool(
                chosen["same_size_quartile"]
            ),
            "case_clip_ratio": float(
                chosen[
                    "best_accepted_case_clip_ratio"
                ]
            ),
            "max_time_clip_ratio": float(
                chosen[
                    "best_accepted_max_time_clip_ratio"
                ]
            ),
            "window_tier": str(
                chosen[
                    "best_accepted_window_tier"
                ]
            ),
            "event_start_index": int(
                chosen[
                    "best_accepted_event_start_index"
                ]
            ),
            "event_end_index": int(
                chosen[
                    "best_accepted_event_end_index"
                ]
            ),
            "new_case_uid": str(
                chosen["new_case_uid"]
            ),
        },
    }

    AUDIT_JSON.write_text(
        json.dumps(
            audit,
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    print("\n" + "=" * 120)
    print("CLIP-SAFE REPLACEMENT SEARCH PASSED")
    print("=" * 120)
    print(f"Failed parcel        : {failed_uid}")
    print(f"Evaluated candidates : {len(evaluated):,}")
    print(f"Accepted candidates  : {len(accepted):,}")
    print(
        f"Selected replacement : "
        f"{chosen['parcel_uid']}"
    )
    print(
        f"Selected stratum     : "
        f"{int(chosen['stratum_rank'])}"
    )
    print(
        f"Same boundary Q      : "
        f"{bool(chosen['same_boundary_quartile'])}"
    )
    print(
        f"Same size Q          : "
        f"{bool(chosen['same_size_quartile'])}"
    )
    print(
        f"Case clip ratio      : "
        f"{float(chosen['best_accepted_case_clip_ratio']):.6f}"
    )
    print(
        f"Max time clip ratio  : "
        f"{float(chosen['best_accepted_max_time_clip_ratio']):.6f}"
    )
    print(
        f"Selected window      : "
        f"{chosen['best_accepted_event_start_time_column']}"
        f"..{chosen['best_accepted_event_end_time_column']}"
    )
    print(f"Selected NPY         : {SELECTED_NPY}")
    print(f"Audit JSON           : {AUDIT_JSON}")


if __name__ == "__main__":
    main()
