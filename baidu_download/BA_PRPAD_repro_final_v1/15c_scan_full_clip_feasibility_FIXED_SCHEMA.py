# -*- coding: utf-8 -*-
"""Stage 15c: read-only clip-safe feasibility scan for the full shortlist.

Input
-----
output_npy_v1/12_semisynthetic_benchmark_v1/
    full_candidate_feasibility_shortlist.npy
    full_candidate_pool_audit.json
    full_candidate_marginal_allocation_audit.npy

Design
------
- 1,152 independent holdout candidates.
- Scan both possible injection targets:
      center   -> future core_level_shift
      boundary -> future boundary_only
- Scan all three event stages:
      early, middle, late
- Fixed injection settings:
      severity_sigma = 2.5
      duration = 3 valid consecutive times
      spatial_coverage = 1.0
- Preserve the audited production-range window eligibility:
      strict      : |z| <= 1.0, valid ratio >= 0.80
      relaxed_1p5 : |z| <= 1.5, valid ratio >= 0.80
      relaxed_2p0 : |z| <= 2.0, valid ratio >= 0.70
- Clip-safe acceptance:
      case-level floor clipping <= 5%
      maximum single-event-time floor clipping <= 10%

This stage is read-only:
- no case type is assigned;
- no clean/injected NPZ is generated;
- no anomaly detector is run.

Schema compatibility
--------------------
The marginal-balance Stage-15b output may omit the redundant ``experiment_id``
column. This runner reconstructs it deterministically as ``year_region`` and
validates the six expected units before scanning.

For every parcel x target region x stage, the script records:
- total candidate windows;
- total primary clip-safe windows;
- best unconstrained window;
- best primary clip-safe window.

The script supports unit checkpoints. A completed unit is reused on rerun.

Outputs
-------
output_npy_v1/12_semisynthetic_benchmark_v1/clip_feasibility_full_v1/
    full_clip_feasibility_by_target_stage.npy/.csv
    full_clip_feasibility_by_parcel.npy/.csv
    full_clip_feasibility_capacity_summary.npy/.csv
    full_clip_feasibility_unit_summary.npy/.csv
    full_clip_feasibility_audit.json
    unit_runs/<year_region>/*

Run from project root:
    python .\15c_scan_full_clip_feasibility.py
"""

from __future__ import annotations

import gc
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


# =============================================================================
# Frozen scan settings
# =============================================================================
UNITS = (
    ("2019", "TCG"),
    ("2019", "TCF"),
    ("2019", "TDG"),
    ("2020", "TCG"),
    ("2020", "TDG"),
    ("2020", "TCF"),
)

TARGET_REGIONS = (
    "center",
    "boundary",
)

STAGES = (
    "early",
    "middle",
    "late",
)

WINDOW_TIERS = (
    ("strict", 1, 1.0, 0.80),
    ("relaxed_1p5", 2, 1.5, 0.80),
    ("relaxed_2p0", 3, 2.0, 0.70),
)

SEVERITY_SIGMA = 2.5
DURATION = 3
SPATIAL_COVERAGE = 1.0

MAD_SCALE = 1.4826
MIN_REFERENCE_VALID_COUNT = 10

PRIMARY_MAX_CASE_CLIP_RATIO = 0.05
PRIMARY_MAX_TIME_CLIP_RATIO = 0.10

CURVE_ATOL = 1e-6
CURVE_RTOL = 1e-5

EXPECTED_SHORTLIST_ROWS = 1152
EXPECTED_CASES_PER_UNIT = 192
EXPECTED_TARGET_STAGE_ROWS_PER_PARCEL = (
    len(TARGET_REGIONS)
    * len(STAGES)
)
EXPECTED_TARGET_STAGE_ROWS = (
    EXPECTED_SHORTLIST_ROWS
    * EXPECTED_TARGET_STAGE_ROWS_PER_PARCEL
)

FORCE_FINAL = False
FORCE_UNITS: set[str] = set()


# =============================================================================
# Paths
# =============================================================================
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
        "Could not locate project root. Store this script in the project "
        "root or its semisynthetic subdirectory."
    )


PROJECT_ROOT = resolve_project_root()
OUTPUT_ROOT = PROJECT_ROOT / "output_npy_v1"

BENCHMARK_DIR = (
    OUTPUT_ROOT
    / "12_semisynthetic_benchmark_v1"
)

SHORTLIST_PATH = (
    BENCHMARK_DIR
    / "full_candidate_feasibility_shortlist.npy"
)
POOL_AUDIT_PATH = (
    BENCHMARK_DIR
    / "full_candidate_pool_audit.json"
)
ALLOCATION_PATH = (
    BENCHMARK_DIR
    / "full_candidate_marginal_allocation_audit.npy"
)

OUT_DIR = (
    BENCHMARK_DIR
    / "clip_feasibility_full_v1"
)
UNIT_ROOT = OUT_DIR / "unit_runs"

TARGET_STAGE_NPY = (
    OUT_DIR
    / "full_clip_feasibility_by_target_stage.npy"
)
TARGET_STAGE_CSV = (
    OUT_DIR
    / "full_clip_feasibility_by_target_stage.csv"
)

PARCEL_NPY = (
    OUT_DIR
    / "full_clip_feasibility_by_parcel.npy"
)
PARCEL_CSV = (
    OUT_DIR
    / "full_clip_feasibility_by_parcel.csv"
)

CAPACITY_NPY = (
    OUT_DIR
    / "full_clip_feasibility_capacity_summary.npy"
)
CAPACITY_CSV = (
    OUT_DIR
    / "full_clip_feasibility_capacity_summary.csv"
)

UNIT_SUMMARY_NPY = (
    OUT_DIR
    / "full_clip_feasibility_unit_summary.npy"
)
UNIT_SUMMARY_CSV = (
    OUT_DIR
    / "full_clip_feasibility_unit_summary.csv"
)

AUDIT_JSON = (
    OUT_DIR
    / "full_clip_feasibility_audit.json"
)


# =============================================================================
# Generic helpers
# =============================================================================
def require_path(path: Path) -> None:
    if not path.exists():
        raise FileNotFoundError(path)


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


def time_columns(
    frame: pd.DataFrame,
) -> list[str]:
    columns = [
        str(column)
        for column in frame.columns
        if str(column).startswith("t")
        and str(column)[1:].isdigit()
    ]

    return sorted(
        columns,
        key=lambda value: int(
            value[1:]
        ),
    )


def nanmedian_axis0(
    values: np.ndarray,
) -> np.ndarray:
    with warnings.catch_warnings():
        warnings.simplefilter(
            "ignore",
            RuntimeWarning,
        )

        return np.nanmedian(
            values,
            axis=0,
        )


def stage_of_window(
    start: int,
    duration: int,
    time_count: int,
) -> str:
    midpoint = (
        start
        + (duration - 1) / 2.0
    )

    relative = (
        midpoint + 0.5
    ) / float(time_count)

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
    stop = (
        len(eligible)
        - duration
        + 1
    )

    for start in range(
        max(0, stop)
    ):
        if bool(
            np.all(
                eligible[
                    start:
                    start + duration
                ]
            )
        ):
            starts.append(start)

    return starts


def best_window(
    rows: list[dict[str, Any]],
    *,
    primary_only: bool,
) -> dict[str, Any] | None:
    if not rows:
        return None

    frame = pd.DataFrame(rows)

    if primary_only:
        frame = frame[
            frame[
                "meets_primary_both"
            ].astype(bool)
        ]

    if frame.empty:
        return None

    ordered = frame.sort_values(
        [
            "case_clip_ratio",
            "max_time_clip_ratio",
            "window_tier_index",
            "event_start_index",
        ],
        ascending=[
            True,
            True,
            True,
            True,
        ],
    )

    return ordered.iloc[
        0
    ].to_dict()


def value_or_default(
    selected: dict[str, Any] | None,
    key: str,
    default: Any,
) -> Any:
    if selected is None:
        return default

    return selected.get(
        key,
        default,
    )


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

    per_time_intended: list[int] = []
    per_time_clipped: list[int] = []
    per_time_ratios: list[float] = []

    for time_index in event_indices:
        intended = (
            target_mask
            & valid_mask[
                :,
                time_index,
            ]
        )

        intended_count = int(
            intended.sum()
        )

        if intended_count <= 0:
            raise AssertionError(
                "No valid intended pixels at "
                f"time index {time_index}."
            )

        shift = (
            SEVERITY_SIGMA
            * reference_sigma[
                time_index
            ]
        )

        before = ndvi[
            intended,
            time_index,
        ]

        clipped_count = int(
            np.sum(
                (
                    before - shift
                )
                < NDVI_MIN
            )
        )

        total_intended += intended_count
        total_clipped += clipped_count

        per_time_intended.append(
            intended_count
        )
        per_time_clipped.append(
            clipped_count
        )
        per_time_ratios.append(
            clipped_count
            / intended_count
        )

    return {
        "intended_observation_count": int(
            total_intended
        ),
        "floor_clipped_observation_count": int(
            total_clipped
        ),
        "case_clip_ratio": (
            total_clipped
            / total_intended
            if total_intended
            else np.nan
        ),
        "max_time_clip_ratio": float(
            max(per_time_ratios)
        ),
        "mean_time_clip_ratio": float(
            np.mean(per_time_ratios)
        ),
        "per_time_intended_counts": (
            "|".join(
                str(value)
                for value in per_time_intended
            )
        ),
        "per_time_clipped_counts": (
            "|".join(
                str(value)
                for value in per_time_clipped
            )
        ),
        "per_time_clip_ratios": (
            "|".join(
                f"{value:.10f}"
                for value in per_time_ratios
            )
        ),
    }


def unit_paths(
    unit_name: str,
) -> dict[str, Path]:
    unit_dir = (
        UNIT_ROOT
        / unit_name
    )

    return {
        "dir": unit_dir,
        "target_stage": (
            unit_dir
            / "clip_feasibility_by_target_stage.npy"
        ),
        "parcel": (
            unit_dir
            / "clip_feasibility_by_parcel.npy"
        ),
        "summary": (
            unit_dir
            / "clip_feasibility_unit_summary.npy"
        ),
        "manifest": (
            unit_dir
            / "clip_feasibility_unit_manifest.json"
        ),
    }


def checkpoint_is_valid(
    *,
    unit_name: str,
    shortlist_hash: str,
) -> bool:
    paths = unit_paths(
        unit_name
    )

    for key in (
        "target_stage",
        "parcel",
        "summary",
        "manifest",
    ):
        if not paths[key].exists():
            return False

    try:
        manifest = load_json(
            paths["manifest"]
        )

        if manifest.get(
            "status"
        ) != "passed":
            return False

        if manifest.get(
            "unit"
        ) != unit_name:
            return False

        if manifest.get(
            "shortlist_sha256"
        ) != shortlist_hash:
            return False

        target_stage = read_table(
            paths["target_stage"]
        )

        parcel = read_table(
            paths["parcel"]
        )

        if len(parcel) != (
            EXPECTED_CASES_PER_UNIT
        ):
            return False

        if len(target_stage) != (
            EXPECTED_CASES_PER_UNIT
            * EXPECTED_TARGET_STAGE_ROWS_PER_PARCEL
        ):
            return False

        if sha256_file(
            paths["target_stage"]
        ) != manifest[
            "output_hashes"
        ]["target_stage"]:
            return False

        if sha256_file(
            paths["parcel"]
        ) != manifest[
            "output_hashes"
        ]["parcel"]:
            return False

        return True

    except Exception:
        return False


# =============================================================================
# Per-candidate scan
# =============================================================================
def scan_target_region(
    *,
    ndvi: np.ndarray,
    valid_mask: np.ndarray,
    center_mask: np.ndarray,
    target_mask: np.ndarray,
    target_core_curve: np.ndarray,
    reference_median: np.ndarray,
    reference_sigma: np.ndarray,
    reference_valid_count: np.ndarray,
    selected_times: list[str],
    target_region: str,
) -> tuple[
    list[dict[str, Any]],
    dict[str, Any],
]:
    center_valid_ratio = (
        valid_mask[
            center_mask,
            :,
        ].mean(axis=0)
    )

    target_valid_ratio = (
        valid_mask[
            target_mask,
            :,
        ].mean(axis=0)
    )

    finite_reference = (
        np.isfinite(
            target_core_curve
        )
        & np.isfinite(
            reference_median
        )
        & np.isfinite(
            reference_sigma
        )
        & (
            reference_sigma > 0
        )
        & (
            reference_valid_count
            >= MIN_REFERENCE_VALID_COUNT
        )
    )

    z_score = np.full(
        target_core_curve.shape,
        np.nan,
        dtype=np.float64,
    )

    z_score[
        finite_reference
    ] = (
        np.abs(
            target_core_curve[
                finite_reference
            ]
            - reference_median[
                finite_reference
            ]
        )
        / reference_sigma[
            finite_reference
        ]
    )

    windows_by_stage: dict[
        str,
        list[dict[str, Any]],
    ] = {
        stage: []
        for stage in STAGES
    }

    all_windows: list[
        dict[str, Any]
    ] = []

    for (
        tier_name,
        tier_index,
        max_abs_z,
        min_valid_ratio,
    ) in WINDOW_TIERS:
        eligible = (
            finite_reference
            & (
                z_score
                <= max_abs_z
            )
            & (
                center_valid_ratio
                >= min_valid_ratio
            )
            & (
                target_valid_ratio
                >= min_valid_ratio
            )
        )

        for start in candidate_starts(
            eligible,
            DURATION,
        ):
            indices = np.arange(
                start,
                start + DURATION,
                dtype=np.int32,
            )

            actual_stage = stage_of_window(
                start,
                DURATION,
                len(eligible),
            )

            clipping = evaluate_clip(
                ndvi=ndvi,
                valid_mask=valid_mask,
                target_mask=target_mask,
                reference_sigma=reference_sigma,
                event_indices=indices,
            )

            record = {
                "target_region": target_region,
                "actual_event_stage": (
                    actual_stage
                ),
                "window_tier": (
                    tier_name
                ),
                "window_tier_index": int(
                    tier_index
                ),
                "window_max_abs_z_limit": float(
                    max_abs_z
                ),
                "window_min_valid_ratio": float(
                    min_valid_ratio
                ),
                "window_actual_max_abs_z": float(
                    np.max(
                        z_score[
                            indices
                        ]
                    )
                ),
                "event_start_index": int(
                    start
                ),
                "event_end_index": int(
                    start
                    + DURATION
                    - 1
                ),
                "event_start_time_column": str(
                    selected_times[
                        start
                    ]
                ),
                "event_end_time_column": str(
                    selected_times[
                        start
                        + DURATION
                        - 1
                    ]
                ),
                **clipping,
                "meets_primary_case_clip": bool(
                    clipping[
                        "case_clip_ratio"
                    ]
                    <= PRIMARY_MAX_CASE_CLIP_RATIO
                ),
                "meets_primary_time_clip": bool(
                    clipping[
                        "max_time_clip_ratio"
                    ]
                    <= PRIMARY_MAX_TIME_CLIP_RATIO
                ),
                "meets_primary_both": bool(
                    clipping[
                        "case_clip_ratio"
                    ]
                    <= PRIMARY_MAX_CASE_CLIP_RATIO
                    and clipping[
                        "max_time_clip_ratio"
                    ]
                    <= PRIMARY_MAX_TIME_CLIP_RATIO
                ),
            }

            windows_by_stage[
                actual_stage
            ].append(record)

            all_windows.append(record)

    stage_rows: list[
        dict[str, Any]
    ] = []

    for stage in STAGES:
        stage_windows = (
            windows_by_stage[
                stage
            ]
        )

        best_any = best_window(
            stage_windows,
            primary_only=False,
        )

        best_primary = best_window(
            stage_windows,
            primary_only=True,
        )

        primary_count = int(
            sum(
                bool(
                    row[
                        "meets_primary_both"
                    ]
                )
                for row in stage_windows
            )
        )

        row = {
            "target_region": target_region,
            "event_stage": stage,
            "candidate_window_count": int(
                len(stage_windows)
            ),
            "primary_window_count": (
                primary_count
            ),
            "has_candidate_window": bool(
                len(stage_windows)
                > 0
            ),
            "has_primary_clip_safe_window": bool(
                best_primary
                is not None
            ),
        }

        for prefix, selected in (
            ("best_any", best_any),
            (
                "best_primary",
                best_primary,
            ),
        ):
            row[
                f"{prefix}_case_clip_ratio"
            ] = value_or_default(
                selected,
                "case_clip_ratio",
                np.nan,
            )

            row[
                f"{prefix}_max_time_clip_ratio"
            ] = value_or_default(
                selected,
                "max_time_clip_ratio",
                np.nan,
            )

            row[
                f"{prefix}_mean_time_clip_ratio"
            ] = value_or_default(
                selected,
                "mean_time_clip_ratio",
                np.nan,
            )

            row[
                f"{prefix}_window_tier"
            ] = value_or_default(
                selected,
                "window_tier",
                "",
            )

            row[
                f"{prefix}_window_tier_index"
            ] = value_or_default(
                selected,
                "window_tier_index",
                -1,
            )

            row[
                f"{prefix}_window_actual_max_abs_z"
            ] = value_or_default(
                selected,
                "window_actual_max_abs_z",
                np.nan,
            )

            row[
                f"{prefix}_event_start_index"
            ] = value_or_default(
                selected,
                "event_start_index",
                -1,
            )

            row[
                f"{prefix}_event_end_index"
            ] = value_or_default(
                selected,
                "event_end_index",
                -1,
            )

            row[
                f"{prefix}_event_start_time_column"
            ] = value_or_default(
                selected,
                "event_start_time_column",
                "",
            )

            row[
                f"{prefix}_event_end_time_column"
            ] = value_or_default(
                selected,
                "event_end_time_column",
                "",
            )

            row[
                f"{prefix}_intended_observation_count"
            ] = value_or_default(
                selected,
                "intended_observation_count",
                0,
            )

            row[
                f"{prefix}_floor_clipped_observation_count"
            ] = value_or_default(
                selected,
                "floor_clipped_observation_count",
                0,
            )

            row[
                f"{prefix}_per_time_intended_counts"
            ] = value_or_default(
                selected,
                "per_time_intended_counts",
                "",
            )

            row[
                f"{prefix}_per_time_clipped_counts"
            ] = value_or_default(
                selected,
                "per_time_clipped_counts",
                "",
            )

            row[
                f"{prefix}_per_time_clip_ratios"
            ] = value_or_default(
                selected,
                "per_time_clip_ratios",
                "",
            )

        stage_rows.append(row)

    region_summary = {
        "target_region": target_region,
        "all_candidate_window_count": int(
            len(all_windows)
        ),
        "all_primary_window_count": int(
            sum(
                bool(
                    row[
                        "meets_primary_both"
                    ]
                )
                for row in all_windows
            )
        ),
        "clip_safe_stage_count": int(
            sum(
                row[
                    "has_primary_clip_safe_window"
                ]
                for row in stage_rows
            )
        ),
        "clip_safe_all_three_stages": bool(
            all(
                row[
                    "has_primary_clip_safe_window"
                ]
                for row in stage_rows
            )
        ),
        "minimum_best_primary_case_clip_ratio": (
            float(
                np.nanmin(
                    [
                        row[
                            "best_primary_case_clip_ratio"
                        ]
                        for row in stage_rows
                    ]
                )
            )
            if any(
                row[
                    "has_primary_clip_safe_window"
                ]
                for row in stage_rows
            )
            else np.nan
        ),
        "maximum_best_primary_time_clip_ratio": (
            float(
                np.nanmax(
                    [
                        row[
                            "best_primary_max_time_clip_ratio"
                        ]
                        for row in stage_rows
                    ]
                )
            )
            if any(
                row[
                    "has_primary_clip_safe_window"
                ]
                for row in stage_rows
            )
            else np.nan
        ),
    }

    return (
        stage_rows,
        region_summary,
    )


# =============================================================================
# Per-unit execution
# =============================================================================
def run_unit(
    *,
    year: str,
    region: str,
    unit_shortlist: pd.DataFrame,
    shortlist_hash: str,
) -> tuple[
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame,
    dict[str, Any],
]:
    unit_name = (
        f"{year}_{region}"
    )

    paths = unit_paths(
        unit_name
    )

    paths["dir"].mkdir(
        parents=True,
        exist_ok=True,
    )

    center_path = (
        OUTPUT_ROOT
        / unit_name
        / "04_parcel_timeseries"
        / "parcel_center_timeseries_median.npy"
    )

    require_path(
        center_path
    )

    center = read_table(
        center_path
    )

    require_columns(
        center,
        {
            "year",
            "region",
            "file",
            "parcel_id",
            "crop_label",
        },
        f"{unit_name} Stage-4 center",
    )

    if "boundary_mode" in center.columns:
        modes = set(
            center[
                "boundary_mode"
            ]
            .astype(str)
            .str.lower()
            .unique()
        )

        if modes != {"original"}:
            raise AssertionError(
                f"{unit_name}: boundary modes="
                f"{sorted(modes)}"
            )

    if "timeseries_type" in center.columns:
        values = set(
            center[
                "timeseries_type"
            ]
            .astype(str)
            .str.lower()
            .unique()
        )

        if values != {"center"}:
            raise AssertionError(
                f"{unit_name}: timeseries types="
                f"{sorted(values)}"
            )

    if "aggregation" in center.columns:
        values = set(
            center[
                "aggregation"
            ]
            .astype(str)
            .str.lower()
            .unique()
        )

        if values != {"median"}:
            raise AssertionError(
                f"{unit_name}: aggregations="
                f"{sorted(values)}"
            )

    stage4_times = time_columns(
        center
    )

    if not stage4_times:
        raise KeyError(
            f"{unit_name}: no Stage-4 t1...tN columns."
        )

    duplicate_count = int(
        center.duplicated(
            [
                "year",
                "region",
                "file",
                "parcel_id",
            ],
            keep=False,
        ).sum()
    )

    if duplicate_count:
        raise AssertionError(
            f"{unit_name}: duplicate Stage-4 keys="
            f"{duplicate_count}"
        )

    crop_numeric = pd.to_numeric(
        center[
            "crop_label"
        ],
        errors="coerce",
    )

    crop_groups = {
        int(label): group.copy()
        for label, group in center.groupby(
            crop_numeric,
            sort=False,
        )
        if pd.notna(label)
    }

    target_stage_rows: list[
        dict[str, Any]
    ] = []

    parcel_rows: list[
        dict[str, Any]
    ] = []

    chunk_groups = (
        unit_shortlist.groupby(
            "source_stage3_path",
            sort=True,
        )
    )

    processed = 0

    for (
        chunk_number,
        (
            chunk_path_text,
            chunk_candidates,
        ),
    ) in enumerate(
        chunk_groups,
        start=1,
    ):
        chunk_path = Path(
            str(chunk_path_text)
        )

        require_path(
            chunk_path
        )

        chunk = read_table(
            chunk_path
        )

        require_columns(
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
            f"{unit_name} Stage-3 {chunk_path.name}",
        )

        chunk_times = time_columns(
            chunk
        )

        if not chunk_times:
            raise KeyError(
                f"{chunk_path.name}: no time columns."
            )

        for _, candidate in (
            chunk_candidates.sort_values(
                [
                    "deterministic_priority",
                    "parcel_uid",
                ]
            ).iterrows()
        ):
            parcel_uid = str(
                candidate[
                    "parcel_uid"
                ]
            )

            file_name = str(
                candidate["file"]
            )

            parcel_id = int(
                candidate[
                    "parcel_id"
                ]
            )

            crop_label = int(
                candidate[
                    "crop_label"
                ]
            )

            candidate_time_count = int(
                candidate[
                    "time_count"
                ]
            )

            parcel = chunk[
                chunk[
                    "year"
                ].astype(str).eq(year)
                & chunk[
                    "region"
                ].astype(str).eq(
                    region
                )
                & chunk[
                    "file"
                ].astype(str).eq(
                    file_name
                )
                & pd.to_numeric(
                    chunk[
                        "parcel_id"
                    ],
                    errors="coerce",
                ).eq(
                    parcel_id
                )
            ].copy()

            if parcel.empty:
                raise KeyError(
                    f"{parcel_uid}: missing from "
                    f"{chunk_path.name}"
                )

            if candidate_time_count > len(
                chunk_times
            ):
                raise AssertionError(
                    f"{parcel_uid}: time_count="
                    f"{candidate_time_count} exceeds "
                    f"chunk columns={len(chunk_times)}."
                )

            selected_times = chunk_times[
                :candidate_time_count
            ]

            expected_prefix = stage4_times[
                :candidate_time_count
            ]

            if selected_times != (
                expected_prefix
            ):
                raise AssertionError(
                    f"{parcel_uid}: Stage-3 time columns "
                    "are not the Stage-4 prefix."
                )

            crop_values = (
                pd.to_numeric(
                    parcel[
                        "crop_label"
                    ],
                    errors="coerce",
                )
                .dropna()
                .astype(int)
                .unique()
            )

            if (
                len(crop_values) != 1
                or int(
                    crop_values[0]
                ) != crop_label
            ):
                raise AssertionError(
                    f"{parcel_uid}: crop-label mismatch "
                    f"{crop_values} vs {crop_label}."
                )

            pixel_type = (
                parcel[
                    "pixel_type"
                ]
                .astype(str)
                .str.strip()
                .str.lower()
            )

            center_mask = (
                pixel_type.eq(
                    "center"
                ).to_numpy()
            )

            boundary_mask = (
                pixel_type.eq(
                    "boundary"
                ).to_numpy()
            )

            if np.any(
                center_mask
                & boundary_mask
            ):
                raise AssertionError(
                    f"{parcel_uid}: center/boundary overlap."
                )

            if not np.all(
                center_mask
                | boundary_mask
            ):
                raise AssertionError(
                    f"{parcel_uid}: unknown pixel types."
                )

            if len(parcel) != int(
                candidate[
                    "pixel_count"
                ]
            ):
                raise AssertionError(
                    f"{parcel_uid}: pixel count mismatch."
                )

            if int(
                center_mask.sum()
            ) != int(
                candidate[
                    "center_count"
                ]
            ):
                raise AssertionError(
                    f"{parcel_uid}: center count mismatch."
                )

            if int(
                boundary_mask.sum()
            ) != int(
                candidate[
                    "boundary_count"
                ]
            ):
                raise AssertionError(
                    f"{parcel_uid}: boundary count mismatch."
                )

            ndvi = parcel[
                selected_times
            ].to_numpy(
                dtype=np.float64,
                copy=True,
            )

            valid_mask = np.isfinite(
                ndvi
            )

            finite_values = ndvi[
                valid_mask
            ]

            if finite_values.size == 0:
                raise AssertionError(
                    f"{parcel_uid}: no finite NDVI."
                )

            if finite_values.min() < (
                NDVI_MIN
                - 1e-7
            ):
                raise AssertionError(
                    f"{parcel_uid}: clean NDVI below "
                    f"{NDVI_MIN}."
                )

            if finite_values.max() > (
                NDVI_MAX
                + 1e-7
            ):
                raise AssertionError(
                    f"{parcel_uid}: clean NDVI above "
                    f"{NDVI_MAX}."
                )

            target_core_curve = (
                nanmedian_axis0(
                    ndvi[
                        center_mask,
                        :,
                    ]
                )
            )

            target_stage4 = center[
                center[
                    "year"
                ].astype(str).eq(year)
                & center[
                    "region"
                ].astype(str).eq(
                    region
                )
                & center[
                    "file"
                ].astype(str).eq(
                    file_name
                )
                & pd.to_numeric(
                    center[
                        "parcel_id"
                    ],
                    errors="coerce",
                ).eq(
                    parcel_id
                )
            ]

            if len(
                target_stage4
            ) != 1:
                raise AssertionError(
                    f"{parcel_uid}: Stage-4 target rows="
                    f"{len(target_stage4)}."
                )

            stage4_curve = (
                target_stage4
                .iloc[0][
                    selected_times
                ]
                .to_numpy(
                    dtype=np.float64,
                    copy=True,
                )
            )

            if not np.allclose(
                target_core_curve,
                stage4_curve,
                rtol=CURVE_RTOL,
                atol=CURVE_ATOL,
                equal_nan=True,
            ):
                difference = np.abs(
                    target_core_curve
                    - stage4_curve
                )

                finite_difference = (
                    difference[
                        np.isfinite(
                            difference
                        )
                    ]
                )

                maximum_difference = (
                    float(
                        finite_difference.max()
                    )
                    if finite_difference.size
                    else np.nan
                )

                raise AssertionError(
                    f"{parcel_uid}: Stage-3/Stage-4 "
                    "center curve mismatch; "
                    f"max_diff={maximum_difference}."
                )

            crop_group = crop_groups.get(
                crop_label
            )

            if crop_group is None:
                raise AssertionError(
                    f"{parcel_uid}: missing crop group."
                )

            reference_group = crop_group[
                ~(
                    crop_group[
                        "file"
                    ].astype(str).eq(
                        file_name
                    )
                    & pd.to_numeric(
                        crop_group[
                            "parcel_id"
                        ],
                        errors="coerce",
                    ).eq(
                        parcel_id
                    )
                )
            ]

            reference_total = int(
                len(reference_group)
            )

            expected_reference_total = int(
                candidate[
                    "reference_parcel_count"
                ]
            )

            if reference_total != (
                expected_reference_total
            ):
                raise AssertionError(
                    f"{parcel_uid}: reference count "
                    f"{reference_total} != "
                    f"{expected_reference_total}."
                )

            reference_values = (
                reference_group[
                    selected_times
                ]
                .to_numpy(
                    dtype=np.float64,
                    copy=True,
                )
            )

            reference_valid_count = (
                np.isfinite(
                    reference_values
                )
                .sum(axis=0)
                .astype(np.int32)
            )

            reference_median = (
                nanmedian_axis0(
                    reference_values
                )
            )

            reference_mad = (
                nanmedian_axis0(
                    np.abs(
                        reference_values
                        - reference_median[
                            None,
                            :,
                        ]
                    )
                )
            )

            reference_sigma = (
                MAD_SCALE
                * reference_mad
            )

            target_stage_rows_local: list[
                dict[str, Any]
            ] = []

            region_summaries: dict[
                str,
                dict[str, Any],
            ] = {}

            for target_region in (
                TARGET_REGIONS
            ):
                target_mask = (
                    center_mask
                    if target_region
                    == "center"
                    else boundary_mask
                )

                (
                    stage_rows,
                    region_summary,
                ) = scan_target_region(
                    ndvi=ndvi,
                    valid_mask=valid_mask,
                    center_mask=center_mask,
                    target_mask=target_mask,
                    target_core_curve=(
                        target_core_curve
                    ),
                    reference_median=(
                        reference_median
                    ),
                    reference_sigma=(
                        reference_sigma
                    ),
                    reference_valid_count=(
                        reference_valid_count
                    ),
                    selected_times=(
                        selected_times
                    ),
                    target_region=(
                        target_region
                    ),
                )

                region_summaries[
                    target_region
                ] = region_summary

                for stage_row in (
                    stage_rows
                ):
                    target_stage_rows_local.append(
                        {
                            "year": year,
                            "region": region,
                            "experiment_id": (
                                unit_name
                            ),
                            "file": (
                                file_name
                            ),
                            "parcel_id": (
                                parcel_id
                            ),
                            "crop_label": (
                                crop_label
                            ),
                            "parcel_uid": (
                                parcel_uid
                            ),
                            "boundary_ratio": float(
                                candidate[
                                    "boundary_ratio"
                                ]
                            ),
                            "boundary_ratio_quartile": str(
                                candidate[
                                    "boundary_ratio_quartile"
                                ]
                            ),
                            "size_quartile": str(
                                candidate[
                                    "size_quartile"
                                ]
                            ),
                            "deterministic_priority": int(
                                candidate[
                                    "deterministic_priority"
                                ]
                            ),
                            "shortlist_rank_within_stratum": int(
                                candidate[
                                    "shortlist_rank_within_stratum"
                                ]
                            ),
                            "provisional_final_cell_quota": int(
                                candidate[
                                    "provisional_final_cell_quota"
                                ]
                            ),
                            "allocated_shortlist_cell_quota": int(
                                candidate[
                                    "allocated_shortlist_cell_quota"
                                ]
                            ),
                            "source_stage3_path": str(
                                chunk_path.resolve()
                            ),
                            "source_stage4_center_path": str(
                                center_path.resolve()
                            ),
                            "pixel_count": int(
                                len(parcel)
                            ),
                            "center_count": int(
                                center_mask.sum()
                            ),
                            "boundary_count": int(
                                boundary_mask.sum()
                            ),
                            "time_count": int(
                                candidate_time_count
                            ),
                            "reference_parcel_count": int(
                                reference_total
                            ),
                            "minimum_reference_valid_count": int(
                                reference_valid_count.min()
                            ),
                            "severity_sigma": float(
                                SEVERITY_SIGMA
                            ),
                            "duration_valid_times": int(
                                DURATION
                            ),
                            "spatial_coverage": float(
                                SPATIAL_COVERAGE
                            ),
                            **stage_row,
                        }
                    )

            target_stage_rows.extend(
                target_stage_rows_local
            )

            center_summary = (
                region_summaries[
                    "center"
                ]
            )

            boundary_summary = (
                region_summaries[
                    "boundary"
                ]
            )

            local_frame = pd.DataFrame(
                target_stage_rows_local
            )

            center_frame = local_frame[
                local_frame[
                    "target_region"
                ].eq(
                    "center"
                )
            ]

            boundary_frame = local_frame[
                local_frame[
                    "target_region"
                ].eq(
                    "boundary"
                )
            ]

            parcel_rows.append(
                {
                    "year": year,
                    "region": region,
                    "experiment_id": (
                        unit_name
                    ),
                    "file": file_name,
                    "parcel_id": (
                        parcel_id
                    ),
                    "crop_label": (
                        crop_label
                    ),
                    "parcel_uid": (
                        parcel_uid
                    ),
                    "boundary_ratio_quartile": str(
                        candidate[
                            "boundary_ratio_quartile"
                        ]
                    ),
                    "size_quartile": str(
                        candidate[
                            "size_quartile"
                        ]
                    ),
                    "deterministic_priority": int(
                        candidate[
                            "deterministic_priority"
                        ]
                    ),
                    "time_count": int(
                        candidate_time_count
                    ),
                    "reference_parcel_count": int(
                        reference_total
                    ),
                    "minimum_reference_valid_count": int(
                        reference_valid_count.min()
                    ),
                    "center_clip_safe_stage_count": int(
                        center_summary[
                            "clip_safe_stage_count"
                        ]
                    ),
                    "boundary_clip_safe_stage_count": int(
                        boundary_summary[
                            "clip_safe_stage_count"
                        ]
                    ),
                    "center_clip_safe_all_three_stages": bool(
                        center_summary[
                            "clip_safe_all_three_stages"
                        ]
                    ),
                    "boundary_clip_safe_all_three_stages": bool(
                        boundary_summary[
                            "clip_safe_all_three_stages"
                        ]
                    ),
                    "clip_safe_for_both_targets_all_stages": bool(
                        center_summary[
                            "clip_safe_all_three_stages"
                        ]
                        and boundary_summary[
                            "clip_safe_all_three_stages"
                        ]
                    ),
                    "center_primary_window_count_total": int(
                        center_summary[
                            "all_primary_window_count"
                        ]
                    ),
                    "boundary_primary_window_count_total": int(
                        boundary_summary[
                            "all_primary_window_count"
                        ]
                    ),
                    "center_minimum_best_primary_case_clip_ratio": (
                        center_summary[
                            "minimum_best_primary_case_clip_ratio"
                        ]
                    ),
                    "boundary_minimum_best_primary_case_clip_ratio": (
                        boundary_summary[
                            "minimum_best_primary_case_clip_ratio"
                        ]
                    ),
                    "center_maximum_best_primary_time_clip_ratio": (
                        center_summary[
                            "maximum_best_primary_time_clip_ratio"
                        ]
                    ),
                    "boundary_maximum_best_primary_time_clip_ratio": (
                        boundary_summary[
                            "maximum_best_primary_time_clip_ratio"
                        ]
                    ),
                    "center_early_safe": bool(
                        center_frame.loc[
                            center_frame[
                                "event_stage"
                            ].eq(
                                "early"
                            ),
                            "has_primary_clip_safe_window",
                        ].iloc[0]
                    ),
                    "center_middle_safe": bool(
                        center_frame.loc[
                            center_frame[
                                "event_stage"
                            ].eq(
                                "middle"
                            ),
                            "has_primary_clip_safe_window",
                        ].iloc[0]
                    ),
                    "center_late_safe": bool(
                        center_frame.loc[
                            center_frame[
                                "event_stage"
                            ].eq(
                                "late"
                            ),
                            "has_primary_clip_safe_window",
                        ].iloc[0]
                    ),
                    "boundary_early_safe": bool(
                        boundary_frame.loc[
                            boundary_frame[
                                "event_stage"
                            ].eq(
                                "early"
                            ),
                            "has_primary_clip_safe_window",
                        ].iloc[0]
                    ),
                    "boundary_middle_safe": bool(
                        boundary_frame.loc[
                            boundary_frame[
                                "event_stage"
                            ].eq(
                                "middle"
                            ),
                            "has_primary_clip_safe_window",
                        ].iloc[0]
                    ),
                    "boundary_late_safe": bool(
                        boundary_frame.loc[
                            boundary_frame[
                                "event_stage"
                            ].eq(
                                "late"
                            ),
                            "has_primary_clip_safe_window",
                        ].iloc[0]
                    ),
                }
            )

            processed += 1

            print(
                f"[{unit_name}] "
                f"[{processed:03d}/"
                f"{EXPECTED_CASES_PER_UNIT}] "
                f"center_safe="
                f"{center_summary['clip_safe_stage_count']}/3 "
                f"boundary_safe="
                f"{boundary_summary['clip_safe_stage_count']}/3 "
                f"{parcel_uid}"
            )

        del chunk
        gc.collect()

    target_stage = pd.DataFrame(
        target_stage_rows
    )

    parcel_summary = pd.DataFrame(
        parcel_rows
    )

    if len(
        parcel_summary
    ) != EXPECTED_CASES_PER_UNIT:
        raise AssertionError(
            f"{unit_name}: parcel rows="
            f"{len(parcel_summary)}, expected="
            f"{EXPECTED_CASES_PER_UNIT}."
        )

    expected_unit_target_rows = (
        EXPECTED_CASES_PER_UNIT
        * EXPECTED_TARGET_STAGE_ROWS_PER_PARCEL
    )

    if len(
        target_stage
    ) != expected_unit_target_rows:
        raise AssertionError(
            f"{unit_name}: target-stage rows="
            f"{len(target_stage)}, expected="
            f"{expected_unit_target_rows}."
        )

    if target_stage[
        [
            "parcel_uid",
            "target_region",
            "event_stage",
        ]
    ].duplicated().any():
        raise AssertionError(
            f"{unit_name}: duplicate parcel/target/stage rows."
        )

    unit_summary = (
        target_stage.groupby(
            [
                "year",
                "region",
                "experiment_id",
                "target_region",
                "event_stage",
            ],
            as_index=False,
            sort=True,
        )
        .agg(
            candidate_count=(
                "parcel_uid",
                "size",
            ),
            clip_safe_candidate_count=(
                "has_primary_clip_safe_window",
                "sum",
            ),
            candidate_window_count=(
                "candidate_window_count",
                "sum",
            ),
            primary_window_count=(
                "primary_window_count",
                "sum",
            ),
            minimum_best_primary_case_clip_ratio=(
                "best_primary_case_clip_ratio",
                "min",
            ),
            median_best_primary_case_clip_ratio=(
                "best_primary_case_clip_ratio",
                "median",
            ),
            maximum_best_primary_case_clip_ratio=(
                "best_primary_case_clip_ratio",
                "max",
            ),
            maximum_best_primary_time_clip_ratio=(
                "best_primary_max_time_clip_ratio",
                "max",
            ),
        )
    )

    unit_summary[
        "clip_safe_candidate_rate"
    ] = (
        unit_summary[
            "clip_safe_candidate_count"
        ]
        / unit_summary[
            "candidate_count"
        ]
    )

    save_table(
        target_stage,
        paths[
            "target_stage"
        ],
        paths[
            "target_stage"
        ].with_suffix(
            ".csv"
        ),
    )

    save_table(
        parcel_summary,
        paths[
            "parcel"
        ],
        paths[
            "parcel"
        ].with_suffix(
            ".csv"
        ),
    )

    save_table(
        unit_summary,
        paths[
            "summary"
        ],
        paths[
            "summary"
        ].with_suffix(
            ".csv"
        ),
    )

    unit_manifest = {
        "status": "passed",
        "created_at": datetime.now().isoformat(
            timespec="seconds"
        ),
        "unit": unit_name,
        "year": year,
        "region": region,
        "shortlist_sha256": shortlist_hash,
        "shortlist_rows": int(
            len(unit_shortlist)
        ),
        "target_stage_rows": int(
            len(target_stage)
        ),
        "parcel_rows": int(
            len(parcel_summary)
        ),
        "unit_summary_rows": int(
            len(unit_summary)
        ),
        "source_stage4_center": {
            "path": str(
                center_path.resolve()
            ),
            "sha256": sha256_file(
                center_path
            ),
        },
        "scan_settings": {
            "severity_sigma": (
                SEVERITY_SIGMA
            ),
            "duration_valid_times": (
                DURATION
            ),
            "spatial_coverage": (
                SPATIAL_COVERAGE
            ),
            "maximum_case_clip_ratio": (
                PRIMARY_MAX_CASE_CLIP_RATIO
            ),
            "maximum_time_clip_ratio": (
                PRIMARY_MAX_TIME_CLIP_RATIO
            ),
            "window_tiers": [
                {
                    "name": name,
                    "index": index,
                    "maximum_abs_z": max_abs_z,
                    "minimum_valid_ratio": (
                        min_valid_ratio
                    ),
                }
                for (
                    name,
                    index,
                    max_abs_z,
                    min_valid_ratio,
                ) in WINDOW_TIERS
            ],
        },
        "output_hashes": {
            "target_stage": sha256_file(
                paths[
                    "target_stage"
                ]
            ),
            "parcel": sha256_file(
                paths[
                    "parcel"
                ]
            ),
            "summary": sha256_file(
                paths[
                    "summary"
                ]
            ),
        },
    }

    paths[
        "manifest"
    ].write_text(
        json.dumps(
            unit_manifest,
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    del center
    gc.collect()

    print(
        f"[{unit_name}] UNIT CLIP-FEASIBILITY "
        "CHECKPOINT PASSED"
    )

    return (
        target_stage,
        parcel_summary,
        unit_summary,
        unit_manifest,
    )


# =============================================================================
# Final aggregation
# =============================================================================
def main() -> None:
    print("=" * 120)
    print("STAGE 15C — FULL CLIP-SAFE FEASIBILITY SCAN")
    print("=" * 120)
    print(f"Project root        : {PROJECT_ROOT}")
    print(f"Shortlist           : {SHORTLIST_PATH}")
    print(f"Output directory    : {OUT_DIR}")
    print(f"Candidates          : {EXPECTED_SHORTLIST_ROWS}")
    print(f"Targets per parcel  : {TARGET_REGIONS}")
    print(f"Stages per target   : {STAGES}")
    print(f"Severity sigma      : {SEVERITY_SIGMA}")
    print(f"Duration            : {DURATION}")
    print(
        "Clip criterion      : "
        f"case <= {PRIMARY_MAX_CASE_CLIP_RATIO:.0%}, "
        f"each event time <= "
        f"{PRIMARY_MAX_TIME_CLIP_RATIO:.0%}"
    )
    print(f"Force final         : {FORCE_FINAL}")
    print(f"Force units         : {sorted(FORCE_UNITS)}")
    print("=" * 120)

    for path in (
        SHORTLIST_PATH,
        POOL_AUDIT_PATH,
        ALLOCATION_PATH,
    ):
        require_path(path)

    pool_audit = load_json(
        POOL_AUDIT_PATH
    )

    if pool_audit.get(
        "status"
    ) != "passed":
        raise AssertionError(
            "Stage-15b candidate-pool audit did not pass."
        )

    if not bool(
        pool_audit.get(
            "no_case_type_assigned",
            False,
        )
    ):
        raise AssertionError(
            "Stage-15b unexpectedly assigned case types."
        )

    if not bool(
        pool_audit.get(
            "no_injection_generated",
            False,
        )
    ):
        raise AssertionError(
            "Stage-15b unexpectedly generated injections."
        )

    shortlist = read_table(
        SHORTLIST_PATH
    )

    # The corrected Stage-15b shortlist is keyed by year and region but does
    # not necessarily persist the redundant experiment_id column. Rebuild it
    # deterministically here and validate it when an existing column is
    # present. This is a schema-compatibility normalization only; it does not
    # alter candidate membership, ordering, quotas or any scientific value.
    require_columns(
        shortlist,
        {
            "year",
            "region",
        },
        "Stage-15b feasibility shortlist identity",
    )

    shortlist["year"] = (
        shortlist["year"]
        .astype(str)
        .str.replace(
            r"\.0$",
            "",
            regex=True,
        )
    )

    shortlist["region"] = (
        shortlist["region"]
        .astype(str)
        .str.strip()
    )

    expected_experiment_id = (
        shortlist["year"]
        + "_"
        + shortlist["region"]
    )

    if "experiment_id" in shortlist.columns:
        observed_experiment_id = (
            shortlist["experiment_id"]
            .astype(str)
            .str.strip()
        )

        mismatch = (
            observed_experiment_id
            != expected_experiment_id
        )

        if mismatch.any():
            examples = shortlist.loc[
                mismatch,
                [
                    "year",
                    "region",
                    "experiment_id",
                ],
            ].head(10)

            raise AssertionError(
                "Stage-15b experiment_id is inconsistent with year_region:\n"
                + examples.to_string(index=False)
            )

        shortlist["experiment_id"] = (
            observed_experiment_id
        )
    else:
        shortlist.insert(
            2,
            "experiment_id",
            expected_experiment_id,
        )

        print(
            "[schema normalization] experiment_id was absent "
            "and was reconstructed as year_region."
        )

    require_columns(
        shortlist,
        {
            "year",
            "region",
            "experiment_id",
            "file",
            "parcel_id",
            "crop_label",
            "parcel_uid",
            "source_stage3_path",
            "pixel_count",
            "center_count",
            "boundary_count",
            "time_count",
            "reference_parcel_count",
            "boundary_ratio",
            "boundary_ratio_quartile",
            "size_quartile",
            "deterministic_priority",
            "shortlist_rank_within_stratum",
            "provisional_final_cell_quota",
            "allocated_shortlist_cell_quota",
            "development_pilot_member",
        },
        "Stage-15b feasibility shortlist",
    )

    expected_units = {
        f"{year}_{region}"
        for year, region in UNITS
    }

    observed_units = set(
        shortlist["experiment_id"].astype(str)
    )

    if observed_units != expected_units:
        raise AssertionError(
            "Stage-15b shortlist unit set differs. "
            f"observed={sorted(observed_units)}, "
            f"expected={sorted(expected_units)}"
        )

    if len(
        shortlist
    ) != EXPECTED_SHORTLIST_ROWS:
        raise AssertionError(
            f"Shortlist rows={len(shortlist)}, "
            f"expected={EXPECTED_SHORTLIST_ROWS}."
        )

    if shortlist[
        "parcel_uid"
    ].duplicated().any():
        raise AssertionError(
            "Shortlist parcel_uid is not unique."
        )

    if shortlist[
        "development_pilot_member"
    ].astype(bool).any():
        raise AssertionError(
            "Development-pilot parcel leaked into shortlist."
        )

    shortlist_hash = sha256_file(
        SHORTLIST_PATH
    )

    final_outputs = (
        TARGET_STAGE_NPY,
        TARGET_STAGE_CSV,
        PARCEL_NPY,
        PARCEL_CSV,
        CAPACITY_NPY,
        CAPACITY_CSV,
        UNIT_SUMMARY_NPY,
        UNIT_SUMMARY_CSV,
        AUDIT_JSON,
    )

    existing_final = [
        path
        for path in final_outputs
        if path.exists()
    ]

    if (
        existing_final
        and not FORCE_FINAL
    ):
        raise FileExistsError(
            "Final Stage-15c outputs already exist. "
            "Unit checkpoints are preserved. Move only "
            "the final combined files aside before rebuilding:\n"
            + "\n".join(
                str(path)
                for path in existing_final
            )
        )

    if FORCE_FINAL:
        for path in existing_final:
            path.unlink()

    OUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    UNIT_ROOT.mkdir(
        parents=True,
        exist_ok=True,
    )

    all_target_stage: list[
        pd.DataFrame
    ] = []

    all_parcels: list[
        pd.DataFrame
    ] = []

    all_unit_summary: list[
        pd.DataFrame
    ] = []

    unit_manifests: list[
        dict[str, Any]
    ] = []

    for year, region in UNITS:
        unit_name = (
            f"{year}_{region}"
        )

        unit_shortlist = shortlist[
            shortlist[
                "year"
            ].astype(str).eq(
                year
            )
            & shortlist[
                "region"
            ].astype(str).eq(
                region
            )
        ].copy()

        if len(
            unit_shortlist
        ) != EXPECTED_CASES_PER_UNIT:
            raise AssertionError(
                f"{unit_name}: shortlist rows="
                f"{len(unit_shortlist)}, expected="
                f"{EXPECTED_CASES_PER_UNIT}."
            )

        if (
            unit_name
            not in FORCE_UNITS
            and checkpoint_is_valid(
                unit_name=unit_name,
                shortlist_hash=(
                    shortlist_hash
                ),
            )
        ):
            paths = unit_paths(
                unit_name
            )

            target_stage = read_table(
                paths[
                    "target_stage"
                ]
            )

            parcel = read_table(
                paths[
                    "parcel"
                ]
            )

            unit_summary = read_table(
                paths[
                    "summary"
                ]
            )

            manifest = load_json(
                paths[
                    "manifest"
                ]
            )

            print(
                f"[{unit_name}] valid checkpoint "
                "reused"
            )

        else:
            print("\n" + "#" * 120)
            print(
                f"SCAN UNIT: {unit_name}"
            )
            print("#" * 120)

            (
                target_stage,
                parcel,
                unit_summary,
                manifest,
            ) = run_unit(
                year=year,
                region=region,
                unit_shortlist=(
                    unit_shortlist
                ),
                shortlist_hash=(
                    shortlist_hash
                ),
            )

        all_target_stage.append(
            target_stage
        )

        all_parcels.append(
            parcel
        )

        all_unit_summary.append(
            unit_summary
        )

        unit_manifests.append(
            manifest
        )

    target_stage_all = pd.concat(
        all_target_stage,
        ignore_index=True,
    ).sort_values(
        [
            "year",
            "region",
            "parcel_uid",
            "target_region",
            "event_stage",
        ]
    ).reset_index(drop=True)

    parcel_all = pd.concat(
        all_parcels,
        ignore_index=True,
    ).sort_values(
        [
            "year",
            "region",
            "parcel_uid",
        ]
    ).reset_index(drop=True)

    unit_summary_all = pd.concat(
        all_unit_summary,
        ignore_index=True,
    ).sort_values(
        [
            "year",
            "region",
            "target_region",
            "event_stage",
        ]
    ).reset_index(drop=True)

    if len(
        target_stage_all
    ) != EXPECTED_TARGET_STAGE_ROWS:
        raise AssertionError(
            f"Combined target-stage rows="
            f"{len(target_stage_all)}, expected="
            f"{EXPECTED_TARGET_STAGE_ROWS}."
        )

    if len(
        parcel_all
    ) != EXPECTED_SHORTLIST_ROWS:
        raise AssertionError(
            f"Combined parcel rows="
            f"{len(parcel_all)}, expected="
            f"{EXPECTED_SHORTLIST_ROWS}."
        )

    if target_stage_all[
        [
            "parcel_uid",
            "target_region",
            "event_stage",
        ]
    ].duplicated().any():
        raise AssertionError(
            "Combined target-stage keys are duplicated."
        )

    if parcel_all[
        "parcel_uid"
    ].duplicated().any():
        raise AssertionError(
            "Combined parcel summary contains duplicates."
        )

    capacity_summary = (
        target_stage_all.groupby(
            [
                "year",
                "region",
                "experiment_id",
                "boundary_ratio_quartile",
                "size_quartile",
                "target_region",
                "event_stage",
            ],
            as_index=False,
            sort=True,
        )
        .agg(
            shortlist_candidate_count=(
                "parcel_uid",
                "size",
            ),
            clip_safe_candidate_count=(
                "has_primary_clip_safe_window",
                "sum",
            ),
            total_candidate_windows=(
                "candidate_window_count",
                "sum",
            ),
            total_primary_windows=(
                "primary_window_count",
                "sum",
            ),
            minimum_best_primary_case_clip_ratio=(
                "best_primary_case_clip_ratio",
                "min",
            ),
            median_best_primary_case_clip_ratio=(
                "best_primary_case_clip_ratio",
                "median",
            ),
            maximum_best_primary_case_clip_ratio=(
                "best_primary_case_clip_ratio",
                "max",
            ),
            maximum_best_primary_time_clip_ratio=(
                "best_primary_max_time_clip_ratio",
                "max",
            ),
        )
    )

    capacity_summary[
        "clip_safe_candidate_rate"
    ] = (
        capacity_summary[
            "clip_safe_candidate_count"
        ]
        / capacity_summary[
            "shortlist_candidate_count"
        ]
    )

    save_table(
        target_stage_all,
        TARGET_STAGE_NPY,
        TARGET_STAGE_CSV,
    )

    save_table(
        parcel_all,
        PARCEL_NPY,
        PARCEL_CSV,
    )

    save_table(
        capacity_summary,
        CAPACITY_NPY,
        CAPACITY_CSV,
    )

    save_table(
        unit_summary_all,
        UNIT_SUMMARY_NPY,
        UNIT_SUMMARY_CSV,
    )

    safe_counts = (
        target_stage_all.groupby(
            [
                "target_region",
                "event_stage",
            ],
            as_index=False,
        )
        .agg(
            candidates=(
                "parcel_uid",
                "size",
            ),
            clip_safe_candidates=(
                "has_primary_clip_safe_window",
                "sum",
            ),
            total_candidate_windows=(
                "candidate_window_count",
                "sum",
            ),
            total_primary_windows=(
                "primary_window_count",
                "sum",
            ),
        )
    )

    safe_counts[
        "clip_safe_rate"
    ] = (
        safe_counts[
            "clip_safe_candidates"
        ]
        / safe_counts[
            "candidates"
        ]
    )

    audit_payload = {
        "status": "passed",
        "created_at": datetime.now().isoformat(
            timespec="seconds"
        ),
        "project_root": str(
            PROJECT_ROOT
        ),
        "benchmark_directory": str(
            BENCHMARK_DIR
        ),
        "output_directory": str(
            OUT_DIR
        ),
        "shortlist": {
            "path": str(
                SHORTLIST_PATH
            ),
            "sha256": (
                shortlist_hash
            ),
            "rows": int(
                len(shortlist)
            ),
        },
        "stage15b_audit": {
            "path": str(
                POOL_AUDIT_PATH
            ),
            "sha256": sha256_file(
                POOL_AUDIT_PATH
            ),
            "status": (
                pool_audit.get(
                    "status"
                )
            ),
        },
        "scan_settings": {
            "target_regions": list(
                TARGET_REGIONS
            ),
            "event_stages": list(
                STAGES
            ),
            "severity_sigma": (
                SEVERITY_SIGMA
            ),
            "duration_valid_times": (
                DURATION
            ),
            "spatial_coverage": (
                SPATIAL_COVERAGE
            ),
            "ndvi_min": float(
                NDVI_MIN
            ),
            "ndvi_max": float(
                NDVI_MAX
            ),
            "mad_scale": (
                MAD_SCALE
            ),
            "minimum_reference_valid_count": (
                MIN_REFERENCE_VALID_COUNT
            ),
            "maximum_case_clip_ratio": (
                PRIMARY_MAX_CASE_CLIP_RATIO
            ),
            "maximum_time_clip_ratio": (
                PRIMARY_MAX_TIME_CLIP_RATIO
            ),
            "window_tiers": [
                {
                    "name": name,
                    "index": index,
                    "maximum_abs_z": (
                        max_abs_z
                    ),
                    "minimum_valid_ratio": (
                        min_valid_ratio
                    ),
                }
                for (
                    name,
                    index,
                    max_abs_z,
                    min_valid_ratio,
                ) in WINDOW_TIERS
            ],
        },
        "counts": {
            "unit_count": int(
                len(unit_manifests)
            ),
            "parcel_count": int(
                len(parcel_all)
            ),
            "target_stage_rows": int(
                len(target_stage_all)
            ),
            "capacity_summary_rows": int(
                len(capacity_summary)
            ),
            "unit_summary_rows": int(
                len(unit_summary_all)
            ),
        },
        "clip_safe_counts": (
            safe_counts.to_dict(
                orient="records"
            )
        ),
        "parcels_clip_safe_for_both_targets_all_stages": int(
            parcel_all[
                "clip_safe_for_both_targets_all_stages"
            ].sum()
        ),
        "parcels_center_safe_all_stages": int(
            parcel_all[
                "center_clip_safe_all_three_stages"
            ].sum()
        ),
        "parcels_boundary_safe_all_stages": int(
            parcel_all[
                "boundary_clip_safe_all_three_stages"
            ].sum()
        ),
        "no_case_type_assigned": True,
        "no_injection_generated": True,
        "no_detector_run": True,
        "next_required_step": (
            "Use the target-stage feasibility table to solve the final "
            "576-case assignment with exact unit, case-type and marginal "
            "quartile balance, then freeze one accepted event window for "
            "each injected case."
        ),
        "unit_manifests": (
            unit_manifests
        ),
        "output_hashes": {
            "target_stage": sha256_file(
                TARGET_STAGE_NPY
            ),
            "parcel": sha256_file(
                PARCEL_NPY
            ),
            "capacity": sha256_file(
                CAPACITY_NPY
            ),
            "unit_summary": sha256_file(
                UNIT_SUMMARY_NPY
            ),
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
    print("STAGE 15C FULL CLIP-FEASIBILITY SCAN PASSED")
    print("=" * 120)
    print(
        f"Parcels scanned          : "
        f"{len(parcel_all):,}"
    )
    print(
        f"Target-stage rows        : "
        f"{len(target_stage_all):,}"
    )
    print(
        "Both targets/all stages : "
        f"{int(parcel_all['clip_safe_for_both_targets_all_stages'].sum()):,}"
    )
    print(
        "Center/all stages       : "
        f"{int(parcel_all['center_clip_safe_all_three_stages'].sum()):,}"
    )
    print(
        "Boundary/all stages     : "
        f"{int(parcel_all['boundary_clip_safe_all_three_stages'].sum()):,}"
    )
    print(
        "Case types assigned     : False"
    )
    print(
        "Injection generated     : False"
    )
    print(
        f"Target-stage NPY         : "
        f"{TARGET_STAGE_NPY}"
    )
    print(
        f"Parcel summary NPY       : "
        f"{PARCEL_NPY}"
    )
    print(
        f"Capacity summary NPY     : "
        f"{CAPACITY_NPY}"
    )
    print(
        f"Audit JSON               : "
        f"{AUDIT_JSON}"
    )

    print("\nCLIP-SAFE CAPACITY BY TARGET AND STAGE")
    print(
        safe_counts.to_string(
            index=False
        )
    )


if __name__ == "__main__":
    main()
