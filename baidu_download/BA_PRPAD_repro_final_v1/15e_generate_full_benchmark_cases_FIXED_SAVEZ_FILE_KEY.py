# -*- coding: utf-8 -*-
"""Stage 15e: generate the frozen 576-case full semi-synthetic benchmark.

This stage materializes the final assignment produced by Stage 15d.

For every selected parcel it creates:
- a clean pixel-level NPZ copied from the frozen Stage-3 source;
- a leave-one-out same-crop center-median/MAD reference NPZ;
- an injected-case NPZ with masks and ground truth;
- case-level, event-level and parcel-time index tables.

The script is read-only for all formal Stage-3/Stage-4 results.

Frozen injection semantics
--------------------------
core_level_shift
    Apply a negative shift of severity_sigma * reference_sigma to valid center
    pixels at the frozen three-time event window. Parcel-time and phenological
    pixel ground truth are positive at the event times.

boundary_only
    Apply the same negative shift to valid boundary pixels only. Injection-time
    ground truth is positive, but parcel-time and phenological ground truth stay
    negative.

clean_control
    No modification and all ground truth is negative.

Floor clipping is performed with the configured NDVI bounds and is checked
against the exact Stage-15d frozen window plan:
- case-level floor-clipping ratio <= 5%;
- maximum single-event-time floor-clipping ratio <= 10%.

Checkpointing
-------------
Outputs are generated independently for each year-region unit. A valid unit
checkpoint is reused on rerun. No detector is run in this stage.

Outputs
-------
output_npy_v1/12_semisynthetic_benchmark_v1/generated_cases_v1/
    full_clean_case_index.npy/.csv
    full_clean_reference_index.npy/.csv
    full_generated_case_index.npy/.csv
    full_parcel_time_ground_truth.npy/.csv
    full_event_ground_truth.npy/.csv
    full_generation_unit_summary.npy/.csv
    full_generation_audit.json
    unit_runs/<year_region>/
        clean_cases/*.npz
        clean_reference_cache/*.npz
        injected_cases/*.npz
        ...

Run from project root:
    python .\15e_generate_full_benchmark_cases.py
"""

from __future__ import annotations

import gc
import hashlib
import json
import shutil
import warnings
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from config import NDVI_MAX, NDVI_MIN
from npy_table_io import read_table, save_dataframe_npy


# =============================================================================
# Frozen settings
# =============================================================================
UNITS = (
    ("2019", "TCG"),
    ("2019", "TCF"),
    ("2019", "TDG"),
    ("2020", "TCG"),
    ("2020", "TCF"),
    ("2020", "TDG"),
)

CASE_TYPES = (
    "core_level_shift",
    "boundary_only",
    "clean_control",
)

INJECTED_CASE_TYPES = (
    "core_level_shift",
    "boundary_only",
)

EXPECTED_CASES = 576
EXPECTED_CASES_PER_UNIT = 96
EXPECTED_CASES_PER_TYPE_PER_UNIT = 32
EXPECTED_CORE_CASES = 192
EXPECTED_BOUNDARY_CASES = 192
EXPECTED_CLEAN_CASES = 192
EXPECTED_INJECTED_EVENT_TIMES = (
    (EXPECTED_CORE_CASES + EXPECTED_BOUNDARY_CASES) * 3
)
EXPECTED_PARCEL_POSITIVE_TIMES = EXPECTED_CORE_CASES * 3

MAD_SCALE = 1.4826
MIN_REFERENCE_VALID_COUNT = 10
CURVE_ATOL = 1e-6
CURVE_RTOL = 1e-5
VALUE_TOL = 1e-7
PLAN_RATIO_ATOL = 1e-12
CHANGE_TOLERANCE = 1e-12

MAX_CASE_CLIP_RATIO = 0.05
MAX_TIME_CLIP_RATIO = 0.10

GENERATION_VERSION = "full_benchmark_generated_cases_v1"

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

ASSIGNMENT_DIR = (
    BENCHMARK_DIR
    / "final_assignment_v1"
)

ASSIGNMENT_PATH = (
    ASSIGNMENT_DIR
    / "full_benchmark_final_assignment_manifest.npy"
)

ASSIGNMENT_AUDIT_PATH = (
    ASSIGNMENT_DIR
    / "full_benchmark_assignment_audit.json"
)

OUT_DIR = (
    BENCHMARK_DIR
    / "generated_cases_v1"
)

UNIT_ROOT = OUT_DIR / "unit_runs"

CLEAN_INDEX_NPY = (
    OUT_DIR
    / "full_clean_case_index.npy"
)
CLEAN_INDEX_CSV = (
    OUT_DIR
    / "full_clean_case_index.csv"
)

REFERENCE_INDEX_NPY = (
    OUT_DIR
    / "full_clean_reference_index.npy"
)
REFERENCE_INDEX_CSV = (
    OUT_DIR
    / "full_clean_reference_index.csv"
)

CASE_INDEX_NPY = (
    OUT_DIR
    / "full_generated_case_index.npy"
)
CASE_INDEX_CSV = (
    OUT_DIR
    / "full_generated_case_index.csv"
)

TIME_GT_NPY = (
    OUT_DIR
    / "full_parcel_time_ground_truth.npy"
)
TIME_GT_CSV = (
    OUT_DIR
    / "full_parcel_time_ground_truth.csv"
)

EVENT_GT_NPY = (
    OUT_DIR
    / "full_event_ground_truth.npy"
)
EVENT_GT_CSV = (
    OUT_DIR
    / "full_event_ground_truth.csv"
)

UNIT_SUMMARY_NPY = (
    OUT_DIR
    / "full_generation_unit_summary.npy"
)
UNIT_SUMMARY_CSV = (
    OUT_DIR
    / "full_generation_unit_summary.csv"
)

AUDIT_JSON = (
    OUT_DIR
    / "full_generation_audit.json"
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


def safe_token(
    text: str,
    length: int = 24,
) -> str:
    return hashlib.sha256(
        text.encode("utf-8")
    ).hexdigest()[:length]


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


def scalar_from_npz(
    data: np.lib.npyio.NpzFile,
    key: str,
) -> Any:
    return np.asarray(
        data[key]
    ).item()


def normalize_assignment(
    frame: pd.DataFrame,
) -> pd.DataFrame:
    output = frame.copy()

    require_columns(
        output,
        {
            "year",
            "region",
            "file",
            "parcel_id",
            "crop_label",
            "parcel_uid",
            "case_uid",
            "case_type",
            "assignment_version",
            "source_stage3_path",
            "pixel_count",
            "center_count",
            "boundary_count",
            "time_count",
            "reference_parcel_count",
            "target_region",
            "event_stage",
            "severity_sigma",
            "duration_valid_times",
            "spatial_coverage",
            "event_start_index",
            "event_end_index",
            "event_start_time_column",
            "event_end_time_column",
            "event_time_indices_zero_based",
            "event_time_columns",
            "window_tier",
            "window_tier_index",
            "window_actual_max_abs_z",
            "primary_window_count",
            "case_clip_ratio",
            "max_time_clip_ratio",
            "intended_observation_count",
            "floor_clipped_observation_count",
            "per_time_intended_counts",
            "per_time_clipped_counts",
            "per_time_clip_ratios",
            "window_verified_primary_clip_safe",
            "development_pilot_member",
        },
        "Stage-15d assignment",
    )

    output["year"] = (
        output["year"]
        .astype(str)
        .str.replace(
            r"\.0$",
            "",
            regex=True,
        )
    )

    output["region"] = (
        output["region"]
        .astype(str)
        .str.strip()
    )

    expected_experiment_id = (
        output["year"]
        + "_"
        + output["region"]
    )

    if "experiment_id" in output.columns:
        observed = (
            output["experiment_id"]
            .astype(str)
            .str.strip()
        )

        mismatch = observed.ne(
            expected_experiment_id
        )

        if mismatch.any():
            raise AssertionError(
                "Assignment experiment_id differs from year_region."
            )

        output["experiment_id"] = observed

    else:
        output.insert(
            2,
            "experiment_id",
            expected_experiment_id,
        )

    output["parcel_id"] = pd.to_numeric(
        output["parcel_id"],
        errors="raise",
    ).astype(np.int64)

    output["crop_label"] = pd.to_numeric(
        output["crop_label"],
        errors="raise",
    ).astype(np.int64)

    return output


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


def parse_pipe_ints(
    value: Any,
) -> list[int]:
    text = str(value)

    if not text:
        return []

    return [
        int(token)
        for token in text.split("|")
        if token != ""
    ]


def parse_pipe_floats(
    value: Any,
) -> list[float]:
    text = str(value)

    if not text:
        return []

    return [
        float(token)
        for token in text.split("|")
        if token != ""
    ]


def unit_paths(
    unit_name: str,
) -> dict[str, Path]:
    directory = (
        UNIT_ROOT
        / unit_name
    )

    return {
        "dir": directory,
        "clean_dir": (
            directory
            / "clean_cases"
        ),
        "reference_dir": (
            directory
            / "clean_reference_cache"
        ),
        "injected_dir": (
            directory
            / "injected_cases"
        ),
        "clean_index": (
            directory
            / "clean_case_index.npy"
        ),
        "reference_index": (
            directory
            / "clean_reference_index.npy"
        ),
        "case_index": (
            directory
            / "generated_case_index.npy"
        ),
        "time_gt": (
            directory
            / "parcel_time_ground_truth.npy"
        ),
        "event_gt": (
            directory
            / "event_ground_truth.npy"
        ),
        "summary": (
            directory
            / "generation_unit_summary.npy"
        ),
        "manifest": (
            directory
            / "generation_unit_manifest.json"
        ),
    }


def checkpoint_is_valid(
    *,
    unit_name: str,
    assignment_sha256: str,
) -> bool:
    paths = unit_paths(
        unit_name
    )

    required_keys = (
        "clean_index",
        "reference_index",
        "case_index",
        "time_gt",
        "event_gt",
        "summary",
        "manifest",
    )

    if not all(
        paths[key].exists()
        for key in required_keys
    ):
        return False

    try:
        manifest = load_json(
            paths["manifest"]
        )

        if manifest.get("status") != "passed":
            return False

        if manifest.get("unit") != unit_name:
            return False

        if (
            manifest.get("assignment_sha256")
            != assignment_sha256
        ):
            return False

        clean_index = read_table(
            paths["clean_index"]
        )
        reference_index = read_table(
            paths["reference_index"]
        )
        case_index = read_table(
            paths["case_index"]
        )
        event_gt = read_table(
            paths["event_gt"]
        )
        time_gt = read_table(
            paths["time_gt"]
        )

        if not (
            len(clean_index)
            == len(reference_index)
            == len(case_index)
            == len(event_gt)
            == EXPECTED_CASES_PER_UNIT
        ):
            return False

        if len(time_gt) != int(
            case_index["time_count"].sum()
        ):
            return False

        output_hashes = manifest[
            "output_hashes"
        ]

        checks = {
            "clean_index": paths[
                "clean_index"
            ],
            "reference_index": paths[
                "reference_index"
            ],
            "case_index": paths[
                "case_index"
            ],
            "time_gt": paths[
                "time_gt"
            ],
            "event_gt": paths[
                "event_gt"
            ],
            "summary": paths[
                "summary"
            ],
        }

        for key, path in checks.items():
            if (
                sha256_file(path)
                != output_hashes[key]
            ):
                return False

        for column, path_column in (
            (
                "clean_case_path",
                "clean_case_sha256",
            ),
            (
                "reference_path",
                "reference_sha256",
            ),
            (
                "injected_case_path",
                "injected_case_sha256",
            ),
        ):
            source = (
                case_index
                if column
                == "injected_case_path"
                else (
                    clean_index
                    if column
                    == "clean_case_path"
                    else reference_index
                )
            )

            if not source[column].map(
                lambda value: Path(
                    str(value)
                ).exists()
            ).all():
                return False

            for _, row in source.iterrows():
                if (
                    sha256_file(
                        Path(
                            str(
                                row[column]
                            )
                        )
                    )
                    != str(
                        row[path_column]
                    )
                ):
                    return False

        return True

    except Exception:
        return False


# =============================================================================
# Per-case materialization
# =============================================================================
def save_clean_npz(
    *,
    output_path: Path,
    row: pd.Series,
    ndvi_clean: np.ndarray,
    valid_mask: np.ndarray,
    x: np.ndarray,
    y: np.ndarray,
    center_mask: np.ndarray,
    boundary_mask: np.ndarray,
    selected_times: list[str],
) -> None:
    np.savez_compressed(
        output_path,
        ndvi_clean=ndvi_clean.astype(
            np.float32,
            copy=False,
        ),
        valid_mask=valid_mask.astype(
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
            selected_times,
            dtype="U16",
        ),
        year=np.asarray(
            str(row["year"]),
            dtype="U8",
        ),
        region=np.asarray(
            str(row["region"]),
            dtype="U8",
        ),
        # NumPy reserves ``file`` as the first parameter name of
        # savez_compressed(). Storing an NPZ member with that keyword causes
        # "multiple values for argument 'file'". ``source_file`` is the
        # canonical compatibility field used by the benchmark runners.
        source_file=np.asarray(
            str(row["file"]),
            dtype="U128",
        ),
        parcel_id=np.asarray(
            int(row["parcel_id"]),
            dtype=np.int64,
        ),
        crop_label=np.asarray(
            int(row["crop_label"]),
            dtype=np.int64,
        ),
        parcel_uid=np.asarray(
            str(row["parcel_uid"]),
            dtype="U256",
        ),
        case_uid=np.asarray(
            str(row["case_uid"]),
            dtype="U384",
        ),
        case_type=np.asarray(
            str(row["case_type"]),
            dtype="U64",
        ),
        pilot_case_type=np.asarray(
            str(row["case_type"]),
            dtype="U64",
        ),
        benchmark_version=np.asarray(
            GENERATION_VERSION,
            dtype="U64",
        ),
        time_count=np.asarray(
            len(selected_times),
            dtype=np.int32,
        ),
    )


def save_reference_npz(
    *,
    output_path: Path,
    row: pd.Series,
    selected_times: list[str],
    clean_curve: np.ndarray,
    stage4_curve: np.ndarray,
    target_valid_count: np.ndarray,
    reference_median: np.ndarray,
    reference_mad: np.ndarray,
    reference_sigma: np.ndarray,
    reference_valid_count: np.ndarray,
    reference_total_count: int,
) -> None:
    np.savez_compressed(
        output_path,
        time_columns=np.asarray(
            selected_times,
            dtype="U16",
        ),
        target_clean_center_curve=(
            clean_curve.astype(
                np.float32,
                copy=False,
            )
        ),
        target_stage4_center_curve=(
            stage4_curve.astype(
                np.float32,
                copy=False,
            )
        ),
        target_center_valid_count=(
            target_valid_count.astype(
                np.int32,
                copy=False,
            )
        ),
        reference_median=(
            reference_median.astype(
                np.float32,
                copy=False,
            )
        ),
        reference_mad=(
            reference_mad.astype(
                np.float32,
                copy=False,
            )
        ),
        reference_sigma_raw=(
            reference_sigma.astype(
                np.float32,
                copy=False,
            )
        ),
        reference_valid_count=(
            reference_valid_count.astype(
                np.int32,
                copy=False,
            )
        ),
        reference_total_count=np.asarray(
            reference_total_count,
            dtype=np.int32,
        ),
        expected_reference_total_count=np.asarray(
            int(
                row[
                    "reference_parcel_count"
                ]
            ),
            dtype=np.int32,
        ),
        mad_scale=np.asarray(
            MAD_SCALE,
            dtype=np.float64,
        ),
        year=np.asarray(
            str(row["year"]),
            dtype="U8",
        ),
        region=np.asarray(
            str(row["region"]),
            dtype="U8",
        ),
        source_file=np.asarray(
            str(row["file"]),
            dtype="U128",
        ),
        parcel_id=np.asarray(
            int(row["parcel_id"]),
            dtype=np.int64,
        ),
        crop_label=np.asarray(
            int(row["crop_label"]),
            dtype=np.int64,
        ),
        parcel_uid=np.asarray(
            str(row["parcel_uid"]),
            dtype="U256",
        ),
        case_uid=np.asarray(
            str(row["case_uid"]),
            dtype="U384",
        ),
        case_type=np.asarray(
            str(row["case_type"]),
            dtype="U64",
        ),
        pilot_case_type=np.asarray(
            str(row["case_type"]),
            dtype="U64",
        ),
        reference_mode=np.asarray(
            "leave_one_out_crop_core",
            dtype="U64",
        ),
        benchmark_version=np.asarray(
            GENERATION_VERSION,
            dtype="U64",
        ),
    )


def run_unit(
    *,
    year: str,
    region: str,
    unit_assignment: pd.DataFrame,
    assignment_sha256: str,
) -> tuple[
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame,
    dict[str, Any],
]:
    unit_name = f"{year}_{region}"
    paths = unit_paths(
        unit_name
    )

    for key in (
        "dir",
        "clean_dir",
        "reference_dir",
        "injected_dir",
    ):
        paths[key].mkdir(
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
            f"{unit_name}: no Stage-4 time columns."
        )

    duplicate_stage4 = int(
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

    if duplicate_stage4:
        raise AssertionError(
            f"{unit_name}: duplicate Stage-4 keys="
            f"{duplicate_stage4}"
        )

    center_crop_numeric = pd.to_numeric(
        center[
            "crop_label"
        ],
        errors="coerce",
    )

    crop_groups = {
        int(crop_label): group.copy()
        for crop_label, group in center.groupby(
            center_crop_numeric,
            sort=False,
        )
        if pd.notna(crop_label)
    }

    stage4_sha256 = sha256_file(
        center_path
    )

    clean_rows: list[
        dict[str, Any]
    ] = []
    reference_rows: list[
        dict[str, Any]
    ] = []
    case_rows: list[
        dict[str, Any]
    ] = []
    time_rows: list[
        dict[str, Any]
    ] = []
    event_rows: list[
        dict[str, Any]
    ] = []

    chunk_groups = (
        unit_assignment.groupby(
            "source_stage3_path",
            sort=True,
        )
    )

    processed = 0

    for (
        chunk_number,
        (
            source_path_text,
            chunk_assignment,
        ),
    ) in enumerate(
        chunk_groups,
        start=1,
    ):
        source_path = Path(
            str(
                source_path_text
            )
        )

        require_path(
            source_path
        )

        chunk = read_table(
            source_path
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
            f"{unit_name} Stage-3 {source_path.name}",
        )

        chunk_times = time_columns(
            chunk
        )

        if not chunk_times:
            raise KeyError(
                f"{source_path.name}: no time columns."
            )

        for _, row in (
            chunk_assignment.sort_values(
                [
                    "case_type",
                    "event_stage",
                    "parcel_uid",
                ]
            ).iterrows()
        ):
            processed += 1

            parcel_uid = str(
                row[
                    "parcel_uid"
                ]
            )
            case_uid = str(
                row[
                    "case_uid"
                ]
            )
            case_type = str(
                row[
                    "case_type"
                ]
            )
            file_name = str(
                row["file"]
            )
            parcel_id = int(
                row[
                    "parcel_id"
                ]
            )
            crop_label = int(
                row[
                    "crop_label"
                ]
            )
            case_time_count = int(
                row[
                    "time_count"
                ]
            )

            parcel = chunk[
                chunk[
                    "year"
                ].astype(str).eq(
                    year
                )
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
                    f"{source_path.name}"
                )

            duplicate_xy = int(
                parcel.duplicated(
                    [
                        "x",
                        "y",
                    ],
                    keep=False,
                ).sum()
            )

            if duplicate_xy:
                raise AssertionError(
                    f"{parcel_uid}: duplicate x/y rows="
                    f"{duplicate_xy}"
                )

            if len(parcel) != int(
                row[
                    "pixel_count"
                ]
            ):
                raise AssertionError(
                    f"{parcel_uid}: pixel count mismatch."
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
                )
                != crop_label
            ):
                raise AssertionError(
                    f"{parcel_uid}: crop mismatch."
                )

            pixel_type = (
                parcel[
                    "pixel_type"
                ]
                .astype(str)
                .str.strip()
                .str.lower()
            )

            unknown_types = sorted(
                set(
                    pixel_type.unique()
                )
                - {
                    "center",
                    "boundary",
                }
            )

            if unknown_types:
                raise AssertionError(
                    f"{parcel_uid}: unknown pixel types="
                    f"{unknown_types}"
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
                    f"{parcel_uid}: incomplete pixel partition."
                )

            if int(
                center_mask.sum()
            ) != int(
                row[
                    "center_count"
                ]
            ):
                raise AssertionError(
                    f"{parcel_uid}: center count mismatch."
                )

            if int(
                boundary_mask.sum()
            ) != int(
                row[
                    "boundary_count"
                ]
            ):
                raise AssertionError(
                    f"{parcel_uid}: boundary count mismatch."
                )

            if case_time_count > len(
                chunk_times
            ):
                raise AssertionError(
                    f"{parcel_uid}: time_count exceeds "
                    "Stage-3 columns."
                )

            selected_times = chunk_times[
                :case_time_count
            ]

            if selected_times != stage4_times[
                :case_time_count
            ]:
                raise AssertionError(
                    f"{parcel_uid}: Stage-3 time columns "
                    "are not the Stage-4 prefix."
                )

            ndvi_clean = parcel[
                selected_times
            ].to_numpy(
                dtype=np.float64,
                copy=True,
            )

            valid_mask = np.isfinite(
                ndvi_clean
            )

            finite_clean = ndvi_clean[
                valid_mask
            ]

            if finite_clean.size == 0:
                raise AssertionError(
                    f"{parcel_uid}: no finite clean NDVI."
                )

            if finite_clean.min() < (
                NDVI_MIN
                - VALUE_TOL
            ):
                raise AssertionError(
                    f"{parcel_uid}: clean NDVI below "
                    f"{NDVI_MIN}."
                )

            if finite_clean.max() > (
                NDVI_MAX
                + VALUE_TOL
            ):
                raise AssertionError(
                    f"{parcel_uid}: clean NDVI above "
                    f"{NDVI_MAX}."
                )

            x = parcel[
                "x"
            ].to_numpy()
            y = parcel[
                "y"
            ].to_numpy()

            token = safe_token(
                case_uid
            )

            clean_path = (
                paths[
                    "clean_dir"
                ]
                / f"clean_{token}.npz"
            )

            reference_path = (
                paths[
                    "reference_dir"
                ]
                / f"reference_{token}.npz"
            )

            injected_path = (
                paths[
                    "injected_dir"
                ]
                / f"injected_{token}.npz"
            )

            for output_path in (
                clean_path,
                reference_path,
                injected_path,
            ):
                if output_path.exists():
                    raise FileExistsError(
                        output_path
                    )

            save_clean_npz(
                output_path=clean_path,
                row=row,
                ndvi_clean=ndvi_clean,
                valid_mask=valid_mask,
                x=x,
                y=y,
                center_mask=center_mask,
                boundary_mask=boundary_mask,
                selected_times=selected_times,
            )

            clean_sha256 = sha256_file(
                clean_path
            )

            clean_center_values = (
                ndvi_clean[
                    center_mask,
                    :,
                ]
            )

            clean_center_curve = (
                nanmedian_axis0(
                    clean_center_values
                )
            )

            target_center_valid_count = (
                np.isfinite(
                    clean_center_values
                )
                .sum(axis=0)
                .astype(np.int32)
            )

            target_stage4_rows = center[
                center[
                    "year"
                ].astype(str).eq(
                    year
                )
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
                target_stage4_rows
            ) != 1:
                raise AssertionError(
                    f"{parcel_uid}: Stage-4 target rows="
                    f"{len(target_stage4_rows)}."
                )

            target_stage4 = (
                target_stage4_rows
                .iloc[0]
            )

            if int(
                target_stage4[
                    "crop_label"
                ]
            ) != crop_label:
                raise AssertionError(
                    f"{parcel_uid}: Stage-4 crop mismatch."
                )

            stage4_curve = (
                target_stage4[
                    selected_times
                ]
                .to_numpy(
                    dtype=np.float64,
                    copy=True,
                )
            )

            finite_pattern_differs = (
                np.isfinite(
                    clean_center_curve
                )
                != np.isfinite(
                    stage4_curve
                )
            )

            if finite_pattern_differs.any():
                raise AssertionError(
                    f"{parcel_uid}: Stage-3/Stage-4 "
                    "finite masks differ."
                )

            finite_curve = (
                np.isfinite(
                    clean_center_curve
                )
                & np.isfinite(
                    stage4_curve
                )
            )

            if not finite_curve.any():
                raise AssertionError(
                    f"{parcel_uid}: no finite center curve."
                )

            curve_difference = np.abs(
                clean_center_curve[
                    finite_curve
                ]
                - stage4_curve[
                    finite_curve
                ]
            )

            maximum_curve_difference = float(
                curve_difference.max()
            )

            mean_curve_difference = float(
                curve_difference.mean()
            )

            if not np.allclose(
                clean_center_curve,
                stage4_curve,
                rtol=CURVE_RTOL,
                atol=CURVE_ATOL,
                equal_nan=True,
            ):
                raise AssertionError(
                    f"{parcel_uid}: Stage-3/Stage-4 curve "
                    f"mismatch; max={maximum_curve_difference}."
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

            reference_total_count = int(
                len(
                    reference_group
                )
            )

            expected_reference_count = int(
                row[
                    "reference_parcel_count"
                ]
            )

            if (
                reference_total_count
                != expected_reference_count
            ):
                raise AssertionError(
                    f"{parcel_uid}: reference count "
                    f"{reference_total_count} != "
                    f"{expected_reference_count}."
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

            # Variable-time patches can leave some non-event time columns
            # without enough same-crop references. That is valid and is
            # represented by NaN reference statistics. The frozen injected
            # event itself must still have finite, positive and sufficiently
            # supported reference statistics; this is checked below after
            # the event indices are reconstructed.
            if not (
                reference_median.shape
                == reference_mad.shape
                == reference_sigma.shape
                == reference_valid_count.shape
                == (case_time_count,)
            ):
                raise AssertionError(
                    f"{parcel_uid}: reference array shape mismatch."
                )

            save_reference_npz(
                output_path=reference_path,
                row=row,
                selected_times=selected_times,
                clean_curve=clean_center_curve,
                stage4_curve=stage4_curve,
                target_valid_count=(
                    target_center_valid_count
                ),
                reference_median=(
                    reference_median
                ),
                reference_mad=(
                    reference_mad
                ),
                reference_sigma=(
                    reference_sigma
                ),
                reference_valid_count=(
                    reference_valid_count
                ),
                reference_total_count=(
                    reference_total_count
                ),
            )

            reference_sha256 = (
                sha256_file(
                    reference_path
                )
            )

            # ----------------------------------------------------------
            # Frozen injection.
            # ----------------------------------------------------------
            ndvi_injected = (
                ndvi_clean.copy()
            )

            injection_intended_mask = (
                np.zeros_like(
                    valid_mask,
                    dtype=bool,
                )
            )

            actual_change_mask = (
                np.zeros_like(
                    valid_mask,
                    dtype=bool,
                )
            )

            floor_clipped_mask = (
                np.zeros_like(
                    valid_mask,
                    dtype=bool,
                )
            )

            phenological_pixel_gt = (
                np.zeros_like(
                    valid_mask,
                    dtype=bool,
                )
            )

            injection_time_gt = (
                np.zeros(
                    case_time_count,
                    dtype=bool,
                )
            )

            parcel_time_gt = (
                np.zeros(
                    case_time_count,
                    dtype=bool,
                )
            )

            target_region = str(
                row[
                    "target_region"
                ]
            )

            desired_stage = str(
                row[
                    "event_stage"
                ]
            )

            event_start_index = int(
                row[
                    "event_start_index"
                ]
            )

            event_end_index = int(
                row[
                    "event_end_index"
                ]
            )

            severity_sigma = (
                float(
                    row[
                        "severity_sigma"
                    ]
                )
                if case_type
                in INJECTED_CASE_TYPES
                else np.nan
            )

            duration = int(
                row[
                    "duration_valid_times"
                ]
            )

            spatial_coverage = (
                float(
                    row[
                        "spatial_coverage"
                    ]
                )
                if case_type
                in INJECTED_CASE_TYPES
                else np.nan
            )

            window_tier = str(
                row[
                    "window_tier"
                ]
            )

            window_tier_index = int(
                row[
                    "window_tier_index"
                ]
            )

            actual_stage = ""

            event_indices = np.asarray(
                [],
                dtype=np.int32,
            )

            intended_counts: list[
                int
            ] = []
            clipped_counts: list[
                int
            ] = []
            clipped_ratios: list[
                float
            ] = []

            outside_target_change_count = 0

            if case_type in (
                INJECTED_CASE_TYPES
            ):
                if not bool(
                    row[
                        "window_verified_primary_clip_safe"
                    ]
                ):
                    raise AssertionError(
                        f"{parcel_uid}: frozen window is "
                        "not primary clip-safe."
                    )

                event_indices = np.arange(
                    event_start_index,
                    event_end_index + 1,
                    dtype=np.int32,
                )

                if len(
                    event_indices
                ) != duration:
                    raise AssertionError(
                        f"{parcel_uid}: event duration mismatch."
                    )

                if (
                    event_start_index < 0
                    or event_end_index
                    >= case_time_count
                ):
                    raise AssertionError(
                        f"{parcel_uid}: event indices out of range."
                    )

                if (
                    reference_valid_count[event_indices]
                    < MIN_REFERENCE_VALID_COUNT
                ).any():
                    raise AssertionError(
                        f"{parcel_uid}: insufficient reference support "
                        "inside the frozen event window."
                    )

                if not (
                    np.isfinite(reference_median[event_indices]).all()
                    and np.isfinite(reference_mad[event_indices]).all()
                    and np.isfinite(reference_sigma[event_indices]).all()
                    and (reference_sigma[event_indices] > 0).all()
                ):
                    raise AssertionError(
                        f"{parcel_uid}: invalid reference statistics "
                        "inside the frozen event window."
                    )

                actual_stage = stage_of_window(
                    event_start_index,
                    duration,
                    case_time_count,
                )

                if actual_stage != desired_stage:
                    raise AssertionError(
                        f"{parcel_uid}: event stage "
                        f"{actual_stage} != {desired_stage}."
                    )

                expected_indices = (
                    parse_pipe_ints(
                        row[
                            "event_time_indices_zero_based"
                        ]
                    )
                )

                if expected_indices != (
                    event_indices.tolist()
                ):
                    raise AssertionError(
                        f"{parcel_uid}: event index plan mismatch."
                    )

                expected_time_columns = (
                    str(
                        row[
                            "event_time_columns"
                        ]
                    ).split("|")
                )

                actual_time_columns = [
                    selected_times[
                        index
                    ]
                    for index in (
                        event_indices
                    )
                ]

                if expected_time_columns != (
                    actual_time_columns
                ):
                    raise AssertionError(
                        f"{parcel_uid}: event time-column plan mismatch."
                    )

                if (
                    str(
                        row[
                            "event_start_time_column"
                        ]
                    )
                    != actual_time_columns[0]
                ):
                    raise AssertionError(
                        f"{parcel_uid}: event start column mismatch."
                    )

                if (
                    str(
                        row[
                            "event_end_time_column"
                        ]
                    )
                    != actual_time_columns[-1]
                ):
                    raise AssertionError(
                        f"{parcel_uid}: event end column mismatch."
                    )

                if case_type == (
                    "core_level_shift"
                ):
                    if target_region != "center":
                        raise AssertionError(
                            f"{parcel_uid}: core target is not center."
                        )

                    target_mask = (
                        center_mask
                    )

                else:
                    if target_region != "boundary":
                        raise AssertionError(
                            f"{parcel_uid}: boundary target is not boundary."
                        )

                    target_mask = (
                        boundary_mask
                    )

                injection_time_gt[
                    event_indices
                ] = True

                if case_type == (
                    "core_level_shift"
                ):
                    parcel_time_gt[
                        event_indices
                    ] = True

                for time_index in (
                    event_indices
                ):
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
                            f"{parcel_uid}: no valid intended "
                            f"pixels at {selected_times[time_index]}."
                        )

                    shift = (
                        severity_sigma
                        * reference_sigma[
                            time_index
                        ]
                    )

                    if (
                        not np.isfinite(
                            shift
                        )
                        or shift <= 0
                    ):
                        raise AssertionError(
                            f"{parcel_uid}: invalid event shift "
                            f"{shift} at {selected_times[time_index]}."
                        )

                    before = ndvi_clean[
                        intended,
                        time_index,
                    ]

                    raw_after = (
                        before
                        - shift
                    )

                    clipped = (
                        raw_after
                        < NDVI_MIN
                    )

                    after = np.clip(
                        raw_after,
                        NDVI_MIN,
                        NDVI_MAX,
                    )

                    ndvi_injected[
                        intended,
                        time_index,
                    ] = after

                    injection_intended_mask[
                        intended,
                        time_index,
                    ] = True

                    intended_indices = (
                        np.flatnonzero(
                            intended
                        )
                    )

                    changed = (
                        np.abs(
                            after
                            - before
                        )
                        > CHANGE_TOLERANCE
                    )

                    actual_change_mask[
                        intended_indices[
                            changed
                        ],
                        time_index,
                    ] = True

                    floor_clipped_mask[
                        intended_indices[
                            clipped
                        ],
                        time_index,
                    ] = True

                    if case_type == (
                        "core_level_shift"
                    ):
                        phenological_pixel_gt[
                            intended,
                            time_index,
                        ] = True

                    clipped_count = int(
                        clipped.sum()
                    )

                    intended_counts.append(
                        intended_count
                    )

                    clipped_counts.append(
                        clipped_count
                    )

                    clipped_ratios.append(
                        clipped_count
                        / intended_count
                    )

                if case_type == (
                    "core_level_shift"
                ):
                    outside_target_change_count = int(
                        actual_change_mask[
                            boundary_mask,
                            :,
                        ].sum()
                    )

                    if (
                        outside_target_change_count
                        != 0
                    ):
                        raise AssertionError(
                            f"{parcel_uid}: core injection "
                            "changed boundary pixels."
                        )

                    if not np.array_equal(
                        parcel_time_gt,
                        injection_time_gt,
                    ):
                        raise AssertionError(
                            f"{parcel_uid}: core parcel-time "
                            "ground truth mismatch."
                        )

                else:
                    outside_target_change_count = int(
                        actual_change_mask[
                            center_mask,
                            :,
                        ].sum()
                    )

                    if (
                        outside_target_change_count
                        != 0
                    ):
                        raise AssertionError(
                            f"{parcel_uid}: boundary injection "
                            "changed center pixels."
                        )

                    if parcel_time_gt.any():
                        raise AssertionError(
                            f"{parcel_uid}: boundary case has "
                            "positive parcel-time ground truth."
                        )

                    if phenological_pixel_gt.any():
                        raise AssertionError(
                            f"{parcel_uid}: boundary case has "
                            "positive phenological pixel ground truth."
                        )

            else:
                if target_region:
                    raise AssertionError(
                        f"{parcel_uid}: clean control has target region."
                    )

                if desired_stage:
                    raise AssertionError(
                        f"{parcel_uid}: clean control has event stage."
                    )

                if (
                    event_start_index != -1
                    or event_end_index != -1
                    or duration != 0
                ):
                    raise AssertionError(
                        f"{parcel_uid}: clean-control event plan "
                        "is not empty."
                    )

                if not np.array_equal(
                    ndvi_injected,
                    ndvi_clean,
                    equal_nan=True,
                ):
                    raise AssertionError(
                        f"{parcel_uid}: clean control changed."
                    )

            invalid_mask = ~valid_mask

            if not np.array_equal(
                np.isnan(
                    ndvi_injected[
                        invalid_mask
                    ]
                ),
                np.isnan(
                    ndvi_clean[
                        invalid_mask
                    ]
                ),
            ):
                raise AssertionError(
                    f"{parcel_uid}: invalid-observation mask changed."
                )

            finite_injected = ndvi_injected[
                np.isfinite(
                    ndvi_injected
                )
            ]

            if finite_injected.size == 0:
                raise AssertionError(
                    f"{parcel_uid}: no finite injected NDVI."
                )

            if finite_injected.min() < (
                NDVI_MIN
                - VALUE_TOL
            ):
                raise AssertionError(
                    f"{parcel_uid}: injected NDVI below "
                    f"{NDVI_MIN}."
                )

            if finite_injected.max() > (
                NDVI_MAX
                + VALUE_TOL
            ):
                raise AssertionError(
                    f"{parcel_uid}: injected NDVI above "
                    f"{NDVI_MAX}."
                )

            intended_observation_count = int(
                injection_intended_mask.sum()
            )

            actual_changed_observation_count = int(
                actual_change_mask.sum()
            )

            floor_clipped_observation_count = int(
                floor_clipped_mask.sum()
            )

            phenological_pixel_gt_count = int(
                phenological_pixel_gt.sum()
            )

            if case_type in (
                INJECTED_CASE_TYPES
            ):
                if intended_observation_count != int(
                    row[
                        "intended_observation_count"
                    ]
                ):
                    raise AssertionError(
                        f"{parcel_uid}: intended count differs "
                        "from frozen plan."
                    )

                if floor_clipped_observation_count != int(
                    row[
                        "floor_clipped_observation_count"
                    ]
                ):
                    raise AssertionError(
                        f"{parcel_uid}: floor-clipped count differs "
                        "from frozen plan."
                    )

                case_clip_ratio = (
                    floor_clipped_observation_count
                    / intended_observation_count
                )

                max_time_clip_ratio = float(
                    max(
                        clipped_ratios
                    )
                )

                mean_time_clip_ratio = float(
                    np.mean(
                        clipped_ratios
                    )
                )

                if not np.isclose(
                    case_clip_ratio,
                    float(
                        row[
                            "case_clip_ratio"
                        ]
                    ),
                    rtol=0.0,
                    atol=PLAN_RATIO_ATOL,
                ):
                    raise AssertionError(
                        f"{parcel_uid}: case clip ratio differs "
                        "from frozen plan."
                    )

                if not np.isclose(
                    max_time_clip_ratio,
                    float(
                        row[
                            "max_time_clip_ratio"
                        ]
                    ),
                    rtol=0.0,
                    atol=PLAN_RATIO_ATOL,
                ):
                    raise AssertionError(
                        f"{parcel_uid}: maximum time clip ratio "
                        "differs from frozen plan."
                    )

                if intended_counts != parse_pipe_ints(
                    row[
                        "per_time_intended_counts"
                    ]
                ):
                    raise AssertionError(
                        f"{parcel_uid}: per-time intended counts "
                        "differ from frozen plan."
                    )

                if clipped_counts != parse_pipe_ints(
                    row[
                        "per_time_clipped_counts"
                    ]
                ):
                    raise AssertionError(
                        f"{parcel_uid}: per-time clipped counts "
                        "differ from frozen plan."
                    )

                expected_ratios = (
                    parse_pipe_floats(
                        row[
                            "per_time_clip_ratios"
                        ]
                    )
                )

                if not np.allclose(
                    np.asarray(
                        clipped_ratios,
                        dtype=np.float64,
                    ),
                    np.asarray(
                        expected_ratios,
                        dtype=np.float64,
                    ),
                    rtol=0.0,
                    atol=1e-9,
                ):
                    raise AssertionError(
                        f"{parcel_uid}: per-time clip ratios "
                        "differ from frozen plan."
                    )

                if (
                    case_clip_ratio
                    > MAX_CASE_CLIP_RATIO
                    + PLAN_RATIO_ATOL
                ):
                    raise AssertionError(
                        f"{parcel_uid}: case clipping exceeds limit."
                    )

                if (
                    max_time_clip_ratio
                    > MAX_TIME_CLIP_RATIO
                    + PLAN_RATIO_ATOL
                ):
                    raise AssertionError(
                        f"{parcel_uid}: per-time clipping exceeds limit."
                    )

            else:
                case_clip_ratio = np.nan
                max_time_clip_ratio = np.nan
                mean_time_clip_ratio = np.nan

                if (
                    injection_intended_mask.any()
                    or actual_change_mask.any()
                    or floor_clipped_mask.any()
                    or phenological_pixel_gt.any()
                    or injection_time_gt.any()
                    or parcel_time_gt.any()
                ):
                    raise AssertionError(
                        f"{parcel_uid}: clean-control masks "
                        "are not all zero."
                    )

            clean_center_curve_for_index = (
                nanmedian_axis0(
                    ndvi_clean[
                        center_mask,
                        :,
                    ]
                )
            )

            injected_center_curve = (
                nanmedian_axis0(
                    ndvi_injected[
                        center_mask,
                        :,
                    ]
                )
            )

            clean_boundary_curve = (
                nanmedian_axis0(
                    ndvi_clean[
                        boundary_mask,
                        :,
                    ]
                )
            )

            injected_boundary_curve = (
                nanmedian_axis0(
                    ndvi_injected[
                        boundary_mask,
                        :,
                    ]
                )
            )

            np.savez_compressed(
                injected_path,
                ndvi_injected=(
                    ndvi_injected.astype(
                        np.float32,
                        copy=False,
                    )
                ),
                valid_mask=valid_mask.astype(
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
                    selected_times,
                    dtype="U16",
                ),
                injection_intended_mask=(
                    injection_intended_mask.astype(
                        np.bool_,
                        copy=False,
                    )
                ),
                actual_change_mask=(
                    actual_change_mask.astype(
                        np.bool_,
                        copy=False,
                    )
                ),
                floor_clipped_mask=(
                    floor_clipped_mask.astype(
                        np.bool_,
                        copy=False,
                    )
                ),
                phenological_pixel_gt=(
                    phenological_pixel_gt.astype(
                        np.bool_,
                        copy=False,
                    )
                ),
                injection_time_gt=(
                    injection_time_gt.astype(
                        np.bool_,
                        copy=False,
                    )
                ),
                parcel_time_gt=(
                    parcel_time_gt.astype(
                        np.bool_,
                        copy=False,
                    )
                ),
                target_clean_center_curve=(
                    clean_center_curve.astype(
                        np.float32,
                        copy=False,
                    )
                ),
                reference_median=(
                    reference_median.astype(
                        np.float32,
                        copy=False,
                    )
                ),
                reference_sigma_raw=(
                    reference_sigma.astype(
                        np.float32,
                        copy=False,
                    )
                ),
                reference_valid_count=(
                    reference_valid_count.astype(
                        np.int32,
                        copy=False,
                    )
                ),
                year=np.asarray(
                    year,
                    dtype="U8",
                ),
                region=np.asarray(
                    region,
                    dtype="U8",
                ),
                source_file=np.asarray(
                    file_name,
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
                case_type=np.asarray(
                    case_type,
                    dtype="U64",
                ),
                pilot_case_type=np.asarray(
                    case_type,
                    dtype="U64",
                ),
                target_region=np.asarray(
                    target_region,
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
                spatial_coverage=np.asarray(
                    spatial_coverage,
                    dtype=np.float64,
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
                case_clip_ratio=np.asarray(
                    case_clip_ratio,
                    dtype=np.float64,
                ),
                max_time_clip_ratio=np.asarray(
                    max_time_clip_ratio,
                    dtype=np.float64,
                ),
                floor_clipped_observation_count=np.asarray(
                    floor_clipped_observation_count,
                    dtype=np.int64,
                ),
                intended_observation_count=np.asarray(
                    intended_observation_count,
                    dtype=np.int64,
                ),
                phenological_event_gt=np.asarray(
                    case_type
                    == "core_level_shift",
                    dtype=np.bool_,
                ),
                boundary_artifact_control=np.asarray(
                    case_type
                    == "boundary_only",
                    dtype=np.bool_,
                ),
                clean_negative_control=np.asarray(
                    case_type
                    == "clean_control",
                    dtype=np.bool_,
                ),
                clean_case_sha256=np.asarray(
                    clean_sha256,
                    dtype="U64",
                ),
                reference_sha256=np.asarray(
                    reference_sha256,
                    dtype="U64",
                ),
                benchmark_version=np.asarray(
                    GENERATION_VERSION,
                    dtype="U64",
                ),
            )

            injected_sha256 = (
                sha256_file(
                    injected_path
                )
            )

            positive_sigma = (
                reference_sigma[
                    reference_sigma > 0
                ]
            )

            zero_sigma_time_count = int(
                (
                    reference_sigma == 0
                ).sum()
            )

            clean_rows.append(
                {
                    "year": year,
                    "region": region,
                    "experiment_id": (
                        unit_name
                    ),
                    "file": file_name,
                    "parcel_id": parcel_id,
                    "crop_label": crop_label,
                    "parcel_uid": parcel_uid,
                    "case_uid": case_uid,
                    "case_type": case_type,
                    "pilot_case_type": case_type,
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
                        case_time_count
                    ),
                    "valid_observation_count": int(
                        valid_mask.sum()
                    ),
                    "clean_ndvi_min": float(
                        finite_clean.min()
                    ),
                    "clean_ndvi_max": float(
                        finite_clean.max()
                    ),
                    "source_stage3_path": str(
                        source_path.resolve()
                    ),
                    "clean_case_file": (
                        clean_path.name
                    ),
                    "clean_case_relpath": str(
                        clean_path.relative_to(
                            PROJECT_ROOT
                        )
                    ),
                    "clean_case_path": str(
                        clean_path.resolve()
                    ),
                    "clean_case_sha256": (
                        clean_sha256
                    ),
                }
            )

            reference_rows.append(
                {
                    "year": year,
                    "region": region,
                    "experiment_id": (
                        unit_name
                    ),
                    "file": file_name,
                    "parcel_id": parcel_id,
                    "crop_label": crop_label,
                    "parcel_uid": parcel_uid,
                    "case_uid": case_uid,
                    "case_type": case_type,
                    "pilot_case_type": case_type,
                    "time_count": int(
                        case_time_count
                    ),
                    "clean_case_path": str(
                        clean_path.resolve()
                    ),
                    "clean_case_sha256": (
                        clean_sha256
                    ),
                    "reference_file": (
                        reference_path.name
                    ),
                    "reference_relpath": str(
                        reference_path.relative_to(
                            PROJECT_ROOT
                        )
                    ),
                    "reference_path": str(
                        reference_path.resolve()
                    ),
                    "reference_sha256": (
                        reference_sha256
                    ),
                    "source_stage4_center_path": str(
                        center_path.resolve()
                    ),
                    "source_stage4_center_sha256": (
                        stage4_sha256
                    ),
                    "reference_mode": (
                        "leave_one_out_crop_core"
                    ),
                    "reference_total_count": int(
                        reference_total_count
                    ),
                    "expected_reference_total_count": int(
                        expected_reference_count
                    ),
                    "reference_count_match": True,
                    "minimum_reference_valid_count": int(
                        reference_valid_count.min()
                    ),
                    "maximum_reference_valid_count": int(
                        reference_valid_count.max()
                    ),
                    "zero_sigma_time_count": (
                        zero_sigma_time_count
                    ),
                    "minimum_positive_sigma": (
                        float(
                            positive_sigma.min()
                        )
                        if positive_sigma.size
                        else np.nan
                    ),
                    "median_sigma": float(
                        np.nanmedian(
                            reference_sigma
                        )
                    ),
                    "maximum_sigma": float(
                        np.nanmax(reference_sigma)
                    ),
                    "target_curve_max_abs_diff": (
                        maximum_curve_difference
                    ),
                    "target_curve_mean_abs_diff": (
                        mean_curve_difference
                    ),
                    "target_curve_match": True,
                }
            )

            event_start_time_column = (
                selected_times[
                    event_start_index
                ]
                if event_start_index >= 0
                else ""
            )

            event_end_time_column = (
                selected_times[
                    event_end_index
                ]
                if event_end_index >= 0
                else ""
            )

            event_shifts = (
                severity_sigma
                * reference_sigma[
                    event_indices
                ]
                if event_indices.size
                else np.asarray(
                    [],
                    dtype=np.float64,
                )
            )

            case_rows.append(
                {
                    "year": year,
                    "region": region,
                    "experiment_id": (
                        unit_name
                    ),
                    "file": file_name,
                    "parcel_id": parcel_id,
                    "crop_label": crop_label,
                    "parcel_uid": parcel_uid,
                    "case_uid": case_uid,
                    "case_type": case_type,
                    "pilot_case_type": case_type,
                    "target_region": (
                        target_region
                    ),
                    "severity_sigma": (
                        severity_sigma
                    ),
                    "duration_valid_times": (
                        duration
                    ),
                    "spatial_coverage": (
                        spatial_coverage
                    ),
                    "desired_event_stage": (
                        desired_stage
                    ),
                    "actual_event_stage": (
                        actual_stage
                    ),
                    "window_tier": (
                        window_tier
                    ),
                    "window_tier_index": (
                        window_tier_index
                    ),
                    "window_actual_max_abs_z": float(
                        row[
                            "window_actual_max_abs_z"
                        ]
                    )
                    if case_type
                    in INJECTED_CASE_TYPES
                    else np.nan,
                    "primary_window_count": int(
                        row[
                            "primary_window_count"
                        ]
                    )
                    if case_type
                    in INJECTED_CASE_TYPES
                    else 0,
                    "event_start_index": (
                        event_start_index
                    ),
                    "event_end_index": (
                        event_end_index
                    ),
                    "event_start_time_column": (
                        event_start_time_column
                    ),
                    "event_end_time_column": (
                        event_end_time_column
                    ),
                    "phenological_event_gt": (
                        case_type
                        == "core_level_shift"
                    ),
                    "boundary_artifact_control": (
                        case_type
                        == "boundary_only"
                    ),
                    "clean_negative_control": (
                        case_type
                        == "clean_control"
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
                        case_time_count
                    ),
                    "reference_total_count": int(
                        reference_total_count
                    ),
                    "minimum_reference_valid_count": int(
                        reference_valid_count.min()
                    ),
                    "minimum_event_shift": (
                        float(
                            event_shifts.min()
                        )
                        if event_shifts.size
                        else np.nan
                    ),
                    "median_event_shift": (
                        float(
                            np.median(
                                event_shifts
                            )
                        )
                        if event_shifts.size
                        else np.nan
                    ),
                    "maximum_event_shift": (
                        float(
                            event_shifts.max()
                        )
                        if event_shifts.size
                        else np.nan
                    ),
                    "intended_injection_observation_count": (
                        intended_observation_count
                    ),
                    "actual_changed_observation_count": (
                        actual_changed_observation_count
                    ),
                    "floor_clipped_observation_count": (
                        floor_clipped_observation_count
                    ),
                    "unchanged_intended_observation_count": int(
                        intended_observation_count
                        - actual_changed_observation_count
                    ),
                    "case_clip_ratio": (
                        case_clip_ratio
                    ),
                    "max_time_clip_ratio": (
                        max_time_clip_ratio
                    ),
                    "mean_time_clip_ratio": (
                        mean_time_clip_ratio
                    ),
                    "phenological_pixel_gt_count": (
                        phenological_pixel_gt_count
                    ),
                    "outside_target_change_count": (
                        outside_target_change_count
                    ),
                    "clean_case_path": str(
                        clean_path.resolve()
                    ),
                    "clean_case_sha256": (
                        clean_sha256
                    ),
                    "reference_path": str(
                        reference_path.resolve()
                    ),
                    "reference_sha256": (
                        reference_sha256
                    ),
                    "injected_case_file": (
                        injected_path.name
                    ),
                    "injected_case_relpath": str(
                        injected_path.relative_to(
                            PROJECT_ROOT
                        )
                    ),
                    "injected_case_path": str(
                        injected_path.resolve()
                    ),
                    "injected_case_sha256": (
                        injected_sha256
                    ),
                    "injected_ndvi_min": float(
                        finite_injected.min()
                    ),
                    "injected_ndvi_max": float(
                        finite_injected.max()
                    ),
                }
            )

            for (
                time_index,
                time_column,
            ) in enumerate(
                selected_times
            ):
                time_rows.append(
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
                        "case_uid": (
                            case_uid
                        ),
                        "case_type": (
                            case_type
                        ),
                        "pilot_case_type": (
                            case_type
                        ),
                        "t_index_zero_based": (
                            time_index
                        ),
                        "t_index_one_based": (
                            time_index + 1
                        ),
                        "time_column": str(
                            time_column
                        ),
                        "injection_time_gt": bool(
                            injection_time_gt[
                                time_index
                            ]
                        ),
                        "parcel_time_gt": bool(
                            parcel_time_gt[
                                time_index
                            ]
                        ),
                        "phenological_event_gt": bool(
                            case_type
                            == "core_level_shift"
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
                        "clean_center_median": (
                            float(
                                clean_center_curve_for_index[
                                    time_index
                                ]
                            )
                            if np.isfinite(
                                clean_center_curve_for_index[
                                    time_index
                                ]
                            )
                            else np.nan
                        ),
                        "injected_center_median": (
                            float(
                                injected_center_curve[
                                    time_index
                                ]
                            )
                            if np.isfinite(
                                injected_center_curve[
                                    time_index
                                ]
                            )
                            else np.nan
                        ),
                        "clean_boundary_median": (
                            float(
                                clean_boundary_curve[
                                    time_index
                                ]
                            )
                            if np.isfinite(
                                clean_boundary_curve[
                                    time_index
                                ]
                            )
                            else np.nan
                        ),
                        "injected_boundary_median": (
                            float(
                                injected_boundary_curve[
                                    time_index
                                ]
                            )
                            if np.isfinite(
                                injected_boundary_curve[
                                    time_index
                                ]
                            )
                            else np.nan
                        ),
                        "reference_median": float(
                            reference_median[
                                time_index
                            ]
                        ),
                        "reference_sigma_raw": float(
                            reference_sigma[
                                time_index
                            ]
                        ),
                        "reference_valid_count": int(
                            reference_valid_count[
                                time_index
                            ]
                        ),
                    }
                )

            event_rows.append(
                {
                    "year": year,
                    "region": region,
                    "experiment_id": (
                        unit_name
                    ),
                    "file": file_name,
                    "parcel_id": parcel_id,
                    "crop_label": crop_label,
                    "parcel_uid": parcel_uid,
                    "case_uid": case_uid,
                    "event_id": (
                        f"{case_uid}|event1"
                        if case_type
                        in INJECTED_CASE_TYPES
                        else ""
                    ),
                    "case_type": case_type,
                    "pilot_case_type": (
                        case_type
                    ),
                    "injection_event_present": bool(
                        case_type
                        in INJECTED_CASE_TYPES
                    ),
                    "phenological_event_gt": bool(
                        case_type
                        == "core_level_shift"
                    ),
                    "boundary_artifact_control": bool(
                        case_type
                        == "boundary_only"
                    ),
                    "clean_negative_control": bool(
                        case_type
                        == "clean_control"
                    ),
                    "target_region": (
                        target_region
                    ),
                    "severity_sigma": (
                        severity_sigma
                    ),
                    "duration_valid_times": (
                        duration
                    ),
                    "event_start_index": (
                        event_start_index
                    ),
                    "event_end_index": (
                        event_end_index
                    ),
                    "event_start_time_column": (
                        event_start_time_column
                    ),
                    "event_end_time_column": (
                        event_end_time_column
                    ),
                    "desired_event_stage": (
                        desired_stage
                    ),
                    "actual_event_stage": (
                        actual_stage
                    ),
                    "window_tier": (
                        window_tier
                    ),
                    "case_clip_ratio": (
                        case_clip_ratio
                    ),
                    "max_time_clip_ratio": (
                        max_time_clip_ratio
                    ),
                }
            )

            print(
                f"[{unit_name}] "
                f"[{processed:03d}/"
                f"{EXPECTED_CASES_PER_UNIT}] "
                f"{case_type:16s} "
                f"stage={actual_stage or '-':6s} "
                f"clip="
                f"{case_clip_ratio:.4f}"
                if np.isfinite(
                    case_clip_ratio
                )
                else (
                    f"[{unit_name}] "
                    f"[{processed:03d}/"
                    f"{EXPECTED_CASES_PER_UNIT}] "
                    f"{case_type:16s} "
                    "stage=-      clip=-"
                )
            )

        del chunk
        gc.collect()

    clean_index = pd.DataFrame(
        clean_rows
    )

    reference_index = pd.DataFrame(
        reference_rows
    )

    case_index = pd.DataFrame(
        case_rows
    )

    time_gt = pd.DataFrame(
        time_rows
    )

    event_gt = pd.DataFrame(
        event_rows
    )

    if not (
        len(clean_index)
        == len(reference_index)
        == len(case_index)
        == len(event_gt)
        == EXPECTED_CASES_PER_UNIT
    ):
        raise AssertionError(
            f"{unit_name}: unit case-table row counts differ."
        )

    if len(time_gt) != int(
        case_index[
            "time_count"
        ].sum()
    ):
        raise AssertionError(
            f"{unit_name}: parcel-time row accounting failed."
        )

    for frame, key, label in (
        (
            clean_index,
            "case_uid",
            "clean index",
        ),
        (
            reference_index,
            "case_uid",
            "reference index",
        ),
        (
            case_index,
            "case_uid",
            "case index",
        ),
        (
            event_gt,
            "case_uid",
            "event GT",
        ),
    ):
        if frame[
            key
        ].duplicated().any():
            raise AssertionError(
                f"{unit_name}: duplicate {label} {key}."
            )

    if time_gt[
        [
            "case_uid",
            "t_index_zero_based",
        ]
    ].duplicated().any():
        raise AssertionError(
            f"{unit_name}: duplicate parcel-time keys."
        )

    unit_summary = (
        case_index.groupby(
            [
                "year",
                "region",
                "experiment_id",
                "case_type",
            ],
            as_index=False,
        )
        .agg(
            case_count=(
                "case_uid",
                "size",
            ),
            total_time_rows=(
                "time_count",
                "sum",
            ),
            intended_injection_observations=(
                "intended_injection_observation_count",
                "sum",
            ),
            actual_changed_observations=(
                "actual_changed_observation_count",
                "sum",
            ),
            floor_clipped_observations=(
                "floor_clipped_observation_count",
                "sum",
            ),
            maximum_case_clip_ratio=(
                "case_clip_ratio",
                "max",
            ),
            maximum_time_clip_ratio=(
                "max_time_clip_ratio",
                "max",
            ),
            minimum_reference_total_count=(
                "reference_total_count",
                "min",
            ),
            minimum_reference_valid_count=(
                "minimum_reference_valid_count",
                "min",
            ),
            maximum_outside_target_change_count=(
                "outside_target_change_count",
                "max",
            ),
        )
    )

    save_table(
        clean_index,
        paths[
            "clean_index"
        ],
        paths[
            "clean_index"
        ].with_suffix(
            ".csv"
        ),
    )

    save_table(
        reference_index,
        paths[
            "reference_index"
        ],
        paths[
            "reference_index"
        ].with_suffix(
            ".csv"
        ),
    )

    save_table(
        case_index,
        paths[
            "case_index"
        ],
        paths[
            "case_index"
        ].with_suffix(
            ".csv"
        ),
    )

    save_table(
        time_gt,
        paths[
            "time_gt"
        ],
        paths[
            "time_gt"
        ].with_suffix(
            ".csv"
        ),
    )

    save_table(
        event_gt,
        paths[
            "event_gt"
        ],
        paths[
            "event_gt"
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
        "assignment_sha256": (
            assignment_sha256
        ),
        "assignment_rows": int(
            len(unit_assignment)
        ),
        "clean_rows": int(
            len(clean_index)
        ),
        "reference_rows": int(
            len(reference_index)
        ),
        "case_rows": int(
            len(case_index)
        ),
        "time_rows": int(
            len(time_gt)
        ),
        "event_rows": int(
            len(event_gt)
        ),
        "source_stage4_center": {
            "path": str(
                center_path.resolve()
            ),
            "sha256": (
                stage4_sha256
            ),
        },
        "counts": {
            key: int(value)
            for key, value in (
                case_index[
                    "case_type"
                ]
                .value_counts()
                .to_dict()
                .items()
            )
        },
        "output_hashes": {
            "clean_index": sha256_file(
                paths[
                    "clean_index"
                ]
            ),
            "reference_index": sha256_file(
                paths[
                    "reference_index"
                ]
            ),
            "case_index": sha256_file(
                paths[
                    "case_index"
                ]
            ),
            "time_gt": sha256_file(
                paths[
                    "time_gt"
                ]
            ),
            "event_gt": sha256_file(
                paths[
                    "event_gt"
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
        f"[{unit_name}] UNIT GENERATION CHECKPOINT PASSED"
    )

    return (
        clean_index,
        reference_index,
        case_index,
        time_gt,
        event_gt,
        unit_summary,
        unit_manifest,
    )


# =============================================================================
# Main aggregation
# =============================================================================
def main() -> None:
    print("=" * 120)
    print("STAGE 15E — GENERATE FULL 576-CASE BENCHMARK")
    print("=" * 120)
    print(f"Project root       : {PROJECT_ROOT}")
    print(f"Assignment         : {ASSIGNMENT_PATH}")
    print(f"Output directory   : {OUT_DIR}")
    print(f"Expected cases     : {EXPECTED_CASES}")
    print(
        "Clip criterion     : "
        f"case <= {MAX_CASE_CLIP_RATIO:.0%}, "
        f"each event time <= "
        f"{MAX_TIME_CLIP_RATIO:.0%}"
    )
    print(f"Force final        : {FORCE_FINAL}")
    print(f"Force units        : {sorted(FORCE_UNITS)}")
    print("=" * 120)

    for path in (
        ASSIGNMENT_PATH,
        ASSIGNMENT_AUDIT_PATH,
    ):
        require_path(path)

    assignment_audit = load_json(
        ASSIGNMENT_AUDIT_PATH
    )

    if assignment_audit.get(
        "status"
    ) != "passed":
        raise AssertionError(
            "Stage-15d assignment audit did not pass."
        )

    if not bool(
        assignment_audit.get(
            "case_types_assigned",
            False,
        )
    ):
        raise AssertionError(
            "Stage-15d did not assign case types."
        )

    if not bool(
        assignment_audit.get(
            "event_windows_frozen",
            False,
        )
    ):
        raise AssertionError(
            "Stage-15d did not freeze event windows."
        )

    if bool(
        assignment_audit.get(
            "injection_generated",
            True,
        )
    ):
        raise AssertionError(
            "Stage-15d unexpectedly generated injection data."
        )

    assignment = normalize_assignment(
        read_table(
            ASSIGNMENT_PATH
        )
    )

    if len(
        assignment
    ) != EXPECTED_CASES:
        raise AssertionError(
            f"Assignment rows={len(assignment)}, "
            f"expected={EXPECTED_CASES}."
        )

    if assignment[
        "parcel_uid"
    ].duplicated().any():
        raise AssertionError(
            "Assignment parcel_uid is duplicated."
        )

    if assignment[
        "case_uid"
    ].duplicated().any():
        raise AssertionError(
            "Assignment case_uid is duplicated."
        )

    if assignment[
        "development_pilot_member"
    ].astype(bool).any():
        raise AssertionError(
            "Development-pilot parcel leaked into assignment."
        )

    if set(
        assignment[
            "case_type"
        ].unique()
    ) != set(
        CASE_TYPES
    ):
        raise AssertionError(
            "Assignment case-type set differs."
        )

    assignment_sha256 = sha256_file(
        ASSIGNMENT_PATH
    )

    final_outputs = (
        CLEAN_INDEX_NPY,
        CLEAN_INDEX_CSV,
        REFERENCE_INDEX_NPY,
        REFERENCE_INDEX_CSV,
        CASE_INDEX_NPY,
        CASE_INDEX_CSV,
        TIME_GT_NPY,
        TIME_GT_CSV,
        EVENT_GT_NPY,
        EVENT_GT_CSV,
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
            "Final Stage-15e combined outputs already exist. "
            "Unit checkpoints are preserved. Move only the final "
            "combined files aside before rebuilding:\n"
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

    clean_parts: list[
        pd.DataFrame
    ] = []
    reference_parts: list[
        pd.DataFrame
    ] = []
    case_parts: list[
        pd.DataFrame
    ] = []
    time_parts: list[
        pd.DataFrame
    ] = []
    event_parts: list[
        pd.DataFrame
    ] = []
    summary_parts: list[
        pd.DataFrame
    ] = []
    unit_manifests: list[
        dict[str, Any]
    ] = []

    for year, region in UNITS:
        unit_name = f"{year}_{region}"

        unit_assignment = assignment[
            assignment[
                "experiment_id"
            ].eq(
                unit_name
            )
        ].copy()

        if len(
            unit_assignment
        ) != EXPECTED_CASES_PER_UNIT:
            raise AssertionError(
                f"{unit_name}: assignment rows="
                f"{len(unit_assignment)}, expected="
                f"{EXPECTED_CASES_PER_UNIT}."
            )

        paths = unit_paths(
            unit_name
        )

        if (
            unit_name
            not in FORCE_UNITS
            and checkpoint_is_valid(
                unit_name=unit_name,
                assignment_sha256=(
                    assignment_sha256
                ),
            )
        ):
            clean_index = read_table(
                paths[
                    "clean_index"
                ]
            )
            reference_index = read_table(
                paths[
                    "reference_index"
                ]
            )
            case_index = read_table(
                paths[
                    "case_index"
                ]
            )
            time_gt = read_table(
                paths[
                    "time_gt"
                ]
            )
            event_gt = read_table(
                paths[
                    "event_gt"
                ]
            )
            unit_summary = read_table(
                paths[
                    "summary"
                ]
            )
            unit_manifest = load_json(
                paths[
                    "manifest"
                ]
            )

            print(
                f"[{unit_name}] valid checkpoint reused"
            )

        else:
            if (
                paths[
                    "dir"
                ].exists()
                and any(
                    paths[
                        "dir"
                    ].iterdir()
                )
            ):
                if unit_name not in FORCE_UNITS:
                    raise FileExistsError(
                        f"{unit_name}: invalid or incomplete unit "
                        f"checkpoint exists at {paths['dir']}. "
                        "Move that unit directory aside, or add the unit "
                        "name to FORCE_UNITS in the script."
                    )

                shutil.rmtree(
                    paths[
                        "dir"
                    ]
                )

            print("\n" + "#" * 120)
            print(
                f"GENERATE UNIT: {unit_name}"
            )
            print("#" * 120)

            (
                clean_index,
                reference_index,
                case_index,
                time_gt,
                event_gt,
                unit_summary,
                unit_manifest,
            ) = run_unit(
                year=year,
                region=region,
                unit_assignment=(
                    unit_assignment
                ),
                assignment_sha256=(
                    assignment_sha256
                ),
            )

        clean_parts.append(
            clean_index
        )
        reference_parts.append(
            reference_index
        )
        case_parts.append(
            case_index
        )
        time_parts.append(
            time_gt
        )
        event_parts.append(
            event_gt
        )
        summary_parts.append(
            unit_summary
        )
        unit_manifests.append(
            unit_manifest
        )

    clean_index_all = pd.concat(
        clean_parts,
        ignore_index=True,
    ).sort_values(
        [
            "year",
            "region",
            "case_type",
            "parcel_uid",
        ]
    ).reset_index(drop=True)

    reference_index_all = pd.concat(
        reference_parts,
        ignore_index=True,
    ).sort_values(
        [
            "year",
            "region",
            "case_type",
            "parcel_uid",
        ]
    ).reset_index(drop=True)

    case_index_all = pd.concat(
        case_parts,
        ignore_index=True,
    ).sort_values(
        [
            "year",
            "region",
            "case_type",
            "actual_event_stage",
            "parcel_uid",
        ]
    ).reset_index(drop=True)

    time_gt_all = pd.concat(
        time_parts,
        ignore_index=True,
    ).sort_values(
        [
            "year",
            "region",
            "case_uid",
            "t_index_zero_based",
        ]
    ).reset_index(drop=True)

    event_gt_all = pd.concat(
        event_parts,
        ignore_index=True,
    ).sort_values(
        [
            "year",
            "region",
            "case_type",
            "actual_event_stage",
            "parcel_uid",
        ]
    ).reset_index(drop=True)

    unit_summary_all = pd.concat(
        summary_parts,
        ignore_index=True,
    ).sort_values(
        [
            "year",
            "region",
            "case_type",
        ]
    ).reset_index(drop=True)

    if not (
        len(clean_index_all)
        == len(reference_index_all)
        == len(case_index_all)
        == len(event_gt_all)
        == EXPECTED_CASES
    ):
        raise AssertionError(
            "Combined case-table row counts differ."
        )

    expected_time_rows = int(
        case_index_all[
            "time_count"
        ].sum()
    )

    if len(
        time_gt_all
    ) != expected_time_rows:
        raise AssertionError(
            f"Combined parcel-time rows={len(time_gt_all)}, "
            f"expected={expected_time_rows}."
        )

    for frame, label in (
        (
            clean_index_all,
            "clean index",
        ),
        (
            reference_index_all,
            "reference index",
        ),
        (
            case_index_all,
            "case index",
        ),
        (
            event_gt_all,
            "event GT",
        ),
    ):
        if frame[
            "case_uid"
        ].duplicated().any():
            raise AssertionError(
                f"Combined {label} has duplicate case_uid."
            )

    if time_gt_all[
        [
            "case_uid",
            "t_index_zero_based",
        ]
    ].duplicated().any():
        raise AssertionError(
            "Combined parcel-time keys are duplicated."
        )

    case_counts = (
        case_index_all[
            "case_type"
        ]
        .value_counts()
        .to_dict()
    )

    expected_case_counts = {
        "core_level_shift": (
            EXPECTED_CORE_CASES
        ),
        "boundary_only": (
            EXPECTED_BOUNDARY_CASES
        ),
        "clean_control": (
            EXPECTED_CLEAN_CASES
        ),
    }

    if case_counts != expected_case_counts:
        raise AssertionError(
            f"Combined case counts={case_counts}, "
            f"expected={expected_case_counts}."
        )

    actual_injection_positive_times = int(
        time_gt_all[
            "injection_time_gt"
        ].sum()
    )

    if actual_injection_positive_times != (
        EXPECTED_INJECTED_EVENT_TIMES
    ):
        raise AssertionError(
            "Injection-positive time count differs: "
            f"{actual_injection_positive_times} != "
            f"{EXPECTED_INJECTED_EVENT_TIMES}."
        )

    actual_parcel_positive_times = int(
        time_gt_all[
            "parcel_time_gt"
        ].sum()
    )

    if actual_parcel_positive_times != (
        EXPECTED_PARCEL_POSITIVE_TIMES
    ):
        raise AssertionError(
            "Parcel-positive time count differs: "
            f"{actual_parcel_positive_times} != "
            f"{EXPECTED_PARCEL_POSITIVE_TIMES}."
        )

    if int(
        case_index_all[
            "outside_target_change_count"
        ].sum()
    ) != 0:
        raise AssertionError(
            "Some generated cases changed pixels outside target."
        )

    injected_cases = case_index_all[
        case_index_all[
            "case_type"
        ].isin(
            INJECTED_CASE_TYPES
        )
    ]

    if (
        injected_cases[
            "case_clip_ratio"
        ]
        > MAX_CASE_CLIP_RATIO
        + PLAN_RATIO_ATOL
    ).any():
        raise AssertionError(
            "Generated case exceeds case clipping limit."
        )

    if (
        injected_cases[
            "max_time_clip_ratio"
        ]
        > MAX_TIME_CLIP_RATIO
        + PLAN_RATIO_ATOL
    ).any():
        raise AssertionError(
            "Generated case exceeds time clipping limit."
        )

    save_table(
        clean_index_all,
        CLEAN_INDEX_NPY,
        CLEAN_INDEX_CSV,
    )

    save_table(
        reference_index_all,
        REFERENCE_INDEX_NPY,
        REFERENCE_INDEX_CSV,
    )

    save_table(
        case_index_all,
        CASE_INDEX_NPY,
        CASE_INDEX_CSV,
    )

    save_table(
        time_gt_all,
        TIME_GT_NPY,
        TIME_GT_CSV,
    )

    save_table(
        event_gt_all,
        EVENT_GT_NPY,
        EVENT_GT_CSV,
    )

    save_table(
        unit_summary_all,
        UNIT_SUMMARY_NPY,
        UNIT_SUMMARY_CSV,
    )

    audit_payload = {
        "status": "passed",
        "created_at": datetime.now().isoformat(
            timespec="seconds"
        ),
        "project_root": str(
            PROJECT_ROOT
        ),
        "output_directory": str(
            OUT_DIR
        ),
        "generation_version": (
            GENERATION_VERSION
        ),
        "assignment": {
            "path": str(
                ASSIGNMENT_PATH
            ),
            "sha256": (
                assignment_sha256
            ),
            "audit_path": str(
                ASSIGNMENT_AUDIT_PATH
            ),
            "audit_sha256": sha256_file(
                ASSIGNMENT_AUDIT_PATH
            ),
        },
        "settings": {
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
                MAX_CASE_CLIP_RATIO
            ),
            "maximum_time_clip_ratio": (
                MAX_TIME_CLIP_RATIO
            ),
        },
        "counts": {
            "case_count": int(
                len(case_index_all)
            ),
            "clean_case_count": int(
                len(clean_index_all)
            ),
            "reference_count": int(
                len(reference_index_all)
            ),
            "event_rows": int(
                len(event_gt_all)
            ),
            "parcel_time_rows": int(
                len(time_gt_all)
            ),
            "core_cases": int(
                case_counts[
                    "core_level_shift"
                ]
            ),
            "boundary_cases": int(
                case_counts[
                    "boundary_only"
                ]
            ),
            "clean_control_cases": int(
                case_counts[
                    "clean_control"
                ]
            ),
            "injection_positive_times": (
                actual_injection_positive_times
            ),
            "parcel_positive_times": (
                actual_parcel_positive_times
            ),
        },
        "clipping": {
            "maximum_case_clip_ratio": float(
                injected_cases[
                    "case_clip_ratio"
                ].max()
            ),
            "maximum_time_clip_ratio": float(
                injected_cases[
                    "max_time_clip_ratio"
                ].max()
            ),
            "total_intended_observations": int(
                injected_cases[
                    "intended_injection_observation_count"
                ].sum()
            ),
            "total_floor_clipped_observations": int(
                injected_cases[
                    "floor_clipped_observation_count"
                ].sum()
            ),
        },
        "all_source_stage3_read_only": True,
        "all_source_stage4_read_only": True,
        "all_reference_counts_match": True,
        "all_target_curves_match": True,
        "all_frozen_windows_reproduced": True,
        "all_injected_windows_clip_safe": True,
        "outside_target_change_count": 0,
        "detector_run": False,
        "next_required_step": (
            "Independently audit all 576 clean/reference/injected NPZ files, "
            "masks, values, hashes, ground-truth tables and frozen clipping "
            "counts before running any anomaly detector."
        ),
        "unit_manifests": (
            unit_manifests
        ),
        "output_hashes": {
            "clean_index": sha256_file(
                CLEAN_INDEX_NPY
            ),
            "reference_index": sha256_file(
                REFERENCE_INDEX_NPY
            ),
            "case_index": sha256_file(
                CASE_INDEX_NPY
            ),
            "time_ground_truth": sha256_file(
                TIME_GT_NPY
            ),
            "event_ground_truth": sha256_file(
                EVENT_GT_NPY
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
    print("STAGE 15E FULL BENCHMARK GENERATION PASSED")
    print("=" * 120)
    print(
        f"Generated cases         : "
        f"{len(case_index_all):,}"
    )
    print(
        f"Clean NPZ files         : "
        f"{len(clean_index_all):,}"
    )
    print(
        f"Reference NPZ files     : "
        f"{len(reference_index_all):,}"
    )
    print(
        f"Injected NPZ files      : "
        f"{len(case_index_all):,}"
    )
    print(
        f"Parcel-time GT rows     : "
        f"{len(time_gt_all):,}"
    )
    print(
        f"Injection-positive times: "
        f"{actual_injection_positive_times:,}"
    )
    print(
        f"Parcel-positive times   : "
        f"{actual_parcel_positive_times:,}"
    )
    print(
        "Maximum case clip ratio: "
        f"{float(injected_cases['case_clip_ratio'].max()):.10f}"
    )
    print(
        "Maximum time clip ratio: "
        f"{float(injected_cases['max_time_clip_ratio'].max()):.10f}"
    )
    print(
        "Outside-target changes : 0"
    )
    print(
        f"Case index NPY          : "
        f"{CASE_INDEX_NPY}"
    )
    print(
        f"Time GT NPY             : "
        f"{TIME_GT_NPY}"
    )
    print(
        f"Audit JSON              : "
        f"{AUDIT_JSON}"
    )

    print("\nCASE COUNTS BY UNIT")
    print(
        case_index_all.groupby(
            [
                "experiment_id",
                "case_type",
            ]
        ).size().unstack(
            fill_value=0
        ).to_string()
    )


if __name__ == "__main__":
    main()
