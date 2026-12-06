# -*- coding: utf-8 -*-
"""Stage 15f: independent audit of the generated 576-case benchmark.

This script is intentionally independent of the Stage-15e generation
functions. It re-reads every clean, reference and injected/control NPZ and
reconstructs the expected data from the frozen source tables.

For every case it verifies:
- file existence and SHA256 against all index tables;
- NPZ schema and metadata;
- clean pixel-time values against the original Stage-3 chunk;
- center/boundary masks and pixel counts;
- clean center curve against the formal Stage-4 center table;
- leave-one-out same-crop median/MAD/sigma and valid counts;
- frozen event indices, target region and injection values;
- intended, changed and floor-clipped masks;
- core, boundary-control and clean-control ground truth semantics;
- case/event/parcel-time tables;
- case-level and per-time clipping limits;
- no changes outside the assigned target region.

The audit uses unit checkpoints. A passed unit is reused on rerun.

Outputs
-------
output_npy_v1/12_semisynthetic_benchmark_v1/independent_audit_full_v1/
    full_benchmark_independent_audit_detail.npy/.csv
    full_benchmark_independent_audit_unit_summary.npy/.csv
    full_benchmark_independent_audit_failures.npy/.csv
    full_benchmark_independent_audit.json
    unit_runs/<year_region>/*

This stage does not run any anomaly detector.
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
EXPECTED_CASES_PER_TYPE = 192
EXPECTED_TIME_ROWS = 21333
EXPECTED_INJECTION_POSITIVE_TIMES = 1152
EXPECTED_PARCEL_POSITIVE_TIMES = 576

MAD_SCALE = 1.4826
MIN_REFERENCE_VALID_COUNT = 10
CHANGE_TOLERANCE = 1e-12
MAX_CASE_CLIP_RATIO = 0.05
MAX_TIME_CLIP_RATIO = 0.10

FLOAT_ATOL = 2e-6
FLOAT_RTOL = 2e-6
RATIO_ATOL = 1e-10

FORCE_FINAL = False
FORCE_UNITS: set[str] = set()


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

GENERATED_DIR = (
    BENCHMARK_DIR
    / "generated_cases_v1"
)
CLEAN_INDEX_PATH = (
    GENERATED_DIR
    / "full_clean_case_index.npy"
)
REFERENCE_INDEX_PATH = (
    GENERATED_DIR
    / "full_clean_reference_index.npy"
)
CASE_INDEX_PATH = (
    GENERATED_DIR
    / "full_generated_case_index.npy"
)
TIME_GT_PATH = (
    GENERATED_DIR
    / "full_parcel_time_ground_truth.npy"
)
EVENT_GT_PATH = (
    GENERATED_DIR
    / "full_event_ground_truth.npy"
)
GENERATION_AUDIT_PATH = (
    GENERATED_DIR
    / "full_generation_audit.json"
)

OUT_DIR = (
    BENCHMARK_DIR
    / "independent_audit_full_v1"
)
UNIT_ROOT = OUT_DIR / "unit_runs"
INCOMPLETE_ROOT = (
    OUT_DIR
    / "_incomplete_unit_audits"
)

DETAIL_NPY = (
    OUT_DIR
    / "full_benchmark_independent_audit_detail.npy"
)
DETAIL_CSV = (
    OUT_DIR
    / "full_benchmark_independent_audit_detail.csv"
)
SUMMARY_NPY = (
    OUT_DIR
    / "full_benchmark_independent_audit_unit_summary.npy"
)
SUMMARY_CSV = (
    OUT_DIR
    / "full_benchmark_independent_audit_unit_summary.csv"
)
FAILURE_NPY = (
    OUT_DIR
    / "full_benchmark_independent_audit_failures.npy"
)
FAILURE_CSV = (
    OUT_DIR
    / "full_benchmark_independent_audit_failures.csv"
)
AUDIT_JSON = (
    OUT_DIR
    / "full_benchmark_independent_audit.json"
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


def normalize_identity(
    frame: pd.DataFrame,
) -> pd.DataFrame:
    output = frame.copy()

    require_columns(
        output,
        {
            "year",
            "region",
        },
        "identity table",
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

    expected = (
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
            expected
        )

        if mismatch.any():
            raise AssertionError(
                "experiment_id differs from year_region."
            )

        output["experiment_id"] = observed

    else:
        output.insert(
            2,
            "experiment_id",
            expected,
        )

    return output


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


def npz_scalar(
    data: np.lib.npyio.NpzFile,
    key: str,
) -> Any:
    return np.asarray(
        data[key]
    ).item()


def assert_close(
    actual: np.ndarray | float,
    expected: np.ndarray | float,
    label: str,
    *,
    atol: float = FLOAT_ATOL,
    rtol: float = FLOAT_RTOL,
) -> float:
    actual_array = np.asarray(
        actual,
        dtype=np.float64,
    )
    expected_array = np.asarray(
        expected,
        dtype=np.float64,
    )

    if actual_array.shape != expected_array.shape:
        raise AssertionError(
            f"{label}: shape {actual_array.shape} != "
            f"{expected_array.shape}"
        )

    if not np.allclose(
        actual_array,
        expected_array,
        rtol=rtol,
        atol=atol,
        equal_nan=True,
    ):
        difference = np.abs(
            actual_array
            - expected_array
        )
        finite = difference[
            np.isfinite(
                difference
            )
        ]
        maximum = (
            float(
                finite.max()
            )
            if finite.size
            else np.nan
        )

        raise AssertionError(
            f"{label}: max_abs_difference={maximum}"
        )

    difference = np.abs(
        actual_array
        - expected_array
    )
    finite = difference[
        np.isfinite(
            difference
        )
    ]

    return (
        float(
            finite.max()
        )
        if finite.size
        else 0.0
    )


def assert_array_equal(
    actual: np.ndarray,
    expected: np.ndarray,
    label: str,
) -> None:
    actual_array = np.asarray(
        actual
    )
    expected_array = np.asarray(
        expected
    )

    if actual_array.shape != expected_array.shape:
        raise AssertionError(
            f"{label}: shape {actual_array.shape} != "
            f"{expected_array.shape}"
        )

    if np.issubdtype(
        actual_array.dtype,
        np.floating,
    ) or np.issubdtype(
        expected_array.dtype,
        np.floating,
    ):
        equal = np.array_equal(
            actual_array,
            expected_array,
            equal_nan=True,
        )
    else:
        equal = np.array_equal(
            actual_array,
            expected_array,
        )

    if not equal:
        if (
            np.issubdtype(
                actual_array.dtype,
                np.floating,
            )
            or np.issubdtype(
                expected_array.dtype,
                np.floating,
            )
        ):
            mismatch_mask = ~np.isclose(
                actual_array,
                expected_array,
                rtol=0.0,
                atol=0.0,
                equal_nan=True,
            )
        else:
            mismatch_mask = (
                actual_array
                != expected_array
            )

        mismatch = int(
            np.sum(
                mismatch_mask
            )
        )

        raise AssertionError(
            f"{label}: unequal elements={mismatch}"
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


def unit_paths(
    unit_name: str,
) -> dict[str, Path]:
    directory = (
        UNIT_ROOT
        / unit_name
    )

    return {
        "dir": directory,
        "detail": (
            directory
            / "independent_audit_detail.npy"
        ),
        "summary": (
            directory
            / "independent_audit_summary.npy"
        ),
        "manifest": (
            directory
            / "independent_audit_manifest.json"
        ),
    }


def move_incomplete(
    directory: Path,
) -> None:
    if not directory.exists():
        return

    INCOMPLETE_ROOT.mkdir(
        parents=True,
        exist_ok=True,
    )
    stamp = datetime.now().strftime(
        "%Y%m%d_%H%M%S"
    )
    destination = (
        INCOMPLETE_ROOT
        / f"{directory.name}_{stamp}"
    )
    shutil.move(
        str(directory),
        str(destination),
    )


def checkpoint_valid(
    *,
    unit_name: str,
    generation_hash: str,
    assignment_hash: str,
) -> bool:
    paths = unit_paths(
        unit_name
    )

    if not all(
        paths[key].exists()
        for key in (
            "detail",
            "summary",
            "manifest",
        )
    ):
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
            "generation_case_index_sha256"
        ) != generation_hash:
            return False

        if manifest.get(
            "assignment_sha256"
        ) != assignment_hash:
            return False

        detail = read_table(
            paths["detail"]
        )

        if len(detail) != (
            EXPECTED_CASES_PER_UNIT
        ):
            return False

        if not detail[
            "passed"
        ].astype(bool).all():
            return False

        if sha256_file(
            paths["detail"]
        ) != manifest[
            "output_hashes"
        ]["detail"]:
            return False

        return True

    except Exception:
        return False


def required_npz_keys(
    data: np.lib.npyio.NpzFile,
    keys: set[str],
    label: str,
) -> None:
    missing = sorted(
        keys - set(data.files)
    )

    if missing:
        raise KeyError(
            f"{label} missing NPZ keys: {missing}"
        )


def audit_unit(
    *,
    year: str,
    region: str,
    assignment: pd.DataFrame,
    clean_index: pd.DataFrame,
    reference_index: pd.DataFrame,
    case_index: pd.DataFrame,
    time_gt: pd.DataFrame,
    event_gt: pd.DataFrame,
    generation_hash: str,
    assignment_hash: str,
) -> tuple[
    pd.DataFrame,
    pd.DataFrame,
    dict[str, Any],
]:
    unit_name = f"{year}_{region}"
    paths = unit_paths(
        unit_name
    )

    if paths["dir"].exists():
        move_incomplete(
            paths["dir"]
        )

    build_dir = (
        UNIT_ROOT
        / f".{unit_name}_building"
    )
    move_incomplete(
        build_dir
    )
    build_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    unit_assignment = assignment[
        assignment[
            "experiment_id"
        ].eq(
            unit_name
        )
    ].copy()

    unit_clean = clean_index[
        clean_index[
            "experiment_id"
        ].eq(
            unit_name
        )
    ].copy()

    unit_reference = reference_index[
        reference_index[
            "experiment_id"
        ].eq(
            unit_name
        )
    ].copy()

    unit_cases = case_index[
        case_index[
            "experiment_id"
        ].eq(
            unit_name
        )
    ].copy()

    unit_times = time_gt[
        time_gt[
            "experiment_id"
        ].eq(
            unit_name
        )
    ].copy()

    unit_events = event_gt[
        event_gt[
            "experiment_id"
        ].eq(
            unit_name
        )
    ].copy()

    for frame, label in (
        (
            unit_assignment,
            "assignment",
        ),
        (
            unit_clean,
            "clean index",
        ),
        (
            unit_reference,
            "reference index",
        ),
        (
            unit_cases,
            "case index",
        ),
        (
            unit_events,
            "event GT",
        ),
    ):
        if len(frame) != (
            EXPECTED_CASES_PER_UNIT
        ):
            raise AssertionError(
                f"{unit_name} {label} rows={len(frame)}"
            )

    assignment_lookup = (
        unit_assignment.set_index(
            "case_uid",
            verify_integrity=True,
        )
    )
    clean_lookup = (
        unit_clean.set_index(
            "case_uid",
            verify_integrity=True,
        )
    )
    reference_lookup = (
        unit_reference.set_index(
            "case_uid",
            verify_integrity=True,
        )
    )
    event_lookup = (
        unit_events.set_index(
            "case_uid",
            verify_integrity=True,
        )
    )

    stage4_path = (
        OUTPUT_ROOT
        / unit_name
        / "04_parcel_timeseries"
        / "parcel_center_timeseries_median.npy"
    )
    require_path(
        stage4_path
    )
    stage4 = read_table(
        stage4_path
    )

    require_columns(
        stage4,
        {
            "year",
            "region",
            "file",
            "parcel_id",
            "crop_label",
        },
        f"{unit_name} Stage-4",
    )

    stage4_times = time_columns(
        stage4
    )

    if not stage4_times:
        raise KeyError(
            f"{unit_name}: no Stage-4 time columns."
        )

    crop_numeric = pd.to_numeric(
        stage4[
            "crop_label"
        ],
        errors="coerce",
    )

    crop_groups = {
        int(crop): group.copy()
        for crop, group in stage4.groupby(
            crop_numeric,
            sort=False,
        )
        if pd.notna(crop)
    }

    detail_rows: list[
        dict[str, Any]
    ] = []

    processed = 0

    for (
        source_stage3_text,
        grouped_cases,
    ) in unit_cases.groupby(
        unit_clean.set_index(
            "case_uid"
        ).loc[
            unit_cases[
                "case_uid"
            ],
            "source_stage3_path",
        ].to_numpy(),
        sort=True,
    ):
        source_stage3 = Path(
            str(
                source_stage3_text
            )
        )
        require_path(
            source_stage3
        )

        chunk = read_table(
            source_stage3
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
            f"{unit_name} Stage-3",
        )

        chunk_times = time_columns(
            chunk
        )

        for _, case_row in (
            grouped_cases.sort_values(
                "case_uid"
            ).iterrows()
        ):
            case_uid = str(
                case_row[
                    "case_uid"
                ]
            )
            parcel_uid = str(
                case_row[
                    "parcel_uid"
                ]
            )

            errors: list[str] = []
            checks: dict[str, Any] = {
                "clean_hash_match": False,
                "reference_hash_match": False,
                "injected_hash_match": False,
                "clean_source_match": False,
                "target_curve_match": False,
                "reference_statistics_match": False,
                "injected_values_match": False,
                "masks_match": False,
                "time_ground_truth_match": False,
                "event_ground_truth_match": False,
                "assignment_match": False,
            }

            metrics: dict[str, Any] = {
                "maximum_clean_source_abs_diff": np.nan,
                "maximum_target_curve_abs_diff": np.nan,
                "maximum_reference_median_abs_diff": np.nan,
                "maximum_reference_sigma_abs_diff": np.nan,
                "maximum_injected_abs_diff": np.nan,
                "intended_observation_count": 0,
                "actual_changed_observation_count": 0,
                "floor_clipped_observation_count": 0,
                "case_clip_ratio": np.nan,
                "max_time_clip_ratio": np.nan,
                "phenological_pixel_gt_count": 0,
                "outside_target_change_count": 0,
            }

            try:
                assignment_row = (
                    assignment_lookup.loc[
                        case_uid
                    ]
                )
                clean_row = (
                    clean_lookup.loc[
                        case_uid
                    ]
                )
                reference_row = (
                    reference_lookup.loc[
                        case_uid
                    ]
                )
                event_row = (
                    event_lookup.loc[
                        case_uid
                    ]
                )

                case_type = str(
                    case_row[
                        "case_type"
                    ]
                )
                file_name = str(
                    case_row[
                        "file"
                    ]
                )
                parcel_id = int(
                    case_row[
                        "parcel_id"
                    ]
                )
                crop_label = int(
                    case_row[
                        "crop_label"
                    ]
                )
                time_count = int(
                    case_row[
                        "time_count"
                    ]
                )

                for column in (
                    "parcel_uid",
                    "case_type",
                    "file",
                ):
                    expected = str(
                        case_row[
                            column
                        ]
                    )
                    observed = str(
                        assignment_row[
                            column
                        ]
                    )

                    if observed != expected:
                        raise AssertionError(
                            f"assignment {column}: "
                            f"{observed} != {expected}"
                        )

                for column in (
                    "parcel_id",
                    "crop_label",
                    "time_count",
                ):
                    expected = int(
                        case_row[
                            column
                        ]
                    )
                    observed = int(
                        assignment_row[
                            column
                        ]
                    )

                    if observed != expected:
                        raise AssertionError(
                            f"assignment {column}: "
                            f"{observed} != {expected}"
                        )

                checks[
                    "assignment_match"
                ] = True

                clean_path = Path(
                    str(
                        case_row[
                            "clean_case_path"
                        ]
                    )
                )
                reference_path = Path(
                    str(
                        case_row[
                            "reference_path"
                        ]
                    )
                )
                injected_path = Path(
                    str(
                        case_row[
                            "injected_case_path"
                        ]
                    )
                )

                for path in (
                    clean_path,
                    reference_path,
                    injected_path,
                ):
                    require_path(path)

                actual_clean_hash = (
                    sha256_file(
                        clean_path
                    )
                )
                actual_reference_hash = (
                    sha256_file(
                        reference_path
                    )
                )
                actual_injected_hash = (
                    sha256_file(
                        injected_path
                    )
                )

                checks[
                    "clean_hash_match"
                ] = (
                    actual_clean_hash
                    == str(
                        case_row[
                            "clean_case_sha256"
                        ]
                    )
                    == str(
                        clean_row[
                            "clean_case_sha256"
                        ]
                    )
                    == str(
                        reference_row[
                            "clean_case_sha256"
                        ]
                    )
                )
                checks[
                    "reference_hash_match"
                ] = (
                    actual_reference_hash
                    == str(
                        case_row[
                            "reference_sha256"
                        ]
                    )
                    == str(
                        reference_row[
                            "reference_sha256"
                        ]
                    )
                )
                checks[
                    "injected_hash_match"
                ] = (
                    actual_injected_hash
                    == str(
                        case_row[
                            "injected_case_sha256"
                        ]
                    )
                )

                if not all(
                    checks[key]
                    for key in (
                        "clean_hash_match",
                        "reference_hash_match",
                        "injected_hash_match",
                    )
                ):
                    raise AssertionError(
                        "one or more file hashes differ"
                    )

                with np.load(
                    clean_path,
                    allow_pickle=False,
                ) as clean_npz:
                    required_npz_keys(
                        clean_npz,
                        {
                            "ndvi_clean",
                            "valid_mask",
                            "x",
                            "y",
                            "center_mask",
                            "boundary_mask",
                            "time_columns",
                            "year",
                            "region",
                            "source_file",
                            "parcel_id",
                            "crop_label",
                            "parcel_uid",
                            "case_uid",
                            "case_type",
                            "pilot_case_type",
                            "time_count",
                        },
                        "clean NPZ",
                    )

                    ndvi_clean_saved = np.asarray(
                        clean_npz[
                            "ndvi_clean"
                        ]
                    )
                    valid_saved = np.asarray(
                        clean_npz[
                            "valid_mask"
                        ],
                        dtype=bool,
                    )
                    x_saved = np.asarray(
                        clean_npz["x"]
                    )
                    y_saved = np.asarray(
                        clean_npz["y"]
                    )
                    center_saved = np.asarray(
                        clean_npz[
                            "center_mask"
                        ],
                        dtype=bool,
                    )
                    boundary_saved = np.asarray(
                        clean_npz[
                            "boundary_mask"
                        ],
                        dtype=bool,
                    )
                    time_columns_saved = [
                        str(value)
                        for value in np.asarray(
                            clean_npz[
                                "time_columns"
                            ]
                        ).tolist()
                    ]

                    metadata = {
                        "year": str(
                            npz_scalar(
                                clean_npz,
                                "year",
                            )
                        ),
                        "region": str(
                            npz_scalar(
                                clean_npz,
                                "region",
                            )
                        ),
                        "file": str(
                            npz_scalar(
                                clean_npz,
                                "source_file",
                            )
                        ),
                        "parcel_id": int(
                            npz_scalar(
                                clean_npz,
                                "parcel_id",
                            )
                        ),
                        "crop_label": int(
                            npz_scalar(
                                clean_npz,
                                "crop_label",
                            )
                        ),
                        "parcel_uid": str(
                            npz_scalar(
                                clean_npz,
                                "parcel_uid",
                            )
                        ),
                        "case_uid": str(
                            npz_scalar(
                                clean_npz,
                                "case_uid",
                            )
                        ),
                        "case_type": str(
                            npz_scalar(
                                clean_npz,
                                "case_type",
                            )
                        ),
                        "time_count": int(
                            npz_scalar(
                                clean_npz,
                                "time_count",
                            )
                        ),
                    }

                expected_metadata = {
                    "year": year,
                    "region": region,
                    "file": file_name,
                    "parcel_id": parcel_id,
                    "crop_label": crop_label,
                    "parcel_uid": parcel_uid,
                    "case_uid": case_uid,
                    "case_type": case_type,
                    "time_count": time_count,
                }

                if metadata != (
                    expected_metadata
                ):
                    raise AssertionError(
                        f"clean NPZ metadata differs: {metadata}"
                    )

                selected_times = chunk_times[
                    :time_count
                ]

                if time_columns_saved != (
                    selected_times
                ):
                    raise AssertionError(
                        "clean NPZ time columns differ from source prefix"
                    )

                source_parcel = chunk[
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

                if source_parcel.empty:
                    raise AssertionError(
                        "parcel absent from Stage-3 source"
                    )

                pixel_type = (
                    source_parcel[
                        "pixel_type"
                    ]
                    .astype(str)
                    .str.strip()
                    .str.lower()
                )
                center_expected = (
                    pixel_type.eq(
                        "center"
                    ).to_numpy()
                )
                boundary_expected = (
                    pixel_type.eq(
                        "boundary"
                    ).to_numpy()
                )
                source_ndvi = source_parcel[
                    selected_times
                ].to_numpy(
                    dtype=np.float64,
                    copy=True,
                )
                source_valid = np.isfinite(
                    source_ndvi
                )

                if source_ndvi.shape != (
                    ndvi_clean_saved.shape
                ):
                    raise AssertionError(
                        "clean/source shape differs"
                    )

                assert_array_equal(
                    x_saved,
                    source_parcel[
                        "x"
                    ].to_numpy(),
                    "x coordinates",
                )
                assert_array_equal(
                    y_saved,
                    source_parcel[
                        "y"
                    ].to_numpy(),
                    "y coordinates",
                )
                assert_array_equal(
                    center_saved,
                    center_expected,
                    "center mask",
                )
                assert_array_equal(
                    boundary_saved,
                    boundary_expected,
                    "boundary mask",
                )
                assert_array_equal(
                    valid_saved,
                    source_valid,
                    "valid mask",
                )

                if np.any(
                    center_saved
                    & boundary_saved
                ):
                    raise AssertionError(
                        "center and boundary overlap"
                    )

                if not np.all(
                    center_saved
                    | boundary_saved
                ):
                    raise AssertionError(
                        "center/boundary masks are not exhaustive"
                    )

                clean_source_diff = (
                    assert_close(
                        ndvi_clean_saved,
                        source_ndvi.astype(
                            np.float32
                        ),
                        "clean Stage-3 values",
                        atol=0.0,
                        rtol=0.0,
                    )
                )
                metrics[
                    "maximum_clean_source_abs_diff"
                ] = clean_source_diff
                checks[
                    "clean_source_match"
                ] = True

                finite_clean = source_ndvi[
                    source_valid
                ]

                if (
                    finite_clean.min()
                    < NDVI_MIN
                    - 1e-7
                    or finite_clean.max()
                    > NDVI_MAX
                    + 1e-7
                ):
                    raise AssertionError(
                        "clean source outside NDVI bounds"
                    )

                clean_center_curve = (
                    nanmedian_axis0(
                        source_ndvi[
                            center_expected,
                            :,
                        ]
                    )
                )

                target_stage4 = stage4[
                    stage4[
                        "year"
                    ].astype(str).eq(
                        year
                    )
                    & stage4[
                        "region"
                    ].astype(str).eq(
                        region
                    )
                    & stage4[
                        "file"
                    ].astype(str).eq(
                        file_name
                    )
                    & pd.to_numeric(
                        stage4[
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
                        "Stage-4 target row count differs from 1"
                    )

                stage4_curve = (
                    target_stage4.iloc[
                        0
                    ][
                        selected_times
                    ].to_numpy(
                        dtype=np.float64,
                        copy=True,
                    )
                )

                target_curve_diff = (
                    assert_close(
                        clean_center_curve,
                        stage4_curve,
                        "Stage-3/Stage-4 center curve",
                    )
                )
                metrics[
                    "maximum_target_curve_abs_diff"
                ] = target_curve_diff
                checks[
                    "target_curve_match"
                ] = True

                crop_group = crop_groups.get(
                    crop_label
                )

                if crop_group is None:
                    raise AssertionError(
                        "missing Stage-4 crop group"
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

                if reference_total != int(
                    case_row[
                        "reference_total_count"
                    ]
                ):
                    raise AssertionError(
                        "reference total differs from case index"
                    )

                reference_values = (
                    reference_group[
                        selected_times
                    ].to_numpy(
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

                with np.load(
                    reference_path,
                    allow_pickle=False,
                ) as reference_npz:
                    required_npz_keys(
                        reference_npz,
                        {
                            "time_columns",
                            "target_clean_center_curve",
                            "target_stage4_center_curve",
                            "target_center_valid_count",
                            "reference_median",
                            "reference_mad",
                            "reference_sigma_raw",
                            "reference_valid_count",
                            "reference_total_count",
                            "expected_reference_total_count",
                            "mad_scale",
                            "parcel_uid",
                            "case_uid",
                            "reference_mode",
                        },
                        "reference NPZ",
                    )

                    ref_times = [
                        str(value)
                        for value in np.asarray(
                            reference_npz[
                                "time_columns"
                            ]
                        ).tolist()
                    ]
                    saved_target_clean = np.asarray(
                        reference_npz[
                            "target_clean_center_curve"
                        ]
                    )
                    saved_target_stage4 = np.asarray(
                        reference_npz[
                            "target_stage4_center_curve"
                        ]
                    )
                    saved_reference_median = np.asarray(
                        reference_npz[
                            "reference_median"
                        ]
                    )
                    saved_reference_mad = np.asarray(
                        reference_npz[
                            "reference_mad"
                        ]
                    )
                    saved_reference_sigma = np.asarray(
                        reference_npz[
                            "reference_sigma_raw"
                        ]
                    )
                    saved_reference_valid = np.asarray(
                        reference_npz[
                            "reference_valid_count"
                        ],
                        dtype=np.int32,
                    )
                    saved_reference_total = int(
                        npz_scalar(
                            reference_npz,
                            "reference_total_count",
                        )
                    )
                    saved_expected_total = int(
                        npz_scalar(
                            reference_npz,
                            "expected_reference_total_count",
                        )
                    )
                    saved_mad_scale = float(
                        npz_scalar(
                            reference_npz,
                            "mad_scale",
                        )
                    )

                if ref_times != (
                    selected_times
                ):
                    raise AssertionError(
                        "reference time columns differ"
                    )

                if (
                    saved_reference_total
                    != reference_total
                    or saved_expected_total
                    != reference_total
                ):
                    raise AssertionError(
                        "saved reference totals differ"
                    )

                if not np.isclose(
                    saved_mad_scale,
                    MAD_SCALE,
                    rtol=0.0,
                    atol=0.0,
                ):
                    raise AssertionError(
                        "MAD scale differs"
                    )

                assert_close(
                    saved_target_clean,
                    clean_center_curve,
                    "saved target clean curve",
                )
                assert_close(
                    saved_target_stage4,
                    stage4_curve,
                    "saved target Stage-4 curve",
                )
                reference_median_diff = (
                    assert_close(
                        saved_reference_median,
                        reference_median,
                        "reference median",
                    )
                )
                assert_close(
                    saved_reference_mad,
                    reference_mad,
                    "reference MAD",
                )
                reference_sigma_diff = (
                    assert_close(
                        saved_reference_sigma,
                        reference_sigma,
                        "reference sigma",
                    )
                )
                assert_array_equal(
                    saved_reference_valid,
                    reference_valid_count,
                    "reference valid count",
                )

                metrics[
                    "maximum_reference_median_abs_diff"
                ] = reference_median_diff
                metrics[
                    "maximum_reference_sigma_abs_diff"
                ] = reference_sigma_diff
                checks[
                    "reference_statistics_match"
                ] = True

                expected_injected = (
                    source_ndvi.copy()
                )
                intended_expected = np.zeros_like(
                    source_valid,
                    dtype=bool,
                )
                changed_expected = np.zeros_like(
                    source_valid,
                    dtype=bool,
                )
                clipped_expected = np.zeros_like(
                    source_valid,
                    dtype=bool,
                )
                phenology_expected = np.zeros_like(
                    source_valid,
                    dtype=bool,
                )
                injection_time_expected = np.zeros(
                    time_count,
                    dtype=bool,
                )
                parcel_time_expected = np.zeros(
                    time_count,
                    dtype=bool,
                )

                event_start = int(
                    case_row[
                        "event_start_index"
                    ]
                )
                event_end = int(
                    case_row[
                        "event_end_index"
                    ]
                )

                if case_type in (
                    INJECTED_CASE_TYPES
                ):
                    duration = int(
                        case_row[
                            "duration_valid_times"
                        ]
                    )
                    event_indices = np.arange(
                        event_start,
                        event_end + 1,
                        dtype=np.int32,
                    )

                    if len(
                        event_indices
                    ) != duration:
                        raise AssertionError(
                            "event duration differs"
                        )

                    actual_stage = (
                        stage_of_window(
                            event_start,
                            duration,
                            time_count,
                        )
                    )

                    if actual_stage != str(
                        case_row[
                            "actual_event_stage"
                        ]
                    ):
                        raise AssertionError(
                            "event stage differs"
                        )

                    if case_type == (
                        "core_level_shift"
                    ):
                        target_mask = (
                            center_expected
                        )
                        target_region = "center"
                        parcel_time_expected[
                            event_indices
                        ] = True

                    else:
                        target_mask = (
                            boundary_expected
                        )
                        target_region = "boundary"

                    if str(
                        case_row[
                            "target_region"
                        ]
                    ) != target_region:
                        raise AssertionError(
                            "target region differs"
                        )

                    injection_time_expected[
                        event_indices
                    ] = True

                    severity = float(
                        case_row[
                            "severity_sigma"
                        ]
                    )

                    per_time_clip: list[
                        float
                    ] = []

                    for time_index in (
                        event_indices
                    ):
                        intended_pixels = (
                            target_mask
                            & source_valid[
                                :,
                                time_index,
                            ]
                        )
                        shift = (
                            severity
                            * reference_sigma[
                                time_index
                            ]
                        )
                        before = source_ndvi[
                            intended_pixels,
                            time_index,
                        ]
                        raw_after = (
                            before
                            - shift
                        )
                        floor_clipped = (
                            raw_after
                            < NDVI_MIN
                        )
                        after = np.clip(
                            raw_after,
                            NDVI_MIN,
                            NDVI_MAX,
                        )

                        expected_injected[
                            intended_pixels,
                            time_index,
                        ] = after
                        intended_expected[
                            intended_pixels,
                            time_index,
                        ] = True

                        target_indices = (
                            np.flatnonzero(
                                intended_pixels
                            )
                        )
                        changed = (
                            np.abs(
                                after
                                - before
                            )
                            > CHANGE_TOLERANCE
                        )
                        changed_expected[
                            target_indices[
                                changed
                            ],
                            time_index,
                        ] = True
                        clipped_expected[
                            target_indices[
                                floor_clipped
                            ],
                            time_index,
                        ] = True

                        if case_type == (
                            "core_level_shift"
                        ):
                            phenology_expected[
                                intended_pixels,
                                time_index,
                            ] = True

                        per_time_clip.append(
                            float(
                                floor_clipped.sum()
                            )
                            / int(
                                intended_pixels.sum()
                            )
                        )

                    intended_count = int(
                        intended_expected.sum()
                    )
                    changed_count = int(
                        changed_expected.sum()
                    )
                    clipped_count = int(
                        clipped_expected.sum()
                    )
                    case_clip_ratio = (
                        clipped_count
                        / intended_count
                    )
                    max_time_clip_ratio = float(
                        max(
                            per_time_clip
                        )
                    )

                else:
                    event_indices = np.asarray(
                        [],
                        dtype=np.int32,
                    )
                    intended_count = 0
                    changed_count = 0
                    clipped_count = 0
                    case_clip_ratio = np.nan
                    max_time_clip_ratio = np.nan

                with np.load(
                    injected_path,
                    allow_pickle=False,
                ) as injected_npz:
                    required_npz_keys(
                        injected_npz,
                        {
                            "ndvi_injected",
                            "valid_mask",
                            "x",
                            "y",
                            "center_mask",
                            "boundary_mask",
                            "time_columns",
                            "injection_intended_mask",
                            "actual_change_mask",
                            "floor_clipped_mask",
                            "phenological_pixel_gt",
                            "injection_time_gt",
                            "parcel_time_gt",
                            "target_clean_center_curve",
                            "reference_median",
                            "reference_sigma_raw",
                            "reference_valid_count",
                            "parcel_uid",
                            "case_uid",
                            "case_type",
                            "pilot_case_type",
                            "target_region",
                            "clean_case_sha256",
                            "reference_sha256",
                        },
                        "injected NPZ",
                    )

                    saved_injected = np.asarray(
                        injected_npz[
                            "ndvi_injected"
                        ]
                    )
                    saved_intended = np.asarray(
                        injected_npz[
                            "injection_intended_mask"
                        ],
                        dtype=bool,
                    )
                    saved_changed = np.asarray(
                        injected_npz[
                            "actual_change_mask"
                        ],
                        dtype=bool,
                    )
                    saved_clipped = np.asarray(
                        injected_npz[
                            "floor_clipped_mask"
                        ],
                        dtype=bool,
                    )
                    saved_phenology = np.asarray(
                        injected_npz[
                            "phenological_pixel_gt"
                        ],
                        dtype=bool,
                    )
                    saved_injection_time = np.asarray(
                        injected_npz[
                            "injection_time_gt"
                        ],
                        dtype=bool,
                    )
                    saved_parcel_time = np.asarray(
                        injected_npz[
                            "parcel_time_gt"
                        ],
                        dtype=bool,
                    )
                    saved_injected_valid = np.asarray(
                        injected_npz[
                            "valid_mask"
                        ],
                        dtype=bool,
                    )
                    saved_injected_center = np.asarray(
                        injected_npz[
                            "center_mask"
                        ],
                        dtype=bool,
                    )
                    saved_injected_boundary = np.asarray(
                        injected_npz[
                            "boundary_mask"
                        ],
                        dtype=bool,
                    )
                    saved_injected_x = np.asarray(
                        injected_npz["x"]
                    )
                    saved_injected_y = np.asarray(
                        injected_npz["y"]
                    )
                    saved_injected_times = [
                        str(value)
                        for value in np.asarray(
                            injected_npz[
                                "time_columns"
                            ]
                        ).tolist()
                    ]

                    stored_clean_hash = str(
                        npz_scalar(
                            injected_npz,
                            "clean_case_sha256",
                        )
                    )
                    stored_reference_hash = str(
                        npz_scalar(
                            injected_npz,
                            "reference_sha256",
                        )
                    )

                if (
                    stored_clean_hash
                    != actual_clean_hash
                    or stored_reference_hash
                    != actual_reference_hash
                ):
                    raise AssertionError(
                        "injected NPZ source hashes differ"
                    )

                assert_array_equal(
                    saved_injected_valid,
                    source_valid,
                    "injected valid mask",
                )
                assert_array_equal(
                    saved_injected_center,
                    center_expected,
                    "injected center mask",
                )
                assert_array_equal(
                    saved_injected_boundary,
                    boundary_expected,
                    "injected boundary mask",
                )
                assert_array_equal(
                    saved_injected_x,
                    source_parcel[
                        "x"
                    ].to_numpy(),
                    "injected x",
                )
                assert_array_equal(
                    saved_injected_y,
                    source_parcel[
                        "y"
                    ].to_numpy(),
                    "injected y",
                )

                if saved_injected_times != (
                    selected_times
                ):
                    raise AssertionError(
                        "injected time columns differ"
                    )

                injected_diff = (
                    assert_close(
                        saved_injected,
                        expected_injected.astype(
                            np.float32
                        ),
                        "injected values",
                        atol=0.0,
                        rtol=0.0,
                    )
                )
                metrics[
                    "maximum_injected_abs_diff"
                ] = injected_diff
                checks[
                    "injected_values_match"
                ] = True

                assert_array_equal(
                    saved_intended,
                    intended_expected,
                    "intended mask",
                )
                assert_array_equal(
                    saved_changed,
                    changed_expected,
                    "actual change mask",
                )
                assert_array_equal(
                    saved_clipped,
                    clipped_expected,
                    "floor clipped mask",
                )
                assert_array_equal(
                    saved_phenology,
                    phenology_expected,
                    "phenological pixel GT",
                )
                assert_array_equal(
                    saved_injection_time,
                    injection_time_expected,
                    "injection time GT",
                )
                assert_array_equal(
                    saved_parcel_time,
                    parcel_time_expected,
                    "parcel time GT",
                )
                checks[
                    "masks_match"
                ] = True

                outside_target = 0

                if case_type == (
                    "core_level_shift"
                ):
                    outside_target = int(
                        changed_expected[
                            boundary_expected,
                            :,
                        ].sum()
                    )
                elif case_type == (
                    "boundary_only"
                ):
                    outside_target = int(
                        changed_expected[
                            center_expected,
                            :,
                        ].sum()
                    )

                if outside_target != 0:
                    raise AssertionError(
                        "changes occurred outside target region"
                    )

                if case_type in (
                    INJECTED_CASE_TYPES
                ):
                    if (
                        case_clip_ratio
                        > MAX_CASE_CLIP_RATIO
                        + RATIO_ATOL
                    ):
                        raise AssertionError(
                            "case clipping exceeds limit"
                        )

                    if (
                        max_time_clip_ratio
                        > MAX_TIME_CLIP_RATIO
                        + RATIO_ATOL
                    ):
                        raise AssertionError(
                            "time clipping exceeds limit"
                        )

                    if not np.isclose(
                        float(
                            case_row[
                                "case_clip_ratio"
                            ]
                        ),
                        case_clip_ratio,
                        rtol=0.0,
                        atol=RATIO_ATOL,
                    ):
                        raise AssertionError(
                            "case clipping ratio differs from index"
                        )

                    if not np.isclose(
                        float(
                            case_row[
                                "max_time_clip_ratio"
                            ]
                        ),
                        max_time_clip_ratio,
                        rtol=0.0,
                        atol=RATIO_ATOL,
                    ):
                        raise AssertionError(
                            "max-time clipping differs from index"
                        )

                metrics.update(
                    {
                        "intended_observation_count": (
                            intended_count
                        ),
                        "actual_changed_observation_count": (
                            changed_count
                        ),
                        "floor_clipped_observation_count": (
                            clipped_count
                        ),
                        "case_clip_ratio": (
                            case_clip_ratio
                        ),
                        "max_time_clip_ratio": (
                            max_time_clip_ratio
                        ),
                        "phenological_pixel_gt_count": int(
                            phenology_expected.sum()
                        ),
                        "outside_target_change_count": (
                            outside_target
                        ),
                    }
                )

                case_time = unit_times[
                    unit_times[
                        "case_uid"
                    ].astype(str).eq(
                        case_uid
                    )
                ].sort_values(
                    "t_index_zero_based"
                )

                if len(
                    case_time
                ) != time_count:
                    raise AssertionError(
                        "parcel-time row count differs"
                    )

                expected_indices = np.arange(
                    time_count,
                    dtype=np.int64,
                )
                assert_array_equal(
                    pd.to_numeric(
                        case_time[
                            "t_index_zero_based"
                        ],
                        errors="raise",
                    ).to_numpy(
                        dtype=np.int64
                    ),
                    expected_indices,
                    "time GT indices",
                )

                if (
                    case_time[
                        "time_column"
                    ].astype(str).tolist()
                    != selected_times
                ):
                    raise AssertionError(
                        "time GT columns differ"
                    )

                injected_center_curve = (
                    nanmedian_axis0(
                        expected_injected[
                            center_expected,
                            :,
                        ]
                    )
                )
                clean_boundary_curve = (
                    nanmedian_axis0(
                        source_ndvi[
                            boundary_expected,
                            :,
                        ]
                    )
                )
                injected_boundary_curve = (
                    nanmedian_axis0(
                        expected_injected[
                            boundary_expected,
                            :,
                        ]
                    )
                )

                assert_array_equal(
                    case_time[
                        "injection_time_gt"
                    ].astype(bool).to_numpy(),
                    injection_time_expected,
                    "table injection time GT",
                )
                assert_array_equal(
                    case_time[
                        "parcel_time_gt"
                    ].astype(bool).to_numpy(),
                    parcel_time_expected,
                    "table parcel time GT",
                )
                assert_array_equal(
                    pd.to_numeric(
                        case_time[
                            "intended_injection_pixel_count"
                        ],
                        errors="raise",
                    ).to_numpy(
                        dtype=np.int64
                    ),
                    intended_expected.sum(
                        axis=0
                    ).astype(np.int64),
                    "table intended pixel counts",
                )
                assert_array_equal(
                    pd.to_numeric(
                        case_time[
                            "actual_changed_pixel_count"
                        ],
                        errors="raise",
                    ).to_numpy(
                        dtype=np.int64
                    ),
                    changed_expected.sum(
                        axis=0
                    ).astype(np.int64),
                    "table changed pixel counts",
                )
                assert_array_equal(
                    pd.to_numeric(
                        case_time[
                            "floor_clipped_pixel_count"
                        ],
                        errors="raise",
                    ).to_numpy(
                        dtype=np.int64
                    ),
                    clipped_expected.sum(
                        axis=0
                    ).astype(np.int64),
                    "table clipped pixel counts",
                )
                assert_array_equal(
                    pd.to_numeric(
                        case_time[
                            "phenological_pixel_gt_count"
                        ],
                        errors="raise",
                    ).to_numpy(
                        dtype=np.int64
                    ),
                    phenology_expected.sum(
                        axis=0
                    ).astype(np.int64),
                    "table phenological pixel counts",
                )
                assert_close(
                    pd.to_numeric(
                        case_time[
                            "clean_center_median"
                        ],
                        errors="coerce",
                    ).to_numpy(),
                    clean_center_curve,
                    "table clean center median",
                )
                assert_close(
                    pd.to_numeric(
                        case_time[
                            "injected_center_median"
                        ],
                        errors="coerce",
                    ).to_numpy(),
                    injected_center_curve,
                    "table injected center median",
                )
                assert_close(
                    pd.to_numeric(
                        case_time[
                            "clean_boundary_median"
                        ],
                        errors="coerce",
                    ).to_numpy(),
                    clean_boundary_curve,
                    "table clean boundary median",
                )
                assert_close(
                    pd.to_numeric(
                        case_time[
                            "injected_boundary_median"
                        ],
                        errors="coerce",
                    ).to_numpy(),
                    injected_boundary_curve,
                    "table injected boundary median",
                )
                assert_close(
                    pd.to_numeric(
                        case_time[
                            "reference_median"
                        ],
                        errors="coerce",
                    ).to_numpy(),
                    reference_median,
                    "table reference median",
                )
                assert_close(
                    pd.to_numeric(
                        case_time[
                            "reference_sigma_raw"
                        ],
                        errors="coerce",
                    ).to_numpy(),
                    reference_sigma,
                    "table reference sigma",
                )
                assert_array_equal(
                    pd.to_numeric(
                        case_time[
                            "reference_valid_count"
                        ],
                        errors="raise",
                    ).to_numpy(
                        dtype=np.int32
                    ),
                    reference_valid_count,
                    "table reference valid count",
                )
                checks[
                    "time_ground_truth_match"
                ] = True

                expected_event_present = (
                    case_type
                    in INJECTED_CASE_TYPES
                )

                if bool(
                    event_row[
                        "injection_event_present"
                    ]
                ) != expected_event_present:
                    raise AssertionError(
                        "event-present flag differs"
                    )

                expected_phenological = (
                    case_type
                    == "core_level_shift"
                )
                expected_boundary_control = (
                    case_type
                    == "boundary_only"
                )
                expected_clean_control = (
                    case_type
                    == "clean_control"
                )

                if bool(
                    event_row[
                        "phenological_event_gt"
                    ]
                ) != expected_phenological:
                    raise AssertionError(
                        "event phenology flag differs"
                    )

                if bool(
                    event_row[
                        "boundary_artifact_control"
                    ]
                ) != expected_boundary_control:
                    raise AssertionError(
                        "event boundary-control flag differs"
                    )

                if bool(
                    event_row[
                        "clean_negative_control"
                    ]
                ) != expected_clean_control:
                    raise AssertionError(
                        "event clean-control flag differs"
                    )

                if case_type in (
                    INJECTED_CASE_TYPES
                ):
                    if int(
                        event_row[
                            "event_start_index"
                        ]
                    ) != event_start:
                        raise AssertionError(
                            "event GT start index differs"
                        )

                    if int(
                        event_row[
                            "event_end_index"
                        ]
                    ) != event_end:
                        raise AssertionError(
                            "event GT end index differs"
                        )

                    if str(
                        event_row[
                            "actual_event_stage"
                        ]
                    ) != str(
                        case_row[
                            "actual_event_stage"
                        ]
                    ):
                        raise AssertionError(
                            "event GT stage differs"
                        )

                checks[
                    "event_ground_truth_match"
                ] = True

            except Exception as exc:
                errors.append(
                    f"{type(exc).__name__}: {exc}"
                )

            passed = (
                len(errors)
                == 0
                and all(
                    bool(value)
                    for value in checks.values()
                )
            )

            detail_rows.append(
                {
                    "year": year,
                    "region": region,
                    "experiment_id": unit_name,
                    "case_uid": case_uid,
                    "parcel_uid": parcel_uid,
                    "case_type": str(
                        case_row[
                            "case_type"
                        ]
                    ),
                    "passed": bool(
                        passed
                    ),
                    "error_count": int(
                        len(errors)
                    ),
                    "errors": " | ".join(
                        errors
                    ),
                    **checks,
                    **metrics,
                }
            )

            processed += 1

            print(
                f"[{unit_name}] "
                f"[{processed:02d}/"
                f"{EXPECTED_CASES_PER_UNIT}] "
                f"{'PASS' if passed else 'FAIL'} "
                f"{case_uid}"
            )

        del chunk
        gc.collect()

    detail = pd.DataFrame(
        detail_rows
    ).sort_values(
        [
            "case_type",
            "case_uid",
        ]
    ).reset_index(drop=True)

    if len(detail) != (
        EXPECTED_CASES_PER_UNIT
    ):
        raise AssertionError(
            f"{unit_name}: audit detail rows={len(detail)}"
        )

    summary = (
        detail.groupby(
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
            passed_count=(
                "passed",
                "sum",
            ),
            failed_count=(
                "passed",
                lambda values: int(
                    (
                        ~values.astype(bool)
                    ).sum()
                ),
            ),
            intended_observation_count=(
                "intended_observation_count",
                "sum",
            ),
            actual_changed_observation_count=(
                "actual_changed_observation_count",
                "sum",
            ),
            floor_clipped_observation_count=(
                "floor_clipped_observation_count",
                "sum",
            ),
            phenological_pixel_gt_count=(
                "phenological_pixel_gt_count",
                "sum",
            ),
            outside_target_change_count=(
                "outside_target_change_count",
                "sum",
            ),
            maximum_clean_source_abs_diff=(
                "maximum_clean_source_abs_diff",
                "max",
            ),
            maximum_target_curve_abs_diff=(
                "maximum_target_curve_abs_diff",
                "max",
            ),
            maximum_reference_median_abs_diff=(
                "maximum_reference_median_abs_diff",
                "max",
            ),
            maximum_reference_sigma_abs_diff=(
                "maximum_reference_sigma_abs_diff",
                "max",
            ),
            maximum_injected_abs_diff=(
                "maximum_injected_abs_diff",
                "max",
            ),
            maximum_case_clip_ratio=(
                "case_clip_ratio",
                "max",
            ),
            maximum_time_clip_ratio=(
                "max_time_clip_ratio",
                "max",
            ),
        )
    )

    detail_path = (
        build_dir
        / "independent_audit_detail.npy"
    )
    summary_path = (
        build_dir
        / "independent_audit_summary.npy"
    )

    save_table(
        detail,
        detail_path,
        detail_path.with_suffix(
            ".csv"
        ),
    )
    save_table(
        summary,
        summary_path,
        summary_path.with_suffix(
            ".csv"
        ),
    )

    failed_count = int(
        (
            ~detail[
                "passed"
            ].astype(bool)
        ).sum()
    )

    unit_manifest = {
        "status": (
            "passed"
            if failed_count == 0
            else "failed"
        ),
        "created_at": datetime.now().isoformat(
            timespec="seconds"
        ),
        "unit": unit_name,
        "generation_case_index_sha256": (
            generation_hash
        ),
        "assignment_sha256": (
            assignment_hash
        ),
        "stage4_path": str(
            stage4_path.resolve()
        ),
        "stage4_sha256": sha256_file(
            stage4_path
        ),
        "case_count": int(
            len(detail)
        ),
        "passed_count": int(
            detail[
                "passed"
            ].sum()
        ),
        "failed_count": failed_count,
        "output_hashes": {
            "detail": sha256_file(
                detail_path
            ),
            "summary": sha256_file(
                summary_path
            ),
        },
    }

    (
        build_dir
        / "independent_audit_manifest.json"
    ).write_text(
        json.dumps(
            unit_manifest,
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    build_dir.rename(
        paths["dir"]
    )

    del stage4
    gc.collect()

    return (
        detail,
        summary,
        unit_manifest,
    )


def main() -> None:
    print("=" * 120)
    print("STAGE 15F — INDEPENDENT FULL BENCHMARK AUDIT")
    print("=" * 120)
    print(f"Project root      : {PROJECT_ROOT}")
    print(f"Generated cases   : {GENERATED_DIR}")
    print(f"Output directory  : {OUT_DIR}")
    print(f"Expected cases    : {EXPECTED_CASES}")
    print(f"Expected NPZ reads: {EXPECTED_CASES * 3}")
    print(f"Force final       : {FORCE_FINAL}")
    print(f"Force units       : {sorted(FORCE_UNITS)}")
    print("=" * 120)

    for path in (
        ASSIGNMENT_PATH,
        ASSIGNMENT_AUDIT_PATH,
        CLEAN_INDEX_PATH,
        REFERENCE_INDEX_PATH,
        CASE_INDEX_PATH,
        TIME_GT_PATH,
        EVENT_GT_PATH,
        GENERATION_AUDIT_PATH,
    ):
        require_path(path)

    assignment_audit = load_json(
        ASSIGNMENT_AUDIT_PATH
    )
    generation_audit = load_json(
        GENERATION_AUDIT_PATH
    )

    if assignment_audit.get(
        "status"
    ) != "passed":
        raise AssertionError(
            "Stage-15d assignment audit did not pass."
        )

    if generation_audit.get(
        "status"
    ) != "passed":
        raise AssertionError(
            "Stage-15e generation audit did not pass."
        )

    if bool(
        generation_audit.get(
            "detector_run",
            True,
        )
    ):
        raise AssertionError(
            "A detector was marked as run before independent audit."
        )

    assignment = normalize_identity(
        read_table(
            ASSIGNMENT_PATH
        )
    )
    clean_index = normalize_identity(
        read_table(
            CLEAN_INDEX_PATH
        )
    )
    reference_index = normalize_identity(
        read_table(
            REFERENCE_INDEX_PATH
        )
    )
    case_index = normalize_identity(
        read_table(
            CASE_INDEX_PATH
        )
    )
    time_gt = normalize_identity(
        read_table(
            TIME_GT_PATH
        )
    )
    event_gt = normalize_identity(
        read_table(
            EVENT_GT_PATH
        )
    )

    require_columns(
        case_index,
        {
            "case_uid",
            "parcel_uid",
            "case_type",
            "file",
            "parcel_id",
            "crop_label",
            "time_count",
            "reference_total_count",
            "event_start_index",
            "event_end_index",
            "duration_valid_times",
            "target_region",
            "actual_event_stage",
            "severity_sigma",
            "clean_case_path",
            "clean_case_sha256",
            "reference_path",
            "reference_sha256",
            "injected_case_path",
            "injected_case_sha256",
            "case_clip_ratio",
            "max_time_clip_ratio",
        },
        "generated case index",
    )

    for frame, label in (
        (
            assignment,
            "assignment",
        ),
        (
            clean_index,
            "clean index",
        ),
        (
            reference_index,
            "reference index",
        ),
        (
            case_index,
            "case index",
        ),
        (
            event_gt,
            "event GT",
        ),
    ):
        if len(frame) != (
            EXPECTED_CASES
        ):
            raise AssertionError(
                f"{label} rows={len(frame)}, "
                f"expected={EXPECTED_CASES}."
            )

    if len(time_gt) != (
        EXPECTED_TIME_ROWS
    ):
        raise AssertionError(
            f"time GT rows={len(time_gt)}, "
            f"expected={EXPECTED_TIME_ROWS}."
        )

    for frame, label in (
        (
            assignment,
            "assignment",
        ),
        (
            clean_index,
            "clean index",
        ),
        (
            reference_index,
            "reference index",
        ),
        (
            case_index,
            "case index",
        ),
        (
            event_gt,
            "event GT",
        ),
    ):
        if frame[
            "case_uid"
        ].duplicated().any():
            raise AssertionError(
                f"{label} case_uid is duplicated."
            )

    if time_gt[
        [
            "case_uid",
            "t_index_zero_based",
        ]
    ].duplicated().any():
        raise AssertionError(
            "time GT keys are duplicated."
        )

    case_counts = (
        case_index[
            "case_type"
        ].value_counts()
    )

    for case_type in (
        CASE_TYPES
    ):
        if int(
            case_counts.get(
                case_type,
                0,
            )
        ) != EXPECTED_CASES_PER_TYPE:
            raise AssertionError(
                f"{case_type} count differs."
            )

    final_outputs = (
        DETAIL_NPY,
        DETAIL_CSV,
        SUMMARY_NPY,
        SUMMARY_CSV,
        FAILURE_NPY,
        FAILURE_CSV,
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
            "Final Stage-15f outputs already exist. "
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

    generation_hash = (
        sha256_file(
            CASE_INDEX_PATH
        )
    )
    assignment_hash = (
        sha256_file(
            ASSIGNMENT_PATH
        )
    )

    detail_parts: list[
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

        if (
            unit_name
            not in FORCE_UNITS
            and checkpoint_valid(
                unit_name=unit_name,
                generation_hash=(
                    generation_hash
                ),
                assignment_hash=(
                    assignment_hash
                ),
            )
        ):
            paths = unit_paths(
                unit_name
            )
            detail = read_table(
                paths["detail"]
            )
            summary = read_table(
                paths["summary"]
            )
            unit_manifest = load_json(
                paths["manifest"]
            )

            print(
                f"[{unit_name}] valid independent-audit checkpoint reused"
            )

        else:
            print("\n" + "#" * 120)
            print(
                f"AUDIT UNIT: {unit_name}"
            )
            print("#" * 120)

            (
                detail,
                summary,
                unit_manifest,
            ) = audit_unit(
                year=year,
                region=region,
                assignment=assignment,
                clean_index=clean_index,
                reference_index=(
                    reference_index
                ),
                case_index=case_index,
                time_gt=time_gt,
                event_gt=event_gt,
                generation_hash=(
                    generation_hash
                ),
                assignment_hash=(
                    assignment_hash
                ),
            )

            if unit_manifest[
                "status"
            ] != "passed":
                print(
                    f"[{unit_name}] unit audit completed with failures"
                )
            else:
                print(
                    f"[{unit_name}] UNIT INDEPENDENT AUDIT PASSED"
                )

        detail_parts.append(
            detail
        )
        summary_parts.append(
            summary
        )
        unit_manifests.append(
            unit_manifest
        )

    detail_all = pd.concat(
        detail_parts,
        ignore_index=True,
    ).sort_values(
        [
            "year",
            "region",
            "case_type",
            "case_uid",
        ]
    ).reset_index(drop=True)

    summary_all = pd.concat(
        summary_parts,
        ignore_index=True,
    ).sort_values(
        [
            "year",
            "region",
            "case_type",
        ]
    ).reset_index(drop=True)

    failures = detail_all[
        ~detail_all[
            "passed"
        ].astype(bool)
    ].copy().reset_index(
        drop=True
    )

    if len(detail_all) != (
        EXPECTED_CASES
    ):
        raise AssertionError(
            f"combined detail rows={len(detail_all)}"
        )

    save_table(
        detail_all,
        DETAIL_NPY,
        DETAIL_CSV,
    )
    save_table(
        summary_all,
        SUMMARY_NPY,
        SUMMARY_CSV,
    )
    save_table(
        failures,
        FAILURE_NPY,
        FAILURE_CSV,
    )

    injection_positive_times = int(
        time_gt[
            "injection_time_gt"
        ].sum()
    )
    parcel_positive_times = int(
        time_gt[
            "parcel_time_gt"
        ].sum()
    )

    overall_status = (
        "passed"
        if failures.empty
        else "failed"
    )

    audit_payload = {
        "status": overall_status,
        "created_at": datetime.now().isoformat(
            timespec="seconds"
        ),
        "project_root": str(
            PROJECT_ROOT
        ),
        "output_directory": str(
            OUT_DIR
        ),
        "input_hashes": {
            "assignment": (
                assignment_hash
            ),
            "assignment_audit": (
                sha256_file(
                    ASSIGNMENT_AUDIT_PATH
                )
            ),
            "clean_index": (
                sha256_file(
                    CLEAN_INDEX_PATH
                )
            ),
            "reference_index": (
                sha256_file(
                    REFERENCE_INDEX_PATH
                )
            ),
            "case_index": (
                generation_hash
            ),
            "time_ground_truth": (
                sha256_file(
                    TIME_GT_PATH
                )
            ),
            "event_ground_truth": (
                sha256_file(
                    EVENT_GT_PATH
                )
            ),
            "generation_audit": (
                sha256_file(
                    GENERATION_AUDIT_PATH
                )
            ),
        },
        "counts": {
            "audited_cases": int(
                len(detail_all)
            ),
            "passed_cases": int(
                detail_all[
                    "passed"
                ].sum()
            ),
            "failed_cases": int(
                len(failures)
            ),
            "NPZ_files_read": int(
                len(detail_all)
                * 3
            ),
            "time_ground_truth_rows": int(
                len(time_gt)
            ),
            "injection_positive_times": (
                injection_positive_times
            ),
            "parcel_positive_times": (
                parcel_positive_times
            ),
        },
        "maximum_differences": {
            column: (
                float(
                    pd.to_numeric(
                        detail_all[
                            column
                        ],
                        errors="coerce",
                    ).max()
                )
                if detail_all[
                    column
                ].notna().any()
                else np.nan
            )
            for column in (
                "maximum_clean_source_abs_diff",
                "maximum_target_curve_abs_diff",
                "maximum_reference_median_abs_diff",
                "maximum_reference_sigma_abs_diff",
                "maximum_injected_abs_diff",
            )
        },
        "maximum_case_clip_ratio": float(
            pd.to_numeric(
                detail_all[
                    "case_clip_ratio"
                ],
                errors="coerce",
            ).max()
        ),
        "maximum_time_clip_ratio": float(
            pd.to_numeric(
                detail_all[
                    "max_time_clip_ratio"
                ],
                errors="coerce",
            ).max()
        ),
        "outside_target_change_count": int(
            detail_all[
                "outside_target_change_count"
            ].sum()
        ),
        "all_clean_hashes_match": bool(
            detail_all[
                "clean_hash_match"
            ].astype(bool).all()
        ),
        "all_reference_hashes_match": bool(
            detail_all[
                "reference_hash_match"
            ].astype(bool).all()
        ),
        "all_injected_hashes_match": bool(
            detail_all[
                "injected_hash_match"
            ].astype(bool).all()
        ),
        "all_clean_sources_match": bool(
            detail_all[
                "clean_source_match"
            ].astype(bool).all()
        ),
        "all_target_curves_match": bool(
            detail_all[
                "target_curve_match"
            ].astype(bool).all()
        ),
        "all_reference_statistics_match": bool(
            detail_all[
                "reference_statistics_match"
            ].astype(bool).all()
        ),
        "all_injected_values_match": bool(
            detail_all[
                "injected_values_match"
            ].astype(bool).all()
        ),
        "all_masks_match": bool(
            detail_all[
                "masks_match"
            ].astype(bool).all()
        ),
        "all_time_ground_truth_match": bool(
            detail_all[
                "time_ground_truth_match"
            ].astype(bool).all()
        ),
        "all_event_ground_truth_match": bool(
            detail_all[
                "event_ground_truth_match"
            ].astype(bool).all()
        ),
        "all_assignment_rows_match": bool(
            detail_all[
                "assignment_match"
            ].astype(bool).all()
        ),
        "reference_fitted_from_injected": False,
        "source_stage3_read_only": True,
        "source_stage4_read_only": True,
        "independent_audit_completed": True,
        "detector_run": False,
        "unit_manifests": (
            unit_manifests
        ),
        "next_required_step": (
            "Run BA-PRPAD and the four frozen baselines on the independently "
            "audited 576-case benchmark, retaining method-time predictions "
            "and independent reference/model audit tables."
            if overall_status
            == "passed"
            else (
                "Resolve all rows in the failure table before running "
                "any detector."
            )
        ),
        "output_hashes": {
            "detail": sha256_file(
                DETAIL_NPY
            ),
            "summary": sha256_file(
                SUMMARY_NPY
            ),
            "failures": sha256_file(
                FAILURE_NPY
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
    print(
        "STAGE 15F INDEPENDENT FULL BENCHMARK AUDIT "
        f"{overall_status.upper()}"
    )
    print("=" * 120)
    print(
        f"Audited cases          : "
        f"{len(detail_all):,}"
    )
    print(
        f"NPZ files read         : "
        f"{len(detail_all) * 3:,}"
    )
    print(
        f"Passed cases           : "
        f"{int(detail_all['passed'].sum()):,}"
    )
    print(
        f"Failed cases           : "
        f"{len(failures):,}"
    )
    print(
        f"Time GT rows           : "
        f"{len(time_gt):,}"
    )
    print(
        f"Injection-positive times: "
        f"{injection_positive_times:,}"
    )
    print(
        f"Parcel-positive times  : "
        f"{parcel_positive_times:,}"
    )
    print(
        "Maximum clean-source diff: "
        f"{pd.to_numeric(detail_all['maximum_clean_source_abs_diff'], errors='coerce').max()}"
    )
    print(
        "Maximum reference sigma diff: "
        f"{pd.to_numeric(detail_all['maximum_reference_sigma_abs_diff'], errors='coerce').max()}"
    )
    print(
        "Maximum injected diff    : "
        f"{pd.to_numeric(detail_all['maximum_injected_abs_diff'], errors='coerce').max()}"
    )
    print(
        f"Outside-target changes  : "
        f"{int(detail_all['outside_target_change_count'].sum())}"
    )
    print(
        f"Failure table           : "
        f"{FAILURE_NPY}"
    )
    print(
        f"Audit JSON              : "
        f"{AUDIT_JSON}"
    )

    if not failures.empty:
        print("\nFAILURE PREVIEW")
        print(
            failures[
                [
                    "experiment_id",
                    "case_uid",
                    "case_type",
                    "errors",
                ]
            ].head(30).to_string(
                index=False
            )
        )

        raise RuntimeError(
            f"Independent audit failed for {len(failures)} cases. "
            "Do not run any detector."
        )


if __name__ == "__main__":
    main()
