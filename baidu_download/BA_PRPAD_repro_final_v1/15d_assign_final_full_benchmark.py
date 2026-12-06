# -*- coding: utf-8 -*-
"""Stage 15d: solve and freeze the final 576-case benchmark assignment.

Inputs
------
output_npy_v1/12_semisynthetic_benchmark_v1/
    full_candidate_feasibility_shortlist.npy
    full_candidate_pool_audit.json
    full_candidate_stratum_capacity.npy
    clip_feasibility_full_v1/
        full_clip_feasibility_by_target_stage.npy
        full_clip_feasibility_by_parcel.npy
        full_clip_feasibility_audit.json

Assignment design
-----------------
The final benchmark contains 576 independent holdout parcels:

- 96 cases per year-region unit;
- 32 core_level_shift, 32 boundary_only and 32 clean_control per unit;
- within every unit and every case type:
    * 8 cases in each boundary-ratio quartile;
    * 8 cases in each parcel-size quartile;
- for core and boundary cases:
    * each unit has 10 or 11 early/middle/late cases;
    * globally, each stage has exactly 64 cases for each injected case type.

The 4 x 4 boundary-size joint cells are not forced to equal counts. Their total
selection is kept as close as possible to the provisional Stage-15b joint-cell
allocation by a high-priority absolute-deviation objective.

Feasibility
-----------
- core_level_shift requires a primary clip-safe center window for the assigned
  event stage;
- boundary_only requires a primary clip-safe boundary window for the assigned
  event stage;
- clean_control requires no injection window and preferentially absorbs
  candidates with fewer feasible injection roles.

Optimization
------------
Two global mixed-integer linear programs are solved with
scipy.optimize.milp. All scientific balance and feasibility rules are hard
constraints.

Stage 1 minimizes the total absolute deviation from the provisional joint-cell
allocation. Stage 2 fixes that optimum exactly and then:
1. preserves flexible parcels for injected cases;
2. prefers lower-clipping, stricter and better-supported injection windows;
3. makes deterministic choices using the frozen priority order.

The two-stage solve avoids a numerically extreme big-M objective.

This stage does not generate clean/injected pixel NPZ files and does not run
any detector. It freezes case type and event-window assignments only.

Outputs
-------
output_npy_v1/12_semisynthetic_benchmark_v1/final_assignment_v1/
    full_benchmark_final_assignment_manifest.npy/.csv
    full_benchmark_event_window_plan.npy/.csv
    full_benchmark_assignment_balance_summary.npy/.csv
    full_benchmark_joint_cell_assignment.npy/.csv
    full_benchmark_assignment_solver_audit.npy/.csv
    full_benchmark_assignment_audit.json

Run from project root:
    python .\15d_assign_final_full_benchmark.py
"""

from __future__ import annotations

import hashlib
import json
import math
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_matrix, vstack

from npy_table_io import read_table, save_dataframe_npy


# =============================================================================
# Frozen design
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

STAGES = (
    "early",
    "middle",
    "late",
)

BOUNDARY_QUARTILES = (
    "Q1",
    "Q2",
    "Q3",
    "Q4",
)

SIZE_QUARTILES = (
    "Q1",
    "Q2",
    "Q3",
    "Q4",
)

ROLES = (
    "clean_control",
    "core_early",
    "core_middle",
    "core_late",
    "boundary_early",
    "boundary_middle",
    "boundary_late",
)

ROLE_METADATA = {
    "clean_control": {
        "case_type": "clean_control",
        "target_region": "",
        "event_stage": "",
    },
    "core_early": {
        "case_type": "core_level_shift",
        "target_region": "center",
        "event_stage": "early",
    },
    "core_middle": {
        "case_type": "core_level_shift",
        "target_region": "center",
        "event_stage": "middle",
    },
    "core_late": {
        "case_type": "core_level_shift",
        "target_region": "center",
        "event_stage": "late",
    },
    "boundary_early": {
        "case_type": "boundary_only",
        "target_region": "boundary",
        "event_stage": "early",
    },
    "boundary_middle": {
        "case_type": "boundary_only",
        "target_region": "boundary",
        "event_stage": "middle",
    },
    "boundary_late": {
        "case_type": "boundary_only",
        "target_region": "boundary",
        "event_stage": "late",
    },
}

FINAL_CASES_PER_UNIT = 96
FINAL_PER_CASE_TYPE_PER_UNIT = 32
FINAL_PER_CASE_TYPE_QUARTILE = 8

UNIT_STAGE_MIN = 10
UNIT_STAGE_MAX = 11
GLOBAL_STAGE_PER_INJECTED_TYPE = 64

EXPECTED_SHORTLIST_ROWS = 1152
EXPECTED_FINAL_ROWS = 576
EXPECTED_UNIT_COUNT = 6

ASSIGNMENT_SEED = 42
ASSIGNMENT_VERSION = "full_benchmark_assignment_v1"

PRIMARY_MAX_CASE_CLIP_RATIO = 0.05
PRIMARY_MAX_TIME_CLIP_RATIO = 0.10

# Secondary objective scales. Joint-cell deviation is optimized in a
# separate first MILP stage, so no numerically extreme big-M weight is used.
CLEAN_FLEXIBILITY_WEIGHT = 100.0
CLIP_CASE_WEIGHT = 10000.0
CLIP_TIME_WEIGHT = 1000.0
WINDOW_TIER_WEIGHT = 100.0
WINDOW_Z_WEIGHT = 1.0
WINDOW_SUPPORT_REWARD = 0.01
DETERMINISTIC_TIE_WEIGHT = 0.001

MILP_TIME_LIMIT_SECONDS = 1800.0
MILP_RELATIVE_GAP = 0.0

FORCE = False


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

CELL_CAPACITY_PATH = (
    BENCHMARK_DIR
    / "full_candidate_stratum_capacity.npy"
)

CLIP_DIR = (
    BENCHMARK_DIR
    / "clip_feasibility_full_v1"
)

TARGET_STAGE_PATH = (
    CLIP_DIR
    / "full_clip_feasibility_by_target_stage.npy"
)

PARCEL_FEASIBILITY_PATH = (
    CLIP_DIR
    / "full_clip_feasibility_by_parcel.npy"
)

CLIP_AUDIT_PATH = (
    CLIP_DIR
    / "full_clip_feasibility_audit.json"
)

OUT_DIR = (
    BENCHMARK_DIR
    / "final_assignment_v1"
)

MANIFEST_NPY = (
    OUT_DIR
    / "full_benchmark_final_assignment_manifest.npy"
)
MANIFEST_CSV = (
    OUT_DIR
    / "full_benchmark_final_assignment_manifest.csv"
)

WINDOW_PLAN_NPY = (
    OUT_DIR
    / "full_benchmark_event_window_plan.npy"
)
WINDOW_PLAN_CSV = (
    OUT_DIR
    / "full_benchmark_event_window_plan.csv"
)

BALANCE_NPY = (
    OUT_DIR
    / "full_benchmark_assignment_balance_summary.npy"
)
BALANCE_CSV = (
    OUT_DIR
    / "full_benchmark_assignment_balance_summary.csv"
)

JOINT_NPY = (
    OUT_DIR
    / "full_benchmark_joint_cell_assignment.npy"
)
JOINT_CSV = (
    OUT_DIR
    / "full_benchmark_joint_cell_assignment.csv"
)

SOLVER_NPY = (
    OUT_DIR
    / "full_benchmark_assignment_solver_audit.npy"
)
SOLVER_CSV = (
    OUT_DIR
    / "full_benchmark_assignment_solver_audit.csv"
)

AUDIT_JSON = (
    OUT_DIR
    / "full_benchmark_assignment_audit.json"
)


# =============================================================================
# Helpers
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
            examples = output.loc[
                mismatch,
                [
                    "year",
                    "region",
                    "experiment_id",
                ],
            ].head(10)

            raise AssertionError(
                "experiment_id differs from year_region:\n"
                + examples.to_string(index=False)
            )

        output["experiment_id"] = observed

    else:
        output.insert(
            2,
            "experiment_id",
            expected,
        )

    return output


def deterministic_fraction(
    parcel_uid: str,
    role: str,
) -> float:
    digest = hashlib.sha256(
        (
            f"{ASSIGNMENT_SEED}|"
            f"{parcel_uid}|{role}"
        ).encode("utf-8")
    ).digest()

    integer = int.from_bytes(
        digest[:8],
        byteorder="little",
        signed=False,
    )

    return integer / float(
        2**64 - 1
    )


def role_case_type(role: str) -> str:
    return str(
        ROLE_METADATA[role][
            "case_type"
        ]
    )


def role_target(role: str) -> str:
    return str(
        ROLE_METADATA[role][
            "target_region"
        ]
    )


def role_stage(role: str) -> str:
    return str(
        ROLE_METADATA[role][
            "event_stage"
        ]
    )


def injected_role(
    case_type: str,
    stage: str,
) -> str:
    if case_type == "core_level_shift":
        return f"core_{stage}"

    if case_type == "boundary_only":
        return f"boundary_{stage}"

    raise ValueError(
        f"No injected role for case type {case_type}."
    )


def add_linear_row(
    *,
    row_entries: list[
        tuple[int, float]
    ],
    lower: float,
    upper: float,
    row_number: int,
    matrix_rows: list[int],
    matrix_columns: list[int],
    matrix_values: list[float],
    lower_bounds: list[float],
    upper_bounds: list[float],
) -> int:
    for column, value in row_entries:
        if value == 0:
            continue

        matrix_rows.append(
            row_number
        )
        matrix_columns.append(
            int(column)
        )
        matrix_values.append(
            float(value)
        )

    lower_bounds.append(
        float(lower)
    )
    upper_bounds.append(
        float(upper)
    )

    return row_number + 1


def summarize_balance(
    assignment: pd.DataFrame,
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []

    for year, region in UNITS:
        unit_name = f"{year}_{region}"

        unit = assignment[
            assignment["experiment_id"].eq(
                unit_name
            )
        ]

        rows.append(
            {
                "scope": "unit",
                "experiment_id": unit_name,
                "case_type": "all",
                "dimension": "total",
                "level": "all",
                "count": int(len(unit)),
                "expected_min": (
                    FINAL_CASES_PER_UNIT
                ),
                "expected_max": (
                    FINAL_CASES_PER_UNIT
                ),
                "passed": bool(
                    len(unit)
                    == FINAL_CASES_PER_UNIT
                ),
            }
        )

        for case_type in CASE_TYPES:
            subset = unit[
                unit["case_type"].eq(
                    case_type
                )
            ]

            rows.append(
                {
                    "scope": "unit_case_type",
                    "experiment_id": unit_name,
                    "case_type": case_type,
                    "dimension": "total",
                    "level": "all",
                    "count": int(len(subset)),
                    "expected_min": (
                        FINAL_PER_CASE_TYPE_PER_UNIT
                    ),
                    "expected_max": (
                        FINAL_PER_CASE_TYPE_PER_UNIT
                    ),
                    "passed": bool(
                        len(subset)
                        == FINAL_PER_CASE_TYPE_PER_UNIT
                    ),
                }
            )

            for quartile in (
                BOUNDARY_QUARTILES
            ):
                count = int(
                    subset[
                        "boundary_ratio_quartile"
                    ].eq(
                        quartile
                    ).sum()
                )

                rows.append(
                    {
                        "scope": "unit_case_type",
                        "experiment_id": unit_name,
                        "case_type": case_type,
                        "dimension": (
                            "boundary_ratio_quartile"
                        ),
                        "level": quartile,
                        "count": count,
                        "expected_min": (
                            FINAL_PER_CASE_TYPE_QUARTILE
                        ),
                        "expected_max": (
                            FINAL_PER_CASE_TYPE_QUARTILE
                        ),
                        "passed": bool(
                            count
                            == FINAL_PER_CASE_TYPE_QUARTILE
                        ),
                    }
                )

            for quartile in (
                SIZE_QUARTILES
            ):
                count = int(
                    subset[
                        "size_quartile"
                    ].eq(
                        quartile
                    ).sum()
                )

                rows.append(
                    {
                        "scope": "unit_case_type",
                        "experiment_id": unit_name,
                        "case_type": case_type,
                        "dimension": (
                            "size_quartile"
                        ),
                        "level": quartile,
                        "count": count,
                        "expected_min": (
                            FINAL_PER_CASE_TYPE_QUARTILE
                        ),
                        "expected_max": (
                            FINAL_PER_CASE_TYPE_QUARTILE
                        ),
                        "passed": bool(
                            count
                            == FINAL_PER_CASE_TYPE_QUARTILE
                        ),
                    }
                )

            if case_type in (
                INJECTED_CASE_TYPES
            ):
                for stage in STAGES:
                    count = int(
                        subset[
                            "event_stage"
                        ].eq(
                            stage
                        ).sum()
                    )

                    rows.append(
                        {
                            "scope": "unit_case_type",
                            "experiment_id": unit_name,
                            "case_type": case_type,
                            "dimension": "event_stage",
                            "level": stage,
                            "count": count,
                            "expected_min": (
                                UNIT_STAGE_MIN
                            ),
                            "expected_max": (
                                UNIT_STAGE_MAX
                            ),
                            "passed": bool(
                                UNIT_STAGE_MIN
                                <= count
                                <= UNIT_STAGE_MAX
                            ),
                        }
                    )

    for case_type in (
        INJECTED_CASE_TYPES
    ):
        subset = assignment[
            assignment["case_type"].eq(
                case_type
            )
        ]

        for stage in STAGES:
            count = int(
                subset[
                    "event_stage"
                ].eq(
                    stage
                ).sum()
            )

            rows.append(
                {
                    "scope": "global_case_type",
                    "experiment_id": "all",
                    "case_type": case_type,
                    "dimension": "event_stage",
                    "level": stage,
                    "count": count,
                    "expected_min": (
                        GLOBAL_STAGE_PER_INJECTED_TYPE
                    ),
                    "expected_max": (
                        GLOBAL_STAGE_PER_INJECTED_TYPE
                    ),
                    "passed": bool(
                        count
                        == GLOBAL_STAGE_PER_INJECTED_TYPE
                    ),
                }
            )

    return pd.DataFrame(rows)


# =============================================================================
# Main
# =============================================================================
def main() -> None:
    print("=" * 120)
    print("STAGE 15D — FINAL 576-CASE BENCHMARK ASSIGNMENT")
    print("=" * 120)
    print(f"Project root       : {PROJECT_ROOT}")
    print(f"Shortlist          : {SHORTLIST_PATH}")
    print(f"Feasibility table  : {TARGET_STAGE_PATH}")
    print(f"Output directory   : {OUT_DIR}")
    print(f"Final cases        : {EXPECTED_FINAL_ROWS}")
    print(f"Cases per unit     : {FINAL_CASES_PER_UNIT}")
    print(
        "Case types/unit    : "
        f"{FINAL_PER_CASE_TYPE_PER_UNIT} each"
    )
    print(
        "Quartiles/type/unit: "
        f"{FINAL_PER_CASE_TYPE_QUARTILE} each"
    )
    print(
        "Global stages/type : "
        f"{GLOBAL_STAGE_PER_INJECTED_TYPE} each"
    )
    print(f"Force              : {FORCE}")
    print("=" * 120)

    for path in (
        SHORTLIST_PATH,
        POOL_AUDIT_PATH,
        CELL_CAPACITY_PATH,
        TARGET_STAGE_PATH,
        PARCEL_FEASIBILITY_PATH,
        CLIP_AUDIT_PATH,
    ):
        require_path(path)

    pool_audit = load_json(
        POOL_AUDIT_PATH
    )
    clip_audit = load_json(
        CLIP_AUDIT_PATH
    )

    if pool_audit.get("status") != "passed":
        raise AssertionError(
            "Stage-15b audit did not pass."
        )

    if clip_audit.get("status") != "passed":
        raise AssertionError(
            "Stage-15c audit did not pass."
        )

    if not bool(
        clip_audit.get(
            "no_case_type_assigned",
            False,
        )
    ):
        raise AssertionError(
            "Stage-15c unexpectedly assigned case types."
        )

    if not bool(
        clip_audit.get(
            "no_injection_generated",
            False,
        )
    ):
        raise AssertionError(
            "Stage-15c unexpectedly generated injections."
        )

    output_paths = (
        MANIFEST_NPY,
        MANIFEST_CSV,
        WINDOW_PLAN_NPY,
        WINDOW_PLAN_CSV,
        BALANCE_NPY,
        BALANCE_CSV,
        JOINT_NPY,
        JOINT_CSV,
        SOLVER_NPY,
        SOLVER_CSV,
        AUDIT_JSON,
    )

    existing = [
        path
        for path in output_paths
        if path.exists()
    ]

    if existing and not FORCE:
        raise FileExistsError(
            "Stage-15d outputs already exist. Move the final_assignment_v1 "
            "directory aside before rerunning:\n"
            + "\n".join(
                str(path)
                for path in existing
            )
        )

    if FORCE:
        for path in existing:
            path.unlink()

    shortlist = normalize_identity(
        read_table(
            SHORTLIST_PATH
        )
    )

    feasibility = normalize_identity(
        read_table(
            TARGET_STAGE_PATH
        )
    )

    parcel_feasibility = normalize_identity(
        read_table(
            PARCEL_FEASIBILITY_PATH
        )
    )

    cell_capacity = normalize_identity(
        read_table(
            CELL_CAPACITY_PATH
        )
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
            "boundary_ratio",
            "boundary_ratio_quartile",
            "size_quartile",
            "deterministic_priority",
            "shortlist_rank_within_stratum",
            "provisional_final_cell_quota",
            "allocated_shortlist_cell_quota",
            "source_stage3_path",
            "pixel_count",
            "center_count",
            "boundary_count",
            "time_count",
            "reference_parcel_count",
            "development_pilot_member",
        },
        "Stage-15b shortlist",
    )

    require_columns(
        feasibility,
        {
            "year",
            "region",
            "experiment_id",
            "parcel_uid",
            "target_region",
            "event_stage",
            "has_primary_clip_safe_window",
            "primary_window_count",
            "best_primary_case_clip_ratio",
            "best_primary_max_time_clip_ratio",
            "best_primary_window_tier",
            "best_primary_window_tier_index",
            "best_primary_window_actual_max_abs_z",
            "best_primary_event_start_index",
            "best_primary_event_end_index",
            "best_primary_event_start_time_column",
            "best_primary_event_end_time_column",
            "best_primary_intended_observation_count",
            "best_primary_floor_clipped_observation_count",
            "best_primary_per_time_intended_counts",
            "best_primary_per_time_clipped_counts",
            "best_primary_per_time_clip_ratios",
            "severity_sigma",
            "duration_valid_times",
            "spatial_coverage",
        },
        "Stage-15c target-stage table",
    )

    require_columns(
        parcel_feasibility,
        {
            "parcel_uid",
            "center_clip_safe_stage_count",
            "boundary_clip_safe_stage_count",
        },
        "Stage-15c parcel feasibility",
    )

    require_columns(
        cell_capacity,
        {
            "experiment_id",
            "boundary_ratio_quartile",
            "size_quartile",
            "provisional_final_cell_quota",
        },
        "Stage-15b cell allocation",
    )

    if len(shortlist) != EXPECTED_SHORTLIST_ROWS:
        raise AssertionError(
            f"Shortlist rows={len(shortlist)}, "
            f"expected={EXPECTED_SHORTLIST_ROWS}."
        )

    if shortlist["parcel_uid"].duplicated().any():
        raise AssertionError(
            "Shortlist parcel_uid is duplicated."
        )

    if shortlist[
        "development_pilot_member"
    ].astype(bool).any():
        raise AssertionError(
            "Development-pilot parcel leaked into shortlist."
        )

    if feasibility[
        [
            "parcel_uid",
            "target_region",
            "event_stage",
        ]
    ].duplicated().any():
        raise AssertionError(
            "Target-stage feasibility keys are duplicated."
        )

    if not set(
        shortlist["parcel_uid"]
    ).issubset(
        set(
            feasibility["parcel_uid"]
        )
    ):
        raise AssertionError(
            "A shortlist parcel is absent from Stage-15c feasibility."
        )

    expected_units = {
        f"{year}_{region}"
        for year, region in UNITS
    }

    if set(
        shortlist["experiment_id"]
    ) != expected_units:
        raise AssertionError(
            "Shortlist unit set is incorrect."
        )

    # ------------------------------------------------------------------
    # Build candidate-role variables.
    # ------------------------------------------------------------------
    shortlist = shortlist.sort_values(
        [
            "experiment_id",
            "deterministic_priority",
            "parcel_uid",
        ]
    ).reset_index(drop=True)

    candidate_index = {
        str(parcel_uid): index
        for index, parcel_uid in enumerate(
            shortlist["parcel_uid"]
        )
    }

    feasibility_index = (
        feasibility.set_index(
            [
                "parcel_uid",
                "target_region",
                "event_stage",
            ],
            verify_integrity=True,
        )
    )

    parcel_flex = (
        feasibility[
            feasibility[
                "has_primary_clip_safe_window"
            ].astype(bool)
        ]
        .groupby(
            "parcel_uid"
        )
        .size()
        .reindex(
            shortlist[
                "parcel_uid"
            ],
            fill_value=0,
        )
        .astype(np.int64)
        .to_numpy()
    )

    n_candidates = len(shortlist)
    n_roles = len(ROLES)
    n_binary = (
        n_candidates
        * n_roles
    )

    role_index = {
        role: index
        for index, role in enumerate(
            ROLES
        )
    }

    def x_index(
        candidate_number: int,
        role: str,
    ) -> int:
        return (
            candidate_number
            * n_roles
            + role_index[role]
        )

    # Joint-cell deviation variables: positive and negative.
    cell_keys: list[
        tuple[str, str, str]
    ] = []

    for year, region in UNITS:
        unit_name = f"{year}_{region}"

        for boundary_quartile in (
            BOUNDARY_QUARTILES
        ):
            for size_quartile in (
                SIZE_QUARTILES
            ):
                cell_keys.append(
                    (
                        unit_name,
                        boundary_quartile,
                        size_quartile,
                    )
                )

    d_pos_index: dict[
        tuple[str, str, str],
        int,
    ] = {}

    d_neg_index: dict[
        tuple[str, str, str],
        int,
    ] = {}

    variable_count = n_binary

    for cell_key in cell_keys:
        d_pos_index[
            cell_key
        ] = variable_count
        variable_count += 1

        d_neg_index[
            cell_key
        ] = variable_count
        variable_count += 1

    primary_objective = np.zeros(
        variable_count,
        dtype=np.float64,
    )

    secondary_objective = np.zeros(
        variable_count,
        dtype=np.float64,
    )

    lower_variable = np.zeros(
        variable_count,
        dtype=np.float64,
    )

    upper_variable = np.full(
        variable_count,
        np.inf,
        dtype=np.float64,
    )

    integrality = np.zeros(
        variable_count,
        dtype=np.int32,
    )

    integrality[
        :n_binary
    ] = 1

    upper_variable[
        :n_binary
    ] = 1.0

    candidate_role_available = np.zeros(
        (
            n_candidates,
            n_roles,
        ),
        dtype=bool,
    )

    candidate_role_cost = np.full(
        (
            n_candidates,
            n_roles,
        ),
        np.nan,
        dtype=np.float64,
    )

    for candidate_number, candidate in (
        shortlist.iterrows()
    ):
        parcel_uid = str(
            candidate[
                "parcel_uid"
            ]
        )

        flexibility = int(
            parcel_flex[
                candidate_number
            ]
        )

        for role in ROLES:
            variable = x_index(
                candidate_number,
                role,
            )

            tie_cost = (
                DETERMINISTIC_TIE_WEIGHT
                * deterministic_fraction(
                    parcel_uid,
                    role,
                )
            )

            if role == "clean_control":
                available = True

                cost = (
                    CLEAN_FLEXIBILITY_WEIGHT
                    * flexibility
                    + tie_cost
                )

            else:
                target_region = role_target(
                    role
                )
                event_stage = role_stage(
                    role
                )

                key = (
                    parcel_uid,
                    target_region,
                    event_stage,
                )

                if key not in feasibility_index.index:
                    raise KeyError(
                        f"Missing feasibility row: {key}"
                    )

                row = feasibility_index.loc[
                    key
                ]

                available = bool(
                    row[
                        "has_primary_clip_safe_window"
                    ]
                )

                if available:
                    case_clip = float(
                        row[
                            "best_primary_case_clip_ratio"
                        ]
                    )

                    time_clip = float(
                        row[
                            "best_primary_max_time_clip_ratio"
                        ]
                    )

                    tier_index = int(
                        row[
                            "best_primary_window_tier_index"
                        ]
                    )

                    actual_z = float(
                        row[
                            "best_primary_window_actual_max_abs_z"
                        ]
                    )

                    window_count = int(
                        row[
                            "primary_window_count"
                        ]
                    )

                    if (
                        case_clip
                        > PRIMARY_MAX_CASE_CLIP_RATIO
                        + 1e-12
                    ):
                        raise AssertionError(
                            f"{key}: primary case clip exceeds limit."
                        )

                    if (
                        time_clip
                        > PRIMARY_MAX_TIME_CLIP_RATIO
                        + 1e-12
                    ):
                        raise AssertionError(
                            f"{key}: primary time clip exceeds limit."
                        )

                    cost = (
                        CLIP_CASE_WEIGHT
                        * case_clip
                        + CLIP_TIME_WEIGHT
                        * time_clip
                        + WINDOW_TIER_WEIGHT
                        * max(
                            0,
                            tier_index - 1,
                        )
                        + WINDOW_Z_WEIGHT
                        * actual_z
                        - WINDOW_SUPPORT_REWARD
                        * min(
                            window_count,
                            10000,
                        )
                        + tie_cost
                    )

                else:
                    cost = 0.0

            candidate_role_available[
                candidate_number,
                role_index[role],
            ] = available

            candidate_role_cost[
                candidate_number,
                role_index[role],
            ] = cost

            secondary_objective[
                variable
            ] = cost

            if not available:
                upper_variable[
                    variable
                ] = 0.0

    for cell_key in cell_keys:
        primary_objective[
            d_pos_index[
                cell_key
            ]
        ] = 1.0

        primary_objective[
            d_neg_index[
                cell_key
            ]
        ] = 1.0

    # ------------------------------------------------------------------
    # Build hard constraints.
    # ------------------------------------------------------------------
    matrix_rows: list[int] = []
    matrix_columns: list[int] = []
    matrix_values: list[float] = []
    lower_bounds: list[float] = []
    upper_bounds: list[float] = []

    row_number = 0

    # Each parcel can be assigned at most one role.
    for candidate_number in range(
        n_candidates
    ):
        entries = [
            (
                x_index(
                    candidate_number,
                    role,
                ),
                1.0,
            )
            for role in ROLES
        ]

        row_number = add_linear_row(
            row_entries=entries,
            lower=0.0,
            upper=1.0,
            row_number=row_number,
            matrix_rows=matrix_rows,
            matrix_columns=matrix_columns,
            matrix_values=matrix_values,
            lower_bounds=lower_bounds,
            upper_bounds=upper_bounds,
        )

    # Exact unit x case-type totals.
    for year, region in UNITS:
        unit_name = f"{year}_{region}"

        unit_candidates = shortlist.index[
            shortlist[
                "experiment_id"
            ].eq(
                unit_name
            )
        ].tolist()

        for case_type in CASE_TYPES:
            matching_roles = [
                role
                for role in ROLES
                if role_case_type(
                    role
                )
                == case_type
            ]

            entries = [
                (
                    x_index(
                        candidate_number,
                        role,
                    ),
                    1.0,
                )
                for candidate_number in (
                    unit_candidates
                )
                for role in matching_roles
            ]

            row_number = add_linear_row(
                row_entries=entries,
                lower=(
                    FINAL_PER_CASE_TYPE_PER_UNIT
                ),
                upper=(
                    FINAL_PER_CASE_TYPE_PER_UNIT
                ),
                row_number=row_number,
                matrix_rows=matrix_rows,
                matrix_columns=matrix_columns,
                matrix_values=matrix_values,
                lower_bounds=lower_bounds,
                upper_bounds=upper_bounds,
            )

    # Exact case-type balance within boundary quartiles.
    for year, region in UNITS:
        unit_name = f"{year}_{region}"

        for case_type in CASE_TYPES:
            matching_roles = [
                role
                for role in ROLES
                if role_case_type(
                    role
                )
                == case_type
            ]

            for quartile in (
                BOUNDARY_QUARTILES
            ):
                candidates = shortlist.index[
                    shortlist[
                        "experiment_id"
                    ].eq(
                        unit_name
                    )
                    & shortlist[
                        "boundary_ratio_quartile"
                    ].eq(
                        quartile
                    )
                ].tolist()

                entries = [
                    (
                        x_index(
                            candidate_number,
                            role,
                        ),
                        1.0,
                    )
                    for candidate_number in (
                        candidates
                    )
                    for role in matching_roles
                ]

                row_number = add_linear_row(
                    row_entries=entries,
                    lower=(
                        FINAL_PER_CASE_TYPE_QUARTILE
                    ),
                    upper=(
                        FINAL_PER_CASE_TYPE_QUARTILE
                    ),
                    row_number=row_number,
                    matrix_rows=matrix_rows,
                    matrix_columns=matrix_columns,
                    matrix_values=matrix_values,
                    lower_bounds=lower_bounds,
                    upper_bounds=upper_bounds,
                )

    # Exact case-type balance within size quartiles.
    for year, region in UNITS:
        unit_name = f"{year}_{region}"

        for case_type in CASE_TYPES:
            matching_roles = [
                role
                for role in ROLES
                if role_case_type(
                    role
                )
                == case_type
            ]

            for quartile in (
                SIZE_QUARTILES
            ):
                candidates = shortlist.index[
                    shortlist[
                        "experiment_id"
                    ].eq(
                        unit_name
                    )
                    & shortlist[
                        "size_quartile"
                    ].eq(
                        quartile
                    )
                ].tolist()

                entries = [
                    (
                        x_index(
                            candidate_number,
                            role,
                        ),
                        1.0,
                    )
                    for candidate_number in (
                        candidates
                    )
                    for role in matching_roles
                ]

                row_number = add_linear_row(
                    row_entries=entries,
                    lower=(
                        FINAL_PER_CASE_TYPE_QUARTILE
                    ),
                    upper=(
                        FINAL_PER_CASE_TYPE_QUARTILE
                    ),
                    row_number=row_number,
                    matrix_rows=matrix_rows,
                    matrix_columns=matrix_columns,
                    matrix_values=matrix_values,
                    lower_bounds=lower_bounds,
                    upper_bounds=upper_bounds,
                )

    # Every injected type has 10 or 11 cases per stage in each unit.
    for year, region in UNITS:
        unit_name = f"{year}_{region}"

        unit_candidates = shortlist.index[
            shortlist[
                "experiment_id"
            ].eq(
                unit_name
            )
        ].tolist()

        for case_type in (
            INJECTED_CASE_TYPES
        ):
            for stage in STAGES:
                role = injected_role(
                    case_type,
                    stage,
                )

                entries = [
                    (
                        x_index(
                            candidate_number,
                            role,
                        ),
                        1.0,
                    )
                    for candidate_number in (
                        unit_candidates
                    )
                ]

                row_number = add_linear_row(
                    row_entries=entries,
                    lower=UNIT_STAGE_MIN,
                    upper=UNIT_STAGE_MAX,
                    row_number=row_number,
                    matrix_rows=matrix_rows,
                    matrix_columns=matrix_columns,
                    matrix_values=matrix_values,
                    lower_bounds=lower_bounds,
                    upper_bounds=upper_bounds,
                )

    # Globally, every stage has exactly 64 cases for each injected type.
    for case_type in (
        INJECTED_CASE_TYPES
    ):
        for stage in STAGES:
            role = injected_role(
                case_type,
                stage,
            )

            entries = [
                (
                    x_index(
                        candidate_number,
                        role,
                    ),
                    1.0,
                )
                for candidate_number in range(
                    n_candidates
                )
            ]

            row_number = add_linear_row(
                row_entries=entries,
                lower=(
                    GLOBAL_STAGE_PER_INJECTED_TYPE
                ),
                upper=(
                    GLOBAL_STAGE_PER_INJECTED_TYPE
                ),
                row_number=row_number,
                matrix_rows=matrix_rows,
                matrix_columns=matrix_columns,
                matrix_values=matrix_values,
                lower_bounds=lower_bounds,
                upper_bounds=upper_bounds,
            )

    # Absolute deviation from provisional total joint-cell quota.
    cell_target_lookup: dict[
        tuple[str, str, str],
        int,
    ] = {}

    for cell_key in cell_keys:
        (
            unit_name,
            boundary_quartile,
            size_quartile,
        ) = cell_key

        rows = cell_capacity[
            cell_capacity[
                "experiment_id"
            ].eq(
                unit_name
            )
            & cell_capacity[
                "boundary_ratio_quartile"
            ].eq(
                boundary_quartile
            )
            & cell_capacity[
                "size_quartile"
            ].eq(
                size_quartile
            )
        ]

        if len(rows) != 1:
            raise AssertionError(
                f"Joint-cell target rows for {cell_key}: "
                f"{len(rows)}"
            )

        target = int(
            rows.iloc[0][
                "provisional_final_cell_quota"
            ]
        )

        cell_target_lookup[
            cell_key
        ] = target

        candidates = shortlist.index[
            shortlist[
                "experiment_id"
            ].eq(
                unit_name
            )
            & shortlist[
                "boundary_ratio_quartile"
            ].eq(
                boundary_quartile
            )
            & shortlist[
                "size_quartile"
            ].eq(
                size_quartile
            )
        ].tolist()

        entries = [
            (
                x_index(
                    candidate_number,
                    role,
                ),
                1.0,
            )
            for candidate_number in candidates
            for role in ROLES
        ]

        entries.extend(
            [
                (
                    d_pos_index[
                        cell_key
                    ],
                    -1.0,
                ),
                (
                    d_neg_index[
                        cell_key
                    ],
                    1.0,
                ),
            ]
        )

        row_number = add_linear_row(
            row_entries=entries,
            lower=target,
            upper=target,
            row_number=row_number,
            matrix_rows=matrix_rows,
            matrix_columns=matrix_columns,
            matrix_values=matrix_values,
            lower_bounds=lower_bounds,
            upper_bounds=upper_bounds,
        )

    constraint_matrix = coo_matrix(
        (
            matrix_values,
            (
                matrix_rows,
                matrix_columns,
            ),
        ),
        shape=(
            row_number,
            variable_count,
        ),
        dtype=np.float64,
    ).tocsr()

    constraints = LinearConstraint(
        constraint_matrix,
        lb=np.asarray(
            lower_bounds,
            dtype=np.float64,
        ),
        ub=np.asarray(
            upper_bounds,
            dtype=np.float64,
        ),
    )

    bounds = Bounds(
        lb=lower_variable,
        ub=upper_variable,
    )

    print("\nMILP MODEL")
    print(f"Binary variables    : {n_binary:,}")
    print(
        f"Deviation variables : "
        f"{variable_count - n_binary:,}"
    )
    print(f"Base constraints    : {row_number:,}")
    print(
        "Available role variables: "
        f"{int(candidate_role_available.sum()):,}/"
        f"{n_binary:,}"
    )

    # ------------------------------------------------------------------
    # MILP stage 1: minimize total absolute joint-cell deviation.
    # ------------------------------------------------------------------
    print(
        "MILP stage 1/2: minimizing joint-cell absolute deviation..."
    )

    primary_started_at = datetime.now()

    primary_result = milp(
        c=primary_objective,
        integrality=integrality,
        bounds=bounds,
        constraints=constraints,
        options={
            "disp": True,
            "presolve": True,
            "time_limit": (
                MILP_TIME_LIMIT_SECONDS
            ),
            "mip_rel_gap": 0.0,
        },
    )

    primary_ended_at = datetime.now()
    primary_elapsed_seconds = (
        primary_ended_at
        - primary_started_at
    ).total_seconds()

    if not bool(
        primary_result.success
    ):
        raise RuntimeError(
            "Primary joint-deviation MILP failed. "
            f"status={primary_result.status}, "
            f"message={primary_result.message}"
        )

    minimum_joint_deviation = int(
        round(
            float(
                primary_result.fun
            )
        )
    )

    if not math.isclose(
        float(
            primary_result.fun
        ),
        float(
            minimum_joint_deviation
        ),
        rel_tol=0.0,
        abs_tol=1e-6,
    ):
        raise AssertionError(
            "Primary joint-deviation optimum is not integral: "
            f"{primary_result.fun}"
        )

    print(
        "Minimum total absolute joint-cell deviation: "
        f"{minimum_joint_deviation}"
    )

    # Add an equality fixing the primary optimum before optimizing quality.
    deviation_columns = [
        d_pos_index[cell_key]
        for cell_key in cell_keys
    ] + [
        d_neg_index[cell_key]
        for cell_key in cell_keys
    ]

    deviation_row = coo_matrix(
        (
            np.ones(
                len(deviation_columns),
                dtype=np.float64,
            ),
            (
                np.zeros(
                    len(deviation_columns),
                    dtype=np.int32,
                ),
                np.asarray(
                    deviation_columns,
                    dtype=np.int32,
                ),
            ),
        ),
        shape=(1, variable_count),
        dtype=np.float64,
    ).tocsr()

    secondary_matrix = vstack(
        [
            constraint_matrix,
            deviation_row,
        ],
        format="csr",
    )

    secondary_lower = np.concatenate(
        [
            np.asarray(
                lower_bounds,
                dtype=np.float64,
            ),
            np.asarray(
                [
                    minimum_joint_deviation
                ],
                dtype=np.float64,
            ),
        ]
    )

    secondary_upper = np.concatenate(
        [
            np.asarray(
                upper_bounds,
                dtype=np.float64,
            ),
            np.asarray(
                [
                    minimum_joint_deviation
                ],
                dtype=np.float64,
            ),
        ]
    )

    secondary_constraints = LinearConstraint(
        secondary_matrix,
        lb=secondary_lower,
        ub=secondary_upper,
    )

    # ------------------------------------------------------------------
    # MILP stage 2: optimize assignment/window quality at fixed deviation.
    # ------------------------------------------------------------------
    print(
        "MILP stage 2/2: optimizing assignment and window quality..."
    )

    secondary_started_at = datetime.now()

    result = milp(
        c=secondary_objective,
        integrality=integrality,
        bounds=bounds,
        constraints=secondary_constraints,
        options={
            "disp": True,
            "presolve": True,
            "time_limit": (
                MILP_TIME_LIMIT_SECONDS
            ),
            "mip_rel_gap": (
                MILP_RELATIVE_GAP
            ),
        },
    )

    secondary_ended_at = datetime.now()
    secondary_elapsed_seconds = (
        secondary_ended_at
        - secondary_started_at
    ).total_seconds()

    elapsed_seconds = (
        primary_elapsed_seconds
        + secondary_elapsed_seconds
    )

    if not bool(
        result.success
    ):
        raise RuntimeError(
            "Secondary assignment-quality MILP failed. "
            f"status={result.status}, "
            f"message={result.message}"
        )

    solution = np.asarray(
        result.x,
        dtype=np.float64,
    )

    binary_solution = solution[
        :n_binary
    ].reshape(
        n_candidates,
        n_roles,
    )

    if np.any(
        (
            binary_solution
            > 1e-6
        )
        & (
            binary_solution
            < 1.0 - 1e-6
        )
    ):
        raise AssertionError(
            "MILP returned a fractional binary assignment."
        )

    # ------------------------------------------------------------------
    # Build final assignment and event-window plan.
    # ------------------------------------------------------------------
    assignment_rows: list[
        dict[str, Any]
    ] = []

    window_rows: list[
        dict[str, Any]
    ] = []

    for candidate_number, candidate in (
        shortlist.iterrows()
    ):
        chosen_role_indices = np.flatnonzero(
            binary_solution[
                candidate_number,
                :,
            ]
            > 0.5
        )

        if len(
            chosen_role_indices
        ) > 1:
            raise AssertionError(
                f"{candidate['parcel_uid']}: multiple roles selected."
            )

        if len(
            chosen_role_indices
        ) == 0:
            continue

        role = ROLES[
            int(
                chosen_role_indices[0]
            )
        ]

        case_type = role_case_type(
            role
        )

        target_region = role_target(
            role
        )

        event_stage = role_stage(
            role
        )

        parcel_uid = str(
            candidate[
                "parcel_uid"
            ]
        )

        case_uid = (
            f"{parcel_uid}|seed{ASSIGNMENT_SEED}|"
            f"{case_type}|{ASSIGNMENT_VERSION}"
        )

        common = {
            "year": str(
                candidate["year"]
            ),
            "region": str(
                candidate["region"]
            ),
            "experiment_id": str(
                candidate[
                    "experiment_id"
                ]
            ),
            "file": str(
                candidate["file"]
            ),
            "parcel_id": int(
                candidate[
                    "parcel_id"
                ]
            ),
            "crop_label": int(
                candidate[
                    "crop_label"
                ]
            ),
            "parcel_uid": parcel_uid,
            "case_uid": case_uid,
            "case_type": case_type,
            "assigned_role": role,
            "target_region": target_region,
            "event_stage": event_stage,
            "assignment_seed": (
                ASSIGNMENT_SEED
            ),
            "assignment_version": (
                ASSIGNMENT_VERSION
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
                candidate[
                    "source_stage3_path"
                ]
            ),
            "pixel_count": int(
                candidate[
                    "pixel_count"
                ]
            ),
            "center_count": int(
                candidate[
                    "center_count"
                ]
            ),
            "boundary_count": int(
                candidate[
                    "boundary_count"
                ]
            ),
            "time_count": int(
                candidate[
                    "time_count"
                ]
            ),
            "reference_parcel_count": int(
                candidate[
                    "reference_parcel_count"
                ]
            ),
            "development_pilot_member": bool(
                candidate[
                    "development_pilot_member"
                ]
            ),
            "role_objective_cost": float(
                candidate_role_cost[
                    candidate_number,
                    role_index[role],
                ]
            ),
        }

        if case_type == "clean_control":
            window = {
                "has_injection": False,
                "severity_sigma": np.nan,
                "duration_valid_times": 0,
                "spatial_coverage": np.nan,
                "event_start_index": -1,
                "event_end_index": -1,
                "event_start_time_column": "",
                "event_end_time_column": "",
                "event_time_indices_zero_based": "",
                "event_time_columns": "",
                "window_tier": "",
                "window_tier_index": -1,
                "window_actual_max_abs_z": np.nan,
                "primary_window_count": 0,
                "case_clip_ratio": np.nan,
                "max_time_clip_ratio": np.nan,
                "intended_observation_count": 0,
                "floor_clipped_observation_count": 0,
                "per_time_intended_counts": "",
                "per_time_clipped_counts": "",
                "per_time_clip_ratios": "",
                "window_verified_primary_clip_safe": True,
            }

        else:
            key = (
                parcel_uid,
                target_region,
                event_stage,
            )

            row = feasibility_index.loc[
                key
            ]

            if not bool(
                row[
                    "has_primary_clip_safe_window"
                ]
            ):
                raise AssertionError(
                    f"Chosen injected role is not clip-safe: {key}"
                )

            start_index = int(
                row[
                    "best_primary_event_start_index"
                ]
            )

            end_index = int(
                row[
                    "best_primary_event_end_index"
                ]
            )

            duration = int(
                row[
                    "duration_valid_times"
                ]
            )

            indices = list(
                range(
                    start_index,
                    end_index + 1,
                )
            )

            if len(indices) != duration:
                raise AssertionError(
                    f"{key}: event duration mismatch."
                )

            time_columns = [
                f"t{index + 1}"
                for index in indices
            ]

            if (
                str(
                    row[
                        "best_primary_event_start_time_column"
                    ]
                )
                != time_columns[0]
            ):
                raise AssertionError(
                    f"{key}: event start column mismatch."
                )

            if (
                str(
                    row[
                        "best_primary_event_end_time_column"
                    ]
                )
                != time_columns[-1]
            ):
                raise AssertionError(
                    f"{key}: event end column mismatch."
                )

            case_clip = float(
                row[
                    "best_primary_case_clip_ratio"
                ]
            )

            time_clip = float(
                row[
                    "best_primary_max_time_clip_ratio"
                ]
            )

            if (
                case_clip
                > PRIMARY_MAX_CASE_CLIP_RATIO
                + 1e-12
            ):
                raise AssertionError(
                    f"{key}: selected case clip exceeds limit."
                )

            if (
                time_clip
                > PRIMARY_MAX_TIME_CLIP_RATIO
                + 1e-12
            ):
                raise AssertionError(
                    f"{key}: selected time clip exceeds limit."
                )

            window = {
                "has_injection": True,
                "severity_sigma": float(
                    row[
                        "severity_sigma"
                    ]
                ),
                "duration_valid_times": (
                    duration
                ),
                "spatial_coverage": float(
                    row[
                        "spatial_coverage"
                    ]
                ),
                "event_start_index": (
                    start_index
                ),
                "event_end_index": (
                    end_index
                ),
                "event_start_time_column": str(
                    row[
                        "best_primary_event_start_time_column"
                    ]
                ),
                "event_end_time_column": str(
                    row[
                        "best_primary_event_end_time_column"
                    ]
                ),
                "event_time_indices_zero_based": (
                    "|".join(
                        str(index)
                        for index in indices
                    )
                ),
                "event_time_columns": (
                    "|".join(
                        time_columns
                    )
                ),
                "window_tier": str(
                    row[
                        "best_primary_window_tier"
                    ]
                ),
                "window_tier_index": int(
                    row[
                        "best_primary_window_tier_index"
                    ]
                ),
                "window_actual_max_abs_z": float(
                    row[
                        "best_primary_window_actual_max_abs_z"
                    ]
                ),
                "primary_window_count": int(
                    row[
                        "primary_window_count"
                    ]
                ),
                "case_clip_ratio": (
                    case_clip
                ),
                "max_time_clip_ratio": (
                    time_clip
                ),
                "intended_observation_count": int(
                    row[
                        "best_primary_intended_observation_count"
                    ]
                ),
                "floor_clipped_observation_count": int(
                    row[
                        "best_primary_floor_clipped_observation_count"
                    ]
                ),
                "per_time_intended_counts": str(
                    row[
                        "best_primary_per_time_intended_counts"
                    ]
                ),
                "per_time_clipped_counts": str(
                    row[
                        "best_primary_per_time_clipped_counts"
                    ]
                ),
                "per_time_clip_ratios": str(
                    row[
                        "best_primary_per_time_clip_ratios"
                    ]
                ),
                "window_verified_primary_clip_safe": True,
            }

        assignment_rows.append(
            {
                **common,
                **window,
            }
        )

        window_rows.append(
            {
                "case_uid": case_uid,
                "parcel_uid": parcel_uid,
                "year": common["year"],
                "region": common["region"],
                "experiment_id": common[
                    "experiment_id"
                ],
                "file": common["file"],
                "parcel_id": common[
                    "parcel_id"
                ],
                "crop_label": common[
                    "crop_label"
                ],
                "case_type": case_type,
                "target_region": (
                    target_region
                ),
                "event_stage": (
                    event_stage
                ),
                **window,
            }
        )

    assignment = pd.DataFrame(
        assignment_rows
    ).sort_values(
        [
            "year",
            "region",
            "case_type",
            "event_stage",
            "boundary_ratio_quartile",
            "size_quartile",
            "parcel_uid",
        ]
    ).reset_index(drop=True)

    window_plan = pd.DataFrame(
        window_rows
    ).sort_values(
        [
            "year",
            "region",
            "case_type",
            "event_stage",
            "parcel_uid",
        ]
    ).reset_index(drop=True)

    if len(
        assignment
    ) != EXPECTED_FINAL_ROWS:
        raise AssertionError(
            f"Final assignment rows={len(assignment)}, "
            f"expected={EXPECTED_FINAL_ROWS}."
        )

    if assignment[
        "parcel_uid"
    ].duplicated().any():
        raise AssertionError(
            "Final assignment reuses a parcel."
        )

    if assignment[
        "case_uid"
    ].duplicated().any():
        raise AssertionError(
            "Final assignment case_uid is duplicated."
        )

    if assignment[
        "development_pilot_member"
    ].astype(bool).any():
        raise AssertionError(
            "Development-pilot parcel leaked into final assignment."
        )

    if set(
        assignment[
            "case_type"
        ].unique()
    ) != set(
        CASE_TYPES
    ):
        raise AssertionError(
            "Final assignment case-type set is incorrect."
        )

    injected = assignment[
        assignment[
            "case_type"
        ].isin(
            INJECTED_CASE_TYPES
        )
    ]

    clean = assignment[
        assignment[
            "case_type"
        ].eq(
            "clean_control"
        )
    ]

    if len(injected) != 384:
        raise AssertionError(
            f"Injected cases={len(injected)}, expected=384."
        )

    if len(clean) != 192:
        raise AssertionError(
            f"Clean controls={len(clean)}, expected=192."
        )

    if not injected[
        "window_verified_primary_clip_safe"
    ].astype(bool).all():
        raise AssertionError(
            "An injected assignment lacks primary clip-safe verification."
        )

    if (
        injected[
            "case_clip_ratio"
        ]
        > PRIMARY_MAX_CASE_CLIP_RATIO
        + 1e-12
    ).any():
        raise AssertionError(
            "An injected assignment exceeds case clipping limit."
        )

    if (
        injected[
            "max_time_clip_ratio"
        ]
        > PRIMARY_MAX_TIME_CLIP_RATIO
        + 1e-12
    ).any():
        raise AssertionError(
            "An injected assignment exceeds time clipping limit."
        )

    balance = summarize_balance(
        assignment
    )

    if not balance[
        "passed"
    ].astype(bool).all():
        failures = balance[
            ~balance[
                "passed"
            ].astype(bool)
        ]

        raise AssertionError(
            "Final assignment balance failed:\n"
            + failures.to_string(index=False)
        )

    # Joint-cell assignment versus provisional quota.
    joint_rows: list[
        dict[str, Any]
    ] = []

    for cell_key in cell_keys:
        (
            unit_name,
            boundary_quartile,
            size_quartile,
        ) = cell_key

        selected = assignment[
            assignment[
                "experiment_id"
            ].eq(
                unit_name
            )
            & assignment[
                "boundary_ratio_quartile"
            ].eq(
                boundary_quartile
            )
            & assignment[
                "size_quartile"
            ].eq(
                size_quartile
            )
        ]

        target = int(
            cell_target_lookup[
                cell_key
            ]
        )

        selected_count = int(
            len(selected)
        )

        joint_rows.append(
            {
                "experiment_id": (
                    unit_name
                ),
                "year": (
                    unit_name.split(
                        "_",
                        1,
                    )[0]
                ),
                "region": (
                    unit_name.split(
                        "_",
                        1,
                    )[1]
                ),
                "boundary_ratio_quartile": (
                    boundary_quartile
                ),
                "size_quartile": (
                    size_quartile
                ),
                "provisional_target": (
                    target
                ),
                "selected_count": (
                    selected_count
                ),
                "signed_deviation": (
                    selected_count
                    - target
                ),
                "absolute_deviation": abs(
                    selected_count
                    - target
                ),
                "core_count": int(
                    selected[
                        "case_type"
                    ].eq(
                        "core_level_shift"
                    ).sum()
                ),
                "boundary_count": int(
                    selected[
                        "case_type"
                    ].eq(
                        "boundary_only"
                    ).sum()
                ),
                "clean_count": int(
                    selected[
                        "case_type"
                    ].eq(
                        "clean_control"
                    ).sum()
                ),
            }
        )

    joint_assignment = pd.DataFrame(
        joint_rows
    ).sort_values(
        [
            "experiment_id",
            "boundary_ratio_quartile",
            "size_quartile",
        ]
    ).reset_index(drop=True)

    total_absolute_deviation = int(
        joint_assignment[
            "absolute_deviation"
        ].sum()
    )

    maximum_absolute_deviation = int(
        joint_assignment[
            "absolute_deviation"
        ].max()
    )

    # Solver audit row.
    result_mip_gap = getattr(
        result,
        "mip_gap",
        np.nan,
    )

    if result_mip_gap is None:
        result_mip_gap = np.nan

    result_mip_node_count = getattr(
        result,
        "mip_node_count",
        -1,
    )

    if result_mip_node_count is None:
        result_mip_node_count = -1

    primary_mip_gap = getattr(
        primary_result,
        "mip_gap",
        np.nan,
    )

    if primary_mip_gap is None:
        primary_mip_gap = np.nan

    primary_mip_node_count = getattr(
        primary_result,
        "mip_node_count",
        -1,
    )

    if primary_mip_node_count is None:
        primary_mip_node_count = -1

    solver_record = {
        "solver": "scipy.optimize.milp",
        "backend": "HiGHS",
        "two_stage_lexicographic": True,
        "primary_success": bool(
            primary_result.success
        ),
        "primary_status": int(
            primary_result.status
        ),
        "primary_message": str(
            primary_result.message
        ),
        "minimum_joint_absolute_deviation": int(
            minimum_joint_deviation
        ),
        "primary_elapsed_seconds": float(
            primary_elapsed_seconds
        ),
        "primary_mip_gap": float(
            primary_mip_gap
        ),
        "primary_mip_node_count": int(
            primary_mip_node_count
        ),
        "secondary_success": bool(
            result.success
        ),
        "secondary_status": int(
            result.status
        ),
        "secondary_message": str(
            result.message
        ),
        "secondary_objective_value": float(
            result.fun
        ),
        "secondary_elapsed_seconds": float(
            secondary_elapsed_seconds
        ),
        "total_elapsed_seconds": float(
            elapsed_seconds
        ),
        "secondary_mip_gap": float(
            result_mip_gap
        ),
        "secondary_mip_node_count": int(
            result_mip_node_count
        ),
        "binary_variable_count": int(
            n_binary
        ),
        "deviation_variable_count": int(
            variable_count
            - n_binary
        ),
        "base_constraint_count": int(
            row_number
        ),
        "secondary_constraint_count": int(
            row_number + 1
        ),
        "selected_case_count": int(
            len(assignment)
        ),
        "joint_total_absolute_deviation": int(
            total_absolute_deviation
        ),
        "joint_maximum_absolute_deviation": int(
            maximum_absolute_deviation
        ),
        "time_limit_seconds_per_stage": float(
            MILP_TIME_LIMIT_SECONDS
        ),
        "requested_secondary_mip_relative_gap": float(
            MILP_RELATIVE_GAP
        ),
    }

    if (
        total_absolute_deviation
        != minimum_joint_deviation
    ):
        raise AssertionError(
            "Saved assignment joint deviation does not match "
            "the primary MILP optimum."
        )

    solver_audit = pd.DataFrame(
        [
            solver_record
        ]
    )

    OUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    save_table(
        assignment,
        MANIFEST_NPY,
        MANIFEST_CSV,
    )

    save_table(
        window_plan,
        WINDOW_PLAN_NPY,
        WINDOW_PLAN_CSV,
    )

    save_table(
        balance,
        BALANCE_NPY,
        BALANCE_CSV,
    )

    save_table(
        joint_assignment,
        JOINT_NPY,
        JOINT_CSV,
    )

    save_table(
        solver_audit,
        SOLVER_NPY,
        SOLVER_CSV,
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
        "assignment_version": (
            ASSIGNMENT_VERSION
        ),
        "assignment_seed": (
            ASSIGNMENT_SEED
        ),
        "input_hashes": {
            "shortlist": sha256_file(
                SHORTLIST_PATH
            ),
            "candidate_pool_audit": (
                sha256_file(
                    POOL_AUDIT_PATH
                )
            ),
            "cell_capacity": sha256_file(
                CELL_CAPACITY_PATH
            ),
            "target_stage_feasibility": (
                sha256_file(
                    TARGET_STAGE_PATH
                )
            ),
            "parcel_feasibility": (
                sha256_file(
                    PARCEL_FEASIBILITY_PATH
                )
            ),
            "clip_feasibility_audit": (
                sha256_file(
                    CLIP_AUDIT_PATH
                )
            ),
        },
        "design": {
            "final_case_count": (
                EXPECTED_FINAL_ROWS
            ),
            "cases_per_unit": (
                FINAL_CASES_PER_UNIT
            ),
            "cases_per_case_type_per_unit": (
                FINAL_PER_CASE_TYPE_PER_UNIT
            ),
            "cases_per_case_type_boundary_quartile": (
                FINAL_PER_CASE_TYPE_QUARTILE
            ),
            "cases_per_case_type_size_quartile": (
                FINAL_PER_CASE_TYPE_QUARTILE
            ),
            "unit_stage_minimum": (
                UNIT_STAGE_MIN
            ),
            "unit_stage_maximum": (
                UNIT_STAGE_MAX
            ),
            "global_stage_per_injected_type": (
                GLOBAL_STAGE_PER_INJECTED_TYPE
            ),
            "joint_cell_fixed_quota": False,
            "joint_cell_deviation_minimized": True,
            "joint_cell_deviation_optimization": (
                "Two-stage lexicographic MILP"
            ),
        },
        "counts": {
            "total_cases": int(
                len(assignment)
            ),
            "core_cases": int(
                assignment[
                    "case_type"
                ].eq(
                    "core_level_shift"
                ).sum()
            ),
            "boundary_cases": int(
                assignment[
                    "case_type"
                ].eq(
                    "boundary_only"
                ).sum()
            ),
            "clean_control_cases": int(
                assignment[
                    "case_type"
                ].eq(
                    "clean_control"
                ).sum()
            ),
            "balance_audit_rows": int(
                len(balance)
            ),
            "joint_cell_rows": int(
                len(joint_assignment)
            ),
        },
        "solver": solver_record,
        "clipping": {
            "maximum_selected_case_clip_ratio": float(
                injected[
                    "case_clip_ratio"
                ].max()
            ),
            "maximum_selected_time_clip_ratio": float(
                injected[
                    "max_time_clip_ratio"
                ].max()
            ),
            "case_clip_limit": (
                PRIMARY_MAX_CASE_CLIP_RATIO
            ),
            "time_clip_limit": (
                PRIMARY_MAX_TIME_CLIP_RATIO
            ),
        },
        "development_pilot_parcels_selected": 0,
        "all_balance_constraints_passed": True,
        "all_injected_windows_primary_clip_safe": True,
        "case_types_assigned": True,
        "event_windows_frozen": True,
        "injection_generated": False,
        "detector_run": False,
        "next_required_step": (
            "Generate clean and injected paired NPZ files for the frozen "
            "576-case assignment, then independently audit masks, values, "
            "ground truth, clipping and assignment integrity."
        ),
        "output_hashes": {
            "assignment_manifest": (
                sha256_file(
                    MANIFEST_NPY
                )
            ),
            "event_window_plan": (
                sha256_file(
                    WINDOW_PLAN_NPY
                )
            ),
            "balance_summary": (
                sha256_file(
                    BALANCE_NPY
                )
            ),
            "joint_cell_assignment": (
                sha256_file(
                    JOINT_NPY
                )
            ),
            "solver_audit": (
                sha256_file(
                    SOLVER_NPY
                )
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
    print("STAGE 15D FINAL BENCHMARK ASSIGNMENT PASSED")
    print("=" * 120)
    print(
        f"Final cases                 : "
        f"{len(assignment):,}"
    )
    print(
        "Case types                  : "
        f"core={int((assignment['case_type'] == 'core_level_shift').sum())}, "
        f"boundary={int((assignment['case_type'] == 'boundary_only').sum())}, "
        f"clean={int((assignment['case_type'] == 'clean_control').sum())}"
    )
    print(
        f"Balance audit failures      : "
        f"{int((~balance['passed'].astype(bool)).sum())}"
    )
    print(
        f"Joint total abs. deviation  : "
        f"{total_absolute_deviation}"
    )
    print(
        f"Joint maximum abs. deviation: "
        f"{maximum_absolute_deviation}"
    )
    print(
        "Maximum selected case clip : "
        f"{float(injected['case_clip_ratio'].max()):.10f}"
    )
    print(
        "Maximum selected time clip : "
        f"{float(injected['max_time_clip_ratio'].max()):.10f}"
    )
    print(
        f"Primary MILP seconds        : "
        f"{primary_elapsed_seconds:.3f}"
    )
    print(
        f"Secondary MILP seconds      : "
        f"{secondary_elapsed_seconds:.3f}"
    )
    print(
        f"Total solver seconds        : "
        f"{elapsed_seconds:.3f}"
    )
    print(
        f"Assignment manifest NPY     : "
        f"{MANIFEST_NPY}"
    )
    print(
        f"Event window plan NPY       : "
        f"{WINDOW_PLAN_NPY}"
    )
    print(
        f"Audit JSON                  : "
        f"{AUDIT_JSON}"
    )

    print("\nCASE TYPE BY UNIT")
    print(
        assignment.groupby(
            [
                "experiment_id",
                "case_type",
            ]
        ).size().unstack(
            fill_value=0
        ).to_string()
    )

    print("\nINJECTED STAGE COUNTS BY UNIT")
    print(
        assignment[
            assignment[
                "case_type"
            ].isin(
                INJECTED_CASE_TYPES
            )
        ]
        .groupby(
            [
                "experiment_id",
                "case_type",
                "event_stage",
            ]
        )
        .size()
        .unstack(
            fill_value=0
        )
        .to_string()
    )


if __name__ == "__main__":
    main()
