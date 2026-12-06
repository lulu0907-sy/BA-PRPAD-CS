# -*- coding: utf-8 -*-
"""Corrected Stage 15b: build a marginally balanced full holdout pool.

Why this corrected runner exists
--------------------------------
The original Stage-15b design required six final cases from every
boundary-quartile x size-quartile joint cell. That assumption is invalid
because parcel size and boundary ratio are structurally dependent. Several
Q1 x Q1 cells contain only one or two eligible parcels.

This runner keeps the same frozen eligibility reconstruction from the original
15b script, but replaces equal joint-cell quotas with exact marginal balance:

Final provisional benchmark
- 96 cases per year-region unit;
- 24 per boundary quartile in each unit;
- 24 per size quartile in each unit;
- 576 cases across six units.

Feasibility shortlist
- 192 candidates per unit;
- 48 per boundary quartile in each unit;
- 48 per size quartile in each unit;
- 1,152 candidates across six units.

A minimum-cost integer flow allocates candidates across the 16 joint cells
without exceeding observed cell capacity. The cost favors the most even
feasible joint-cell coverage. No case type is assigned and no anomaly is
injected in this stage.

Dependency
----------
Keep the original ``15b_build_full_candidate_pool.py`` in the project root.
This corrected runner imports its audited reconstruction helpers but does not
execute its failing ``main()``.

Run from project root:
    python .\15b_build_full_candidate_pool_FIXED_MARGINAL_BALANCE.py
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
from collections import deque
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from npy_table_io import read_table, save_dataframe_npy


# =============================================================================
# Corrected design
# =============================================================================
FINAL_CASES_PER_UNIT = 96
FINAL_CASES_PER_CASE_TYPE_PER_UNIT = 32
FINAL_PER_QUARTILE_PER_UNIT = 24
FINAL_PER_CASE_TYPE_PER_QUARTILE = 8

SHORTLIST_CASES_PER_UNIT = 192
SHORTLIST_PER_QUARTILE_PER_UNIT = 48

EXPECTED_JOINT_CELLS_PER_UNIT = 16
EXPECTED_TOTAL_JOINT_CELLS = 96
PROVISIONAL_FINAL_CASES = 576
EXPECTED_SHORTLIST_ROWS = 1152

FORCE = False


# =============================================================================
# Load original 15b helpers without running its main()
# =============================================================================
PROJECT_ROOT = Path(__file__).resolve().parent
ORIGINAL_SCRIPT = (
    PROJECT_ROOT
    / "15b_build_full_candidate_pool.py"
)

if not ORIGINAL_SCRIPT.exists():
    raise FileNotFoundError(
        "The original 15b_build_full_candidate_pool.py is required in the "
        "project root. Keep the original file and run this corrected runner."
    )

spec = importlib.util.spec_from_file_location(
    "stage15b_original_helpers",
    ORIGINAL_SCRIPT,
)

if spec is None or spec.loader is None:
    raise RuntimeError(
        "Could not import the original Stage-15b helper module."
    )

base = importlib.util.module_from_spec(spec)
spec.loader.exec_module(base)


# =============================================================================
# Corrected output paths
# =============================================================================
BENCHMARK_DIR = base.BENCHMARK_DIR

POOL_ALL_NPY = base.POOL_ALL_NPY
POOL_ALL_CSV = base.POOL_ALL_CSV

POOL_HOLDOUT_NPY = base.POOL_HOLDOUT_NPY
POOL_HOLDOUT_CSV = base.POOL_HOLDOUT_CSV

SHORTLIST_NPY = base.SHORTLIST_NPY
SHORTLIST_CSV = base.SHORTLIST_CSV

UNIT_AUDIT_NPY = base.UNIT_AUDIT_NPY
UNIT_AUDIT_CSV = base.UNIT_AUDIT_CSV

STRATUM_NPY = base.STRATUM_NPY
STRATUM_CSV = base.STRATUM_CSV

CROP_NPY = base.CROP_NPY
CROP_CSV = base.CROP_CSV

ALLOCATION_AUDIT_NPY = (
    BENCHMARK_DIR
    / "full_candidate_marginal_allocation_audit.npy"
)
ALLOCATION_AUDIT_CSV = (
    BENCHMARK_DIR
    / "full_candidate_marginal_allocation_audit.csv"
)

AUDIT_JSON = base.AUDIT_JSON


# =============================================================================
# Helpers
# =============================================================================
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


def balanced_joint_allocation(
    capacity: np.ndarray,
    *,
    marginal_target: int,
) -> tuple[np.ndarray, int]:
    """Return an exact row/column-balanced integer allocation.

    The network uses one unit-capacity edge for each possible selected parcel.
    Incremental cell costs 1, 3, 5, ... make the total cost for x selections
    equal to x^2, which favors the most even feasible joint-cell allocation.
    """

    capacity = np.asarray(
        capacity,
        dtype=np.int64,
    )

    expected_shape = (
        len(base.BOUNDARY_QUARTILES),
        len(base.SIZE_QUARTILES),
    )

    if capacity.shape != expected_shape:
        raise ValueError(
            f"capacity shape={capacity.shape}, "
            f"expected={expected_shape}"
        )

    if (capacity < 0).any():
        raise ValueError(
            "Capacity matrix contains negative values."
        )

    row_capacity = capacity.sum(axis=1)
    column_capacity = capacity.sum(axis=0)

    if (row_capacity < marginal_target).any():
        raise RuntimeError(
            "A boundary quartile cannot support the requested marginal "
            f"target {marginal_target}: {row_capacity.tolist()}"
        )

    if (column_capacity < marginal_target).any():
        raise RuntimeError(
            "A size quartile cannot support the requested marginal "
            f"target {marginal_target}: {column_capacity.tolist()}"
        )

    row_count = len(base.BOUNDARY_QUARTILES)
    column_count = len(base.SIZE_QUARTILES)

    source = 0
    row_offset = 1
    column_offset = row_offset + row_count
    sink = column_offset + column_count
    node_count = sink + 1

    graph: list[list[dict[str, Any]]] = [
        []
        for _ in range(node_count)
    ]

    cell_edges: dict[
        tuple[int, int],
        list[tuple[int, int]],
    ] = {
        (row, column): []
        for row in range(row_count)
        for column in range(column_count)
    }

    def add_edge(
        start: int,
        end: int,
        edge_capacity: int,
        cost: int,
        *,
        cell: tuple[int, int] | None = None,
    ) -> None:
        forward_index = len(graph[start])
        reverse_index = len(graph[end])

        graph[start].append(
            {
                "to": end,
                "rev": reverse_index,
                "capacity": int(edge_capacity),
                "original_capacity": int(edge_capacity),
                "cost": int(cost),
            }
        )

        graph[end].append(
            {
                "to": start,
                "rev": forward_index,
                "capacity": 0,
                "original_capacity": 0,
                "cost": -int(cost),
            }
        )

        if cell is not None:
            cell_edges[cell].append(
                (start, forward_index)
            )

    for row in range(row_count):
        add_edge(
            source,
            row_offset + row,
            marginal_target,
            0,
        )

    for row in range(row_count):
        for column in range(column_count):
            usable_capacity = int(
                min(
                    capacity[row, column],
                    marginal_target,
                )
            )

            for level in range(
                1,
                usable_capacity + 1,
            ):
                add_edge(
                    row_offset + row,
                    column_offset + column,
                    1,
                    2 * level - 1,
                    cell=(row, column),
                )

    for column in range(column_count):
        add_edge(
            column_offset + column,
            sink,
            marginal_target,
            0,
        )

    required_flow = (
        row_count
        * marginal_target
    )
    total_flow = 0
    total_cost = 0
    infinity = 10**30

    while total_flow < required_flow:
        distance = [
            infinity
            for _ in range(node_count)
        ]
        previous_node = [
            -1
            for _ in range(node_count)
        ]
        previous_edge = [
            -1
            for _ in range(node_count)
        ]
        in_queue = [
            False
            for _ in range(node_count)
        ]

        distance[source] = 0
        queue = deque([source])
        in_queue[source] = True

        while queue:
            node = queue.popleft()
            in_queue[node] = False

            for edge_index, edge in enumerate(
                graph[node]
            ):
                if edge["capacity"] <= 0:
                    continue

                candidate = (
                    distance[node]
                    + edge["cost"]
                )

                if candidate < distance[
                    edge["to"]
                ]:
                    distance[
                        edge["to"]
                    ] = candidate
                    previous_node[
                        edge["to"]
                    ] = node
                    previous_edge[
                        edge["to"]
                    ] = edge_index

                    if not in_queue[
                        edge["to"]
                    ]:
                        queue.append(
                            edge["to"]
                        )
                        in_queue[
                            edge["to"]
                        ] = True

        if previous_node[sink] < 0:
            raise RuntimeError(
                "Exact marginal allocation is infeasible. "
                f"target={marginal_target}, "
                f"capacity={capacity.tolist()}"
            )

        augment = (
            required_flow
            - total_flow
        )
        node = sink

        while node != source:
            start = previous_node[node]
            edge_index = previous_edge[node]
            edge = graph[start][edge_index]

            augment = min(
                augment,
                int(edge["capacity"]),
            )
            node = start

        node = sink

        while node != source:
            start = previous_node[node]
            edge_index = previous_edge[node]
            edge = graph[start][edge_index]
            reverse_index = edge["rev"]

            edge["capacity"] -= augment
            graph[node][
                reverse_index
            ]["capacity"] += augment

            total_cost += (
                augment
                * edge["cost"]
            )
            node = start

        total_flow += augment

    allocation = np.zeros_like(
        capacity,
        dtype=np.int64,
    )

    for cell, references in cell_edges.items():
        used = 0

        for start, edge_index in references:
            edge = graph[start][edge_index]
            used += (
                edge["original_capacity"]
                - edge["capacity"]
            )

        allocation[cell] = used

    expected_margin = np.full(
        row_count,
        marginal_target,
        dtype=np.int64,
    )

    if not np.array_equal(
        allocation.sum(axis=1),
        expected_margin,
    ):
        raise AssertionError(
            "Boundary-quartile margin allocation failed."
        )

    if not np.array_equal(
        allocation.sum(axis=0),
        expected_margin,
    ):
        raise AssertionError(
            "Size-quartile margin allocation failed."
        )

    if (allocation > capacity).any():
        raise AssertionError(
            "Allocation exceeds a joint-cell capacity."
        )

    return allocation, int(total_cost)


# =============================================================================
# Main
# =============================================================================
def main() -> None:
    print("=" * 120)
    print("STAGE 15B — MARGINALLY BALANCED FULL HOLDOUT CANDIDATE POOL")
    print("=" * 120)
    print(f"Project root             : {base.PROJECT_ROOT}")
    print(f"Common manifest          : {base.COMMON_MANIFEST_PATH}")
    print(f"Benchmark output         : {BENCHMARK_DIR}")
    print(f"Random seed              : {base.RANDOM_SEED}")
    print(f"Final cases per unit     : {FINAL_CASES_PER_UNIT}")
    print(f"Final per quartile/unit  : {FINAL_PER_QUARTILE_PER_UNIT}")
    print(f"Shortlist cases per unit : {SHORTLIST_CASES_PER_UNIT}")
    print(f"Shortlist/quartile/unit  : {SHORTLIST_PER_QUARTILE_PER_UNIT}")
    print(f"Provisional final cases  : {PROVISIONAL_FINAL_CASES}")
    print(f"Force                    : {FORCE}")
    print("=" * 120)

    for path in (
        base.COMMON_MANIFEST_PATH,
        base.COMMON_AUDIT_PATH,
        base.PREFLIGHT_AUDIT_PATH,
        base.PILOT_V2_MANIFEST_PATH,
    ):
        base.require_path(path)

    common_audit = base.load_json(
        base.COMMON_AUDIT_PATH
    )
    preflight_audit = base.load_json(
        base.PREFLIGHT_AUDIT_PATH
    )

    if common_audit.get("status") != "passed":
        raise AssertionError(
            "Common-set audit did not pass."
        )

    if preflight_audit.get("status") != "passed":
        raise AssertionError(
            "Stage-15a preflight did not pass."
        )

    if not bool(
        preflight_audit.get(
            "pilot_v2_frozen",
            False,
        )
    ):
        raise AssertionError(
            "Stage-15a did not freeze pilot v2."
        )

    outputs = (
        POOL_ALL_NPY,
        POOL_ALL_CSV,
        POOL_HOLDOUT_NPY,
        POOL_HOLDOUT_CSV,
        SHORTLIST_NPY,
        SHORTLIST_CSV,
        UNIT_AUDIT_NPY,
        UNIT_AUDIT_CSV,
        STRATUM_NPY,
        STRATUM_CSV,
        CROP_NPY,
        CROP_CSV,
        ALLOCATION_AUDIT_NPY,
        ALLOCATION_AUDIT_CSV,
        AUDIT_JSON,
    )

    existing = [
        path
        for path in outputs
        if path.exists()
    ]

    if existing and not FORCE:
        raise FileExistsError(
            "Corrected Stage-15b outputs already exist. Move only the "
            "listed files or the benchmark directory aside before rerunning:\n"
            + "\n".join(
                str(path)
                for path in existing
            )
        )

    if FORCE:
        for path in existing:
            path.unlink()

    BENCHMARK_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    common = base.normalize_keys(
        read_table(
            base.COMMON_MANIFEST_PATH
        )
    )

    base.require_columns(
        common,
        {
            "year",
            "region",
            "file",
            "parcel_id",
            "parcel_uid",
        },
        "common-set manifest",
    )

    if len(common) != 131401:
        raise AssertionError(
            f"Common-set rows={len(common)}, expected=131401."
        )

    reconstructed_uid = base.parcel_uid_from_keys(
        common
    )

    if not reconstructed_uid.equals(
        common["parcel_uid"].astype(str)
    ):
        raise AssertionError(
            "Common-set parcel_uid does not match "
            "year|region|file|parcel_id."
        )

    if common["parcel_uid"].duplicated().any():
        raise AssertionError(
            "Common-set manifest contains duplicate parcel_uid rows."
        )

    (
        pilot_v1_uids,
        pilot_v2_uids,
        pilot_source_hashes,
    ) = base.development_parcel_sets()

    development_union = (
        pilot_v1_uids
        | pilot_v2_uids
    )

    print(
        f"Original pilot-v1 parcels : {len(pilot_v1_uids)}"
    )
    print(
        f"Final pilot-v2 parcels    : {len(pilot_v2_uids)}"
    )
    print(
        f"Development union parcels : {len(development_union)}"
    )

    unit_tables: list[pd.DataFrame] = []
    unit_audits: list[dict[str, Any]] = []

    for year, region in base.UNITS:
        print("\n" + "-" * 120)
        print(
            f"RECONSTRUCT UNIT: {year}_{region}"
        )
        print("-" * 120)

        (
            unit_candidates,
            unit_audit,
        ) = base.load_unit_candidate_source(
            year=year,
            region=region,
            common=common,
            pilot_v1_uids=pilot_v1_uids,
            pilot_v2_uids=pilot_v2_uids,
        )

        unit_tables.append(
            unit_candidates
        )
        unit_audits.append(
            unit_audit
        )

        print(
            f"common={unit_audit['common_rows']:,}, "
            f"eligible={unit_audit['eligible_all_rows']:,}, "
            f"development_excluded="
            f"{unit_audit['development_union_rows']:,}, "
            f"holdout={unit_audit['holdout_rows']:,}, "
            f"crops={unit_audit['unique_crops_holdout']}"
        )

    pool_all = pd.concat(
        unit_tables,
        ignore_index=True,
    )

    unit_audit = pd.DataFrame(
        unit_audits
    ).sort_values(
        ["year", "region"]
    ).reset_index(drop=True)

    pool_all = pool_all.sort_values(
        [
            "year",
            "region",
            "boundary_ratio_quartile",
            "size_quartile",
            "crop_label",
            "parcel_uid",
        ]
    ).reset_index(drop=True)

    pool_all["_source_index"] = np.arange(
        len(pool_all),
        dtype=np.int64,
    )

    if pool_all["parcel_uid"].duplicated().any():
        raise AssertionError(
            "Full candidate pool contains duplicate parcel_uid rows."
        )

    pool_holdout = pool_all[
        pool_all["holdout_eligible"].astype(bool)
    ].copy()

    if pool_holdout["parcel_uid"].isin(
        development_union
    ).any():
        raise AssertionError(
            "A development-pilot parcel leaked into the holdout pool."
        )

    pool_holdout[
        "deterministic_priority"
    ] = pool_holdout[
        "parcel_uid"
    ].astype(str).map(
        lambda value: base.stable_priority(
            base.RANDOM_SEED,
            value,
        )
    )

    stratum_rows: list[dict[str, Any]] = []
    allocation_rows: list[dict[str, Any]] = []
    shortlist_parts: list[pd.DataFrame] = []

    for year, region in base.UNITS:
        unit_name = f"{year}_{region}"

        unit_holdout = pool_holdout[
            pool_holdout["year"].eq(year)
            & pool_holdout["region"].eq(region)
        ].copy()

        capacity_table = (
            unit_holdout.groupby(
                [
                    "boundary_ratio_quartile",
                    "size_quartile",
                ],
                sort=False,
            )
            .size()
            .unstack(fill_value=0)
            .reindex(
                index=base.BOUNDARY_QUARTILES,
                columns=base.SIZE_QUARTILES,
                fill_value=0,
            )
        )

        capacity = capacity_table.to_numpy(
            dtype=np.int64
        )

        (
            final_allocation,
            final_cost,
        ) = balanced_joint_allocation(
            capacity,
            marginal_target=(
                FINAL_PER_QUARTILE_PER_UNIT
            ),
        )

        (
            shortlist_allocation,
            shortlist_cost,
        ) = balanced_joint_allocation(
            capacity,
            marginal_target=(
                SHORTLIST_PER_QUARTILE_PER_UNIT
            ),
        )

        allocation_rows.append(
            {
                "year": year,
                "region": region,
                "experiment_id": unit_name,
                "holdout_rows": int(
                    len(unit_holdout)
                ),
                "provisional_final_rows": int(
                    final_allocation.sum()
                ),
                "shortlist_rows": int(
                    shortlist_allocation.sum()
                ),
                "provisional_final_flow_cost": int(
                    final_cost
                ),
                "shortlist_flow_cost": int(
                    shortlist_cost
                ),
                "minimum_joint_cell_capacity": int(
                    capacity.min()
                ),
                "maximum_joint_cell_capacity": int(
                    capacity.max()
                ),
                "minimum_final_cell_quota": int(
                    final_allocation.min()
                ),
                "maximum_final_cell_quota": int(
                    final_allocation.max()
                ),
                "minimum_shortlist_cell_quota": int(
                    shortlist_allocation.min()
                ),
                "maximum_shortlist_cell_quota": int(
                    shortlist_allocation.max()
                ),
                "exact_final_boundary_margins": bool(
                    np.array_equal(
                        final_allocation.sum(axis=1),
                        np.full(
                            4,
                            FINAL_PER_QUARTILE_PER_UNIT,
                            dtype=np.int64,
                        ),
                    )
                ),
                "exact_final_size_margins": bool(
                    np.array_equal(
                        final_allocation.sum(axis=0),
                        np.full(
                            4,
                            FINAL_PER_QUARTILE_PER_UNIT,
                            dtype=np.int64,
                        ),
                    )
                ),
                "exact_shortlist_boundary_margins": bool(
                    np.array_equal(
                        shortlist_allocation.sum(axis=1),
                        np.full(
                            4,
                            SHORTLIST_PER_QUARTILE_PER_UNIT,
                            dtype=np.int64,
                        ),
                    )
                ),
                "exact_shortlist_size_margins": bool(
                    np.array_equal(
                        shortlist_allocation.sum(axis=0),
                        np.full(
                            4,
                            SHORTLIST_PER_QUARTILE_PER_UNIT,
                            dtype=np.int64,
                        ),
                    )
                ),
            }
        )

        print(
            f"[{unit_name}] capacity min/max="
            f"{int(capacity.min())}/{int(capacity.max())}; "
            f"final cell quota min/max="
            f"{int(final_allocation.min())}/{int(final_allocation.max())}; "
            f"shortlist cell quota min/max="
            f"{int(shortlist_allocation.min())}/"
            f"{int(shortlist_allocation.max())}"
        )

        for boundary_index, boundary_quartile in enumerate(
            base.BOUNDARY_QUARTILES
        ):
            for size_index, size_quartile in enumerate(
                base.SIZE_QUARTILES
            ):
                group = unit_holdout[
                    unit_holdout[
                        "boundary_ratio_quartile"
                    ].eq(boundary_quartile)
                    & unit_holdout[
                        "size_quartile"
                    ].eq(size_quartile)
                ].copy()

                final_cell_quota = int(
                    final_allocation[
                        boundary_index,
                        size_index,
                    ]
                )
                shortlist_cell_quota = int(
                    shortlist_allocation[
                        boundary_index,
                        size_index,
                    ]
                )

                selected = base.crop_diverse_shortlist(
                    group,
                    n=shortlist_cell_quota,
                )

                if len(selected) != shortlist_cell_quota:
                    raise AssertionError(
                        f"{unit_name}/{boundary_quartile}/"
                        f"{size_quartile}: selected={len(selected)}, "
                        f"allocated={shortlist_cell_quota}."
                    )

                selected[
                    "provisional_final_cell_quota"
                ] = final_cell_quota
                selected[
                    "allocated_shortlist_cell_quota"
                ] = shortlist_cell_quota
                selected[
                    "provisional_final_cases_per_unit"
                ] = FINAL_CASES_PER_UNIT
                selected[
                    "provisional_final_cases_per_case_type_per_unit"
                ] = (
                    FINAL_CASES_PER_CASE_TYPE_PER_UNIT
                )
                selected[
                    "provisional_final_per_boundary_quartile"
                ] = FINAL_PER_QUARTILE_PER_UNIT
                selected[
                    "provisional_final_per_size_quartile"
                ] = FINAL_PER_QUARTILE_PER_UNIT
                selected[
                    "provisional_final_per_case_type_per_boundary_quartile"
                ] = FINAL_PER_CASE_TYPE_PER_QUARTILE
                selected[
                    "provisional_final_per_case_type_per_size_quartile"
                ] = FINAL_PER_CASE_TYPE_PER_QUARTILE
                selected[
                    "shortlist_cases_per_unit"
                ] = SHORTLIST_CASES_PER_UNIT
                selected[
                    "shortlist_per_boundary_quartile"
                ] = SHORTLIST_PER_QUARTILE_PER_UNIT
                selected[
                    "shortlist_per_size_quartile"
                ] = SHORTLIST_PER_QUARTILE_PER_UNIT
                selected[
                    "joint_cell_fixed_final_quota"
                ] = False
                selected[
                    "requires_clip_safe_scan"
                ] = True

                shortlist_parts.append(
                    selected
                )

                stratum_rows.append(
                    {
                        "year": year,
                        "region": region,
                        "experiment_id": unit_name,
                        "boundary_ratio_quartile": boundary_quartile,
                        "size_quartile": size_quartile,
                        "holdout_candidate_count": int(
                            len(group)
                        ),
                        "unique_crop_count": int(
                            group["crop_label"].nunique()
                        ),
                        "provisional_final_cell_quota": (
                            final_cell_quota
                        ),
                        "allocated_shortlist_cell_quota": (
                            shortlist_cell_quota
                        ),
                        "candidate_capacity_after_shortlist": int(
                            len(group)
                            - shortlist_cell_quota
                        ),
                        "has_provisional_final_capacity": bool(
                            len(group)
                            >= final_cell_quota
                        ),
                        "has_shortlist_capacity": bool(
                            len(group)
                            >= shortlist_cell_quota
                        ),
                        "joint_cell_fixed_final_quota": False,
                        "minimum_reference_parcel_count": int(
                            group[
                                "reference_parcel_count"
                            ].min()
                        ),
                        "minimum_valid_time_count": int(
                            group[
                                "valid_time_count"
                            ].min()
                        ),
                        "minimum_center_count": int(
                            group["center_count"].min()
                        ),
                        "minimum_boundary_count": int(
                            group["boundary_count"].min()
                        ),
                    }
                )

    stratum_capacity = pd.DataFrame(
        stratum_rows
    ).sort_values(
        [
            "year",
            "region",
            "boundary_ratio_quartile",
            "size_quartile",
        ]
    ).reset_index(drop=True)

    allocation_audit = pd.DataFrame(
        allocation_rows
    ).sort_values(
        ["year", "region"]
    ).reset_index(drop=True)

    if len(stratum_capacity) != (
        EXPECTED_TOTAL_JOINT_CELLS
    ):
        raise AssertionError(
            f"Observed joint cells={len(stratum_capacity)}, "
            f"expected={EXPECTED_TOTAL_JOINT_CELLS}."
        )

    if not stratum_capacity[
        "has_provisional_final_capacity"
    ].all():
        raise AssertionError(
            "A provisional final allocation exceeds cell capacity."
        )

    if not stratum_capacity[
        "has_shortlist_capacity"
    ].all():
        raise AssertionError(
            "A shortlist allocation exceeds cell capacity."
        )

    margin_columns = [
        "exact_final_boundary_margins",
        "exact_final_size_margins",
        "exact_shortlist_boundary_margins",
        "exact_shortlist_size_margins",
    ]

    if not allocation_audit[
        margin_columns
    ].all().all():
        raise AssertionError(
            "At least one unit failed exact marginal allocation."
        )

    shortlist = pd.concat(
        shortlist_parts,
        ignore_index=True,
    ).sort_values(
        [
            "year",
            "region",
            "boundary_ratio_quartile",
            "size_quartile",
            "shortlist_rank_within_stratum",
        ]
    ).reset_index(drop=True)

    if len(shortlist) != EXPECTED_SHORTLIST_ROWS:
        raise AssertionError(
            f"Shortlist rows={len(shortlist)}, "
            f"expected={EXPECTED_SHORTLIST_ROWS}."
        )

    if shortlist["parcel_uid"].duplicated().any():
        raise AssertionError(
            "Feasibility shortlist contains duplicate parcel_uid rows."
        )

    if shortlist["parcel_uid"].isin(
        development_union
    ).any():
        raise AssertionError(
            "A development-pilot parcel leaked into the shortlist."
        )

    unit_counts = shortlist.groupby(
        ["year", "region"]
    ).size()

    if not unit_counts.eq(
        SHORTLIST_CASES_PER_UNIT
    ).all():
        raise AssertionError(
            "Shortlist unit totals are not exactly balanced."
        )

    boundary_counts = shortlist.groupby(
        [
            "year",
            "region",
            "boundary_ratio_quartile",
        ]
    ).size()

    if not boundary_counts.eq(
        SHORTLIST_PER_QUARTILE_PER_UNIT
    ).all():
        raise AssertionError(
            "Boundary-quartile shortlist margins are not exact."
        )

    size_counts = shortlist.groupby(
        [
            "year",
            "region",
            "size_quartile",
        ]
    ).size()

    if not size_counts.eq(
        SHORTLIST_PER_QUARTILE_PER_UNIT
    ).all():
        raise AssertionError(
            "Size-quartile shortlist margins are not exact."
        )

    crop_distribution = (
        pool_holdout.groupby(
            [
                "year",
                "region",
                "crop_label",
            ],
            as_index=False,
            sort=True,
        )
        .agg(
            holdout_candidate_count=(
                "parcel_uid",
                "size",
            ),
            boundary_quartile_count=(
                "boundary_ratio_quartile",
                "nunique",
            ),
            size_quartile_count=(
                "size_quartile",
                "nunique",
            ),
            minimum_reference_parcel_count=(
                "reference_parcel_count",
                "min",
            ),
            median_reference_parcel_count=(
                "reference_parcel_count",
                "median",
            ),
            minimum_valid_time_count=(
                "valid_time_count",
                "min",
            ),
        )
    )

    shortlist_crop = (
        shortlist.groupby(
            [
                "year",
                "region",
                "crop_label",
            ],
            as_index=False,
        )
        .agg(
            shortlist_count=(
                "parcel_uid",
                "size",
            )
        )
    )

    crop_distribution = crop_distribution.merge(
        shortlist_crop,
        on=[
            "year",
            "region",
            "crop_label",
        ],
        how="left",
        validate="one_to_one",
    )

    crop_distribution[
        "shortlist_count"
    ] = crop_distribution[
        "shortlist_count"
    ].fillna(0).astype(np.int64)

    public_columns = [
        column
        for column in pool_all.columns
        if column != "_source_index"
    ]

    pool_all_output = pool_all[
        public_columns
    ].copy()

    pool_holdout_output = (
        pool_holdout[
            public_columns
            + ["deterministic_priority"]
        ]
        .copy()
        .sort_values(
            [
                "year",
                "region",
                "boundary_ratio_quartile",
                "size_quartile",
                "deterministic_priority",
            ]
        )
        .reset_index(drop=True)
    )

    shortlist_output = shortlist[
        [
            column
            for column in shortlist.columns
            if column != "_source_index"
        ]
    ].copy()

    save_table(
        pool_all_output,
        POOL_ALL_NPY,
        POOL_ALL_CSV,
    )
    save_table(
        pool_holdout_output,
        POOL_HOLDOUT_NPY,
        POOL_HOLDOUT_CSV,
    )
    save_table(
        shortlist_output,
        SHORTLIST_NPY,
        SHORTLIST_CSV,
    )
    save_table(
        unit_audit,
        UNIT_AUDIT_NPY,
        UNIT_AUDIT_CSV,
    )
    save_table(
        stratum_capacity,
        STRATUM_NPY,
        STRATUM_CSV,
    )
    save_table(
        crop_distribution,
        CROP_NPY,
        CROP_CSV,
    )
    save_table(
        allocation_audit,
        ALLOCATION_AUDIT_NPY,
        ALLOCATION_AUDIT_CSV,
    )

    sparse_below_six = int(
        (
            stratum_capacity[
                "holdout_candidate_count"
            ]
            < 6
        ).sum()
    )
    sparse_below_twelve = int(
        (
            stratum_capacity[
                "holdout_candidate_count"
            ]
            < 12
        ).sum()
    )
    zero_quota_cells = int(
        (
            stratum_capacity[
                "allocated_shortlist_cell_quota"
            ]
            == 0
        ).sum()
    )

    audit_payload = {
        "status": "passed",
        "created_at": datetime.now().isoformat(
            timespec="seconds"
        ),
        "project_root": str(base.PROJECT_ROOT),
        "benchmark_directory": str(BENCHMARK_DIR),
        "corrected_runner": {
            "path": str(Path(__file__).resolve()),
            "sha256": base.sha256_file(
                Path(__file__).resolve()
            ),
        },
        "original_helper_script": {
            "path": str(ORIGINAL_SCRIPT.resolve()),
            "sha256": base.sha256_file(
                ORIGINAL_SCRIPT
            ),
        },
        "correction_reason": (
            "Boundary ratio and parcel size are structurally dependent. "
            "Equal six-case quotas in all 4x4 joint cells are infeasible. "
            "The corrected design uses exact unit-level marginal quartile "
            "balance with capacity-constrained joint-cell allocation."
        ),
        "common_manifest": {
            "path": str(base.COMMON_MANIFEST_PATH),
            "sha256": base.sha256_file(
                base.COMMON_MANIFEST_PATH
            ),
            "rows": int(len(common)),
        },
        "stage15a_preflight": {
            "path": str(base.PREFLIGHT_AUDIT_PATH),
            "sha256": base.sha256_file(
                base.PREFLIGHT_AUDIT_PATH
            ),
            "status": preflight_audit.get("status"),
        },
        "pilot_manifest_hashes": (
            pilot_source_hashes
        ),
        "random_seed": base.RANDOM_SEED,
        "eligibility_rules": {
            "minimum_center_pixels": (
                base.MIN_CENTER_PIXELS
            ),
            "minimum_boundary_pixels": (
                base.MIN_BOUNDARY_PIXELS
            ),
            "minimum_valid_times": (
                base.MIN_VALID_TIMES
            ),
            "minimum_reference_parcels": (
                base.MIN_REFERENCE_PARCELS
            ),
            "source_stage3_path_must_exist": True,
            "must_belong_to_five_method_common_set": True,
        },
        "development_holdout": {
            "original_pilot_v1_parcels": int(
                len(pilot_v1_uids)
            ),
            "final_pilot_v2_parcels": int(
                len(pilot_v2_uids)
            ),
            "development_union_parcels": int(
                len(development_union)
            ),
            "development_parcels_in_holdout": 0,
            "development_parcels_in_shortlist": 0,
        },
        "candidate_counts": {
            "eligible_all_rows": int(
                len(pool_all_output)
            ),
            "holdout_rows": int(
                len(pool_holdout_output)
            ),
            "shortlist_rows": int(
                len(shortlist_output)
            ),
            "unit_count": int(len(unit_audit)),
            "joint_cell_count": int(
                len(stratum_capacity)
            ),
            "crop_distribution_rows": int(
                len(crop_distribution)
            ),
        },
        "provisional_full_benchmark_design": {
            "balance_strategy": (
                "Exact marginal balance within each year-region unit; "
                "no equal fixed quota per boundary x size joint cell."
            ),
            "final_cases_per_unit": (
                FINAL_CASES_PER_UNIT
            ),
            "final_cases_per_case_type_per_unit": (
                FINAL_CASES_PER_CASE_TYPE_PER_UNIT
            ),
            "final_per_boundary_quartile_per_unit": (
                FINAL_PER_QUARTILE_PER_UNIT
            ),
            "final_per_size_quartile_per_unit": (
                FINAL_PER_QUARTILE_PER_UNIT
            ),
            "final_per_case_type_per_boundary_quartile": (
                FINAL_PER_CASE_TYPE_PER_QUARTILE
            ),
            "final_per_case_type_per_size_quartile": (
                FINAL_PER_CASE_TYPE_PER_QUARTILE
            ),
            "provisional_final_case_count": (
                PROVISIONAL_FINAL_CASES
            ),
            "shortlist_cases_per_unit": (
                SHORTLIST_CASES_PER_UNIT
            ),
            "shortlist_per_boundary_quartile_per_unit": (
                SHORTLIST_PER_QUARTILE_PER_UNIT
            ),
            "shortlist_per_size_quartile_per_unit": (
                SHORTLIST_PER_QUARTILE_PER_UNIT
            ),
            "expected_shortlist_rows": (
                EXPECTED_SHORTLIST_ROWS
            ),
            "actual_shortlist_rows": int(
                len(shortlist_output)
            ),
            "joint_cells_per_unit": (
                EXPECTED_JOINT_CELLS_PER_UNIT
            ),
            "total_joint_cells": (
                EXPECTED_TOTAL_JOINT_CELLS
            ),
            "joint_cells_below_six_candidates": (
                sparse_below_six
            ),
            "joint_cells_below_twelve_candidates": (
                sparse_below_twelve
            ),
            "shortlist_zero_quota_joint_cells": (
                zero_quota_cells
            ),
            "allocation_method": (
                "Minimum-cost integer flow with convex squared "
                "joint-cell load cost."
            ),
            "exact_marginal_units": int(
                allocation_audit[
                    [
                        "exact_final_boundary_margins",
                        "exact_final_size_margins",
                        "exact_shortlist_boundary_margins",
                        "exact_shortlist_size_margins",
                    ]
                ].all(axis=1).sum()
            ),
            "final_design_is_provisional": True,
            "final_manifest_created": False,
        },
        "no_case_type_assigned": True,
        "no_injection_generated": True,
        "next_required_step": (
            "Run clip-safe feasibility scanning on the 1,152-case "
            "marginally balanced shortlist before assigning final case types."
        ),
        "output_hashes": {
            "pool_all": base.sha256_file(
                POOL_ALL_NPY
            ),
            "pool_holdout": base.sha256_file(
                POOL_HOLDOUT_NPY
            ),
            "shortlist": base.sha256_file(
                SHORTLIST_NPY
            ),
            "unit_audit": base.sha256_file(
                UNIT_AUDIT_NPY
            ),
            "stratum_capacity": base.sha256_file(
                STRATUM_NPY
            ),
            "crop_distribution": base.sha256_file(
                CROP_NPY
            ),
            "marginal_allocation_audit": (
                base.sha256_file(
                    ALLOCATION_AUDIT_NPY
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
    print("STAGE 15B MARGINALLY BALANCED CANDIDATE POOL PASSED")
    print("=" * 120)
    print(
        f"Eligible all rows        : {len(pool_all_output):,}"
    )
    print(
        f"Development union        : {len(development_union):,}"
    )
    print(
        f"Holdout candidate rows   : {len(pool_holdout_output):,}"
    )
    print(
        f"Observed joint cells     : {len(stratum_capacity)}"
    )
    print(
        f"Shortlist rows           : {len(shortlist_output):,}"
    )
    print(
        "Exact marginal units     : "
        f"{int(allocation_audit[margin_columns].all(axis=1).sum())}/"
        f"{len(base.UNITS)}"
    )
    print(
        f"Cells below 6 candidates : {sparse_below_six}"
    )
    print(
        f"Cells below 12 candidates: {sparse_below_twelve}"
    )
    print(
        f"Zero-quota shortlist cells: {zero_quota_cells}"
    )
    print(
        f"Provisional final cases  : {PROVISIONAL_FINAL_CASES}"
    )
    print("Case types assigned      : False")
    print("Injection generated      : False")
    print(f"Holdout pool NPY         : {POOL_HOLDOUT_NPY}")
    print(f"Feasibility shortlist NPY: {SHORTLIST_NPY}")
    print(f"Joint-cell capacity NPY  : {STRATUM_NPY}")
    print(f"Allocation audit NPY     : {ALLOCATION_AUDIT_NPY}")
    print(f"Audit JSON               : {AUDIT_JSON}")

    print("\nUNIT SUMMARY")
    print(
        unit_audit[
            [
                "experiment_id",
                "common_rows",
                "eligible_all_rows",
                "development_union_rows",
                "holdout_rows",
                "unique_crops_holdout",
                "minimum_center_count",
                "minimum_boundary_count",
                "minimum_valid_time_count",
                "minimum_reference_parcel_count",
            ]
        ].to_string(index=False)
    )

    print("\nMARGINAL ALLOCATION SUMMARY")
    print(
        allocation_audit[
            [
                "experiment_id",
                "holdout_rows",
                "provisional_final_rows",
                "shortlist_rows",
                "minimum_joint_cell_capacity",
                "maximum_joint_cell_capacity",
                "minimum_final_cell_quota",
                "maximum_final_cell_quota",
                "minimum_shortlist_cell_quota",
                "maximum_shortlist_cell_quota",
                "exact_final_boundary_margins",
                "exact_final_size_margins",
                "exact_shortlist_boundary_margins",
                "exact_shortlist_size_margins",
            ]
        ].to_string(index=False)
    )


if __name__ == "__main__":
    main()
