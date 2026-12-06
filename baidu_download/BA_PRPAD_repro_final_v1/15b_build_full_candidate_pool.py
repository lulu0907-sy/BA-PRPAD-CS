# -*- coding: utf-8 -*-
"""Rebuild the full eligible holdout candidate pool for the expanded benchmark.

This stage is necessary because Stage 15a found that the nominal full-benchmark
workspace contains no candidate/index table. The only populated semi-synthetic
workspace is the completed 120-case pilot.

This script reconstructs the full candidate pool directly from the six frozen
formal year-region outputs, using the same eligibility rules as the audited
pilot-manifest builder:

- parcel belongs to the five-method common set;
- crop label is available;
- center pixels >= 30;
- boundary pixels >= 3;
- valid times >= 20;
- BA-PRPAD reference parcels >= 10;
- source Stage-3 chunk exists.

Development holdout
-------------------
The expanded benchmark must not reuse parcels involved in pilot development.
The holdout pool excludes the union of:
- the original pilot-v1 manifest, when present;
- the final clip-safe pilot-v2 manifest.

Stratification
--------------
Within each year-region unit, candidates receive:
- boundary-ratio quartile Q1..Q4;
- parcel-size quartile Q1..Q4.

This creates 16 strata per unit and 96 strata overall.

Deterministic feasibility shortlist
-----------------------------------
The script does NOT assign final case types and does NOT inject anomalies.
It creates a crop-diverse, deterministic shortlist of up to 12 parcels per
year-region x boundary-quartile x size-quartile stratum.

The provisional full-benchmark target is 6 final cases per stratum:
- 2 core_level_shift;
- 2 boundary_only;
- 2 clean_control.

If all 96 strata remain feasible after clip-safe scanning, this gives:
    96 strata x 6 cases = 576 final cases.

The 12-per-stratum shortlist is a 2x oversampled input to the next clip-safe
feasibility scan. The final 576-case manifest is not created here.

Outputs
-------
output_npy_v1/12_semisynthetic_benchmark_v1/
    full_candidate_pool_all.npy/.csv
    full_candidate_pool_holdout.npy/.csv
    full_candidate_feasibility_shortlist.npy/.csv
    full_candidate_unit_audit.npy/.csv
    full_candidate_stratum_capacity.npy/.csv
    full_candidate_crop_distribution.npy/.csv
    full_candidate_pool_audit.json

Run from project root:
    python .\15b_build_full_candidate_pool.py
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

RANDOM_SEED = 42

MIN_CENTER_PIXELS = 30
MIN_BOUNDARY_PIXELS = 3
MIN_VALID_TIMES = 20
MIN_REFERENCE_PARCELS = 10

BOUNDARY_QUARTILES = ("Q1", "Q2", "Q3", "Q4")
SIZE_QUARTILES = ("Q1", "Q2", "Q3", "Q4")

FINAL_CASES_PER_STRATUM = 6
FINAL_PER_CASE_TYPE_PER_STRATUM = 2
SHORTLIST_PER_STRATUM = 12

EXPECTED_STRATA_PER_UNIT = 16
EXPECTED_TOTAL_STRATA = 96
PROVISIONAL_FINAL_CASES = (
    EXPECTED_TOTAL_STRATA
    * FINAL_CASES_PER_STRATUM
)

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
        "Could not locate the project root. Store this script in the "
        "project root or its semisynthetic subdirectory."
    )


PROJECT_ROOT = resolve_project_root()
OUTPUT_ROOT = PROJECT_ROOT / "output_npy_v1"

COMMON_DIR = (
    OUTPUT_ROOT
    / "common_set_summary_2019-2020_TCG-TCF-TDG_6units"
)
COMMON_MANIFEST_PATH = (
    COMMON_DIR
    / "common_set_parcel_manifest.npy"
)
COMMON_AUDIT_PATH = (
    COMMON_DIR
    / "common_set_audit.json"
)

PREFLIGHT_DIR = (
    OUTPUT_ROOT
    / "15_full_benchmark_preflight_v1"
)
PREFLIGHT_AUDIT_PATH = (
    PREFLIGHT_DIR
    / "full_benchmark_preflight_audit.json"
)

PILOT_V1_MANIFEST_PATH = (
    OUTPUT_ROOT
    / "12_semisynthetic_pilot_v1"
    / "pilot_parcel_manifest.npy"
)
PILOT_V2_MANIFEST_PATH = (
    OUTPUT_ROOT
    / "12_semisynthetic_pilot_clip_safe_v2"
    / "pilot_clip_safe_v2_manifest.npy"
)

BENCHMARK_DIR = (
    OUTPUT_ROOT
    / "12_semisynthetic_benchmark_v1"
)

POOL_ALL_NPY = (
    BENCHMARK_DIR
    / "full_candidate_pool_all.npy"
)
POOL_ALL_CSV = (
    BENCHMARK_DIR
    / "full_candidate_pool_all.csv"
)

POOL_HOLDOUT_NPY = (
    BENCHMARK_DIR
    / "full_candidate_pool_holdout.npy"
)
POOL_HOLDOUT_CSV = (
    BENCHMARK_DIR
    / "full_candidate_pool_holdout.csv"
)

SHORTLIST_NPY = (
    BENCHMARK_DIR
    / "full_candidate_feasibility_shortlist.npy"
)
SHORTLIST_CSV = (
    BENCHMARK_DIR
    / "full_candidate_feasibility_shortlist.csv"
)

UNIT_AUDIT_NPY = (
    BENCHMARK_DIR
    / "full_candidate_unit_audit.npy"
)
UNIT_AUDIT_CSV = (
    BENCHMARK_DIR
    / "full_candidate_unit_audit.csv"
)

STRATUM_NPY = (
    BENCHMARK_DIR
    / "full_candidate_stratum_capacity.npy"
)
STRATUM_CSV = (
    BENCHMARK_DIR
    / "full_candidate_stratum_capacity.csv"
)

CROP_NPY = (
    BENCHMARK_DIR
    / "full_candidate_crop_distribution.npy"
)
CROP_CSV = (
    BENCHMARK_DIR
    / "full_candidate_crop_distribution.csv"
)

AUDIT_JSON = (
    BENCHMARK_DIR
    / "full_candidate_pool_audit.json"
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


def normalize_year(value: Any) -> str:
    text = str(value)

    if text.endswith(".0"):
        text = text[:-2]

    return text


def normalize_region(value: Any) -> str:
    return str(value).strip()


def normalize_file(value: Any) -> str:
    return str(value)


def normalize_keys(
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
        },
        "key-normalized table",
    )

    output["year"] = output[
        "year"
    ].map(normalize_year)

    output["region"] = output[
        "region"
    ].map(normalize_region)

    output["file"] = output[
        "file"
    ].map(normalize_file)

    output["parcel_id"] = pd.to_numeric(
        output["parcel_id"],
        errors="raise",
    ).astype(np.int64)

    return output


def choose_reference_count_column(
    frame: pd.DataFrame,
) -> str:
    for column in (
        "reference_parcel_count_y",
        "reference_parcel_count_x",
        "reference_parcel_count",
    ):
        if column in frame.columns:
            return column

    raise KeyError(
        "No reference parcel-count column was found in the formal "
        "BA-PRPAD result table."
    )


def safe_qcut(
    series: pd.Series,
    *,
    labels: tuple[str, ...],
) -> pd.Series:
    numeric = pd.to_numeric(
        series,
        errors="coerce",
    )

    try:
        result = pd.qcut(
            numeric,
            q=len(labels),
            labels=list(labels),
            duplicates="drop",
        )
    except ValueError:
        ranks = numeric.rank(
            method="first"
        )

        result = pd.qcut(
            ranks,
            q=len(labels),
            labels=list(labels),
            duplicates="drop",
        )

    return (
        result.astype("object")
        .fillna("unknown")
        .astype(str)
    )


def stable_priority(
    seed: int,
    text: str,
) -> int:
    digest = hashlib.sha256(
        f"{seed}|{text}".encode("utf-8")
    ).digest()

    return int.from_bytes(
        digest[:8],
        byteorder="little",
        signed=False,
    )


def parcel_uid_from_keys(
    frame: pd.DataFrame,
) -> pd.Series:
    return (
        frame["year"].astype(str)
        + "|"
        + frame["region"].astype(str)
        + "|"
        + frame["file"].astype(str)
        + "|"
        + frame["parcel_id"].astype(str)
    )


def development_parcel_sets() -> tuple[
    set[str],
    set[str],
    dict[str, str],
]:
    pilot_v1: set[str] = set()
    pilot_v2: set[str] = set()
    source_hashes: dict[str, str] = {}

    if PILOT_V1_MANIFEST_PATH.exists():
        v1 = read_table(
            PILOT_V1_MANIFEST_PATH
        )

        require_columns(
            v1,
            {"parcel_uid"},
            "pilot-v1 manifest",
        )

        pilot_v1 = set(
            v1["parcel_uid"].astype(str)
        )

        source_hashes[
            "pilot_v1_manifest"
        ] = sha256_file(
            PILOT_V1_MANIFEST_PATH
        )

    require_path(
        PILOT_V2_MANIFEST_PATH
    )

    v2 = read_table(
        PILOT_V2_MANIFEST_PATH
    )

    require_columns(
        v2,
        {"parcel_uid"},
        "pilot-v2 manifest",
    )

    pilot_v2 = set(
        v2["parcel_uid"].astype(str)
    )

    source_hashes[
        "pilot_v2_manifest"
    ] = sha256_file(
        PILOT_V2_MANIFEST_PATH
    )

    return (
        pilot_v1,
        pilot_v2,
        source_hashes,
    )


def crop_diverse_shortlist(
    group: pd.DataFrame,
    *,
    n: int,
) -> pd.DataFrame:
    if group.empty:
        return group.copy()

    working = group.copy()

    working[
        "deterministic_priority"
    ] = working[
        "parcel_uid"
    ].astype(str).map(
        lambda value: stable_priority(
            RANDOM_SEED,
            value,
        )
    )

    crop_sizes = (
        working.groupby(
            "crop_label",
            dropna=False,
        )
        .size()
        .to_dict()
    )

    crop_order = sorted(
        crop_sizes,
        key=lambda crop: (
            int(crop_sizes[crop]),
            stable_priority(
                RANDOM_SEED,
                f"crop|{crop}",
            ),
        ),
    )

    crop_frames: dict[
        Any,
        pd.DataFrame,
    ] = {}

    for crop in crop_order:
        crop_frames[crop] = (
            working[
                working["crop_label"].eq(
                    crop
                )
            ]
            .sort_values(
                [
                    "deterministic_priority",
                    "parcel_uid",
                ]
            )
            .reset_index(drop=True)
        )

    positions = {
        crop: 0
        for crop in crop_order
    }

    selected_indices: list[int] = []

    while len(selected_indices) < min(
        n,
        len(working),
    ):
        progress = False

        for crop in crop_order:
            position = positions[crop]
            frame = crop_frames[crop]

            if position >= len(frame):
                continue

            selected_indices.append(
                int(
                    frame.iloc[position][
                        "_source_index"
                    ]
                )
            )

            positions[crop] += 1
            progress = True

            if len(selected_indices) >= min(
                n,
                len(working),
            ):
                break

        if not progress:
            break

    selected = (
        working.loc[
            selected_indices
        ]
        .copy()
        .sort_values(
            [
                "deterministic_priority",
                "parcel_uid",
            ]
        )
        .reset_index(drop=True)
    )

    selected[
        "shortlist_rank_within_stratum"
    ] = np.arange(
        1,
        len(selected) + 1,
        dtype=np.int32,
    )

    return selected


# =============================================================================
# Unit reconstruction
# =============================================================================
def load_unit_candidate_source(
    *,
    year: str,
    region: str,
    common: pd.DataFrame,
    pilot_v1_uids: set[str],
    pilot_v2_uids: set[str],
) -> tuple[
    pd.DataFrame,
    dict[str, Any],
]:
    unit = f"{year}_{region}"
    unit_dir = OUTPUT_ROOT / unit

    center_path = (
        unit_dir
        / "05_center_boundary"
        / "parcel_boundary_center_difference.npy"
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
        require_path(path)

    common_unit = common[
        common["year"].eq(year)
        & common["region"].eq(region)
    ].copy()

    center = normalize_keys(
        read_table(center_path)
    )

    chunk_manifest = read_table(
        chunk_manifest_path
    ).copy()

    ba = normalize_keys(
        read_table(ba_path)
    )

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

    require_columns(
        center,
        center_required,
        f"{unit} center-boundary table",
    )

    chunk_required = {
        "source_file",
        "chunk_file",
        "time_count",
        "max_time_count",
    }

    require_columns(
        chunk_manifest,
        chunk_required,
        f"{unit} chunk manifest",
    )

    ref_count_column = (
        choose_reference_count_column(
            ba
        )
    )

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
    ].copy()

    ba_small = ba_small.rename(
        columns={
            ref_count_column:
                "reference_parcel_count"
        }
    )

    chunk_small = chunk_manifest[
        [
            "source_file",
            "chunk_file",
            "time_count",
            "max_time_count",
        ]
    ].copy()

    chunk_small = chunk_small.rename(
        columns={
            "source_file": "file",
        }
    )

    chunk_small["file"] = chunk_small[
        "file"
    ].astype(str)

    for frame, label, keys in (
        (
            center_small,
            "center-boundary table",
            [
                "year",
                "region",
                "file",
                "parcel_id",
            ],
        ),
        (
            ba_small,
            "BA-PRPAD result",
            [
                "year",
                "region",
                "file",
                "parcel_id",
            ],
        ),
        (
            chunk_small,
            "chunk manifest",
            ["file"],
        ),
    ):
        duplicates = int(
            frame.duplicated(
                keys,
                keep=False,
            ).sum()
        )

        if duplicates:
            raise AssertionError(
                f"{unit} {label}: duplicate key rows="
                f"{duplicates}"
            )

    merged = (
        common_unit
        .merge(
            center_small,
            on=[
                "year",
                "region",
                "file",
                "parcel_id",
            ],
            how="left",
            validate="one_to_one",
        )
        .merge(
            ba_small,
            on=[
                "year",
                "region",
                "file",
                "parcel_id",
            ],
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

    merged[
        "source_stage3_path"
    ] = merged["chunk_file"].map(
        lambda value: (
            str(
                (
                    unit_dir
                    / "03_pixel_timeseries"
                    / str(value)
                ).resolve()
            )
            if pd.notna(value)
            else ""
        )
    )

    merged[
        "source_center_boundary_path"
    ] = str(
        center_path.resolve()
    )

    merged[
        "source_ba_result_path"
    ] = str(
        ba_path.resolve()
    )

    merged[
        "stage3_path_exists"
    ] = merged[
        "source_stage3_path"
    ].map(
        lambda value: (
            Path(value).exists()
            if value
            else False
        )
    )

    merged[
        "has_crop_label"
    ] = merged[
        "crop_label"
    ].notna()

    merged[
        "passes_center_pixels"
    ] = pd.to_numeric(
        merged["center_count"],
        errors="coerce",
    ).ge(
        MIN_CENTER_PIXELS
    )

    merged[
        "passes_boundary_pixels"
    ] = pd.to_numeric(
        merged["boundary_count"],
        errors="coerce",
    ).ge(
        MIN_BOUNDARY_PIXELS
    )

    merged[
        "passes_valid_times"
    ] = pd.to_numeric(
        merged["valid_time_count"],
        errors="coerce",
    ).ge(
        MIN_VALID_TIMES
    )

    merged[
        "passes_reference_parcels"
    ] = pd.to_numeric(
        merged["reference_parcel_count"],
        errors="coerce",
    ).ge(
        MIN_REFERENCE_PARCELS
    )

    merged[
        "eligible_all"
    ] = (
        merged["has_crop_label"]
        & merged["passes_center_pixels"]
        & merged["passes_boundary_pixels"]
        & merged["passes_valid_times"]
        & merged["passes_reference_parcels"]
        & merged["stage3_path_exists"]
    )

    eligible = merged[
        merged["eligible_all"]
    ].copy()

    if eligible.empty:
        raise RuntimeError(
            f"{unit}: no eligible candidates."
        )

    eligible[
        "crop_label"
    ] = pd.to_numeric(
        eligible["crop_label"],
        errors="raise",
    ).astype(np.int64)

    for column in (
        "pixel_count",
        "center_count",
        "boundary_count",
        "valid_time_count",
        "reference_parcel_count",
        "time_count",
        "max_time_count",
    ):
        eligible[column] = pd.to_numeric(
            eligible[column],
            errors="raise",
        ).astype(np.int64)

    for column in (
        "center_ratio",
        "boundary_ratio",
    ):
        eligible[column] = pd.to_numeric(
            eligible[column],
            errors="raise",
        ).astype(np.float64)

    eligible[
        "boundary_ratio_quartile"
    ] = safe_qcut(
        eligible["boundary_ratio"],
        labels=BOUNDARY_QUARTILES,
    )

    eligible[
        "size_quartile"
    ] = safe_qcut(
        eligible["pixel_count"],
        labels=SIZE_QUARTILES,
    )

    if set(
        eligible[
            "boundary_ratio_quartile"
        ].unique()
    ) != set(
        BOUNDARY_QUARTILES
    ):
        raise AssertionError(
            f"{unit}: boundary quartiles are incomplete."
        )

    if set(
        eligible[
            "size_quartile"
        ].unique()
    ) != set(
        SIZE_QUARTILES
    ):
        raise AssertionError(
            f"{unit}: size quartiles are incomplete."
        )

    eligible[
        "original_pilot_v1_member"
    ] = eligible[
        "parcel_uid"
    ].astype(str).isin(
        pilot_v1_uids
    )

    eligible[
        "final_pilot_v2_member"
    ] = eligible[
        "parcel_uid"
    ].astype(str).isin(
        pilot_v2_uids
    )

    eligible[
        "development_pilot_member"
    ] = (
        eligible[
            "original_pilot_v1_member"
        ]
        | eligible[
            "final_pilot_v2_member"
        ]
    )

    eligible[
        "holdout_eligible"
    ] = ~eligible[
        "development_pilot_member"
    ]

    eligible[
        "candidate_pool_version"
    ] = "full_candidate_pool_v1"

    eligible[
        "_source_index"
    ] = eligible.index.astype(
        np.int64
    )

    audit = {
        "year": year,
        "region": region,
        "experiment_id": unit,
        "common_rows": int(
            len(common_unit)
        ),
        "merged_rows": int(
            len(merged)
        ),
        "missing_center_metrics": int(
            merged["crop_label"].isna().sum()
        ),
        "missing_reference_count": int(
            merged[
                "reference_parcel_count"
            ].isna().sum()
        ),
        "missing_chunk_mapping": int(
            merged[
                "chunk_file"
            ].isna().sum()
        ),
        "failed_center_pixels": int(
            (
                ~merged[
                    "passes_center_pixels"
                ]
            ).sum()
        ),
        "failed_boundary_pixels": int(
            (
                ~merged[
                    "passes_boundary_pixels"
                ]
            ).sum()
        ),
        "failed_valid_times": int(
            (
                ~merged[
                    "passes_valid_times"
                ]
            ).sum()
        ),
        "failed_reference_parcels": int(
            (
                ~merged[
                    "passes_reference_parcels"
                ]
            ).sum()
        ),
        "missing_stage3_paths": int(
            (
                ~merged[
                    "stage3_path_exists"
                ]
            ).sum()
        ),
        "eligible_all_rows": int(
            len(eligible)
        ),
        "original_pilot_v1_rows": int(
            eligible[
                "original_pilot_v1_member"
            ].sum()
        ),
        "final_pilot_v2_rows": int(
            eligible[
                "final_pilot_v2_member"
            ].sum()
        ),
        "development_union_rows": int(
            eligible[
                "development_pilot_member"
            ].sum()
        ),
        "holdout_rows": int(
            eligible[
                "holdout_eligible"
            ].sum()
        ),
        "unique_crops_all": int(
            eligible[
                "crop_label"
            ].nunique()
        ),
        "unique_crops_holdout": int(
            eligible.loc[
                eligible[
                    "holdout_eligible"
                ],
                "crop_label",
            ].nunique()
        ),
        "minimum_center_count": int(
            eligible[
                "center_count"
            ].min()
        ),
        "minimum_boundary_count": int(
            eligible[
                "boundary_count"
            ].min()
        ),
        "minimum_valid_time_count": int(
            eligible[
                "valid_time_count"
            ].min()
        ),
        "minimum_reference_parcel_count": int(
            eligible[
                "reference_parcel_count"
            ].min()
        ),
        "center_source_path": str(
            center_path.resolve()
        ),
        "chunk_manifest_path": str(
            chunk_manifest_path.resolve()
        ),
        "ba_source_path": str(
            ba_path.resolve()
        ),
        "center_source_sha256": sha256_file(
            center_path
        ),
        "chunk_manifest_sha256": sha256_file(
            chunk_manifest_path
        ),
        "ba_source_sha256": sha256_file(
            ba_path
        ),
    }

    return eligible, audit


# =============================================================================
# Main
# =============================================================================
def main() -> None:
    print("=" * 120)
    print("STAGE 15B — REBUILD FULL HOLDOUT CANDIDATE POOL")
    print("=" * 120)
    print(f"Project root             : {PROJECT_ROOT}")
    print(f"Common manifest          : {COMMON_MANIFEST_PATH}")
    print(f"Benchmark output         : {BENCHMARK_DIR}")
    print(f"Random seed              : {RANDOM_SEED}")
    print(f"Shortlist per stratum    : {SHORTLIST_PER_STRATUM}")
    print(f"Final cases per stratum  : {FINAL_CASES_PER_STRATUM}")
    print(f"Provisional final cases  : {PROVISIONAL_FINAL_CASES}")
    print(f"Force                     : {FORCE}")
    print("=" * 120)

    for path in (
        COMMON_MANIFEST_PATH,
        COMMON_AUDIT_PATH,
        PREFLIGHT_AUDIT_PATH,
        PILOT_V2_MANIFEST_PATH,
    ):
        require_path(path)

    common_audit = load_json(
        COMMON_AUDIT_PATH
    )

    preflight_audit = load_json(
        PREFLIGHT_AUDIT_PATH
    )

    if common_audit.get(
        "status"
    ) != "passed":
        raise AssertionError(
            "Common-set audit did not pass."
        )

    if preflight_audit.get(
        "status"
    ) != "passed":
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
        AUDIT_JSON,
    )

    existing = [
        path
        for path in outputs
        if path.exists()
    ]

    if existing and not FORCE:
        raise FileExistsError(
            "Stage-15b outputs already exist. Move only these candidate-pool "
            "files or the empty benchmark directory aside before rerunning:\n"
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

    common = normalize_keys(
        read_table(
            COMMON_MANIFEST_PATH
        )
    )

    require_columns(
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
            f"Common-set rows={len(common)}, "
            "expected=131401."
        )

    reconstructed_uid = (
        parcel_uid_from_keys(
            common
        )
    )

    if not reconstructed_uid.equals(
        common[
            "parcel_uid"
        ].astype(str)
    ):
        raise AssertionError(
            "Common-set parcel_uid is inconsistent "
            "with year|region|file|parcel_id."
        )

    if common[
        "parcel_uid"
    ].duplicated().any():
        raise AssertionError(
            "Common-set manifest contains duplicate "
            "parcel_uid rows."
        )

    (
        pilot_v1_uids,
        pilot_v2_uids,
        pilot_source_hashes,
    ) = development_parcel_sets()

    development_union = (
        pilot_v1_uids
        | pilot_v2_uids
    )

    print(
        f"Original pilot-v1 parcels : "
        f"{len(pilot_v1_uids)}"
    )

    print(
        f"Final pilot-v2 parcels    : "
        f"{len(pilot_v2_uids)}"
    )

    print(
        f"Development union parcels : "
        f"{len(development_union)}"
    )

    unit_tables: list[
        pd.DataFrame
    ] = []

    unit_audits: list[
        dict[str, Any]
    ] = []

    for year, region in UNITS:
        print("\n" + "-" * 120)
        print(
            f"RECONSTRUCT UNIT: "
            f"{year}_{region}"
        )
        print("-" * 120)

        unit_candidates, audit = (
            load_unit_candidate_source(
                year=year,
                region=region,
                common=common,
                pilot_v1_uids=(
                    pilot_v1_uids
                ),
                pilot_v2_uids=(
                    pilot_v2_uids
                ),
            )
        )

        unit_tables.append(
            unit_candidates
        )

        unit_audits.append(
            audit
        )

        print(
            f"common={audit['common_rows']:,}, "
            f"eligible={audit['eligible_all_rows']:,}, "
            f"development_excluded="
            f"{audit['development_union_rows']:,}, "
            f"holdout={audit['holdout_rows']:,}, "
            f"crops={audit['unique_crops_holdout']}"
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

    pool_all[
        "_source_index"
    ] = np.arange(
        len(pool_all),
        dtype=np.int64,
    )

    if pool_all[
        "parcel_uid"
    ].duplicated().any():
        raise AssertionError(
            "Full candidate pool contains duplicate "
            "parcel_uid rows."
        )

    pool_holdout = pool_all[
        pool_all[
            "holdout_eligible"
        ].astype(bool)
    ].copy()

    if pool_holdout[
        "parcel_uid"
    ].isin(
        development_union
    ).any():
        raise AssertionError(
            "Development-pilot parcel leaked into "
            "the holdout candidate pool."
        )

    pool_holdout[
        "deterministic_priority"
    ] = pool_holdout[
        "parcel_uid"
    ].astype(str).map(
        lambda value: stable_priority(
            RANDOM_SEED,
            value,
        )
    )

    stratum_rows: list[
        dict[str, Any]
    ] = []

    shortlist_parts: list[
        pd.DataFrame
    ] = []

    grouped = pool_holdout.groupby(
        [
            "year",
            "region",
            "boundary_ratio_quartile",
            "size_quartile",
        ],
        sort=True,
        dropna=False,
    )

    for (
        year,
        region,
        boundary_quartile,
        size_quartile,
    ), group in grouped:
        selected = crop_diverse_shortlist(
            group,
            n=SHORTLIST_PER_STRATUM,
        )

        selected[
            "planned_final_cases_per_stratum"
        ] = FINAL_CASES_PER_STRATUM

        selected[
            "planned_final_per_case_type"
        ] = (
            FINAL_PER_CASE_TYPE_PER_STRATUM
        )

        selected[
            "shortlist_target_per_stratum"
        ] = SHORTLIST_PER_STRATUM

        selected[
            "requires_clip_safe_scan"
        ] = True

        shortlist_parts.append(
            selected
        )

        stratum_rows.append(
            {
                "year": str(year),
                "region": str(region),
                "experiment_id": (
                    f"{year}_{region}"
                ),
                "boundary_ratio_quartile": str(
                    boundary_quartile
                ),
                "size_quartile": str(
                    size_quartile
                ),
                "holdout_candidate_count": int(
                    len(group)
                ),
                "unique_crop_count": int(
                    group[
                        "crop_label"
                    ].nunique()
                ),
                "shortlist_count": int(
                    len(selected)
                ),
                "shortlist_target": int(
                    SHORTLIST_PER_STRATUM
                ),
                "shortlist_shortage": int(
                    max(
                        0,
                        SHORTLIST_PER_STRATUM
                        - len(selected),
                    )
                ),
                "provisional_final_target": int(
                    FINAL_CASES_PER_STRATUM
                ),
                "minimum_required_for_final": int(
                    FINAL_CASES_PER_STRATUM
                ),
                "has_minimum_final_capacity": bool(
                    len(group)
                    >= FINAL_CASES_PER_STRATUM
                ),
                "has_full_shortlist_capacity": bool(
                    len(group)
                    >= SHORTLIST_PER_STRATUM
                ),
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
                    group[
                        "center_count"
                    ].min()
                ),
                "minimum_boundary_count": int(
                    group[
                        "boundary_count"
                    ].min()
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

    if len(stratum_capacity) != (
        EXPECTED_TOTAL_STRATA
    ):
        raise AssertionError(
            f"Observed strata="
            f"{len(stratum_capacity)}, "
            f"expected={EXPECTED_TOTAL_STRATA}."
        )

    if not stratum_capacity[
        "has_minimum_final_capacity"
    ].all():
        failures = stratum_capacity[
            ~stratum_capacity[
                "has_minimum_final_capacity"
            ]
        ]

        raise RuntimeError(
            "At least one holdout stratum cannot support "
            "the provisional 6-case final target:\n"
            + failures.to_string(
                index=False
            )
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

    if shortlist[
        "parcel_uid"
    ].duplicated().any():
        raise AssertionError(
            "Feasibility shortlist contains duplicate "
            "parcel_uid rows."
        )

    if shortlist[
        "parcel_uid"
    ].isin(
        development_union
    ).any():
        raise AssertionError(
            "Development-pilot parcel leaked into "
            "the feasibility shortlist."
        )

    shortlist_counts = (
        shortlist.groupby(
            [
                "year",
                "region",
                "boundary_ratio_quartile",
                "size_quartile",
            ]
        )
        .size()
    )

    expected_shortlist_rows = int(
        stratum_capacity[
            "shortlist_count"
        ].sum()
    )

    if len(shortlist) != (
        expected_shortlist_rows
    ):
        raise AssertionError(
            "Shortlist row accounting failed."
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

    crop_distribution = (
        crop_distribution.merge(
            shortlist_crop,
            on=[
                "year",
                "region",
                "crop_label",
            ],
            how="left",
            validate="one_to_one",
        )
    )

    crop_distribution[
        "shortlist_count"
    ] = crop_distribution[
        "shortlist_count"
    ].fillna(0).astype(
        np.int64
    )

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
            + [
                "deterministic_priority",
            ]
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

    shortage_cells = int(
        (
            stratum_capacity[
                "shortlist_shortage"
            ]
            > 0
        ).sum()
    )

    full_shortlist_capacity_cells = int(
        stratum_capacity[
            "has_full_shortlist_capacity"
        ].sum()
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
        "common_manifest": {
            "path": str(
                COMMON_MANIFEST_PATH
            ),
            "sha256": sha256_file(
                COMMON_MANIFEST_PATH
            ),
            "rows": int(
                len(common)
            ),
        },
        "stage15a_preflight": {
            "path": str(
                PREFLIGHT_AUDIT_PATH
            ),
            "sha256": sha256_file(
                PREFLIGHT_AUDIT_PATH
            ),
            "status": (
                preflight_audit.get(
                    "status"
                )
            ),
        },
        "pilot_manifest_hashes": (
            pilot_source_hashes
        ),
        "random_seed": RANDOM_SEED,
        "eligibility_rules": {
            "minimum_center_pixels": (
                MIN_CENTER_PIXELS
            ),
            "minimum_boundary_pixels": (
                MIN_BOUNDARY_PIXELS
            ),
            "minimum_valid_times": (
                MIN_VALID_TIMES
            ),
            "minimum_reference_parcels": (
                MIN_REFERENCE_PARCELS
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
            "unit_count": int(
                len(unit_audit)
            ),
            "stratum_count": int(
                len(stratum_capacity)
            ),
            "crop_distribution_rows": int(
                len(crop_distribution)
            ),
        },
        "provisional_full_benchmark_design": {
            "boundary_quartiles": list(
                BOUNDARY_QUARTILES
            ),
            "size_quartiles": list(
                SIZE_QUARTILES
            ),
            "strata_per_unit": (
                EXPECTED_STRATA_PER_UNIT
            ),
            "total_strata": (
                EXPECTED_TOTAL_STRATA
            ),
            "final_cases_per_stratum": (
                FINAL_CASES_PER_STRATUM
            ),
            "final_per_case_type_per_stratum": (
                FINAL_PER_CASE_TYPE_PER_STRATUM
            ),
            "provisional_final_case_count": (
                PROVISIONAL_FINAL_CASES
            ),
            "shortlist_per_stratum": (
                SHORTLIST_PER_STRATUM
            ),
            "expected_full_shortlist_rows": (
                EXPECTED_TOTAL_STRATA
                * SHORTLIST_PER_STRATUM
            ),
            "actual_shortlist_rows": int(
                len(shortlist_output)
            ),
            "full_shortlist_capacity_cells": (
                full_shortlist_capacity_cells
            ),
            "shortage_cells": shortage_cells,
            "final_design_is_provisional": True,
            "final_manifest_created": False,
        },
        "no_case_type_assigned": True,
        "no_injection_generated": True,
        "next_required_step": (
            "Run clip-safe window feasibility scanning on the deterministic "
            "shortlist. Evaluate core and boundary target regions across "
            "early, middle and late 3-time windows before assigning final "
            "case types."
        ),
        "output_hashes": {
            "pool_all": sha256_file(
                POOL_ALL_NPY
            ),
            "pool_holdout": sha256_file(
                POOL_HOLDOUT_NPY
            ),
            "shortlist": sha256_file(
                SHORTLIST_NPY
            ),
            "unit_audit": sha256_file(
                UNIT_AUDIT_NPY
            ),
            "stratum_capacity": sha256_file(
                STRATUM_NPY
            ),
            "crop_distribution": sha256_file(
                CROP_NPY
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
    print("STAGE 15B FULL CANDIDATE POOL PASSED")
    print("=" * 120)
    print(
        f"Eligible all rows        : "
        f"{len(pool_all_output):,}"
    )
    print(
        f"Development union        : "
        f"{len(development_union):,}"
    )
    print(
        f"Holdout candidate rows   : "
        f"{len(pool_holdout_output):,}"
    )
    print(
        f"Observed strata          : "
        f"{len(stratum_capacity)}"
    )
    print(
        f"Shortlist rows           : "
        f"{len(shortlist_output):,}"
    )
    print(
        f"Full-capacity strata     : "
        f"{full_shortlist_capacity_cells}/"
        f"{EXPECTED_TOTAL_STRATA}"
    )
    print(
        f"Shortage strata          : "
        f"{shortage_cells}"
    )
    print(
        f"Provisional final cases  : "
        f"{PROVISIONAL_FINAL_CASES}"
    )
    print(
        "Case types assigned      : False"
    )
    print(
        "Injection generated      : False"
    )
    print(
        f"Holdout pool NPY         : "
        f"{POOL_HOLDOUT_NPY}"
    )
    print(
        f"Feasibility shortlist NPY: "
        f"{SHORTLIST_NPY}"
    )
    print(
        f"Stratum capacity NPY     : "
        f"{STRATUM_NPY}"
    )
    print(
        f"Audit JSON               : "
        f"{AUDIT_JSON}"
    )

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
        ].to_string(
            index=False
        )
    )

    print("\nSTRATUM CAPACITY SUMMARY")
    print(
        stratum_capacity.groupby(
            ["year", "region"],
            as_index=False,
        )
        .agg(
            strata=(
                "holdout_candidate_count",
                "size",
            ),
            minimum_holdout_candidates=(
                "holdout_candidate_count",
                "min",
            ),
            maximum_holdout_candidates=(
                "holdout_candidate_count",
                "max",
            ),
            shortlist_rows=(
                "shortlist_count",
                "sum",
            ),
            shortage_cells=(
                "shortlist_shortage",
                lambda values: int(
                    (values > 0).sum()
                ),
            ),
        )
        .to_string(
            index=False
        )
    )


if __name__ == "__main__":
    main()
