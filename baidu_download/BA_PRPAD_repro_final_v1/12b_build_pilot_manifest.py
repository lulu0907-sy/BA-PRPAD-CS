# -*- coding: utf-8 -*-
"""Build a 120-parcel semi-synthetic pilot manifest.

Read-only with respect to all formal Stage-3/4/6 outputs.
Creates only new files under:
    output_npy_v1/12_semisynthetic_pilot_v1/

Sampling:
- 20 parcels per year-region unit;
- 5 parcels from each boundary-ratio quartile where possible;
- fixed RNG seed 42;
- per unit: 8 core-level-shift, 6 boundary-only, 6 clean-control cases.

Run from the project root:
    python .\12b_build_pilot_manifest.py

The script also works when stored under .\semisynthetic\.
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from npy_table_io import read_table, save_dataframe_npy


UNITS = (
    ("2019", "TCG"),
    ("2019", "TCF"),
    ("2019", "TDG"),
    ("2020", "TCG"),
    ("2020", "TCF"),
    ("2020", "TDG"),
)

PILOT_PER_UNIT = 20
RANDOM_SEED = 42

MIN_CENTER_PIXELS = 30
MIN_BOUNDARY_PIXELS = 3
MIN_VALID_TIMES = 20
MIN_REFERENCE_PARCELS = 10

FORCE = False


def resolve_project_root() -> Path:
    here = Path(__file__).resolve()

    candidates = [
        here.parent,
        here.parents[1],
    ]

    for candidate in candidates:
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
COMMON_DIR = (
    OUTPUT_ROOT
    / "common_set_summary_2019-2020_TCG-TCF-TDG_6units"
)
COMMON_MANIFEST_PATH = COMMON_DIR / "common_set_parcel_manifest.npy"

PILOT_DIR = OUTPUT_ROOT / "12_semisynthetic_pilot_v1"
OUT_NPY = PILOT_DIR / "pilot_parcel_manifest.npy"
OUT_CSV = PILOT_DIR / "pilot_parcel_manifest.csv"
AUDIT_NPY = PILOT_DIR / "pilot_manifest_audit.npy"
AUDIT_CSV = PILOT_DIR / "pilot_manifest_audit.csv"
AUDIT_JSON = PILOT_DIR / "pilot_manifest_audit.json"


def time_columns(frame: pd.DataFrame) -> list[str]:
    cols = [
        str(column)
        for column in frame.columns
        if str(column).startswith("t")
        and str(column)[1:].isdigit()
    ]
    return sorted(cols, key=lambda value: int(value[1:]))


def choose_reference_count_column(frame: pd.DataFrame) -> str:
    candidates = (
        "reference_parcel_count_y",
        "reference_parcel_count_x",
        "reference_parcel_count",
    )
    for column in candidates:
        if column in frame.columns:
            return column
    raise KeyError(
        "No reference parcel-count column was found in the formal "
        "BA-PRPAD result table."
    )


def safe_qcut(
    series: pd.Series,
    *,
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


def sample_five_per_boundary_quartile(
    candidates: pd.DataFrame,
    *,
    rng: np.random.Generator,
) -> pd.DataFrame:
    candidates = candidates.copy()

    candidates["boundary_ratio_quartile"] = safe_qcut(
        candidates["boundary_ratio"],
        labels=["Q1", "Q2", "Q3", "Q4"],
    )

    candidates["size_quartile"] = safe_qcut(
        candidates["pixel_count"],
        labels=["Q1", "Q2", "Q3", "Q4"],
    )

    selected_parts: list[pd.DataFrame] = []
    selected_uids: set[str] = set()

    for quartile in ("Q1", "Q2", "Q3", "Q4"):
        group = candidates[
            candidates["boundary_ratio_quartile"] == quartile
        ].copy()

        if group.empty:
            continue

        take = min(5, len(group))
        indices = rng.choice(
            group.index.to_numpy(),
            size=take,
            replace=False,
        )
        part = group.loc[indices].copy()
        selected_parts.append(part)
        selected_uids.update(part["parcel_uid"].astype(str))

    selected = (
        pd.concat(selected_parts, ignore_index=True)
        if selected_parts
        else candidates.iloc[0:0].copy()
    )

    remaining_needed = PILOT_PER_UNIT - len(selected)

    if remaining_needed > 0:
        remaining = candidates[
            ~candidates["parcel_uid"].astype(str).isin(selected_uids)
        ].copy()

        if len(remaining) < remaining_needed:
            raise RuntimeError(
                f"Not enough eligible parcels: selected={len(selected)}, "
                f"remaining={len(remaining)}, needed={remaining_needed}"
            )

        indices = rng.choice(
            remaining.index.to_numpy(),
            size=remaining_needed,
            replace=False,
        )
        selected = pd.concat(
            [selected, remaining.loc[indices]],
            ignore_index=True,
        )

    if len(selected) > PILOT_PER_UNIT:
        indices = rng.choice(
            selected.index.to_numpy(),
            size=PILOT_PER_UNIT,
            replace=False,
        )
        selected = selected.loc[indices].copy()

    selected = selected.sample(
        frac=1.0,
        random_state=int(rng.integers(0, 2**31 - 1)),
    ).reset_index(drop=True)

    return selected


def assign_pilot_cases(
    selected: pd.DataFrame,
    *,
    year: str,
    region: str,
) -> pd.DataFrame:
    if len(selected) != PILOT_PER_UNIT:
        raise AssertionError(
            f"{year}_{region}: expected {PILOT_PER_UNIT} rows, "
            f"found {len(selected)}"
        )

    case_types = (
        ["core_level_shift"] * 8
        + ["boundary_only"] * 6
        + ["clean_control"] * 6
    )

    selected = selected.copy()
    selected["pilot_case_type"] = case_types

    selected["injection_seed"] = RANDOM_SEED
    selected["severity_sigma"] = np.where(
        selected["pilot_case_type"].eq("clean_control"),
        0.0,
        2.5,
    )
    selected["duration_valid_times"] = np.where(
        selected["pilot_case_type"].eq("clean_control"),
        0,
        3,
    ).astype(int)
    selected["spatial_coverage"] = np.where(
        selected["pilot_case_type"].eq("clean_control"),
        0.0,
        1.0,
    )
    selected["parcel_time_gt_policy"] = np.where(
        selected["pilot_case_type"].eq("core_level_shift"),
        "event_window_is_positive",
        "all_times_negative",
    )
    selected["case_version"] = "pilot_v1"

    selected["case_uid"] = (
        selected["parcel_uid"].astype(str)
        + "|seed"
        + selected["injection_seed"].astype(str)
        + "|"
        + selected["pilot_case_type"].astype(str)
        + "|pilot_v1"
    )

    return selected


def main() -> None:
    print("=" * 120)
    print("BUILD SEMI-SYNTHETIC PILOT MANIFEST")
    print("=" * 120)
    print(f"Project root        : {PROJECT_ROOT}")
    print(f"Common manifest     : {COMMON_MANIFEST_PATH}")
    print(f"Pilot output        : {PILOT_DIR}")
    print(f"Parcels per unit    : {PILOT_PER_UNIT}")
    print(f"Random seed         : {RANDOM_SEED}")
    print("=" * 120)

    PILOT_DIR.mkdir(parents=True, exist_ok=True)

    target_files = (
        OUT_NPY,
        OUT_CSV,
        AUDIT_NPY,
        AUDIT_CSV,
        AUDIT_JSON,
    )

    existing = [path for path in target_files if path.exists()]
    if existing and not FORCE:
        raise FileExistsError(
            "Pilot manifest outputs already exist. Rename or remove only "
            "the following pilot-manifest files before rerunning:\n"
            + "\n".join(str(path) for path in existing)
        )

    if not COMMON_MANIFEST_PATH.exists():
        raise FileNotFoundError(COMMON_MANIFEST_PATH)

    common = read_table(COMMON_MANIFEST_PATH)

    required_common = {
        "year",
        "region",
        "file",
        "parcel_id",
        "parcel_uid",
    }
    missing_common = sorted(required_common - set(common.columns))
    if missing_common:
        raise KeyError(
            f"Common manifest missing columns: {missing_common}"
        )

    if common["parcel_uid"].duplicated(keep=False).any():
        raise AssertionError(
            "Common manifest contains duplicate parcel_uid rows."
        )

    rng = np.random.default_rng(RANDOM_SEED)

    selected_tables: list[pd.DataFrame] = []
    audit_rows: list[dict[str, object]] = []

    for year, region in UNITS:
        unit = f"{year}_{region}"
        print("\n" + "#" * 120)
        print(f"UNIT: {unit}")
        print("#" * 120)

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

        for required_path in (
            center_path,
            chunk_manifest_path,
            ba_path,
        ):
            if not required_path.exists():
                raise FileNotFoundError(required_path)

        common_unit = common[
            common["year"].astype(str).eq(year)
            & common["region"].astype(str).eq(region)
        ].copy()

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
        missing_center = sorted(center_required - set(center.columns))
        if missing_center:
            raise KeyError(
                f"{unit} Stage-4 center table missing: {missing_center}"
            )

        chunk_required = {
            "source_file",
            "chunk_file",
            "time_count",
            "max_time_count",
        }
        missing_chunk = sorted(
            chunk_required - set(chunk_manifest.columns)
        )
        if missing_chunk:
            raise KeyError(
                f"{unit} chunk manifest missing: {missing_chunk}"
            )

        ref_count_col = choose_reference_count_column(ba)

        ba_small = ba[
            [
                "year",
                "region",
                "file",
                "parcel_id",
                ref_count_col,
            ]
        ].copy()
        ba_small = ba_small.rename(
            columns={ref_count_col: "reference_parcel_count"}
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

        chunk_small = chunk_manifest[
            [
                "source_file",
                "chunk_file",
                "time_count",
                "max_time_count",
            ]
        ].copy()
        chunk_small = chunk_small.rename(
            columns={"source_file": "file"}
        )

        for frame, name, keys in (
            (
                center_small,
                "Stage-4 center",
                ["year", "region", "file", "parcel_id"],
            ),
            (
                ba_small,
                "BA-PRPAD",
                ["year", "region", "file", "parcel_id"],
            ),
            (
                chunk_small,
                "Stage-3 chunk manifest",
                ["file"],
            ),
        ):
            duplicate_rows = int(
                frame.duplicated(keys, keep=False).sum()
            )
            if duplicate_rows:
                raise AssertionError(
                    f"{unit} {name}: duplicate key rows={duplicate_rows}"
                )

        merged = (
            common_unit
            .merge(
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

        merged["source_stage3_path"] = merged["chunk_file"].map(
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

        merged["source_stage4_center_path"] = str(
            center_path.resolve()
        )
        merged["source_ba_result_path"] = str(ba_path.resolve())

        merged["stage3_path_exists"] = merged[
            "source_stage3_path"
        ].map(
            lambda value: Path(value).exists() if value else False
        )

        candidate_mask = (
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

        candidates = merged[candidate_mask].copy()

        if len(candidates) < PILOT_PER_UNIT:
            raise RuntimeError(
                f"{unit}: only {len(candidates)} eligible parcels, "
                f"need {PILOT_PER_UNIT}"
            )

        selected = sample_five_per_boundary_quartile(
            candidates,
            rng=rng,
        )
        selected = assign_pilot_cases(
            selected,
            year=year,
            region=region,
        )

        selected_tables.append(selected)

        case_counts = (
            selected["pilot_case_type"]
            .value_counts()
            .to_dict()
        )
        quartile_counts = (
            selected["boundary_ratio_quartile"]
            .value_counts()
            .to_dict()
        )

        audit_rows.append(
            {
                "year": year,
                "region": region,
                "experiment_id": unit,
                "common_rows": int(len(common_unit)),
                "merged_rows": int(len(merged)),
                "eligible_rows": int(len(candidates)),
                "selected_rows": int(len(selected)),
                "core_level_shift_rows": int(
                    case_counts.get("core_level_shift", 0)
                ),
                "boundary_only_rows": int(
                    case_counts.get("boundary_only", 0)
                ),
                "clean_control_rows": int(
                    case_counts.get("clean_control", 0)
                ),
                "boundary_q1_rows": int(
                    quartile_counts.get("Q1", 0)
                ),
                "boundary_q2_rows": int(
                    quartile_counts.get("Q2", 0)
                ),
                "boundary_q3_rows": int(
                    quartile_counts.get("Q3", 0)
                ),
                "boundary_q4_rows": int(
                    quartile_counts.get("Q4", 0)
                ),
                "minimum_center_count": int(
                    selected["center_count"].min()
                ),
                "minimum_boundary_count": int(
                    selected["boundary_count"].min()
                ),
                "minimum_valid_time_count": int(
                    selected["valid_time_count"].min()
                ),
                "minimum_reference_parcel_count": int(
                    selected["reference_parcel_count"].min()
                ),
                "missing_stage3_paths": int(
                    (~selected["stage3_path_exists"]).sum()
                ),
            }
        )

        print(f"Common rows   : {len(common_unit):,}")
        print(f"Eligible rows : {len(candidates):,}")
        print(f"Selected rows : {len(selected):,}")
        print(f"Case counts   : {case_counts}")
        print(f"Boundary bins : {quartile_counts}")

    pilot = pd.concat(
        selected_tables,
        ignore_index=True,
    )
    audit = pd.DataFrame(audit_rows)

    if len(pilot) != len(UNITS) * PILOT_PER_UNIT:
        raise AssertionError(
            f"Pilot row count mismatch: {len(pilot)}"
        )

    if pilot["parcel_uid"].duplicated(keep=False).any():
        raise AssertionError(
            "Pilot contains duplicate parcel_uid rows."
        )

    if pilot["case_uid"].duplicated(keep=False).any():
        raise AssertionError(
            "Pilot contains duplicate case_uid rows."
        )

    if not pilot["stage3_path_exists"].all():
        raise AssertionError(
            "Pilot contains missing Stage-3 chunk paths."
        )

    expected_case_counts = {
        "core_level_shift": 8 * len(UNITS),
        "boundary_only": 6 * len(UNITS),
        "clean_control": 6 * len(UNITS),
    }
    actual_case_counts = (
        pilot["pilot_case_type"]
        .value_counts()
        .to_dict()
    )
    if actual_case_counts != expected_case_counts:
        raise AssertionError(
            f"Case-count mismatch: {actual_case_counts}"
        )

    sort_columns = [
        "year",
        "region",
        "pilot_case_type",
        "file",
        "parcel_id",
    ]
    pilot = pilot.sort_values(
        sort_columns
    ).reset_index(drop=True)
    audit = audit.sort_values(
        ["year", "region"]
    ).reset_index(drop=True)

    save_dataframe_npy(pilot, OUT_NPY)
    pilot.to_csv(
        OUT_CSV,
        index=False,
        encoding="utf-8-sig",
    )

    save_dataframe_npy(audit, AUDIT_NPY)
    audit.to_csv(
        AUDIT_CSV,
        index=False,
        encoding="utf-8-sig",
    )

    audit_payload = {
        "status": "passed",
        "created_at": datetime.now().isoformat(
            timespec="seconds"
        ),
        "project_root": str(PROJECT_ROOT),
        "common_manifest": str(COMMON_MANIFEST_PATH),
        "random_seed": RANDOM_SEED,
        "pilot_per_unit": PILOT_PER_UNIT,
        "total_pilot_rows": int(len(pilot)),
        "duplicate_parcel_uid_rows": int(
            pilot["parcel_uid"].duplicated(
                keep=False
            ).sum()
        ),
        "duplicate_case_uid_rows": int(
            pilot["case_uid"].duplicated(
                keep=False
            ).sum()
        ),
        "missing_stage3_paths": int(
            (~pilot["stage3_path_exists"]).sum()
        ),
        "case_counts": actual_case_counts,
        "minimum_center_pixels": MIN_CENTER_PIXELS,
        "minimum_boundary_pixels": MIN_BOUNDARY_PIXELS,
        "minimum_valid_times": MIN_VALID_TIMES,
        "minimum_reference_parcels": MIN_REFERENCE_PARCELS,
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
    print("PILOT MANIFEST BUILD PASSED")
    print("=" * 120)
    print(f"Rows          : {len(pilot):,}")
    print(f"Parcel UID dup: 0")
    print(f"Case UID dup  : 0")
    print(f"Missing paths : 0")
    print(f"Case counts   : {actual_case_counts}")
    print(f"Saved NPY     : {OUT_NPY}")
    print(f"Saved CSV     : {OUT_CSV}")
    print(f"Audit JSON    : {AUDIT_JSON}")


if __name__ == "__main__":
    main()
