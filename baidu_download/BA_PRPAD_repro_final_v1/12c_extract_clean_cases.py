# -*- coding: utf-8 -*-
"""Extract clean pixel-level cases for the 120-parcel semi-synthetic pilot.

Read-only for all formal outputs. It reads the Stage-3 chunks referenced by
pilot_parcel_manifest.npy and writes independent compressed NPZ copies under:

    output_npy_v1/12_semisynthetic_pilot_v1/clean_cases/

Run from the project root:
    python .\12c_extract_clean_cases.py

The script also works when stored under .\semisynthetic\.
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


FORCE = False
NDVI_TOLERANCE = 1e-6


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
CLEAN_DIR = PILOT_DIR / "clean_cases"

INDEX_NPY = PILOT_DIR / "clean_case_index.npy"
INDEX_CSV = PILOT_DIR / "clean_case_index.csv"
AUDIT_NPY = PILOT_DIR / "clean_case_extraction_audit.npy"
AUDIT_CSV = PILOT_DIR / "clean_case_extraction_audit.csv"
AUDIT_JSON = PILOT_DIR / "clean_case_extraction_audit.json"


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            block = handle.read(chunk_size)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


def numeric_time_columns(frame: pd.DataFrame) -> list[str]:
    columns = [
        str(column)
        for column in frame.columns
        if str(column).startswith("t")
        and str(column)[1:].isdigit()
    ]
    return sorted(columns, key=lambda value: int(value[1:]))


def safe_case_filename(parcel_uid: str) -> str:
    token = hashlib.sha256(parcel_uid.encode("utf-8")).hexdigest()[:20]
    return f"clean_{token}.npz"


def save_clean_npz(
    *,
    output_path: Path,
    row: pd.Series,
    ndvi: np.ndarray,
    valid_mask: np.ndarray,
    x: np.ndarray,
    y: np.ndarray,
    center_mask: np.ndarray,
    boundary_mask: np.ndarray,
    time_columns: list[str],
) -> None:
    np.savez_compressed(
        output_path,
        ndvi_clean=ndvi.astype(np.float32, copy=False),
        valid_mask=valid_mask.astype(np.bool_, copy=False),
        x=x,
        y=y,
        center_mask=center_mask.astype(np.bool_, copy=False),
        boundary_mask=boundary_mask.astype(np.bool_, copy=False),
        time_columns=np.asarray(time_columns, dtype="U16"),
        year=np.asarray(str(row["year"]), dtype="U8"),
        region=np.asarray(str(row["region"]), dtype="U8"),
        source_file=np.asarray(str(row["file"]), dtype="U128"),
        parcel_id=np.asarray(int(row["parcel_id"]), dtype=np.int64),
        crop_label=np.asarray(int(row["crop_label"]), dtype=np.int64),
        parcel_uid=np.asarray(str(row["parcel_uid"]), dtype="U256"),
        case_uid=np.asarray(str(row["case_uid"]), dtype="U384"),
        pilot_case_type=np.asarray(str(row["pilot_case_type"]), dtype="U64"),
        time_count=np.asarray(len(time_columns), dtype=np.int32),
    )


def validate_required_columns(
    frame: pd.DataFrame,
    required: set[str],
    label: str,
) -> None:
    missing = sorted(required - set(frame.columns))
    if missing:
        raise KeyError(f"{label} missing columns: {missing}")


def main() -> None:
    print("=" * 120)
    print("EXTRACT CLEAN SEMI-SYNTHETIC PILOT CASES")
    print("=" * 120)
    print(f"Project root   : {PROJECT_ROOT}")
    print(f"Pilot manifest : {PILOT_MANIFEST_PATH}")
    print(f"Clean directory: {CLEAN_DIR}")
    print(f"Force          : {FORCE}")
    print("=" * 120)

    if not PILOT_MANIFEST_PATH.exists():
        raise FileNotFoundError(PILOT_MANIFEST_PATH)

    pilot = read_table(PILOT_MANIFEST_PATH)

    required_pilot = {
        "year",
        "region",
        "file",
        "parcel_id",
        "parcel_uid",
        "case_uid",
        "crop_label",
        "pixel_count",
        "center_count",
        "boundary_count",
        "valid_time_count",
        "time_count",
        "source_stage3_path",
        "pilot_case_type",
    }
    validate_required_columns(
        pilot,
        required_pilot,
        "pilot_parcel_manifest",
    )

    if len(pilot) != 120:
        raise AssertionError(
            f"Expected 120 pilot rows, found {len(pilot)}"
        )

    for key in ("parcel_uid", "case_uid"):
        duplicates = int(pilot[key].duplicated(keep=False).sum())
        if duplicates:
            raise AssertionError(
                f"Pilot manifest duplicate {key} rows: {duplicates}"
            )

    existing_outputs = [
        path
        for path in (
            INDEX_NPY,
            INDEX_CSV,
            AUDIT_NPY,
            AUDIT_CSV,
            AUDIT_JSON,
        )
        if path.exists()
    ]
    existing_cases = (
        list(CLEAN_DIR.glob("*.npz"))
        if CLEAN_DIR.exists()
        else []
    )

    if (existing_outputs or existing_cases) and not FORCE:
        details = [str(path) for path in existing_outputs]
        details.extend(str(path) for path in existing_cases[:10])
        raise FileExistsError(
            "Clean-case outputs already exist. Rename or remove only the "
            "pilot clean-case outputs before rerunning:\n"
            + "\n".join(details)
        )

    CLEAN_DIR.mkdir(parents=True, exist_ok=True)

    index_rows: list[dict[str, Any]] = []

    grouped = pilot.groupby(
        "source_stage3_path",
        sort=True,
        dropna=False,
    )

    total_groups = grouped.ngroups

    for group_number, (source_path_text, group) in enumerate(
        grouped,
        start=1,
    ):
        source_path = Path(str(source_path_text))

        print(
            f"[chunk {group_number:03d}/{total_groups:03d}] "
            f"{source_path.name} — parcels={len(group)}"
        )

        if not source_path.exists():
            raise FileNotFoundError(source_path)

        chunk = read_table(source_path)

        required_chunk = {
            "year",
            "region",
            "file",
            "parcel_id",
            "crop_label",
            "x",
            "y",
            "pixel_type",
        }
        validate_required_columns(
            chunk,
            required_chunk,
            f"Stage-3 chunk {source_path.name}",
        )

        available_time_columns = numeric_time_columns(chunk)
        if not available_time_columns:
            raise KeyError(
                f"No t1...tN columns in {source_path}"
            )

        for _, row in group.iterrows():
            year = str(row["year"])
            region = str(row["region"])
            file_name = str(row["file"])
            parcel_id = int(row["parcel_id"])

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
                    f"Parcel not found in Stage-3 chunk: "
                    f"{row['parcel_uid']}"
                )

            duplicate_xy = int(
                parcel.duplicated(
                    ["x", "y"],
                    keep=False,
                ).sum()
            )
            if duplicate_xy:
                raise AssertionError(
                    f"{row['parcel_uid']}: duplicate x/y rows="
                    f"{duplicate_xy}"
                )

            actual_pixel_count = len(parcel)
            expected_pixel_count = int(row["pixel_count"])
            if actual_pixel_count != expected_pixel_count:
                raise AssertionError(
                    f"{row['parcel_uid']}: pixel_count mismatch; "
                    f"Stage-3={actual_pixel_count}, "
                    f"manifest={expected_pixel_count}"
                )

            crop_values = pd.to_numeric(
                parcel["crop_label"],
                errors="coerce",
            ).dropna().astype(int).unique()

            if len(crop_values) != 1:
                raise AssertionError(
                    f"{row['parcel_uid']}: crop labels="
                    f"{crop_values.tolist()}"
                )

            expected_crop = int(row["crop_label"])
            if int(crop_values[0]) != expected_crop:
                raise AssertionError(
                    f"{row['parcel_uid']}: crop mismatch; "
                    f"Stage-3={int(crop_values[0])}, "
                    f"manifest={expected_crop}"
                )

            pixel_type = (
                parcel["pixel_type"]
                .astype(str)
                .str.strip()
                .str.lower()
            )

            unknown_types = sorted(
                set(pixel_type.unique()) - {"center", "boundary"}
            )
            if unknown_types:
                raise AssertionError(
                    f"{row['parcel_uid']}: unknown pixel_type="
                    f"{unknown_types}"
                )

            center_mask = pixel_type.eq("center").to_numpy()
            boundary_mask = pixel_type.eq("boundary").to_numpy()

            actual_center_count = int(center_mask.sum())
            actual_boundary_count = int(boundary_mask.sum())

            if actual_center_count != int(row["center_count"]):
                raise AssertionError(
                    f"{row['parcel_uid']}: center_count mismatch; "
                    f"Stage-3={actual_center_count}, "
                    f"manifest={int(row['center_count'])}"
                )

            if actual_boundary_count != int(row["boundary_count"]):
                raise AssertionError(
                    f"{row['parcel_uid']}: boundary_count mismatch; "
                    f"Stage-3={actual_boundary_count}, "
                    f"manifest={int(row['boundary_count'])}"
                )

            if actual_center_count + actual_boundary_count != actual_pixel_count:
                raise AssertionError(
                    f"{row['parcel_uid']}: center + boundary != pixels"
                )

            time_count = int(row["time_count"])
            if time_count < 1:
                raise AssertionError(
                    f"{row['parcel_uid']}: invalid time_count={time_count}"
                )

            if time_count > len(available_time_columns):
                raise AssertionError(
                    f"{row['parcel_uid']}: time_count={time_count} "
                    f"but chunk has only "
                    f"{len(available_time_columns)} time columns"
                )

            selected_time_columns = available_time_columns[:time_count]

            ndvi = parcel[selected_time_columns].to_numpy(
                dtype=np.float32,
                copy=True,
            )
            valid_mask = np.isfinite(ndvi)

            finite_values = ndvi[valid_mask]
            if finite_values.size == 0:
                raise AssertionError(
                    f"{row['parcel_uid']}: no finite NDVI values"
                )

            ndvi_min = float(finite_values.min())
            ndvi_max = float(finite_values.max())

            if ndvi_min < -1.0 - NDVI_TOLERANCE:
                raise AssertionError(
                    f"{row['parcel_uid']}: NDVI min={ndvi_min}"
                )

            if ndvi_max > 1.0 + NDVI_TOLERANCE:
                raise AssertionError(
                    f"{row['parcel_uid']}: NDVI max={ndvi_max}"
                )

            center_valid_time_count = int(
                valid_mask[center_mask, :].any(axis=0).sum()
            )

            expected_valid_time_count = int(
                row["valid_time_count"]
            )
            if center_valid_time_count != expected_valid_time_count:
                raise AssertionError(
                    f"{row['parcel_uid']}: valid_time_count mismatch; "
                    f"Stage-3 center={center_valid_time_count}, "
                    f"manifest={expected_valid_time_count}"
                )

            output_name = safe_case_filename(
                str(row["parcel_uid"])
            )
            output_path = CLEAN_DIR / output_name

            if output_path.exists() and not FORCE:
                raise FileExistsError(output_path)

            save_clean_npz(
                output_path=output_path,
                row=row,
                ndvi=ndvi,
                valid_mask=valid_mask,
                x=parcel["x"].to_numpy(copy=True),
                y=parcel["y"].to_numpy(copy=True),
                center_mask=center_mask,
                boundary_mask=boundary_mask,
                time_columns=selected_time_columns,
            )

            clean_sha256 = sha256_file(output_path)
            source_stat = source_path.stat()

            index_rows.append(
                {
                    "year": year,
                    "region": region,
                    "experiment_id": f"{year}_{region}",
                    "file": file_name,
                    "parcel_id": parcel_id,
                    "crop_label": expected_crop,
                    "parcel_uid": str(row["parcel_uid"]),
                    "case_uid": str(row["case_uid"]),
                    "pilot_case_type": str(
                        row["pilot_case_type"]
                    ),
                    "clean_case_file": output_name,
                    "clean_case_relpath": str(
                        output_path.relative_to(PROJECT_ROOT)
                    ),
                    "clean_case_path": str(
                        output_path.resolve()
                    ),
                    "clean_case_sha256": clean_sha256,
                    "source_stage3_path": str(
                        source_path.resolve()
                    ),
                    "source_stage3_size_bytes": int(
                        source_stat.st_size
                    ),
                    "source_stage3_mtime_ns": int(
                        source_stat.st_mtime_ns
                    ),
                    "pixel_count": actual_pixel_count,
                    "center_count": actual_center_count,
                    "boundary_count": actual_boundary_count,
                    "time_count": time_count,
                    "center_valid_time_count": (
                        center_valid_time_count
                    ),
                    "finite_observation_count": int(
                        valid_mask.sum()
                    ),
                    "center_finite_observation_count": int(
                        valid_mask[center_mask, :].sum()
                    ),
                    "boundary_finite_observation_count": int(
                        valid_mask[boundary_mask, :].sum()
                    ),
                    "ndvi_min": ndvi_min,
                    "ndvi_max": ndvi_max,
                    "x_min": int(parcel["x"].min()),
                    "x_max": int(parcel["x"].max()),
                    "y_min": int(parcel["y"].min()),
                    "y_max": int(parcel["y"].max()),
                }
            )

    index = pd.DataFrame(index_rows)

    if len(index) != len(pilot):
        raise AssertionError(
            f"Extracted {len(index)} cases, expected {len(pilot)}"
        )

    for key in ("parcel_uid", "case_uid", "clean_case_file"):
        duplicates = int(index[key].duplicated(keep=False).sum())
        if duplicates:
            raise AssertionError(
                f"Clean index duplicate {key} rows: {duplicates}"
            )

    missing_files = int(
        (~index["clean_case_path"].map(
            lambda value: Path(value).exists()
        )).sum()
    )
    if missing_files:
        raise AssertionError(
            f"Missing clean NPZ files: {missing_files}"
        )

    index = index.sort_values(
        ["year", "region", "pilot_case_type", "file", "parcel_id"]
    ).reset_index(drop=True)

    unit_audit = (
        index.groupby(
            ["year", "region", "experiment_id"],
            as_index=False,
        )
        .agg(
            extracted_rows=("case_uid", "size"),
            unique_parcels=("parcel_uid", "nunique"),
            total_pixels=("pixel_count", "sum"),
            total_center_pixels=("center_count", "sum"),
            total_boundary_pixels=("boundary_count", "sum"),
            minimum_pixel_count=("pixel_count", "min"),
            maximum_pixel_count=("pixel_count", "max"),
            minimum_center_count=("center_count", "min"),
            minimum_boundary_count=("boundary_count", "min"),
            minimum_time_count=("time_count", "min"),
            maximum_time_count=("time_count", "max"),
            minimum_center_valid_time_count=(
                "center_valid_time_count",
                "min",
            ),
            minimum_ndvi=("ndvi_min", "min"),
            maximum_ndvi=("ndvi_max", "max"),
            finite_observation_count=(
                "finite_observation_count",
                "sum",
            ),
        )
    )

    case_counts = (
        index.groupby(
            ["year", "region", "pilot_case_type"]
        )
        .size()
        .unstack(fill_value=0)
        .reset_index()
    )

    audit = unit_audit.merge(
        case_counts,
        on=["year", "region"],
        how="left",
        validate="one_to_one",
    )

    save_dataframe_npy(index, INDEX_NPY)
    index.to_csv(
        INDEX_CSV,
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
        "clean_directory": str(CLEAN_DIR),
        "expected_cases": int(len(pilot)),
        "extracted_cases": int(len(index)),
        "unique_parcel_uids": int(
            index["parcel_uid"].nunique()
        ),
        "unique_case_uids": int(
            index["case_uid"].nunique()
        ),
        "missing_clean_files": missing_files,
        "total_pixels": int(index["pixel_count"].sum()),
        "total_center_pixels": int(
            index["center_count"].sum()
        ),
        "total_boundary_pixels": int(
            index["boundary_count"].sum()
        ),
        "minimum_ndvi": float(index["ndvi_min"].min()),
        "maximum_ndvi": float(index["ndvi_max"].max()),
        "case_counts": {
            str(key): int(value)
            for key, value in (
                index["pilot_case_type"]
                .value_counts()
                .to_dict()
                .items()
            )
        },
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
    print("CLEAN CASE EXTRACTION PASSED")
    print("=" * 120)
    print(f"Extracted cases : {len(index):,}")
    print(f"Unique parcels  : {index['parcel_uid'].nunique():,}")
    print(f"Missing files   : {missing_files}")
    print(f"Total pixels    : {index['pixel_count'].sum():,}")
    print(
        f"NDVI range      : "
        f"[{index['ndvi_min'].min():.6f}, "
        f"{index['ndvi_max'].max():.6f}]"
    )
    print(f"Index NPY       : {INDEX_NPY}")
    print(f"Index CSV       : {INDEX_CSV}")
    print(f"Audit JSON      : {AUDIT_JSON}")


if __name__ == "__main__":
    main()
