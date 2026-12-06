# -*- coding: utf-8 -*-
"""Build clean leave-one-out crop-core references for 120 pilot parcels.

Read-only for formal outputs. It reads Stage-4 center-median curves and writes
independent NPZ caches under:
    output_npy_v1/12_semisynthetic_pilot_v1/clean_reference_cache/

Run from the project root:
    python .\12d_build_clean_reference_cache.py
"""
from __future__ import annotations

import hashlib
import json
import warnings
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from npy_table_io import read_table, save_dataframe_npy

FORCE = False
MAD_SCALE = 1.4826
CURVE_ATOL = 1e-6
CURVE_RTOL = 1e-5
MIN_REFERENCE_PARCELS = 10


def resolve_project_root() -> Path:
    here = Path(__file__).resolve()
    for candidate in (here.parent, here.parents[1]):
        if ((candidate / "output_npy_v1").exists()
                and (candidate / "npy_table_io.py").exists()):
            return candidate
    raise FileNotFoundError("Could not locate the project root.")


PROJECT_ROOT = resolve_project_root()
OUTPUT_ROOT = PROJECT_ROOT / "output_npy_v1"
PILOT_DIR = OUTPUT_ROOT / "12_semisynthetic_pilot_v1"
PILOT_MANIFEST_PATH = PILOT_DIR / "pilot_parcel_manifest.npy"
CLEAN_INDEX_PATH = PILOT_DIR / "clean_case_index.npy"
REFERENCE_DIR = PILOT_DIR / "clean_reference_cache"
INDEX_NPY = PILOT_DIR / "clean_reference_index.npy"
INDEX_CSV = PILOT_DIR / "clean_reference_index.csv"
AUDIT_NPY = PILOT_DIR / "clean_reference_audit.npy"
AUDIT_CSV = PILOT_DIR / "clean_reference_audit.csv"
AUDIT_JSON = PILOT_DIR / "clean_reference_audit.json"


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            block = handle.read(chunk_size)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


def time_columns(frame: pd.DataFrame) -> list[str]:
    cols = [str(c) for c in frame.columns
            if str(c).startswith("t") and str(c)[1:].isdigit()]
    return sorted(cols, key=lambda x: int(x[1:]))


def require_columns(frame: pd.DataFrame, required: set[str], label: str) -> None:
    missing = sorted(required - set(frame.columns))
    if missing:
        raise KeyError(f"{label} missing columns: {missing}")


def safe_name(parcel_uid: str) -> str:
    token = hashlib.sha256(parcel_uid.encode("utf-8")).hexdigest()[:20]
    return f"reference_{token}.npz"


def nanmedian(values: np.ndarray) -> np.ndarray:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanmedian(values, axis=0)


def load_clean_center_curve(clean_path: Path):
    with np.load(clean_path, allow_pickle=False) as data:
        ndvi = data["ndvi_clean"].astype(np.float64, copy=False)
        center_mask = data["center_mask"].astype(bool, copy=False)
        clean_times = data["time_columns"].astype(str)
    if ndvi.ndim != 2 or center_mask.shape != (ndvi.shape[0],):
        raise AssertionError(f"Invalid clean NPZ shapes: {clean_path}")
    center_values = ndvi[center_mask, :]
    return (
        nanmedian(center_values),
        np.isfinite(center_values).sum(axis=0).astype(np.int32),
        list(clean_times),
    )


def save_reference_npz(output_path: Path, row: pd.Series,
                       selected_times: list[str],
                       clean_curve: np.ndarray,
                       stage4_curve: np.ndarray,
                       target_valid_count: np.ndarray,
                       ref_median: np.ndarray,
                       ref_mad: np.ndarray,
                       ref_sigma: np.ndarray,
                       ref_valid_count: np.ndarray,
                       ref_total: int,
                       expected_ref_total: int) -> None:
    np.savez_compressed(
        output_path,
        time_columns=np.asarray(selected_times, dtype="U16"),
        target_clean_center_curve=clean_curve.astype(np.float32),
        target_stage4_center_curve=stage4_curve.astype(np.float32),
        target_center_valid_count=target_valid_count.astype(np.int32),
        reference_median=ref_median.astype(np.float32),
        reference_mad=ref_mad.astype(np.float32),
        reference_sigma_raw=ref_sigma.astype(np.float32),
        reference_valid_count=ref_valid_count.astype(np.int32),
        reference_total_count=np.asarray(ref_total, dtype=np.int32),
        expected_reference_total_count=np.asarray(expected_ref_total, dtype=np.int32),
        mad_scale=np.asarray(MAD_SCALE, dtype=np.float64),
        year=np.asarray(str(row["year"]), dtype="U8"),
        region=np.asarray(str(row["region"]), dtype="U8"),
        source_file=np.asarray(str(row["file"]), dtype="U128"),
        parcel_id=np.asarray(int(row["parcel_id"]), dtype=np.int64),
        crop_label=np.asarray(int(row["crop_label"]), dtype=np.int64),
        parcel_uid=np.asarray(str(row["parcel_uid"]), dtype="U256"),
        case_uid=np.asarray(str(row["case_uid"]), dtype="U384"),
        reference_mode=np.asarray("leave_one_out_crop_core", dtype="U64"),
    )


def main() -> None:
    print("=" * 120)
    print("BUILD CLEAN LEAVE-ONE-OUT REFERENCE CACHE")
    print("=" * 120)
    print(f"Project root     : {PROJECT_ROOT}")
    print(f"Pilot manifest   : {PILOT_MANIFEST_PATH}")
    print(f"Clean-case index : {CLEAN_INDEX_PATH}")
    print(f"Reference output : {REFERENCE_DIR}")
    print(f"MAD scale        : {MAD_SCALE}")
    print(f"Force            : {FORCE}")
    print("=" * 120)

    for path in (PILOT_MANIFEST_PATH, CLEAN_INDEX_PATH):
        if not path.exists():
            raise FileNotFoundError(path)

    pilot = read_table(PILOT_MANIFEST_PATH)
    clean_index = read_table(CLEAN_INDEX_PATH)
    require_columns(pilot, {
        "year", "region", "file", "parcel_id", "crop_label",
        "parcel_uid", "case_uid", "reference_parcel_count", "time_count"
    }, "pilot_parcel_manifest")
    require_columns(clean_index, {
        "parcel_uid", "case_uid", "clean_case_path",
        "clean_case_sha256", "time_count"
    }, "clean_case_index")

    targets = pilot.merge(
        clean_index[["parcel_uid", "case_uid", "clean_case_path",
                     "clean_case_sha256", "time_count"]]
        .rename(columns={"time_count": "clean_time_count"}),
        on=["parcel_uid", "case_uid"], how="left", validate="one_to_one")

    if len(targets) != 120 or targets["clean_case_path"].isna().any():
        raise AssertionError("Pilot/clean index merge is incomplete.")
    if not (targets["time_count"].astype(int)
            == targets["clean_time_count"].astype(int)).all():
        raise AssertionError("Pilot and clean-case time_count disagree.")

    existing = [p for p in (INDEX_NPY, INDEX_CSV, AUDIT_NPY,
                             AUDIT_CSV, AUDIT_JSON) if p.exists()]
    existing_refs = list(REFERENCE_DIR.glob("reference_*.npz")) if REFERENCE_DIR.exists() else []
    if (existing or existing_refs) and not FORCE:
        raise FileExistsError(
            "Reference outputs already exist. Remove only the pilot "
            "reference-cache outputs before rerunning."
        )
    REFERENCE_DIR.mkdir(parents=True, exist_ok=True)

    rows = []
    stage4_hashes = {}

    for (year, region), unit_targets in targets.groupby(["year", "region"], sort=True):
        year, region = str(year), str(region)
        unit = f"{year}_{region}"
        print("\n" + "#" * 120)
        print(f"UNIT: {unit}")
        print("#" * 120)

        center_path = (OUTPUT_ROOT / unit / "04_parcel_timeseries"
                       / "parcel_center_timeseries_median.npy")
        if not center_path.exists():
            raise FileNotFoundError(center_path)
        center = read_table(center_path)
        require_columns(center, {"year", "region", "file", "parcel_id", "crop_label"},
                        f"{unit} Stage-4 center table")

        if "boundary_mode" in center.columns:
            modes = set(center["boundary_mode"].astype(str).str.lower().unique())
            if modes != {"original"}:
                raise AssertionError(f"{unit}: boundary modes={sorted(modes)}")
        if "timeseries_type" in center.columns:
            values = set(center["timeseries_type"].astype(str).str.lower().unique())
            if values != {"center"}:
                raise AssertionError(f"{unit}: timeseries types={sorted(values)}")
        if "aggregation" in center.columns:
            values = set(center["aggregation"].astype(str).str.lower().unique())
            if values != {"median"}:
                raise AssertionError(f"{unit}: aggregations={sorted(values)}")

        stage4_times = time_columns(center)
        if not stage4_times:
            raise KeyError(f"{unit}: no t1...tN columns")
        dup = int(center.duplicated(["year", "region", "file", "parcel_id"], keep=False).sum())
        if dup:
            raise AssertionError(f"{unit}: duplicate Stage-4 keys={dup}")

        stage4_hash = sha256_file(center_path)
        stage4_hashes[unit] = stage4_hash
        print(f"Stage-4 rows   : {len(center):,}")
        print(f"Stage-4 times  : {len(stage4_times)}")
        print(f"Pilot targets  : {len(unit_targets)}")
        print(f"Stage-4 SHA256 : {stage4_hash}")

        for number, (_, row) in enumerate(unit_targets.iterrows(), start=1):
            file_name = str(row["file"])
            parcel_id = int(row["parcel_id"])
            crop_label = int(row["crop_label"])
            parcel_uid = str(row["parcel_uid"])

            target_mask = (
                center["year"].astype(str).eq(year)
                & center["region"].astype(str).eq(region)
                & center["file"].astype(str).eq(file_name)
                & pd.to_numeric(center["parcel_id"], errors="coerce").eq(parcel_id)
            )
            target_rows = center[target_mask]
            if len(target_rows) != 1:
                raise AssertionError(f"{parcel_uid}: Stage-4 target rows={len(target_rows)}")
            target_stage4 = target_rows.iloc[0]
            if int(target_stage4["crop_label"]) != crop_label:
                raise AssertionError(f"{parcel_uid}: crop mismatch")

            clean_path = Path(str(row["clean_case_path"]))
            if not clean_path.exists():
                raise FileNotFoundError(clean_path)
            clean_hash = sha256_file(clean_path)
            if clean_hash != str(row["clean_case_sha256"]):
                raise AssertionError(f"{parcel_uid}: clean NPZ hash changed")

            clean_curve, target_valid_count, clean_times = load_clean_center_curve(clean_path)
            n_times = int(row["time_count"])
            selected_times = stage4_times[:n_times]
            if clean_times != selected_times:
                raise AssertionError(f"{parcel_uid}: clean/Stage-4 time columns differ")
            stage4_curve = target_stage4[selected_times].to_numpy(dtype=np.float64, copy=True)

            finite_mismatch = np.isfinite(clean_curve) != np.isfinite(stage4_curve)
            if finite_mismatch.any():
                raise AssertionError(f"{parcel_uid}: finite masks differ")
            finite = np.isfinite(clean_curve) & np.isfinite(stage4_curve)
            if not finite.any():
                raise AssertionError(f"{parcel_uid}: no finite center times")
            diffs = np.abs(clean_curve[finite] - stage4_curve[finite])
            max_diff = float(diffs.max())
            mean_diff = float(diffs.mean())
            if not np.allclose(clean_curve, stage4_curve, rtol=CURVE_RTOL,
                               atol=CURVE_ATOL, equal_nan=True):
                raise AssertionError(
                    f"{parcel_uid}: Stage-3/Stage-4 curve mismatch; max={max_diff}"
                )

            crop_group = center[
                center["year"].astype(str).eq(year)
                & center["region"].astype(str).eq(region)
                & pd.to_numeric(center["crop_label"], errors="coerce").eq(crop_label)
            ]
            ref_group = crop_group[
                ~(crop_group["file"].astype(str).eq(file_name)
                  & pd.to_numeric(crop_group["parcel_id"], errors="coerce").eq(parcel_id))
            ]
            ref_total = int(len(ref_group))
            expected_total = int(row["reference_parcel_count"])
            if ref_total != expected_total:
                raise AssertionError(
                    f"{parcel_uid}: reference count recomputed={ref_total}, formal={expected_total}"
                )
            if ref_total < MIN_REFERENCE_PARCELS:
                raise AssertionError(f"{parcel_uid}: too few references={ref_total}")

            ref_values = ref_group[selected_times].to_numpy(dtype=np.float64, copy=True)
            ref_valid_count = np.isfinite(ref_values).sum(axis=0).astype(np.int32)
            ref_median = nanmedian(ref_values)
            ref_mad = nanmedian(np.abs(ref_values - ref_median[None, :]))
            ref_sigma = MAD_SCALE * ref_mad
            if not (np.isfinite(ref_median).all()
                    and np.isfinite(ref_mad).all()
                    and np.isfinite(ref_sigma).all()):
                raise AssertionError(f"{parcel_uid}: invalid reference statistics")
            if (ref_valid_count < MIN_REFERENCE_PARCELS).any():
                raise AssertionError(f"{parcel_uid}: insufficient valid references at some times")

            output_name = safe_name(parcel_uid)
            output_path = REFERENCE_DIR / output_name
            save_reference_npz(
                output_path, row, selected_times, clean_curve, stage4_curve,
                target_valid_count, ref_median, ref_mad, ref_sigma,
                ref_valid_count, ref_total, expected_total
            )
            ref_hash = sha256_file(output_path)
            positive_sigma = ref_sigma[ref_sigma > 0]
            zero_sigma = int((ref_sigma == 0).sum())

            rows.append({
                "year": year,
                "region": region,
                "experiment_id": unit,
                "file": file_name,
                "parcel_id": parcel_id,
                "crop_label": crop_label,
                "parcel_uid": parcel_uid,
                "case_uid": str(row["case_uid"]),
                "pilot_case_type": str(row["pilot_case_type"]),
                "time_count": n_times,
                "clean_case_path": str(clean_path.resolve()),
                "clean_case_sha256": clean_hash,
                "reference_file": output_name,
                "reference_relpath": str(output_path.relative_to(PROJECT_ROOT)),
                "reference_path": str(output_path.resolve()),
                "reference_sha256": ref_hash,
                "source_stage4_center_path": str(center_path.resolve()),
                "source_stage4_center_sha256": stage4_hash,
                "reference_mode": "leave_one_out_crop_core",
                "reference_total_count": ref_total,
                "expected_reference_total_count": expected_total,
                "reference_count_match": True,
                "minimum_reference_valid_count": int(ref_valid_count.min()),
                "maximum_reference_valid_count": int(ref_valid_count.max()),
                "zero_sigma_time_count": zero_sigma,
                "minimum_positive_sigma": float(positive_sigma.min()) if positive_sigma.size else np.nan,
                "median_sigma": float(np.median(ref_sigma)),
                "maximum_sigma": float(ref_sigma.max()),
                "target_curve_max_abs_diff": max_diff,
                "target_curve_mean_abs_diff": mean_diff,
                "target_curve_match": True,
            })
            print(
                f"  [{number:02d}/{len(unit_targets):02d}] crop={crop_label}, "
                f"refs={ref_total}, min_valid={ref_valid_count.min()}, "
                f"zero_sigma={zero_sigma}, curve_diff={max_diff:.3g}"
            )

    index = pd.DataFrame(rows)
    if len(index) != len(targets):
        raise AssertionError(f"Built {len(index)} references, expected {len(targets)}")
    for key in ("parcel_uid", "case_uid", "reference_file"):
        if index[key].duplicated(keep=False).any():
            raise AssertionError(f"Duplicate {key} in reference index")
    missing_files = int((~index["reference_path"].map(lambda p: Path(p).exists())).sum())
    if missing_files:
        raise AssertionError(f"Missing reference files={missing_files}")

    index = index.sort_values(
        ["year", "region", "pilot_case_type", "file", "parcel_id"]
    ).reset_index(drop=True)
    audit = index.groupby(["year", "region", "experiment_id"], as_index=False).agg(
        reference_rows=("case_uid", "size"),
        unique_parcels=("parcel_uid", "nunique"),
        minimum_reference_total_count=("reference_total_count", "min"),
        maximum_reference_total_count=("reference_total_count", "max"),
        minimum_reference_valid_count=("minimum_reference_valid_count", "min"),
        maximum_zero_sigma_time_count=("zero_sigma_time_count", "max"),
        total_zero_sigma_times=("zero_sigma_time_count", "sum"),
        maximum_target_curve_abs_diff=("target_curve_max_abs_diff", "max"),
        mean_target_curve_abs_diff=("target_curve_mean_abs_diff", "mean"),
    )

    save_dataframe_npy(index, INDEX_NPY)
    index.to_csv(INDEX_CSV, index=False, encoding="utf-8-sig")
    save_dataframe_npy(audit, AUDIT_NPY)
    audit.to_csv(AUDIT_CSV, index=False, encoding="utf-8-sig")

    payload = {
        "status": "passed",
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "project_root": str(PROJECT_ROOT),
        "reference_mode": "leave_one_out_crop_core",
        "mad_scale": MAD_SCALE,
        "expected_cases": int(len(targets)),
        "built_references": int(len(index)),
        "unique_parcel_uids": int(index["parcel_uid"].nunique()),
        "unique_case_uids": int(index["case_uid"].nunique()),
        "missing_reference_files": missing_files,
        "reference_count_mismatch_rows": 0,
        "target_curve_mismatch_rows": 0,
        "minimum_reference_total_count": int(index["reference_total_count"].min()),
        "minimum_reference_valid_count": int(index["minimum_reference_valid_count"].min()),
        "total_zero_sigma_times": int(index["zero_sigma_time_count"].sum()),
        "maximum_target_curve_abs_diff": float(index["target_curve_max_abs_diff"].max()),
        "source_stage4_hashes": stage4_hashes,
    }
    AUDIT_JSON.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n" + "=" * 120)
    print("CLEAN REFERENCE CACHE BUILD PASSED")
    print("=" * 120)
    print(f"Reference cases   : {len(index):,}")
    print(f"Unique parcels    : {index['parcel_uid'].nunique():,}")
    print(f"Missing files     : {missing_files}")
    print("Count mismatches  : 0")
    print("Curve mismatches  : 0")
    print(f"Minimum ref count : {index['reference_total_count'].min():,}")
    print(f"Minimum valid ref : {index['minimum_reference_valid_count'].min():,}")
    print(f"Zero-sigma times  : {index['zero_sigma_time_count'].sum():,}")
    print(f"Max curve diff    : {index['target_curve_max_abs_diff'].max():.12g}")
    print(f"Index NPY         : {INDEX_NPY}")
    print(f"Index CSV         : {INDEX_CSV}")
    print(f"Audit JSON        : {AUDIT_JSON}")


if __name__ == "__main__":
    main()
