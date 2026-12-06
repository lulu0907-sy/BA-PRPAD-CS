# -*- coding: utf-8 -*-
"""Build fair five-method summaries on the per-unit common parcel set.

This script does not rerun anomaly detection. Rows with incomplete formal
metrics are excluded without imputation before the five-method intersection. It reads the six year-region
result tables already produced by the five methods, constructs the canonical
parcel key ``year|region|file|parcel_id``, takes the five-method intersection
inside each year-region unit, and recomputes all comparison metrics on exactly
the same parcels.
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

from npy_table_io import read_table, save_dataframe_npy


# =============================================================================
# 1. Fixed formal experiment scope
# =============================================================================

YEARS = ("2019", "2020")
REGIONS = ("TCG", "TCF", "TDG")
METHODS = ("MeanSTD", "MedianMAD", "ParcelMeanSTD", "IForestTime", "BA-PRPAD")

METHOD_RELATIVE_PATHS = {
    "MeanSTD": Path("06_anomaly_k2.0") / "pixel_vs_parcel_anomaly_comparison.npy",
    "MedianMAD": Path("06_prpad_mad_k2.0") / "pixel_vs_parcel_anomaly_comparison.npy",
    "ParcelMeanSTD": (
        Path("06_extra_parcel_meanstd_k2p0_tau0p4")
        / "pixel_vs_parcel_anomaly_comparison.npy"
    ),
    "IForestTime": (
        Path("06_extra_iforest_time_contam0p1_tau0p4")
        / "pixel_vs_parcel_anomaly_comparison.npy"
    ),
    "BA-PRPAD": (
        Path("06_ba_prpad_k2p0_tau0p4_bw1p5")
        / "pixel_vs_parcel_anomaly_comparison.npy"
    ),
}

KEY_COLUMNS = ("year", "region", "file", "parcel_id")
METRIC_COLUMNS = (
    "center",
    "boundary",
    "all_pixel",
    "parcel",
    "BBI",
    "PPD_region_abs",
    "PPD_mean_parcel_abs",
    "PPD_signed_mean",
    "BFAC_rate_ratio",
)

METHOD_COLUMN_SLUGS = {
    "MeanSTD": "meanstd",
    "MedianMAD": "medianmad",
    "ParcelMeanSTD": "parcelmeanstd",
    "IForestTime": "iforesttime",
    "BA-PRPAD": "ba_prpad",
}


# =============================================================================
# 2. Table normalization and parcel keys
# =============================================================================

def normalize_file_name(value: object) -> str:
    """Return the basename of a stored NetCDF path."""
    return Path(str(value)).name


def add_parcel_uid(df: pd.DataFrame, *, context: str) -> pd.DataFrame:
    """Normalize key columns and add year|region|file|parcel_id."""
    missing = [column for column in KEY_COLUMNS if column not in df.columns]
    if missing:
        raise KeyError(f"{context}: missing key columns {missing}")

    out = df.copy()
    out["year"] = out["year"].astype(str)
    out["region"] = out["region"].astype(str).str.upper()
    out["file"] = out["file"].astype(str).map(normalize_file_name)

    parcel_ids = pd.to_numeric(out["parcel_id"], errors="coerce")
    if parcel_ids.isna().any():
        bad_rows = out.loc[parcel_ids.isna(), list(KEY_COLUMNS)].head(10)
        raise ValueError(
            f"{context}: parcel_id contains missing/non-numeric values:\n{bad_rows}"
        )
    out["parcel_id"] = parcel_ids.astype(np.int64)

    out["parcel_uid"] = (
        out["year"]
        + "|"
        + out["region"]
        + "|"
        + out["file"]
        + "|"
        + out["parcel_id"].astype(str)
    )

    duplicate_mask = out["parcel_uid"].duplicated(keep=False)
    if duplicate_mask.any():
        examples = out.loc[
            duplicate_mask,
            [*KEY_COLUMNS, "parcel_uid"],
        ].head(10)
        raise ValueError(
            f"{context}: duplicate full parcel keys found "
            f"({int(duplicate_mask.sum())} rows):\n{examples}"
        )

    return out


def normalize_result_columns(df: pd.DataFrame, *, context: str) -> pd.DataFrame:
    """Map existing result schemas to one canonical, finite metric schema.

    Rows with a missing or non-finite value in any of the four required formal
    metrics (center, boundary, all_pixel, parcel) are not imputed. They are
    excluded before the five-method parcel intersection is constructed. This
    keeps every formal comparison on parcels for which all five methods have a
    complete metric vector. The drop count is stored in ``DataFrame.attrs`` for
    the exclusion audit.
    """
    out = add_parcel_uid(df, context=context)
    source_row_count = int(len(out))

    source_candidates = {
        "center": ("center", "center_overall_anomaly_rate", "center_anomaly_rate"),
        "boundary": (
            "boundary",
            "boundary_overall_anomaly_rate",
            "boundary_anomaly_rate",
        ),
        "all_pixel": (
            "all_pixel",
            "all_overall_anomaly_rate",
            "all_pixel_anomaly_rate",
        ),
        "parcel": (
            "parcel",
            "parcel_overall_anomaly_rate",
            "parcel_anomaly_rate",
        ),
    }

    for canonical, candidates in source_candidates.items():
        source = next((name for name in candidates if name in out.columns), None)
        if source is None:
            raise KeyError(
                f"{context}: unable to find source column for {canonical}; "
                f"tried {candidates}"
            )
        out[canonical] = pd.to_numeric(out[source], errors="coerce")

    metric_columns = list(source_candidates.keys())
    metric_values = out[metric_columns].to_numpy(dtype=float)
    finite_mask = np.isfinite(metric_values).all(axis=1)
    invalid_metric_rows = ~finite_mask
    invalid_count = int(invalid_metric_rows.sum())

    if invalid_count:
        examples = out.loc[
            invalid_metric_rows,
            [*KEY_COLUMNS, "parcel_uid", *metric_columns],
        ].head(10)
        print(
            f"[WARN] {context}: dropping {invalid_count:,} rows with "
            "missing/non-finite formal metrics before common-set intersection"
        )
        print(examples.to_string(index=False))
        out = out.loc[finite_mask].copy()

    if out.empty:
        raise ValueError(
            f"{context}: no rows remain after removing incomplete metrics"
        )

    for column in metric_columns:
        values = out[column].to_numpy(dtype=float)
        if ((values < 0.0) | (values > 1.0)).any():
            minimum = float(values.min())
            maximum = float(values.max())
            raise ValueError(
                f"{context}: {column} is outside [0, 1]: "
                f"min={minimum}, max={maximum}"
            )

    out.attrs["source_row_count"] = source_row_count
    out.attrs["valid_metric_row_count"] = int(len(out))
    out.attrs["invalid_metric_row_count"] = invalid_count
    return out


# =============================================================================
# 3. Metric calculation
# =============================================================================

def summarize_frame(
    df: pd.DataFrame,
    *,
    method: str,
    year: str,
    region: str,
    aggregation: str,
) -> dict[str, object]:
    """Calculate all formal metrics from one common-set method table."""
    if df.empty:
        raise ValueError(f"{year}_{region} {method}: empty common-set table")

    n_rows = int(len(df))
    n_parcels = int(df["parcel_uid"].nunique())
    duplicate_rows = int(n_rows - n_parcels)
    if duplicate_rows != 0:
        raise ValueError(
            f"{year}_{region} {method}: duplicate parcel_uid rows={duplicate_rows}"
        )

    center = float(df["center"].mean())
    boundary = float(df["boundary"].mean())
    all_pixel = float(df["all_pixel"].mean())
    parcel = float(df["parcel"].mean())

    signed_difference = df["all_pixel"] - df["parcel"]

    row: dict[str, object] = {
        "year": str(year),
        "region": str(region),
        "experiment_id": f"{year}_{region}",
        "aggregation": aggregation,
        "method": method,
        "n_rows": n_rows,
        "n_parcels": n_parcels,
        "parcel_key_definition": "year+region+file+parcel_id",
        "duplicate_full_key_rows": duplicate_rows,
        "center": center,
        "boundary": boundary,
        "all_pixel": all_pixel,
        "parcel": parcel,
        "BBI": boundary - center,
        "PPD_region_abs": abs(all_pixel - parcel),
        "PPD_mean_parcel_abs": float(signed_difference.abs().mean()),
        "PPD_signed_mean": float(signed_difference.mean()),
        "BFAC_rate_ratio": (
            boundary / all_pixel if all_pixel != 0.0 else np.nan
        ),
    }
    return row


def mean_metric_rows(
    group: pd.DataFrame,
    *,
    fixed_values: dict[str, object],
) -> dict[str, object]:
    """Macro-average already calculated year-region metric rows."""
    row = dict(fixed_values)
    for column in METRIC_COLUMNS:
        row[column] = float(pd.to_numeric(group[column], errors="raise").mean())
    return row


# =============================================================================
# 4. I/O helpers
# =============================================================================

def save_table_pair(df: pd.DataFrame, npy_path: Path) -> None:
    """Save one table as both structured NPY and UTF-8 CSV."""
    save_dataframe_npy(df, npy_path)
    csv_path = npy_path.with_suffix(".csv")
    df.to_csv(csv_path, index=False, encoding="utf-8-sig")
    print(f"Saved: {npy_path} rows={len(df):,}")
    print(f"Saved: {csv_path} rows={len(df):,}")


def method_path(output_root: Path, year: str, region: str, method: str) -> Path:
    return output_root / f"{year}_{region}" / METHOD_RELATIVE_PATHS[method]


def validate_expected_methods(methods: Iterable[str]) -> None:
    unknown = [method for method in methods if method not in METHOD_RELATIVE_PATHS]
    if unknown:
        raise ValueError(f"Unknown methods: {unknown}")


# =============================================================================
# 5. Main common-set build
# =============================================================================

def build_common_summary(
    *,
    output_root: Path,
    summary_dir: Path,
    force: bool,
) -> None:
    validate_expected_methods(METHODS)

    if summary_dir.exists() and any(summary_dir.iterdir()):
        if not force:
            raise FileExistsError(
                f"Output directory is non-empty: {summary_dir}\n"
                "Review it first, or rerun with --force to replace it."
            )
        shutil.rmtree(summary_dir)

    summary_dir.mkdir(parents=True, exist_ok=True)

    unit_rows: list[dict[str, object]] = []
    exclusion_rows: list[dict[str, object]] = []
    regional_summary_rows: list[dict[str, object]] = []
    manifest_frames: list[pd.DataFrame] = []
    pooled_method_frames: dict[str, list[pd.DataFrame]] = {
        method: [] for method in METHODS
    }

    print("=" * 120)
    print("BA-PRPAD FIVE-METHOD COMMON PARCEL SUMMARY")
    print("=" * 120)
    print("Input root :", output_root)
    print("Output dir :", summary_dir)
    print("Key        : year + region + file + parcel_id")
    print("Methods    :", ", ".join(METHODS))

    for year in YEARS:
        for region in REGIONS:
            unit = f"{year}_{region}"
            print("\n" + "#" * 120)
            print("UNIT:", unit)
            print("#" * 120)

            frames: dict[str, pd.DataFrame] = {}
            source_counts: dict[str, int] = {}
            valid_metric_counts: dict[str, int] = {}
            invalid_metric_counts: dict[str, int] = {}
            uid_sets: list[set[str]] = []

            for method in METHODS:
                path = method_path(output_root, year, region, method)
                if not path.exists() or path.stat().st_size == 0:
                    raise FileNotFoundError(f"{unit} {method}: missing {path}")

                raw = read_table(path)
                normalized = normalize_result_columns(
                    raw,
                    context=f"{unit} {method}",
                )
                frames[method] = normalized
                source_n = int(normalized.attrs.get("source_row_count", len(raw)))
                valid_n = int(normalized.attrs.get("valid_metric_row_count", len(normalized)))
                invalid_n = int(normalized.attrs.get("invalid_metric_row_count", source_n - valid_n))
                source_counts[method] = source_n
                valid_metric_counts[method] = valid_n
                invalid_metric_counts[method] = invalid_n

                uid_set = set(normalized["parcel_uid"].astype(str))
                uid_sets.append(uid_set)
                print(
                    f"{method:<16} source={source_n:,} "
                    f"valid_metrics={valid_n:,} invalid_metrics={invalid_n:,}"
                )

            common_uids = set.intersection(*uid_sets)
            union_uids = set.union(*uid_sets)

            if not common_uids:
                raise ValueError(f"{unit}: five-method common set is empty")

            common_uid_sorted = sorted(common_uids)
            common_count = len(common_uid_sorted)
            union_count = len(union_uids)

            unit_row: dict[str, object] = {
                "year": year,
                "region": region,
                "experiment_id": unit,
                "methods": len(METHODS),
                "common_n_parcels": common_count,
                "union_n_parcels": union_count,
                "intersection_over_union": common_count / union_count,
                "parcel_key_definition": "year+region+file+parcel_id",
            }

            for method in METHODS:
                slug = METHOD_COLUMN_SLUGS[method]
                source_n = source_counts[method]
                valid_n = valid_metric_counts[method]
                invalid_n = invalid_metric_counts[method]
                unit_row[f"{slug}_original_n"] = source_n
                unit_row[f"{slug}_valid_metric_n"] = valid_n
                unit_row[f"{slug}_invalid_metric_n"] = invalid_n
                unit_row[f"{slug}_excluded_n"] = source_n - common_count

            unit_rows.append(unit_row)

            first_method = METHODS[0]
            manifest = frames[first_method].loc[
                frames[first_method]["parcel_uid"].isin(common_uids),
                [*KEY_COLUMNS, "parcel_uid"],
            ].copy()
            manifest = manifest.sort_values("parcel_uid").reset_index(drop=True)
            if len(manifest) != common_count:
                raise AssertionError(
                    f"{unit}: common manifest rows={len(manifest)} "
                    f"but common_count={common_count}"
                )
            manifest_frames.append(manifest)

            print(f"COMMON SET       n={common_count:,}")
            print(f"UNION SET        n={union_count:,}")
            print(f"INTERSECTION/UNION={common_count / union_count:.6f}")

            expected_uid_sequence: list[str] | None = None

            for method in METHODS:
                original = frames[method]
                common = original.loc[
                    original["parcel_uid"].isin(common_uids)
                ].copy()
                common = common.sort_values("parcel_uid").reset_index(drop=True)

                if len(common) != common_count:
                    raise AssertionError(
                        f"{unit} {method}: common rows={len(common)} "
                        f"but expected={common_count}"
                    )

                uid_sequence = common["parcel_uid"].astype(str).tolist()
                if expected_uid_sequence is None:
                    expected_uid_sequence = uid_sequence
                elif uid_sequence != expected_uid_sequence:
                    raise AssertionError(
                        f"{unit} {method}: parcel UID sequence differs "
                        "from the other methods"
                    )

                source_n = source_counts[method]
                valid_n = valid_metric_counts[method]
                invalid_n = invalid_metric_counts[method]
                excluded_from_valid_n = valid_n - common_count
                total_excluded_n = source_n - common_count
                exclusion_rows.append(
                    {
                        "year": year,
                        "region": region,
                        "experiment_id": unit,
                        "method": method,
                        "original_n_parcels": source_n,
                        "valid_metric_n_parcels": valid_n,
                        "invalid_metric_n_parcels": invalid_n,
                        "common_n_parcels": common_count,
                        "excluded_from_valid_n_parcels": excluded_from_valid_n,
                        "excluded_n_parcels": total_excluded_n,
                        "excluded_fraction": (
                            total_excluded_n / source_n if source_n else np.nan
                        ),
                        "parcel_key_definition": "year+region+file+parcel_id",
                        "duplicate_full_key_rows": 0,
                    }
                )

                regional_summary_rows.append(
                    summarize_frame(
                        common,
                        method=method,
                        year=year,
                        region=region,
                        aggregation="common_set_year_region",
                    )
                )

                pooled_method_frames[method].append(common)

                print(
                    f"{method:<16} common={len(common):,} "
                    f"invalid_metrics={invalid_n:,} "
                    f"excluded_other_method_missing={excluded_from_valid_n:,} "
                    f"total_excluded={total_excluded_n:,}"
                )

    by_unit = pd.DataFrame(unit_rows)
    exclusion_report = pd.DataFrame(exclusion_rows)
    regional_summary = pd.DataFrame(regional_summary_rows)
    parcel_manifest = pd.concat(manifest_frames, ignore_index=True)

    method_rank = {method: index for index, method in enumerate(METHODS)}
    regional_summary["_method_rank"] = regional_summary["method"].map(method_rank)
    regional_summary = regional_summary.sort_values(
        ["year", "region", "_method_rank"]
    ).drop(columns="_method_rank").reset_index(drop=True)

    exclusion_report["_method_rank"] = exclusion_report["method"].map(method_rank)
    exclusion_report = exclusion_report.sort_values(
        ["year", "region", "_method_rank"]
    ).drop(columns="_method_rank").reset_index(drop=True)

    parcel_manifest = parcel_manifest.sort_values(
        ["year", "region", "file", "parcel_id"]
    ).reset_index(drop=True)

    # Year-level macro means across the three regions.
    year_macro_rows: list[dict[str, object]] = []
    for (year, method), group in regional_summary.groupby(
        ["year", "method"], sort=False
    ):
        fixed = {
            "year": str(year),
            "aggregation": "common_set_macro_region_mean",
            "method": method,
            "regions": int(group["region"].nunique()),
            "n_parcels_sum": int(group["n_parcels"].sum()),
        }
        year_macro_rows.append(mean_metric_rows(group, fixed_values=fixed))
    year_macro = pd.DataFrame(year_macro_rows)

    # Overall macro means across all six year-region units.
    overall_macro_rows: list[dict[str, object]] = []
    for method, group in regional_summary.groupby("method", sort=False):
        fixed = {
            "aggregation": "common_set_macro_year_region_mean",
            "method": method,
            "year_region_units": int(len(group)),
            "years": int(group["year"].nunique()),
            "regions": int(group["region"].nunique()),
            "n_parcels_sum": int(group["n_parcels"].sum()),
        }
        overall_macro_rows.append(mean_metric_rows(group, fixed_values=fixed))
    overall_macro = pd.DataFrame(overall_macro_rows)

    # Pooled means across all common parcel-year-region observations.
    pooled_rows: list[dict[str, object]] = []
    for method in METHODS:
        pooled = pd.concat(pooled_method_frames[method], ignore_index=True)
        pooled = pooled.sort_values("parcel_uid").reset_index(drop=True)
        pooled_rows.append(
            summarize_frame(
                pooled,
                method=method,
                year="SELECTED",
                region="POOLED",
                aggregation="common_set_pooled_parcel_mean",
            )
        )
    pooled_summary = pd.DataFrame(pooled_rows)

    # Final structural audit before saving.
    common_counts = by_unit["common_n_parcels"].astype(int)
    expected_total = int(common_counts.sum())
    if len(parcel_manifest) != expected_total:
        raise AssertionError(
            f"Manifest rows={len(parcel_manifest)} but expected total={expected_total}"
        )
    if parcel_manifest["parcel_uid"].duplicated().any():
        raise AssertionError("Common parcel manifest contains duplicate parcel_uid")

    counts_per_unit_method = regional_summary.groupby(
        ["year", "region"]
    )["n_parcels"].nunique()
    if not (counts_per_unit_method == 1).all():
        raise AssertionError(
            "At least one year-region unit has unequal method sample counts"
        )

    numeric_metric_values = overall_macro[list(METRIC_COLUMNS)].to_numpy(dtype=float)
    if not np.isfinite(numeric_metric_values).all():
        raise AssertionError("Overall macro summary contains NaN/Inf metrics")

    save_table_pair(by_unit, summary_dir / "common_set_by_unit.npy")
    save_table_pair(
        exclusion_report,
        summary_dir / "common_set_exclusion_report.npy",
    )
    save_table_pair(
        regional_summary,
        summary_dir / "common_set_year_region_method_summary.npy",
    )
    save_table_pair(
        year_macro,
        summary_dir / "common_set_year_macro_summary.npy",
    )
    save_table_pair(
        overall_macro,
        summary_dir / "common_set_overall_macro_summary.npy",
    )
    save_table_pair(
        pooled_summary,
        summary_dir / "common_set_pooled_summary.npy",
    )
    save_dataframe_npy(
        parcel_manifest,
        summary_dir / "common_set_parcel_manifest.npy",
    )
    print(
        "Saved:",
        summary_dir / "common_set_parcel_manifest.npy",
        f"rows={len(parcel_manifest):,}",
    )

    audit_payload = {
        "status": "passed",
        "input_root": str(output_root.resolve()),
        "output_dir": str(summary_dir.resolve()),
        "years": list(YEARS),
        "regions": list(REGIONS),
        "methods": list(METHODS),
        "parcel_key_definition": "year+region+file+parcel_id",
        "year_region_units": len(YEARS) * len(REGIONS),
        "common_parcel_year_region_observations": expected_total,
        "regional_summary_rows": int(len(regional_summary)),
        "expected_regional_summary_rows": len(YEARS) * len(REGIONS) * len(METHODS),
        "all_methods_equal_per_unit": True,
        "duplicate_manifest_parcel_uids": 0,
        "invalid_metric_rows_dropped_total": int(
            exclusion_report["invalid_metric_n_parcels"].sum()
        ),
        "invalid_metric_rows_by_method": {
            method: int(
                exclusion_report.loc[
                    exclusion_report["method"] == method,
                    "invalid_metric_n_parcels",
                ].sum()
            )
            for method in METHODS
        },
        "metric_columns": list(METRIC_COLUMNS),
    }
    (summary_dir / "common_set_audit.json").write_text(
        json.dumps(audit_payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print("\n" + "=" * 120)
    print("COMMON SET BY UNIT")
    print("=" * 120)
    print(by_unit.to_string(index=False))

    print("\n" + "=" * 120)
    print("COMMON-SET OVERALL MACRO SUMMARY")
    print("=" * 120)
    print(overall_macro.to_string(index=False))

    print("\n" + "=" * 120)
    print("COMMON-SET POOLED SUMMARY")
    print("=" * 120)
    print(pooled_summary.to_string(index=False))

    print("\n" + "=" * 120)
    print("COMMON-SET SUMMARY BUILD PASSED")
    print("=" * 120)
    print("Common parcel-year-region observations:", f"{expected_total:,}")
    print("Output directory:", summary_dir)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build five-method common-parcel fair summaries."
    )
    parser.add_argument(
        "--output-root",
        default="output_npy_v1",
        help="Root containing 2019_TCG ... 2020_TDG result directories.",
    )
    parser.add_argument(
        "--summary-dir",
        default=(
            "output_npy_v1/"
            "common_set_summary_2019-2020_TCG-TCF-TDG_6units"
        ),
        help="Destination directory for common-set summaries.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Replace an existing non-empty common-set summary directory.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_root = Path(args.output_root)
    summary_dir = Path(args.summary_dir)

    if not output_root.exists():
        raise FileNotFoundError(f"Input output root does not exist: {output_root}")

    build_common_summary(
        output_root=output_root,
        summary_dir=summary_dir,
        force=bool(args.force),
    )


if __name__ == "__main__":
    main()
