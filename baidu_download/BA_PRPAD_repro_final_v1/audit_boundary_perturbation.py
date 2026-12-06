# -*- coding: utf-8 -*-
"""Independent audit and summary for BA-PRPAD boundary perturbation experiments.

Audits six year-region units and five boundary modes:
    original, erode_1, dilate_1, shift_x_1, shift_y_1

The script:
1. verifies all 30 BA-PRPAD result files;
2. normalizes formal metrics and checks full-key uniqueness;
3. reports invalid/incomplete rows without filling them;
4. constructs an exact five-mode common parcel set within each unit;
5. recomputes all metrics on both each mode's valid set and the common set;
6. records changes relative to original without imposing an unsafe directional rule;
7. saves NPY/CSV summaries and a JSON audit report.
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from build_common_parcel_summary import normalize_result_columns
from config import get_experiment_dir
from npy_table_io import read_table, save_dataframe_npy, table_exists
from stage6_ba_prpad import get_ba_prpad_output_dir


YEARS = ("2019", "2020")
REGIONS = ("TCG", "TCF", "TDG")
MODES = (
    "original",
    "erode_1",
    "dilate_1",
    "shift_x_1",
    "shift_y_1",
)

K = 2.0
TAU = 0.40
BOUNDARY_WEIGHT = 1.5
TOL = 1e-12

OUTPUT_DIR = (
    Path("output_npy_v1")
    / "boundary_perturbation_summary_2019-2020_TCG-TCF-TDG_6units"
)

METRICS = (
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


def result_path(year: str, region: str, mode: str) -> Path:
    experiment_dir = get_experiment_dir(year, region)
    output_dir = Path(
        get_ba_prpad_output_dir(
            experiment_dir=experiment_dir,
            k=K,
            parcel_vote_tau=TAU,
            boundary_weight=BOUNDARY_WEIGHT,
            boundary_mode=mode,
        )
    )
    return output_dir / "pixel_vs_parcel_anomaly_comparison.npy"


def summarize_frame(
    frame: pd.DataFrame,
    *,
    year: str,
    region: str,
    mode: str,
    aggregation: str,
) -> dict[str, object]:
    center = frame["center"].to_numpy(dtype=float)
    boundary = frame["boundary"].to_numpy(dtype=float)
    all_pixel = frame["all_pixel"].to_numpy(dtype=float)
    parcel = frame["parcel"].to_numpy(dtype=float)

    center_mean = float(center.mean())
    boundary_mean = float(boundary.mean())
    all_mean = float(all_pixel.mean())
    parcel_mean = float(parcel.mean())

    return {
        "aggregation": aggregation,
        "year": year,
        "region": region,
        "experiment_id": f"{year}_{region}",
        "boundary_mode": mode,
        "k": K,
        "tau": TAU,
        "boundary_weight": BOUNDARY_WEIGHT,
        "n_rows": int(len(frame)),
        "n_parcels": int(frame["parcel_uid"].nunique()),
        "duplicate_full_key_rows": int(
            frame["parcel_uid"].duplicated(keep=False).sum()
        ),
        "center": center_mean,
        "boundary": boundary_mean,
        "all_pixel": all_mean,
        "parcel": parcel_mean,
        "BBI": boundary_mean - center_mean,
        "PPD_region_abs": abs(all_mean - parcel_mean),
        "PPD_mean_parcel_abs": float(np.mean(np.abs(all_pixel - parcel))),
        "PPD_signed_mean": float(np.mean(all_pixel - parcel)),
        "BFAC_rate_ratio": (
            boundary_mean / all_mean if all_mean != 0.0 else np.nan
        ),
        "parcel_key_definition": "year+region+file+parcel_id",
    }


def save_table(frame: pd.DataFrame, stem: str) -> None:
    npy_path = OUTPUT_DIR / f"{stem}.npy"
    csv_path = OUTPUT_DIR / f"{stem}.csv"

    save_dataframe_npy(frame, npy_path)
    frame.to_csv(
        csv_path,
        index=False,
        encoding="utf-8-sig",
    )

    print(f"Saved: {npy_path} rows={len(frame):,}")
    print(f"Saved: {csv_path} rows={len(frame):,}")


def build_macro(
    regional: pd.DataFrame,
    *,
    aggregation_name: str,
) -> pd.DataFrame:
    macro = (
        regional
        .groupby("boundary_mode", as_index=False)[list(METRICS)]
        .mean()
    )

    counts = (
        regional
        .groupby("boundary_mode", as_index=False)
        .agg(
            year_region_units=("experiment_id", "nunique"),
            n_parcels_sum=("n_parcels", "sum"),
        )
    )

    macro = counts.merge(
        macro,
        on="boundary_mode",
        how="inner",
    )

    macro.insert(0, "aggregation", aggregation_name)
    macro.insert(2, "k", K)
    macro.insert(3, "tau", TAU)
    macro.insert(4, "boundary_weight", BOUNDARY_WEIGHT)

    mode_order = {mode: index for index, mode in enumerate(MODES)}
    macro["_mode_order"] = macro["boundary_mode"].map(mode_order)
    macro = (
        macro
        .sort_values("_mode_order")
        .drop(columns="_mode_order")
        .reset_index(drop=True)
    )
    return macro


def main() -> None:
    print("=" * 124)
    print("BA-PRPAD BOUNDARY PERTURBATION INDEPENDENT AUDIT")
    print("=" * 124)
    print(f"Years              : {YEARS}")
    print(f"Regions            : {REGIONS}")
    print(f"Boundary modes     : {MODES}")
    print(f"K / tau / wb       : {K} / {TAU} / {BOUNDARY_WEIGHT}")
    print(f"Expected result files: {len(YEARS) * len(REGIONS) * len(MODES)}")
    print(f"Output directory   : {OUTPUT_DIR}")
    print("=" * 124)

    if OUTPUT_DIR.exists() and any(OUTPUT_DIR.iterdir()):
        raise FileExistsError(
            f"Output directory is non-empty: {OUTPUT_DIR}\n"
            "Rename the directory before rerunning this audit."
        )
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    all_valid_rows: list[dict[str, object]] = []
    common_rows: list[dict[str, object]] = []
    exclusion_rows: list[dict[str, object]] = []
    unit_rows: list[dict[str, object]] = []
    delta_rows: list[dict[str, object]] = []
    manifest_rows: list[dict[str, object]] = []
    warning_messages: list[str] = []

    for year in YEARS:
        for region in REGIONS:
            unit = f"{year}_{region}"
            print("\n" + "#" * 124)
            print(f"UNIT: {unit}")
            print("#" * 124)

            frames: dict[str, pd.DataFrame] = {}
            uid_sets: dict[str, set[str]] = {}
            source_counts: dict[str, int] = {}
            valid_counts: dict[str, int] = {}
            invalid_counts: dict[str, int] = {}

            for mode in MODES:
                path = result_path(year, region, mode)
                print(f"{mode:10s}: {path}")

                if not table_exists(path):
                    raise FileNotFoundError(
                        f"{unit} mode={mode}: missing result file: {path}"
                    )

                raw = read_table(path)
                frame = normalize_result_columns(
                    raw,
                    context=f"{unit} mode={mode}",
                )

                source_n = int(frame.attrs["source_row_count"])
                valid_n = int(frame.attrs["valid_metric_row_count"])
                invalid_n = int(frame.attrs["invalid_metric_row_count"])

                duplicate_rows = int(
                    frame["parcel_uid"].duplicated(keep=False).sum()
                )
                if duplicate_rows:
                    raise AssertionError(
                        f"{unit} mode={mode}: "
                        f"{duplicate_rows} duplicate full-key rows"
                    )

                for column in ("center", "boundary", "all_pixel", "parcel"):
                    values = frame[column].to_numpy(dtype=float)
                    if not np.isfinite(values).all():
                        raise AssertionError(
                            f"{unit} mode={mode}: non-finite {column}"
                        )
                    below = int(np.sum(values < -TOL))
                    above = int(np.sum(values > 1.0 + TOL))
                    if below or above:
                        raise AssertionError(
                            f"{unit} mode={mode}: {column} outside [0,1], "
                            f"below={below}, above={above}"
                        )

                frame = (
                    frame.sort_values("parcel_uid")
                    .reset_index(drop=True)
                )

                frames[mode] = frame
                uid_sets[mode] = set(frame["parcel_uid"].astype(str))
                source_counts[mode] = source_n
                valid_counts[mode] = valid_n
                invalid_counts[mode] = invalid_n

                all_valid_rows.append(
                    summarize_frame(
                        frame,
                        year=year,
                        region=region,
                        mode=mode,
                        aggregation="mode_valid_parcel_mean",
                    )
                )

                print(
                    f"  source={source_n:,}, "
                    f"valid={valid_n:,}, "
                    f"invalid={invalid_n:,}"
                )

            common_uids = set.intersection(
                *(uid_sets[mode] for mode in MODES)
            )
            union_uids = set.union(
                *(uid_sets[mode] for mode in MODES)
            )

            if not common_uids:
                raise AssertionError(
                    f"{unit}: five-mode common parcel set is empty"
                )

            common_sorted = sorted(common_uids)
            common_n = len(common_sorted)
            union_n = len(union_uids)

            unit_rows.append(
                {
                    "year": year,
                    "region": region,
                    "experiment_id": unit,
                    "modes": len(MODES),
                    "common_n_parcels": common_n,
                    "union_n_parcels": union_n,
                    "intersection_over_union": common_n / union_n,
                    "parcel_key_definition": "year+region+file+parcel_id",
                    **{
                        f"{mode}_source_n": source_counts[mode]
                        for mode in MODES
                    },
                    **{
                        f"{mode}_valid_metric_n": valid_counts[mode]
                        for mode in MODES
                    },
                    **{
                        f"{mode}_invalid_metric_n": invalid_counts[mode]
                        for mode in MODES
                    },
                }
            )

            print(f"COMMON SET: {common_n:,}")
            print(f"UNION SET : {union_n:,}")
            print(
                "INTERSECTION/UNION: "
                f"{common_n / union_n:.6f}"
            )

            for parcel_uid in common_sorted:
                parts = parcel_uid.split("|", 3)
                if len(parts) != 4:
                    raise AssertionError(
                        f"{unit}: malformed parcel_uid: {parcel_uid}"
                    )
                manifest_rows.append(
                    {
                        "year": parts[0],
                        "region": parts[1],
                        "file": parts[2],
                        "parcel_id": parts[3],
                        "parcel_uid": parcel_uid,
                    }
                )

            common_frames: dict[str, pd.DataFrame] = {}

            for mode in MODES:
                frame = frames[mode]
                common_frame = (
                    frame[
                        frame["parcel_uid"].astype(str).isin(common_uids)
                    ]
                    .sort_values("parcel_uid")
                    .reset_index(drop=True)
                )

                if len(common_frame) != common_n:
                    raise AssertionError(
                        f"{unit} mode={mode}: common-set count mismatch; "
                        f"expected={common_n}, actual={len(common_frame)}"
                    )

                if not common_frame["parcel_uid"].astype(str).tolist() == common_sorted:
                    raise AssertionError(
                        f"{unit} mode={mode}: common parcel-key order mismatch"
                    )

                common_frames[mode] = common_frame

                common_rows.append(
                    summarize_frame(
                        common_frame,
                        year=year,
                        region=region,
                        mode=mode,
                        aggregation="five_mode_common_parcel_mean",
                    )
                )

                excluded_from_valid = valid_counts[mode] - common_n
                excluded_total = source_counts[mode] - common_n

                exclusion_rows.append(
                    {
                        "year": year,
                        "region": region,
                        "experiment_id": unit,
                        "boundary_mode": mode,
                        "original_n_parcels": source_counts[mode],
                        "valid_metric_n_parcels": valid_counts[mode],
                        "invalid_metric_n_parcels": invalid_counts[mode],
                        "common_n_parcels": common_n,
                        "excluded_from_valid_n_parcels": excluded_from_valid,
                        "excluded_n_parcels": excluded_total,
                        "excluded_fraction": (
                            excluded_total / source_counts[mode]
                            if source_counts[mode] else np.nan
                        ),
                        "parcel_key_definition": "year+region+file+parcel_id",
                    }
                )

            original = common_frames["original"]

            for mode in MODES:
                current = common_frames[mode]
                record: dict[str, object] = {
                    "year": year,
                    "region": region,
                    "experiment_id": unit,
                    "boundary_mode": mode,
                    "reference_mode": "original",
                    "n_common_parcels": common_n,
                }

                any_changed = False

                for metric in ("center", "boundary", "all_pixel", "parcel"):
                    reference_values = original[metric].to_numpy(dtype=float)
                    current_values = current[metric].to_numpy(dtype=float)
                    difference = current_values - reference_values

                    changed_rows = int(
                        np.sum(np.abs(difference) > TOL)
                    )
                    max_abs_change = float(
                        np.max(np.abs(difference))
                    )
                    mean_signed_change = float(
                        np.mean(difference)
                    )
                    mean_abs_change = float(
                        np.mean(np.abs(difference))
                    )

                    record[f"{metric}_changed_rows"] = changed_rows
                    record[f"{metric}_max_abs_change"] = max_abs_change
                    record[f"{metric}_mean_signed_change"] = mean_signed_change
                    record[f"{metric}_mean_abs_change"] = mean_abs_change

                    any_changed = any_changed or changed_rows > 0

                record["any_formal_rate_changed"] = bool(any_changed)
                delta_rows.append(record)

                if mode != "original" and not any_changed:
                    warning = (
                        f"{unit} mode={mode}: no formal anomaly-rate change "
                        "relative to original; verify that the perturbation "
                        "inputs were actually regenerated."
                    )
                    warning_messages.append(warning)
                    print(f"[WARN] {warning}")

    unit_table = (
        pd.DataFrame(unit_rows)
        .sort_values(["year", "region"])
        .reset_index(drop=True)
    )

    all_valid_table = (
        pd.DataFrame(all_valid_rows)
        .assign(
            _mode_order=lambda frame: frame["boundary_mode"].map(
                {mode: index for index, mode in enumerate(MODES)}
            )
        )
        .sort_values(["year", "region", "_mode_order"])
        .drop(columns="_mode_order")
        .reset_index(drop=True)
    )

    common_table = (
        pd.DataFrame(common_rows)
        .assign(
            _mode_order=lambda frame: frame["boundary_mode"].map(
                {mode: index for index, mode in enumerate(MODES)}
            )
        )
        .sort_values(["year", "region", "_mode_order"])
        .drop(columns="_mode_order")
        .reset_index(drop=True)
    )

    exclusion_table = (
        pd.DataFrame(exclusion_rows)
        .assign(
            _mode_order=lambda frame: frame["boundary_mode"].map(
                {mode: index for index, mode in enumerate(MODES)}
            )
        )
        .sort_values(["year", "region", "_mode_order"])
        .drop(columns="_mode_order")
        .reset_index(drop=True)
    )

    delta_table = (
        pd.DataFrame(delta_rows)
        .assign(
            _mode_order=lambda frame: frame["boundary_mode"].map(
                {mode: index for index, mode in enumerate(MODES)}
            )
        )
        .sort_values(["year", "region", "_mode_order"])
        .drop(columns="_mode_order")
        .reset_index(drop=True)
    )

    manifest_table = (
        pd.DataFrame(manifest_rows)
        .sort_values(["year", "region", "file", "parcel_id"])
        .reset_index(drop=True)
    )

    if manifest_table["parcel_uid"].duplicated(keep=False).any():
        raise AssertionError(
            "Common manifest contains duplicate full parcel keys"
        )

    all_valid_macro = build_macro(
        all_valid_table,
        aggregation_name="macro_year_region_mean_mode_valid",
    )

    common_macro = build_macro(
        common_table,
        aggregation_name="macro_year_region_mean_five_mode_common",
    )

    delta_macro_columns = [
        column
        for column in delta_table.columns
        if (
            column.endswith("_max_abs_change")
            or column.endswith("_mean_signed_change")
            or column.endswith("_mean_abs_change")
            or column.endswith("_changed_rows")
        )
    ]

    delta_macro = (
        delta_table
        .groupby("boundary_mode", as_index=False)[delta_macro_columns]
        .mean()
    )

    delta_macro.insert(
        0,
        "aggregation",
        "macro_year_region_mean_delta_vs_original",
    )

    save_table(unit_table, "boundary_perturbation_by_unit")
    save_table(
        exclusion_table,
        "boundary_perturbation_exclusion_report",
    )
    save_table(
        all_valid_table,
        "boundary_perturbation_year_region_mode_summary_all_valid",
    )
    save_table(
        all_valid_macro,
        "boundary_perturbation_overall_macro_summary_all_valid",
    )
    save_table(
        common_table,
        "boundary_perturbation_year_region_mode_summary_common_set",
    )
    save_table(
        common_macro,
        "boundary_perturbation_overall_macro_summary_common_set",
    )
    save_table(
        delta_table,
        "boundary_perturbation_delta_vs_original_by_unit",
    )
    save_table(
        delta_macro,
        "boundary_perturbation_delta_vs_original_macro",
    )
    save_table(
        manifest_table,
        "boundary_perturbation_common_parcel_manifest",
    )

    audit = {
        "status": "passed",
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "years": list(YEARS),
        "regions": list(REGIONS),
        "boundary_modes": list(MODES),
        "k": K,
        "tau": TAU,
        "boundary_weight": BOUNDARY_WEIGHT,
        "units": int(len(unit_table)),
        "result_files": int(len(all_valid_table)),
        "common_manifest_rows": int(len(manifest_table)),
        "duplicate_common_manifest_rows": int(
            manifest_table["parcel_uid"].duplicated(keep=False).sum()
        ),
        "minimum_intersection_over_union": float(
            unit_table["intersection_over_union"].min()
        ),
        "maximum_invalid_metric_rows": int(
            exclusion_table["invalid_metric_n_parcels"].max()
        ),
        "warnings": warning_messages,
    }

    (
        OUTPUT_DIR
        / "boundary_perturbation_audit.json"
    ).write_text(
        json.dumps(audit, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print("\n" + "=" * 124)
    print("FIVE-MODE COMMON-SET OVERALL MACRO SUMMARY")
    print("=" * 124)
    print(common_macro.to_string(index=False))

    print("\n" + "=" * 124)
    print("DELTA VS ORIGINAL MACRO DIAGNOSTICS")
    print("=" * 124)
    print(delta_macro.to_string(index=False))

    if warning_messages:
        print("\n" + "=" * 124)
        print("AUDIT WARNINGS")
        print("=" * 124)
        for warning in warning_messages:
            print(f"- {warning}")

    print("\n" + "=" * 124)
    print("BOUNDARY-PERTURBATION INDEPENDENT AUDIT PASSED")
    print("=" * 124)
    print(f"Output directory: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
