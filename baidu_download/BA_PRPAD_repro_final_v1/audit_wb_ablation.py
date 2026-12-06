# -*- coding: utf-8 -*-
"""Independent audit and summary for BA-PRPAD boundary-weight ablation.

Checks six year-region units at wb=1.0 and wb=1.5:
1. all 12 result files exist;
2. no incomplete formal metrics or duplicate full parcel keys;
3. exact parcel-key equality between weights within each unit;
4. center and parcel rates are invariant;
5. boundary and all-pixel rates do not increase when wb rises 1.0 -> 1.5;
6. saves 12-row unit summary, 2-row macro summary, and audit JSON.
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
WEIGHTS = (1.0, 1.5)

K = 2.0
TAU = 0.40
BOUNDARY_MODE = "original"
TOL = 1e-12

OUTPUT_DIR = (
    Path("output_npy_v1")
    / "wb_ablation_summary_2019-2020_TCG-TCF-TDG_6units"
)


def result_path(year: str, region: str, weight: float) -> Path:
    experiment_dir = get_experiment_dir(year, region)
    output_dir = Path(
        get_ba_prpad_output_dir(
            experiment_dir=experiment_dir,
            k=K,
            parcel_vote_tau=TAU,
            boundary_weight=weight,
            boundary_mode=BOUNDARY_MODE,
        )
    )
    return output_dir / "pixel_vs_parcel_anomaly_comparison.npy"


def summarize(
    frame: pd.DataFrame,
    *,
    year: str,
    region: str,
    weight: float,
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
        "year": year,
        "region": region,
        "experiment_id": f"{year}_{region}",
        "boundary_weight": float(weight),
        "k": K,
        "tau": TAU,
        "boundary_mode": BOUNDARY_MODE,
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


def main() -> None:
    print("=" * 120)
    print("BA-PRPAD BOUNDARY-WEIGHT ABLATION INDEPENDENT AUDIT")
    print("=" * 120)
    print(f"Weights     : {WEIGHTS}")
    print(f"K / tau     : {K} / {TAU}")
    print(f"Units       : {len(YEARS) * len(REGIONS)}")
    print(f"Result files: {len(YEARS) * len(REGIONS) * len(WEIGHTS)}")
    print("=" * 120)

    if OUTPUT_DIR.exists() and any(OUTPUT_DIR.iterdir()):
        raise FileExistsError(
            f"Output directory is non-empty: {OUTPUT_DIR}\n"
            "Rename or remove it before rerunning the audit."
        )
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    summary_rows: list[dict[str, object]] = []
    audit_units: list[dict[str, object]] = []

    for year in YEARS:
        for region in REGIONS:
            unit = f"{year}_{region}"
            print("\n" + "#" * 120)
            print(f"UNIT: {unit}")
            print("#" * 120)

            normalized: dict[float, pd.DataFrame] = {}

            for weight in WEIGHTS:
                path = result_path(year, region, weight)
                print(f"wb={weight:.1f}: {path}")

                if not table_exists(path):
                    raise FileNotFoundError(
                        f"{unit} wb={weight:.1f}: missing result file: {path}"
                    )

                raw = read_table(path)
                frame = normalize_result_columns(
                    raw,
                    context=f"{unit} wb={weight:.1f}",
                )

                source_n = int(frame.attrs["source_row_count"])
                valid_n = int(frame.attrs["valid_metric_row_count"])
                invalid_n = int(frame.attrs["invalid_metric_row_count"])

                if invalid_n != 0 or source_n != valid_n:
                    raise AssertionError(
                        f"{unit} wb={weight:.1f}: incomplete metrics found: "
                        f"source={source_n}, valid={valid_n}, invalid={invalid_n}"
                    )

                frame = (
                    frame.sort_values("parcel_uid")
                    .reset_index(drop=True)
                )
                normalized[weight] = frame

                row = summarize(
                    frame,
                    year=year,
                    region=region,
                    weight=weight,
                )
                summary_rows.append(row)

                print(
                    f"  rows={len(frame):,}, "
                    f"center={row['center']:.6f}, "
                    f"boundary={row['boundary']:.6f}, "
                    f"all={row['all_pixel']:.6f}, "
                    f"parcel={row['parcel']:.6f}"
                )

            low = normalized[1.0]
            high = normalized[1.5]

            if len(low) != len(high):
                raise AssertionError(
                    f"{unit}: row-count mismatch: "
                    f"wb1.0={len(low)}, wb1.5={len(high)}"
                )

            same_keys = low["parcel_uid"].equals(high["parcel_uid"])
            if not same_keys:
                low_keys = set(low["parcel_uid"])
                high_keys = set(high["parcel_uid"])
                raise AssertionError(
                    f"{unit}: parcel-key mismatch; "
                    f"only_wb1.0={len(low_keys - high_keys)}, "
                    f"only_wb1.5={len(high_keys - low_keys)}"
                )

            errors: dict[str, float] = {}
            for column in ("center", "parcel"):
                a = low[column].to_numpy(dtype=float)
                b = high[column].to_numpy(dtype=float)
                errors[column] = float(np.max(np.abs(a - b)))
                if errors[column] > TOL:
                    raise AssertionError(
                        f"{unit}: {column} changed with boundary weight; "
                        f"max_error={errors[column]:.12g}"
                    )

            boundary_low = low["boundary"].to_numpy(dtype=float)
            boundary_high = high["boundary"].to_numpy(dtype=float)
            all_low = low["all_pixel"].to_numpy(dtype=float)
            all_high = high["all_pixel"].to_numpy(dtype=float)

            boundary_violation_rows = int(
                np.sum(boundary_high > boundary_low + TOL)
            )
            all_violation_rows = int(
                np.sum(all_high > all_low + TOL)
            )

            if boundary_violation_rows:
                raise AssertionError(
                    f"{unit}: boundary rate increased for "
                    f"{boundary_violation_rows} parcels when wb rose to 1.5"
                )

            if all_violation_rows:
                raise AssertionError(
                    f"{unit}: all-pixel rate increased for "
                    f"{all_violation_rows} parcels when wb rose to 1.5"
                )

            changed_boundary_rows = int(
                np.sum(np.abs(boundary_high - boundary_low) > TOL)
            )
            changed_all_rows = int(
                np.sum(np.abs(all_high - all_low) > TOL)
            )

            audit_record = {
                "year": year,
                "region": region,
                "experiment_id": unit,
                "n_parcels": int(len(low)),
                "same_parcel_keys": bool(same_keys),
                "center_max_abs_error": errors["center"],
                "parcel_max_abs_error": errors["parcel"],
                "boundary_increase_violation_rows": boundary_violation_rows,
                "all_pixel_increase_violation_rows": all_violation_rows,
                "boundary_changed_rows": changed_boundary_rows,
                "all_pixel_changed_rows": changed_all_rows,
            }
            audit_units.append(audit_record)

            print(f"  same keys                : {same_keys}")
            print(
                "  center max abs error     : "
                f"{errors['center']:.12g}"
            )
            print(
                "  parcel max abs error     : "
                f"{errors['parcel']:.12g}"
            )
            print(
                "  boundary increase errors : "
                f"{boundary_violation_rows}"
            )
            print(
                "  all-pixel increase errors: "
                f"{all_violation_rows}"
            )
            print(
                "  changed boundary rows    : "
                f"{changed_boundary_rows:,}"
            )
            print(
                "  changed all-pixel rows   : "
                f"{changed_all_rows:,}"
            )

    unit_summary = pd.DataFrame(summary_rows).sort_values(
        ["year", "region", "boundary_weight"]
    ).reset_index(drop=True)

    macro_metrics = [
        "center",
        "boundary",
        "all_pixel",
        "parcel",
        "BBI",
        "PPD_region_abs",
        "PPD_mean_parcel_abs",
        "PPD_signed_mean",
        "BFAC_rate_ratio",
    ]

    macro_summary = (
        unit_summary
        .groupby("boundary_weight", as_index=False)[macro_metrics]
        .mean()
    )

    counts = (
        unit_summary
        .groupby("boundary_weight", as_index=False)
        .agg(
            year_region_units=("experiment_id", "nunique"),
            n_parcels_sum=("n_parcels", "sum"),
        )
    )

    macro_summary = counts.merge(
        macro_summary,
        on="boundary_weight",
        how="inner",
    )
    macro_summary.insert(0, "aggregation", "macro_year_region_mean")
    macro_summary.insert(2, "k", K)
    macro_summary.insert(3, "tau", TAU)
    macro_summary.insert(4, "boundary_mode", BOUNDARY_MODE)

    audit_table = pd.DataFrame(audit_units).sort_values(
        ["year", "region"]
    ).reset_index(drop=True)

    save_dataframe_npy(
        unit_summary,
        OUTPUT_DIR / "wb_ablation_year_region_summary.npy",
    )
    unit_summary.to_csv(
        OUTPUT_DIR / "wb_ablation_year_region_summary.csv",
        index=False,
        encoding="utf-8-sig",
    )

    save_dataframe_npy(
        macro_summary,
        OUTPUT_DIR / "wb_ablation_overall_macro_summary.npy",
    )
    macro_summary.to_csv(
        OUTPUT_DIR / "wb_ablation_overall_macro_summary.csv",
        index=False,
        encoding="utf-8-sig",
    )

    save_dataframe_npy(
        audit_table,
        OUTPUT_DIR / "wb_ablation_unit_audit.npy",
    )
    audit_table.to_csv(
        OUTPUT_DIR / "wb_ablation_unit_audit.csv",
        index=False,
        encoding="utf-8-sig",
    )

    audit_json = {
        "status": "passed",
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "years": list(YEARS),
        "regions": list(REGIONS),
        "weights": list(WEIGHTS),
        "k": K,
        "tau": TAU,
        "boundary_mode": BOUNDARY_MODE,
        "units": len(audit_units),
        "result_files": len(summary_rows),
        "all_same_keys": bool(audit_table["same_parcel_keys"].all()),
        "max_center_abs_error": float(
            audit_table["center_max_abs_error"].max()
        ),
        "max_parcel_abs_error": float(
            audit_table["parcel_max_abs_error"].max()
        ),
        "boundary_increase_violation_rows": int(
            audit_table["boundary_increase_violation_rows"].sum()
        ),
        "all_pixel_increase_violation_rows": int(
            audit_table["all_pixel_increase_violation_rows"].sum()
        ),
    }

    (OUTPUT_DIR / "wb_ablation_audit.json").write_text(
        json.dumps(audit_json, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print("\n" + "=" * 120)
    print("WB-ABLATION OVERALL MACRO SUMMARY")
    print("=" * 120)
    print(macro_summary.to_string(index=False))

    print("\n" + "=" * 120)
    print("WB-ABLATION INDEPENDENT AUDIT PASSED")
    print("=" * 120)
    print(f"Output directory: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
