# -*- coding: utf-8 -*-

from pathlib import Path
import json

import numpy as np
import pandas as pd

from npy_table_io import read_table


ROOT = (
    Path("output_npy_v1")
    / "common_set_summary_2019-2020_TCG-TCF-TDG_6units"
)

EXPECTED_METHODS = {
    "MeanSTD",
    "MedianMAD",
    "ParcelMeanSTD",
    "IForestTime",
    "BA-PRPAD",
}

METRICS = [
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


def main() -> None:
    print("=" * 110)
    print("1. REQUIRED FILE CHECK")
    print("=" * 110)

    required_files = [
        "common_set_by_unit.npy",
        "common_set_exclusion_report.npy",
        "common_set_year_region_method_summary.npy",
        "common_set_year_macro_summary.npy",
        "common_set_overall_macro_summary.npy",
        "common_set_pooled_summary.npy",
        "common_set_parcel_manifest.npy",
        "common_set_audit.json",
    ]

    for name in required_files:
        path = ROOT / name
        print(f"{name}: exists={path.exists()}")
        assert path.exists(), f"Missing required file: {path}"

    by_unit = read_table(ROOT / "common_set_by_unit.npy")
    exclusion = read_table(ROOT / "common_set_exclusion_report.npy")
    regional = read_table(ROOT / "common_set_year_region_method_summary.npy")
    year_macro = read_table(ROOT / "common_set_year_macro_summary.npy")
    overall = read_table(ROOT / "common_set_overall_macro_summary.npy")
    pooled = read_table(ROOT / "common_set_pooled_summary.npy")
    manifest = read_table(ROOT / "common_set_parcel_manifest.npy")

    print("\n" + "=" * 110)
    print("2. TABLE SHAPES")
    print("=" * 110)

    print("by_unit   :", by_unit.shape)
    print("exclusion :", exclusion.shape)
    print("regional  :", regional.shape)
    print("year_macro:", year_macro.shape)
    print("overall   :", overall.shape)
    print("pooled    :", pooled.shape)
    print("manifest  :", manifest.shape)

    assert len(by_unit) == 6
    assert len(exclusion) == 30
    assert len(regional) == 30
    assert len(year_macro) == 10
    assert len(overall) == 5
    assert len(pooled) == 5
    assert len(manifest) == 131401

    actual_methods = set(regional["method"].astype(str))
    print("Methods:", sorted(actual_methods))
    assert actual_methods == EXPECTED_METHODS

    print("\n" + "=" * 110)
    print("3. FIVE-METHOD COUNT EQUALITY")
    print("=" * 110)

    count_check = (
        regional
        .groupby(["year", "region"], as_index=False)
        .agg(
            method_count=("method", "count"),
            distinct_counts=("n_parcels", "nunique"),
            min_n=("n_parcels", "min"),
            max_n=("n_parcels", "max"),
        )
    )

    print(count_check.to_string(index=False))

    assert (count_check["method_count"] == 5).all()
    assert (count_check["distinct_counts"] == 1).all()
    assert (count_check["min_n"] == count_check["max_n"]).all()

    print("\n" + "=" * 110)
    print("4. MANIFEST COUNT AND DUPLICATE CHECK")
    print("=" * 110)

    required_manifest_columns = [
        "year",
        "region",
        "file",
        "parcel_id",
        "parcel_uid",
    ]

    missing_manifest_columns = [
        column
        for column in required_manifest_columns
        if column not in manifest.columns
    ]

    print("Missing manifest columns:", missing_manifest_columns)
    assert not missing_manifest_columns

    duplicate_uid_rows = int(
        manifest["parcel_uid"]
        .astype(str)
        .duplicated(keep=False)
        .sum()
    )

    print("Duplicate parcel_uid rows:", duplicate_uid_rows)
    assert duplicate_uid_rows == 0

    manifest_counts = (
        manifest
        .groupby(["year", "region"], as_index=False)
        .size()
        .rename(columns={"size": "manifest_n"})
    )

    count_compare = (
        by_unit[["year", "region", "common_n_parcels"]]
        .merge(
            manifest_counts,
            on=["year", "region"],
            how="outer",
        )
    )

    count_compare["difference"] = (
        count_compare["manifest_n"]
        - count_compare["common_n_parcels"]
    )

    print(count_compare.to_string(index=False))

    assert (count_compare["difference"] == 0).all()
    assert int(by_unit["common_n_parcels"].sum()) == 131401

    print("\n" + "=" * 110)
    print("5. EXCLUSION ACCOUNTING")
    print("=" * 110)

    required_exclusion_columns = [
        "original_n_parcels",
        "valid_metric_n_parcels",
        "invalid_metric_n_parcels",
        "common_n_parcels",
        "excluded_from_valid_n_parcels",
        "excluded_n_parcels",
    ]

    missing_exclusion_columns = [
        column
        for column in required_exclusion_columns
        if column not in exclusion.columns
    ]

    print("Missing exclusion columns:", missing_exclusion_columns)
    assert not missing_exclusion_columns

    error_original = (
        exclusion["original_n_parcels"]
        - exclusion["valid_metric_n_parcels"]
        - exclusion["invalid_metric_n_parcels"]
    )

    error_valid = (
        exclusion["valid_metric_n_parcels"]
        - exclusion["common_n_parcels"]
        - exclusion["excluded_from_valid_n_parcels"]
    )

    error_total = (
        exclusion["original_n_parcels"]
        - exclusion["common_n_parcels"]
        - exclusion["excluded_n_parcels"]
    )

    original_max_error = int(error_original.abs().max())
    valid_max_error = int(error_valid.abs().max())
    total_max_error = int(error_total.abs().max())

    print("original accounting max error:", original_max_error)
    print("valid accounting max error   :", valid_max_error)
    print("total accounting max error   :", total_max_error)

    assert original_max_error == 0
    assert valid_max_error == 0
    assert total_max_error == 0

    print("\n" + "=" * 110)
    print("6. NUMERIC VALIDITY")
    print("=" * 110)

    for table_name, dataframe in [
        ("regional", regional),
        ("overall", overall),
        ("pooled", pooled),
    ]:
        print(f"\n[{table_name}]")

        for column in METRICS:
            assert column in dataframe.columns, (
                f"{table_name}: missing column {column}"
            )

            values = pd.to_numeric(
                dataframe[column],
                errors="coerce",
            ).to_numpy(dtype=float)

            nan_count = int(np.isnan(values).sum())
            inf_count = int(np.isinf(values).sum())

            print(
                f"{column}: "
                f"NaN={nan_count}, "
                f"Inf={inf_count}, "
                f"min={np.nanmin(values):.6f}, "
                f"max={np.nanmax(values):.6f}"
            )

            assert nan_count == 0
            assert inf_count == 0

    print("\n" + "=" * 110)
    print("7. YEAR-REGION FORMULA CHECK")
    print("=" * 110)

    center = regional["center"].to_numpy(dtype=float)
    boundary = regional["boundary"].to_numpy(dtype=float)
    all_pixel = regional["all_pixel"].to_numpy(dtype=float)
    parcel = regional["parcel"].to_numpy(dtype=float)

    saved_bbi = regional["BBI"].to_numpy(dtype=float)
    saved_ppd = regional["PPD_region_abs"].to_numpy(dtype=float)
    saved_signed = regional["PPD_signed_mean"].to_numpy(dtype=float)
    saved_bfac = regional["BFAC_rate_ratio"].to_numpy(dtype=float)

    expected_bbi = boundary - center
    expected_ppd = np.abs(all_pixel - parcel)
    expected_signed = all_pixel - parcel

    expected_bfac = np.divide(
        boundary,
        all_pixel,
        out=np.full_like(boundary, np.nan),
        where=all_pixel != 0,
    )

    bbi_error = float(np.max(np.abs(saved_bbi - expected_bbi)))
    ppd_error = float(np.max(np.abs(saved_ppd - expected_ppd)))
    signed_error = float(np.max(np.abs(saved_signed - expected_signed)))

    valid_bfac = (
        np.isfinite(expected_bfac)
        & np.isfinite(saved_bfac)
    )

    bfac_error = float(
        np.max(
            np.abs(
                saved_bfac[valid_bfac]
                - expected_bfac[valid_bfac]
            )
        )
    )

    print("BBI max error            :", bbi_error)
    print("PPD_region_abs max error :", ppd_error)
    print("PPD_signed max error     :", signed_error)
    print("BFAC max error           :", bfac_error)

    assert bbi_error < 1e-10
    assert ppd_error < 1e-10
    assert signed_error < 1e-10
    assert bfac_error < 1e-10

    print("\n" + "=" * 110)
    print("8. MACRO AGGREGATION CHECK")
    print("=" * 110)

    expected_overall = (
        regional
        .groupby("method", as_index=False)[METRICS]
        .mean()
    )

    macro_compare = overall.merge(
        expected_overall,
        on="method",
        how="left",
        suffixes=("_saved", "_expected"),
    )

    for metric in METRICS:
        saved = macro_compare[
            f"{metric}_saved"
        ].to_numpy(dtype=float)

        expected = macro_compare[
            f"{metric}_expected"
        ].to_numpy(dtype=float)

        error = float(np.max(np.abs(saved - expected)))

        print(f"{metric}: macro error={error:.12g}")
        assert error < 1e-10

    print("\n" + "=" * 110)
    print("9. AUDIT JSON CHECK")
    print("=" * 110)

    audit = json.loads(
        (ROOT / "common_set_audit.json").read_text(
            encoding="utf-8",
        )
    )

    print("Audit status:", audit.get("status"))
    print(
        "Common observations:",
        audit.get("common_parcel_year_region_observations"),
    )

    assert audit.get("status") == "passed"
    assert int(
        audit.get("common_parcel_year_region_observations")
    ) == 131401

    print("\n" + "=" * 110)
    print("COMMON-SET INDEPENDENT AUDIT PASSED")
    print("=" * 110)


if __name__ == "__main__":
    main()
