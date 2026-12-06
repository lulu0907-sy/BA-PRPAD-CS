# -*- coding: utf-8 -*-
"""Audit parcel identity, PPD columns, and unified BFAC after rerunning extras/summary."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from npy_table_io import read_table, table_exists
from pycharm_run import _method_paths, _normalize_result_columns, _parcel_key_columns

YEARS = ("2019", "2020")
REGIONS = ("TCG", "TCF", "TDG")


def main() -> None:
    print("=" * 118)
    print("Parcel-key audit: full key must be year + region + file + parcel_id")
    print("=" * 118)
    failed = False

    header = (
        f"{'unit':<10} {'method':<15} {'rows':>9} {'unique_full':>12} "
        f"{'dup_full':>9} {'unique_pid':>11} {'pid_collisions':>15} key"
    )
    print(header)
    print("-" * len(header))

    for year in YEARS:
        for region in REGIONS:
            for method, path in _method_paths(year, region).items():
                if not table_exists(path):
                    print(f"{year}_{region:<5} {method:<15} MISSING: {path}")
                    failed = True
                    continue
                df = _normalize_result_columns(read_table(path))
                keys = _parcel_key_columns(df)
                full_unique = int(df[keys].drop_duplicates().shape[0]) if keys else len(df)
                pid_unique = int(df["parcel_id"].nunique()) if "parcel_id" in df else len(df)
                dup_full = len(df) - full_unique
                collisions = full_unique - pid_unique
                print(
                    f"{year}_{region:<5} {method:<15} {len(df):>9,} {full_unique:>12,} "
                    f"{dup_full:>9,} {pid_unique:>11,} {collisions:>15,} {'+'.join(keys)}"
                )
                if dup_full != 0:
                    failed = True

    print("\nSummary schema audit")
    print("-" * 118)
    output_root = Path("output_npy_v1")
    candidates = sorted(output_root.glob("summary_2019-2020_*_6units"))
    if not candidates:
        print("[FAIL] No six-unit summary folder found.")
        failed = True
    else:
        summary_dir = candidates[-1]
        print("Summary:", summary_dir)
        for name in (
            "year_region_method_summary.npy",
            "year_macro_region_mean_summary.npy",
            "overall_macro_year_region_summary.npy",
            "pooled_parcel_summary.npy",
        ):
            path = summary_dir / name
            if not path.exists():
                print("[FAIL] Missing:", path)
                failed = True
                continue
            df = read_table(path)
            forbidden = [c for c in ("BFAC_existing_mean", "BFAC_boundary_over_all_rate") if c in df.columns]
            required = [c for c in ("PPD_region_abs", "PPD_mean_parcel_abs", "PPD_signed_mean", "BFAC_rate_ratio") if c not in df.columns]
            print(
                f"{name}: rows={len(df)}, "
                f"forbidden={forbidden or 'none'}, missing_required={required or 'none'}"
            )
            if forbidden or required:
                failed = True

    print("\n" + ("AUDIT FAILED" if failed else "AUDIT PASSED"))
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
