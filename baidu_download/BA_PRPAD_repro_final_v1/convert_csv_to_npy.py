# -*- coding: utf-8 -*-
"""Convert legacy BA-PRPAD CSV tables to pickle-free structured NPY files.

Usage in PyCharm terminal:
    python convert_csv_to_npy.py --root output_topjournal1

By default CSV files are retained. Add ``--delete-csv`` only after verifying the
NPY files.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from npy_table_io import save_dataframe_npy


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--delete-csv", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    csv_files = sorted(args.root.rglob("*.csv"))
    print("CSV files:", len(csv_files))
    converted = 0
    for index, csv_path in enumerate(csv_files, start=1):
        npy_path = csv_path.with_suffix(".npy")
        if npy_path.exists() and not args.overwrite:
            print("[SKIP]", npy_path)
            continue
        try:
            df = pd.read_csv(csv_path, low_memory=False)
            save_dataframe_npy(df, npy_path)
            # Validation: row count must match.
            import numpy as np
            arr = np.load(npy_path, allow_pickle=False, mmap_mode="r")
            if len(arr) != len(df):
                raise RuntimeError(
                    f"Row-count mismatch: CSV={len(df)}, NPY={len(arr)}"
                )
            converted += 1
            print(f"[{index}/{len(csv_files)}] {csv_path.name} -> {npy_path.name}")
            if args.delete_csv:
                csv_path.unlink()
        except Exception as exc:
            print("[FAILED]", csv_path, exc)
    print("Converted:", converted)


if __name__ == "__main__":
    main()
