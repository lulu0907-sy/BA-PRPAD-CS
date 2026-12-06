# -*- coding: utf-8 -*-
"""Quick local I/O benchmark using a chosen BA-PRPAD table."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import pandas as pd

from npy_table_io import read_table, save_dataframe_npy


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("csv", type=Path)
    args = parser.parse_args()
    npy = args.csv.with_suffix(".npy")

    start = time.perf_counter()
    df_csv = pd.read_csv(args.csv, low_memory=False)
    csv_read = time.perf_counter() - start

    start = time.perf_counter()
    save_dataframe_npy(df_csv, npy)
    npy_write = time.perf_counter() - start

    start = time.perf_counter()
    df_npy = read_table(npy)
    npy_read = time.perf_counter() - start

    print(f"CSV read : {csv_read:.3f} s")
    print(f"NPY write: {npy_write:.3f} s")
    print(f"NPY read : {npy_read:.3f} s")
    if npy_read > 0:
        print(f"Read speedup: {csv_read / npy_read:.2f}x")
    print("Rows equal:", len(df_csv) == len(df_npy))
    print("CSV MB:", args.csv.stat().st_size / 1024**2)
    print("NPY MB:", npy.stat().st_size / 1024**2)


if __name__ == "__main__":
    main()
