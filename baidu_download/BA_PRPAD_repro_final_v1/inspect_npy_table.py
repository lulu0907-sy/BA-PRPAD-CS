# -*- coding: utf-8 -*-
"""Inspect a BA-PRPAD structured NPY table from the command line."""

from __future__ import annotations

import argparse
from pathlib import Path

from npy_table_io import read_table


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("path", type=Path)
    parser.add_argument("--head", type=int, default=5)
    args = parser.parse_args()

    df = read_table(args.path)
    print("Path:", args.path)
    print("Shape:", df.shape)
    print("Columns:", list(df.columns))
    print(df.head(args.head).to_string(index=False))


if __name__ == "__main__":
    main()
