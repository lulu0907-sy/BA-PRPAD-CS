# -*- coding: utf-8 -*-
"""Fast, pickle-free NumPy table I/O for BA-PRPAD.

Tables are stored as NumPy structured arrays in ``.npy`` files.  String
columns use fixed-width Unicode dtypes, so files can be loaded with
``allow_pickle=False`` and optionally memory-mapped.

The helper intentionally preserves table column names and numeric values.  It
changes storage only; it does not change any anomaly-detection algorithm.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
import pandas as pd
from pandas.api.types import (
    is_bool_dtype,
    is_datetime64_any_dtype,
    is_float_dtype,
    is_integer_dtype,
    is_numeric_dtype,
)


def npy_path(path: str | os.PathLike[str]) -> Path:
    """Return ``path`` with a ``.npy`` suffix."""
    p = Path(path)
    return p if p.suffix.lower() == ".npy" else p.with_suffix(".npy")


def _unicode_dtype(series: pd.Series) -> np.dtype:
    values = series.fillna("").astype(str)
    if len(values) == 0:
        max_len = 1
    else:
        max_len = max(1, int(values.str.len().max()))
    return np.dtype(f"<U{max_len}")


def dataframe_to_structured(df: pd.DataFrame) -> np.ndarray:
    """Convert a DataFrame to a pickle-free structured ndarray."""
    fields: list[tuple[str, np.dtype]] = []
    normalized: dict[str, np.ndarray] = {}

    for column in df.columns:
        name = str(column)
        series = df[column]

        if is_datetime64_any_dtype(series.dtype):
            # Store datetimes as nanosecond integers. NaT becomes int64 min.
            arr = series.to_numpy(dtype="datetime64[ns]").astype(np.int64)
            dtype = np.dtype("<i8")
        elif is_bool_dtype(series.dtype):
            if series.isna().any():
                # -1 missing, 0 false, 1 true.
                arr = series.map({False: 0, True: 1}).fillna(-1).to_numpy(dtype=np.int8)
                dtype = np.dtype("i1")
            else:
                arr = series.to_numpy(dtype=np.bool_, copy=False)
                dtype = np.dtype("?")
        elif is_integer_dtype(series.dtype) and not series.isna().any():
            arr = series.to_numpy(copy=False)
            # Use a stable little-endian integer dtype.
            dtype = np.dtype(arr.dtype).newbyteorder("<")
            arr = arr.astype(dtype, copy=False)
        elif is_float_dtype(series.dtype):
            arr = pd.to_numeric(series, errors="coerce").to_numpy(copy=False)
            dtype = np.dtype(arr.dtype).newbyteorder("<")
            arr = arr.astype(dtype, copy=False)
        elif is_numeric_dtype(series.dtype):
            # Other numeric/nullable integer columns with missing values are
            # represented as float64 to preserve NaN.
            arr = pd.to_numeric(series, errors="coerce").to_numpy(dtype=np.float64)
            dtype = np.dtype("<f8")
        else:
            dtype = _unicode_dtype(series)
            arr = series.fillna("").astype(str).to_numpy(dtype=dtype)

        fields.append((name, dtype))
        normalized[name] = arr

    result = np.empty(len(df), dtype=np.dtype(fields))
    for name, _dtype in fields:
        result[name] = normalized[name]
    return result


def save_dataframe_npy(
    df: pd.DataFrame,
    path: str | os.PathLike[str],
    *,
    create_parent: bool = True,
) -> str:
    """Atomically save a DataFrame as a structured ``.npy`` table."""
    target = npy_path(path)
    if create_parent:
        target.parent.mkdir(parents=True, exist_ok=True)

    array = dataframe_to_structured(df)
    tmp = target.with_name(target.name + ".tmp")
    with tmp.open("wb") as handle:
        np.save(handle, array, allow_pickle=False)
    os.replace(tmp, target)
    return str(target)


def load_structured_npy(
    path: str | os.PathLike[str],
    *,
    mmap_mode: str | None = "r",
) -> np.ndarray:
    """Load a structured NPY table, optionally with memory mapping."""
    target = npy_path(path)
    if not target.exists():
        raise FileNotFoundError(target)
    array = np.load(target, allow_pickle=False, mmap_mode=mmap_mode)
    if array.dtype.names is None:
        raise ValueError(f"Expected a structured NPY table: {target}")
    return array


def load_dataframe_npy(
    path: str | os.PathLike[str],
    *,
    columns: Sequence[str] | None = None,
    mmap_mode: str | None = "r",
) -> pd.DataFrame:
    """Load a structured NPY table as a DataFrame."""
    array = load_structured_npy(path, mmap_mode=mmap_mode)
    names = list(array.dtype.names or ())
    if columns is not None:
        missing = [c for c in columns if c not in names]
        if missing:
            raise KeyError(f"Missing columns in {npy_path(path)}: {missing}")
        array = array[list(columns)]
    return pd.DataFrame.from_records(array)


def resolve_table_path(path: str | os.PathLike[str]) -> Path:
    """Prefer NPY; fall back to a legacy CSV when present."""
    p = Path(path)
    candidates = []
    if p.suffix.lower() == ".npy":
        candidates = [p, p.with_suffix(".csv")]
    elif p.suffix.lower() == ".csv":
        candidates = [p.with_suffix(".npy"), p]
    else:
        candidates = [p.with_suffix(".npy"), p.with_suffix(".csv"), p]
    for candidate in candidates:
        if candidate.exists() and candidate.stat().st_size > 0:
            return candidate
    # Return the preferred path for an informative error message.
    return candidates[0]


def read_table(
    path: str | os.PathLike[str],
    *,
    columns: Sequence[str] | None = None,
    mmap_mode: str | None = "r",
) -> pd.DataFrame:
    """Read an NPY table, with read-only CSV compatibility for old results."""
    resolved = resolve_table_path(path)
    if not resolved.exists():
        raise FileNotFoundError(resolved)
    if resolved.suffix.lower() == ".npy":
        return load_dataframe_npy(resolved, columns=columns, mmap_mode=mmap_mode)
    return pd.read_csv(resolved, usecols=list(columns) if columns is not None else None)


def table_exists(path: str | os.PathLike[str]) -> bool:
    resolved = resolve_table_path(path)
    return resolved.exists() and resolved.stat().st_size > 0


def find_tables(root: str | os.PathLike[str], patterns: Iterable[str]) -> list[Path]:
    """Find NPY/CSV tables whose filenames contain any normalized pattern."""
    root_path = Path(root)
    normalized = [str(p).lower().replace("-", "_").replace(" ", "_") for p in patterns]
    found: list[Path] = []
    for suffix in ("*.npy", "*.csv"):
        for path in root_path.rglob(suffix):
            name = path.name.lower().replace("-", "_").replace(" ", "_")
            if any(pattern in name for pattern in normalized):
                found.append(path)
    # Prefer NPY and shallower paths.
    found.sort(key=lambda p: (0 if p.suffix.lower() == ".npy" else 1, len(p.parts), p.name))
    return found
