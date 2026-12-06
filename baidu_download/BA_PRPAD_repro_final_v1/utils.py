# -*- coding: utf-8 -*-
"""Shared utilities for the top-journal Sen4AgriNet / AI4Boundaries pipeline."""

import os
import numpy as np
import pandas as pd


def ensure_dir(path: str) -> str:
    os.makedirs(path, exist_ok=True)
    return path


def get_time_cols(df: pd.DataFrame):
    """Return sorted t1, t2, ..., tN columns."""
    time_cols = [c for c in df.columns if isinstance(c, str) and c.startswith("t") and c[1:].isdigit()]
    return sorted(time_cols, key=lambda x: int(x.replace("t", "")))


def safe_divide(a, b):
    if b is None or pd.isna(b) or b == 0:
        return np.nan
    return a / b


def safe_filename(name: str) -> str:
    return (
        str(name)
        .replace("\\", "_")
        .replace("/", "_")
        .replace(":", "_")
        .replace("*", "_")
        .replace("?", "_")
        .replace('"', "_")
        .replace("<", "_")
        .replace(">", "_")
        .replace("|", "_")
    )


def calc_continuous_anomaly_segments(anomaly_array):
    """Return number of continuous True segments and maximum segment length."""
    segment_count = 0
    max_segment_length = 0
    current_length = 0

    for v in anomaly_array:
        if bool(v):
            current_length += 1
        else:
            if current_length > 0:
                segment_count += 1
                max_segment_length = max(max_segment_length, current_length)
            current_length = 0

    if current_length > 0:
        segment_count += 1
        max_segment_length = max(max_segment_length, current_length)

    return segment_count, max_segment_length


def add_experiment_columns(df: pd.DataFrame, year: str, region: str) -> pd.DataFrame:
    df = df.copy()
    df["year"] = str(year)
    df["region"] = str(region)
    df["experiment_id"] = f"{year}_{region}"
    return df


def to_float_df(df: pd.DataFrame, cols):
    out = df.copy()
    out[cols] = out[cols].apply(pd.to_numeric, errors="coerce")
    return out


def write_text(path: str, text: str):
    ensure_dir(os.path.dirname(path))
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)
