# -*- coding: utf-8 -*-
"""
stage6_additional_baselines.py

新增两个顶刊补强对比模型：
1) ParcelMeanSTD：普通地块级 mean/std baseline
2) IForestTime：按作物类别、按时间点的 Isolation Forest baseline

设计目标：
- 尽量复用已有 pixel/parcel timeseries CSV，不重新从 .nc 提取 NDVI；
- 输出格式尽量对齐原 stage6：
  pixel_anomaly_records.csv
  pixel_anomaly_summary_by_parcel.csv
  pixel_anomaly_summary_by_time.csv
  parcel_anomaly_records.csv
  parcel_anomaly_summary.csv
  pixel_vs_parcel_anomaly_comparison.csv
  experiment_summary.txt

使用方式：
python stage6_additional_baselines.py --experiment_dir "E:\\sy\\yaogan\\project\\output_topjournal1\\2020_TDG" --method both

如果你的 CSV 文件名不同，脚本会自动在 experiment_dir 下递归搜索包含关键词的文件。
"""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from npy_table_io import find_tables, read_table, save_dataframe_npy

try:
    from sklearn.ensemble import IsolationForest
    SKLEARN_AVAILABLE = True
except Exception:
    SKLEARN_AVAILABLE = False


# =========================================================
# 可调默认参数
# =========================================================
DEFAULT_K = 2.0
DEFAULT_TAU = 0.40
DEFAULT_IFOREST_CONTAMINATION = 0.10
DEFAULT_RANDOM_STATE = 42
MIN_REFERENCE_PARCELS = 5
EPS = 1e-6

# A parcel is unique only within its source NetCDF patch.
# Never use parcel_id alone because IDs can repeat across patches.
PARCEL_KEYS = ["year", "region", "experiment_id", "file", "parcel_id"]
PARCEL_CROP_KEYS = PARCEL_KEYS + ["crop_id"]

# 自动识别时序列：t1, t2 ... 或纯数字列
TIME_COL_PREFIXES = ("t", "T")

# 自动搜索文件关键词
PIXEL_TS_KEYWORDS = [
    "pixel_timeseries",
    "pixel_time_series",
    "all_pixel_timeseries",
    "parcel_all_timeseries",
]
CENTER_TS_KEYWORDS = [
    "parcel_center_timeseries",
    "center_timeseries",
    "center_pixel_timeseries",
]
BOUNDARY_TS_KEYWORDS = [
    "parcel_boundary_timeseries",
    "boundary_timeseries",
    "boundary_pixel_timeseries",
]
ALL_TS_KEYWORDS = [
    "parcel_all_timeseries",
    "all_timeseries",
    "pixel_timeseries",
]
METADATA_KEYWORDS = [
    "filtered_parcel_metadata",
    "parcel_metadata",
    "raw_parcel_metadata",
    "metadata",
]


# =========================================================
# 基础工具函数
# =========================================================
def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def normalize_name(s: str) -> str:
    return str(s).lower().replace("-", "_").replace(" ", "_")


def find_first_table(root: Path, keywords: Sequence[str], exclude_dirs: Sequence[str] = ("20_additional_baselines", "21_extended_method_comparison")) -> Optional[Path]:
    """Find the best matching NPY table, with legacy CSV fallback."""
    if not root.exists():
        return None
    candidates = []
    norm_keywords = [normalize_name(k) for k in keywords]
    for path in find_tables(root, norm_keywords):
        parts_norm = [normalize_name(x) for x in path.parts]
        if any(ex in parts_norm for ex in exclude_dirs):
            continue
        candidates.append(path)
    if not candidates:
        return None
    def score(path: Path) -> Tuple[int, int, int]:
        name = normalize_name(path.name)
        hit_count = sum(k in name for k in norm_keywords)
        return (0 if path.suffix.lower() == ".npy" else 1, -hit_count, len(path.parts))
    candidates.sort(key=score)
    return candidates[0]


def read_table_safely(path: Path) -> pd.DataFrame:
    if path.suffix.lower() == ".npy":
        return read_table(path)
    for enc in ("utf-8-sig", "utf-8", "gbk", "gb18030"):
        try:
            return pd.read_csv(path, encoding=enc)
        except UnicodeDecodeError:
            continue
    return pd.read_csv(path)


def infer_time_cols(df: pd.DataFrame) -> List[str]:
    cols: List[str] = []
    for c in df.columns:
        cs = str(c)
        if cs.startswith(TIME_COL_PREFIXES):
            tail = cs[1:]
            if tail.isdigit():
                cols.append(c)
        elif cs.isdigit():
            cols.append(c)
    # 按时间顺序排序
    def key(c: str) -> int:
        cs = str(c)
        if cs.startswith(TIME_COL_PREFIXES):
            return int(cs[1:])
        if cs.isdigit():
            return int(cs)
        return 10**9
    return sorted(cols, key=key)


def pick_col(df: pd.DataFrame, candidates: Sequence[str], required: bool = False, default: Optional[str] = None) -> Optional[str]:
    norm_map = {normalize_name(c): c for c in df.columns}
    for cand in candidates:
        key = normalize_name(cand)
        if key in norm_map:
            return norm_map[key]
    # 模糊包含
    for cand in candidates:
        key = normalize_name(cand)
        for nc, c in norm_map.items():
            if key in nc:
                return c
    if required:
        raise ValueError(f"无法在表格中找到字段：{candidates}，现有字段：{list(df.columns)[:30]}")
    return default


def standardize_timeseries_df(
    df: pd.DataFrame,
    source_name: str,
    default_year: str = "",
    default_region: str = "",
    default_experiment_id: str = "",
) -> Tuple[pd.DataFrame, List[str], Dict[str, str]]:
    """Standardize schema while preserving the full parcel identity.

    The required unique key is:
    year + region + experiment_id + file + parcel_id.
    Using parcel_id alone silently merges different parcels from different
    NetCDF patches, so a source file column is mandatory in this workflow.
    """
    df = df.copy()
    time_cols = infer_time_cols(df)
    if not time_cols:
        raise ValueError(f"{source_name} 未识别到时间列，期望 t1,t2,... 或 1,2,...")

    parcel_col = pick_col(df, ["parcel_id", "parcel", "field_id", "id"], required=True)
    crop_col = pick_col(df, ["crop", "crop_id", "crop_label", "label", "class", "class_id", "crop_type"], required=False)
    file_col = pick_col(df, ["file", "filename", "source_file", "nc_file", "patch_file"], required=False)
    year_col = pick_col(df, ["year"], required=False)
    region_col = pick_col(df, ["region"], required=False)
    experiment_col = pick_col(df, ["experiment_id", "experiment"], required=False)
    pixel_type_col = pick_col(df, ["pixel_type", "zone", "region_type", "area_type"], required=False)
    x_col = pick_col(df, ["x", "col", "lon", "longitude"], required=False)
    y_col = pick_col(df, ["y", "row", "lat", "latitude"], required=False)

    if crop_col is None:
        df["crop_id"] = 0
        crop_col = "crop_id"

    if parcel_col != "parcel_id":
        df["parcel_id"] = df[parcel_col]
    if crop_col != "crop_id":
        df["crop_id"] = df[crop_col]

    if file_col is None:
        raise ValueError(
            f"{source_name} 缺少 file/filename/source_file 字段。"
            "不能只按 parcel_id 汇总，否则不同 patch 的同号地块会被错误合并。"
        )
    if file_col != "file":
        df["file"] = df[file_col]

    if year_col is None:
        df["year"] = str(default_year)
    elif year_col != "year":
        df["year"] = df[year_col]

    if region_col is None:
        df["region"] = str(default_region)
    elif region_col != "region":
        df["region"] = df[region_col]

    if experiment_col is None:
        fallback = default_experiment_id or f"{default_year}_{default_region}"
        df["experiment_id"] = str(fallback)
    elif experiment_col != "experiment_id":
        df["experiment_id"] = df[experiment_col]

    if pixel_type_col is None:
        df["pixel_type"] = "unknown"
        pixel_type_col = "pixel_type"

    # Stable dtypes for grouping and merging.
    for col in ("year", "region", "experiment_id", "file"):
        df[col] = df[col].astype(str)
    df["parcel_id"] = pd.to_numeric(df["parcel_id"], errors="raise").astype(np.int64)

    colmap = {
        "parcel_id": "parcel_id",
        "crop_id": "crop_id",
        "file": "file",
        "year": "year",
        "region": "region",
        "experiment_id": "experiment_id",
        "pixel_type": pixel_type_col,
        "x": x_col or "",
        "y": y_col or "",
    }
    return df, time_cols, colmap


def load_required_tables(experiment_dir: Path) -> Dict[str, object]:
    """Find center/boundary/all tables and preserve full parcel keys."""
    center_path = find_first_table(experiment_dir, CENTER_TS_KEYWORDS)
    boundary_path = find_first_table(experiment_dir, BOUNDARY_TS_KEYWORDS)
    all_path = find_first_table(experiment_dir, ALL_TS_KEYWORDS)
    meta_path = find_first_table(experiment_dir, METADATA_KEYWORDS)

    if center_path is None:
        raise FileNotFoundError(f"未找到 center timeseries 表：{experiment_dir}")
    if all_path is None:
        raise FileNotFoundError(f"未找到 all timeseries 表：{experiment_dir}")

    parts = experiment_dir.name.split("_", 1)
    default_year = parts[0] if len(parts) == 2 else ""
    default_region = parts[1] if len(parts) == 2 else ""
    default_experiment_id = experiment_dir.name

    center_df, center_time_cols, _ = standardize_timeseries_df(
        read_table_safely(center_path), str(center_path),
        default_year, default_region, default_experiment_id,
    )
    all_df, all_time_cols, _ = standardize_timeseries_df(
        read_table_safely(all_path), str(all_path),
        default_year, default_region, default_experiment_id,
    )

    if boundary_path is not None:
        boundary_df, boundary_time_cols, _ = standardize_timeseries_df(
            read_table_safely(boundary_path), str(boundary_path),
            default_year, default_region, default_experiment_id,
        )
    else:
        pt_col = pick_col(all_df, ["pixel_type", "zone", "region_type"], required=False)
        if pt_col and all_df[pt_col].astype(str).str.lower().str.contains("boundary|edge").any():
            boundary_df = all_df[all_df[pt_col].astype(str).str.lower().str.contains("boundary|edge")].copy()
            boundary_time_cols = all_time_cols
        else:
            boundary_df = pd.DataFrame(columns=all_df.columns)
            boundary_time_cols = all_time_cols

    time_cols = [c for c in center_time_cols if c in set(all_time_cols)]
    if not time_cols:
        raise ValueError("center 和 all 的时间列没有交集。")

    # Ensure one row per true parcel in every Stage-4 table.
    for table_name, table in (("center", center_df), ("boundary", boundary_df), ("all", all_df)):
        if table.empty:
            continue
        dup = int(table.duplicated(PARCEL_KEYS, keep=False).sum())
        if dup:
            raise ValueError(
                f"{table_name} timeseries 中发现 {dup} 行重复完整地块键：{PARCEL_KEYS}。"
                "请先检查 Stage 4 输出，不能静默合并。"
            )

    meta_df = read_table_safely(meta_path) if meta_path is not None else pd.DataFrame()

    return {
        "center_df": center_df,
        "boundary_df": boundary_df,
        "all_df": all_df,
        "meta_df": meta_df,
        "time_cols": time_cols,
        "paths": {
            "center": str(center_path),
            "boundary": str(boundary_path) if boundary_path else "",
            "all": str(all_path),
            "meta": str(meta_path) if meta_path else "",
        },
    }


def robust_numeric(s: pd.Series) -> pd.Series:
    return pd.to_numeric(s, errors="coerce")


def _entity_tuple_from_row(row: pd.Series) -> Tuple[object, ...]:
    return tuple(row[col] for col in PARCEL_KEYS)


def build_reference_stats(
    center_df: pd.DataFrame,
    time_cols: Sequence[str],
    stat: str = "meanstd",
    leave_one_out: bool = True,
) -> Dict[Tuple[object, ...], Tuple[float, float, int]]:
    """Build same-crop leave-one-out references using the full parcel key."""
    rows = center_df[PARCEL_CROP_KEYS + list(time_cols)].copy()
    for c in time_cols:
        rows[c] = robust_numeric(rows[c])

    ref: Dict[Tuple[object, ...], Tuple[float, float, int]] = {}

    for crop_id, crop_df in rows.groupby("crop_id", sort=False):
        parcel_keys_df = crop_df[PARCEL_KEYS].drop_duplicates()
        entity_keys = [tuple(x) for x in parcel_keys_df.itertuples(index=False, name=None)]
        for t in time_cols:
            vals_by_parcel = crop_df.groupby(PARCEL_KEYS, dropna=False, sort=False)[t].median()
            all_vals = vals_by_parcel.dropna()
            if len(all_vals) == 0:
                continue
            for entity_key in entity_keys:
                if leave_one_out:
                    ref_vals = all_vals.drop(labels=[entity_key], errors="ignore")
                else:
                    ref_vals = all_vals
                if len(ref_vals) < MIN_REFERENCE_PARCELS:
                    ref_vals = all_vals
                if len(ref_vals) == 0:
                    loc, scale, n_ref = np.nan, np.nan, 0
                else:
                    loc = float(ref_vals.mean())
                    scale = float(ref_vals.std(ddof=1)) if len(ref_vals) > 1 else float(ref_vals.std(ddof=0))
                    n_ref = int(len(ref_vals))
                    if not np.isfinite(scale) or scale < EPS:
                        scale = EPS
                ref[(crop_id, t, *entity_key)] = (loc, scale, n_ref)
    return ref


def long_predict_meanstd(
    df: pd.DataFrame,
    time_cols: Sequence[str],
    ref_stats: Dict[Tuple[object, ...], Tuple[float, float, int]],
    k: float,
    zone_name: str,
) -> pd.DataFrame:
    """Predict a parcel-zone curve while retaining its full source identity."""
    records: List[dict] = []
    x_col = pick_col(df, ["x", "col", "lon", "longitude"], required=False)
    y_col = pick_col(df, ["y", "row", "lat", "latitude"], required=False)

    for idx, row in df.iterrows():
        crop_id = row["crop_id"]
        entity_key = _entity_tuple_from_row(row)
        x = row[x_col] if x_col else np.nan
        y = row[y_col] if y_col else np.nan
        identity = {col: row[col] for col in PARCEL_KEYS}
        for ti, t in enumerate(time_cols, start=1):
            val = pd.to_numeric(row[t], errors="coerce")
            loc, scale, n_ref = ref_stats.get((crop_id, t, *entity_key), (np.nan, np.nan, 0))
            if pd.isna(val) or pd.isna(loc) or pd.isna(scale):
                is_anom = np.nan
                score = np.nan
            else:
                score = abs(float(val) - loc) / max(scale, EPS)
                is_anom = int(score > k)
            records.append({
                **identity,
                "crop_id": crop_id,
                "source_row_index": idx,
                "x": x,
                "y": y,
                "time": t,
                "time_index": ti,
                "zone": zone_name,
                "ndvi": val,
                "reference_mean": loc,
                "reference_std": scale,
                "n_reference": n_ref,
                "anomaly_score": score,
                "is_anomaly": is_anom,
            })
    return pd.DataFrame.from_records(records)


def summarize_pixel_records(
    pixel_records: pd.DataFrame,
    tau: float,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Create summaries without ever collapsing parcels from different files."""
    valid = pixel_records.dropna(subset=["is_anomaly"]).copy()
    if valid.empty:
        empty = pd.DataFrame()
        return empty, empty, empty, empty

    by_parcel_zone = (
        valid.groupby(PARCEL_CROP_KEYS + ["zone"], dropna=False, sort=False)["is_anomaly"]
        .agg(["mean", "sum", "count"])
        .reset_index()
        .rename(columns={"mean": "anomaly_rate", "sum": "anomaly_count", "count": "valid_count"})
    )

    rate_wide = by_parcel_zone.pivot_table(
        index=PARCEL_CROP_KEYS, columns="zone", values="anomaly_rate", aggfunc="first"
    ).reset_index()
    rate_wide.columns.name = None
    for z in ["center", "boundary", "all"]:
        if z not in rate_wide.columns:
            rate_wide[z] = np.nan
    rate_wide = rate_wide.rename(columns={
        "center": "center_anomaly_rate",
        "boundary": "boundary_anomaly_rate",
        "all": "all_pixel_anomaly_rate",
    })
    rate_wide["BBI"] = rate_wide["boundary_anomaly_rate"] - rate_wide["center_anomaly_rate"]

    center = valid[valid["zone"] == "center"].copy()
    if center.empty:
        center = valid.copy()

    parcel_time_vote = (
        center.groupby(PARCEL_CROP_KEYS + ["time", "time_index"], dropna=False, sort=False)["is_anomaly"]
        .mean()
        .reset_index()
        .rename(columns={"is_anomaly": "center_pixel_anomaly_fraction"})
    )
    parcel_time_vote["is_parcel_anomaly"] = (
        parcel_time_vote["center_pixel_anomaly_fraction"] >= tau
    ).astype(int)

    parcel_summary = (
        parcel_time_vote.groupby(PARCEL_CROP_KEYS, dropna=False, sort=False)["is_parcel_anomaly"]
        .agg(["mean", "sum", "count"])
        .reset_index()
        .rename(columns={
            "mean": "parcel_anomaly_rate",
            "sum": "parcel_anomaly_count",
            "count": "valid_time_count",
        })
    )

    comparison = rate_wide.merge(parcel_summary, on=PARCEL_CROP_KEYS, how="left", validate="one_to_one")
    comparison["PPD_signed"] = comparison["all_pixel_anomaly_rate"] - comparison["parcel_anomaly_rate"]
    comparison["PPD_abs"] = comparison["PPD_signed"].abs()

    by_time = (
        valid.groupby(["time", "time_index", "zone"], dropna=False, sort=False)["is_anomaly"]
        .agg(["mean", "sum", "count"])
        .reset_index()
        .rename(columns={"mean": "anomaly_rate", "sum": "anomaly_count", "count": "valid_count"})
    )

    return comparison, by_time, parcel_time_vote, parcel_summary


def write_summary_txt(
    out_dir: Path,
    method_name: str,
    params: Dict[str, object],
    paths: Dict[str, str],
    comparison: pd.DataFrame,
) -> None:
    if comparison.empty:
        n_parcels = 0
    else:
        n_parcels = int(comparison[PARCEL_KEYS].drop_duplicates().shape[0])
    center = float(comparison["center_anomaly_rate"].mean()) if "center_anomaly_rate" in comparison else np.nan
    boundary = float(comparison["boundary_anomaly_rate"].mean()) if "boundary_anomaly_rate" in comparison else np.nan
    all_pixel = float(comparison["all_pixel_anomaly_rate"].mean()) if "all_pixel_anomaly_rate" in comparison else np.nan
    parcel = float(comparison["parcel_anomaly_rate"].mean()) if "parcel_anomaly_rate" in comparison else np.nan
    summary = {
        "method": method_name,
        "params": params,
        "input_paths": paths,
        "parcel_key_columns": PARCEL_KEYS,
        "n_rows": int(len(comparison)),
        "n_parcels": n_parcels,
        "mean_center_anomaly_rate": center,
        "mean_boundary_anomaly_rate": boundary,
        "mean_all_pixel_anomaly_rate": all_pixel,
        "mean_parcel_anomaly_rate": parcel,
        "mean_BBI": boundary - center if np.isfinite(boundary) and np.isfinite(center) else np.nan,
        "PPD_region_abs": abs(all_pixel - parcel) if np.isfinite(all_pixel) and np.isfinite(parcel) else np.nan,
        "PPD_mean_parcel_abs": float(comparison["PPD_abs"].mean()) if "PPD_abs" in comparison else np.nan,
        "PPD_signed_mean": float(comparison["PPD_signed"].mean()) if "PPD_signed" in comparison else np.nan,
        "BFAC_rate_ratio": boundary / all_pixel if np.isfinite(boundary) and np.isfinite(all_pixel) and all_pixel != 0 else np.nan,
    }
    with open(out_dir / "experiment_summary.txt", "w", encoding="utf-8") as f:
        f.write(json.dumps(summary, ensure_ascii=False, indent=2))


# =========================================================
# 方法 1：ParcelMeanSTD
# =========================================================
def run_parcel_meanstd(
    experiment_dir: Path,
    output_dir: Optional[Path] = None,
    k: float = DEFAULT_K,
    tau: float = DEFAULT_TAU,
) -> Path:
    tables = load_required_tables(experiment_dir)
    center_df: pd.DataFrame = tables["center_df"]  # type: ignore
    boundary_df: pd.DataFrame = tables["boundary_df"]  # type: ignore
    all_df: pd.DataFrame = tables["all_df"]  # type: ignore
    time_cols: List[str] = tables["time_cols"]  # type: ignore

    if output_dir is None:
        output_dir = experiment_dir / f"06_extra_parcel_meanstd_k{str(k).replace('.', 'p')}_tau{str(tau).replace('.', 'p')}"
    ensure_dir(output_dir)

    print(f"[ParcelMeanSTD] experiment_dir={experiment_dir}")
    print(f"[ParcelMeanSTD] output_dir={output_dir}")
    print(f"[ParcelMeanSTD] time_cols={len(time_cols)}")

    ref_stats = build_reference_stats(center_df, time_cols, stat="meanstd", leave_one_out=True)

    records = []
    records.append(long_predict_meanstd(center_df, time_cols, ref_stats, k=k, zone_name="center"))
    if not boundary_df.empty:
        records.append(long_predict_meanstd(boundary_df, time_cols, ref_stats, k=k, zone_name="boundary"))
    records.append(long_predict_meanstd(all_df, time_cols, ref_stats, k=k, zone_name="all"))
    pixel_records = pd.concat(records, ignore_index=True)

    comparison, by_time, parcel_records, parcel_summary = summarize_pixel_records(pixel_records, tau=tau)

    save_dataframe_npy(pixel_records, output_dir / "pixel_anomaly_records.npy")
    save_dataframe_npy(comparison, output_dir / "pixel_anomaly_summary_by_parcel.npy")
    save_dataframe_npy(by_time, output_dir / "pixel_anomaly_summary_by_time.npy")
    save_dataframe_npy(parcel_records, output_dir / "parcel_anomaly_records.npy")
    save_dataframe_npy(parcel_summary, output_dir / "parcel_anomaly_summary.npy")
    save_dataframe_npy(comparison, output_dir / "pixel_vs_parcel_anomaly_comparison.npy")

    write_summary_txt(
        output_dir,
        "ParcelMeanSTD",
        {"k": k, "tau": tau, "reference": "same_crop_core_leave_one_out", "stat": "mean/std"},
        tables["paths"],  # type: ignore
        comparison,
    )
    print(f"[ParcelMeanSTD] done: {output_dir}")
    return output_dir


# =========================================================
# 方法 2：IForestTime
# =========================================================
def fit_iforest_models(
    center_df: pd.DataFrame,
    time_cols: Sequence[str],
    contamination: float,
    random_state: int,
) -> Tuple[Dict[Tuple[object, str], IsolationForest], pd.DataFrame]:
    if not SKLEARN_AVAILABLE:
        raise ImportError("未安装 scikit-learn。请先运行：conda install scikit-learn")

    models: Dict[Tuple[object, str], IsolationForest] = {}
    summary_records: List[dict] = []

    rows = center_df[["crop_id"] + list(time_cols)].copy()
    for c in time_cols:
        rows[c] = robust_numeric(rows[c])

    for crop_id, crop_df in rows.groupby("crop_id"):
        for t in time_cols:
            vals = crop_df[[t]].dropna().values.astype(float)
            n = len(vals)
            if n < MIN_REFERENCE_PARCELS:
                summary_records.append({
                    "crop_id": crop_id,
                    "time": t,
                    "n_train": n,
                    "status": "skip_too_few_samples",
                })
                continue
            model = IsolationForest(
                n_estimators=100,
                contamination=contamination,
                random_state=random_state,
                n_jobs=1,
            )
            model.fit(vals)
            models[(crop_id, t)] = model
            summary_records.append({
                "crop_id": crop_id,
                "time": t,
                "n_train": n,
                "status": "ok",
            })
    return models, pd.DataFrame(summary_records)


def long_predict_iforest(
    df: pd.DataFrame,
    time_cols: Sequence[str],
    models: Dict[Tuple[object, str], IsolationForest],
    zone_name: str,
) -> pd.DataFrame:
    records: List[dict] = []
    x_col = pick_col(df, ["x", "col", "lon", "longitude"], required=False)
    y_col = pick_col(df, ["y", "row", "lat", "latitude"], required=False)

    for idx, row in df.iterrows():
        crop_id = row["crop_id"]
        identity = {col: row[col] for col in PARCEL_KEYS}
        x = row[x_col] if x_col else np.nan
        y = row[y_col] if y_col else np.nan
        for ti, t in enumerate(time_cols, start=1):
            val = pd.to_numeric(row[t], errors="coerce")
            model = models.get((crop_id, t))
            if model is None or pd.isna(val):
                pred = np.nan
                is_anom = np.nan
                score = np.nan
            else:
                arr = np.array([[float(val)]], dtype=float)
                pred = int(model.predict(arr)[0])
                is_anom = int(pred == -1)
                score = float(-model.score_samples(arr)[0])
            records.append({
                **identity,
                "crop_id": crop_id,
                "source_row_index": idx,
                "x": x,
                "y": y,
                "time": t,
                "time_index": ti,
                "zone": zone_name,
                "ndvi": val,
                "iforest_pred": pred,
                "anomaly_score": score,
                "is_anomaly": is_anom,
            })
    return pd.DataFrame.from_records(records)


def run_iforest_time(
    experiment_dir: Path,
    output_dir: Optional[Path] = None,
    contamination: float = DEFAULT_IFOREST_CONTAMINATION,
    tau: float = DEFAULT_TAU,
    random_state: int = DEFAULT_RANDOM_STATE,
) -> Path:
    tables = load_required_tables(experiment_dir)
    center_df: pd.DataFrame = tables["center_df"]  # type: ignore
    boundary_df: pd.DataFrame = tables["boundary_df"]  # type: ignore
    all_df: pd.DataFrame = tables["all_df"]  # type: ignore
    time_cols: List[str] = tables["time_cols"]  # type: ignore

    if output_dir is None:
        output_dir = experiment_dir / f"06_extra_iforest_time_contam{str(contamination).replace('.', 'p')}_tau{str(tau).replace('.', 'p')}"
    ensure_dir(output_dir)

    print(f"[IForestTime] experiment_dir={experiment_dir}")
    print(f"[IForestTime] output_dir={output_dir}")
    print(f"[IForestTime] time_cols={len(time_cols)}")

    models, model_summary = fit_iforest_models(center_df, time_cols, contamination=contamination, random_state=random_state)
    save_dataframe_npy(model_summary, output_dir / "iforest_model_summary_by_crop_time.npy")

    records = []
    records.append(long_predict_iforest(center_df, time_cols, models, zone_name="center"))
    if not boundary_df.empty:
        records.append(long_predict_iforest(boundary_df, time_cols, models, zone_name="boundary"))
    records.append(long_predict_iforest(all_df, time_cols, models, zone_name="all"))
    pixel_records = pd.concat(records, ignore_index=True)

    comparison, by_time, parcel_records, parcel_summary = summarize_pixel_records(pixel_records, tau=tau)

    save_dataframe_npy(pixel_records, output_dir / "pixel_anomaly_records.npy")
    save_dataframe_npy(comparison, output_dir / "pixel_anomaly_summary_by_parcel.npy")
    save_dataframe_npy(by_time, output_dir / "pixel_anomaly_summary_by_time.npy")
    save_dataframe_npy(parcel_records, output_dir / "parcel_anomaly_records.npy")
    save_dataframe_npy(parcel_summary, output_dir / "parcel_anomaly_summary.npy")
    save_dataframe_npy(comparison, output_dir / "pixel_vs_parcel_anomaly_comparison.npy")

    write_summary_txt(
        output_dir,
        "IForestTime",
        {"contamination": contamination, "tau": tau, "reference": "same_crop_core_by_time", "random_state": random_state},
        tables["paths"],  # type: ignore
        comparison,
    )
    print(f"[IForestTime] done: {output_dir}")
    return output_dir


# =========================================================
# CLI
# =========================================================
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run additional baselines: ParcelMeanSTD and IForestTime")
    parser.add_argument("--experiment_dir", type=str, required=True, help="单个 year_region 实验目录，例如 output_topjournal1/2020_TDG")
    parser.add_argument("--method", type=str, default="both", choices=["parcel_meanstd", "iforest_time", "both"])
    parser.add_argument("--k", type=float, default=DEFAULT_K)
    parser.add_argument("--tau", type=float, default=DEFAULT_TAU)
    parser.add_argument("--contamination", type=float, default=DEFAULT_IFOREST_CONTAMINATION)
    parser.add_argument("--random_state", type=int, default=DEFAULT_RANDOM_STATE)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    experiment_dir = Path(args.experiment_dir)
    if args.method in ("parcel_meanstd", "both"):
        run_parcel_meanstd(experiment_dir=experiment_dir, k=args.k, tau=args.tau)
    if args.method in ("iforest_time", "both"):
        run_iforest_time(
            experiment_dir=experiment_dir,
            contamination=args.contamination,
            tau=args.tau,
            random_state=args.random_state,
        )


if __name__ == "__main__":
    main()
