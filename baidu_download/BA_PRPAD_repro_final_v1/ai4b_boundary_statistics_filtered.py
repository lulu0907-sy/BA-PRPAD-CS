# -*- coding: utf-8 -*-
"""
ai4b_boundary_statistics_filtered.py

AI4Boundaries 边界形态统计（论文正式版，带面积过滤）。

为什么修改：
1. 原始 AI4Boundaries 中存在大量极小 polygon / 几何碎片；
2. 这些极小地块会导致 boundary_ratio_10m 大量等于 1；
3. 正式论文中需要过滤过小斑块，使 boundary ratio 统计更稳定、更可信。

输出目录：
    <OUTPUT_ROOT>/11_ai4boundaries_filtered_min0p05ha/

输出文件：
    ai4b_parcel_boundary_statistics_filtered.csv
    ai4b_sampling_grid_statistics_filtered.csv
    ai4b_boundary_ratio_overall_summary.csv
    ai4b_boundary_ratio_area_bin_summary.csv
    figures/
        boundary_ratio_10m_hist_filtered.png
        area_vs_boundary_ratio_10m_filtered.png
        boundary_ratio_by_area_bin.png
"""

import os
import numpy as np
import pandas as pd
import geopandas as gpd
import fiona
import matplotlib.pyplot as plt

from config import AI4B_PARCEL_GPKG, AI4B_SAMPLING_GPKG, OUTPUT_ROOT
from utils import ensure_dir


# =========================================================
# 1. 参数设置
# =========================================================
TARGET_CRS = "EPSG:3035"

# 推荐论文正式版用 0.05 ha。
# 0.05 ha = 500 m2，大致可去掉大量微小碎片，同时保留小农田。
MIN_AREA_HA = 0.05
MIN_AREA_M2 = MIN_AREA_HA * 10000.0

# 如果数据太大，可以设成 500000 或 100000 快速测试；
# 正式论文建议 None，使用全部过滤后地块。
MAX_PARCELS = None

BOUNDARY_WIDTHS = [10, 20, 30]


def tag(x):
    return str(float(x)).replace(".", "p")


def read_first_layer(gpkg_path):
    layers = fiona.listlayers(gpkg_path)
    if len(layers) == 0:
        raise RuntimeError(f"No layers found in {gpkg_path}")
    print(os.path.basename(gpkg_path), "layers:", layers)
    return gpd.read_file(gpkg_path, layer=layers[0])


def clean_project_gdf(gdf, target_crs=TARGET_CRS):
    if gdf.crs is None:
        raise ValueError("GeoDataFrame has no CRS. Please check the GPKG metadata.")
    if gdf.crs.is_geographic:
        gdf = gdf.to_crs(target_crs)
    gdf = gdf[gdf.geometry.notna()].copy()
    gdf["geometry"] = gdf.geometry.buffer(0)
    gdf = gdf[~gdf.geometry.is_empty].copy().reset_index(drop=True)
    return gdf


def add_boundary_ratio(gdf, width_m):
    eroded = gdf.geometry.buffer(-width_m)
    eroded_area = eroded.area
    eroded_area = eroded_area.where(eroded_area > 0, 0)

    boundary_area = gdf["area_m2"] - eroded_area
    boundary_area = boundary_area.where(boundary_area >= 0, gdf["area_m2"])

    gdf[f"core_area_{int(width_m)}m"] = eroded_area
    gdf[f"boundary_area_{int(width_m)}m"] = boundary_area
    gdf[f"core_ratio_{int(width_m)}m"] = eroded_area / gdf["area_m2"].replace(0, np.nan)
    gdf[f"boundary_ratio_{int(width_m)}m"] = boundary_area / gdf["area_m2"].replace(0, np.nan)

    return gdf


def summarize_series(s):
    s = pd.to_numeric(s, errors="coerce").dropna()
    if len(s) == 0:
        return {
            "count": 0,
            "mean": np.nan,
            "median": np.nan,
            "std": np.nan,
            "q10": np.nan,
            "q25": np.nan,
            "q75": np.nan,
            "q90": np.nan,
        }

    return {
        "count": int(len(s)),
        "mean": float(s.mean()),
        "median": float(s.median()),
        "std": float(s.std()),
        "q10": float(s.quantile(0.10)),
        "q25": float(s.quantile(0.25)),
        "q75": float(s.quantile(0.75)),
        "q90": float(s.quantile(0.90)),
    }


def main(max_parcels=MAX_PARCELS):
    output_dir = ensure_dir(
        os.path.join(OUTPUT_ROOT, f"11_ai4boundaries_filtered_min{tag(MIN_AREA_HA)}ha")
    )
    fig_dir = ensure_dir(os.path.join(output_dir, "figures"))

    print("=" * 100)
    print("AI4Boundaries boundary morphology statistics - filtered version")
    print(f"MIN_AREA_HA = {MIN_AREA_HA}")
    print(f"MIN_AREA_M2 = {MIN_AREA_M2}")
    print("=" * 100)

    parcels = read_first_layer(AI4B_PARCEL_GPKG)
    sampling = read_first_layer(AI4B_SAMPLING_GPKG)

    parcels = clean_project_gdf(parcels)
    sampling = clean_project_gdf(sampling)

    if sampling.crs != parcels.crs:
        sampling = sampling.to_crs(parcels.crs)

    parcels["ai4b_parcel_id"] = np.arange(len(parcels))
    parcels["area_m2"] = parcels.geometry.area
    parcels["area_ha"] = parcels["area_m2"] / 10000.0
    parcels["perimeter_m"] = parcels.geometry.length
    parcels["perimeter_area_ratio"] = parcels["perimeter_m"] / parcels["area_m2"].replace(0, np.nan)

    raw_count = len(parcels)
    parcels = parcels[
        (parcels["area_m2"] >= MIN_AREA_M2) &
        (parcels["perimeter_m"] > 0)
    ].copy().reset_index(drop=True)
    filtered_count = len(parcels)

    print(f"Raw parcel count: {raw_count}")
    print(f"Filtered parcel count: {filtered_count}")
    print(f"Removed parcel count: {raw_count - filtered_count}")
    print(f"Retained ratio: {filtered_count / raw_count:.4f}")

    if max_parcels is not None and len(parcels) > max_parcels:
        parcels = parcels.sample(n=max_parcels, random_state=42).reset_index(drop=True)
        print(f"Sampled parcels for quick run: {len(parcels)}")

    for width in BOUNDARY_WIDTHS:
        print(f"Computing {width}m boundary ratios...")
        parcels = add_boundary_ratio(parcels, width)

    # spatial join by parcel centroid
    if "id" in sampling.columns:
        sample_id_col = "id"
    elif "gid" in sampling.columns:
        sample_id_col = "gid"
    else:
        sampling["sample_id"] = np.arange(len(sampling))
        sample_id_col = "sample_id"

    sampling_simple = sampling[[sample_id_col, "geometry"]].rename(columns={sample_id_col: "sample_id"})
    centroids = parcels.copy()
    centroids["geometry"] = centroids.geometry.centroid
    joined = gpd.sjoin(
        centroids[["ai4b_parcel_id", "geometry"]],
        sampling_simple,
        how="left",
        predicate="within",
    )
    parcels = parcels.merge(
        joined[["ai4b_parcel_id", "sample_id"]],
        on="ai4b_parcel_id",
        how="left",
    )

    keep_cols = [
        "ai4b_parcel_id",
        "sample_id",
        "area_m2",
        "area_ha",
        "perimeter_m",
        "perimeter_area_ratio",
        "boundary_ratio_10m",
        "boundary_ratio_20m",
        "boundary_ratio_30m",
        "core_ratio_10m",
        "core_ratio_20m",
        "core_ratio_30m",
    ]

    parcel_stats = pd.DataFrame(parcels[keep_cols])
    parcel_out = os.path.join(output_dir, "ai4b_parcel_boundary_statistics_filtered.csv")
    parcel_stats.to_csv(parcel_out, index=False, encoding="utf-8-sig")
    print("Saved:", parcel_out)

    # sample grid summary
    sample_stats = (
        parcel_stats.groupby("sample_id")
        .agg(
            parcel_count=("ai4b_parcel_id", "count"),
            mean_area_ha=("area_ha", "mean"),
            median_area_ha=("area_ha", "median"),
            mean_perimeter_area_ratio=("perimeter_area_ratio", "mean"),
            median_perimeter_area_ratio=("perimeter_area_ratio", "median"),
            mean_boundary_ratio_10m=("boundary_ratio_10m", "mean"),
            median_boundary_ratio_10m=("boundary_ratio_10m", "median"),
            mean_boundary_ratio_20m=("boundary_ratio_20m", "mean"),
            median_boundary_ratio_20m=("boundary_ratio_20m", "median"),
            mean_boundary_ratio_30m=("boundary_ratio_30m", "mean"),
            median_boundary_ratio_30m=("boundary_ratio_30m", "median"),
            mean_core_ratio_10m=("core_ratio_10m", "mean"),
            mean_core_ratio_20m=("core_ratio_20m", "mean"),
            mean_core_ratio_30m=("core_ratio_30m", "mean"),
        )
        .reset_index()
    )
    sample_out = os.path.join(output_dir, "ai4b_sampling_grid_statistics_filtered.csv")
    sample_stats.to_csv(sample_out, index=False, encoding="utf-8-sig")
    print("Saved:", sample_out)

    # overall summary
    rows = []
    for metric in [
        "area_ha",
        "perimeter_area_ratio",
        "boundary_ratio_10m",
        "boundary_ratio_20m",
        "boundary_ratio_30m",
        "core_ratio_10m",
        "core_ratio_20m",
        "core_ratio_30m",
    ]:
        item = summarize_series(parcel_stats[metric])
        item["metric"] = metric
        item["min_area_ha"] = MIN_AREA_HA
        item["raw_parcel_count"] = raw_count
        item["filtered_parcel_count"] = filtered_count
        rows.append(item)

    overall_summary = pd.DataFrame(rows)
    overall_out = os.path.join(output_dir, "ai4b_boundary_ratio_overall_summary.csv")
    overall_summary.to_csv(overall_out, index=False, encoding="utf-8-sig")
    print("Saved:", overall_out)

    # area bin summary
    bins = [0.05, 0.10, 0.20, 0.50, 1.0, 2.0, 5.0, 10.0, np.inf]
    labels = ["0.05-0.10", "0.10-0.20", "0.20-0.50", "0.50-1.0", "1.0-2.0", "2.0-5.0", "5.0-10.0", ">=10.0"]
    parcel_stats["area_bin_ha"] = pd.cut(parcel_stats["area_ha"], bins=bins, labels=labels, right=False)

    area_bin_summary = (
        parcel_stats.groupby("area_bin_ha", observed=False)
        .agg(
            parcel_count=("ai4b_parcel_id", "count"),
            mean_area_ha=("area_ha", "mean"),
            median_area_ha=("area_ha", "median"),
            mean_boundary_ratio_10m=("boundary_ratio_10m", "mean"),
            median_boundary_ratio_10m=("boundary_ratio_10m", "median"),
            q75_boundary_ratio_10m=("boundary_ratio_10m", lambda x: x.quantile(0.75)),
            mean_boundary_ratio_20m=("boundary_ratio_20m", "mean"),
            median_boundary_ratio_20m=("boundary_ratio_20m", "median"),
            mean_core_ratio_10m=("core_ratio_10m", "mean"),
            median_core_ratio_10m=("core_ratio_10m", "median"),
        )
        .reset_index()
    )
    area_bin_out = os.path.join(output_dir, "ai4b_boundary_ratio_area_bin_summary.csv")
    area_bin_summary.to_csv(area_bin_out, index=False, encoding="utf-8-sig")
    print("Saved:", area_bin_out)

    # Figures
    plt.figure(figsize=(8, 5))
    plt.hist(parcel_stats["boundary_ratio_10m"].dropna(), bins=50)
    plt.xlabel("Boundary ratio at 10m")
    plt.ylabel("Parcel count")
    plt.title(f"AI4Boundaries: Boundary Ratio Distribution at 10m (area >= {MIN_AREA_HA} ha)")
    plt.tight_layout()
    plt.savefig(os.path.join(fig_dir, "boundary_ratio_10m_hist_filtered.png"), dpi=300)
    plt.close()

    plt.figure(figsize=(8, 5))
    plt.scatter(parcel_stats["area_ha"], parcel_stats["boundary_ratio_10m"], s=3, alpha=0.25)
    plt.xscale("log")
    plt.xlabel("Parcel area (ha, log scale)")
    plt.ylabel("Boundary ratio at 10m")
    plt.title(f"AI4Boundaries: Parcel Area vs Boundary Ratio (area >= {MIN_AREA_HA} ha)")
    plt.tight_layout()
    plt.savefig(os.path.join(fig_dir, "area_vs_boundary_ratio_10m_filtered.png"), dpi=300)
    plt.close()

    plt.figure(figsize=(9, 5))
    x = np.arange(len(area_bin_summary))
    y = area_bin_summary["mean_boundary_ratio_10m"].astype(float)
    plt.bar(x, y)
    plt.xticks(x, area_bin_summary["area_bin_ha"].astype(str), rotation=35, ha="right")
    plt.xlabel("Parcel area bin (ha)")
    plt.ylabel("Mean boundary ratio at 10m")
    plt.title("AI4Boundaries: Boundary ratio by parcel area bin")
    plt.tight_layout()
    plt.savefig(os.path.join(fig_dir, "boundary_ratio_by_area_bin.png"), dpi=300)
    plt.close()

    print("\nOverall summary:")
    print(overall_summary)

    print("\nArea-bin summary:")
    print(area_bin_summary)

    return parcel_out, sample_out, overall_out, area_bin_out


if __name__ == "__main__":
    main(max_parcels=MAX_PARCELS)
