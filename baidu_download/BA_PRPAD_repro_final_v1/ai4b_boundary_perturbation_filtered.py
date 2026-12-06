# -*- coding: utf-8 -*-
"""
ai4b_boundary_perturbation_filtered.py

AI4Boundaries 边界扰动分析（论文正式版，带面积过滤和鲁棒统计）。

为什么修改：
1. 原始 AI4B 存在大量极小 polygon；
2. dilate_10m / dilate_20m 会让极小地块的 changed_area_ratio 被无限放大；
3. 因此正式统计需要：
   - 面积过滤；
   - 同时输出 mean / median / quantile；
   - 主文优先使用 median_iou、median_changed_area_ratio、core_stable_ratio、edge_changed_ratio。

输出目录：
    <OUTPUT_ROOT>/11_ai4boundaries_filtered_min0p05ha/

输出文件：
    ai4b_boundary_perturbation_statistics_filtered.csv
    ai4b_boundary_perturbation_summary_filtered.csv
    ai4b_boundary_perturbation_area_bin_summary.csv
"""

import os
import numpy as np
import pandas as pd
import geopandas as gpd
import fiona
from shapely.affinity import translate

from config import AI4B_PARCEL_GPKG, OUTPUT_ROOT
from utils import ensure_dir


# =========================================================
# 1. 参数设置
# =========================================================
TARGET_CRS = "EPSG:3035"

MIN_AREA_HA = 0.05
MIN_AREA_M2 = MIN_AREA_HA * 10000.0

# 扰动分析建议先抽样 50000，速度更快且足够稳定；
# 若机器性能够，可以改成 None。
MAX_PARCELS = 50000

PERTURB_TYPES = [
    "original",
    "erode_10m", "erode_20m",
    "dilate_10m", "dilate_20m",
    "shift_x_10m", "shift_y_10m",
    "shift_x_20m", "shift_y_20m",
]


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


def safe_area(geom):
    if geom is None or geom.is_empty:
        return 0.0
    return float(geom.area)


def calc_iou(g1, g2):
    if g1 is None or g2 is None or g1.is_empty or g2.is_empty:
        return np.nan
    inter = safe_area(g1.intersection(g2))
    union = safe_area(g1.union(g2))
    if union == 0:
        return np.nan
    return inter / union


def perturb_geometry(geom, perturb_type):
    if geom is None or geom.is_empty:
        return geom
    if perturb_type == "original":
        return geom
    if perturb_type == "erode_10m":
        return geom.buffer(-10)
    if perturb_type == "erode_20m":
        return geom.buffer(-20)
    if perturb_type == "dilate_10m":
        return geom.buffer(10)
    if perturb_type == "dilate_20m":
        return geom.buffer(20)
    if perturb_type == "shift_x_10m":
        return translate(geom, xoff=10, yoff=0)
    if perturb_type == "shift_y_10m":
        return translate(geom, xoff=0, yoff=10)
    if perturb_type == "shift_x_20m":
        return translate(geom, xoff=20, yoff=0)
    if perturb_type == "shift_y_20m":
        return translate(geom, xoff=0, yoff=20)
    raise ValueError(f"Unknown perturb_type: {perturb_type}")


def q25(x):
    return pd.to_numeric(x, errors="coerce").quantile(0.25)


def q75(x):
    return pd.to_numeric(x, errors="coerce").quantile(0.75)


def q90(x):
    return pd.to_numeric(x, errors="coerce").quantile(0.90)


def main(max_parcels=MAX_PARCELS):
    output_dir = ensure_dir(
        os.path.join(OUTPUT_ROOT, f"11_ai4boundaries_filtered_min{tag(MIN_AREA_HA)}ha")
    )

    print("=" * 100)
    print("AI4Boundaries boundary perturbation - filtered version")
    print(f"MIN_AREA_HA = {MIN_AREA_HA}")
    print(f"MIN_AREA_M2 = {MIN_AREA_M2}")
    print(f"MAX_PARCELS = {max_parcels}")
    print("=" * 100)

    parcels = read_first_layer(AI4B_PARCEL_GPKG)
    parcels = clean_project_gdf(parcels)

    parcels["ai4b_parcel_id"] = np.arange(len(parcels))
    parcels["area_m2"] = parcels.geometry.area
    parcels["area_ha"] = parcels["area_m2"] / 10000.0

    raw_count = len(parcels)
    parcels = parcels[parcels["area_m2"] >= MIN_AREA_M2].copy().reset_index(drop=True)
    filtered_count = len(parcels)

    print(f"Raw parcel count: {raw_count}")
    print(f"Filtered parcel count: {filtered_count}")
    print(f"Removed parcel count: {raw_count - filtered_count}")
    print(f"Retained ratio: {filtered_count / raw_count:.4f}")

    if max_parcels is not None and len(parcels) > max_parcels:
        parcels = parcels.sample(n=max_parcels, random_state=42).reset_index(drop=True)

    print("Used parcels:", len(parcels))

    records = []
    for idx, row in parcels.iterrows():
        if (idx + 1) % 5000 == 0:
            print(f"Processing {idx + 1}/{len(parcels)}")

        parcel_id = int(row["ai4b_parcel_id"])
        geom = row.geometry
        area = float(row["area_m2"])
        area_ha = float(row["area_ha"])

        core_10m = geom.buffer(-10)
        core_10m_area = safe_area(core_10m)
        edge_10m = geom.difference(core_10m) if core_10m_area > 0 else geom
        edge_10m_area = safe_area(edge_10m)

        for ptype in PERTURB_TYPES:
            pgeom = perturb_geometry(geom, ptype)

            if pgeom is None or pgeom.is_empty:
                p_area = 0.0
                iou = 0.0
                changed_area_ratio = 1.0
                core_stable_ratio = 0.0 if core_10m_area > 0 else np.nan
                edge_changed_ratio = np.nan
            else:
                pgeom = pgeom.buffer(0)
                p_area = safe_area(pgeom)
                iou = calc_iou(geom, pgeom)

                inter_area = safe_area(geom.intersection(pgeom))
                changed_area = area + p_area - 2 * inter_area
                changed_area_ratio = changed_area / area if area > 0 else np.nan

                if core_10m_area > 0:
                    core_stable_ratio = safe_area(core_10m.intersection(pgeom)) / core_10m_area
                else:
                    core_stable_ratio = np.nan

                if edge_10m_area > 0:
                    edge_changed_ratio = safe_area(edge_10m.difference(pgeom)) / edge_10m_area
                else:
                    edge_changed_ratio = np.nan

            records.append({
                "ai4b_parcel_id": parcel_id,
                "area_m2": area,
                "area_ha": area_ha,
                "perturbation_type": ptype,
                "perturbed_area_m2": p_area,
                "mask_iou": iou,
                "changed_area_ratio": changed_area_ratio,
                "core_stable_ratio_10m": core_stable_ratio,
                "edge_changed_ratio_10m": edge_changed_ratio,
            })

    perturb_df = pd.DataFrame(records)

    # area bins for mechanism analysis
    bins = [0.05, 0.10, 0.20, 0.50, 1.0, 2.0, 5.0, 10.0, np.inf]
    labels = ["0.05-0.10", "0.10-0.20", "0.20-0.50", "0.50-1.0", "1.0-2.0", "2.0-5.0", "5.0-10.0", ">=10.0"]
    perturb_df["area_bin_ha"] = pd.cut(perturb_df["area_ha"], bins=bins, labels=labels, right=False)

    detail_out = os.path.join(output_dir, "ai4b_boundary_perturbation_statistics_filtered.csv")
    perturb_df.to_csv(detail_out, index=False, encoding="utf-8-sig")
    print("Saved:", detail_out)

    summary = (
        perturb_df.groupby("perturbation_type")
        .agg(
            parcel_count=("ai4b_parcel_id", "count"),

            mean_iou=("mask_iou", "mean"),
            median_iou=("mask_iou", "median"),
            q25_iou=("mask_iou", q25),
            q75_iou=("mask_iou", q75),

            mean_changed_area_ratio=("changed_area_ratio", "mean"),
            median_changed_area_ratio=("changed_area_ratio", "median"),
            q75_changed_area_ratio=("changed_area_ratio", q75),
            q90_changed_area_ratio=("changed_area_ratio", q90),

            mean_core_stable_ratio=("core_stable_ratio_10m", "mean"),
            median_core_stable_ratio=("core_stable_ratio_10m", "median"),
            q25_core_stable_ratio=("core_stable_ratio_10m", q25),

            mean_edge_changed_ratio=("edge_changed_ratio_10m", "mean"),
            median_edge_changed_ratio=("edge_changed_ratio_10m", "median"),
            q75_edge_changed_ratio=("edge_changed_ratio_10m", q75),
        )
        .reset_index()
    )

    summary_out = os.path.join(output_dir, "ai4b_boundary_perturbation_summary_filtered.csv")
    summary.to_csv(summary_out, index=False, encoding="utf-8-sig")
    print("Saved:", summary_out)

    area_bin_summary = (
        perturb_df.groupby(["perturbation_type", "area_bin_ha"], observed=False)
        .agg(
            parcel_count=("ai4b_parcel_id", "count"),
            median_iou=("mask_iou", "median"),
            median_changed_area_ratio=("changed_area_ratio", "median"),
            median_core_stable_ratio=("core_stable_ratio_10m", "median"),
            median_edge_changed_ratio=("edge_changed_ratio_10m", "median"),
        )
        .reset_index()
    )

    area_bin_out = os.path.join(output_dir, "ai4b_boundary_perturbation_area_bin_summary.csv")
    area_bin_summary.to_csv(area_bin_out, index=False, encoding="utf-8-sig")
    print("Saved:", area_bin_out)

    print("\nPerturbation summary:")
    print(summary)

    return detail_out, summary_out, area_bin_out


if __name__ == "__main__":
    main(max_parcels=MAX_PARCELS)
