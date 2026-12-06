# -*- coding: utf-8 -*-
"""
plot_ai4b_filtered_results.py

AI4Boundaries filtered 结果专用绘图脚本。

运行：
    python plot_ai4b_filtered_results.py

输入：
    <OUTPUT_ROOT>/11_ai4boundaries_filtered_min0p05ha/
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from config import OUTPUT_ROOT
from utils import ensure_dir


MIN_AREA_HA = 0.05


def tag(x):
    return str(float(x)).replace(".", "p")


def main():
    ai4_dir = os.path.join(OUTPUT_ROOT, f"11_ai4boundaries_filtered_min{tag(MIN_AREA_HA)}ha")
    fig_dir = ensure_dir(os.path.join(ai4_dir, "figures"))

    parcel_csv = os.path.join(ai4_dir, "ai4b_parcel_boundary_statistics_filtered.csv")
    pert_csv = os.path.join(ai4_dir, "ai4b_boundary_perturbation_summary_filtered.csv")
    area_bin_csv = os.path.join(ai4_dir, "ai4b_boundary_ratio_area_bin_summary.csv")

    if os.path.exists(parcel_csv):
        df = pd.read_csv(parcel_csv)

        plt.figure(figsize=(8, 5))
        plt.hist(df["boundary_ratio_10m"].dropna(), bins=50)
        plt.xlabel("Boundary ratio at 10m")
        plt.ylabel("Parcel count")
        plt.title(f"AI4Boundaries: Boundary ratio distribution (area >= {MIN_AREA_HA} ha)")
        plt.tight_layout()
        plt.savefig(os.path.join(fig_dir, "boundary_ratio_10m_hist_filtered_v2.png"), dpi=300)
        plt.close()

        plt.figure(figsize=(8, 5))
        plt.scatter(df["area_ha"], df["boundary_ratio_10m"], s=3, alpha=0.25)
        plt.xscale("log")
        plt.xlabel("Parcel area (ha, log scale)")
        plt.ylabel("Boundary ratio at 10m")
        plt.title(f"AI4Boundaries: Area vs boundary ratio (area >= {MIN_AREA_HA} ha)")
        plt.tight_layout()
        plt.savefig(os.path.join(fig_dir, "area_vs_boundary_ratio_10m_filtered_v2.png"), dpi=300)
        plt.close()

    if os.path.exists(area_bin_csv):
        area_bin = pd.read_csv(area_bin_csv)
        plt.figure(figsize=(9, 5))
        x = np.arange(len(area_bin))
        plt.bar(x, area_bin["mean_boundary_ratio_10m"])
        plt.xticks(x, area_bin["area_bin_ha"].astype(str), rotation=35, ha="right")
        plt.xlabel("Parcel area bin (ha)")
        plt.ylabel("Mean boundary ratio at 10m")
        plt.title("Boundary ratio decreases with parcel area")
        plt.tight_layout()
        plt.savefig(os.path.join(fig_dir, "boundary_ratio_by_area_bin_v2.png"), dpi=300)
        plt.close()

    if os.path.exists(pert_csv):
        pert = pd.read_csv(pert_csv)
        pert = pert[pert["perturbation_type"] != "original"].copy()

        for metric in ["median_iou", "median_changed_area_ratio", "median_core_stable_ratio", "median_edge_changed_ratio"]:
            if metric not in pert.columns:
                continue
            plt.figure(figsize=(9, 5))
            x = np.arange(len(pert))
            plt.bar(x, pert[metric])
            plt.xticks(x, pert["perturbation_type"].astype(str), rotation=35, ha="right")
            plt.ylabel(metric)
            plt.title(f"AI4Boundaries perturbation: {metric}")
            plt.tight_layout()
            plt.savefig(os.path.join(fig_dir, f"perturbation_{metric}.png"), dpi=300)
            plt.close()

    print("Saved AI4B filtered figures to:", fig_dir)


if __name__ == "__main__":
    main()
