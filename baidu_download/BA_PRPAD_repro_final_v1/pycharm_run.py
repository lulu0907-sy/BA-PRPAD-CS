# -*- coding: utf-8 -*-
"""BA-PRPAD Windows/PyCharm complete NPY runner for Sen4AgriNet and AI4Boundaries.

This file is a generalized replacement for the former ``pycharm_run_2019.py``.
It supports:

1. Sen4AgriNet year-region experiments:
   2019/2020 x TCG/TCF/TDG.
2. AI4Boundaries boundary prevalence and perturbation experiments.
3. Dynamic summaries for any selected years and regions.

PyCharm usage
-------------
1. Edit only the USER SETTINGS block.
2. Keep the working directory at the project root.
3. Click the green Run button.

Important
---------
- Do not use the recovered ``run_all_experiments.py`` for the formal run.
- Stage 2 uses ``stage2_filtering_formal.py``.
- Stage 3 uses chunked NPY output via ``stage3_pixel_timeseries_streaming.py``.
- Main BA-PRPAD parameters are explicitly fixed at K=2.0, tau=0.40, wb=1.5.
"""

from __future__ import annotations

import gc
import os
import shutil
import subprocess
import sys
from contextlib import redirect_stderr, redirect_stdout
from datetime import datetime
from pathlib import Path
from typing import Iterable, TextIO

import numpy as np
import pandas as pd

from npy_table_io import read_table, save_dataframe_npy, table_exists

# =============================================================================
# USER SETTINGS: normally edit only this block
# =============================================================================

# Choose one data family:
#   "sen4agrinet"   -> run 2019/2020 x TCG/TCF/TDG experiments
#   "ai4boundaries" -> run AI4Boundaries mechanism validation
DATASET = "sen4agrinet"

# Sen4AgriNet tasks:
# verify, stage1, stage2, estimate, stage3, stage4, stage5,
# meanstd, medianmad, ba, main-methods, extras, summary,
# tau-sensitivity, wb-ablation, boundary-perturbation, extended-summary
#
# AI4Boundaries tasks:
# verify, statistics, perturbation, plot, all
TASK = "extended-summary"

# Select any available years and regions.
# Current 2019 run:
# YEARS = ("2019",)
# Later 2020 run:
# YEARS = ("2020",)
# Final six-unit run:
# YEARS = ("2019", "2020")
YEARS = ("2019","2020",)
REGIONS = ("TCG", "TCF", "TDG",)

DEEP_CHECK = False       # Sen4 verify: inspect every .nc file when True
ALLOW_LARGE = False     # Set True for Stage 3 only after running estimate
FORCE = False           # False skips existing non-empty outputs

# Formal main parameters.
K = 2.0
TAU = 0.40
CENTER_WEIGHT = 1.0
BOUNDARY_WEIGHT = 1.5
IFOREST_CONTAMINATION = 0.10
RANDOM_STATE = 42

# AI4Boundaries settings.
# Formal boundary-ratio statistics should normally use all filtered parcels.
AI4B_STATISTICS_MAX_PARCELS = None
# Perturbation is expensive; the archived formal setting uses 50,000 parcels.
AI4B_PERTURBATION_MAX_PARCELS = 50_000

# Extended experiment settings (orchestration only; no algorithm changes).
TAU_LIST = (0.10, 0.20, 0.30, 0.40, 0.50)
BOUNDARY_WEIGHT_LIST = (1.0, 1.5)
BOUNDARY_MODE_LIST = ("erode_1", "dilate_1", "shift_x_1", "shift_y_1")

# Project-local data/output paths. Junctions may point these folders elsewhere.
PROJECT_ROOT = Path(__file__).resolve().parent
DATA_ROOT = PROJECT_ROOT / "data" / "Sen4AgriNet"
OUTPUT_ROOT = PROJECT_ROOT / "output_npy_v1"
AI4B_DIR = PROJECT_ROOT / "data" / "AI4Boundaries"

# =============================================================================
# Environment used by config.py. Set before importing experiment modules.
# =============================================================================
os.environ["SEN4AGRINET_DATA_ROOT"] = str(DATA_ROOT)
os.environ["TOPJOURNAL_OUTPUT_ROOT"] = str(OUTPUT_ROOT)
os.environ["AI4B_DIR"] = str(AI4B_DIR)
os.environ.setdefault("PYTHONUNBUFFERED", "1")

VALID_YEARS = {"2019", "2020"}
VALID_REGIONS = {"TCG", "TCF", "TDG"}
SEN4_TASKS = {
    "verify", "stage1", "stage2", "estimate", "stage3", "stage4",
    "stage5", "meanstd", "medianmad", "ba", "main-methods",
    "extras", "summary", "tau-sensitivity", "wb-ablation",
    "boundary-perturbation", "extended-summary",
}
AI4B_TASKS = {"verify", "statistics", "perturbation", "plot", "all"}


class Tee:
    """Write output to both the PyCharm console and a UTF-8 log file."""

    def __init__(self, console: TextIO, log: TextIO) -> None:
        self.console = console
        self.log = log

    def write(self, text: str) -> int:
        self.console.write(text)
        self.console.flush()
        self.log.write(text)
        self.log.flush()
        return len(text)

    def flush(self) -> None:
        self.console.flush()
        self.log.flush()


def _normalize_years(values: Iterable[str]) -> list[str]:
    years = [str(v) for v in values]
    invalid = [v for v in years if v not in VALID_YEARS]
    if invalid:
        raise ValueError(f"Unsupported year(s): {invalid}; use 2019 and/or 2020")
    if len(set(years)) != len(years):
        raise ValueError(f"Duplicate years are not allowed: {years}")
    return years


def _normalize_regions(values: Iterable[str]) -> list[str]:
    regions = [str(v).upper() for v in values]
    invalid = [v for v in regions if v not in VALID_REGIONS]
    if invalid:
        raise ValueError(f"Unsupported region(s): {invalid}; use TCG/TCF/TDG")
    if len(set(regions)) != len(regions):
        raise ValueError(f"Duplicate regions are not allowed: {regions}")
    return regions


def validate_settings() -> tuple[list[str], list[str]]:
    dataset = DATASET.strip().lower()
    if dataset not in {"sen4agrinet", "ai4boundaries"}:
        raise ValueError("DATASET must be 'sen4agrinet' or 'ai4boundaries'")

    if dataset == "sen4agrinet" and TASK not in SEN4_TASKS:
        raise ValueError(
            f"Unsupported Sen4AgriNet TASK={TASK!r}; choices={sorted(SEN4_TASKS)}"
        )
    if dataset == "ai4boundaries" and TASK not in AI4B_TASKS:
        raise ValueError(
            f"Unsupported AI4Boundaries TASK={TASK!r}; choices={sorted(AI4B_TASKS)}"
        )

    years = _normalize_years(YEARS)
    regions = _normalize_regions(REGIONS)
    return years, regions


def _nonempty(path: Path) -> bool:
    return path.exists() and path.is_file() and path.stat().st_size > 0


# =============================================================================
# Sen4AgriNet execution
# =============================================================================

def _sen4_paths(year: str, region: str) -> tuple[str, str]:
    from config import ensure_dir, get_data_dir, get_experiment_dir

    data_dir = get_data_dir(year, region)
    experiment_dir = ensure_dir(get_experiment_dir(year, region))
    return data_dir, experiment_dir


def _already_done(year: str, region: str, task: str) -> bool:
    from stage6_ba_prpad import get_ba_prpad_output_dir

    _, experiment_dir = _sen4_paths(year, region)
    exp = Path(experiment_dir)
    checks: dict[str, list[Path]] = {
        "stage1": [
            exp / "01_statistics" / "raw_patch_metadata.npy",
            exp / "01_statistics" / "raw_parcel_metadata.npy",
        ],
        "stage2": [
            exp / "02_filtering" / "filtered_patch_metadata.npy",
            exp / "02_filtering" / "filtered_parcel_metadata.npy",
            exp / "02_filtering" / "filter_summary.npy",
            exp / "02_filtering" / "filter_manifest.json",
        ],
        "stage3": [
            exp / "03_pixel_timeseries" / "chunk_manifest.npy",
            exp / "03_pixel_timeseries" / "pixel_timeseries_report.txt",
        ],
        "stage4": [
            exp / "04_parcel_timeseries" / "parcel_timeseries_summary.npy",
        ],
        "stage5": [
            exp / "05_center_boundary" / "parcel_boundary_center_difference.npy",
        ],
        "meanstd": [
            exp / "06_anomaly_k2.0" / "pixel_vs_parcel_anomaly_comparison.npy",
        ],
        "medianmad": [
            exp / "06_prpad_mad_k2.0" / "pixel_vs_parcel_anomaly_comparison.npy",
        ],
        "extras": [
            exp / "06_extra_parcel_meanstd_k2p0_tau0p4"
            / "pixel_vs_parcel_anomaly_comparison.npy",
            exp / "06_extra_iforest_time_contam0p1_tau0p4"
            / "pixel_vs_parcel_anomaly_comparison.npy",
        ],
    }

    if task == "ba":
        ba_dir = Path(
            get_ba_prpad_output_dir(
                experiment_dir=experiment_dir,
                k=K,
                parcel_vote_tau=TAU,
                boundary_weight=BOUNDARY_WEIGHT,
                boundary_mode="original",
            )
        )
        return table_exists(ba_dir / "pixel_vs_parcel_anomaly_comparison.npy")

    if task == "main-methods":
        return all(
            _already_done(year, region, subtask)
            for subtask in ("meanstd", "medianmad", "ba")
        )

    paths = checks.get(task)
    return bool(paths) and all(_nonempty(path) for path in paths)


def verify_sen4_unit(year: str, region: str, deep: bool) -> None:
    from netCDF4 import Dataset

    data_dir, _ = _sen4_paths(year, region)
    root = Path(data_dir)
    files = sorted(root.glob("*.nc"))

    print("=" * 100)
    print(f"VERIFY {year}_{region}")
    print("Data directory:", root)
    print("NC count:", len(files))
    print(
        "Total size GB:",
        round(sum(path.stat().st_size for path in files) / 1024**3, 2),
    )
    if not files:
        raise FileNotFoundError(f"No .nc files found: {root}")

    targets = files if deep else files[:1]
    bad: list[tuple[str, str]] = []
    time_counts: set[int] = set()

    for index, path in enumerate(targets, start=1):
        try:
            with Dataset(path, "r") as ds:
                required = {
                    "B04": "B04",
                    "B08": "B08",
                    "parcels": "parcels",
                    "labels": "labels",
                }
                for group, variable in required.items():
                    if group not in ds.groups:
                        raise KeyError(f"missing group: {group}")
                    if variable not in ds.groups[group].variables:
                        raise KeyError(f"missing variable: {group}/{variable}")

                red_shape = ds.groups["B04"].variables["B04"].shape
                nir_shape = ds.groups["B08"].variables["B08"].shape
                parcel_shape = ds.groups["parcels"].variables["parcels"].shape
                label_shape = ds.groups["labels"].variables["labels"].shape

                if red_shape != nir_shape or len(red_shape) != 3:
                    raise ValueError(
                        f"B04/B08 shape mismatch: {red_shape} vs {nir_shape}"
                    )
                if parcel_shape != red_shape[-2:] or label_shape != parcel_shape:
                    raise ValueError(
                        "Spatial mismatch: "
                        f"B04={red_shape}, parcels={parcel_shape}, labels={label_shape}"
                    )

                time_counts.add(int(red_shape[0]))
                if index == 1:
                    print("Sample file:", path.name)
                    print("Groups:", list(ds.groups.keys()))
                    print("B04/B08 shape:", red_shape)
                    print("parcels/labels shape:", parcel_shape)
        except Exception as exc:
            bad.append((path.name, repr(exc)))

        if deep and (index % 100 == 0 or index == len(targets)):
            print(f"Checked {index}/{len(targets)}")

    print("Observed time counts:", sorted(time_counts))
    print("Bad file count:", len(bad))
    for item in bad[:30]:
        print(item)
    if bad:
        raise RuntimeError(f"{year}_{region} contains invalid NetCDF files")


def estimate_sen4_unit(year: str, region: str) -> None:
    _, experiment_dir = _sen4_paths(year, region)
    table_path = (
        Path(experiment_dir)
        / "02_filtering"
        / "filtered_parcel_metadata.npy"
    )
    if not table_exists(table_path):
        raise FileNotFoundError(f"Run stage2 first: {table_path}")

    df = read_table(table_path)
    rows = int(
        pd.to_numeric(df["parcel_size"], errors="coerce").fillna(0).sum()
    )
    time_series = pd.to_numeric(df["time_count"], errors="coerce").dropna()
    if time_series.empty:
        raise RuntimeError(f"Cannot determine time_count from {table_path}")
    max_time_count = int(time_series.max())

    disk = shutil.disk_usage(Path(experiment_dir).anchor or experiment_dir)
    # Structured NPY stores numeric values directly instead of decimal text.
    # The exact size varies with the fixed-width string fields in each patch.
    rough_low = rows * (180 + 4 * max_time_count) / 1024**3
    rough_high = rows * (260 + 8 * max_time_count) / 1024**3

    print("=" * 100)
    print(f"ESTIMATE {year}_{region}")
    print("Filtered parcels:", f"{len(df):,}")
    print("Expected pixel rows:", f"{rows:,}")
    print("Max time count:", max_time_count)
    print("Rough pixel NPY size:", f"{rough_low:.1f}-{rough_high:.1f} GB")
    print("Free disk:", f"{disk.free / 1024**3:.1f} GB")
    print(
        "IMPORTANT: Stage 3 streams to disk, but recovered Stages 4 and 6 "
        "read parcel-level NPY tables; Stage 3 remains patch-chunked."
    )


def _check_large(year: str, region: str) -> None:
    _, experiment_dir = _sen4_paths(year, region)
    table_path = (
        Path(experiment_dir)
        / "02_filtering"
        / "filtered_parcel_metadata.npy"
    )
    if not table_exists(table_path):
        raise FileNotFoundError(f"Run stage2 first: {table_path}")

    df = read_table(table_path, columns=["parcel_size"])
    rows = int(
        pd.to_numeric(df["parcel_size"], errors="coerce").fillna(0).sum()
    )
    if rows > 5_000_000 and not ALLOW_LARGE:
        raise RuntimeError(
            f"{year}_{region}: expected pixel rows={rows:,}. "
            "Run TASK='estimate', check RAM/disk, then set ALLOW_LARGE=True."
        )


def run_sen4_task(year: str, region: str, task: str) -> None:
    from config import get_experiment_dir
    from run_prpad_threshold_sensitivity_fast import run_prpad_multi_k_fast
    from stage1_statistics import run_statistics
    from stage2_filtering_formal import run_formal_filtering
    from stage3_pixel_timeseries_streaming import run_pixel_timeseries_streaming
    from stage4_parcel_timeseries import run_parcel_timeseries
    from stage5_center_boundary import run_center_boundary_analysis
    from stage6_anomaly_detection import run_anomaly_detection
    from stage6_ba_prpad import run_ba_prpad_detection

    data_dir, experiment_dir = _sen4_paths(year, region)
    print("\n" + "#" * 100)
    print(f"TASK={task} EXPERIMENT={year}_{region}")
    print("Data directory:", data_dir)
    print("Experiment directory:", experiment_dir)
    print("#" * 100)

    if task not in {"verify", "estimate"} and not FORCE:
        if _already_done(year, region, task):
            print(
                f"[SKIP] Existing non-empty outputs found for {task}. "
                "Set FORCE=True to recompute."
            )
            return

    if task == "stage1":
        run_statistics(year, region, data_dir, experiment_dir)
    elif task == "stage2":
        run_formal_filtering(year, region, experiment_dir)
    elif task == "estimate":
        estimate_sen4_unit(year, region)
    elif task == "stage3":
        _check_large(year, region)
        run_pixel_timeseries_streaming(
            year=year,
            region=region,
            data_dir=data_dir,
            experiment_dir=experiment_dir,
            boundary_mode="original",
            batch_rows=10_000,
        )
    elif task == "stage4":
        run_parcel_timeseries(
            year=year,
            region=region,
            experiment_dir=experiment_dir,
            boundary_mode="original",
            aggregation_methods=("mean", "median"),
        )
    elif task == "stage5":
        run_center_boundary_analysis(
            year=year,
            region=region,
            experiment_dir=experiment_dir,
            aggregation="mean",
            boundary_mode="original",
        )
    elif task == "meanstd":
        run_anomaly_detection(
            year=year,
            region=region,
            experiment_dir=experiment_dir,
            pixel_k=K,
            parcel_k=K,
            aggregation="mean",
            boundary_mode="original",
        )
    elif task == "medianmad":
        run_prpad_multi_k_fast(
            year=year,
            region=region,
            experiment_dir=experiment_dir,
            k_list=[K],
            boundary_mode="original",
            aggregation="mean",
        )
    elif task == "ba":
        run_ba_prpad_detection(
            year=year,
            region=region,
            experiment_dir=experiment_dir,
            k=K,
            parcel_vote_tau=TAU,
            center_weight=CENTER_WEIGHT,
            boundary_weight=BOUNDARY_WEIGHT,
            aggregation="median",
            boundary_mode="original",
        )
    elif task == "main-methods":
        for subtask in ("meanstd", "medianmad", "ba"):
            run_sen4_task(year, region, subtask)
            gc.collect()
    elif task == "extras":
        from stage6_additional_baselines import run_iforest_time, run_parcel_meanstd

        exp_path = Path(get_experiment_dir(year, region))
        run_parcel_meanstd(exp_path, k=K, tau=TAU)
        run_iforest_time(
            exp_path,
            contamination=IFOREST_CONTAMINATION,
            tau=TAU,
            random_state=RANDOM_STATE,
        )
    elif task == "tau-sensitivity":
        from stage6_ba_prpad import get_ba_prpad_output_dir
        for tau_value in TAU_LIST:
            output_dir = Path(get_ba_prpad_output_dir(
                experiment_dir=experiment_dir,
                k=K,
                parcel_vote_tau=float(tau_value),
                boundary_weight=BOUNDARY_WEIGHT,
                boundary_mode="original",
            ))
            output_file = output_dir / "pixel_vs_parcel_anomaly_comparison.npy"
            if not FORCE and table_exists(output_file):
                print(f"[SKIP] tau={tau_value}: {output_file}")
                continue
            run_ba_prpad_detection(
                year=year, region=region, experiment_dir=experiment_dir,
                k=K, parcel_vote_tau=float(tau_value),
                center_weight=CENTER_WEIGHT, boundary_weight=BOUNDARY_WEIGHT,
                aggregation="median", boundary_mode="original",
            )
            gc.collect()
    elif task == "wb-ablation":
        from stage6_ba_prpad import get_ba_prpad_output_dir
        for weight_value in BOUNDARY_WEIGHT_LIST:
            output_dir = Path(get_ba_prpad_output_dir(
                experiment_dir=experiment_dir,
                k=K, parcel_vote_tau=TAU,
                boundary_weight=float(weight_value), boundary_mode="original",
            ))
            output_file = output_dir / "pixel_vs_parcel_anomaly_comparison.npy"
            if not FORCE and table_exists(output_file):
                print(f"[SKIP] wb={weight_value}: {output_file}")
                continue
            run_ba_prpad_detection(
                year=year, region=region, experiment_dir=experiment_dir,
                k=K, parcel_vote_tau=TAU,
                center_weight=CENTER_WEIGHT, boundary_weight=float(weight_value),
                aggregation="median", boundary_mode="original",
            )
            gc.collect()
    elif task == "boundary-perturbation":
        from stage6_ba_prpad import get_ba_prpad_output_dir
        for mode in BOUNDARY_MODE_LIST:
            print(f"\n--- boundary mode: {mode} ---")
            pixel_dir = Path(experiment_dir) / f"03_pixel_timeseries_{mode}"
            parcel_dir = Path(experiment_dir) / f"04_parcel_timeseries_{mode}"
            diff_dir = Path(experiment_dir) / f"05_center_boundary_{mode}"
            ba_dir = Path(get_ba_prpad_output_dir(
                experiment_dir=experiment_dir, k=K, parcel_vote_tau=TAU,
                boundary_weight=BOUNDARY_WEIGHT, boundary_mode=mode,
            ))
            if FORCE or not table_exists(pixel_dir / "chunk_manifest.npy"):
                run_pixel_timeseries_streaming(
                    year=year, region=region, data_dir=data_dir,
                    experiment_dir=experiment_dir, boundary_mode=mode, batch_rows=10_000,
                )
            if FORCE or not table_exists(parcel_dir / "parcel_timeseries_summary.npy"):
                run_parcel_timeseries(
                    year=year, region=region, experiment_dir=experiment_dir,
                    boundary_mode=mode, aggregation_methods=("mean", "median"),
                )
            if FORCE or not table_exists(diff_dir / "parcel_boundary_center_difference.npy"):
                run_center_boundary_analysis(
                    year=year, region=region, experiment_dir=experiment_dir,
                    aggregation="mean", boundary_mode=mode,
                )
            if FORCE or not table_exists(ba_dir / "pixel_vs_parcel_anomaly_comparison.npy"):
                run_ba_prpad_detection(
                    year=year, region=region, experiment_dir=experiment_dir,
                    k=K, parcel_vote_tau=TAU, center_weight=CENTER_WEIGHT,
                    boundary_weight=BOUNDARY_WEIGHT, aggregation="median",
                    boundary_mode=mode,
                )
            gc.collect()
    else:
        raise ValueError(f"Unsupported execution task: {task}")

    gc.collect()


# =============================================================================
# Dynamic selected-year/region summary
# =============================================================================

def _read_result_table(path: Path) -> pd.DataFrame:
    if not table_exists(path):
        print("Missing:", path)
        return pd.DataFrame()
    return read_table(path)


def _normalize_result_columns(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    mapping = {
        "center_overall_anomaly_rate": "center",
        "boundary_overall_anomaly_rate": "boundary",
        "all_overall_anomaly_rate": "all_pixel",
        "parcel_overall_anomaly_rate": "parcel",
        "center_anomaly_rate": "center",
        "boundary_anomaly_rate": "boundary",
        "all_pixel_anomaly_rate": "all_pixel",
        "parcel_anomaly_rate": "parcel",
    }
    for old, new in mapping.items():
        if old in out.columns and new not in out.columns:
            out[new] = pd.to_numeric(out[old], errors="coerce")
    return out


def _method_paths(year: str, region: str) -> dict[str, Path]:
    from config import get_experiment_dir
    from stage6_ba_prpad import get_ba_prpad_output_dir

    exp = Path(get_experiment_dir(year, region))
    ba_dir = Path(
        get_ba_prpad_output_dir(
            experiment_dir=str(exp),
            k=K,
            parcel_vote_tau=TAU,
            boundary_weight=BOUNDARY_WEIGHT,
            boundary_mode="original",
        )
    )
    return {
        "MeanSTD": (
            exp / "06_anomaly_k2.0" / "pixel_vs_parcel_anomaly_comparison.npy"
        ),
        "MedianMAD": (
            exp / "06_prpad_mad_k2.0" / "pixel_vs_parcel_anomaly_comparison.npy"
        ),
        "ParcelMeanSTD": (
            exp
            / "06_extra_parcel_meanstd_k2p0_tau0p4"
            / "pixel_vs_parcel_anomaly_comparison.npy"
        ),
        "IForestTime": (
            exp
            / "06_extra_iforest_time_contam0p1_tau0p4"
            / "pixel_vs_parcel_anomaly_comparison.npy"
        ),
        "BA-PRPAD": ba_dir / "pixel_vs_parcel_anomaly_comparison.npy",
    }


def _parcel_key_columns(df: pd.DataFrame) -> list[str]:
    """Return the strongest available unique parcel key.

    Pooled tables must include source year and region so the same file/parcel
    labels from different year-region units are never merged.
    """
    if {"source_year", "source_region", "file", "parcel_id"}.issubset(df.columns):
        return ["source_year", "source_region", "file", "parcel_id"]
    if {"year", "region", "file", "parcel_id"}.issubset(df.columns):
        return ["year", "region", "file", "parcel_id"]
    if {"file", "parcel_id"}.issubset(df.columns):
        return ["file", "parcel_id"]
    if "parcel_id" in df.columns:
        return ["parcel_id"]
    return []


def _count_unique_parcels(df: pd.DataFrame) -> tuple[int, str]:
    keys = _parcel_key_columns(df)
    if not keys:
        return len(df), "row_index_fallback"
    return int(df[keys].drop_duplicates().shape[0]), "+".join(keys)


def _summarize_one_unit(
    method: str,
    year: str,
    region: str,
    df: pd.DataFrame,
) -> dict[str, object]:
    df = _normalize_result_columns(df)
    n_parcels, parcel_key_definition = _count_unique_parcels(df)
    row: dict[str, object] = {
        "year": year,
        "region": region,
        "experiment_id": f"{year}_{region}",
        "method": method,
        "n_rows": len(df),
        "n_parcels": n_parcels,
        "parcel_key_definition": parcel_key_definition,
        "duplicate_full_key_rows": int(len(df) - n_parcels),
    }

    for column in ("center", "boundary", "all_pixel", "parcel"):
        row[column] = (
            float(pd.to_numeric(df[column], errors="coerce").mean())
            if column in df
            else np.nan
        )

    center = float(row["center"])
    boundary = float(row["boundary"])
    all_pixel = float(row["all_pixel"])
    parcel = float(row["parcel"])
    row["BBI"] = boundary - center
    row["PPD_region_abs"] = abs(all_pixel - parcel)

    if "all_pixel" in df and "parcel" in df:
        pixel_series = pd.to_numeric(df["all_pixel"], errors="coerce")
        parcel_series = pd.to_numeric(df["parcel"], errors="coerce")
        row["PPD_mean_parcel_abs"] = float(
            (pixel_series - parcel_series).abs().mean()
        )
        row["PPD_signed_mean"] = float(
            (pixel_series - parcel_series).mean()
        )
    else:
        row["PPD_mean_parcel_abs"] = np.nan
        row["PPD_signed_mean"] = np.nan

    # Unified, cross-method BFAC operational definition.
    # Compute the ratio from aggregate rates; never average per-parcel ratios,
    # which explode when a parcel's all-pixel rate is zero or near zero.
    row["BFAC_rate_ratio"] = (
        boundary / all_pixel
        if pd.notna(all_pixel) and all_pixel != 0
        else np.nan
    )
    return row


def _summary_folder_name(years: list[str], regions: list[str]) -> str:
    year_tag = "-".join(years)
    region_tag = "-".join(regions)
    unit_count = len(years) * len(regions)
    return f"summary_{year_tag}_{region_tag}_{unit_count}units"


def run_selected_summary(years: list[str], regions: list[str]) -> None:
    from config import OUTPUT_ROOT as CONFIG_OUTPUT_ROOT

    regional_rows: list[dict[str, object]] = []
    pooled_by_method: dict[str, list[pd.DataFrame]] = {}

    for year in years:
        for region in regions:
            for method, path in _method_paths(year, region).items():
                df = _read_result_table(path)
                if df.empty:
                    continue
                normalized = _normalize_result_columns(df)
                regional_rows.append(
                    _summarize_one_unit(method, year, region, normalized)
                )
                normalized = normalized.copy()
                normalized["source_year"] = year
                normalized["source_region"] = region
                normalized["source_experiment_id"] = f"{year}_{region}"
                pooled_by_method.setdefault(method, []).append(normalized)

    regional = pd.DataFrame(regional_rows)
    out_root = Path(CONFIG_OUTPUT_ROOT) / _summary_folder_name(years, regions)
    out_root.mkdir(parents=True, exist_ok=True)

    regional_path = out_root / "year_region_method_summary.npy"
    save_dataframe_npy(regional, regional_path)

    metric_columns = [
        "center", "boundary", "all_pixel", "parcel", "BBI",
        "PPD_region_abs", "PPD_mean_parcel_abs", "PPD_signed_mean",
        "BFAC_rate_ratio",
    ]

    year_macro_rows: list[dict[str, object]] = []
    if not regional.empty:
        for (year, method), group in regional.groupby(
            ["year", "method"], sort=False
        ):
            row: dict[str, object] = {
                "year": year,
                "aggregation": "macro_region_mean",
                "method": method,
                "regions": int(group["region"].nunique()),
                "n_parcels_sum": int(group["n_parcels"].sum()),
            }
            for column in metric_columns:
                row[column] = float(
                    pd.to_numeric(group[column], errors="coerce").mean()
                )
            year_macro_rows.append(row)

    year_macro = pd.DataFrame(year_macro_rows)
    year_macro_path = out_root / "year_macro_region_mean_summary.npy"
    save_dataframe_npy(year_macro, year_macro_path)

    overall_macro_rows: list[dict[str, object]] = []
    if not regional.empty:
        for method, group in regional.groupby("method", sort=False):
            row = {
                "aggregation": "macro_year_region_mean",
                "method": method,
                "year_region_units": len(group),
                "years": int(group["year"].nunique()),
                "regions": int(group["region"].nunique()),
                "n_parcels_sum": int(group["n_parcels"].sum()),
            }
            for column in metric_columns:
                row[column] = float(
                    pd.to_numeric(group[column], errors="coerce").mean()
                )
            overall_macro_rows.append(row)

    overall_macro = pd.DataFrame(overall_macro_rows)
    overall_macro_path = out_root / "overall_macro_year_region_summary.npy"
    save_dataframe_npy(overall_macro, overall_macro_path)

    pooled_rows: list[dict[str, object]] = []
    for method, frames in pooled_by_method.items():
        pooled = pd.concat(frames, ignore_index=True)
        row = _summarize_one_unit(
            method=method,
            year="SELECTED",
            region="POOLED",
            df=pooled,
        )
        row["aggregation"] = "pooled_parcel_mean"
        row["selected_years"] = ",".join(years)
        row["selected_regions"] = ",".join(regions)
        pooled_rows.append(row)

    pooled_df = pd.DataFrame(pooled_rows)
    pooled_path = out_root / "pooled_parcel_summary.npy"
    save_dataframe_npy(pooled_df, pooled_path)

    print("\nYear-region method summary")
    print(
        regional.to_string(index=False)
        if not regional.empty
        else "No regional results found"
    )
    print("\nYear macro regional means")
    print(
        year_macro.to_string(index=False)
        if not year_macro.empty
        else "No year macro results found"
    )
    print("\nOverall macro year-region mean")
    print(
        overall_macro.to_string(index=False)
        if not overall_macro.empty
        else "No overall macro results found"
    )
    print("\nPooled parcel mean")
    print(
        pooled_df.to_string(index=False)
        if not pooled_df.empty
        else "No pooled results found"
    )
    print("\nSaved summary directory:", out_root)
    print("PPD_region_abs is the primary summary PPD; PPD_mean_parcel_abs is supplementary.")
    print("BFAC_rate_ratio uses aggregate boundary rate / aggregate all-pixel rate for every method.")


def run_extended_summary(years: list[str], regions: list[str]) -> None:
    """Summarize BA-PRPAD tau, boundary-weight, and boundary-mode runs."""
    from config import get_experiment_dir
    from stage6_ba_prpad import get_ba_prpad_output_dir

    rows: list[dict[str, object]] = []
    for year in years:
        for region in regions:
            exp = get_experiment_dir(year, region)
            variants: list[tuple[str, str, float, float]] = []
            for tau_value in TAU_LIST:
                variants.append(("tau_sensitivity", "original", float(tau_value), BOUNDARY_WEIGHT))
            for weight_value in BOUNDARY_WEIGHT_LIST:
                variants.append(("boundary_weight", "original", TAU, float(weight_value)))
            for mode in BOUNDARY_MODE_LIST:
                variants.append(("boundary_perturbation", mode, TAU, BOUNDARY_WEIGHT))

            seen: set[tuple[str, str, float, float]] = set()
            for experiment_type, mode, tau_value, weight_value in variants:
                key = (experiment_type, mode, tau_value, weight_value)
                if key in seen:
                    continue
                seen.add(key)
                out_dir = Path(get_ba_prpad_output_dir(
                    experiment_dir=exp, k=K, parcel_vote_tau=tau_value,
                    boundary_weight=weight_value, boundary_mode=mode,
                ))
                table_path = out_dir / "pixel_vs_parcel_anomaly_comparison.npy"
                if not table_exists(table_path):
                    print("Missing:", table_path)
                    continue
                df = read_table(table_path)
                row = _summarize_one_unit("BA-PRPAD", year, region, df)
                row.update({
                    "experiment_type": experiment_type,
                    "boundary_mode": mode,
                    "K": K,
                    "tau": tau_value,
                    "boundary_weight": weight_value,
                    "source_dir": str(out_dir),
                })
                rows.append(row)

    out_dir = OUTPUT_ROOT / f"extended_summary_{'-'.join(years)}_{'-'.join(regions)}"
    out_dir.mkdir(parents=True, exist_ok=True)
    result = pd.DataFrame(rows)
    save_dataframe_npy(result, out_dir / "extended_experiment_summary.npy")
    print(result.to_string(index=False) if not result.empty else "No extended results found")
    print("Saved:", out_dir / "extended_experiment_summary.npy")


def _convert_ai4b_csv_outputs_to_npy() -> None:
    """Create NPY copies of AI4B CSV tables while retaining CSV for plotting."""
    out_dir = _ai4b_output_dir()
    if not out_dir.exists():
        return
    for csv_path in out_dir.rglob("*.csv"):
        npy_path = csv_path.with_suffix(".npy")
        if not FORCE and npy_path.exists() and npy_path.stat().st_size > 0:
            continue
        try:
            frame = pd.read_csv(csv_path)
            save_dataframe_npy(frame, npy_path)
            print("AI4B NPY copy:", npy_path)
        except Exception as exc:
            print(f"AI4B conversion skipped for {csv_path}: {exc}")


# =============================================================================
# AI4Boundaries execution
# =============================================================================

def _ai4b_expected_files() -> tuple[Path, Path]:
    return (
        AI4B_DIR / "ai4boundaries_parcels_vector_sampled.gpkg",
        AI4B_DIR / "ai4boundaries_sampling.gpkg",
    )


def verify_ai4boundaries() -> None:
    import fiona

    parcel_gpkg, sampling_gpkg = _ai4b_expected_files()
    print("=" * 100)
    print("VERIFY AI4Boundaries")
    print("AI4B directory:", AI4B_DIR)

    for label, path in (
        ("parcel polygons", parcel_gpkg),
        ("sampling grid", sampling_gpkg),
    ):
        print("\n", label, sep="")
        print("Path:", path)
        if not path.exists():
            raise FileNotFoundError(
                f"Missing AI4Boundaries file: {path}\n"
                "Place or junction the dataset under data/AI4Boundaries."
            )
        print("Size GB:", round(path.stat().st_size / 1024**3, 3))
        layers = fiona.listlayers(path)
        print("Layers:", layers)
        if not layers:
            raise RuntimeError(f"No layers found in {path}")
        with fiona.open(path, layer=layers[0]) as source:
            print("Feature count:", len(source))
            print("CRS:", source.crs)
            print("Geometry:", source.schema.get("geometry"))
            print("Property fields:", list(source.schema.get("properties", {}))[:20])

    print("\nAI4Boundaries files passed structural verification.")


def _ai4b_output_dir() -> Path:
    return OUTPUT_ROOT / "11_ai4boundaries_filtered_min0p05ha"


def _run_ai4b_statistics() -> None:
    expected = _ai4b_output_dir() / "ai4b_boundary_ratio_overall_summary.csv"
    if not FORCE and _nonempty(expected):
        print("[SKIP] AI4B statistics output already exists:", expected)
        return

    from ai4b_boundary_statistics_filtered import main as statistics_main

    statistics_main(max_parcels=AI4B_STATISTICS_MAX_PARCELS)
    _convert_ai4b_csv_outputs_to_npy()


def _run_ai4b_perturbation() -> None:
    expected = (
        _ai4b_output_dir()
        / "ai4b_boundary_perturbation_summary_filtered.csv"
    )
    if not FORCE and _nonempty(expected):
        print("[SKIP] AI4B perturbation output already exists:", expected)
        return

    from ai4b_boundary_perturbation_filtered import main as perturbation_main

    perturbation_main(max_parcels=AI4B_PERTURBATION_MAX_PARCELS)
    _convert_ai4b_csv_outputs_to_npy()


def _run_ai4b_plot() -> None:
    from plot_ai4b_filtered_results import main as plot_main

    plot_main()


def run_ai4boundaries_task(task: str) -> None:
    if task == "verify":
        verify_ai4boundaries()
    elif task == "statistics":
        verify_ai4boundaries()
        _run_ai4b_statistics()
    elif task == "perturbation":
        verify_ai4boundaries()
        _run_ai4b_perturbation()
    elif task == "plot":
        _run_ai4b_plot()
    elif task == "all":
        verify_ai4boundaries()
        _run_ai4b_statistics()
        gc.collect()
        _run_ai4b_perturbation()
        gc.collect()
        _run_ai4b_plot()
    else:
        raise ValueError(f"Unsupported AI4Boundaries task: {task}")


# =============================================================================
# Main PyCharm entry point
# =============================================================================

def _log_tag(years: list[str], regions: list[str]) -> str:
    if DATASET == "sen4agrinet":
        return f"{'-'.join(years)}_{'-'.join(regions)}"
    return "AI4Boundaries"


def main() -> None:
    years, regions = validate_settings()
    os.chdir(PROJECT_ROOT)
    (PROJECT_ROOT / "logs").mkdir(parents=True, exist_ok=True)
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_path = (
        PROJECT_ROOT
        / "logs"
        / f"pycharm_{DATASET}_{TASK}_{_log_tag(years, regions)}_{timestamp}.log"
    )

    with log_path.open("w", encoding="utf-8", newline="") as log_file:
        tee_out = Tee(sys.stdout, log_file)
        tee_err = Tee(sys.stderr, log_file)
        with redirect_stdout(tee_out), redirect_stderr(tee_err):
            print("=" * 100)
            print("BA-PRPAD Windows/PyCharm complete NPY runner")
            print("Python:", sys.executable)
            print("Project root:", PROJECT_ROOT)
            print("Dataset:", DATASET)
            print("Task:", TASK)
            print("Years:", years)
            print("Regions:", regions)
            print("Sen4AgriNet root:", DATA_ROOT)
            print("AI4Boundaries root:", AI4B_DIR)
            print("Output root:", OUTPUT_ROOT)
            print("Deep check:", DEEP_CHECK)
            print("Allow large:", ALLOW_LARGE)
            print("Force:", FORCE)
            print("K / tau / boundary weight:", K, TAU, BOUNDARY_WEIGHT)
            print("Log:", log_path)
            print("=" * 100)

            if DATASET == "ai4boundaries":
                run_ai4boundaries_task(TASK)
            elif TASK == "summary":
                run_selected_summary(years, regions)
            elif TASK == "extended-summary":
                run_extended_summary(years, regions)
            elif TASK == "verify":
                for year in years:
                    for region in regions:
                        verify_sen4_unit(year, region, deep=DEEP_CHECK)
            else:
                unit_count = len(years) * len(regions)
                if TASK in {
                    "stage3", "stage4", "stage5", "meanstd", "medianmad",
                    "ba", "main-methods", "extras", "tau-sensitivity",
                    "wb-ablation", "boundary-perturbation",
                } and unit_count > 1:
                    print(
                        "WARNING: Multiple large year-region units were selected. "
                        "They will run sequentially, not in parallel. For easier "
                        "recovery, one unit per PyCharm run is recommended."
                    )

                for year in years:
                    for region in regions:
                        run_sen4_task(year, region, TASK)

            print("\nFinished successfully.")


if __name__ == "__main__":
    main()
