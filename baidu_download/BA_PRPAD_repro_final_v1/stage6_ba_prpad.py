# -*- coding: utf-8 -*-
"""BA-PRPAD with chunked NPY input and NPY output tables.

Only storage and chunk iteration are changed.  The recovered same-crop
leave-one-out median/MAD reference, boundary-aware thresholds, and core-pixel
voting logic are preserved.
"""

from __future__ import annotations

import os
import warnings
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

from config import MAIN_K, MIN_STD, NDVI_MAX, NDVI_MIN
from npy_table_io import read_table, save_dataframe_npy
from utils import calc_continuous_anomaly_segments, ensure_dir, get_time_cols, safe_divide

warnings.filterwarnings("ignore", category=RuntimeWarning)

GROUP_KEYS = ["year", "region", "experiment_id", "file", "parcel_id"]
ROBUST_SCALE = 1.4826
EPS = 1e-6
DEFAULT_CENTER_WEIGHT = 1.0
DEFAULT_BOUNDARY_WEIGHT = 1.5
DEFAULT_PARCEL_VOTE_TAU = 0.30
DEFAULT_MIN_REFERENCE_PARCELS = 3
DEFAULT_AGGREGATION = "median"


def _format_float_for_dir(value: float) -> str:
    return str(float(value)).replace(".", "p")


def get_ba_prpad_output_dir(
    experiment_dir: str,
    k: float,
    parcel_vote_tau: float = DEFAULT_PARCEL_VOTE_TAU,
    boundary_weight: float = DEFAULT_BOUNDARY_WEIGHT,
    boundary_mode: str = "original",
) -> str:
    k_text = _format_float_for_dir(k)
    tau_text = _format_float_for_dir(parcel_vote_tau)
    bw_text = _format_float_for_dir(boundary_weight)
    if boundary_mode == "original":
        return ensure_dir(
            os.path.join(experiment_dir, f"06_ba_prpad_k{k_text}_tau{tau_text}_bw{bw_text}")
        )
    return ensure_dir(
        os.path.join(
            experiment_dir,
            f"06_ba_prpad_{boundary_mode}_k{k_text}_tau{tau_text}_bw{bw_text}",
        )
    )


def safe_series_ratio(numerator, denominator, eps: float = EPS):
    numerator = pd.to_numeric(numerator, errors="coerce")
    denominator = pd.to_numeric(denominator, errors="coerce")
    out = numerator / (denominator + eps)
    return out.replace([np.inf, -np.inf], np.nan)


def build_leave_one_out_reference(
    core_df: pd.DataFrame,
    time_cols: List[str],
    min_reference_parcels: int = DEFAULT_MIN_REFERENCE_PARCELS,
) -> Dict[Tuple[str, int], Dict[str, object]]:
    references: Dict[Tuple[str, int], Dict[str, object]] = {}
    core_df = core_df.copy()
    core_df["crop_label"] = core_df["crop_label"].fillna(-1).astype(int)
    for crop_label, crop_group in core_df.groupby("crop_label", sort=False):
        crop_group = crop_group.reset_index(drop=True)
        if len(crop_group) <= min_reference_parcels:
            continue
        for _, row in crop_group.iterrows():
            file_name = str(row["file"])
            parcel_id = int(row["parcel_id"])
            ref_group = crop_group[
                ~(
                    (crop_group["file"].astype(str) == file_name)
                    & (crop_group["parcel_id"].astype(int) == parcel_id)
                )
            ]
            if len(ref_group) < min_reference_parcels:
                continue
            values = ref_group[time_cols].astype(float)
            median = values.median(axis=0, skipna=True)
            mad = (values - median).abs().median(axis=0, skipna=True)
            sigma = (ROBUST_SCALE * mad).fillna(MIN_STD).replace(0, MIN_STD)
            references[(file_name, parcel_id)] = {
                "crop_label": int(crop_label),
                "reference_parcel_count": int(len(ref_group)),
                "median": median,
                "sigma": sigma,
            }
    return references


def _summarize_bool_by_time(anomaly, valid, time_cols):
    valid_count = valid.sum(axis=0)
    anomaly_count = (anomaly & valid).sum(axis=0)
    rate = anomaly_count / valid_count.replace(0, np.nan)
    total_valid = int(valid.sum().sum())
    total_anomaly = int((anomaly & valid).sum().sum())
    segment_count, max_segment = calc_continuous_anomaly_segments(
        (anomaly_count > 0).values
    )
    return {
        "valid_count_by_time": valid_count,
        "anomaly_count_by_time": anomaly_count,
        "anomaly_rate_by_time": rate,
        "total_valid_count": total_valid,
        "total_anomaly_count": total_anomaly,
        "overall_anomaly_rate": safe_divide(total_anomaly, total_valid),
        "valid_time_count": int((valid_count > 0).sum()),
        "anomaly_time_count": int((anomaly_count > 0).sum()),
        "segment_count": segment_count,
        "max_segment_length": max_segment,
    }


def _pixel_type_record(
    *,
    year: str,
    region: str,
    file_name: str,
    parcel_id: int,
    crop_label: int,
    pixel_type: str,
    sub: pd.DataFrame,
    values: pd.DataFrame,
    valid: pd.DataFrame,
    anomaly: pd.DataFrame,
    time_cols: list[str],
    k: float,
    tau: float,
    center_weight: float,
    boundary_weight: float,
    boundary_mode: str,
):
    stats = _summarize_bool_by_time(anomaly, valid, time_cols)
    record: dict[str, object] = {
        "year": str(year), "region": str(region),
        "experiment_id": f"{year}_{region}", "file": file_name,
        "parcel_id": parcel_id, "crop_label": crop_label,
        "pixel_type": pixel_type, "method": "BA-PRPAD", "pixel_k": float(k),
        "parcel_vote_tau": float(tau), "center_weight": float(center_weight),
        "boundary_weight": float(boundary_weight), "boundary_mode": boundary_mode,
        "pixel_count": int(len(sub)), "valid_time_count": stats["valid_time_count"],
        "total_valid_observations": stats["total_valid_count"],
        "total_anomaly_observations": stats["total_anomaly_count"],
        "overall_anomaly_rate": stats["overall_anomaly_rate"],
        "anomaly_time_count": stats["anomaly_time_count"],
        "mean_time_anomaly_rate": stats["anomaly_rate_by_time"].mean(skipna=True),
        "max_time_anomaly_rate": stats["anomaly_rate_by_time"].max(skipna=True),
        "anomaly_segment_count": stats["segment_count"],
        "max_anomaly_segment_length": stats["max_segment_length"],
    }
    for time_col in time_cols:
        record[f"anomaly_count_{time_col}"] = int(stats["anomaly_count_by_time"][time_col])
        record[f"valid_count_{time_col}"] = int(stats["valid_count_by_time"][time_col])
        record[f"anomaly_rate_{time_col}"] = (
            float(stats["anomaly_rate_by_time"][time_col])
            if stats["valid_count_by_time"][time_col] > 0 else np.nan
        )
    return record, stats


def run_ba_prpad_detection(
    year: str,
    region: str,
    experiment_dir: str,
    k: float = MAIN_K,
    parcel_vote_tau: float = DEFAULT_PARCEL_VOTE_TAU,
    center_weight: float = DEFAULT_CENTER_WEIGHT,
    boundary_weight: float = DEFAULT_BOUNDARY_WEIGHT,
    aggregation: str = DEFAULT_AGGREGATION,
    boundary_mode: str = "original",
    min_reference_parcels: int = DEFAULT_MIN_REFERENCE_PARCELS,
):
    if boundary_mode == "original":
        pixel_dir = Path(experiment_dir) / "03_pixel_timeseries"
        parcel_dir = Path(experiment_dir) / "04_parcel_timeseries"
    else:
        pixel_dir = Path(experiment_dir) / f"03_pixel_timeseries_{boundary_mode}"
        parcel_dir = Path(experiment_dir) / f"04_parcel_timeseries_{boundary_mode}"

    output_dir = Path(
        get_ba_prpad_output_dir(
            experiment_dir, k, parcel_vote_tau, boundary_weight, boundary_mode
        )
    )
    manifest = read_table(pixel_dir / "chunk_manifest.npy")
    core_df = read_table(parcel_dir / f"parcel_center_timeseries_{aggregation}.npy")
    if manifest.empty or core_df.empty:
        raise RuntimeError(f"Missing/empty NPY input for {year}_{region}")

    time_cols = get_time_cols(core_df)
    core_df[time_cols] = core_df[time_cols].apply(pd.to_numeric, errors="coerce")
    core_df[time_cols] = core_df[time_cols].where(
        (core_df[time_cols] >= NDVI_MIN) & (core_df[time_cols] <= NDVI_MAX), np.nan
    )
    core_df["file"] = core_df["file"].astype(str)
    core_df["parcel_id"] = core_df["parcel_id"].astype(int)
    references = build_leave_one_out_reference(
        core_df, time_cols, min_reference_parcels=min_reference_parcels
    )

    core_out = output_dir / "parcel_core_timeseries.npy"
    save_dataframe_npy(core_df, core_out)

    print("=" * 90)
    print(f"NPY BA-PRPAD: {year}_{region}, K={k}, tau={parcel_vote_tau}, mode={boundary_mode}")
    print("Chunks:", len(manifest), "Core parcels:", len(core_df))
    print("Reference-ready parcels:", len(references))
    print("=" * 90)

    core_index = core_df.set_index(["file", "parcel_id"], drop=False)
    pixel_records: list[dict[str, object]] = []
    pixel_summary_rows: list[dict[str, object]] = []
    parcel_records: list[dict[str, object]] = []
    pixel_source_rows = 0
    processed_groups = 0

    for chunk_index, manifest_row in manifest.iterrows():
        pixel_df = read_table(pixel_dir / str(manifest_row["chunk_file"]))
        if get_time_cols(pixel_df) != time_cols:
            raise ValueError("pixel and core time columns are inconsistent")
        pixel_df[time_cols] = pixel_df[time_cols].apply(pd.to_numeric, errors="coerce")
        pixel_df[time_cols] = pixel_df[time_cols].where(
            (pixel_df[time_cols] >= NDVI_MIN) & (pixel_df[time_cols] <= NDVI_MAX), np.nan
        )
        pixel_source_rows += len(pixel_df)

        for keys, group in pixel_df.groupby(GROUP_KEYS, sort=False):
            _, _, _, file_name_raw, parcel_id_raw = keys
            file_name = str(file_name_raw)
            parcel_id = int(parcel_id_raw)
            ref = references.get((file_name, parcel_id))
            if ref is None:
                continue
            crop_label = int(ref["crop_label"])
            ref_median = ref["median"]
            ref_sigma = ref["sigma"]
            base_threshold = float(k) * ref_sigma

            row_summary: dict[str, object] = {
                "year": str(year), "region": str(region),
                "experiment_id": f"{year}_{region}", "file": file_name,
                "parcel_id": parcel_id, "crop_label": crop_label,
                "method": "BA-PRPAD", "pixel_k": float(k), "parcel_k": float(k),
                "parcel_vote_tau": float(parcel_vote_tau),
                "center_weight": float(center_weight),
                "boundary_weight": float(boundary_weight),
                "aggregation": aggregation, "boundary_mode": boundary_mode,
                "reference_mode": "leave_one_out_crop_core",
                "reference_parcel_count": int(ref["reference_parcel_count"]),
            }
            center_rate_by_time = None

            for pixel_type in ("center", "boundary", "all"):
                sub = group if pixel_type == "all" else group[group["pixel_type"] == pixel_type]
                if sub.empty:
                    for name in (
                        "pixel_count", "overall_anomaly_rate", "mean_time_anomaly_rate",
                        "max_time_anomaly_rate", "anomaly_time_count",
                        "max_anomaly_segment_length", "total_valid_observations",
                        "total_anomaly_observations",
                    ):
                        row_summary[f"{pixel_type}_{name}"] = np.nan
                    continue
                values = sub[time_cols].astype(float)
                valid = values.notna()
                abs_diff = (values - ref_median).abs()
                if pixel_type == "center":
                    anomaly = abs_diff.gt(base_threshold * float(center_weight), axis=1)
                elif pixel_type == "boundary":
                    anomaly = abs_diff.gt(base_threshold * float(boundary_weight), axis=1)
                else:
                    weights = sub["pixel_type"].map(
                        {"center": center_weight, "boundary": boundary_weight}
                    ).fillna(center_weight).astype(float)
                    thresholds = pd.DataFrame(
                        np.outer(weights.to_numpy(), base_threshold.astype(float).to_numpy()),
                        index=values.index,
                        columns=time_cols,
                    )
                    anomaly = abs_diff > thresholds

                record, stats = _pixel_type_record(
                    year=str(year), region=str(region), file_name=file_name,
                    parcel_id=parcel_id, crop_label=crop_label,
                    pixel_type=pixel_type, sub=sub, values=values, valid=valid,
                    anomaly=anomaly, time_cols=time_cols, k=float(k),
                    tau=float(parcel_vote_tau), center_weight=float(center_weight),
                    boundary_weight=float(boundary_weight), boundary_mode=boundary_mode,
                )
                pixel_records.append(record)
                if pixel_type == "center":
                    center_rate_by_time = stats["anomaly_rate_by_time"]
                for source, target in (
                    ("pixel_count", "pixel_count"),
                    ("overall_anomaly_rate", "overall_anomaly_rate"),
                    ("mean_time_anomaly_rate", "mean_time_anomaly_rate"),
                    ("max_time_anomaly_rate", "max_time_anomaly_rate"),
                    ("anomaly_time_count", "anomaly_time_count"),
                    ("max_anomaly_segment_length", "max_anomaly_segment_length"),
                    ("total_valid_count", "total_valid_observations"),
                    ("total_anomaly_count", "total_anomaly_observations"),
                ):
                    if source in stats:
                        row_summary[f"{pixel_type}_{target}"] = stats[source]
                    elif source == "pixel_count":
                        row_summary[f"{pixel_type}_{target}"] = int(len(sub))

            row_summary["boundary_minus_center_anomaly_rate"] = (
                row_summary.get("boundary_overall_anomaly_rate", np.nan)
                - row_summary.get("center_overall_anomaly_rate", np.nan)
            )
            row_summary["boundary_center_anomaly_ratio"] = safe_divide(
                row_summary.get("boundary_overall_anomaly_rate", np.nan),
                row_summary.get("center_overall_anomaly_rate", np.nan),
            )
            row_summary["BFAC"] = safe_divide(
                row_summary.get("boundary_total_anomaly_observations", np.nan),
                row_summary.get("all_total_anomaly_observations", np.nan),
            )

            if center_rate_by_time is None:
                continue
            parcel_vote = center_rate_by_time >= float(parcel_vote_tau)
            parcel_valid = center_rate_by_time.notna()

            try:
                core_row = core_index.loc[(file_name, parcel_id)]
                if isinstance(core_row, pd.DataFrame):
                    core_row = core_row.iloc[0]
                core_values = core_row[time_cols].astype(float)
                core_valid = core_values.notna()
                core_ref_anomaly = ((core_values - ref_median).abs() > base_threshold) & core_valid
            except KeyError:
                core_valid = pd.Series(False, index=time_cols)
                core_ref_anomaly = pd.Series(False, index=time_cols)

            total_valid = int(parcel_valid.sum())
            total_anomaly = int((parcel_vote & parcel_valid).sum())
            segment_count, max_segment = calc_continuous_anomaly_segments(
                (parcel_vote & parcel_valid).values
            )
            core_total_valid = int(core_valid.sum())
            core_total_anomaly = int(core_ref_anomaly.sum())
            parcel_record: dict[str, object] = {
                "year": str(year), "region": str(region),
                "experiment_id": f"{year}_{region}", "file": file_name,
                "parcel_id": parcel_id, "crop_label": crop_label,
                "method": "BA-PRPAD", "pixel_k": float(k), "parcel_k": float(k),
                "parcel_vote_tau": float(parcel_vote_tau),
                "center_weight": float(center_weight),
                "boundary_weight": float(boundary_weight),
                "aggregation": aggregation, "boundary_mode": boundary_mode,
                "reference_mode": "leave_one_out_crop_core",
                "reference_parcel_count": int(ref["reference_parcel_count"]),
                "parcel_valid_time_count": total_valid,
                "parcel_anomaly_time_count": total_anomaly,
                "parcel_overall_anomaly_rate": safe_divide(total_anomaly, total_valid),
                "parcel_anomaly_segment_count": segment_count,
                "parcel_max_anomaly_segment_length": max_segment,
                "core_ref_valid_time_count": core_total_valid,
                "core_ref_anomaly_time_count": core_total_anomaly,
                "core_ref_overall_anomaly_rate": safe_divide(core_total_anomaly, core_total_valid),
            }
            for time_col in time_cols:
                parcel_record[f"parcel_anomaly_{time_col}"] = (
                    bool(parcel_vote[time_col]) if parcel_valid[time_col] else False
                )
                parcel_record[f"core_ref_anomaly_{time_col}"] = (
                    bool(core_ref_anomaly[time_col]) if core_valid[time_col] else False
                )
                parcel_record[f"center_vote_rate_{time_col}"] = (
                    float(center_rate_by_time[time_col])
                    if pd.notna(center_rate_by_time[time_col]) else np.nan
                )
            parcel_records.append(parcel_record)
            pixel_summary_rows.append(row_summary)
            processed_groups += 1

        if (chunk_index + 1) % 100 == 0 or chunk_index + 1 == len(manifest):
            print(f"Processed chunks: {chunk_index + 1}/{len(manifest)}")

    pixel_anomaly_df = pd.DataFrame(pixel_records)
    pixel_summary_df = pd.DataFrame(pixel_summary_rows)
    parcel_anomaly_df = pd.DataFrame(parcel_records)

    pixel_records_out = output_dir / "pixel_anomaly_records.npy"
    pixel_summary_out = output_dir / "pixel_anomaly_summary_by_parcel.npy"
    pixel_time_summary_out = output_dir / "pixel_anomaly_summary_by_time.npy"
    parcel_records_out = output_dir / "parcel_anomaly_records.npy"
    parcel_summary_out = output_dir / "parcel_anomaly_summary.npy"
    comparison_out = output_dir / "pixel_vs_parcel_anomaly_comparison.npy"

    save_dataframe_npy(pixel_anomaly_df, pixel_records_out)
    save_dataframe_npy(pixel_summary_df, pixel_summary_out)
    save_dataframe_npy(parcel_anomaly_df, parcel_records_out)
    save_dataframe_npy(parcel_anomaly_df, parcel_summary_out)

    time_summary_records: list[dict[str, object]] = []
    for pixel_type in ("center", "boundary", "all"):
        sub = pixel_anomaly_df[pixel_anomaly_df["pixel_type"] == pixel_type]
        for time_col in time_cols:
            anomaly_col = f"anomaly_count_{time_col}"
            valid_col = f"valid_count_{time_col}"
            total_anomaly = sub[anomaly_col].sum() if anomaly_col in sub else 0
            total_valid = sub[valid_col].sum() if valid_col in sub else 0
            time_summary_records.append(
                {
                    "year": str(year), "region": str(region),
                    "experiment_id": f"{year}_{region}", "method": "BA-PRPAD",
                    "pixel_type": pixel_type, "pixel_k": float(k),
                    "parcel_vote_tau": float(parcel_vote_tau),
                    "boundary_mode": boundary_mode, "time": time_col,
                    "time_index": int(time_col.replace("t", "")),
                    "total_valid_observations": int(total_valid),
                    "total_anomaly_observations": int(total_anomaly),
                    "anomaly_rate": safe_divide(total_anomaly, total_valid),
                }
            )
    save_dataframe_npy(pd.DataFrame(time_summary_records), pixel_time_summary_out)

    if not pixel_summary_df.empty and not parcel_anomaly_df.empty:
        comparison_df = pixel_summary_df.merge(
            parcel_anomaly_df[
                [
                    "year", "region", "experiment_id", "file", "parcel_id",
                    "parcel_overall_anomaly_rate", "parcel_anomaly_time_count",
                    "parcel_max_anomaly_segment_length", "reference_parcel_count",
                    "core_ref_overall_anomaly_rate", "core_ref_anomaly_time_count",
                ]
            ],
            on=GROUP_KEYS,
            how="left",
        )
        comparison_df["all_minus_parcel_anomaly_rate"] = (
            comparison_df["all_overall_anomaly_rate"]
            - comparison_df["parcel_overall_anomaly_rate"]
        )
        comparison_df["all_parcel_anomaly_ratio"] = safe_series_ratio(
            comparison_df["all_overall_anomaly_rate"],
            comparison_df["parcel_overall_anomaly_rate"],
        )
        comparison_df["PPD_signed"] = comparison_df["all_minus_parcel_anomaly_rate"]
        comparison_df["PPD"] = comparison_df["PPD_signed"].abs()
        comparison_df["BBI"] = comparison_df["boundary_minus_center_anomaly_rate"]
    else:
        comparison_df = pd.DataFrame()
    save_dataframe_npy(comparison_df, comparison_out)

    report_out = output_dir / "experiment_summary.txt"
    with report_out.open("w", encoding="utf-8") as handle:
        handle.write(f"Experiment: {year}_{region}\nMethod: BA-PRPAD\n")
        handle.write(f"K={k}\nparcel_vote_tau={parcel_vote_tau}\n")
        handle.write(f"center_weight={center_weight}\nboundary_weight={boundary_weight}\n")
        handle.write(f"aggregation={aggregation}\nboundary_mode={boundary_mode}\n")
        handle.write(f"pixel_source_rows={pixel_source_rows}\n")
        handle.write(f"processed_parcel_groups={processed_groups}\n")
        handle.write(f"core_parcels={len(core_df)}\n")
        handle.write(f"reference_ready_parcels={len(references)}\n")
        handle.write(f"comparison_rows={len(comparison_df)}\n")

    print("Saved NPY BA-PRPAD outputs:", output_dir)
    return {
        "output_dir": str(output_dir),
        "pixel_anomaly_records": str(pixel_records_out),
        "pixel_summary": str(pixel_summary_out),
        "pixel_time_summary": str(pixel_time_summary_out),
        "parcel_records": str(parcel_records_out),
        "parcel_summary": str(parcel_summary_out),
        "comparison": str(comparison_out),
    }


if __name__ == "__main__":
    from config import REGIONS, YEARS, get_experiment_dir

    for y in YEARS:
        for r in REGIONS:
            run_ba_prpad_detection(
                str(y), str(r), get_experiment_dir(str(y), str(r)),
                k=MAIN_K, parcel_vote_tau=DEFAULT_PARCEL_VOTE_TAU,
                center_weight=DEFAULT_CENTER_WEIGHT,
                boundary_weight=DEFAULT_BOUNDARY_WEIGHT,
            )
