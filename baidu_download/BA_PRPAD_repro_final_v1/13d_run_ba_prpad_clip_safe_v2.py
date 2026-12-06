# -*- coding: utf-8 -*-
"""Run BA-PRPAD on the independently audited clip-safe pilot v2.

This script evaluates both the clean and injected copy of every pilot case
using the frozen leave-one-out crop-core reference cache.

BA-PRPAD settings
-----------------
K = 2.0
parcel vote tau = 0.40
center weight = 1.0
boundary weight = 1.5
reference mode = leave_one_out_crop_core
parcel vote = anomalous valid CENTER pixels / valid CENTER pixels

Pixel decision
--------------
    abs(x[i,t] - reference_median[t])
        > K * reference_sigma[t] * pixel_weight[i]

Outputs are written only under:
    output_npy_v1/13_semisynthetic_results_v1/
        pilot_clip_safe_v2_ba_prpad_k2p0_tau0p4_bw1p5/

Run from the project root:
    python .\13d_run_ba_prpad_clip_safe_v2.py

The script also works when stored under ./semisynthetic/.
"""

from __future__ import annotations

import hashlib
import json
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from npy_table_io import read_table, save_dataframe_npy


K = 2.0
TAU = 0.40
CENTER_WEIGHT = 1.0
BOUNDARY_WEIGHT = 1.5
MIN_REFERENCE_VALID_COUNT = 10
FORCE = False

EPS = 1e-12


def resolve_project_root() -> Path:
    here = Path(__file__).resolve()
    for candidate in (here.parent, here.parents[1]):
        if (
            (candidate / "output_npy_v1").exists()
            and (candidate / "npy_table_io.py").exists()
        ):
            return candidate
    raise FileNotFoundError(
        "Could not locate the project root. Store this script either in "
        "the project root or in its semisynthetic subdirectory."
    )


PROJECT_ROOT = resolve_project_root()
OUTPUT_ROOT = PROJECT_ROOT / "output_npy_v1"

PILOT_DIR = OUTPUT_ROOT / "12_semisynthetic_pilot_clip_safe_v2"
CASE_INDEX_PATH = PILOT_DIR / "pilot_generated_case_index.npy"
TIME_GT_PATH = PILOT_DIR / "pilot_parcel_time_ground_truth.npy"
EVENT_GT_PATH = PILOT_DIR / "pilot_event_ground_truth.npy"
INDEPENDENT_AUDIT_PATH = (
    PILOT_DIR / "clip_safe_v2_independent_audit.json"
)

RESULT_ROOT = OUTPUT_ROOT / "13_semisynthetic_results_v1"
RESULT_DIR = (
    RESULT_ROOT
    / "pilot_clip_safe_v2_ba_prpad_k2p0_tau0p4_bw1p5"
)
MASK_DIR = RESULT_DIR / "prediction_masks"

TIME_NPY = RESULT_DIR / "ba_prpad_clip_safe_v2_time_predictions.npy"
TIME_CSV = RESULT_DIR / "ba_prpad_clip_safe_v2_time_predictions.csv"

CASE_NPY = RESULT_DIR / "ba_prpad_clip_safe_v2_case_summary.npy"
CASE_CSV = RESULT_DIR / "ba_prpad_clip_safe_v2_case_summary.csv"

METRICS_NPY = RESULT_DIR / "ba_prpad_clip_safe_v2_metrics.npy"
METRICS_CSV = RESULT_DIR / "ba_prpad_clip_safe_v2_metrics.csv"

AUDIT_NPY = RESULT_DIR / "ba_prpad_clip_safe_v2_run_audit.npy"
AUDIT_CSV = RESULT_DIR / "ba_prpad_clip_safe_v2_run_audit.csv"
AUDIT_JSON = RESULT_DIR / "ba_prpad_clip_safe_v2_run_audit.json"


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            block = handle.read(chunk_size)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


def validate_required_columns(
    frame: pd.DataFrame,
    required: set[str],
    label: str,
) -> None:
    missing = sorted(required - set(frame.columns))
    if missing:
        raise KeyError(f"{label} missing columns: {missing}")


def scalar(data: np.lib.npyio.NpzFile, key: str) -> Any:
    return data[key].item()


def safe_mask_filename(case_uid: str) -> str:
    token = hashlib.sha256(case_uid.encode("utf-8")).hexdigest()[:24]
    return f"ba_prpad_{token}.npz"


def safe_divide(
    numerator: np.ndarray,
    denominator: np.ndarray,
) -> np.ndarray:
    numerator = np.asarray(numerator, dtype=np.float64)
    denominator = np.asarray(denominator, dtype=np.float64)

    output = np.full(
        np.broadcast_shapes(numerator.shape, denominator.shape),
        np.nan,
        dtype=np.float64,
    )
    np.divide(
        numerator,
        denominator,
        out=output,
        where=denominator > 0,
    )
    return output


def longest_true_run(values: np.ndarray) -> int:
    best = 0
    current = 0
    for value in np.asarray(values, dtype=bool):
        if value:
            current += 1
            best = max(best, current)
        else:
            current = 0
    return best


def compute_predictions(
    *,
    ndvi: np.ndarray,
    center_mask: np.ndarray,
    boundary_mask: np.ndarray,
    reference_median: np.ndarray,
    reference_sigma: np.ndarray,
    reference_valid_count: np.ndarray,
) -> dict[str, np.ndarray]:
    if ndvi.ndim != 2:
        raise AssertionError(f"NDVI must be 2-D, got {ndvi.shape}")

    pixel_count, time_count = ndvi.shape

    for name, vector in (
        ("center_mask", center_mask),
        ("boundary_mask", boundary_mask),
    ):
        if vector.shape != (pixel_count,):
            raise AssertionError(
                f"{name} shape={vector.shape}, expected={(pixel_count,)}"
            )

    for name, vector in (
        ("reference_median", reference_median),
        ("reference_sigma", reference_sigma),
        ("reference_valid_count", reference_valid_count),
    ):
        if vector.shape != (time_count,):
            raise AssertionError(
                f"{name} shape={vector.shape}, expected={(time_count,)}"
            )

    if np.any(center_mask & boundary_mask):
        raise AssertionError("Center and boundary masks overlap.")
    if not np.all(center_mask | boundary_mask):
        raise AssertionError("Pixels outside center/boundary masks.")

    reference_time_valid = (
        np.isfinite(reference_median)
        & np.isfinite(reference_sigma)
        & (reference_sigma > 0)
        & (reference_valid_count >= MIN_REFERENCE_VALID_COUNT)
    )

    if not reference_time_valid.all():
        bad = int((~reference_time_valid).sum())
        raise AssertionError(
            f"{bad} times have invalid frozen reference values."
        )

    weights = np.where(
        center_mask,
        CENTER_WEIGHT,
        BOUNDARY_WEIGHT,
    ).astype(np.float64)

    valid_observation = (
        np.isfinite(ndvi)
        & reference_time_valid[None, :]
    )

    absolute_deviation = np.abs(
        ndvi - reference_median[None, :]
    )
    threshold = (
        K
        * reference_sigma[None, :]
        * weights[:, None]
    )

    anomaly_score = np.full_like(
        absolute_deviation,
        np.nan,
        dtype=np.float64,
    )
    np.divide(
        absolute_deviation,
        reference_sigma[None, :] * weights[:, None],
        out=anomaly_score,
        where=valid_observation,
    )

    pixel_anomaly = (
        valid_observation
        & (absolute_deviation > threshold)
    )

    center_valid_count = valid_observation[
        center_mask,
        :
    ].sum(axis=0).astype(np.int32)
    center_anomaly_count = pixel_anomaly[
        center_mask,
        :
    ].sum(axis=0).astype(np.int32)
    center_anomaly_rate = safe_divide(
        center_anomaly_count,
        center_valid_count,
    )

    boundary_valid_count = valid_observation[
        boundary_mask,
        :
    ].sum(axis=0).astype(np.int32)
    boundary_anomaly_count = pixel_anomaly[
        boundary_mask,
        :
    ].sum(axis=0).astype(np.int32)
    boundary_anomaly_rate = safe_divide(
        boundary_anomaly_count,
        boundary_valid_count,
    )

    all_valid_count = valid_observation.sum(
        axis=0
    ).astype(np.int32)
    all_anomaly_count = pixel_anomaly.sum(
        axis=0
    ).astype(np.int32)
    all_anomaly_rate = safe_divide(
        all_anomaly_count,
        all_valid_count,
    )

    parcel_prediction = (
        np.isfinite(center_anomaly_rate)
        & (center_anomaly_rate >= TAU)
    )

    return {
        "reference_time_valid": reference_time_valid,
        "valid_observation": valid_observation,
        "absolute_deviation": absolute_deviation,
        "threshold": threshold,
        "anomaly_score": anomaly_score,
        "pixel_anomaly": pixel_anomaly,
        "center_valid_count": center_valid_count,
        "center_anomaly_count": center_anomaly_count,
        "center_anomaly_rate": center_anomaly_rate,
        "boundary_valid_count": boundary_valid_count,
        "boundary_anomaly_count": boundary_anomaly_count,
        "boundary_anomaly_rate": boundary_anomaly_rate,
        "all_valid_count": all_valid_count,
        "all_anomaly_count": all_anomaly_count,
        "all_anomaly_rate": all_anomaly_rate,
        "parcel_prediction": parcel_prediction,
    }


def binary_metrics(
    truth: np.ndarray,
    prediction: np.ndarray,
) -> dict[str, float | int]:
    truth = np.asarray(truth, dtype=bool)
    prediction = np.asarray(prediction, dtype=bool)

    if truth.shape != prediction.shape:
        raise AssertionError(
            f"Truth/prediction shapes differ: "
            f"{truth.shape} vs {prediction.shape}"
        )

    tp = int(np.sum(truth & prediction))
    fp = int(np.sum(~truth & prediction))
    fn = int(np.sum(truth & ~prediction))
    tn = int(np.sum(~truth & ~prediction))

    precision = tp / (tp + fp) if tp + fp else np.nan
    recall = tp / (tp + fn) if tp + fn else np.nan
    specificity = tn / (tn + fp) if tn + fp else np.nan
    fpr = fp / (fp + tn) if fp + tn else np.nan
    fnr = fn / (fn + tp) if fn + tp else np.nan
    f1 = (
        2 * precision * recall / (precision + recall)
        if np.isfinite(precision)
        and np.isfinite(recall)
        and precision + recall > 0
        else np.nan
    )
    balanced_accuracy = (
        (recall + specificity) / 2
        if np.isfinite(recall) and np.isfinite(specificity)
        else np.nan
    )
    accuracy = (tp + tn) / len(truth) if len(truth) else np.nan

    return {
        "n": int(len(truth)),
        "positive_truth": int(truth.sum()),
        "positive_prediction": int(prediction.sum()),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "precision": precision,
        "recall": recall,
        "specificity": specificity,
        "fpr": fpr,
        "fnr": fnr,
        "f1": f1,
        "balanced_accuracy": balanced_accuracy,
        "accuracy": accuracy,
    }


def add_metric_row(
    rows: list[dict[str, Any]],
    *,
    level: str,
    subset: str,
    source: str,
    truth: np.ndarray,
    prediction: np.ndarray,
) -> None:
    row = {
        "method": "BA-PRPAD",
        "level": level,
        "subset": subset,
        "source": source,
        "k": K,
        "tau": TAU,
        "center_weight": CENTER_WEIGHT,
        "boundary_weight": BOUNDARY_WEIGHT,
    }
    row.update(binary_metrics(truth, prediction))
    rows.append(row)


def main() -> None:
    print("=" * 120)
    print("RUN BA-PRPAD — CLIP-SAFE SEMI-SYNTHETIC PILOT V2")
    print("=" * 120)
    print(f"Project root      : {PROJECT_ROOT}")
    print(f"Case index        : {CASE_INDEX_PATH}")
    print(f"Parcel-time GT    : {TIME_GT_PATH}")
    print(f"Event GT          : {EVENT_GT_PATH}")
    print(f"Result directory  : {RESULT_DIR}")
    print(f"K                 : {K}")
    print(f"Tau               : {TAU}")
    print(f"Center weight     : {CENTER_WEIGHT}")
    print(f"Boundary weight   : {BOUNDARY_WEIGHT}")
    print(f"Force             : {FORCE}")
    print("=" * 120)

    for path in (
        CASE_INDEX_PATH,
        TIME_GT_PATH,
        EVENT_GT_PATH,
        INDEPENDENT_AUDIT_PATH,
    ):
        if not path.exists():
            raise FileNotFoundError(path)

    independent_audit = json.loads(
        INDEPENDENT_AUDIT_PATH.read_text(encoding="utf-8")
    )
    if independent_audit.get("status") != "passed":
        raise AssertionError(
            "The clip-safe-v2 independent benchmark audit did not pass."
        )
    if int(independent_audit.get("audited_cases", -1)) != 120:
        raise AssertionError(
            "Independent audit case count is not 120."
        )
    if int(independent_audit.get("failed_case_rows", -1)) != 0:
        raise AssertionError(
            "Independent audit contains failed cases."
        )
    if float(
        independent_audit.get(
            "independent_maximum_case_clip_ratio",
            float("inf"),
        )
    ) > 0.05 + 1e-12:
        raise AssertionError(
            "Independent maximum case clipping exceeds 5%."
        )
    if float(
        independent_audit.get(
            "independent_maximum_event_time_clip_ratio",
            float("inf"),
        )
    ) > 0.10 + 1e-12:
        raise AssertionError(
            "Independent maximum event-time clipping exceeds 10%."
        )

    cases = read_table(CASE_INDEX_PATH)
    time_gt = read_table(TIME_GT_PATH)
    events = read_table(EVENT_GT_PATH)

    validate_required_columns(
        cases,
        {
            "year",
            "region",
            "file",
            "parcel_id",
            "crop_label",
            "parcel_uid",
            "case_uid",
            "pilot_case_type",
            "event_start_index",
            "event_end_index",
            "clean_case_path",
            "clean_case_sha256",
            "reference_path",
            "reference_sha256",
            "injected_case_path",
            "injected_case_sha256",
            "time_count",
        },
        "pilot_generated_case_index",
    )

    validate_required_columns(
        time_gt,
        {
            "case_uid",
            "t_index_zero_based",
            "time_column",
            "injection_time_gt",
            "parcel_time_gt",
            "phenological_pixel_gt_count",
        },
        "pilot_parcel_time_ground_truth",
    )

    validate_required_columns(
        events,
        {
            "case_uid",
            "phenological_event_gt",
            "boundary_artifact_control",
            "clean_negative_control",
            "event_start_index",
            "event_end_index",
        },
        "pilot_event_ground_truth",
    )

    if len(cases) != 120:
        raise AssertionError(
            f"Expected 120 pilot cases, found {len(cases)}"
        )

    existing_outputs = [
        path
        for path in (
            TIME_NPY,
            TIME_CSV,
            CASE_NPY,
            CASE_CSV,
            METRICS_NPY,
            METRICS_CSV,
            AUDIT_NPY,
            AUDIT_CSV,
            AUDIT_JSON,
        )
        if path.exists()
    ]
    existing_masks = (
        list(MASK_DIR.glob("ba_prpad_*.npz"))
        if MASK_DIR.exists()
        else []
    )

    if (existing_outputs or existing_masks) and not FORCE:
        details = [str(path) for path in existing_outputs]
        details.extend(str(path) for path in existing_masks[:10])
        raise FileExistsError(
            "BA-PRPAD clip-safe-v2 outputs already exist. Rename or remove only "
            "the 13a result files before rerunning:\n"
            + "\n".join(details)
        )

    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    MASK_DIR.mkdir(parents=True, exist_ok=True)

    time_rows: list[dict[str, Any]] = []
    case_rows: list[dict[str, Any]] = []
    audit_rows: list[dict[str, Any]] = []

    ordered = cases.sort_values(
        ["year", "region", "pilot_case_type", "case_uid"]
    ).reset_index(drop=True)

    for position, row in ordered.iterrows():
        case_uid = str(row["case_uid"])
        parcel_uid = str(row["parcel_uid"])
        case_type = str(row["pilot_case_type"])

        clean_path = Path(str(row["clean_case_path"]))
        reference_path = Path(str(row["reference_path"]))
        injected_path = Path(str(row["injected_case_path"]))

        for path in (clean_path, reference_path, injected_path):
            if not path.exists():
                raise FileNotFoundError(path)

        if sha256_file(clean_path) != str(row["clean_case_sha256"]):
            raise AssertionError(
                f"{case_uid}: clean-case hash mismatch"
            )
        if sha256_file(reference_path) != str(row["reference_sha256"]):
            raise AssertionError(
                f"{case_uid}: reference hash mismatch"
            )
        if sha256_file(injected_path) != str(row["injected_case_sha256"]):
            raise AssertionError(
                f"{case_uid}: injected-case hash mismatch"
            )

        with np.load(clean_path, allow_pickle=False) as clean:
            clean_ndvi = clean["ndvi_clean"].astype(
                np.float64,
                copy=True,
            )
            valid_mask = clean["valid_mask"].astype(
                bool,
                copy=True,
            )
            center_mask = clean["center_mask"].astype(
                bool,
                copy=True,
            )
            boundary_mask = clean["boundary_mask"].astype(
                bool,
                copy=True,
            )
            time_columns = clean["time_columns"].astype(str)

            if str(scalar(clean, "case_uid")) != case_uid:
                raise AssertionError(
                    f"{case_uid}: clean NPZ case_uid mismatch"
                )

        with np.load(reference_path, allow_pickle=False) as ref:
            reference_median = ref["reference_median"].astype(
                np.float64,
                copy=True,
            )
            reference_sigma = ref["reference_sigma_raw"].astype(
                np.float64,
                copy=True,
            )
            reference_valid_count = ref["reference_valid_count"].astype(
                np.int32,
                copy=True,
            )
            reference_time_columns = ref["time_columns"].astype(str)

            if str(scalar(ref, "case_uid")) != case_uid:
                raise AssertionError(
                    f"{case_uid}: reference NPZ case_uid mismatch"
                )

        with np.load(injected_path, allow_pickle=False) as injected:
            injected_ndvi = injected["ndvi_injected"].astype(
                np.float64,
                copy=True,
            )
            injected_valid_mask = injected["valid_mask"].astype(
                bool,
                copy=True,
            )
            injected_center_mask = injected["center_mask"].astype(
                bool,
                copy=True,
            )
            injected_boundary_mask = injected["boundary_mask"].astype(
                bool,
                copy=True,
            )
            injected_time_columns = injected["time_columns"].astype(str)
            phenological_pixel_gt = injected[
                "phenological_pixel_gt"
            ].astype(bool, copy=True)
            injection_time_gt_npz = injected[
                "injection_time_gt"
            ].astype(bool, copy=True)
            parcel_time_gt_npz = injected[
                "parcel_time_gt"
            ].astype(bool, copy=True)

            if str(scalar(injected, "case_uid")) != case_uid:
                raise AssertionError(
                    f"{case_uid}: injected NPZ case_uid mismatch"
                )

        if clean_ndvi.shape != injected_ndvi.shape:
            raise AssertionError(
                f"{case_uid}: clean/injected shapes differ"
            )
        if not np.array_equal(valid_mask, injected_valid_mask):
            raise AssertionError(
                f"{case_uid}: valid masks differ"
            )
        if not np.array_equal(center_mask, injected_center_mask):
            raise AssertionError(
                f"{case_uid}: center masks differ"
            )
        if not np.array_equal(boundary_mask, injected_boundary_mask):
            raise AssertionError(
                f"{case_uid}: boundary masks differ"
            )
        if not np.array_equal(time_columns, reference_time_columns):
            raise AssertionError(
                f"{case_uid}: clean/reference time columns differ"
            )
        if not np.array_equal(time_columns, injected_time_columns):
            raise AssertionError(
                f"{case_uid}: clean/injected time columns differ"
            )
        if not np.array_equal(valid_mask, np.isfinite(clean_ndvi)):
            raise AssertionError(
                f"{case_uid}: clean valid mask inconsistent"
            )
        if not np.array_equal(valid_mask, np.isfinite(injected_ndvi)):
            raise AssertionError(
                f"{case_uid}: injected valid mask inconsistent"
            )

        clean_result = compute_predictions(
            ndvi=clean_ndvi,
            center_mask=center_mask,
            boundary_mask=boundary_mask,
            reference_median=reference_median,
            reference_sigma=reference_sigma,
            reference_valid_count=reference_valid_count,
        )
        injected_result = compute_predictions(
            ndvi=injected_ndvi,
            center_mask=center_mask,
            boundary_mask=boundary_mask,
            reference_median=reference_median,
            reference_sigma=reference_sigma,
            reference_valid_count=reference_valid_count,
        )

        case_time_gt = (
            time_gt[
                time_gt["case_uid"].astype(str).eq(case_uid)
            ]
            .sort_values("t_index_zero_based")
            .reset_index(drop=True)
        )

        time_count = clean_ndvi.shape[1]
        if len(case_time_gt) != time_count:
            raise AssertionError(
                f"{case_uid}: GT time rows={len(case_time_gt)}, "
                f"expected={time_count}"
            )

        table_injection_gt = (
            case_time_gt["injection_time_gt"]
            .astype(bool)
            .to_numpy()
        )
        table_parcel_gt = (
            case_time_gt["parcel_time_gt"]
            .astype(bool)
            .to_numpy()
        )

        if not np.array_equal(
            table_injection_gt,
            injection_time_gt_npz,
        ):
            raise AssertionError(
                f"{case_uid}: injection GT table/NPZ mismatch"
            )
        if not np.array_equal(
            table_parcel_gt,
            parcel_time_gt_npz,
        ):
            raise AssertionError(
                f"{case_uid}: parcel GT table/NPZ mismatch"
            )

        mask_name = safe_mask_filename(case_uid)
        mask_path = MASK_DIR / mask_name

        np.savez_compressed(
            mask_path,
            clean_pixel_anomaly=clean_result[
                "pixel_anomaly"
            ].astype(np.bool_),
            injected_pixel_anomaly=injected_result[
                "pixel_anomaly"
            ].astype(np.bool_),
            clean_anomaly_score=clean_result[
                "anomaly_score"
            ].astype(np.float32),
            injected_anomaly_score=injected_result[
                "anomaly_score"
            ].astype(np.float32),
            clean_parcel_prediction=clean_result[
                "parcel_prediction"
            ].astype(np.bool_),
            injected_parcel_prediction=injected_result[
                "parcel_prediction"
            ].astype(np.bool_),
            parcel_time_gt=parcel_time_gt_npz.astype(np.bool_),
            injection_time_gt=injection_time_gt_npz.astype(np.bool_),
            phenological_pixel_gt=phenological_pixel_gt.astype(
                np.bool_
            ),
            center_mask=center_mask.astype(np.bool_),
            boundary_mask=boundary_mask.astype(np.bool_),
            valid_mask=valid_mask.astype(np.bool_),
            time_columns=np.asarray(time_columns, dtype="U16"),
            reference_median=reference_median.astype(np.float32),
            reference_sigma_raw=reference_sigma.astype(np.float32),
            reference_valid_count=reference_valid_count.astype(
                np.int32
            ),
            k=np.asarray(K, dtype=np.float64),
            tau=np.asarray(TAU, dtype=np.float64),
            center_weight=np.asarray(
                CENTER_WEIGHT,
                dtype=np.float64,
            ),
            boundary_weight=np.asarray(
                BOUNDARY_WEIGHT,
                dtype=np.float64,
            ),
            parcel_uid=np.asarray(parcel_uid, dtype="U256"),
            case_uid=np.asarray(case_uid, dtype="U384"),
            pilot_case_type=np.asarray(case_type, dtype="U64"),
        )
        mask_sha256 = sha256_file(mask_path)

        for time_index, time_column in enumerate(time_columns):
            time_rows.append(
                {
                    "year": str(row["year"]),
                    "region": str(row["region"]),
                    "experiment_id": (
                        f"{row['year']}_{row['region']}"
                    ),
                    "file": str(row["file"]),
                    "parcel_id": int(row["parcel_id"]),
                    "crop_label": int(row["crop_label"]),
                    "parcel_uid": parcel_uid,
                    "case_uid": case_uid,
                    "pilot_case_type": case_type,
                    "method": "BA-PRPAD",
                    "k": K,
                    "tau": TAU,
                    "center_weight": CENTER_WEIGHT,
                    "boundary_weight": BOUNDARY_WEIGHT,
                    "t_index_zero_based": time_index,
                    "t_index_one_based": time_index + 1,
                    "time_column": str(time_column),
                    "injection_time_gt": bool(
                        injection_time_gt_npz[time_index]
                    ),
                    "parcel_time_gt": bool(
                        parcel_time_gt_npz[time_index]
                    ),
                    "clean_center_valid_count": int(
                        clean_result[
                            "center_valid_count"
                        ][time_index]
                    ),
                    "clean_center_anomaly_count": int(
                        clean_result[
                            "center_anomaly_count"
                        ][time_index]
                    ),
                    "clean_center_anomaly_rate": float(
                        clean_result[
                            "center_anomaly_rate"
                        ][time_index]
                    ),
                    "clean_boundary_valid_count": int(
                        clean_result[
                            "boundary_valid_count"
                        ][time_index]
                    ),
                    "clean_boundary_anomaly_count": int(
                        clean_result[
                            "boundary_anomaly_count"
                        ][time_index]
                    ),
                    "clean_boundary_anomaly_rate": float(
                        clean_result[
                            "boundary_anomaly_rate"
                        ][time_index]
                    ),
                    "clean_all_valid_count": int(
                        clean_result[
                            "all_valid_count"
                        ][time_index]
                    ),
                    "clean_all_anomaly_count": int(
                        clean_result[
                            "all_anomaly_count"
                        ][time_index]
                    ),
                    "clean_all_anomaly_rate": float(
                        clean_result[
                            "all_anomaly_rate"
                        ][time_index]
                    ),
                    "clean_parcel_prediction": bool(
                        clean_result[
                            "parcel_prediction"
                        ][time_index]
                    ),
                    "injected_center_valid_count": int(
                        injected_result[
                            "center_valid_count"
                        ][time_index]
                    ),
                    "injected_center_anomaly_count": int(
                        injected_result[
                            "center_anomaly_count"
                        ][time_index]
                    ),
                    "injected_center_anomaly_rate": float(
                        injected_result[
                            "center_anomaly_rate"
                        ][time_index]
                    ),
                    "injected_boundary_valid_count": int(
                        injected_result[
                            "boundary_valid_count"
                        ][time_index]
                    ),
                    "injected_boundary_anomaly_count": int(
                        injected_result[
                            "boundary_anomaly_count"
                        ][time_index]
                    ),
                    "injected_boundary_anomaly_rate": float(
                        injected_result[
                            "boundary_anomaly_rate"
                        ][time_index]
                    ),
                    "injected_all_valid_count": int(
                        injected_result[
                            "all_valid_count"
                        ][time_index]
                    ),
                    "injected_all_anomaly_count": int(
                        injected_result[
                            "all_anomaly_count"
                        ][time_index]
                    ),
                    "injected_all_anomaly_rate": float(
                        injected_result[
                            "all_anomaly_rate"
                        ][time_index]
                    ),
                    "injected_parcel_prediction": bool(
                        injected_result[
                            "parcel_prediction"
                        ][time_index]
                    ),
                    "reference_median": float(
                        reference_median[time_index]
                    ),
                    "reference_sigma_raw": float(
                        reference_sigma[time_index]
                    ),
                    "reference_valid_count": int(
                        reference_valid_count[time_index]
                    ),
                }
            )

        event_mask = injection_time_gt_npz
        non_event_mask = ~event_mask

        clean_event_prediction = (
            clean_result["parcel_prediction"][event_mask]
            if event_mask.any()
            else np.asarray([], dtype=bool)
        )
        injected_event_prediction = (
            injected_result["parcel_prediction"][event_mask]
            if event_mask.any()
            else np.asarray([], dtype=bool)
        )

        zero_to_one = int(
            np.sum(
                (~clean_event_prediction)
                & injected_event_prediction
            )
        )
        one_to_one = int(
            np.sum(
                clean_event_prediction
                & injected_event_prediction
            )
        )
        zero_to_zero = int(
            np.sum(
                (~clean_event_prediction)
                & (~injected_event_prediction)
            )
        )
        one_to_zero = int(
            np.sum(
                clean_event_prediction
                & (~injected_event_prediction)
            )
        )

        phenology_truth_flat = phenological_pixel_gt.reshape(-1)
        injected_pixel_prediction_flat = injected_result[
            "pixel_anomaly"
        ].reshape(-1)
        valid_flat = valid_mask.reshape(-1)

        pixel_eval_mask = valid_flat

        pixel_metrics = binary_metrics(
            phenology_truth_flat[pixel_eval_mask],
            injected_pixel_prediction_flat[pixel_eval_mask],
        )

        case_rows.append(
            {
                "year": str(row["year"]),
                "region": str(row["region"]),
                "experiment_id": (
                    f"{row['year']}_{row['region']}"
                ),
                "file": str(row["file"]),
                "parcel_id": int(row["parcel_id"]),
                "crop_label": int(row["crop_label"]),
                "parcel_uid": parcel_uid,
                "case_uid": case_uid,
                "pilot_case_type": case_type,
                "method": "BA-PRPAD",
                "k": K,
                "tau": TAU,
                "center_weight": CENTER_WEIGHT,
                "boundary_weight": BOUNDARY_WEIGHT,
                "time_count": time_count,
                "event_time_count": int(event_mask.sum()),
                "parcel_positive_gt_count": int(
                    parcel_time_gt_npz.sum()
                ),
                "clean_parcel_positive_count": int(
                    clean_result["parcel_prediction"].sum()
                ),
                "injected_parcel_positive_count": int(
                    injected_result[
                        "parcel_prediction"
                    ].sum()
                ),
                "clean_event_positive_count": int(
                    clean_event_prediction.sum()
                ),
                "injected_event_positive_count": int(
                    injected_event_prediction.sum()
                ),
                "event_detected_any": bool(
                    injected_event_prediction.any()
                )
                if event_mask.any()
                else False,
                "event_detected_all": bool(
                    injected_event_prediction.all()
                )
                if event_mask.any()
                else False,
                "event_detection_fraction": float(
                    injected_event_prediction.mean()
                )
                if event_mask.any()
                else np.nan,
                "paired_event_zero_to_one": zero_to_one,
                "paired_event_one_to_one": one_to_one,
                "paired_event_zero_to_zero": zero_to_zero,
                "paired_event_one_to_zero": one_to_zero,
                "clean_non_event_positive_count": int(
                    clean_result[
                        "parcel_prediction"
                    ][non_event_mask].sum()
                ),
                "injected_non_event_positive_count": int(
                    injected_result[
                        "parcel_prediction"
                    ][non_event_mask].sum()
                ),
                "clean_max_center_anomaly_rate": float(
                    np.nanmax(
                        clean_result["center_anomaly_rate"]
                    )
                ),
                "injected_max_center_anomaly_rate": float(
                    np.nanmax(
                        injected_result[
                            "center_anomaly_rate"
                        ]
                    )
                ),
                "clean_max_boundary_anomaly_rate": float(
                    np.nanmax(
                        clean_result[
                            "boundary_anomaly_rate"
                        ]
                    )
                ),
                "injected_max_boundary_anomaly_rate": float(
                    np.nanmax(
                        injected_result[
                            "boundary_anomaly_rate"
                        ]
                    )
                ),
                "clean_max_parcel_segment_length": int(
                    longest_true_run(
                        clean_result["parcel_prediction"]
                    )
                ),
                "injected_max_parcel_segment_length": int(
                    longest_true_run(
                        injected_result[
                            "parcel_prediction"
                        ]
                    )
                ),
                "pixel_tp": int(pixel_metrics["tp"]),
                "pixel_fp": int(pixel_metrics["fp"]),
                "pixel_fn": int(pixel_metrics["fn"]),
                "pixel_tn": int(pixel_metrics["tn"]),
                "pixel_precision": float(
                    pixel_metrics["precision"]
                ),
                "pixel_recall": float(
                    pixel_metrics["recall"]
                ),
                "pixel_f1": float(pixel_metrics["f1"]),
                "prediction_mask_file": mask_name,
                "prediction_mask_path": str(
                    mask_path.resolve()
                ),
                "prediction_mask_sha256": mask_sha256,
            }
        )

        audit_rows.append(
            {
                "year": str(row["year"]),
                "region": str(row["region"]),
                "experiment_id": (
                    f"{row['year']}_{row['region']}"
                ),
                "case_uid": case_uid,
                "parcel_uid": parcel_uid,
                "pilot_case_type": case_type,
                "clean_hash_match": True,
                "reference_hash_match": True,
                "injected_hash_match": True,
                "time_columns_match": True,
                "valid_mask_match": True,
                "reference_all_valid": True,
                "prediction_mask_exists": mask_path.exists(),
                "prediction_mask_sha256": mask_sha256,
                "audit_passed": True,
            }
        )

        print(
            f"[{position + 1:03d}/120] "
            f"{str(row['year'])}_{str(row['region'])} "
            f"{case_type:16s} "
            f"clean_pos={int(clean_result['parcel_prediction'].sum()):2d} "
            f"injected_pos={int(injected_result['parcel_prediction'].sum()):2d} "
            f"event_detect={int(injected_event_prediction.sum()):d}/"
            f"{int(event_mask.sum()):d}"
        )

    time_predictions = pd.DataFrame(time_rows)
    case_summary = pd.DataFrame(case_rows)
    audit = pd.DataFrame(audit_rows)

    if len(case_summary) != 120:
        raise AssertionError(
            f"Case summary rows={len(case_summary)}, expected=120"
        )

    expected_time_rows = int(cases["time_count"].sum())
    if len(time_predictions) != expected_time_rows:
        raise AssertionError(
            f"Time rows={len(time_predictions)}, "
            f"expected={expected_time_rows}"
        )

    for frame, label, keys in (
        (case_summary, "case summary", ["case_uid"]),
        (
            time_predictions,
            "time predictions",
            ["case_uid", "t_index_zero_based"],
        ),
        (audit, "run audit", ["case_uid"]),
    ):
        duplicates = int(
            frame.duplicated(keys, keep=False).sum()
        )
        if duplicates:
            raise AssertionError(
                f"{label}: duplicate key rows={duplicates}"
            )

    missing_masks = int(
        (~case_summary["prediction_mask_path"].map(
            lambda value: Path(value).exists()
        )).sum()
    )
    if missing_masks:
        raise AssertionError(
            f"Missing prediction-mask files={missing_masks}"
        )

    if not audit["audit_passed"].all():
        raise AssertionError(
            "Some BA-PRPAD pilot cases did not pass run audit."
        )

    metrics_rows: list[dict[str, Any]] = []

    all_truth = (
        time_predictions["parcel_time_gt"]
        .astype(bool)
        .to_numpy()
    )
    all_injected_prediction = (
        time_predictions["injected_parcel_prediction"]
        .astype(bool)
        .to_numpy()
    )
    all_clean_prediction = (
        time_predictions["clean_parcel_prediction"]
        .astype(bool)
        .to_numpy()
    )

    add_metric_row(
        metrics_rows,
        level="parcel_time",
        subset="all_cases",
        source="injected",
        truth=all_truth,
        prediction=all_injected_prediction,
    )
    add_metric_row(
        metrics_rows,
        level="parcel_time",
        subset="all_cases",
        source="clean_copy",
        truth=all_truth,
        prediction=all_clean_prediction,
    )

    for case_type in (
        "core_level_shift",
        "boundary_only",
        "clean_control",
    ):
        subset_mask = (
            time_predictions["pilot_case_type"]
            .eq(case_type)
            .to_numpy()
        )
        add_metric_row(
            metrics_rows,
            level="parcel_time",
            subset=case_type,
            source="injected",
            truth=all_truth[subset_mask],
            prediction=all_injected_prediction[subset_mask],
        )
        add_metric_row(
            metrics_rows,
            level="parcel_time",
            subset=case_type,
            source="clean_copy",
            truth=all_truth[subset_mask],
            prediction=all_clean_prediction[subset_mask],
        )

    event_truth = (
        events["phenological_event_gt"]
        .astype(bool)
        .to_numpy()
    )
    event_case_map = case_summary.set_index("case_uid")

    injected_event_prediction = np.asarray(
        [
            bool(event_case_map.loc[str(case_uid), "event_detected_any"])
            for case_uid in events["case_uid"].astype(str)
        ],
        dtype=bool,
    )

    clean_event_prediction = np.asarray(
        [
            bool(
                event_case_map.loc[
                    str(case_uid),
                    "clean_event_positive_count",
                ]
                > 0
            )
            for case_uid in events["case_uid"].astype(str)
        ],
        dtype=bool,
    )

    add_metric_row(
        metrics_rows,
        level="event",
        subset="all_cases",
        source="injected",
        truth=event_truth,
        prediction=injected_event_prediction,
    )
    add_metric_row(
        metrics_rows,
        level="event",
        subset="all_cases",
        source="clean_copy",
        truth=event_truth,
        prediction=clean_event_prediction,
    )

    phenology_cases = case_summary[
        case_summary["pilot_case_type"].eq("core_level_shift")
    ]
    core_event_truth = np.ones(
        len(phenology_cases),
        dtype=bool,
    )
    core_event_prediction = (
        phenology_cases["event_detected_any"]
        .astype(bool)
        .to_numpy()
    )
    add_metric_row(
        metrics_rows,
        level="event",
        subset="core_level_shift",
        source="injected",
        truth=core_event_truth,
        prediction=core_event_prediction,
    )

    for negative_type in (
        "boundary_only",
        "clean_control",
    ):
        negative_cases = case_summary[
            case_summary["pilot_case_type"].eq(negative_type)
        ]
        negative_truth = np.zeros(
            len(negative_cases),
            dtype=bool,
        )

        if negative_type == "boundary_only":
            negative_prediction = (
                negative_cases["event_detected_any"]
                .astype(bool)
                .to_numpy()
            )
        else:
            negative_prediction = (
                negative_cases[
                    "injected_parcel_positive_count"
                ]
                .gt(0)
                .to_numpy()
            )

        add_metric_row(
            metrics_rows,
            level="case",
            subset=negative_type,
            source="injected",
            truth=negative_truth,
            prediction=negative_prediction,
        )

    metrics = pd.DataFrame(metrics_rows)

    time_predictions = time_predictions.sort_values(
        ["year", "region", "case_uid", "t_index_zero_based"]
    ).reset_index(drop=True)
    case_summary = case_summary.sort_values(
        ["year", "region", "pilot_case_type", "case_uid"]
    ).reset_index(drop=True)
    metrics = metrics.sort_values(
        ["level", "subset", "source"]
    ).reset_index(drop=True)
    audit = audit.sort_values(
        ["year", "region", "pilot_case_type", "case_uid"]
    ).reset_index(drop=True)

    save_dataframe_npy(time_predictions, TIME_NPY)
    time_predictions.to_csv(
        TIME_CSV,
        index=False,
        encoding="utf-8-sig",
    )

    save_dataframe_npy(case_summary, CASE_NPY)
    case_summary.to_csv(
        CASE_CSV,
        index=False,
        encoding="utf-8-sig",
    )

    save_dataframe_npy(metrics, METRICS_NPY)
    metrics.to_csv(
        METRICS_CSV,
        index=False,
        encoding="utf-8-sig",
    )

    save_dataframe_npy(audit, AUDIT_NPY)
    audit.to_csv(
        AUDIT_CSV,
        index=False,
        encoding="utf-8-sig",
    )

    payload = {
        "status": "passed",
        "created_at": datetime.now().isoformat(
            timespec="seconds"
        ),
        "project_root": str(PROJECT_ROOT),
        "pilot_directory": str(PILOT_DIR),
        "result_directory": str(RESULT_DIR),
        "independent_benchmark_audit": {
            "path": str(INDEPENDENT_AUDIT_PATH),
            "sha256": sha256_file(INDEPENDENT_AUDIT_PATH),
            "status": independent_audit.get("status"),
            "audited_cases": independent_audit.get(
                "audited_cases"
            ),
            "failed_case_rows": independent_audit.get(
                "failed_case_rows"
            ),
            "maximum_case_clip_ratio": independent_audit.get(
                "independent_maximum_case_clip_ratio"
            ),
            "maximum_event_time_clip_ratio": independent_audit.get(
                "independent_maximum_event_time_clip_ratio"
            ),
        },
        "method": "BA-PRPAD",
        "parameters": {
            "k": K,
            "tau": TAU,
            "center_weight": CENTER_WEIGHT,
            "boundary_weight": BOUNDARY_WEIGHT,
            "min_reference_valid_count": (
                MIN_REFERENCE_VALID_COUNT
            ),
            "reference_mode": "leave_one_out_crop_core",
            "pixel_decision": (
                "abs(x-ref_median) > "
                "K*reference_sigma*pixel_weight"
            ),
            "parcel_vote": (
                "anomalous_valid_center_pixels / "
                "valid_center_pixels >= tau"
            ),
        },
        "case_rows": int(len(case_summary)),
        "time_rows": int(len(time_predictions)),
        "metric_rows": int(len(metrics)),
        "prediction_mask_files": int(
            len(list(MASK_DIR.glob("ba_prpad_*.npz")))
        ),
        "missing_prediction_mask_files": missing_masks,
        "failed_audit_rows": int(
            (~audit["audit_passed"]).sum()
        ),
        "clean_total_parcel_positive_times": int(
            time_predictions[
                "clean_parcel_prediction"
            ].sum()
        ),
        "injected_total_parcel_positive_times": int(
            time_predictions[
                "injected_parcel_prediction"
            ].sum()
        ),
        "ground_truth_parcel_positive_times": int(
            time_predictions["parcel_time_gt"].sum()
        ),
        "core_events_detected_any": int(
            case_summary.loc[
                case_summary["pilot_case_type"].eq(
                    "core_level_shift"
                ),
                "event_detected_any",
            ].sum()
        ),
        "boundary_controls_triggered": int(
            case_summary.loc[
                case_summary["pilot_case_type"].eq(
                    "boundary_only"
                ),
                "event_detected_any",
            ].sum()
        ),
        "clean_controls_triggered": int(
            case_summary.loc[
                case_summary["pilot_case_type"].eq(
                    "clean_control"
                ),
                "injected_parcel_positive_count",
            ].gt(0).sum()
        ),
        "paired_event_zero_to_one": int(
            case_summary["paired_event_zero_to_one"].sum()
        ),
        "paired_event_one_to_one": int(
            case_summary["paired_event_one_to_one"].sum()
        ),
        "paired_event_zero_to_zero": int(
            case_summary["paired_event_zero_to_zero"].sum()
        ),
        "paired_event_one_to_zero": int(
            case_summary["paired_event_one_to_zero"].sum()
        ),
    }

    AUDIT_JSON.write_text(
        json.dumps(
            payload,
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    print("\n" + "=" * 120)
    print("BA-PRPAD CLIP-SAFE PILOT V2 RUN PASSED")
    print("=" * 120)
    print(f"Case rows                    : {len(case_summary):,}")
    print(f"Time rows                    : {len(time_predictions):,}")
    print(
        f"Prediction mask files        : "
        f"{len(list(MASK_DIR.glob('ba_prpad_*.npz'))):,}"
    )
    print(f"Missing mask files           : {missing_masks:,}")
    print(
        f"Ground-truth positive times  : "
        f"{int(time_predictions['parcel_time_gt'].sum()):,}"
    )
    print(
        f"Clean-copy positive times    : "
        f"{int(time_predictions['clean_parcel_prediction'].sum()):,}"
    )
    print(
        f"Injected-copy positive times : "
        f"{int(time_predictions['injected_parcel_prediction'].sum()):,}"
    )
    print(
        f"Core events detected         : "
        f"{int(case_summary.loc[case_summary['pilot_case_type'].eq('core_level_shift'), 'event_detected_any'].sum())}"
        f"/48"
    )
    print(
        f"Boundary controls triggered  : "
        f"{int(case_summary.loc[case_summary['pilot_case_type'].eq('boundary_only'), 'event_detected_any'].sum())}"
        f"/36"
    )
    print(
        f"Clean controls triggered     : "
        f"{int(case_summary.loc[case_summary['pilot_case_type'].eq('clean_control'), 'injected_parcel_positive_count'].gt(0).sum())}"
        f"/36"
    )
    print(
        f"Paired event 0->1            : "
        f"{int(case_summary['paired_event_zero_to_one'].sum()):,}"
    )
    print(
        f"Paired event 1->1            : "
        f"{int(case_summary['paired_event_one_to_one'].sum()):,}"
    )
    print(
        f"Paired event 0->0            : "
        f"{int(case_summary['paired_event_zero_to_zero'].sum()):,}"
    )
    print(
        f"Paired event 1->0            : "
        f"{int(case_summary['paired_event_one_to_zero'].sum()):,}"
    )
    print(f"Metrics NPY                  : {METRICS_NPY}")
    print(f"Run audit JSON               : {AUDIT_JSON}")


if __name__ == "__main__":
    main()
