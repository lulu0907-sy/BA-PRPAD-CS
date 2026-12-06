# -*- coding: utf-8 -*-
"""Stage 16b: run frozen BA-PRPAD on the audited 576-case benchmark.

The scientific implementation is identical to the independently validated
clip-safe-v2 BA-PRPAD runner:

    K = 2.0
    parcel vote tau = 0.40
    center weight = 1.0
    boundary weight = 1.5
    reference mode = frozen leave-one-out crop-core median/MAD

This full-benchmark runner:
- requires the passed Stage-16a preflight;
- requires the passed Stage-15f independent benchmark audit;
- evaluates clean and generated copies of all 576 cases;
- writes one checkpoint per year-region unit;
- reuses valid unit checkpoints on rerun;
- preserves pixel masks, parcel-time predictions, case summaries and audits;
- treats a time step as evaluable only when the frozen reference median and
  sigma are finite, sigma is positive and the valid reference count is at
  least 10;
- excludes non-evaluable reference times from pixel/time metrics instead of
  aborting the entire case;
- requires every injected and parcel-positive ground-truth time to remain
  reference-evaluable;
- does not run the four comparison baselines.

Outputs
-------
output_npy_v1/16_full_benchmark_results_v1/full_benchmark_five_methods/
    ba_prpad_k2p0_tau0p4_bw1p5/
        unit_runs/<year_region>/
        prediction_masks/<year_region>/
        ba_prpad_full_time_predictions.npy/.csv
        ba_prpad_full_case_summary.npy/.csv
        ba_prpad_full_raw_metrics.npy/.csv
        ba_prpad_full_run_audit.npy/.csv/.json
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


UNITS = (
    ("2019", "TCG"),
    ("2019", "TCF"),
    ("2019", "TDG"),
    ("2020", "TCG"),
    ("2020", "TCF"),
    ("2020", "TDG"),
)

EXPECTED_CASES = 576
EXPECTED_CASES_PER_UNIT = 96
EXPECTED_TIME_ROWS = 21333

BENCHMARK_DIR = (
    OUTPUT_ROOT
    / "12_semisynthetic_benchmark_v1"
)
GENERATED_DIR = (
    BENCHMARK_DIR
    / "generated_cases_v1"
)
CASE_INDEX_PATH = (
    GENERATED_DIR
    / "full_generated_case_index.npy"
)
TIME_GT_PATH = (
    GENERATED_DIR
    / "full_parcel_time_ground_truth.npy"
)
EVENT_GT_PATH = (
    GENERATED_DIR
    / "full_event_ground_truth.npy"
)
INDEPENDENT_AUDIT_PATH = (
    BENCHMARK_DIR
    / "independent_audit_full_v1"
    / "full_benchmark_independent_audit.json"
)

RESULT_ROOT = (
    OUTPUT_ROOT
    / "16_full_benchmark_results_v1"
    / "full_benchmark_five_methods"
)
PREFLIGHT_MANIFEST_PATH = (
    RESULT_ROOT
    / "preflight"
    / "full_five_method_preflight_manifest.json"
)

RESULT_DIR = (
    RESULT_ROOT
    / "ba_prpad_k2p0_tau0p4_bw1p5"
)
UNIT_ROOT = RESULT_DIR / "unit_runs"
MASK_DIR = RESULT_DIR / "prediction_masks"
INCOMPLETE_ROOT = (
    RESULT_DIR
    / "_incomplete_unit_runs"
)

TIME_NPY = RESULT_DIR / "ba_prpad_full_time_predictions.npy"
TIME_CSV = RESULT_DIR / "ba_prpad_full_time_predictions.csv"

CASE_NPY = RESULT_DIR / "ba_prpad_full_case_summary.npy"
CASE_CSV = RESULT_DIR / "ba_prpad_full_case_summary.csv"

METRICS_NPY = RESULT_DIR / "ba_prpad_full_raw_metrics.npy"
METRICS_CSV = RESULT_DIR / "ba_prpad_full_raw_metrics.csv"

AUDIT_NPY = RESULT_DIR / "ba_prpad_full_run_audit.npy"
AUDIT_CSV = RESULT_DIR / "ba_prpad_full_run_audit.csv"
AUDIT_JSON = RESULT_DIR / "ba_prpad_full_run_audit.json"

FORCE_FINAL = False
FORCE_UNITS: set[str] = set()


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

    if not reference_time_valid.any():
        raise AssertionError(
            "No time step has a valid frozen reference."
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



def require_path(path: Path) -> None:
    if not path.exists():
        raise FileNotFoundError(path)


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(
        path.read_text(encoding="utf-8")
    )


def save_table(
    frame: pd.DataFrame,
    npy_path: Path,
    csv_path: Path,
) -> None:
    save_dataframe_npy(frame, npy_path)
    frame.to_csv(
        csv_path,
        index=False,
        encoding="utf-8-sig",
    )


def unit_paths(
    unit_name: str,
) -> dict[str, Path]:
    unit_dir = UNIT_ROOT / unit_name
    return {
        "dir": unit_dir,
        "time": unit_dir / "ba_prpad_unit_time_predictions.npy",
        "case": unit_dir / "ba_prpad_unit_case_summary.npy",
        "audit": unit_dir / "ba_prpad_unit_run_audit.npy",
        "manifest": unit_dir / "ba_prpad_unit_manifest.json",
        "mask_dir": MASK_DIR / unit_name,
    }


def move_incomplete_unit(
    directory: Path,
    *,
    category: str,
) -> None:
    if not directory.exists():
        return

    INCOMPLETE_ROOT.mkdir(
        parents=True,
        exist_ok=True,
    )
    stamp = datetime.now().strftime(
        "%Y%m%d_%H%M%S_%f"
    )
    destination = (
        INCOMPLETE_ROOT
        / f"{category}_{directory.name}_{stamp}"
    )
    directory.rename(destination)


def checkpoint_is_valid(
    *,
    unit_name: str,
    case_index_sha256: str,
    independent_audit_sha256: str,
) -> bool:
    paths = unit_paths(unit_name)

    for key in (
        "time",
        "case",
        "audit",
        "manifest",
    ):
        if not paths[key].exists():
            return False

    try:
        manifest = load_json(
            paths["manifest"]
        )

        if manifest.get("status") != "passed":
            return False

        if manifest.get("unit") != unit_name:
            return False

        if manifest.get(
            "case_index_sha256"
        ) != case_index_sha256:
            return False

        if manifest.get(
            "independent_audit_sha256"
        ) != independent_audit_sha256:
            return False

        time_frame = read_table(
            paths["time"]
        )
        case_frame = read_table(
            paths["case"]
        )
        audit_frame = read_table(
            paths["audit"]
        )

        if len(case_frame) != EXPECTED_CASES_PER_UNIT:
            return False

        if len(audit_frame) != EXPECTED_CASES_PER_UNIT:
            return False

        if len(time_frame) != int(
            case_frame["time_count"].sum()
        ):
            return False

        if not audit_frame[
            "audit_passed"
        ].astype(bool).all():
            return False

        for key in (
            "time",
            "case",
            "audit",
        ):
            if sha256_file(
                paths[key]
            ) != manifest[
                "output_hashes"
            ][key]:
                return False

        if not case_frame[
            "prediction_mask_path"
        ].map(
            lambda value: Path(
                str(value)
            ).exists()
        ).all():
            return False

        if len(
            list(
                paths[
                    "mask_dir"
                ].glob(
                    "ba_prpad_*.npz"
                )
            )
        ) != EXPECTED_CASES_PER_UNIT:
            return False

        return True

    except Exception:
        return False


def run_case_block(
    *,
    ordered: pd.DataFrame,
    time_gt: pd.DataFrame,
    events: pd.DataFrame,
    mask_dir: Path,
) -> tuple[
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame,
]:
    mask_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    time_rows: list[dict[str, Any]] = []
    case_rows: list[dict[str, Any]] = []
    audit_rows: list[dict[str, Any]] = []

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

        reference_time_valid = clean_result[
            "reference_time_valid"
        ].astype(bool)

        if np.any(
            table_injection_gt
            & ~reference_time_valid
        ):
            bad = np.flatnonzero(
                table_injection_gt
                & ~reference_time_valid
            ).tolist()
            raise AssertionError(
                f"{case_uid}: injection GT occurs at invalid "
                f"reference times {bad}"
            )

        if np.any(
            table_parcel_gt
            & ~reference_time_valid
        ):
            bad = np.flatnonzero(
                table_parcel_gt
                & ~reference_time_valid
            ).tolist()
            raise AssertionError(
                f"{case_uid}: parcel GT occurs at invalid "
                f"reference times {bad}"
            )

        mask_name = safe_mask_filename(case_uid)
        mask_path = mask_dir / mask_name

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
            reference_time_valid=clean_result[
                "reference_time_valid"
            ].astype(np.bool_),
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
                    "reference_time_valid": bool(
                        reference_time_valid[
                            time_index
                        ]
                    ),
                    "evaluation_time_valid": bool(
                        reference_time_valid[
                            time_index
                        ]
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

        reference_eval_flat = np.broadcast_to(
            reference_time_valid[
                None,
                :,
            ],
            valid_mask.shape,
        ).reshape(-1)

        pixel_eval_mask = (
            valid_flat
            & reference_eval_flat
        )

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
                "reference_valid_time_count": int(
                    reference_time_valid.sum()
                ),
                "reference_invalid_time_count": int(
                    (~reference_time_valid).sum()
                ),
                "event_reference_all_valid": bool(
                    reference_time_valid[
                        event_mask
                    ].all()
                )
                if event_mask.any()
                else True,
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
                "reference_has_valid_times": bool(
                    reference_time_valid.any()
                ),
                "reference_all_valid": bool(
                    reference_time_valid.all()
                ),
                "reference_valid_time_count": int(
                    reference_time_valid.sum()
                ),
                "reference_invalid_time_count": int(
                    (~reference_time_valid).sum()
                ),
                "event_reference_all_valid": bool(
                    reference_time_valid[
                        event_mask
                    ].all()
                )
                if event_mask.any()
                else True,
                "prediction_mask_exists": mask_path.exists(),
                "prediction_mask_sha256": mask_sha256,
                "audit_passed": True,
            }
        )

        print(
            f"[{position + 1:03d}/{len(ordered):03d}] "
            f"{str(row['year'])}_{str(row['region'])} "
            f"{case_type:16s} "
            f"clean_pos={int(clean_result['parcel_prediction'].sum()):2d} "
            f"injected_pos={int(injected_result['parcel_prediction'].sum()):2d} "
            f"event_detect={int(injected_event_prediction.sum()):d}/"
            f"{int(event_mask.sum()):d} "
            f"ref_valid={int(reference_time_valid.sum()):d}/"
            f"{len(reference_time_valid):d}"
        )

    time_predictions = pd.DataFrame(
        time_rows
    )
    case_summary = pd.DataFrame(
        case_rows
    )
    audit = pd.DataFrame(
        audit_rows
    )

    if len(case_summary) != len(ordered):
        raise AssertionError(
            f"Case summary rows={len(case_summary)}, "
            f"expected={len(ordered)}"
        )

    expected_time_rows = int(
        ordered["time_count"].sum()
    )

    if len(time_predictions) != expected_time_rows:
        raise AssertionError(
            f"Time rows={len(time_predictions)}, "
            f"expected={expected_time_rows}"
        )

    for frame, label, keys in (
        (
            case_summary,
            "case summary",
            ["case_uid"],
        ),
        (
            time_predictions,
            "time predictions",
            [
                "case_uid",
                "t_index_zero_based",
            ],
        ),
        (
            audit,
            "run audit",
            ["case_uid"],
        ),
    ):
        duplicates = int(
            frame.duplicated(
                keys,
                keep=False,
            ).sum()
        )

        if duplicates:
            raise AssertionError(
                f"{label}: duplicate key rows={duplicates}"
            )

    if not audit[
        "audit_passed"
    ].astype(bool).all():
        raise AssertionError(
            "At least one BA-PRPAD case failed its run audit."
        )

    time_predictions = (
        time_predictions.sort_values(
            [
                "year",
                "region",
                "case_uid",
                "t_index_zero_based",
            ]
        ).reset_index(drop=True)
    )

    case_summary = (
        case_summary.sort_values(
            [
                "year",
                "region",
                "pilot_case_type",
                "case_uid",
            ]
        ).reset_index(drop=True)
    )

    audit = audit.sort_values(
        [
            "year",
            "region",
            "pilot_case_type",
            "case_uid",
        ]
    ).reset_index(drop=True)

    return (
        time_predictions,
        case_summary,
        audit,
    )


def build_metrics(
    *,
    time_predictions: pd.DataFrame,
    case_summary: pd.DataFrame,
    events: pd.DataFrame,
) -> pd.DataFrame:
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
    evaluation_valid = (
        time_predictions[
            "reference_time_valid"
        ]
        .astype(bool)
        .to_numpy()
    )

    if not evaluation_valid.any():
        raise AssertionError(
            "No evaluable BA-PRPAD parcel-time rows."
        )

    if np.any(
        all_truth
        & ~evaluation_valid
    ):
        bad = int(
            np.sum(
                all_truth
                & ~evaluation_valid
            )
        )
        raise AssertionError(
            f"{bad} positive parcel-time GT rows are not "
            "reference-evaluable."
        )

    add_metric_row(
        metrics_rows,
        level="parcel_time",
        subset="all_cases",
        source="injected",
        truth=all_truth[
            evaluation_valid
        ],
        prediction=all_injected_prediction[
            evaluation_valid
        ],
    )
    add_metric_row(
        metrics_rows,
        level="parcel_time",
        subset="all_cases",
        source="clean_copy",
        truth=all_truth[
            evaluation_valid
        ],
        prediction=all_clean_prediction[
            evaluation_valid
        ],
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
        subset_eval = (
            subset_mask
            & evaluation_valid
        )
        add_metric_row(
            metrics_rows,
            level="parcel_time",
            subset=case_type,
            source="injected",
            truth=all_truth[
                subset_eval
            ],
            prediction=all_injected_prediction[
                subset_eval
            ],
        )
        add_metric_row(
            metrics_rows,
            level="parcel_time",
            subset=case_type,
            source="clean_copy",
            truth=all_truth[
                subset_eval
            ],
            prediction=all_clean_prediction[
                subset_eval
            ],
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

    return metrics.sort_values(
        [
            "level",
            "subset",
            "source",
        ]
    ).reset_index(drop=True)


def main() -> None:
    print("=" * 120)
    print("STAGE 16B — RUN BA-PRPAD ON FULL 576-CASE BENCHMARK")
    print("=" * 120)
    print(f"Project root       : {PROJECT_ROOT}")
    print(f"Case index         : {CASE_INDEX_PATH}")
    print(f"Parcel-time GT     : {TIME_GT_PATH}")
    print(f"Event GT           : {EVENT_GT_PATH}")
    print(f"Result directory   : {RESULT_DIR}")
    print(f"K                  : {K}")
    print(f"Tau                : {TAU}")
    print(f"Center weight      : {CENTER_WEIGHT}")
    print(f"Boundary weight    : {BOUNDARY_WEIGHT}")
    print(f"Force final        : {FORCE_FINAL}")
    print(f"Force units        : {sorted(FORCE_UNITS)}")
    print("=" * 120)

    for path in (
        CASE_INDEX_PATH,
        TIME_GT_PATH,
        EVENT_GT_PATH,
        INDEPENDENT_AUDIT_PATH,
        PREFLIGHT_MANIFEST_PATH,
    ):
        require_path(path)

    preflight = load_json(
        PREFLIGHT_MANIFEST_PATH
    )
    independent_audit = load_json(
        INDEPENDENT_AUDIT_PATH
    )

    if preflight.get("status") != "passed":
        raise AssertionError(
            "Stage-16a five-method preflight did not pass."
        )

    if bool(
        preflight.get(
            "detector_run",
            True,
        )
    ):
        raise AssertionError(
            "Stage-16a preflight unexpectedly marks a detector as run."
        )

    if independent_audit.get(
        "status"
    ) != "passed":
        raise AssertionError(
            "Stage-15f independent benchmark audit did not pass."
        )

    if not bool(
        independent_audit.get(
            "independent_audit_completed",
            False,
        )
    ):
        raise AssertionError(
            "Stage-15f independent audit is not marked complete."
        )

    counts = independent_audit.get(
        "counts",
        {}
    )

    if int(
        counts.get(
            "audited_cases",
            -1,
        )
    ) != EXPECTED_CASES:
        raise AssertionError(
            "Independent audit case count is not 576."
        )

    if int(
        counts.get(
            "failed_cases",
            -1,
        )
    ) != 0:
        raise AssertionError(
            "Independent audit contains failed cases."
        )

    if float(
        independent_audit.get(
            "maximum_case_clip_ratio",
            float("inf"),
        )
    ) > 0.05 + 1e-12:
        raise AssertionError(
            "Independent maximum case clipping exceeds 5%."
        )

    if float(
        independent_audit.get(
            "maximum_time_clip_ratio",
            float("inf"),
        )
    ) > 0.10 + 1e-12:
        raise AssertionError(
            "Independent maximum event-time clipping exceeds 10%."
        )

    cases = read_table(
        CASE_INDEX_PATH
    )
    time_gt = read_table(
        TIME_GT_PATH
    )
    events = read_table(
        EVENT_GT_PATH
    )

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
            "case_type",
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
        "full_generated_case_index",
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
        "full_parcel_time_ground_truth",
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
        "full_event_ground_truth",
    )

    if len(cases) != EXPECTED_CASES:
        raise AssertionError(
            f"Expected {EXPECTED_CASES} cases, found {len(cases)}"
        )

    if len(time_gt) != EXPECTED_TIME_ROWS:
        raise AssertionError(
            f"Expected {EXPECTED_TIME_ROWS} time rows, "
            f"found {len(time_gt)}"
        )

    if len(events) != EXPECTED_CASES:
        raise AssertionError(
            f"Expected {EXPECTED_CASES} event rows, "
            f"found {len(events)}"
        )

    final_outputs = (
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

    existing_final = [
        path
        for path in final_outputs
        if path.exists()
    ]

    if (
        existing_final
        and not FORCE_FINAL
    ):
        raise FileExistsError(
            "Final Stage-16b outputs already exist. "
            "Unit checkpoints are preserved. Archive only the final "
            "aggregate files before rebuilding:\n"
            + "\n".join(
                str(path)
                for path in existing_final
            )
        )

    if FORCE_FINAL:
        for path in existing_final:
            path.unlink()

    RESULT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )
    UNIT_ROOT.mkdir(
        parents=True,
        exist_ok=True,
    )
    MASK_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    case_index_sha256 = sha256_file(
        CASE_INDEX_PATH
    )
    independent_audit_sha256 = sha256_file(
        INDEPENDENT_AUDIT_PATH
    )

    all_time: list[pd.DataFrame] = []
    all_case: list[pd.DataFrame] = []
    all_audit: list[pd.DataFrame] = []
    unit_manifests: list[
        dict[str, Any]
    ] = []

    for year, region in UNITS:
        unit_name = f"{year}_{region}"
        paths = unit_paths(
            unit_name
        )

        unit_cases = cases[
            cases["year"].astype(str).eq(
                year
            )
            & cases["region"].astype(str).eq(
                region
            )
        ].copy()

        if len(unit_cases) != EXPECTED_CASES_PER_UNIT:
            raise AssertionError(
                f"{unit_name}: cases={len(unit_cases)}, "
                f"expected={EXPECTED_CASES_PER_UNIT}"
            )

        if (
            unit_name not in FORCE_UNITS
            and checkpoint_is_valid(
                unit_name=unit_name,
                case_index_sha256=(
                    case_index_sha256
                ),
                independent_audit_sha256=(
                    independent_audit_sha256
                ),
            )
        ):
            unit_time = read_table(
                paths["time"]
            )
            unit_case = read_table(
                paths["case"]
            )
            unit_audit = read_table(
                paths["audit"]
            )
            unit_manifest = load_json(
                paths["manifest"]
            )

            print(
                f"[{unit_name}] valid BA-PRPAD checkpoint reused"
            )

        else:
            if paths["dir"].exists():
                move_incomplete_unit(
                    paths["dir"],
                    category="unit",
                )

            if paths["mask_dir"].exists():
                move_incomplete_unit(
                    paths["mask_dir"],
                    category="masks",
                )

            paths["dir"].mkdir(
                parents=True,
                exist_ok=True,
            )
            paths["mask_dir"].mkdir(
                parents=True,
                exist_ok=True,
            )

            ordered = unit_cases.sort_values(
                [
                    "pilot_case_type",
                    "case_uid",
                ]
            ).reset_index(drop=True)

            print("\n" + "#" * 120)
            print(
                f"RUN BA-PRPAD UNIT: {unit_name}"
            )
            print("#" * 120)

            (
                unit_time,
                unit_case,
                unit_audit,
            ) = run_case_block(
                ordered=ordered,
                time_gt=time_gt,
                events=events,
                mask_dir=paths[
                    "mask_dir"
                ],
            )

            save_table(
                unit_time,
                paths["time"],
                paths["time"].with_suffix(
                    ".csv"
                ),
            )
            save_table(
                unit_case,
                paths["case"],
                paths["case"].with_suffix(
                    ".csv"
                ),
            )
            save_table(
                unit_audit,
                paths["audit"],
                paths["audit"].with_suffix(
                    ".csv"
                ),
            )

            unit_manifest = {
                "status": "passed",
                "created_at": datetime.now().isoformat(
                    timespec="seconds"
                ),
                "unit": unit_name,
                "case_index_sha256": (
                    case_index_sha256
                ),
                "independent_audit_sha256": (
                    independent_audit_sha256
                ),
                "case_rows": int(
                    len(unit_case)
                ),
                "time_rows": int(
                    len(unit_time)
                ),
                "audit_rows": int(
                    len(unit_audit)
                ),
                "prediction_mask_files": int(
                    len(
                        list(
                            paths[
                                "mask_dir"
                            ].glob(
                                "ba_prpad_*.npz"
                            )
                        )
                    )
                ),
                "clean_positive_times": int(
                    unit_time[
                        "clean_parcel_prediction"
                    ].sum()
                ),
                "injected_positive_times": int(
                    unit_time[
                        "injected_parcel_prediction"
                    ].sum()
                ),
                "ground_truth_positive_times": int(
                    unit_time[
                        "parcel_time_gt"
                    ].sum()
                ),
                "reference_evaluable_time_rows": int(
                    unit_time[
                        "reference_time_valid"
                    ].sum()
                ),
                "reference_invalid_time_rows": int(
                    (
                        ~unit_time[
                            "reference_time_valid"
                        ].astype(bool)
                    ).sum()
                ),
                "cases_with_invalid_reference_times": int(
                    unit_case[
                        "reference_invalid_time_count"
                    ].gt(0).sum()
                ),
                "positive_gt_at_invalid_reference_times": int(
                    (
                        unit_time[
                            "parcel_time_gt"
                        ].astype(bool)
                        & ~unit_time[
                            "reference_time_valid"
                        ].astype(bool)
                    ).sum()
                ),
                "failed_audit_rows": int(
                    (
                        ~unit_audit[
                            "audit_passed"
                        ].astype(bool)
                    ).sum()
                ),
                "output_hashes": {
                    "time": sha256_file(
                        paths["time"]
                    ),
                    "case": sha256_file(
                        paths["case"]
                    ),
                    "audit": sha256_file(
                        paths["audit"]
                    ),
                },
            }

            paths[
                "manifest"
            ].write_text(
                json.dumps(
                    unit_manifest,
                    ensure_ascii=False,
                    indent=2,
                ),
                encoding="utf-8",
            )

            print(
                f"[{unit_name}] BA-PRPAD UNIT CHECKPOINT PASSED"
            )

        all_time.append(
            unit_time
        )
        all_case.append(
            unit_case
        )
        all_audit.append(
            unit_audit
        )
        unit_manifests.append(
            unit_manifest
        )

    time_predictions = pd.concat(
        all_time,
        ignore_index=True,
    ).sort_values(
        [
            "year",
            "region",
            "case_uid",
            "t_index_zero_based",
        ]
    ).reset_index(drop=True)

    case_summary = pd.concat(
        all_case,
        ignore_index=True,
    ).sort_values(
        [
            "year",
            "region",
            "pilot_case_type",
            "case_uid",
        ]
    ).reset_index(drop=True)

    audit = pd.concat(
        all_audit,
        ignore_index=True,
    ).sort_values(
        [
            "year",
            "region",
            "pilot_case_type",
            "case_uid",
        ]
    ).reset_index(drop=True)

    if len(case_summary) != EXPECTED_CASES:
        raise AssertionError(
            f"Combined case rows={len(case_summary)}, "
            f"expected={EXPECTED_CASES}"
        )

    if len(time_predictions) != EXPECTED_TIME_ROWS:
        raise AssertionError(
            f"Combined time rows={len(time_predictions)}, "
            f"expected={EXPECTED_TIME_ROWS}"
        )

    if len(audit) != EXPECTED_CASES:
        raise AssertionError(
            f"Combined audit rows={len(audit)}, "
            f"expected={EXPECTED_CASES}"
        )

    if case_summary[
        "case_uid"
    ].duplicated().any():
        raise AssertionError(
            "Combined BA-PRPAD case_uid is duplicated."
        )

    if time_predictions[
        [
            "case_uid",
            "t_index_zero_based",
        ]
    ].duplicated().any():
        raise AssertionError(
            "Combined BA-PRPAD time keys are duplicated."
        )

    if not audit[
        "audit_passed"
    ].astype(bool).all():
        raise AssertionError(
            "Combined BA-PRPAD run audit contains failures."
        )

    if not audit[
        "reference_has_valid_times"
    ].astype(bool).all():
        raise AssertionError(
            "At least one case has no evaluable reference time."
        )

    if not audit[
        "event_reference_all_valid"
    ].astype(bool).all():
        raise AssertionError(
            "At least one event contains an invalid reference time."
        )

    invalid_positive_truth = int(
        (
            time_predictions[
                "parcel_time_gt"
            ].astype(bool)
            & ~time_predictions[
                "reference_time_valid"
            ].astype(bool)
        ).sum()
    )

    invalid_injection_truth = int(
        (
            time_predictions[
                "injection_time_gt"
            ].astype(bool)
            & ~time_predictions[
                "reference_time_valid"
            ].astype(bool)
        ).sum()
    )

    if invalid_positive_truth:
        raise AssertionError(
            f"Positive parcel-time GT at invalid references: "
            f"{invalid_positive_truth}"
        )

    if invalid_injection_truth:
        raise AssertionError(
            f"Injection GT at invalid references: "
            f"{invalid_injection_truth}"
        )

    missing_masks = int(
        (
            ~case_summary[
                "prediction_mask_path"
            ].map(
                lambda value: Path(
                    str(value)
                ).exists()
            )
        ).sum()
    )

    if missing_masks:
        raise AssertionError(
            f"Missing BA-PRPAD prediction masks={missing_masks}"
        )

    metrics = build_metrics(
        time_predictions=time_predictions,
        case_summary=case_summary,
        events=events,
    )

    save_table(
        time_predictions,
        TIME_NPY,
        TIME_CSV,
    )
    save_table(
        case_summary,
        CASE_NPY,
        CASE_CSV,
    )
    save_table(
        metrics,
        METRICS_NPY,
        METRICS_CSV,
    )
    save_table(
        audit,
        AUDIT_NPY,
        AUDIT_CSV,
    )

    payload = {
        "status": "passed",
        "created_at": datetime.now().isoformat(
            timespec="seconds"
        ),
        "project_root": str(
            PROJECT_ROOT
        ),
        "benchmark_directory": str(
            BENCHMARK_DIR
        ),
        "result_directory": str(
            RESULT_DIR
        ),
        "preflight": {
            "path": str(
                PREFLIGHT_MANIFEST_PATH
            ),
            "sha256": sha256_file(
                PREFLIGHT_MANIFEST_PATH
            ),
            "status": preflight.get(
                "status"
            ),
        },
        "independent_benchmark_audit": {
            "path": str(
                INDEPENDENT_AUDIT_PATH
            ),
            "sha256": (
                independent_audit_sha256
            ),
            "status": independent_audit.get(
                "status"
            ),
            "audited_cases": counts.get(
                "audited_cases"
            ),
            "failed_cases": counts.get(
                "failed_cases"
            ),
            "maximum_case_clip_ratio": (
                independent_audit.get(
                    "maximum_case_clip_ratio"
                )
            ),
            "maximum_time_clip_ratio": (
                independent_audit.get(
                    "maximum_time_clip_ratio"
                )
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
            "reference_mode": (
                "leave_one_out_crop_core"
            ),
            "pixel_decision": (
                "abs(x-ref_median) > "
                "K*reference_sigma*pixel_weight"
            ),
            "parcel_vote": (
                "anomalous_valid_center_pixels / "
                "valid_center_pixels >= tau"
            ),
            "reference_time_evaluable": (
                "finite reference median and sigma, sigma > 0, "
                "reference_valid_count >= 10"
            ),
            "invalid_reference_time_policy": (
                "retain the time row with prediction=False and NaN rates, "
                "mark reference_time_valid=False, exclude it from "
                "pixel/time metrics, and require all positive GT event "
                "times to be evaluable"
            ),
        },
        "case_rows": int(
            len(case_summary)
        ),
        "time_rows": int(
            len(time_predictions)
        ),
        "metric_rows": int(
            len(metrics)
        ),
        "prediction_mask_files": int(
            len(
                list(
                    MASK_DIR.glob(
                        "**/ba_prpad_*.npz"
                    )
                )
            )
        ),
        "missing_prediction_mask_files": (
            missing_masks
        ),
        "failed_audit_rows": int(
            (
                ~audit[
                    "audit_passed"
                ].astype(bool)
            ).sum()
        ),
        "reference_evaluable_time_rows": int(
            time_predictions[
                "reference_time_valid"
            ].sum()
        ),
        "reference_invalid_time_rows": int(
            (
                ~time_predictions[
                    "reference_time_valid"
                ].astype(bool)
            ).sum()
        ),
        "cases_with_invalid_reference_times": int(
            case_summary[
                "reference_invalid_time_count"
            ].gt(0).sum()
        ),
        "positive_gt_at_invalid_reference_times": int(
            invalid_positive_truth
        ),
        "injection_gt_at_invalid_reference_times": int(
            invalid_injection_truth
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
            time_predictions[
                "parcel_time_gt"
            ].sum()
        ),
        "core_events_detected_any": int(
            case_summary.loc[
                case_summary[
                    "pilot_case_type"
                ].eq(
                    "core_level_shift"
                ),
                "event_detected_any",
            ].sum()
        ),
        "boundary_controls_triggered": int(
            case_summary.loc[
                case_summary[
                    "pilot_case_type"
                ].eq(
                    "boundary_only"
                ),
                "event_detected_any",
            ].sum()
        ),
        "clean_controls_triggered": int(
            case_summary.loc[
                case_summary[
                    "pilot_case_type"
                ].eq(
                    "clean_control"
                ),
                "injected_parcel_positive_count",
            ].gt(0).sum()
        ),
        "paired_event_zero_to_one": int(
            case_summary[
                "paired_event_zero_to_one"
            ].sum()
        ),
        "paired_event_one_to_one": int(
            case_summary[
                "paired_event_one_to_one"
            ].sum()
        ),
        "paired_event_zero_to_zero": int(
            case_summary[
                "paired_event_zero_to_zero"
            ].sum()
        ),
        "paired_event_one_to_zero": int(
            case_summary[
                "paired_event_one_to_zero"
            ].sum()
        ),
        "unit_manifests": (
            unit_manifests
        ),
        "four_baselines_run": False,
        "next_required_step": (
            "Run the four frozen formal baselines on the same 576-case "
            "benchmark, then independently audit and compare all five methods."
        ),
        "output_hashes": {
            "time_predictions": sha256_file(
                TIME_NPY
            ),
            "case_summary": sha256_file(
                CASE_NPY
            ),
            "raw_metrics": sha256_file(
                METRICS_NPY
            ),
            "run_audit": sha256_file(
                AUDIT_NPY
            ),
        },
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
    print("STAGE 16B BA-PRPAD FULL-BENCHMARK RUN PASSED")
    print("=" * 120)
    print(
        f"Case rows                    : "
        f"{len(case_summary):,}"
    )
    print(
        f"Time rows                    : "
        f"{len(time_predictions):,}"
    )
    print(
        f"Prediction mask files        : "
        f"{len(list(MASK_DIR.glob('**/ba_prpad_*.npz'))):,}"
    )
    print(
        f"Missing mask files           : "
        f"{missing_masks:,}"
    )
    print(
        f"Ground-truth positive times  : "
        f"{int(time_predictions['parcel_time_gt'].sum()):,}"
    )
    print(
        f"Reference-evaluable rows     : "
        f"{int(time_predictions['reference_time_valid'].sum()):,}"
    )
    print(
        f"Invalid-reference rows       : "
        f"{int((~time_predictions['reference_time_valid'].astype(bool)).sum()):,}"
    )
    print(
        f"Cases with invalid references: "
        f"{int(case_summary['reference_invalid_time_count'].gt(0).sum()):,}"
    )
    print(
        f"Positive GT at invalid refs  : "
        f"{invalid_positive_truth:,}"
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
        f"/192"
    )
    print(
        f"Boundary controls triggered  : "
        f"{int(case_summary.loc[case_summary['pilot_case_type'].eq('boundary_only'), 'event_detected_any'].sum())}"
        f"/192"
    )
    print(
        f"Clean controls triggered     : "
        f"{int(case_summary.loc[case_summary['pilot_case_type'].eq('clean_control'), 'injected_parcel_positive_count'].gt(0).sum())}"
        f"/192"
    )
    print(
        f"Run audit JSON               : "
        f"{AUDIT_JSON}"
    )


if __name__ == "__main__":
    main()
