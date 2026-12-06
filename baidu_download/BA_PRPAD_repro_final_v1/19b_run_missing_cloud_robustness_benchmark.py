# -*- coding: utf-8 -*-
"""Stage 19b: run BA-PRPAD under the frozen missing-date/cloud design.

This stage keeps the frozen 576 cases, injections, ground truth, reference
median/MAD statistics and BA-PRPAD parameters unchanged. It evaluates the 22
Stage-19a conditions:

- R00_BASELINE: the passed Stage-16b baseline, exactly verified and reused;
- D10/D20/D30: whole-date dropout, three deterministic replicates each;
- C10/C20/C30: center/boundary-stratified valid-pixel occlusion proxy,
  three deterministic replicates each;
- DC20C20: 20% date dropout plus 20% valid-pixel occlusion, three replicates.

The same perturbation mask is applied to the clean and injected copy. Event
dates are not protected. Therefore the outputs distinguish observation
retention, performance conditional on retained event observations, and
end-to-end case detection where an unobserved event cannot trigger an alert.

The cloud condition is a synthetic valid-pixel occlusion proxy, not a claim
about real cloud geometry or radiometry. Clean-control alert rate remains a
background alert burden, not a confirmed false-positive rate.

Passed year-region checkpoints are reusable. Invalid or incomplete unit
directories are archived before rebuilding. A separate Stage-19c independent
audit is required before interpreting the results.
"""

from __future__ import annotations

import gc
import hashlib
import json
import math
import shutil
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

MASTER_SEED_TEXT = "BA_PRPAD_STAGE19_ROBUSTNESS_V1"

EXPECTED_CASES = 576
EXPECTED_CASES_PER_UNIT = 96
EXPECTED_SCENARIOS = 22
EXPECTED_NEW_SCENARIOS = 21
EXPECTED_CASE_ROWS = 12672
EXPECTED_TIME_ROWS = 469326
EXPECTED_NEW_MASKS = 12096
EXPECTED_REUSED_MASKS = 576
EXPECTED_SUMMARY_ROWS = 22
EXPECTED_UNIT_SUMMARY_ROWS = 132
EXPECTED_BASELINE_TIME_ROWS = 21333
EXPECTED_BASELINE_EVALUABLE_ROWS = 20693

UNITS = (
    ("2019", "TCG"),
    ("2019", "TCF"),
    ("2019", "TDG"),
    ("2020", "TCG"),
    ("2020", "TCF"),
    ("2020", "TDG"),
)

STAGE19A_FILENAME = (
    "19a_preflight_and_freeze_missing_cloud_robustness_design.py"
)
STAGE19A_SHA256 = (
    "fce3b218d7c94f18d4a73f784645d409"
    "8b0bcd82112e26a599d37fa9967e40e9"
)

FORMAL_RUNNER_FILENAME = (
    "16b_run_ba_prpad_full_benchmark_"
    "FIXED_INVALID_REFERENCE_TIMES.py"
)
FORMAL_RUNNER_SHA256 = (
    "e6a316eacb7a46361d0ea9f8f7a7c30"
    "e117eafabc801b5010dd159166f0c43a5"
)

FORCE_FINAL = False
FORCE_UNITS: set[str] = set()

ATOL = 2e-12
RTOL = 2e-12

TRUE_VALUES = {"true", "t", "1", "yes", "y"}
FALSE_VALUES = {"false", "f", "0", "no", "n"}


def resolve_root() -> Path:
    here = Path(__file__).resolve()
    for candidate in (here.parent, here.parents[1]):
        if (
            (candidate / "output_npy_v1").exists()
            and (candidate / "npy_table_io.py").exists()
        ):
            return candidate
    raise FileNotFoundError("Project root not found.")


ROOT = resolve_root()
OUTPUT_ROOT = ROOT / "output_npy_v1"

STAGE19A_PATH = ROOT / STAGE19A_FILENAME
FORMAL_RUNNER_PATH = ROOT / FORMAL_RUNNER_FILENAME

BENCHMARK_ROOT = OUTPUT_ROOT / "12_semisynthetic_benchmark_v1"
GENERATED_ROOT = BENCHMARK_ROOT / "generated_cases_v1"
CASE_INDEX_PATH = GENERATED_ROOT / "full_generated_case_index.npy"
BENCHMARK_AUDIT_PATH = (
    BENCHMARK_ROOT
    / "independent_audit_full_v1"
    / "full_benchmark_independent_audit.json"
)

FORMAL_DIR = (
    OUTPUT_ROOT
    / "16_full_benchmark_results_v1"
    / "full_benchmark_five_methods"
    / "ba_prpad_k2p0_tau0p4_bw1p5"
)
FORMAL_TIME_PATH = FORMAL_DIR / "ba_prpad_full_time_predictions.npy"
FORMAL_CASE_PATH = FORMAL_DIR / "ba_prpad_full_case_summary.npy"
FORMAL_AUDIT_PATH = FORMAL_DIR / "ba_prpad_full_run_audit.json"
FORMAL_MASK_ROOT = FORMAL_DIR / "prediction_masks"

DESIGN_DIR = (
    OUTPUT_ROOT
    / "19_missing_cloud_robustness_v1"
    / "design_freeze_v1"
)
SCENARIO_PATH = DESIGN_DIR / "robustness_scenario_registry.npy"
SCHEDULE_PATH = DESIGN_DIR / "robustness_case_scenario_schedule.npy"
DESIGN_SUMMARY_PATH = DESIGN_DIR / "robustness_scenario_summary.npy"
DESIGN_UNIT_SUMMARY_PATH = (
    DESIGN_DIR / "robustness_unit_scenario_summary.npy"
)
DESIGN_AUDIT_PATH = DESIGN_DIR / "robustness_design_freeze_audit.json"

RESULT_DIR = (
    OUTPUT_ROOT
    / "19_missing_cloud_robustness_v1"
    / "run_v1"
)
UNIT_ROOT = RESULT_DIR / "unit_runs"
INCOMPLETE_ROOT = RESULT_DIR / "_incomplete_or_invalid_unit_runs"

TIME_NPY = RESULT_DIR / "robustness_full_time_predictions.npy"
TIME_CSV = RESULT_DIR / "robustness_full_time_predictions.csv"
CASE_NPY = RESULT_DIR / "robustness_full_case_diagnostics.npy"
CASE_CSV = RESULT_DIR / "robustness_full_case_diagnostics.csv"
SUMMARY_NPY = RESULT_DIR / "robustness_scenario_summary.npy"
SUMMARY_CSV = RESULT_DIR / "robustness_scenario_summary.csv"
UNIT_SUMMARY_NPY = RESULT_DIR / "robustness_unit_summary.npy"
UNIT_SUMMARY_CSV = RESULT_DIR / "robustness_unit_summary.csv"
MANIFEST_JSON = RESULT_DIR / "robustness_run_manifest.json"


def require_path(path: Path) -> None:
    if not path.exists():
        raise FileNotFoundError(path)


def require_columns(
    frame: pd.DataFrame,
    required: set[str],
    label: str,
) -> None:
    missing = sorted(required - set(frame.columns))
    if missing:
        raise KeyError(f"{label} missing columns: {missing}")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def save_table(
    frame: pd.DataFrame,
    npy_path: Path,
    csv_path: Path,
) -> None:
    save_dataframe_npy(frame, npy_path)
    frame.to_csv(csv_path, index=False, encoding="utf-8-sig")


def normalize_year(value: Any) -> str:
    text = str(value)
    return text[:-2] if text.endswith(".0") else text


def scalar(data: np.lib.npyio.NpzFile, key: str) -> Any:
    return np.asarray(data[key]).item()


def parse_bool(value: Any, *, label: str) -> bool:
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, np.integer)) and int(value) in (0, 1):
        return bool(int(value))
    if isinstance(value, (float, np.floating)):
        numeric = float(value)
        if np.isfinite(numeric) and numeric in (0.0, 1.0):
            return bool(int(numeric))
    if isinstance(value, str):
        text = value.strip().lower()
        if text in TRUE_VALUES:
            return True
        if text in FALSE_VALUES:
            return False
    raise ValueError(f"{label}: unsupported boolean value {value!r}")


def bool_array(series: pd.Series, *, label: str) -> np.ndarray:
    return np.asarray(
        [parse_bool(value, label=label) for value in series.tolist()],
        dtype=np.bool_,
    )


def safe_ratio(
    numerator: int | float,
    denominator: int | float,
) -> float:
    if not denominator:
        return np.nan
    return float(numerator) / float(denominator)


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


def formal_mask_filename(case_uid: str) -> str:
    token = hashlib.sha256(case_uid.encode("utf-8")).hexdigest()[:24]
    return f"ba_prpad_{token}.npz"


def robustness_mask_filename(case_uid: str, scenario_id: str) -> str:
    token = hashlib.sha256(
        f"{scenario_id}::{case_uid}".encode("utf-8")
    ).hexdigest()[:24]
    return f"{scenario_id}_{token}.npz"


def deterministic_seed(case_uid: str, scenario_id: str) -> int:
    payload = (
        f"{MASTER_SEED_TEXT}::{case_uid}::{scenario_id}"
    ).encode("utf-8")
    digest = hashlib.sha256(payload).digest()
    return int.from_bytes(digest[:8], "little", signed=False) % (2**32)


def decode_indices(value: Any) -> np.ndarray:
    if value is None:
        return np.empty(0, dtype=np.int32)
    if isinstance(value, float) and np.isnan(value):
        return np.empty(0, dtype=np.int32)
    text = str(value).strip()
    if not text:
        return np.empty(0, dtype=np.int32)
    return np.asarray(
        [int(token) for token in text.split(",") if token.strip()],
        dtype=np.int32,
    )


def mask_signature(
    dropped_dates: np.ndarray,
    cloud_masks: list[tuple[int, np.ndarray]],
) -> str:
    digest = hashlib.sha256()
    digest.update(np.asarray(dropped_dates, dtype=np.int32).tobytes())
    for time_index, pixel_indices in cloud_masks:
        digest.update(
            np.asarray([time_index], dtype=np.int32).tobytes()
        )
        digest.update(
            np.asarray(pixel_indices, dtype=np.int32).tobytes()
        )
    return digest.hexdigest()


def choose_drop_dates(
    rng: np.random.Generator,
    baseline_evaluable: np.ndarray,
    missing_rate: float,
) -> np.ndarray:
    eligible = np.flatnonzero(baseline_evaluable)
    if missing_rate <= 0.0:
        return np.empty(0, dtype=np.int32)
    if eligible.size <= 1:
        raise AssertionError("Too few evaluable dates for dropout.")
    requested = int(math.floor(missing_rate * eligible.size + 0.5))
    count = min(max(requested, 1), eligible.size - 1)
    return np.sort(
        rng.choice(eligible, size=count, replace=False).astype(np.int32)
    )


def choose_zone_mask(
    rng: np.random.Generator,
    valid_indices: np.ndarray,
    rate: float,
) -> np.ndarray:
    valid_indices = np.asarray(valid_indices, dtype=np.int32)
    if rate <= 0.0 or valid_indices.size == 0:
        return np.empty(0, dtype=np.int32)
    maximum = max(0, valid_indices.size - 1)
    if maximum == 0:
        return np.empty(0, dtype=np.int32)
    requested = int(math.floor(rate * valid_indices.size + 0.5))
    count = min(max(requested, 1), maximum)
    return np.sort(
        rng.choice(valid_indices, size=count, replace=False).astype(
            np.int32
        )
    )



def load_case_arrays(row: pd.Series) -> dict[str, Any]:
    clean_path = Path(str(row["clean_case_path"]))
    reference_path = Path(str(row["reference_path"]))
    injected_path = Path(str(row["injected_case_path"]))

    for path in (clean_path, reference_path, injected_path):
        require_path(path)

    expected_hashes = (
        (clean_path, str(row["clean_case_sha256"]), "clean"),
        (reference_path, str(row["reference_sha256"]), "reference"),
        (injected_path, str(row["injected_case_sha256"]), "injected"),
    )
    for path, expected, label in expected_hashes:
        if sha256_file(path) != expected:
            raise AssertionError(f"{label} source hash mismatch.")

    with np.load(clean_path, allow_pickle=False) as data:
        ndvi_clean = np.asarray(data["ndvi_clean"], dtype=np.float64)
        valid_mask = np.asarray(data["valid_mask"], dtype=bool)
        center_mask = np.asarray(data["center_mask"], dtype=bool)
        boundary_mask = np.asarray(data["boundary_mask"], dtype=bool)
        time_columns = [
            str(value)
            for value in np.asarray(data["time_columns"]).tolist()
        ]
        clean_uid = str(scalar(data, "case_uid"))

    with np.load(reference_path, allow_pickle=False) as data:
        reference_location = np.asarray(
            data["reference_median"],
            dtype=np.float64,
        )
        reference_scale = np.asarray(
            data["reference_sigma_raw"],
            dtype=np.float64,
        )
        reference_count = np.asarray(
            data["reference_valid_count"],
            dtype=np.int32,
        )
        reference_uid = str(scalar(data, "case_uid"))

    with np.load(injected_path, allow_pickle=False) as data:
        ndvi_injected = np.asarray(
            data["ndvi_injected"],
            dtype=np.float64,
        )
        injected_valid = np.asarray(data["valid_mask"], dtype=bool)
        injected_center = np.asarray(data["center_mask"], dtype=bool)
        injected_boundary = np.asarray(
            data["boundary_mask"],
            dtype=bool,
        )
        injection_time_gt = np.asarray(
            data["injection_time_gt"],
            dtype=bool,
        )
        parcel_time_gt = np.asarray(
            data["parcel_time_gt"],
            dtype=bool,
        )
        phenological_pixel_gt = np.asarray(
            data["phenological_pixel_gt"],
            dtype=bool,
        )
        injected_uid = str(scalar(data, "case_uid"))

    case_uid = str(row["case_uid"])
    if not (
        clean_uid == reference_uid == injected_uid == case_uid
    ):
        raise AssertionError("Case UID differs across frozen files.")

    if ndvi_clean.shape != ndvi_injected.shape:
        raise AssertionError("Clean/injected NDVI shapes differ.")

    for actual, expected, label in (
        (injected_valid, valid_mask, "valid mask"),
        (injected_center, center_mask, "center mask"),
        (injected_boundary, boundary_mask, "boundary mask"),
    ):
        if not np.array_equal(actual, expected):
            raise AssertionError(f"Clean/injected {label} differs.")

    if not np.array_equal(valid_mask, np.isfinite(ndvi_clean)):
        raise AssertionError("Clean finite mask is inconsistent.")
    if not np.array_equal(valid_mask, np.isfinite(ndvi_injected)):
        raise AssertionError("Injected finite mask is inconsistent.")

    pixel_count, time_count = ndvi_clean.shape
    if center_mask.shape != (pixel_count,):
        raise AssertionError("Center-mask shape differs.")
    if boundary_mask.shape != (pixel_count,):
        raise AssertionError("Boundary-mask shape differs.")
    if np.any(center_mask & boundary_mask):
        raise AssertionError("Center/boundary masks overlap.")
    if not np.all(center_mask | boundary_mask):
        raise AssertionError("Center/boundary masks are not exhaustive.")
    if len(time_columns) != time_count:
        raise AssertionError("Time-column count differs.")

    for vector, label in (
        (reference_location, "reference location"),
        (reference_scale, "reference scale"),
        (reference_count, "reference count"),
        (injection_time_gt, "injection GT"),
        (parcel_time_gt, "parcel GT"),
    ):
        if vector.shape != (time_count,):
            raise AssertionError(f"{label} shape differs.")

    if phenological_pixel_gt.shape != ndvi_clean.shape:
        raise AssertionError("Pixel GT shape differs.")

    reference_valid = (
        np.isfinite(reference_location)
        & np.isfinite(reference_scale)
        & (reference_scale > 0)
        & (reference_count >= MIN_REFERENCE_VALID_COUNT)
    )

    return {
        "ndvi_clean": ndvi_clean,
        "ndvi_injected": ndvi_injected,
        "valid_mask": valid_mask,
        "center_mask": center_mask,
        "boundary_mask": boundary_mask,
        "time_columns": time_columns,
        "reference_location": reference_location,
        "reference_scale": reference_scale,
        "reference_count": reference_count,
        "reference_valid": reference_valid,
        "injection_time_gt": injection_time_gt,
        "parcel_time_gt": parcel_time_gt,
        "phenological_pixel_gt": phenological_pixel_gt,
    }


def regenerate_perturbation(
    arrays: dict[str, Any],
    schedule_row: pd.Series,
) -> dict[str, Any]:
    case_uid = str(schedule_row["case_uid"])
    scenario_id = str(schedule_row["scenario_id"])
    seed = deterministic_seed(case_uid, scenario_id)
    if seed != int(schedule_row["deterministic_seed"]):
        raise AssertionError("Deterministic seed differs.")

    rng = np.random.default_rng(seed)
    valid_mask = np.asarray(arrays["valid_mask"], dtype=bool)
    center_mask = np.asarray(arrays["center_mask"], dtype=bool)
    boundary_mask = np.asarray(arrays["boundary_mask"], dtype=bool)
    reference_valid = np.asarray(arrays["reference_valid"], dtype=bool)

    baseline_center_count = valid_mask[center_mask, :].sum(axis=0)
    baseline_evaluable = reference_valid & (baseline_center_count > 0)

    missing_rate = float(schedule_row["missing_date_rate"])
    cloud_rate = float(schedule_row["cloud_pixel_rate"])

    dropped_dates = choose_drop_dates(
        rng,
        baseline_evaluable,
        missing_rate,
    )
    frozen_dates = decode_indices(
        schedule_row["dropped_date_indices_zero_based"]
    )
    if not np.array_equal(dropped_dates, frozen_dates):
        raise AssertionError("Regenerated dropped dates differ.")

    perturbed_valid = valid_mask.copy()
    date_dropped_vector = np.zeros(valid_mask.shape[1], dtype=bool)
    if dropped_dates.size:
        perturbed_valid[:, dropped_dates] = False
        date_dropped_vector[dropped_dates] = True

    cloud_mask = np.zeros_like(valid_mask, dtype=bool)
    cloud_masks: list[tuple[int, np.ndarray]] = []

    if cloud_rate > 0.0:
        dropped_set = set(int(v) for v in dropped_dates.tolist())
        for time_index in np.flatnonzero(baseline_evaluable):
            time_index = int(time_index)
            if time_index in dropped_set:
                continue

            center_indices = np.flatnonzero(
                perturbed_valid[:, time_index] & center_mask
            ).astype(np.int32)
            boundary_indices = np.flatnonzero(
                perturbed_valid[:, time_index] & boundary_mask
            ).astype(np.int32)

            center_to_mask = choose_zone_mask(
                rng,
                center_indices,
                cloud_rate,
            )
            boundary_to_mask = choose_zone_mask(
                rng,
                boundary_indices,
                cloud_rate,
            )
            masked = np.sort(
                np.concatenate(
                    [center_to_mask, boundary_to_mask]
                ).astype(np.int32)
            )
            if masked.size:
                if not perturbed_valid[masked, time_index].all():
                    raise AssertionError(
                        "Cloud proxy selected invalid observations."
                    )
                cloud_mask[masked, time_index] = True
                perturbed_valid[masked, time_index] = False
                cloud_masks.append((time_index, masked))

    signature = mask_signature(dropped_dates, cloud_masks)
    if signature != str(
        schedule_row["perturbation_signature_sha256"]
    ):
        raise AssertionError("Perturbation signature differs.")

    center_count = perturbed_valid[center_mask, :].sum(axis=0)
    perturbed_evaluable = reference_valid & (center_count > 0)

    checks = {
        "dropped_date_count": int(date_dropped_vector.sum()),
        "cloud_masked_valid_observations": int(cloud_mask.sum()),
        "retained_valid_observations": int(perturbed_valid.sum()),
        "perturbed_evaluable_time_count": int(
            perturbed_evaluable.sum()
        ),
    }
    for field, actual in checks.items():
        expected = int(schedule_row[field])
        if actual != expected:
            raise AssertionError(
                f"{field}: regenerated={actual}, frozen={expected}"
            )

    return {
        "seed": seed,
        "signature": signature,
        "dropped_dates": dropped_dates,
        "date_dropped_vector": date_dropped_vector,
        "cloud_occlusion_mask": cloud_mask,
        "perturbed_valid_mask": perturbed_valid,
        "perturbed_evaluable": perturbed_evaluable,
    }


def compute_predictions(
    ndvi: np.ndarray,
    valid_mask: np.ndarray,
    center_mask: np.ndarray,
    boundary_mask: np.ndarray,
    reference_location: np.ndarray,
    reference_scale: np.ndarray,
    reference_count: np.ndarray,
) -> dict[str, np.ndarray]:
    ndvi = np.asarray(ndvi, dtype=np.float64)
    valid_mask = np.asarray(valid_mask, dtype=bool)
    center_mask = np.asarray(center_mask, dtype=bool)
    boundary_mask = np.asarray(boundary_mask, dtype=bool)

    if ndvi.shape != valid_mask.shape:
        raise AssertionError("NDVI/valid-mask shapes differ.")

    reference_valid = (
        np.isfinite(reference_location)
        & np.isfinite(reference_scale)
        & (reference_scale > 0)
        & (reference_count >= MIN_REFERENCE_VALID_COUNT)
    )
    weights = np.where(
        center_mask,
        CENTER_WEIGHT,
        BOUNDARY_WEIGHT,
    ).astype(np.float64)

    observation_valid = (
        valid_mask
        & np.isfinite(ndvi)
        & reference_valid[None, :]
    )
    absolute_deviation = np.abs(
        ndvi - reference_location[None, :]
    )
    threshold = (
        K
        * reference_scale[None, :]
        * weights[:, None]
    )

    anomaly_score = np.full(
        ndvi.shape,
        np.nan,
        dtype=np.float64,
    )
    np.divide(
        absolute_deviation,
        reference_scale[None, :] * weights[:, None],
        out=anomaly_score,
        where=observation_valid,
    )
    pixel_anomaly = (
        observation_valid
        & (absolute_deviation > threshold)
    )

    output: dict[str, np.ndarray] = {
        "reference_time_valid": reference_valid,
        "valid_observation": observation_valid,
        "anomaly_score": anomaly_score,
        "pixel_anomaly": pixel_anomaly,
    }

    all_mask = np.ones(ndvi.shape[0], dtype=bool)
    for zone, zone_mask in (
        ("center", center_mask),
        ("boundary", boundary_mask),
        ("all", all_mask),
    ):
        valid_count = observation_valid[zone_mask, :].sum(
            axis=0
        ).astype(np.int32)
        anomaly_count = pixel_anomaly[zone_mask, :].sum(
            axis=0
        ).astype(np.int32)
        anomaly_rate = safe_divide(anomaly_count, valid_count)
        output[f"{zone}_valid_count"] = valid_count
        output[f"{zone}_anomaly_count"] = anomaly_count
        output[f"{zone}_anomaly_rate"] = anomaly_rate

    prediction_valid = (
        reference_valid
        & np.isfinite(output["center_anomaly_rate"])
    )
    parcel_score = output["center_anomaly_rate"]
    parcel_prediction = (
        prediction_valid
        & (parcel_score >= TAU)
    )
    output["parcel_prediction_valid"] = prediction_valid
    output["parcel_score"] = parcel_score
    output["parcel_prediction"] = parcel_prediction
    return output


def assert_close(
    actual: np.ndarray,
    expected: np.ndarray,
    label: str,
) -> None:
    actual = np.asarray(actual)
    expected = np.asarray(expected)
    if actual.shape != expected.shape:
        raise AssertionError(f"{label}: shape differs.")
    if not np.allclose(
        actual,
        expected,
        atol=ATOL,
        rtol=RTOL,
        equal_nan=True,
    ):
        difference = np.nanmax(
            np.abs(
                actual.astype(np.float64)
                - expected.astype(np.float64)
            )
        )
        raise AssertionError(
            f"{label}: maximum difference={difference}"
        )


def verify_formal_baseline(
    formal_rows: pd.DataFrame,
    arrays: dict[str, Any],
    clean_result: dict[str, np.ndarray],
    injected_result: dict[str, np.ndarray],
) -> None:
    required = {
        "t_index_zero_based",
        "time_column",
        "injection_time_gt",
        "parcel_time_gt",
        "reference_median",
        "reference_sigma_raw",
        "reference_valid_count",
        "reference_time_valid",
        "evaluation_time_valid",
        "clean_parcel_prediction",
        "injected_parcel_prediction",
    }
    for copy_name in ("clean", "injected"):
        for zone in ("center", "boundary", "all"):
            required.update(
                {
                    f"{copy_name}_{zone}_valid_count",
                    f"{copy_name}_{zone}_anomaly_count",
                    f"{copy_name}_{zone}_anomaly_rate",
                }
            )
    require_columns(formal_rows, required, "formal baseline table")

    ordered = formal_rows.sort_values(
        "t_index_zero_based"
    ).reset_index(drop=True)
    time_count = len(arrays["time_columns"])
    if len(ordered) != time_count:
        raise AssertionError("Formal baseline time count differs.")

    indices = pd.to_numeric(
        ordered["t_index_zero_based"],
        errors="raise",
    ).to_numpy(dtype=np.int64)
    if not np.array_equal(indices, np.arange(time_count)):
        raise AssertionError("Formal baseline time indices differ.")
    if ordered["time_column"].astype(str).tolist() != arrays[
        "time_columns"
    ]:
        raise AssertionError("Formal baseline time columns differ.")

    exact_pairs = (
        (
            bool_array(
                ordered["injection_time_gt"],
                label="formal.injection_time_gt",
            ),
            arrays["injection_time_gt"],
            "formal injection GT",
        ),
        (
            bool_array(
                ordered["parcel_time_gt"],
                label="formal.parcel_time_gt",
            ),
            arrays["parcel_time_gt"],
            "formal parcel GT",
        ),
        (
            bool_array(
                ordered["reference_time_valid"],
                label="formal.reference_time_valid",
            ),
            clean_result["reference_time_valid"],
            "formal reference validity",
        ),
        (
            bool_array(
                ordered["evaluation_time_valid"],
                label="formal.evaluation_time_valid",
            ),
            clean_result["parcel_prediction_valid"],
            "formal evaluation validity",
        ),
        (
            bool_array(
                ordered["clean_parcel_prediction"],
                label="formal.clean_prediction",
            ),
            clean_result["parcel_prediction"],
            "formal clean prediction",
        ),
        (
            bool_array(
                ordered["injected_parcel_prediction"],
                label="formal.injected_prediction",
            ),
            injected_result["parcel_prediction"],
            "formal injected prediction",
        ),
    )
    for actual, expected, label in exact_pairs:
        if not np.array_equal(actual, expected):
            raise AssertionError(f"{label} differs.")

    assert_close(
        pd.to_numeric(
            ordered["reference_median"],
            errors="coerce",
        ).to_numpy(dtype=np.float64),
        arrays["reference_location"],
        "formal reference location",
    )
    assert_close(
        pd.to_numeric(
            ordered["reference_sigma_raw"],
            errors="coerce",
        ).to_numpy(dtype=np.float64),
        arrays["reference_scale"],
        "formal reference scale",
    )
    formal_count = pd.to_numeric(
        ordered["reference_valid_count"],
        errors="raise",
    ).to_numpy(dtype=np.int32)
    if not np.array_equal(formal_count, arrays["reference_count"]):
        raise AssertionError("Formal reference count differs.")

    for copy_name, result in (
        ("clean", clean_result),
        ("injected", injected_result),
    ):
        for zone in ("center", "boundary", "all"):
            for suffix in ("valid_count", "anomaly_count"):
                column = f"{copy_name}_{zone}_{suffix}"
                actual = pd.to_numeric(
                    ordered[column],
                    errors="raise",
                ).to_numpy(dtype=np.int32)
                expected = result[f"{zone}_{suffix}"]
                if not np.array_equal(actual, expected):
                    raise AssertionError(f"{column} differs.")
            column = f"{copy_name}_{zone}_anomaly_rate"
            assert_close(
                pd.to_numeric(
                    ordered[column],
                    errors="coerce",
                ).to_numpy(dtype=np.float64),
                result[f"{zone}_anomaly_rate"],
                column,
            )



def base_metadata(
    case_row: pd.Series,
    schedule_row: pd.Series,
    *,
    source_kind: str,
    mask_reused: bool,
) -> dict[str, Any]:
    return {
        "year": normalize_year(case_row["year"]),
        "region": str(case_row["region"]),
        "experiment_id": str(case_row["experiment_id"]),
        "file": str(case_row["file"]),
        "parcel_id": int(case_row["parcel_id"]),
        "crop_label": int(case_row["crop_label"]),
        "parcel_uid": str(case_row["parcel_uid"]),
        "case_uid": str(case_row["case_uid"]),
        "pilot_case_type": str(case_row["pilot_case_type"]),
        "case_type": str(case_row["pilot_case_type"]),
        "scenario_id": str(schedule_row["scenario_id"]),
        "family": str(schedule_row["family"]),
        "severity_label": str(schedule_row["severity_label"]),
        "replicate": int(schedule_row["replicate"]),
        "missing_date_rate": float(
            schedule_row["missing_date_rate"]
        ),
        "cloud_pixel_rate": float(
            schedule_row["cloud_pixel_rate"]
        ),
        "deterministic_seed": int(
            schedule_row["deterministic_seed"]
        ),
        "perturbation_signature_sha256": str(
            schedule_row["perturbation_signature_sha256"]
        ),
        "source_kind": source_kind,
        "mask_reused": bool(mask_reused),
        "k": K,
        "tau": TAU,
        "center_weight": CENTER_WEIGHT,
        "boundary_weight": BOUNDARY_WEIGHT,
        "minimum_reference_valid_count": (
            MIN_REFERENCE_VALID_COUNT
        ),
    }


def append_time_rows(
    rows: list[dict[str, Any]],
    *,
    case_row: pd.Series,
    schedule_row: pd.Series,
    arrays: dict[str, Any],
    perturbation: dict[str, Any],
    clean_result: dict[str, np.ndarray],
    injected_result: dict[str, np.ndarray],
    source_kind: str,
    mask_reused: bool,
) -> None:
    metadata = base_metadata(
        case_row,
        schedule_row,
        source_kind=source_kind,
        mask_reused=mask_reused,
    )
    original_valid = arrays["valid_mask"]
    perturbed_valid = perturbation["perturbed_valid_mask"]
    date_dropped = perturbation["date_dropped_vector"]
    cloud_mask = perturbation["cloud_occlusion_mask"]

    for index, time_column in enumerate(arrays["time_columns"]):
        original_count = int(original_valid[:, index].sum())
        retained_count = int(perturbed_valid[:, index].sum())

        row = {
            **metadata,
            "t_index_zero_based": index,
            "t_index_one_based": index + 1,
            "time_column": str(time_column),
            "injection_time_gt": bool(
                arrays["injection_time_gt"][index]
            ),
            "parcel_time_gt": bool(
                arrays["parcel_time_gt"][index]
            ),
            "date_dropped": bool(date_dropped[index]),
            "cloud_masked_valid_observation_count": int(
                cloud_mask[:, index].sum()
            ),
            "original_valid_observation_count": original_count,
            "perturbed_valid_observation_count": retained_count,
            "retained_valid_observation_fraction": safe_ratio(
                retained_count,
                original_count,
            ),
            "reference_location": float(
                arrays["reference_location"][index]
            ),
            "reference_scale": float(
                arrays["reference_scale"][index]
            ),
            "reference_count": int(
                arrays["reference_count"][index]
            ),
            "reference_time_valid": bool(
                clean_result["reference_time_valid"][index]
            ),
            "clean_parcel_prediction_valid": bool(
                clean_result["parcel_prediction_valid"][index]
            ),
            "injected_parcel_prediction_valid": bool(
                injected_result["parcel_prediction_valid"][index]
            ),
            "evaluation_time_valid": bool(
                clean_result["parcel_prediction_valid"][index]
                and injected_result["parcel_prediction_valid"][index]
            ),
            "event_observed": bool(
                arrays["injection_time_gt"][index]
                and injected_result["parcel_prediction_valid"][index]
            ),
            "clean_parcel_prediction": bool(
                clean_result["parcel_prediction"][index]
            ),
            "injected_parcel_prediction": bool(
                injected_result["parcel_prediction"][index]
            ),
            "clean_parcel_score": float(
                clean_result["parcel_score"][index]
            ),
            "injected_parcel_score": float(
                injected_result["parcel_score"][index]
            ),
        }

        for copy_name, result in (
            ("clean", clean_result),
            ("injected", injected_result),
        ):
            for zone in ("center", "boundary", "all"):
                row[f"{copy_name}_{zone}_valid_count"] = int(
                    result[f"{zone}_valid_count"][index]
                )
                row[f"{copy_name}_{zone}_anomaly_count"] = int(
                    result[f"{zone}_anomaly_count"][index]
                )
                row[f"{copy_name}_{zone}_anomaly_rate"] = float(
                    result[f"{zone}_anomaly_rate"][index]
                )

        rows.append(row)


def save_prediction_mask(
    output_path: Path,
    case_row: pd.Series,
    schedule_row: pd.Series,
    arrays: dict[str, Any],
    perturbation: dict[str, Any],
    clean_result: dict[str, np.ndarray],
    injected_result: dict[str, np.ndarray],
) -> str:
    output_path.parent.mkdir(parents=True, exist_ok=True)

    np.savez_compressed(
        output_path,
        scenario_id=np.asarray(
            str(schedule_row["scenario_id"]),
            dtype="U64",
        ),
        family=np.asarray(
            str(schedule_row["family"]),
            dtype="U64",
        ),
        severity_label=np.asarray(
            str(schedule_row["severity_label"]),
            dtype="U64",
        ),
        replicate=np.asarray(
            int(schedule_row["replicate"]),
            dtype=np.int16,
        ),
        missing_date_rate=np.asarray(
            float(schedule_row["missing_date_rate"]),
            dtype=np.float32,
        ),
        cloud_pixel_rate=np.asarray(
            float(schedule_row["cloud_pixel_rate"]),
            dtype=np.float32,
        ),
        deterministic_seed=np.asarray(
            int(perturbation["seed"]),
            dtype=np.uint32,
        ),
        perturbation_signature_sha256=np.asarray(
            str(perturbation["signature"]),
            dtype="U64",
        ),
        case_uid=np.asarray(
            str(case_row["case_uid"]),
            dtype="U384",
        ),
        parcel_uid=np.asarray(
            str(case_row["parcel_uid"]),
            dtype="U256",
        ),
        pilot_case_type=np.asarray(
            str(case_row["pilot_case_type"]),
            dtype="U64",
        ),
        k=np.asarray(K, dtype=np.float32),
        tau=np.asarray(TAU, dtype=np.float32),
        center_weight=np.asarray(
            CENTER_WEIGHT,
            dtype=np.float32,
        ),
        boundary_weight=np.asarray(
            BOUNDARY_WEIGHT,
            dtype=np.float32,
        ),
        minimum_reference_valid_count=np.asarray(
            MIN_REFERENCE_VALID_COUNT,
            dtype=np.int16,
        ),
        date_dropped_vector=np.asarray(
            perturbation["date_dropped_vector"],
            dtype=np.bool_,
        ),
        cloud_occlusion_mask=np.asarray(
            perturbation["cloud_occlusion_mask"],
            dtype=np.bool_,
        ),
        original_valid_mask=np.asarray(
            arrays["valid_mask"],
            dtype=np.bool_,
        ),
        perturbed_valid_mask=np.asarray(
            perturbation["perturbed_valid_mask"],
            dtype=np.bool_,
        ),
        center_mask=np.asarray(
            arrays["center_mask"],
            dtype=np.bool_,
        ),
        boundary_mask=np.asarray(
            arrays["boundary_mask"],
            dtype=np.bool_,
        ),
        time_columns=np.asarray(
            arrays["time_columns"],
            dtype="U16",
        ),
        injection_time_gt=np.asarray(
            arrays["injection_time_gt"],
            dtype=np.bool_,
        ),
        parcel_time_gt=np.asarray(
            arrays["parcel_time_gt"],
            dtype=np.bool_,
        ),
        phenological_pixel_gt=np.asarray(
            arrays["phenological_pixel_gt"],
            dtype=np.bool_,
        ),
        reference_location=np.asarray(
            arrays["reference_location"],
            dtype=np.float32,
        ),
        reference_scale=np.asarray(
            arrays["reference_scale"],
            dtype=np.float32,
        ),
        reference_count=np.asarray(
            arrays["reference_count"],
            dtype=np.int32,
        ),
        reference_time_valid=np.asarray(
            clean_result["reference_time_valid"],
            dtype=np.bool_,
        ),
        clean_pixel_anomaly=np.asarray(
            clean_result["pixel_anomaly"],
            dtype=np.bool_,
        ),
        injected_pixel_anomaly=np.asarray(
            injected_result["pixel_anomaly"],
            dtype=np.bool_,
        ),
        clean_anomaly_score=np.asarray(
            clean_result["anomaly_score"],
            dtype=np.float32,
        ),
        injected_anomaly_score=np.asarray(
            injected_result["anomaly_score"],
            dtype=np.float32,
        ),
        clean_parcel_prediction_valid=np.asarray(
            clean_result["parcel_prediction_valid"],
            dtype=np.bool_,
        ),
        injected_parcel_prediction_valid=np.asarray(
            injected_result["parcel_prediction_valid"],
            dtype=np.bool_,
        ),
        clean_parcel_prediction=np.asarray(
            clean_result["parcel_prediction"],
            dtype=np.bool_,
        ),
        injected_parcel_prediction=np.asarray(
            injected_result["parcel_prediction"],
            dtype=np.bool_,
        ),
        clean_parcel_score=np.asarray(
            clean_result["parcel_score"],
            dtype=np.float32,
        ),
        injected_parcel_score=np.asarray(
            injected_result["parcel_score"],
            dtype=np.float32,
        ),
        clean_center_anomaly_rate=np.asarray(
            clean_result["center_anomaly_rate"],
            dtype=np.float32,
        ),
        injected_center_anomaly_rate=np.asarray(
            injected_result["center_anomaly_rate"],
            dtype=np.float32,
        ),
        clean_boundary_anomaly_rate=np.asarray(
            clean_result["boundary_anomaly_rate"],
            dtype=np.float32,
        ),
        injected_boundary_anomaly_rate=np.asarray(
            injected_result["boundary_anomaly_rate"],
            dtype=np.float32,
        ),
        clean_all_anomaly_rate=np.asarray(
            clean_result["all_anomaly_rate"],
            dtype=np.float32,
        ),
        injected_all_anomaly_rate=np.asarray(
            injected_result["all_anomaly_rate"],
            dtype=np.float32,
        ),
        clean_case_sha256=np.asarray(
            str(case_row["clean_case_sha256"]),
            dtype="U64",
        ),
        reference_sha256=np.asarray(
            str(case_row["reference_sha256"]),
            dtype="U64",
        ),
        injected_case_sha256=np.asarray(
            str(case_row["injected_case_sha256"]),
            dtype="U64",
        ),
    )
    return sha256_file(output_path)


def build_case_summary(
    *,
    case_row: pd.Series,
    schedule_row: pd.Series,
    time_rows: pd.DataFrame,
    prediction_mask_path: Path,
    prediction_mask_sha256: str,
    source_kind: str,
    mask_reused: bool,
) -> dict[str, Any]:
    ordered = time_rows.sort_values(
        "t_index_zero_based"
    ).reset_index(drop=True)

    event_mask = bool_array(
        ordered["injection_time_gt"],
        label="case.injection_time_gt",
    )
    parcel_gt = bool_array(
        ordered["parcel_time_gt"],
        label="case.parcel_time_gt",
    )
    evaluation_valid = bool_array(
        ordered["evaluation_time_valid"],
        label="case.evaluation_time_valid",
    )
    clean_prediction = bool_array(
        ordered["clean_parcel_prediction"],
        label="case.clean_prediction",
    )
    injected_prediction = bool_array(
        ordered["injected_parcel_prediction"],
        label="case.injected_prediction",
    )

    observed_event_mask = event_mask & evaluation_valid
    clean_observed = clean_prediction[observed_event_mask]
    injected_observed = injected_prediction[observed_event_mask]

    observed_count = int(observed_event_mask.sum())
    original_count = int(event_mask.sum())

    zero_to_one = int(np.sum(~clean_observed & injected_observed))
    one_to_one = int(np.sum(clean_observed & injected_observed))
    zero_to_zero = int(np.sum(~clean_observed & ~injected_observed))
    one_to_zero = int(np.sum(clean_observed & ~injected_observed))

    event_any_observed = (
        bool(injected_observed.any())
        if observed_count
        else False
    )
    event_majority_observed = (
        bool(
            injected_observed.sum()
            >= np.ceil(observed_count / 2.0)
        )
        if observed_count
        else False
    )
    event_all_observed = (
        bool(injected_observed.all())
        if observed_count
        else False
    )
    event_fraction_observed = (
        float(injected_observed.mean())
        if observed_count
        else np.nan
    )

    end_to_end_event = (
        injected_prediction[event_mask]
        & evaluation_valid[event_mask]
    )
    event_any_end_to_end = (
        bool(end_to_end_event.any())
        if original_count
        else False
    )

    non_event_valid = ~event_mask & evaluation_valid

    return {
        **base_metadata(
            case_row,
            schedule_row,
            source_kind=source_kind,
            mask_reused=mask_reused,
        ),
        "time_count": int(len(ordered)),
        "reference_valid_time_count": int(
            bool_array(
                ordered["reference_time_valid"],
                label="case.reference_valid",
            ).sum()
        ),
        "evaluation_valid_time_count": int(
            evaluation_valid.sum()
        ),
        "evaluation_invalid_time_count": int(
            (~evaluation_valid).sum()
        ),
        "event_time_count_original": original_count,
        "event_time_count_observed": observed_count,
        "event_observation_retention_fraction": (
            safe_ratio(observed_count, original_count)
            if original_count
            else np.nan
        ),
        "event_all_dropped": bool(
            original_count > 0 and observed_count == 0
        ),
        "parcel_positive_gt_count_original": int(
            parcel_gt.sum()
        ),
        "parcel_positive_gt_count_observed": int(
            (parcel_gt & evaluation_valid).sum()
        ),
        "clean_parcel_positive_count": int(
            (clean_prediction & evaluation_valid).sum()
        ),
        "injected_parcel_positive_count": int(
            (injected_prediction & evaluation_valid).sum()
        ),
        "clean_observed_event_positive_count": int(
            clean_observed.sum()
        ),
        "injected_observed_event_positive_count": int(
            injected_observed.sum()
        ),
        "paired_observed_event_zero_to_one": zero_to_one,
        "paired_observed_event_one_to_one": one_to_one,
        "paired_observed_event_zero_to_zero": zero_to_zero,
        "paired_observed_event_one_to_zero": one_to_zero,
        "event_detected_any_observed": event_any_observed,
        "event_detected_majority_observed": (
            event_majority_observed
        ),
        "event_detected_all_observed": event_all_observed,
        "event_detection_fraction_observed": (
            event_fraction_observed
        ),
        "event_detected_any_end_to_end": (
            event_any_end_to_end
        ),
        "clean_non_event_positive_count": int(
            clean_prediction[non_event_valid].sum()
        ),
        "injected_non_event_positive_count": int(
            injected_prediction[non_event_valid].sum()
        ),
        "clean_max_center_anomaly_rate": float(
            pd.to_numeric(
                ordered["clean_center_anomaly_rate"],
                errors="coerce",
            ).max()
        ),
        "injected_max_center_anomaly_rate": float(
            pd.to_numeric(
                ordered["injected_center_anomaly_rate"],
                errors="coerce",
            ).max()
        ),
        "clean_max_boundary_anomaly_rate": float(
            pd.to_numeric(
                ordered["clean_boundary_anomaly_rate"],
                errors="coerce",
            ).max()
        ),
        "injected_max_boundary_anomaly_rate": float(
            pd.to_numeric(
                ordered["injected_boundary_anomaly_rate"],
                errors="coerce",
            ).max()
        ),
        "clean_max_all_anomaly_rate": float(
            pd.to_numeric(
                ordered["clean_all_anomaly_rate"],
                errors="coerce",
            ).max()
        ),
        "injected_max_all_anomaly_rate": float(
            pd.to_numeric(
                ordered["injected_all_anomaly_rate"],
                errors="coerce",
            ).max()
        ),
        "clean_max_parcel_segment_length": longest_true_run(
            clean_prediction & evaluation_valid
        ),
        "injected_max_parcel_segment_length": longest_true_run(
            injected_prediction & evaluation_valid
        ),
        "prediction_mask_path": str(
            prediction_mask_path.resolve()
        ),
        "prediction_mask_sha256": prediction_mask_sha256,
        "clean_case_sha256": str(
            case_row["clean_case_sha256"]
        ),
        "reference_sha256": str(
            case_row["reference_sha256"]
        ),
        "injected_case_sha256": str(
            case_row["injected_case_sha256"]
        ),
    }



def unit_paths(unit_name: str) -> dict[str, Path]:
    directory = UNIT_ROOT / unit_name
    return {
        "dir": directory,
        "time": directory / "robustness_unit_time.npy",
        "time_csv": directory / "robustness_unit_time.csv",
        "case": directory / "robustness_unit_case.npy",
        "case_csv": directory / "robustness_unit_case.csv",
        "audit": directory / "robustness_unit_audit.npy",
        "audit_csv": directory / "robustness_unit_audit.csv",
        "manifest": directory / "robustness_unit_manifest.json",
        "mask_root": directory / "prediction_masks",
    }


def archive_invalid_unit(unit_name: str) -> None:
    paths = unit_paths(unit_name)
    if not paths["dir"].exists():
        return
    INCOMPLETE_ROOT.mkdir(parents=True, exist_ok=True)
    destination = (
        INCOMPLETE_ROOT
        / f"{unit_name}_{datetime.now():%Y%m%d_%H%M%S_%f}"
    )
    shutil.move(str(paths["dir"]), str(destination))


def checkpoint_valid(
    *,
    unit_name: str,
    case_index_hash: str,
    schedule_hash: str,
    design_audit_hash: str,
    formal_time_hash: str,
    formal_case_hash: str,
) -> bool:
    if unit_name in FORCE_UNITS:
        return False

    paths = unit_paths(unit_name)
    for key in ("time", "case", "audit", "manifest"):
        if not paths[key].exists():
            return False

    try:
        manifest = load_json(paths["manifest"])
        if manifest.get("status") != "passed":
            return False
        if manifest.get("unit") != unit_name:
            return False

        required_inputs = {
            "case_index_sha256": case_index_hash,
            "schedule_sha256": schedule_hash,
            "design_audit_sha256": design_audit_hash,
            "formal_time_sha256": formal_time_hash,
            "formal_case_sha256": formal_case_hash,
        }
        for key, expected in required_inputs.items():
            if manifest.get(key) != expected:
                return False

        time_frame = read_table(paths["time"])
        case_frame = read_table(paths["case"])
        audit_frame = read_table(paths["audit"])

        expected_case_rows = (
            EXPECTED_CASES_PER_UNIT * EXPECTED_SCENARIOS
        )
        if len(case_frame) != expected_case_rows:
            return False
        if len(time_frame) != int(case_frame["time_count"].sum()):
            return False
        if len(audit_frame) != expected_case_rows:
            return False
        if not bool_array(
            audit_frame["audit_passed"],
            label=f"{unit_name}.audit_passed",
        ).all():
            return False

        for key in ("time", "case", "audit"):
            if sha256_file(paths[key]) != manifest.get(
                "output_hashes",
                {},
            ).get(key):
                return False

        new_masks = list(
            paths["mask_root"].glob("*/*.npz")
        )
        if len(new_masks) != (
            EXPECTED_CASES_PER_UNIT
            * EXPECTED_NEW_SCENARIOS
        ):
            return False

        new_rows = case_frame[
            ~case_frame["scenario_id"].eq("R00_BASELINE")
        ]
        if not new_rows["prediction_mask_path"].map(
            lambda value: Path(str(value)).exists()
        ).all():
            return False

        return True
    except Exception:
        return False


def load_unit_checkpoint(
    unit_name: str,
) -> tuple[
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame,
    dict[str, Any],
]:
    paths = unit_paths(unit_name)
    return (
        read_table(paths["time"]),
        read_table(paths["case"]),
        read_table(paths["audit"]),
        load_json(paths["manifest"]),
    )


def run_unit(
    *,
    year: str,
    region: str,
    case_index: pd.DataFrame,
    schedule: pd.DataFrame,
    scenarios: pd.DataFrame,
    formal_time: pd.DataFrame,
    formal_case: pd.DataFrame,
    case_index_hash: str,
    schedule_hash: str,
    design_audit_hash: str,
    formal_time_hash: str,
    formal_case_hash: str,
) -> tuple[
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame,
    dict[str, Any],
]:
    unit_name = f"{year}_{region}"
    paths = unit_paths(unit_name)

    if paths["dir"].exists():
        archive_invalid_unit(unit_name)
    paths["dir"].mkdir(parents=True, exist_ok=False)

    unit_cases = case_index[
        case_index["year"].map(normalize_year).eq(year)
        & case_index["region"].astype(str).eq(region)
    ].copy().sort_values(
        ["pilot_case_type", "case_uid"]
    ).reset_index(drop=True)

    if len(unit_cases) != EXPECTED_CASES_PER_UNIT:
        raise AssertionError(
            f"{unit_name}: case count={len(unit_cases)}"
        )

    unit_schedule = schedule[
        schedule["experiment_id"].astype(str).eq(unit_name)
    ].copy()
    if len(unit_schedule) != (
        EXPECTED_CASES_PER_UNIT * EXPECTED_SCENARIOS
    ):
        raise AssertionError(
            f"{unit_name}: schedule row count differs."
        )

    unit_formal_time = formal_time[
        formal_time["experiment_id"].astype(str).eq(unit_name)
    ].copy()
    unit_formal_case = formal_case[
        formal_case["experiment_id"].astype(str).eq(unit_name)
    ].copy()
    if len(unit_formal_case) != EXPECTED_CASES_PER_UNIT:
        raise AssertionError(
            f"{unit_name}: formal case count differs."
        )

    scenario_order = scenarios["scenario_id"].astype(str).tolist()
    time_parts: list[pd.DataFrame] = []
    case_rows: list[dict[str, Any]] = []
    audit_rows: list[dict[str, Any]] = []

    for position, case_row in unit_cases.iterrows():
        case_uid = str(case_row["case_uid"])
        arrays = load_case_arrays(case_row)
        case_schedule = unit_schedule[
            unit_schedule["case_uid"].astype(str).eq(case_uid)
        ]
        if len(case_schedule) != EXPECTED_SCENARIOS:
            raise AssertionError(
                f"{case_uid}: schedule scenario count differs."
            )

        formal_case_matches = unit_formal_case[
            unit_formal_case["case_uid"].astype(str).eq(case_uid)
        ]
        if len(formal_case_matches) != 1:
            raise AssertionError(
                f"{case_uid}: formal case row is not unique."
            )

        for scenario_id in scenario_order:
            matches = case_schedule[
                case_schedule["scenario_id"].astype(str).eq(
                    scenario_id
                )
            ]
            if len(matches) != 1:
                raise AssertionError(
                    f"{case_uid}/{scenario_id}: schedule row not unique."
                )
            schedule_row = matches.iloc[0]

            perturbation = regenerate_perturbation(
                arrays,
                schedule_row,
            )
            clean_result = compute_predictions(
                arrays["ndvi_clean"],
                perturbation["perturbed_valid_mask"],
                arrays["center_mask"],
                arrays["boundary_mask"],
                arrays["reference_location"],
                arrays["reference_scale"],
                arrays["reference_count"],
            )
            injected_result = compute_predictions(
                arrays["ndvi_injected"],
                perturbation["perturbed_valid_mask"],
                arrays["center_mask"],
                arrays["boundary_mask"],
                arrays["reference_location"],
                arrays["reference_scale"],
                arrays["reference_count"],
            )

            if not np.array_equal(
                clean_result["parcel_prediction_valid"],
                injected_result["parcel_prediction_valid"],
            ):
                raise AssertionError(
                    "Clean/injected prediction validity differs."
                )

            if scenario_id == "R00_BASELINE":
                formal_rows = unit_formal_time[
                    unit_formal_time["case_uid"].astype(str).eq(
                        case_uid
                    )
                ]
                verify_formal_baseline(
                    formal_rows,
                    arrays,
                    clean_result,
                    injected_result,
                )
                mask_path = (
                    FORMAL_MASK_ROOT
                    / unit_name
                    / formal_mask_filename(case_uid)
                )
                require_path(mask_path)
                mask_hash = sha256_file(mask_path)
                source_kind = "reused_formal_stage16b"
                mask_reused = True
                formal_exact = True
            else:
                mask_path = (
                    paths["mask_root"]
                    / scenario_id
                    / robustness_mask_filename(
                        case_uid,
                        scenario_id,
                    )
                )
                mask_hash = save_prediction_mask(
                    mask_path,
                    case_row,
                    schedule_row,
                    arrays,
                    perturbation,
                    clean_result,
                    injected_result,
                )
                source_kind = "new_stage19b_robustness_run"
                mask_reused = False
                formal_exact = False

            local_rows: list[dict[str, Any]] = []
            append_time_rows(
                local_rows,
                case_row=case_row,
                schedule_row=schedule_row,
                arrays=arrays,
                perturbation=perturbation,
                clean_result=clean_result,
                injected_result=injected_result,
                source_kind=source_kind,
                mask_reused=mask_reused,
            )
            local_time = pd.DataFrame(local_rows)

            case_summary = build_case_summary(
                case_row=case_row,
                schedule_row=schedule_row,
                time_rows=local_time,
                prediction_mask_path=mask_path,
                prediction_mask_sha256=mask_hash,
                source_kind=source_kind,
                mask_reused=mask_reused,
            )

            expected_valid = int(
                schedule_row["perturbed_evaluable_time_count"]
            )
            actual_valid = int(
                case_summary["evaluation_valid_time_count"]
            )
            if actual_valid != expected_valid:
                raise AssertionError(
                    f"{case_uid}/{scenario_id}: "
                    f"evaluable={actual_valid}, expected={expected_valid}"
                )

            expected_event = int(
                schedule_row["event_time_count_retained"]
            )
            actual_event = int(
                case_summary["event_time_count_observed"]
            )
            if actual_event != expected_event:
                raise AssertionError(
                    f"{case_uid}/{scenario_id}: "
                    f"observed event={actual_event}, "
                    f"expected={expected_event}"
                )

            time_parts.append(local_time)
            case_rows.append(case_summary)
            audit_rows.append(
                {
                    "experiment_id": unit_name,
                    "case_uid": case_uid,
                    "parcel_uid": str(case_row["parcel_uid"]),
                    "pilot_case_type": str(
                        case_row["pilot_case_type"]
                    ),
                    "scenario_id": scenario_id,
                    "source_kind": source_kind,
                    "mask_reused": mask_reused,
                    "schedule_regenerated_exactly": True,
                    "formal_baseline_exact": formal_exact,
                    "time_row_count": int(len(local_time)),
                    "evaluation_valid_time_count": actual_valid,
                    "event_time_count_observed": actual_event,
                    "event_all_dropped": bool(
                        case_summary["event_all_dropped"]
                    ),
                    "prediction_mask_exists": bool(
                        mask_path.exists()
                    ),
                    "prediction_mask_hash_matches": bool(
                        sha256_file(mask_path) == mask_hash
                    ),
                    "parcel_gt_unobserved_rows": int(
                        (
                            bool_array(
                                local_time["parcel_time_gt"],
                                label="audit.parcel_gt",
                            )
                            & ~bool_array(
                                local_time["evaluation_time_valid"],
                                label="audit.evaluation_valid",
                            )
                        ).sum()
                    ),
                    "audit_passed": True,
                }
            )

        print(
            f"[{unit_name}] "
            f"[{position + 1:03d}/{EXPECTED_CASES_PER_UNIT:03d}] "
            f"ran/reused {EXPECTED_SCENARIOS} scenarios "
            f"{case_uid}"
        )
        del arrays
        gc.collect()

    unit_time = pd.concat(
        time_parts,
        ignore_index=True,
    ).sort_values(
        [
            "scenario_id",
            "pilot_case_type",
            "case_uid",
            "t_index_zero_based",
        ]
    ).reset_index(drop=True)
    unit_case = pd.DataFrame(case_rows).sort_values(
        [
            "scenario_id",
            "pilot_case_type",
            "case_uid",
        ]
    ).reset_index(drop=True)
    unit_audit = pd.DataFrame(audit_rows).sort_values(
        [
            "scenario_id",
            "pilot_case_type",
            "case_uid",
        ]
    ).reset_index(drop=True)

    expected_case_rows = (
        EXPECTED_CASES_PER_UNIT * EXPECTED_SCENARIOS
    )
    if len(unit_case) != expected_case_rows:
        raise AssertionError(
            f"{unit_name}: case rows={len(unit_case)}"
        )
    if len(unit_time) != int(unit_case["time_count"].sum()):
        raise AssertionError(
            f"{unit_name}: time-row count differs."
        )
    if len(unit_audit) != expected_case_rows:
        raise AssertionError(
            f"{unit_name}: audit-row count differs."
        )
    if not bool_array(
        unit_audit["audit_passed"],
        label=f"{unit_name}.audit_passed",
    ).all():
        raise AssertionError(f"{unit_name}: audit failure.")

    new_mask_count = len(
        list(paths["mask_root"].glob("*/*.npz"))
    )
    expected_new_masks = (
        EXPECTED_CASES_PER_UNIT
        * EXPECTED_NEW_SCENARIOS
    )
    if new_mask_count != expected_new_masks:
        raise AssertionError(
            f"{unit_name}: new masks={new_mask_count}, "
            f"expected={expected_new_masks}"
        )

    save_table(
        unit_time,
        paths["time"],
        paths["time_csv"],
    )
    save_table(
        unit_case,
        paths["case"],
        paths["case_csv"],
    )
    save_table(
        unit_audit,
        paths["audit"],
        paths["audit_csv"],
    )

    manifest = {
        "status": "passed",
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "unit": unit_name,
        "case_index_sha256": case_index_hash,
        "schedule_sha256": schedule_hash,
        "design_audit_sha256": design_audit_hash,
        "formal_time_sha256": formal_time_hash,
        "formal_case_sha256": formal_case_hash,
        "case_count": EXPECTED_CASES_PER_UNIT,
        "scenario_count": EXPECTED_SCENARIOS,
        "case_scenario_rows": int(len(unit_case)),
        "time_rows": int(len(unit_time)),
        "audit_rows": int(len(unit_audit)),
        "new_prediction_masks": int(new_mask_count),
        "reused_formal_masks": EXPECTED_CASES_PER_UNIT,
        "output_hashes": {
            "time": sha256_file(paths["time"]),
            "case": sha256_file(paths["case"]),
            "audit": sha256_file(paths["audit"]),
        },
    }
    paths["manifest"].write_text(
        json.dumps(
            manifest,
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    return unit_time, unit_case, unit_audit, manifest



def build_summary(
    time_frame: pd.DataFrame,
    case_frame: pd.DataFrame,
    scenario_order: list[str],
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []

    for scenario_id in scenario_order:
        times = time_frame[
            time_frame["scenario_id"].astype(str).eq(scenario_id)
        ]
        cases = case_frame[
            case_frame["scenario_id"].astype(str).eq(scenario_id)
        ]
        if len(cases) != EXPECTED_CASES:
            raise AssertionError(
                f"{scenario_id}: case count differs."
            )

        valid = bool_array(
            times["evaluation_time_valid"],
            label=f"{scenario_id}.valid",
        )
        injection_gt = bool_array(
            times["injection_time_gt"],
            label=f"{scenario_id}.injection_gt",
        )
        clean_prediction = bool_array(
            times["clean_parcel_prediction"],
            label=f"{scenario_id}.clean_prediction",
        )
        injected_prediction = bool_array(
            times["injected_parcel_prediction"],
            label=f"{scenario_id}.injected_prediction",
        )

        type_values = times["pilot_case_type"].astype(str)
        core_mask = type_values.eq(
            "core_level_shift"
        ).to_numpy(dtype=bool)
        boundary_mask = type_values.eq(
            "boundary_only"
        ).to_numpy(dtype=bool)
        clean_control_mask = type_values.eq(
            "clean_control"
        ).to_numpy(dtype=bool)

        observed_core = core_mask & injection_gt & valid
        observed_boundary = boundary_mask & injection_gt & valid
        boundary_clean_negative = (
            observed_boundary & ~clean_prediction
        )
        boundary_incremental = (
            boundary_clean_negative & injected_prediction
        )
        clean_control_valid = clean_control_mask & valid

        core_cases = cases[
            cases["pilot_case_type"].astype(str).eq(
                "core_level_shift"
            )
        ]
        observable_core_cases = core_cases[
            pd.to_numeric(
                core_cases["event_time_count_observed"],
                errors="raise",
            ).gt(0)
        ]

        event_any_observed = bool_array(
            observable_core_cases[
                "event_detected_any_observed"
            ],
            label=f"{scenario_id}.event_any_observed",
        )
        event_majority_observed = bool_array(
            observable_core_cases[
                "event_detected_majority_observed"
            ],
            label=f"{scenario_id}.event_majority_observed",
        )
        event_any_end_to_end = bool_array(
            core_cases["event_detected_any_end_to_end"],
            label=f"{scenario_id}.event_any_end_to_end",
        )

        original_core_event_count = int(
            (core_mask & injection_gt).sum()
        )
        observed_core_event_count = int(observed_core.sum())

        rows.append(
            {
                "scenario_id": scenario_id,
                "family": str(cases["family"].iloc[0]),
                "severity_label": str(
                    cases["severity_label"].iloc[0]
                ),
                "replicate": int(cases["replicate"].iloc[0]),
                "missing_date_rate": float(
                    cases["missing_date_rate"].iloc[0]
                ),
                "cloud_pixel_rate": float(
                    cases["cloud_pixel_rate"].iloc[0]
                ),
                "case_count": int(len(cases)),
                "time_row_count": int(len(times)),
                "evaluable_time_rows": int(valid.sum()),
                "invalid_time_rows": int((~valid).sum()),
                "core_event_time_original": (
                    original_core_event_count
                ),
                "core_event_time_observed": (
                    observed_core_event_count
                ),
                "core_event_observation_retention_fraction": (
                    safe_ratio(
                        observed_core_event_count,
                        original_core_event_count,
                    )
                ),
                "core_observed_event_detected": int(
                    injected_prediction[observed_core].sum()
                ),
                "core_observed_event_detection_rate": (
                    safe_ratio(
                        int(
                            injected_prediction[
                                observed_core
                            ].sum()
                        ),
                        observed_core_event_count,
                    )
                ),
                "core_cases_observable": int(
                    len(observable_core_cases)
                ),
                "core_cases_all_event_dates_dropped": int(
                    pd.to_numeric(
                        core_cases["event_time_count_observed"],
                        errors="raise",
                    ).eq(0).sum()
                ),
                "core_event_any_detected_observable": int(
                    event_any_observed.sum()
                ),
                "core_event_any_detection_rate_observable": (
                    safe_ratio(
                        int(event_any_observed.sum()),
                        len(observable_core_cases),
                    )
                ),
                "core_event_any_detected_end_to_end": int(
                    event_any_end_to_end.sum()
                ),
                "core_event_any_detection_rate_end_to_end": (
                    safe_ratio(
                        int(event_any_end_to_end.sum()),
                        len(core_cases),
                    )
                ),
                "core_event_majority_detected_observable": int(
                    event_majority_observed.sum()
                ),
                "core_event_majority_detection_rate_observable": (
                    safe_ratio(
                        int(event_majority_observed.sum()),
                        len(observable_core_cases),
                    )
                ),
                "boundary_incremental_trigger_times": int(
                    boundary_incremental.sum()
                ),
                "boundary_clean_negative_observed_event_times": int(
                    boundary_clean_negative.sum()
                ),
                "boundary_conditional_incremental_trigger_rate": (
                    safe_ratio(
                        int(boundary_incremental.sum()),
                        int(boundary_clean_negative.sum()),
                    )
                ),
                "clean_control_evaluable_time_rows": int(
                    clean_control_valid.sum()
                ),
                "clean_control_alert_times": int(
                    injected_prediction[
                        clean_control_valid
                    ].sum()
                ),
                "clean_control_background_alert_rate": (
                    safe_ratio(
                        int(
                            injected_prediction[
                                clean_control_valid
                            ].sum()
                        ),
                        int(clean_control_valid.sum()),
                    )
                ),
                "all_clean_copy_alert_times": int(
                    clean_prediction[valid].sum()
                ),
                "all_clean_copy_background_alert_rate": (
                    safe_ratio(
                        int(clean_prediction[valid].sum()),
                        int(valid.sum()),
                    )
                ),
            }
        )

    return pd.DataFrame(rows)


def build_unit_summary(
    time_frame: pd.DataFrame,
    case_frame: pd.DataFrame,
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []

    for (
        experiment_id,
        scenario_id,
    ), times in time_frame.groupby(
        ["experiment_id", "scenario_id"],
        sort=False,
    ):
        cases = case_frame[
            case_frame["experiment_id"].astype(str).eq(
                str(experiment_id)
            )
            & case_frame["scenario_id"].astype(str).eq(
                str(scenario_id)
            )
        ]

        valid = bool_array(
            times["evaluation_time_valid"],
            label=f"{experiment_id}/{scenario_id}.valid",
        )
        injection_gt = bool_array(
            times["injection_time_gt"],
            label=f"{experiment_id}/{scenario_id}.gt",
        )
        injected_prediction = bool_array(
            times["injected_parcel_prediction"],
            label=f"{experiment_id}/{scenario_id}.prediction",
        )

        type_values = times["pilot_case_type"].astype(str)
        core_mask = type_values.eq(
            "core_level_shift"
        ).to_numpy(dtype=bool)
        clean_mask = type_values.eq(
            "clean_control"
        ).to_numpy(dtype=bool)
        observed_core = core_mask & injection_gt & valid
        clean_valid = clean_mask & valid

        core_cases = cases[
            cases["pilot_case_type"].astype(str).eq(
                "core_level_shift"
            )
        ]
        event_any_end_to_end = bool_array(
            core_cases["event_detected_any_end_to_end"],
            label=f"{experiment_id}/{scenario_id}.event_any",
        )

        rows.append(
            {
                "experiment_id": str(experiment_id),
                "scenario_id": str(scenario_id),
                "family": str(cases["family"].iloc[0]),
                "severity_label": str(
                    cases["severity_label"].iloc[0]
                ),
                "replicate": int(cases["replicate"].iloc[0]),
                "case_count": int(len(cases)),
                "evaluable_time_rows": int(valid.sum()),
                "invalid_time_rows": int((~valid).sum()),
                "core_event_observation_retention_fraction": (
                    safe_ratio(
                        int(observed_core.sum()),
                        int((core_mask & injection_gt).sum()),
                    )
                ),
                "core_observed_event_detection_rate": (
                    safe_ratio(
                        int(
                            injected_prediction[
                                observed_core
                            ].sum()
                        ),
                        int(observed_core.sum()),
                    )
                ),
                "core_cases_all_event_dates_dropped": int(
                    pd.to_numeric(
                        core_cases["event_time_count_observed"],
                        errors="raise",
                    ).eq(0).sum()
                ),
                "core_event_any_detection_rate_end_to_end": (
                    safe_ratio(
                        int(event_any_end_to_end.sum()),
                        len(core_cases),
                    )
                ),
                "clean_control_background_alert_rate": (
                    safe_ratio(
                        int(
                            injected_prediction[
                                clean_valid
                            ].sum()
                        ),
                        int(clean_valid.sum()),
                    )
                ),
            }
        )

    return pd.DataFrame(rows)


def validate_combined(
    time_frame: pd.DataFrame,
    case_frame: pd.DataFrame,
    summary: pd.DataFrame,
    unit_summary: pd.DataFrame,
) -> None:
    if len(time_frame) != EXPECTED_TIME_ROWS:
        raise AssertionError(
            f"Combined time rows={len(time_frame)}, "
            f"expected={EXPECTED_TIME_ROWS}"
        )
    if len(case_frame) != EXPECTED_CASE_ROWS:
        raise AssertionError(
            f"Combined case rows={len(case_frame)}, "
            f"expected={EXPECTED_CASE_ROWS}"
        )
    if len(summary) != EXPECTED_SUMMARY_ROWS:
        raise AssertionError("Scenario-summary count differs.")
    if len(unit_summary) != EXPECTED_UNIT_SUMMARY_ROWS:
        raise AssertionError("Unit-summary count differs.")

    if time_frame[
        ["scenario_id", "case_uid", "t_index_zero_based"]
    ].duplicated().any():
        raise AssertionError("Duplicate scenario/case/time keys.")
    if case_frame[
        ["scenario_id", "case_uid"]
    ].duplicated().any():
        raise AssertionError("Duplicate scenario/case keys.")

    cases_per_scenario = case_frame.groupby(
        "scenario_id"
    )["case_uid"].nunique()
    if not cases_per_scenario.eq(EXPECTED_CASES).all():
        raise AssertionError(
            "A scenario does not contain all 576 cases."
        )

    scenarios_per_case = case_frame.groupby(
        "case_uid"
    )["scenario_id"].nunique()
    if not scenarios_per_case.eq(EXPECTED_SCENARIOS).all():
        raise AssertionError(
            "A case does not contain all 22 scenarios."
        )

    baseline = summary[
        summary["scenario_id"].eq("R00_BASELINE")
    ]
    if len(baseline) != 1:
        raise AssertionError("Baseline summary is not unique.")
    baseline_row = baseline.iloc[0]
    if int(
        baseline_row["time_row_count"]
    ) != EXPECTED_BASELINE_TIME_ROWS:
        raise AssertionError("Baseline time-row count differs.")
    if int(
        baseline_row["evaluable_time_rows"]
    ) != EXPECTED_BASELINE_EVALUABLE_ROWS:
        raise AssertionError(
            "Baseline evaluable-time count differs."
        )

    new_rows = case_frame[
        ~case_frame["scenario_id"].eq("R00_BASELINE")
    ]
    if len(new_rows) != EXPECTED_NEW_MASKS:
        raise AssertionError("New mask-row count differs.")
    if not new_rows["prediction_mask_path"].map(
        lambda value: Path(str(value)).exists()
    ).all():
        raise AssertionError("A new prediction mask is missing.")

    baseline_rows = case_frame[
        case_frame["scenario_id"].eq("R00_BASELINE")
    ]
    if len(baseline_rows) != EXPECTED_REUSED_MASKS:
        raise AssertionError("Reused baseline-mask count differs.")
    if not bool_array(
        baseline_rows["mask_reused"],
        label="baseline.mask_reused",
    ).all():
        raise AssertionError("A baseline row is not marked reused.")


def main() -> None:
    print("=" * 120)
    print(
        "STAGE 19B — RUN MISSING-DATE / "
        "CLOUD-OCCLUSION ROBUSTNESS BENCHMARK"
    )
    print("=" * 120)
    print(f"Project root : {ROOT}")
    print(f"Design dir   : {DESIGN_DIR}")
    print(f"Result dir   : {RESULT_DIR}")
    print(f"Force final  : {FORCE_FINAL}")
    print(f"Force units  : {sorted(FORCE_UNITS)}")
    print("=" * 120)

    inputs = (
        STAGE19A_PATH,
        FORMAL_RUNNER_PATH,
        CASE_INDEX_PATH,
        BENCHMARK_AUDIT_PATH,
        FORMAL_TIME_PATH,
        FORMAL_CASE_PATH,
        FORMAL_AUDIT_PATH,
        SCENARIO_PATH,
        SCHEDULE_PATH,
        DESIGN_SUMMARY_PATH,
        DESIGN_UNIT_SUMMARY_PATH,
        DESIGN_AUDIT_PATH,
    )
    for path in inputs:
        require_path(path)

    if sha256_file(STAGE19A_PATH) != STAGE19A_SHA256:
        raise AssertionError("Frozen Stage-19a script changed.")
    if sha256_file(FORMAL_RUNNER_PATH) != FORMAL_RUNNER_SHA256:
        raise AssertionError("Frozen formal Stage-16b runner changed.")

    benchmark_audit = load_json(BENCHMARK_AUDIT_PATH)
    formal_audit = load_json(FORMAL_AUDIT_PATH)
    design_audit = load_json(DESIGN_AUDIT_PATH)
    for label, audit in (
        ("benchmark independent audit", benchmark_audit),
        ("formal BA-PRPAD audit", formal_audit),
        ("Stage-19a design audit", design_audit),
    ):
        if audit.get("status") != "passed":
            raise AssertionError(f"{label} did not pass.")

    design_hashes = design_audit.get("output_hashes", {})
    design_outputs = {
        "scenario_registry": SCENARIO_PATH,
        "case_scenario_schedule": SCHEDULE_PATH,
        "scenario_summary": DESIGN_SUMMARY_PATH,
        "unit_scenario_summary": DESIGN_UNIT_SUMMARY_PATH,
    }
    for key, path in design_outputs.items():
        if sha256_file(path) != design_hashes.get(key):
            raise AssertionError(
                f"Stage-19a output hash mismatch: {key}"
            )

    final_outputs = (
        TIME_NPY,
        TIME_CSV,
        CASE_NPY,
        CASE_CSV,
        SUMMARY_NPY,
        SUMMARY_CSV,
        UNIT_SUMMARY_NPY,
        UNIT_SUMMARY_CSV,
        MANIFEST_JSON,
    )
    existing = [path for path in final_outputs if path.exists()]
    if existing and not FORCE_FINAL:
        raise FileExistsError(
            "Stage-19b final outputs already exist. Passed unit "
            "checkpoints remain reusable. Move only these files:\n"
            + "\n".join(str(path) for path in existing)
        )
    if FORCE_FINAL:
        for path in existing:
            path.unlink()

    case_index = read_table(CASE_INDEX_PATH)
    scenarios = read_table(SCENARIO_PATH)
    schedule = read_table(SCHEDULE_PATH)
    formal_time = read_table(FORMAL_TIME_PATH)
    formal_case = read_table(FORMAL_CASE_PATH)

    require_columns(
        case_index,
        {
            "year",
            "region",
            "experiment_id",
            "file",
            "parcel_id",
            "crop_label",
            "parcel_uid",
            "case_uid",
            "pilot_case_type",
            "clean_case_path",
            "clean_case_sha256",
            "reference_path",
            "reference_sha256",
            "injected_case_path",
            "injected_case_sha256",
        },
        "generated case index",
    )

    if len(case_index) != EXPECTED_CASES:
        raise AssertionError("Case-index count differs.")
    if len(scenarios) != EXPECTED_SCENARIOS:
        raise AssertionError("Scenario count differs.")
    if len(schedule) != EXPECTED_CASE_ROWS:
        raise AssertionError("Schedule row count differs.")
    if len(formal_time) != EXPECTED_BASELINE_TIME_ROWS:
        raise AssertionError("Formal time-row count differs.")
    if len(formal_case) != EXPECTED_CASES:
        raise AssertionError("Formal case count differs.")

    scenario_order = scenarios["scenario_id"].astype(str).tolist()
    if len(scenario_order) != len(set(scenario_order)):
        raise AssertionError("Duplicate scenario IDs.")
    if "R00_BASELINE" not in scenario_order:
        raise AssertionError("Baseline scenario is missing.")

    case_index_hash = sha256_file(CASE_INDEX_PATH)
    schedule_hash = sha256_file(SCHEDULE_PATH)
    design_audit_hash = sha256_file(DESIGN_AUDIT_PATH)
    formal_time_hash = sha256_file(FORMAL_TIME_PATH)
    formal_case_hash = sha256_file(FORMAL_CASE_PATH)

    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    UNIT_ROOT.mkdir(parents=True, exist_ok=True)

    time_parts: list[pd.DataFrame] = []
    case_parts: list[pd.DataFrame] = []
    audit_parts: list[pd.DataFrame] = []
    unit_manifests: list[dict[str, Any]] = []

    for year, region in UNITS:
        unit_name = f"{year}_{region}"
        if checkpoint_valid(
            unit_name=unit_name,
            case_index_hash=case_index_hash,
            schedule_hash=schedule_hash,
            design_audit_hash=design_audit_hash,
            formal_time_hash=formal_time_hash,
            formal_case_hash=formal_case_hash,
        ):
            (
                unit_time,
                unit_case,
                unit_audit,
                unit_manifest,
            ) = load_unit_checkpoint(unit_name)
            print(f"[{unit_name}] valid checkpoint reused.")
        else:
            print("\n" + "#" * 120)
            print(f"RUN ROBUSTNESS UNIT: {unit_name}")
            print("#" * 120)
            (
                unit_time,
                unit_case,
                unit_audit,
                unit_manifest,
            ) = run_unit(
                year=year,
                region=region,
                case_index=case_index,
                schedule=schedule,
                scenarios=scenarios,
                formal_time=formal_time,
                formal_case=formal_case,
                case_index_hash=case_index_hash,
                schedule_hash=schedule_hash,
                design_audit_hash=design_audit_hash,
                formal_time_hash=formal_time_hash,
                formal_case_hash=formal_case_hash,
            )
            print(
                f"[{unit_name}] ROBUSTNESS UNIT CHECKPOINT PASSED"
            )

        time_parts.append(unit_time)
        case_parts.append(unit_case)
        audit_parts.append(unit_audit)
        unit_manifests.append(unit_manifest)

    combined_time = pd.concat(
        time_parts,
        ignore_index=True,
    ).sort_values(
        [
            "scenario_id",
            "experiment_id",
            "pilot_case_type",
            "case_uid",
            "t_index_zero_based",
        ]
    ).reset_index(drop=True)
    combined_case = pd.concat(
        case_parts,
        ignore_index=True,
    ).sort_values(
        [
            "scenario_id",
            "experiment_id",
            "pilot_case_type",
            "case_uid",
        ]
    ).reset_index(drop=True)
    combined_audit = pd.concat(
        audit_parts,
        ignore_index=True,
    )

    summary = build_summary(
        combined_time,
        combined_case,
        scenario_order,
    )
    unit_summary = build_unit_summary(
        combined_time,
        combined_case,
    )
    validate_combined(
        combined_time,
        combined_case,
        summary,
        unit_summary,
    )

    if not bool_array(
        combined_audit["audit_passed"],
        label="combined.audit_passed",
    ).all():
        raise AssertionError("A combined audit row failed.")

    save_table(combined_time, TIME_NPY, TIME_CSV)
    save_table(combined_case, CASE_NPY, CASE_CSV)
    save_table(summary, SUMMARY_NPY, SUMMARY_CSV)
    save_table(
        unit_summary,
        UNIT_SUMMARY_NPY,
        UNIT_SUMMARY_CSV,
    )

    actual_new_masks = sum(
        len(
            list(
                (
                    UNIT_ROOT
                    / f"{year}_{region}"
                    / "prediction_masks"
                ).glob("*/*.npz")
            )
        )
        for year, region in UNITS
    )
    if actual_new_masks != EXPECTED_NEW_MASKS:
        raise AssertionError(
            f"New masks={actual_new_masks}, "
            f"expected={EXPECTED_NEW_MASKS}"
        )

    manifest = {
        "status": "passed",
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "project_root": str(ROOT),
        "design_directory": str(DESIGN_DIR),
        "result_directory": str(RESULT_DIR),
        "method": "BA-PRPAD",
        "parameters": {
            "k": K,
            "tau": TAU,
            "center_weight": CENTER_WEIGHT,
            "boundary_weight": BOUNDARY_WEIGHT,
            "minimum_reference_valid_count": (
                MIN_REFERENCE_VALID_COUNT
            ),
            "reference_mode": (
                "frozen leave-one-out crop-core median/MAD"
            ),
        },
        "input_hashes": {
            "stage19a_script": sha256_file(STAGE19A_PATH),
            "formal_runner": sha256_file(FORMAL_RUNNER_PATH),
            "case_index": case_index_hash,
            "benchmark_audit": sha256_file(
                BENCHMARK_AUDIT_PATH
            ),
            "formal_time": formal_time_hash,
            "formal_case": formal_case_hash,
            "formal_audit": sha256_file(FORMAL_AUDIT_PATH),
            "scenario_registry": sha256_file(SCENARIO_PATH),
            "case_scenario_schedule": schedule_hash,
            "design_audit": design_audit_hash,
        },
        "counts": {
            "cases": EXPECTED_CASES,
            "scenarios": EXPECTED_SCENARIOS,
            "new_computed_scenarios": EXPECTED_NEW_SCENARIOS,
            "reused_formal_scenarios": 1,
            "combined_case_rows": int(len(combined_case)),
            "combined_time_rows": int(len(combined_time)),
            "new_prediction_masks": int(actual_new_masks),
            "reused_formal_prediction_masks": (
                EXPECTED_REUSED_MASKS
            ),
            "scenario_summary_rows": int(len(summary)),
            "unit_summary_rows": int(len(unit_summary)),
        },
        "verification": {
            "benchmark_regenerated": False,
            "injections_regenerated": False,
            "ground_truth_regenerated": False,
            "reference_statistics_recomputed": False,
            "same_perturbation_applied_to_clean_and_injected": True,
            "every_seed_and_signature_verified": True,
            "formal_baseline_exactly_verified_and_reused": True,
            "new_baseline_mask_written": False,
            "all_new_prediction_masks_exist": True,
            "cloud_proxy_is_real_cloud_mask": False,
            "clean_control_metric_is_confirmed_fpr": False,
            "event_observation_retention_reported": True,
        },
        "unit_manifests": unit_manifests,
        "output_hashes": {
            "combined_time": sha256_file(TIME_NPY),
            "combined_case": sha256_file(CASE_NPY),
            "scenario_summary": sha256_file(SUMMARY_NPY),
            "unit_summary": sha256_file(UNIT_SUMMARY_NPY),
        },
        "next_required_step": (
            "Run Stage 19c independent audit before interpretation."
        ),
    }
    MANIFEST_JSON.write_text(
        json.dumps(
            manifest,
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    display_columns = [
        "scenario_id",
        "core_event_observation_retention_fraction",
        "core_observed_event_detection_rate",
        "core_event_any_detection_rate_observable",
        "core_event_any_detection_rate_end_to_end",
        "boundary_conditional_incremental_trigger_rate",
        "clean_control_background_alert_rate",
        "invalid_time_rows",
    ]

    print("\n" + "=" * 120)
    print("STAGE 19B ROBUSTNESS BENCHMARK RUN PASSED")
    print("=" * 120)
    print(f"Cases                   : {EXPECTED_CASES:,}")
    print(f"Scenarios               : {EXPECTED_SCENARIOS:,}")
    print(
        f"New computed scenarios  : {EXPECTED_NEW_SCENARIOS:,}"
    )
    print("Reused formal scenarios : 1")
    print(f"Combined case rows      : {len(combined_case):,}")
    print(f"Combined time rows      : {len(combined_time):,}")
    print(f"New prediction masks    : {actual_new_masks:,}")
    print(
        f"Reused formal masks     : {EXPECTED_REUSED_MASKS:,}"
    )
    print(f"Scenario summary rows   : {len(summary):,}")
    print(f"Unit summary rows       : {len(unit_summary):,}")
    print("\nROBUSTNESS RUN SUMMARY")
    print(summary[display_columns].to_string(index=False))
    print(f"\nTime NPY    : {TIME_NPY}")
    print(f"Case NPY    : {CASE_NPY}")
    print(f"Summary NPY : {SUMMARY_NPY}")
    print(f"Manifest    : {MANIFEST_JSON}")


if __name__ == "__main__":
    main()
