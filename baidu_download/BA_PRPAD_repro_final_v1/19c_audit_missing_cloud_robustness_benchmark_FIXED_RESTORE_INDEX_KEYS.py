# -*- coding: utf-8 -*-
"""Stage 19c fixed: independent audit of missing-date/cloud robustness results.

Fixes
-----
1. Failure rows are persisted and reported before unit-summary comparison.
2. ``case_uid`` and ``scenario_id`` are restored after selecting rows from
   MultiIndex lookup tables. Pandas removes index fields from the selected
   Series; the earlier audit then raised ``KeyError: 'case_uid'`` before any
   scientific comparison for all 96 x 22 rows in the first unit.

These fixes do not change perturbation generation, BA-PRPAD prediction, mask
verification, table comparison, summary formulas, tolerances, frozen inputs,
or pass criteria.

This script independently regenerates every frozen perturbation, recomputes
BA-PRPAD for all 576 cases and 22 scenarios, audits all 12,096 newly written
prediction masks, and verifies exact reuse of the 576 formal baseline results.

It does not import Stage 19b and does not alter any Stage-19a or Stage-19b
output. Passed year-region audit checkpoints are reusable.

Interpretation guardrails
-------------------------
- The cloud condition is a deterministic valid-pixel occlusion proxy, not a
  real cloud geometry or radiometry experiment.
- Missing-date scenarios may remove injected-event observations. Detection
  conditional on retained observations and end-to-end case detection are
  distinct endpoints.
- Clean-control alert rate is background alert burden, not confirmed FPR.
- The deterministic semisynthetic holdout does not support population-wide
  superiority claims.

Outputs
-------
output_npy_v1/19_missing_cloud_robustness_v1/independent_audit_v1/
    unit_audits/<year_region>/
    robustness_independent_audit_detail.npy/.csv
    robustness_independent_audit_failures.npy/.csv
    robustness_independent_scenario_summary.npy/.csv
    robustness_independent_unit_summary.npy/.csv
    robustness_structural_checks.npy/.csv
    robustness_independent_audit.json
"""

from __future__ import annotations

import gc
import hashlib
import json
import math
import shutil
from collections import defaultdict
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
EXPECTED_DETAIL_ROWS = 12672
EXPECTED_TIME_ROWS = 469326
EXPECTED_NEW_MASKS = 12096
EXPECTED_FORMAL_MASKS = 576
EXPECTED_SCENARIO_SUMMARY_ROWS = 22
EXPECTED_UNIT_SUMMARY_ROWS = 132
EXPECTED_FORMAL_TIME_ROWS = 21333
EXPECTED_FORMAL_EVALUABLE_ROWS = 20693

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

STAGE19B_FILENAME = (
    "19b_run_missing_cloud_robustness_benchmark.py"
)
STAGE19B_SHA256 = (
    "21b9b35a7d16a8d1d088a0b6442cad2c"
    "cdd3bdd98518904f3540ddcb17506a3e"
)

FORMAL_RUNNER_FILENAME = (
    "16b_run_ba_prpad_full_benchmark_"
    "FIXED_INVALID_REFERENCE_TIMES.py"
)
FORMAL_RUNNER_SHA256 = (
    "e6a316eacb7a46361d0ea9f8f7a7c30"
    "e117eafabc801b5010dd159166f0c43a5"
)

TABLE_ATOL = 2e-12
TABLE_RTOL = 2e-12
MASK_FLOAT_ATOL = 7e-7
MASK_FLOAT_RTOL = 7e-7

FORCE_FINAL = False
FORCE_UNITS: set[str] = set()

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
STAGE19B_PATH = ROOT / STAGE19B_FILENAME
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
DESIGN_AUDIT_PATH = DESIGN_DIR / "robustness_design_freeze_audit.json"

RUN_DIR = (
    OUTPUT_ROOT
    / "19_missing_cloud_robustness_v1"
    / "run_v1"
)
RUN_TIME_PATH = RUN_DIR / "robustness_full_time_predictions.npy"
RUN_CASE_PATH = RUN_DIR / "robustness_full_case_diagnostics.npy"
RUN_SUMMARY_PATH = RUN_DIR / "robustness_scenario_summary.npy"
RUN_UNIT_SUMMARY_PATH = RUN_DIR / "robustness_unit_summary.npy"
RUN_MANIFEST_PATH = RUN_DIR / "robustness_run_manifest.json"
RUN_UNIT_ROOT = RUN_DIR / "unit_runs"

AUDIT_DIR = (
    OUTPUT_ROOT
    / "19_missing_cloud_robustness_v1"
    / "independent_audit_v1"
)
AUDIT_UNIT_ROOT = AUDIT_DIR / "unit_audits"
ARCHIVE_ROOT = AUDIT_DIR / "_incomplete_or_invalid_unit_audits"

DETAIL_NPY = AUDIT_DIR / "robustness_independent_audit_detail.npy"
DETAIL_CSV = AUDIT_DIR / "robustness_independent_audit_detail.csv"
FAILURE_NPY = AUDIT_DIR / "robustness_independent_audit_failures.npy"
FAILURE_CSV = AUDIT_DIR / "robustness_independent_audit_failures.csv"
SUMMARY_NPY = (
    AUDIT_DIR / "robustness_independent_scenario_summary.npy"
)
SUMMARY_CSV = (
    AUDIT_DIR / "robustness_independent_scenario_summary.csv"
)
UNIT_SUMMARY_NPY = (
    AUDIT_DIR / "robustness_independent_unit_summary.npy"
)
UNIT_SUMMARY_CSV = (
    AUDIT_DIR / "robustness_independent_unit_summary.csv"
)
STRUCTURAL_NPY = AUDIT_DIR / "robustness_structural_checks.npy"
STRUCTURAL_CSV = AUDIT_DIR / "robustness_structural_checks.csv"
AUDIT_JSON = AUDIT_DIR / "robustness_independent_audit.json"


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


def perturbation_signature(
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


def assert_exact(
    actual: np.ndarray,
    expected: np.ndarray,
    label: str,
) -> None:
    actual = np.asarray(actual)
    expected = np.asarray(expected)
    if actual.shape != expected.shape:
        raise AssertionError(
            f"{label}: shapes differ {actual.shape} != {expected.shape}"
        )
    if not np.array_equal(actual, expected):
        mismatch = int(np.sum(actual != expected))
        raise AssertionError(
            f"{label}: values differ in {mismatch} elements."
        )


def assert_close(
    actual: np.ndarray,
    expected: np.ndarray,
    label: str,
    *,
    atol: float = TABLE_ATOL,
    rtol: float = TABLE_RTOL,
) -> float:
    actual = np.asarray(actual, dtype=np.float64)
    expected = np.asarray(expected, dtype=np.float64)
    if actual.shape != expected.shape:
        raise AssertionError(
            f"{label}: shapes differ {actual.shape} != {expected.shape}"
        )
    if not np.allclose(
        actual,
        expected,
        atol=atol,
        rtol=rtol,
        equal_nan=True,
    ):
        finite = np.isfinite(actual) & np.isfinite(expected)
        if finite.any():
            maximum = float(np.max(np.abs(actual[finite] - expected[finite])))
        else:
            maximum = np.inf
        raise AssertionError(
            f"{label}: maximum absolute difference={maximum}"
        )
    finite = np.isfinite(actual) & np.isfinite(expected)
    if not finite.any():
        return 0.0
    return float(np.max(np.abs(actual[finite] - expected[finite])))


def formal_mask_filename(case_uid: str) -> str:
    token = hashlib.sha256(case_uid.encode("utf-8")).hexdigest()[:24]
    return f"ba_prpad_{token}.npz"


def robustness_mask_filename(case_uid: str, scenario_id: str) -> str:
    token = hashlib.sha256(
        f"{scenario_id}::{case_uid}".encode("utf-8")
    ).hexdigest()[:24]
    return f"{scenario_id}_{token}.npz"



def load_case_arrays(row: pd.Series) -> dict[str, Any]:
    clean_path = Path(str(row["clean_case_path"]))
    reference_path = Path(str(row["reference_path"]))
    injected_path = Path(str(row["injected_case_path"]))

    for path in (clean_path, reference_path, injected_path):
        require_path(path)

    source_hashes = (
        (clean_path, str(row["clean_case_sha256"]), "clean"),
        (reference_path, str(row["reference_sha256"]), "reference"),
        (injected_path, str(row["injected_case_sha256"]), "injected"),
    )
    for source_path, expected_hash, label in source_hashes:
        actual_hash = sha256_file(source_path)
        if actual_hash != expected_hash:
            raise AssertionError(
                f"{label} source hash differs."
            )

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
        raise AssertionError(
            "Case UID differs across source NPZ files."
        )

    if ndvi_clean.shape != ndvi_injected.shape:
        raise AssertionError("Clean/injected NDVI shapes differ.")

    assert_exact(injected_valid, valid_mask, "clean/injected valid mask")
    assert_exact(
        injected_center,
        center_mask,
        "clean/injected center mask",
    )
    assert_exact(
        injected_boundary,
        boundary_mask,
        "clean/injected boundary mask",
    )
    assert_exact(
        valid_mask,
        np.isfinite(ndvi_clean),
        "clean finite mask",
    )
    assert_exact(
        valid_mask,
        np.isfinite(ndvi_injected),
        "injected finite mask",
    )

    pixel_count, time_count = ndvi_clean.shape
    if center_mask.shape != (pixel_count,):
        raise AssertionError("Center-mask shape differs.")
    if boundary_mask.shape != (pixel_count,):
        raise AssertionError("Boundary-mask shape differs.")
    if np.any(center_mask & boundary_mask):
        raise AssertionError("Center/boundary masks overlap.")
    if not np.all(center_mask | boundary_mask):
        raise AssertionError(
            "Center/boundary masks are not exhaustive."
        )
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
    expected_seed = int(schedule_row["deterministic_seed"])
    if seed != expected_seed:
        raise AssertionError(
            f"{case_uid}/{scenario_id}: seed differs."
        )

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
    assert_exact(
        dropped_dates,
        frozen_dates,
        f"{case_uid}/{scenario_id} dropped dates",
    )

    perturbed_valid = valid_mask.copy()
    date_dropped_vector = np.zeros(valid_mask.shape[1], dtype=bool)
    if dropped_dates.size:
        perturbed_valid[:, dropped_dates] = False
        date_dropped_vector[dropped_dates] = True

    cloud_mask = np.zeros_like(valid_mask, dtype=bool)
    cloud_masks: list[tuple[int, np.ndarray]] = []

    if cloud_rate > 0.0:
        dropped_set = set(int(value) for value in dropped_dates.tolist())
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
                        "Occlusion proxy selected invalid observations."
                    )
                cloud_mask[masked, time_index] = True
                perturbed_valid[masked, time_index] = False
                cloud_masks.append((time_index, masked))

    signature = perturbation_signature(dropped_dates, cloud_masks)
    if signature != str(
        schedule_row["perturbation_signature_sha256"]
    ):
        raise AssertionError(
            f"{case_uid}/{scenario_id}: signature differs."
        )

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
                f"{case_uid}/{scenario_id}/{field}: "
                f"{actual} != {expected}"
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


def independent_predict(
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

    reference_valid = (
        np.isfinite(reference_location)
        & np.isfinite(reference_scale)
        & (reference_scale > 0)
        & (reference_count >= MIN_REFERENCE_VALID_COUNT)
    )

    weights = np.empty(ndvi.shape[0], dtype=np.float64)
    weights[center_mask] = CENTER_WEIGHT
    weights[boundary_mask] = BOUNDARY_WEIGHT

    observation_valid = (
        valid_mask
        & np.isfinite(ndvi)
        & reference_valid[None, :]
    )

    standardized = np.full(ndvi.shape, np.nan, dtype=np.float64)
    denominator = reference_scale[None, :] * weights[:, None]
    np.divide(
        np.abs(ndvi - reference_location[None, :]),
        denominator,
        out=standardized,
        where=observation_valid,
    )

    pixel_anomaly = observation_valid & (standardized > K)

    result: dict[str, np.ndarray] = {
        "reference_time_valid": reference_valid,
        "valid_observation": observation_valid,
        "anomaly_score": standardized,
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

        result[f"{zone}_valid_count"] = valid_count
        result[f"{zone}_anomaly_count"] = anomaly_count
        result[f"{zone}_anomaly_rate"] = anomaly_rate

    prediction_valid = (
        reference_valid
        & np.isfinite(result["center_anomaly_rate"])
    )
    parcel_score = result["center_anomaly_rate"]
    parcel_prediction = prediction_valid & (parcel_score >= TAU)

    result["parcel_prediction_valid"] = prediction_valid
    result["parcel_score"] = parcel_score
    result["parcel_prediction"] = parcel_prediction
    return result



MASK_BOOL_KEYS = (
    "date_dropped_vector",
    "cloud_occlusion_mask",
    "original_valid_mask",
    "perturbed_valid_mask",
    "center_mask",
    "boundary_mask",
    "injection_time_gt",
    "parcel_time_gt",
    "phenological_pixel_gt",
    "reference_time_valid",
    "clean_pixel_anomaly",
    "injected_pixel_anomaly",
    "clean_parcel_prediction_valid",
    "injected_parcel_prediction_valid",
    "clean_parcel_prediction",
    "injected_parcel_prediction",
)

MASK_FLOAT_KEYS = (
    "reference_location",
    "reference_scale",
    "clean_anomaly_score",
    "injected_anomaly_score",
    "clean_parcel_score",
    "injected_parcel_score",
    "clean_center_anomaly_rate",
    "injected_center_anomaly_rate",
    "clean_boundary_anomaly_rate",
    "injected_boundary_anomaly_rate",
    "clean_all_anomaly_rate",
    "injected_all_anomaly_rate",
)


def expected_mask_arrays(
    arrays: dict[str, Any],
    perturbation: dict[str, Any],
    clean_result: dict[str, np.ndarray],
    injected_result: dict[str, np.ndarray],
) -> dict[str, np.ndarray]:
    return {
        "date_dropped_vector": perturbation[
            "date_dropped_vector"
        ],
        "cloud_occlusion_mask": perturbation[
            "cloud_occlusion_mask"
        ],
        "original_valid_mask": arrays["valid_mask"],
        "perturbed_valid_mask": perturbation[
            "perturbed_valid_mask"
        ],
        "center_mask": arrays["center_mask"],
        "boundary_mask": arrays["boundary_mask"],
        "injection_time_gt": arrays["injection_time_gt"],
        "parcel_time_gt": arrays["parcel_time_gt"],
        "phenological_pixel_gt": arrays[
            "phenological_pixel_gt"
        ],
        "reference_time_valid": clean_result[
            "reference_time_valid"
        ],
        "clean_pixel_anomaly": clean_result["pixel_anomaly"],
        "injected_pixel_anomaly": injected_result[
            "pixel_anomaly"
        ],
        "clean_parcel_prediction_valid": clean_result[
            "parcel_prediction_valid"
        ],
        "injected_parcel_prediction_valid": injected_result[
            "parcel_prediction_valid"
        ],
        "clean_parcel_prediction": clean_result[
            "parcel_prediction"
        ],
        "injected_parcel_prediction": injected_result[
            "parcel_prediction"
        ],
        "reference_location": arrays["reference_location"],
        "reference_scale": arrays["reference_scale"],
        "clean_anomaly_score": clean_result["anomaly_score"],
        "injected_anomaly_score": injected_result["anomaly_score"],
        "clean_parcel_score": clean_result["parcel_score"],
        "injected_parcel_score": injected_result["parcel_score"],
        "clean_center_anomaly_rate": clean_result[
            "center_anomaly_rate"
        ],
        "injected_center_anomaly_rate": injected_result[
            "center_anomaly_rate"
        ],
        "clean_boundary_anomaly_rate": clean_result[
            "boundary_anomaly_rate"
        ],
        "injected_boundary_anomaly_rate": injected_result[
            "boundary_anomaly_rate"
        ],
        "clean_all_anomaly_rate": clean_result[
            "all_anomaly_rate"
        ],
        "injected_all_anomaly_rate": injected_result[
            "all_anomaly_rate"
        ],
    }


def audit_new_prediction_mask(
    *,
    mask_path: Path,
    expected_hash: str,
    case_row: pd.Series,
    schedule_row: pd.Series,
    arrays: dict[str, Any],
    perturbation: dict[str, Any],
    clean_result: dict[str, np.ndarray],
    injected_result: dict[str, np.ndarray],
) -> dict[str, Any]:
    require_path(mask_path)
    actual_hash = sha256_file(mask_path)
    if actual_hash != expected_hash:
        raise AssertionError("Prediction-mask file hash differs.")

    expected_arrays = expected_mask_arrays(
        arrays,
        perturbation,
        clean_result,
        injected_result,
    )

    max_float_difference = 0.0

    with np.load(mask_path, allow_pickle=False) as data:
        required_keys = {
            "scenario_id",
            "family",
            "severity_label",
            "replicate",
            "missing_date_rate",
            "cloud_pixel_rate",
            "deterministic_seed",
            "perturbation_signature_sha256",
            "case_uid",
            "parcel_uid",
            "pilot_case_type",
            "k",
            "tau",
            "center_weight",
            "boundary_weight",
            "minimum_reference_valid_count",
            "time_columns",
            "reference_count",
            "clean_case_sha256",
            "reference_sha256",
            "injected_case_sha256",
            *MASK_BOOL_KEYS,
            *MASK_FLOAT_KEYS,
        }
        missing = sorted(required_keys - set(data.files))
        if missing:
            raise KeyError(
                f"Prediction mask missing keys: {missing}"
            )

        scalar_checks = {
            "scenario_id": str(schedule_row["scenario_id"]),
            "family": str(schedule_row["family"]),
            "severity_label": str(
                schedule_row["severity_label"]
            ),
            "replicate": int(schedule_row["replicate"]),
            "deterministic_seed": int(
                schedule_row["deterministic_seed"]
            ),
            "perturbation_signature_sha256": str(
                schedule_row["perturbation_signature_sha256"]
            ),
            "case_uid": str(case_row["case_uid"]),
            "parcel_uid": str(case_row["parcel_uid"]),
            "pilot_case_type": str(
                case_row["pilot_case_type"]
            ),
            "minimum_reference_valid_count": (
                MIN_REFERENCE_VALID_COUNT
            ),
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
        for key, expected in scalar_checks.items():
            actual = scalar(data, key)
            if str(actual) != str(expected):
                raise AssertionError(
                    f"Mask scalar {key}: {actual!r} != {expected!r}"
                )

        float_scalar_checks = {
            "missing_date_rate": float(
                schedule_row["missing_date_rate"]
            ),
            "cloud_pixel_rate": float(
                schedule_row["cloud_pixel_rate"]
            ),
            "k": K,
            "tau": TAU,
            "center_weight": CENTER_WEIGHT,
            "boundary_weight": BOUNDARY_WEIGHT,
        }
        for key, expected in float_scalar_checks.items():
            assert_close(
                np.asarray([scalar(data, key)]),
                np.asarray([expected]),
                f"mask scalar {key}",
                atol=MASK_FLOAT_ATOL,
                rtol=MASK_FLOAT_RTOL,
            )

        time_columns = [
            str(value)
            for value in np.asarray(data["time_columns"]).tolist()
        ]
        if time_columns != arrays["time_columns"]:
            raise AssertionError("Mask time columns differ.")

        assert_exact(
            np.asarray(data["reference_count"], dtype=np.int32),
            arrays["reference_count"],
            "mask reference count",
        )

        for key in MASK_BOOL_KEYS:
            assert_exact(
                np.asarray(data[key], dtype=bool),
                np.asarray(expected_arrays[key], dtype=bool),
                f"mask {key}",
            )

        for key in MASK_FLOAT_KEYS:
            difference = assert_close(
                np.asarray(data[key], dtype=np.float64),
                np.asarray(expected_arrays[key], dtype=np.float64),
                f"mask {key}",
                atol=MASK_FLOAT_ATOL,
                rtol=MASK_FLOAT_RTOL,
            )
            max_float_difference = max(
                max_float_difference,
                difference,
            )

    return {
        "mask_hash_verified": True,
        "mask_metadata_verified": True,
        "mask_boolean_arrays_verified": True,
        "mask_float_arrays_verified": True,
        "mask_max_float_difference": max_float_difference,
    }


def audit_formal_mask_reference(
    *,
    mask_path: Path,
    expected_hash: str,
    case_uid: str,
) -> dict[str, Any]:
    expected_path = (
        FORMAL_MASK_ROOT
        / mask_path.parent.name
        / formal_mask_filename(case_uid)
    )
    if mask_path.resolve() != expected_path.resolve():
        raise AssertionError(
            "Formal baseline mask path is not the frozen path."
        )
    require_path(mask_path)
    if sha256_file(mask_path) != expected_hash:
        raise AssertionError("Formal baseline mask hash differs.")
    return {
        "mask_hash_verified": True,
        "mask_metadata_verified": True,
        "mask_boolean_arrays_verified": True,
        "mask_float_arrays_verified": True,
        "mask_max_float_difference": 0.0,
    }


TIME_BOOL_COLUMNS = (
    "injection_time_gt",
    "parcel_time_gt",
    "date_dropped",
    "reference_time_valid",
    "clean_parcel_prediction_valid",
    "injected_parcel_prediction_valid",
    "evaluation_time_valid",
    "event_observed",
    "clean_parcel_prediction",
    "injected_parcel_prediction",
)

TIME_INT_COLUMNS = (
    "t_index_zero_based",
    "t_index_one_based",
    "deterministic_seed",
    "cloud_masked_valid_observation_count",
    "original_valid_observation_count",
    "perturbed_valid_observation_count",
    "reference_count",
    "clean_center_valid_count",
    "clean_center_anomaly_count",
    "clean_boundary_valid_count",
    "clean_boundary_anomaly_count",
    "clean_all_valid_count",
    "clean_all_anomaly_count",
    "injected_center_valid_count",
    "injected_center_anomaly_count",
    "injected_boundary_valid_count",
    "injected_boundary_anomaly_count",
    "injected_all_valid_count",
    "injected_all_anomaly_count",
)

TIME_FLOAT_COLUMNS = (
    "missing_date_rate",
    "cloud_pixel_rate",
    "k",
    "tau",
    "center_weight",
    "boundary_weight",
    "retained_valid_observation_fraction",
    "reference_location",
    "reference_scale",
    "clean_parcel_score",
    "injected_parcel_score",
    "clean_center_anomaly_rate",
    "clean_boundary_anomaly_rate",
    "clean_all_anomaly_rate",
    "injected_center_anomaly_rate",
    "injected_boundary_anomaly_rate",
    "injected_all_anomaly_rate",
)

TIME_TEXT_COLUMNS = (
    "year",
    "region",
    "experiment_id",
    "file",
    "parcel_uid",
    "case_uid",
    "pilot_case_type",
    "case_type",
    "scenario_id",
    "family",
    "severity_label",
    "perturbation_signature_sha256",
    "source_kind",
    "time_column",
)


def expected_time_frame(
    *,
    case_row: pd.Series,
    schedule_row: pd.Series,
    arrays: dict[str, Any],
    perturbation: dict[str, Any],
    clean_result: dict[str, np.ndarray],
    injected_result: dict[str, np.ndarray],
    source_kind: str,
    mask_reused: bool,
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    original_valid = arrays["valid_mask"]
    perturbed_valid = perturbation["perturbed_valid_mask"]
    cloud_mask = perturbation["cloud_occlusion_mask"]
    date_dropped = perturbation["date_dropped_vector"]

    base = {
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

    for index, time_column in enumerate(arrays["time_columns"]):
        original_count = int(original_valid[:, index].sum())
        retained_count = int(perturbed_valid[:, index].sum())

        row = {
            **base,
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

    return pd.DataFrame(rows)


def compare_time_frames(
    actual: pd.DataFrame,
    expected: pd.DataFrame,
    *,
    label: str,
) -> dict[str, Any]:
    required = (
        set(TIME_BOOL_COLUMNS)
        | set(TIME_INT_COLUMNS)
        | set(TIME_FLOAT_COLUMNS)
        | set(TIME_TEXT_COLUMNS)
        | {
            "parcel_id",
            "crop_label",
            "replicate",
            "mask_reused",
            "minimum_reference_valid_count",
        }
    )
    require_columns(actual, required, f"{label} actual time")
    require_columns(expected, required, f"{label} expected time")

    actual = actual.sort_values(
        "t_index_zero_based"
    ).reset_index(drop=True)
    expected = expected.sort_values(
        "t_index_zero_based"
    ).reset_index(drop=True)

    if len(actual) != len(expected):
        raise AssertionError(
            f"{label}: time row counts differ."
        )

    for column in TIME_TEXT_COLUMNS:
        left = actual[column].astype(str).to_numpy()
        right = expected[column].astype(str).to_numpy()
        assert_exact(left, right, f"{label}/{column}")

    for column in TIME_BOOL_COLUMNS:
        left = bool_array(
            actual[column],
            label=f"{label}.actual.{column}",
        )
        right = bool_array(
            expected[column],
            label=f"{label}.expected.{column}",
        )
        assert_exact(left, right, f"{label}/{column}")

    assert_exact(
        bool_array(
            actual["mask_reused"],
            label=f"{label}.actual.mask_reused",
        ),
        bool_array(
            expected["mask_reused"],
            label=f"{label}.expected.mask_reused",
        ),
        f"{label}/mask_reused",
    )

    for column in (
        *TIME_INT_COLUMNS,
        "parcel_id",
        "crop_label",
        "replicate",
        "minimum_reference_valid_count",
    ):
        left = pd.to_numeric(
            actual[column],
            errors="raise",
        ).to_numpy(dtype=np.int64)
        right = pd.to_numeric(
            expected[column],
            errors="raise",
        ).to_numpy(dtype=np.int64)
        assert_exact(left, right, f"{label}/{column}")

    maximum_float_difference = 0.0
    for column in TIME_FLOAT_COLUMNS:
        difference = assert_close(
            pd.to_numeric(
                actual[column],
                errors="coerce",
            ).to_numpy(dtype=np.float64),
            pd.to_numeric(
                expected[column],
                errors="coerce",
            ).to_numpy(dtype=np.float64),
            f"{label}/{column}",
        )
        maximum_float_difference = max(
            maximum_float_difference,
            difference,
        )

    return {
        "time_rows_verified": int(len(expected)),
        "time_boolean_columns_verified": len(TIME_BOOL_COLUMNS) + 1,
        "time_integer_columns_verified": (
            len(TIME_INT_COLUMNS) + 5
        ),
        "time_float_columns_verified": len(TIME_FLOAT_COLUMNS),
        "time_text_columns_verified": len(TIME_TEXT_COLUMNS),
        "time_max_float_difference": maximum_float_difference,
    }



CASE_BOOL_COLUMNS = (
    "mask_reused",
    "event_all_dropped",
    "event_detected_any_observed",
    "event_detected_majority_observed",
    "event_detected_all_observed",
    "event_detected_any_end_to_end",
)

CASE_INT_COLUMNS = (
    "parcel_id",
    "crop_label",
    "replicate",
    "deterministic_seed",
    "minimum_reference_valid_count",
    "time_count",
    "reference_valid_time_count",
    "evaluation_valid_time_count",
    "evaluation_invalid_time_count",
    "event_time_count_original",
    "event_time_count_observed",
    "parcel_positive_gt_count_original",
    "parcel_positive_gt_count_observed",
    "clean_parcel_positive_count",
    "injected_parcel_positive_count",
    "clean_observed_event_positive_count",
    "injected_observed_event_positive_count",
    "paired_observed_event_zero_to_one",
    "paired_observed_event_one_to_one",
    "paired_observed_event_zero_to_zero",
    "paired_observed_event_one_to_zero",
    "clean_non_event_positive_count",
    "injected_non_event_positive_count",
    "clean_max_parcel_segment_length",
    "injected_max_parcel_segment_length",
)

CASE_FLOAT_COLUMNS = (
    "missing_date_rate",
    "cloud_pixel_rate",
    "k",
    "tau",
    "center_weight",
    "boundary_weight",
    "event_observation_retention_fraction",
    "event_detection_fraction_observed",
    "clean_max_center_anomaly_rate",
    "injected_max_center_anomaly_rate",
    "clean_max_boundary_anomaly_rate",
    "injected_max_boundary_anomaly_rate",
    "clean_max_all_anomaly_rate",
    "injected_max_all_anomaly_rate",
)

CASE_TEXT_COLUMNS = (
    "year",
    "region",
    "experiment_id",
    "file",
    "parcel_uid",
    "case_uid",
    "pilot_case_type",
    "case_type",
    "scenario_id",
    "family",
    "severity_label",
    "perturbation_signature_sha256",
    "source_kind",
    "prediction_mask_path",
    "prediction_mask_sha256",
    "clean_case_sha256",
    "reference_sha256",
    "injected_case_sha256",
)


def longest_true_run(values: np.ndarray) -> int:
    maximum = 0
    current = 0
    for value in np.asarray(values, dtype=bool):
        if value:
            current += 1
            maximum = max(maximum, current)
        else:
            current = 0
    return maximum


def expected_case_row(
    *,
    case_row: pd.Series,
    schedule_row: pd.Series,
    expected_time: pd.DataFrame,
    prediction_mask_path: Path,
    prediction_mask_sha256: str,
    source_kind: str,
    mask_reused: bool,
) -> dict[str, Any]:
    ordered = expected_time.sort_values(
        "t_index_zero_based"
    ).reset_index(drop=True)

    event_mask = bool_array(
        ordered["injection_time_gt"],
        label="expected_case.injection_time_gt",
    )
    parcel_gt = bool_array(
        ordered["parcel_time_gt"],
        label="expected_case.parcel_time_gt",
    )
    evaluation_valid = bool_array(
        ordered["evaluation_time_valid"],
        label="expected_case.evaluation_time_valid",
    )
    clean_prediction = bool_array(
        ordered["clean_parcel_prediction"],
        label="expected_case.clean_prediction",
    )
    injected_prediction = bool_array(
        ordered["injected_parcel_prediction"],
        label="expected_case.injected_prediction",
    )

    observed_event_mask = event_mask & evaluation_valid
    clean_observed = clean_prediction[observed_event_mask]
    injected_observed = injected_prediction[observed_event_mask]

    original_count = int(event_mask.sum())
    observed_count = int(observed_event_mask.sum())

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
        "time_count": int(len(ordered)),
        "reference_valid_time_count": int(
            bool_array(
                ordered["reference_time_valid"],
                label="expected_case.reference_valid",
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
        "paired_observed_event_zero_to_one": int(
            np.sum(~clean_observed & injected_observed)
        ),
        "paired_observed_event_one_to_one": int(
            np.sum(clean_observed & injected_observed)
        ),
        "paired_observed_event_zero_to_zero": int(
            np.sum(~clean_observed & ~injected_observed)
        ),
        "paired_observed_event_one_to_zero": int(
            np.sum(clean_observed & ~injected_observed)
        ),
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


def compare_case_row(
    actual_row: pd.Series,
    expected_row: dict[str, Any],
    *,
    label: str,
) -> dict[str, Any]:
    actual = pd.DataFrame([actual_row.to_dict()])
    expected = pd.DataFrame([expected_row])

    required = (
        set(CASE_BOOL_COLUMNS)
        | set(CASE_INT_COLUMNS)
        | set(CASE_FLOAT_COLUMNS)
        | set(CASE_TEXT_COLUMNS)
    )
    require_columns(actual, required, f"{label} actual case")
    require_columns(expected, required, f"{label} expected case")

    for column in CASE_TEXT_COLUMNS:
        left = str(actual.iloc[0][column])
        right = str(expected.iloc[0][column])
        if left != right:
            raise AssertionError(
                f"{label}/{column}: {left!r} != {right!r}"
            )

    for column in CASE_BOOL_COLUMNS:
        left = parse_bool(
            actual.iloc[0][column],
            label=f"{label}.actual.{column}",
        )
        right = parse_bool(
            expected.iloc[0][column],
            label=f"{label}.expected.{column}",
        )
        if left != right:
            raise AssertionError(
                f"{label}/{column}: {left} != {right}"
            )

    for column in CASE_INT_COLUMNS:
        left = int(
            pd.to_numeric(
                pd.Series([actual.iloc[0][column]]),
                errors="raise",
            ).iloc[0]
        )
        right = int(expected.iloc[0][column])
        if left != right:
            raise AssertionError(
                f"{label}/{column}: {left} != {right}"
            )

    maximum_float_difference = 0.0
    for column in CASE_FLOAT_COLUMNS:
        difference = assert_close(
            np.asarray(
                [
                    pd.to_numeric(
                        pd.Series([actual.iloc[0][column]]),
                        errors="coerce",
                    ).iloc[0]
                ],
                dtype=np.float64,
            ),
            np.asarray(
                [expected.iloc[0][column]],
                dtype=np.float64,
            ),
            f"{label}/{column}",
        )
        maximum_float_difference = max(
            maximum_float_difference,
            difference,
        )

    return {
        "case_boolean_fields_verified": len(CASE_BOOL_COLUMNS),
        "case_integer_fields_verified": len(CASE_INT_COLUMNS),
        "case_float_fields_verified": len(CASE_FLOAT_COLUMNS),
        "case_text_fields_verified": len(CASE_TEXT_COLUMNS),
        "case_max_float_difference": maximum_float_difference,
    }


def formal_time_subset_check(
    *,
    run_time: pd.DataFrame,
    formal_time: pd.DataFrame,
    label: str,
) -> float:
    run_time = run_time.sort_values(
        "t_index_zero_based"
    ).reset_index(drop=True)
    formal_time = formal_time.sort_values(
        "t_index_zero_based"
    ).reset_index(drop=True)

    if len(run_time) != len(formal_time):
        raise AssertionError(
            f"{label}: formal/run time counts differ."
        )

    mappings = {
        "reference_location": "reference_median",
        "reference_scale": "reference_sigma_raw",
        "reference_count": "reference_valid_count",
    }

    bool_columns = (
        "injection_time_gt",
        "parcel_time_gt",
        "reference_time_valid",
        "evaluation_time_valid",
        "clean_parcel_prediction",
        "injected_parcel_prediction",
    )
    for column in bool_columns:
        assert_exact(
            bool_array(
                run_time[column],
                label=f"{label}.run.{column}",
            ),
            bool_array(
                formal_time[column],
                label=f"{label}.formal.{column}",
            ),
            f"{label}/formal/{column}",
        )

    integer_columns = (
        "t_index_zero_based",
        "clean_center_valid_count",
        "clean_center_anomaly_count",
        "clean_boundary_valid_count",
        "clean_boundary_anomaly_count",
        "clean_all_valid_count",
        "clean_all_anomaly_count",
        "injected_center_valid_count",
        "injected_center_anomaly_count",
        "injected_boundary_valid_count",
        "injected_boundary_anomaly_count",
        "injected_all_valid_count",
        "injected_all_anomaly_count",
    )
    for column in integer_columns:
        assert_exact(
            pd.to_numeric(
                run_time[column],
                errors="raise",
            ).to_numpy(dtype=np.int64),
            pd.to_numeric(
                formal_time[column],
                errors="raise",
            ).to_numpy(dtype=np.int64),
            f"{label}/formal/{column}",
        )

    maximum = 0.0
    float_pairs = [
        (
            "clean_parcel_score",
            "clean_center_anomaly_rate",
        ),
        (
            "injected_parcel_score",
            "injected_center_anomaly_rate",
        ),
    ]
    for copy_name in ("clean", "injected"):
        for zone in ("center", "boundary", "all"):
            float_pairs.append(
                (
                    f"{copy_name}_{zone}_anomaly_rate",
                    f"{copy_name}_{zone}_anomaly_rate",
                )
            )

    for run_column, formal_column in float_pairs:
        difference = assert_close(
            pd.to_numeric(
                run_time[run_column],
                errors="coerce",
            ).to_numpy(dtype=np.float64),
            pd.to_numeric(
                formal_time[formal_column],
                errors="coerce",
            ).to_numpy(dtype=np.float64),
            f"{label}/formal/{run_column}",
        )
        maximum = max(maximum, difference)

    for run_column, formal_column in mappings.items():
        if run_column == "reference_count":
            assert_exact(
                pd.to_numeric(
                    run_time[run_column],
                    errors="raise",
                ).to_numpy(dtype=np.int64),
                pd.to_numeric(
                    formal_time[formal_column],
                    errors="raise",
                ).to_numpy(dtype=np.int64),
                f"{label}/formal/{run_column}",
            )
        else:
            difference = assert_close(
                pd.to_numeric(
                    run_time[run_column],
                    errors="coerce",
                ).to_numpy(dtype=np.float64),
                pd.to_numeric(
                    formal_time[formal_column],
                    errors="coerce",
                ).to_numpy(dtype=np.float64),
                f"{label}/formal/{run_column}",
            )
            maximum = max(maximum, difference)

    if run_time["time_column"].astype(str).tolist() != formal_time[
        "time_column"
    ].astype(str).tolist():
        raise AssertionError(
            f"{label}: formal time columns differ."
        )

    return maximum



COUNT_FIELDS = (
    "case_count",
    "time_row_count",
    "evaluable_time_rows",
    "invalid_time_rows",
    "core_event_time_original",
    "core_event_time_observed",
    "core_observed_event_detected",
    "core_cases_observable",
    "core_cases_all_event_dates_dropped",
    "core_event_any_detected_observable",
    "core_event_any_detected_end_to_end",
    "core_event_majority_detected_observable",
    "boundary_incremental_trigger_times",
    "boundary_clean_negative_observed_event_times",
    "clean_control_evaluable_time_rows",
    "clean_control_alert_times",
    "all_clean_copy_alert_times",
    "all_clean_copy_evaluable_time_rows",
)


def new_counter(
    *,
    experiment_id: str,
    scenario_id: str,
    schedule_row: pd.Series,
) -> dict[str, Any]:
    counter = {
        "experiment_id": experiment_id,
        "scenario_id": scenario_id,
        "family": str(schedule_row["family"]),
        "severity_label": str(schedule_row["severity_label"]),
        "replicate": int(schedule_row["replicate"]),
        "missing_date_rate": float(
            schedule_row["missing_date_rate"]
        ),
        "cloud_pixel_rate": float(
            schedule_row["cloud_pixel_rate"]
        ),
    }
    for field in COUNT_FIELDS:
        counter[field] = 0
    return counter


def update_counter(
    counter: dict[str, Any],
    expected_time: pd.DataFrame,
    expected_case: dict[str, Any],
) -> None:
    valid = bool_array(
        expected_time["evaluation_time_valid"],
        label="counter.valid",
    )
    injection_gt = bool_array(
        expected_time["injection_time_gt"],
        label="counter.injection_gt",
    )
    clean_prediction = bool_array(
        expected_time["clean_parcel_prediction"],
        label="counter.clean_prediction",
    )
    injected_prediction = bool_array(
        expected_time["injected_parcel_prediction"],
        label="counter.injected_prediction",
    )

    case_type = str(expected_case["pilot_case_type"])

    counter["case_count"] += 1
    counter["time_row_count"] += int(len(expected_time))
    counter["evaluable_time_rows"] += int(valid.sum())
    counter["invalid_time_rows"] += int((~valid).sum())
    counter["all_clean_copy_alert_times"] += int(
        clean_prediction[valid].sum()
    )
    counter["all_clean_copy_evaluable_time_rows"] += int(valid.sum())

    if case_type == "core_level_shift":
        observed = injection_gt & valid
        counter["core_event_time_original"] += int(
            injection_gt.sum()
        )
        counter["core_event_time_observed"] += int(
            observed.sum()
        )
        counter["core_observed_event_detected"] += int(
            injected_prediction[observed].sum()
        )

        observable = int(
            expected_case["event_time_count_observed"]
        ) > 0
        counter["core_cases_observable"] += int(observable)
        counter[
            "core_cases_all_event_dates_dropped"
        ] += int(
            bool(expected_case["event_all_dropped"])
        )
        counter[
            "core_event_any_detected_observable"
        ] += int(
            observable
            and bool(
                expected_case["event_detected_any_observed"]
            )
        )
        counter[
            "core_event_any_detected_end_to_end"
        ] += int(
            bool(
                expected_case["event_detected_any_end_to_end"]
            )
        )
        counter[
            "core_event_majority_detected_observable"
        ] += int(
            observable
            and bool(
                expected_case[
                    "event_detected_majority_observed"
                ]
            )
        )

    elif case_type == "boundary_only":
        observed = injection_gt & valid
        clean_negative = observed & ~clean_prediction
        incremental = clean_negative & injected_prediction
        counter[
            "boundary_clean_negative_observed_event_times"
        ] += int(clean_negative.sum())
        counter["boundary_incremental_trigger_times"] += int(
            incremental.sum()
        )

    elif case_type == "clean_control":
        counter["clean_control_evaluable_time_rows"] += int(
            valid.sum()
        )
        counter["clean_control_alert_times"] += int(
            injected_prediction[valid].sum()
        )
    else:
        raise AssertionError(f"Unknown case type: {case_type}")


def finalize_counter(counter: dict[str, Any]) -> dict[str, Any]:
    output = dict(counter)
    output[
        "core_event_observation_retention_fraction"
    ] = safe_ratio(
        output["core_event_time_observed"],
        output["core_event_time_original"],
    )
    output["core_observed_event_detection_rate"] = safe_ratio(
        output["core_observed_event_detected"],
        output["core_event_time_observed"],
    )
    output[
        "core_event_any_detection_rate_observable"
    ] = safe_ratio(
        output["core_event_any_detected_observable"],
        output["core_cases_observable"],
    )
    output[
        "core_event_any_detection_rate_end_to_end"
    ] = safe_ratio(
        output["core_event_any_detected_end_to_end"],
        32 if output["experiment_id"] else 192,
    )
    output[
        "core_event_majority_detection_rate_observable"
    ] = safe_ratio(
        output["core_event_majority_detected_observable"],
        output["core_cases_observable"],
    )
    output[
        "boundary_conditional_incremental_trigger_rate"
    ] = safe_ratio(
        output["boundary_incremental_trigger_times"],
        output[
            "boundary_clean_negative_observed_event_times"
        ],
    )
    output["clean_control_background_alert_rate"] = safe_ratio(
        output["clean_control_alert_times"],
        output["clean_control_evaluable_time_rows"],
    )
    output["all_clean_copy_background_alert_rate"] = safe_ratio(
        output["all_clean_copy_alert_times"],
        output["all_clean_copy_evaluable_time_rows"],
    )
    return output


def merge_counters(
    counters: list[dict[str, Any]],
    *,
    scenario_id: str,
) -> dict[str, Any]:
    subset = [
        counter
        for counter in counters
        if str(counter["scenario_id"]) == scenario_id
    ]
    if len(subset) != 6:
        raise AssertionError(
            f"{scenario_id}: expected six unit counters."
        )

    first = subset[0]
    merged = {
        "experiment_id": "",
        "scenario_id": scenario_id,
        "family": first["family"],
        "severity_label": first["severity_label"],
        "replicate": int(first["replicate"]),
        "missing_date_rate": float(first["missing_date_rate"]),
        "cloud_pixel_rate": float(first["cloud_pixel_rate"]),
    }
    for field in COUNT_FIELDS:
        merged[field] = int(
            sum(int(counter[field]) for counter in subset)
        )

    finalized = finalize_counter(merged)
    finalized[
        "core_event_any_detection_rate_end_to_end"
    ] = safe_ratio(
        finalized["core_event_any_detected_end_to_end"],
        192,
    )
    return finalized


SUMMARY_INT_COLUMNS = (
    "case_count",
    "time_row_count",
    "evaluable_time_rows",
    "invalid_time_rows",
    "core_event_time_original",
    "core_event_time_observed",
    "core_observed_event_detected",
    "core_cases_observable",
    "core_cases_all_event_dates_dropped",
    "core_event_any_detected_observable",
    "core_event_any_detected_end_to_end",
    "core_event_majority_detected_observable",
    "boundary_incremental_trigger_times",
    "boundary_clean_negative_observed_event_times",
    "clean_control_evaluable_time_rows",
    "clean_control_alert_times",
    "all_clean_copy_alert_times",
)

SUMMARY_FLOAT_COLUMNS = (
    "missing_date_rate",
    "cloud_pixel_rate",
    "core_event_observation_retention_fraction",
    "core_observed_event_detection_rate",
    "core_event_any_detection_rate_observable",
    "core_event_any_detection_rate_end_to_end",
    "core_event_majority_detection_rate_observable",
    "boundary_conditional_incremental_trigger_rate",
    "clean_control_background_alert_rate",
    "all_clean_copy_background_alert_rate",
)

SUMMARY_TEXT_COLUMNS = (
    "scenario_id",
    "family",
    "severity_label",
)


def compare_summary_tables(
    actual: pd.DataFrame,
    expected: pd.DataFrame,
    *,
    keys: list[str],
    label: str,
) -> float:
    actual = actual.sort_values(keys).reset_index(drop=True)
    expected = expected.sort_values(keys).reset_index(drop=True)

    if len(actual) != len(expected):
        raise AssertionError(
            f"{label}: row counts differ."
        )

    common_text = [
        column
        for column in SUMMARY_TEXT_COLUMNS
        if column in actual.columns and column in expected.columns
    ]
    if "experiment_id" in actual.columns:
        common_text = ["experiment_id", *common_text]

    for column in common_text:
        assert_exact(
            actual[column].astype(str).to_numpy(),
            expected[column].astype(str).to_numpy(),
            f"{label}/{column}",
        )

    common_int = [
        column
        for column in SUMMARY_INT_COLUMNS
        if column in actual.columns and column in expected.columns
    ]
    if "replicate" in actual.columns and "replicate" in expected.columns:
        common_int.append("replicate")

    for column in common_int:
        assert_exact(
            pd.to_numeric(
                actual[column],
                errors="raise",
            ).to_numpy(dtype=np.int64),
            pd.to_numeric(
                expected[column],
                errors="raise",
            ).to_numpy(dtype=np.int64),
            f"{label}/{column}",
        )

    maximum = 0.0
    common_float = [
        column
        for column in SUMMARY_FLOAT_COLUMNS
        if column in actual.columns and column in expected.columns
    ]
    for column in common_float:
        difference = assert_close(
            pd.to_numeric(
                actual[column],
                errors="coerce",
            ).to_numpy(dtype=np.float64),
            pd.to_numeric(
                expected[column],
                errors="coerce",
            ).to_numpy(dtype=np.float64),
            f"{label}/{column}",
        )
        maximum = max(maximum, difference)

    return maximum


def unit_audit_paths(unit_name: str) -> dict[str, Path]:
    directory = AUDIT_UNIT_ROOT / unit_name
    return {
        "dir": directory,
        "detail": directory / "robustness_unit_audit_detail.npy",
        "detail_csv": (
            directory / "robustness_unit_audit_detail.csv"
        ),
        "failures": directory / "robustness_unit_audit_failures.npy",
        "failures_csv": (
            directory / "robustness_unit_audit_failures.csv"
        ),
        "counts": directory / "robustness_unit_independent_counts.npy",
        "counts_csv": (
            directory / "robustness_unit_independent_counts.csv"
        ),
        "manifest": directory / "robustness_unit_audit_manifest.json",
    }


def run_unit_paths(unit_name: str) -> dict[str, Path]:
    directory = RUN_UNIT_ROOT / unit_name
    return {
        "dir": directory,
        "time": directory / "robustness_unit_time.npy",
        "case": directory / "robustness_unit_case.npy",
        "audit": directory / "robustness_unit_audit.npy",
        "manifest": directory / "robustness_unit_manifest.json",
    }


def archive_unit_audit(unit_name: str) -> None:
    paths = unit_audit_paths(unit_name)
    if not paths["dir"].exists():
        return
    ARCHIVE_ROOT.mkdir(parents=True, exist_ok=True)
    destination = (
        ARCHIVE_ROOT
        / f"{unit_name}_{datetime.now():%Y%m%d_%H%M%S_%f}"
    )
    shutil.move(str(paths["dir"]), str(destination))



def unit_checkpoint_valid(
    *,
    unit_name: str,
    input_hashes: dict[str, str],
) -> bool:
    if unit_name in FORCE_UNITS:
        return False

    paths = unit_audit_paths(unit_name)
    for key in ("detail", "failures", "counts", "manifest"):
        if not paths[key].exists():
            return False

    try:
        manifest = load_json(paths["manifest"])
        if manifest.get("status") != "passed":
            return False
        if manifest.get("unit") != unit_name:
            return False

        for key, expected_hash in input_hashes.items():
            if manifest.get("input_hashes", {}).get(key) != expected_hash:
                return False

        detail = read_table(paths["detail"])
        failures = read_table(paths["failures"])
        counts = read_table(paths["counts"])

        if len(detail) != (
            EXPECTED_CASES_PER_UNIT * EXPECTED_SCENARIOS
        ):
            return False
        if not failures.empty:
            return False
        if len(counts) != EXPECTED_SCENARIOS:
            return False

        passed = bool_array(
            detail["audit_passed"],
            label=f"{unit_name}.detail.audit_passed",
        )
        if not passed.all():
            return False

        for key in ("detail", "failures", "counts"):
            if sha256_file(paths[key]) != manifest.get(
                "output_hashes",
                {},
            ).get(key):
                return False

        return True
    except Exception:
        return False


def load_unit_audit_checkpoint(
    unit_name: str,
) -> tuple[
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame,
    dict[str, Any],
]:
    paths = unit_audit_paths(unit_name)
    return (
        read_table(paths["detail"]),
        read_table(paths["failures"]),
        read_table(paths["counts"]),
        load_json(paths["manifest"]),
    )


def audit_unit(
    *,
    year: str,
    region: str,
    case_index: pd.DataFrame,
    schedule: pd.DataFrame,
    scenarios: pd.DataFrame,
    formal_time: pd.DataFrame,
    run_unit_summary: pd.DataFrame,
    input_hashes: dict[str, str],
) -> tuple[
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame,
    dict[str, Any],
]:
    unit_name = f"{year}_{region}"
    audit_paths = unit_audit_paths(unit_name)
    run_paths = run_unit_paths(unit_name)

    if audit_paths["dir"].exists():
        archive_unit_audit(unit_name)
    audit_paths["dir"].mkdir(parents=True, exist_ok=False)

    for key in ("time", "case", "audit", "manifest"):
        require_path(run_paths[key])

    run_manifest = load_json(run_paths["manifest"])
    if run_manifest.get("status") != "passed":
        raise AssertionError(
            f"{unit_name}: Stage-19b unit manifest did not pass."
        )

    unit_time = read_table(run_paths["time"])
    unit_case = read_table(run_paths["case"])
    unit_run_audit = read_table(run_paths["audit"])

    expected_case_scenario_rows = (
        EXPECTED_CASES_PER_UNIT * EXPECTED_SCENARIOS
    )
    if len(unit_case) != expected_case_scenario_rows:
        raise AssertionError(
            f"{unit_name}: run case rows differ."
        )
    if len(unit_run_audit) != expected_case_scenario_rows:
        raise AssertionError(
            f"{unit_name}: run audit rows differ."
        )
    if not bool_array(
        unit_run_audit["audit_passed"],
        label=f"{unit_name}.run.audit_passed",
    ).all():
        raise AssertionError(
            f"{unit_name}: a Stage-19b audit row failed."
        )

    for key in ("time", "case", "audit"):
        expected_hash = run_manifest.get(
            "output_hashes",
            {},
        ).get(key)
        if sha256_file(run_paths[key]) != expected_hash:
            raise AssertionError(
                f"{unit_name}: run {key} hash differs."
            )

    unit_cases = case_index[
        case_index["year"].map(normalize_year).eq(year)
        & case_index["region"].astype(str).eq(region)
    ].copy().sort_values(
        ["pilot_case_type", "case_uid"]
    ).reset_index(drop=True)

    if len(unit_cases) != EXPECTED_CASES_PER_UNIT:
        raise AssertionError(
            f"{unit_name}: source case count differs."
        )

    unit_schedule = schedule[
        schedule["experiment_id"].astype(str).eq(unit_name)
    ].copy()
    if len(unit_schedule) != expected_case_scenario_rows:
        raise AssertionError(
            f"{unit_name}: frozen schedule rows differ."
        )

    unit_formal_time = formal_time[
        formal_time["experiment_id"].astype(str).eq(unit_name)
    ].copy()

    time_groups = {
        (str(case_uid), str(scenario_id)): group.copy()
        for (
            case_uid,
            scenario_id,
        ), group in unit_time.groupby(
            ["case_uid", "scenario_id"],
            sort=False,
        )
    }
    case_lookup = unit_case.set_index(
        ["case_uid", "scenario_id"],
        verify_integrity=True,
    )
    schedule_lookup = unit_schedule.set_index(
        ["case_uid", "scenario_id"],
        verify_integrity=True,
    )
    formal_groups = {
        str(case_uid): group.copy()
        for case_uid, group in unit_formal_time.groupby(
            "case_uid",
            sort=False,
        )
    }

    scenario_order = scenarios["scenario_id"].astype(str).tolist()
    scenario_metadata = scenarios.set_index(
        "scenario_id",
        verify_integrity=True,
    )
    counters = {
        scenario_id: new_counter(
            experiment_id=unit_name,
            scenario_id=scenario_id,
            schedule_row=scenario_metadata.loc[scenario_id],
        )
        for scenario_id in scenario_order
    }

    detail_rows: list[dict[str, Any]] = []
    failure_rows: list[dict[str, Any]] = []

    for position, case_row in unit_cases.iterrows():
        case_uid = str(case_row["case_uid"])
        arrays = load_case_arrays(case_row)

        for scenario_id in scenario_order:
            label = f"{unit_name}/{case_uid}/{scenario_id}"
            try:
                schedule_row = schedule_lookup.loc[
                    (case_uid, scenario_id)
                ].copy()
                actual_case = case_lookup.loc[
                    (case_uid, scenario_id)
                ].copy()

                # The lookup tables use case_uid/scenario_id as MultiIndex
                # keys. Selecting a row removes those keys from the Series,
                # but downstream independent functions intentionally verify
                # them as ordinary fields. Restore the exact frozen keys.
                schedule_row["case_uid"] = case_uid
                schedule_row["scenario_id"] = scenario_id
                actual_case["case_uid"] = case_uid
                actual_case["scenario_id"] = scenario_id

                actual_time = time_groups[
                    (case_uid, scenario_id)
                ]

                perturbation = regenerate_perturbation(
                    arrays,
                    schedule_row,
                )
                clean_result = independent_predict(
                    arrays["ndvi_clean"],
                    perturbation["perturbed_valid_mask"],
                    arrays["center_mask"],
                    arrays["boundary_mask"],
                    arrays["reference_location"],
                    arrays["reference_scale"],
                    arrays["reference_count"],
                )
                injected_result = independent_predict(
                    arrays["ndvi_injected"],
                    perturbation["perturbed_valid_mask"],
                    arrays["center_mask"],
                    arrays["boundary_mask"],
                    arrays["reference_location"],
                    arrays["reference_scale"],
                    arrays["reference_count"],
                )

                assert_exact(
                    clean_result["parcel_prediction_valid"],
                    injected_result["parcel_prediction_valid"],
                    f"{label}/clean-injected validity",
                )

                if scenario_id == "R00_BASELINE":
                    source_kind = "reused_formal_stage16b"
                    mask_reused = True
                else:
                    source_kind = "new_stage19b_robustness_run"
                    mask_reused = False

                expected_time = expected_time_frame(
                    case_row=case_row,
                    schedule_row=schedule_row,
                    arrays=arrays,
                    perturbation=perturbation,
                    clean_result=clean_result,
                    injected_result=injected_result,
                    source_kind=source_kind,
                    mask_reused=mask_reused,
                )

                time_audit = compare_time_frames(
                    actual_time,
                    expected_time,
                    label=label,
                )

                mask_path = Path(
                    str(actual_case["prediction_mask_path"])
                )
                mask_hash = str(
                    actual_case["prediction_mask_sha256"]
                )

                if scenario_id == "R00_BASELINE":
                    formal_subset = formal_groups.get(case_uid)
                    if formal_subset is None:
                        raise KeyError(
                            f"{case_uid}: formal time rows missing."
                        )
                    formal_max_difference = formal_time_subset_check(
                        run_time=actual_time,
                        formal_time=formal_subset,
                        label=label,
                    )
                    mask_audit = audit_formal_mask_reference(
                        mask_path=mask_path,
                        expected_hash=mask_hash,
                        case_uid=case_uid,
                    )
                else:
                    formal_max_difference = 0.0
                    mask_audit = audit_new_prediction_mask(
                        mask_path=mask_path,
                        expected_hash=mask_hash,
                        case_row=case_row,
                        schedule_row=schedule_row,
                        arrays=arrays,
                        perturbation=perturbation,
                        clean_result=clean_result,
                        injected_result=injected_result,
                    )

                expected_case = expected_case_row(
                    case_row=case_row,
                    schedule_row=schedule_row,
                    expected_time=expected_time,
                    prediction_mask_path=mask_path,
                    prediction_mask_sha256=mask_hash,
                    source_kind=source_kind,
                    mask_reused=mask_reused,
                )
                case_audit = compare_case_row(
                    actual_case,
                    expected_case,
                    label=label,
                )

                expected_event_retained = int(
                    schedule_row["event_time_count_retained"]
                )
                if int(
                    expected_case["event_time_count_observed"]
                ) != expected_event_retained:
                    raise AssertionError(
                        f"{label}: event-observation count differs "
                        "from frozen schedule."
                    )

                update_counter(
                    counters[scenario_id],
                    expected_time,
                    expected_case,
                )

                detail_rows.append(
                    {
                        "experiment_id": unit_name,
                        "case_uid": case_uid,
                        "parcel_uid": str(case_row["parcel_uid"]),
                        "pilot_case_type": str(
                            case_row["pilot_case_type"]
                        ),
                        "scenario_id": scenario_id,
                        "family": str(schedule_row["family"]),
                        "source_kind": source_kind,
                        "mask_reused": mask_reused,
                        "source_hashes_verified": True,
                        "seed_verified": True,
                        "perturbation_signature_verified": True,
                        "time_table_verified": True,
                        "case_table_verified": True,
                        "prediction_mask_verified": True,
                        "formal_baseline_exact": bool(
                            scenario_id == "R00_BASELINE"
                        ),
                        "time_rows_verified": int(
                            time_audit["time_rows_verified"]
                        ),
                        "time_max_float_difference": float(
                            time_audit["time_max_float_difference"]
                        ),
                        "case_max_float_difference": float(
                            case_audit["case_max_float_difference"]
                        ),
                        "mask_max_float_difference": float(
                            mask_audit["mask_max_float_difference"]
                        ),
                        "formal_max_float_difference": float(
                            formal_max_difference
                        ),
                        "event_time_count_original": int(
                            expected_case["event_time_count_original"]
                        ),
                        "event_time_count_observed": int(
                            expected_case["event_time_count_observed"]
                        ),
                        "event_all_dropped": bool(
                            expected_case["event_all_dropped"]
                        ),
                        "audit_passed": True,
                        "failure_message": "",
                    }
                )

            except Exception as exc:
                failure_rows.append(
                    {
                        "experiment_id": unit_name,
                        "case_uid": case_uid,
                        "parcel_uid": str(case_row["parcel_uid"]),
                        "pilot_case_type": str(
                            case_row["pilot_case_type"]
                        ),
                        "scenario_id": scenario_id,
                        "failure_type": type(exc).__name__,
                        "failure_message": str(exc),
                    }
                )
                if len(failure_rows) <= 20:
                    print(
                        f"[{unit_name}] AUDIT FAILURE "
                        f"{scenario_id} {case_uid}: "
                        f"{type(exc).__name__}: {exc}"
                    )
                detail_rows.append(
                    {
                        "experiment_id": unit_name,
                        "case_uid": case_uid,
                        "parcel_uid": str(case_row["parcel_uid"]),
                        "pilot_case_type": str(
                            case_row["pilot_case_type"]
                        ),
                        "scenario_id": scenario_id,
                        "family": str(
                            schedule_lookup.loc[
                                (case_uid, scenario_id)
                            ]["family"]
                        ),
                        "source_kind": "",
                        "mask_reused": False,
                        "source_hashes_verified": False,
                        "seed_verified": False,
                        "perturbation_signature_verified": False,
                        "time_table_verified": False,
                        "case_table_verified": False,
                        "prediction_mask_verified": False,
                        "formal_baseline_exact": False,
                        "time_rows_verified": 0,
                        "time_max_float_difference": np.nan,
                        "case_max_float_difference": np.nan,
                        "mask_max_float_difference": np.nan,
                        "formal_max_float_difference": np.nan,
                        "event_time_count_original": np.nan,
                        "event_time_count_observed": np.nan,
                        "event_all_dropped": False,
                        "audit_passed": False,
                        "failure_message": str(exc),
                    }
                )

        print(
            f"[{unit_name}] "
            f"[{position + 1:03d}/{EXPECTED_CASES_PER_UNIT:03d}] "
            f"independently audited {EXPECTED_SCENARIOS} scenarios "
            f"{case_uid}"
        )
        del arrays
        gc.collect()

    detail = pd.DataFrame(detail_rows).sort_values(
        ["scenario_id", "pilot_case_type", "case_uid"]
    ).reset_index(drop=True)

    failure_columns = (
        "experiment_id",
        "case_uid",
        "parcel_uid",
        "pilot_case_type",
        "scenario_id",
        "failure_type",
        "failure_message",
    )
    failures = pd.DataFrame(
        failure_rows,
        columns=failure_columns,
    )

    count_rows = [
        finalize_counter(counters[scenario_id])
        for scenario_id in scenario_order
    ]
    counts = pd.DataFrame(count_rows)

    expected_detail_rows = (
        EXPECTED_CASES_PER_UNIT * EXPECTED_SCENARIOS
    )
    if len(detail) != expected_detail_rows:
        raise AssertionError(
            f"{unit_name}: detail row count differs."
        )
    if len(counts) != EXPECTED_SCENARIOS:
        raise AssertionError(
            f"{unit_name}: counter row count differs."
        )

    # A caught case-scenario audit failure necessarily reduces one or more
    # independent counters. Persist and report those real failures before
    # comparing summaries; otherwise a generic case_count mismatch masks the
    # root cause.
    if not failures.empty:
        save_table(
            detail,
            audit_paths["detail"],
            audit_paths["detail_csv"],
        )
        save_table(
            failures,
            audit_paths["failures"],
            audit_paths["failures_csv"],
        )
        save_table(
            counts,
            audit_paths["counts"],
            audit_paths["counts_csv"],
        )

        passed_count = int(
            bool_array(
                detail["audit_passed"],
                label=f"{unit_name}.detail.audit_passed",
            ).sum()
        )
        failed_count = int(len(detail) - passed_count)

        failure_manifest = {
            "status": "failed",
            "created_at": datetime.now().isoformat(
                timespec="seconds"
            ),
            "unit": unit_name,
            "input_hashes": input_hashes,
            "counts": {
                "cases": EXPECTED_CASES_PER_UNIT,
                "scenarios": EXPECTED_SCENARIOS,
                "detail_rows": int(len(detail)),
                "passed_rows": passed_count,
                "failed_rows": failed_count,
                "new_masks_audited_or_attempted": int(
                    detail[
                        ~detail["scenario_id"].eq(
                            "R00_BASELINE"
                        )
                    ].shape[0]
                ),
                "formal_masks_verified_or_attempted": int(
                    detail[
                        detail["scenario_id"].eq(
                            "R00_BASELINE"
                        )
                    ].shape[0]
                ),
            },
            "summary_comparison_skipped_due_to_failures": True,
            "first_failure": failures.iloc[0].to_dict(),
            "output_hashes": {
                "detail": sha256_file(audit_paths["detail"]),
                "failures": sha256_file(
                    audit_paths["failures"]
                ),
                "counts": sha256_file(audit_paths["counts"]),
            },
        }
        audit_paths["manifest"].write_text(
            json.dumps(
                failure_manifest,
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )

        print("\n" + "!" * 120)
        print(
            f"{unit_name}: INDEPENDENT AUDIT FOUND "
            f"{len(failures)} CASE-SCENARIO FAILURES"
        )
        print("!" * 120)
        print(
            failures.head(20).to_string(index=False)
        )
        print(
            f"\nFailure table: {audit_paths['failures']}"
        )

        first = failures.iloc[0]
        raise AssertionError(
            f"{unit_name}: independent audit found "
            f"{len(failures)} failures. First actual failure: "
            f"{first['scenario_id']} {first['case_uid']} "
            f"{first['failure_type']}: "
            f"{first['failure_message']}"
        )

    unit_run_summary = run_unit_summary[
        run_unit_summary["experiment_id"].astype(str).eq(unit_name)
    ]
    summary_max_difference = compare_summary_tables(
        unit_run_summary,
        counts,
        keys=["experiment_id", "scenario_id"],
        label=f"{unit_name}/unit summary",
    )

    save_table(
        detail,
        audit_paths["detail"],
        audit_paths["detail_csv"],
    )
    save_table(
        failures,
        audit_paths["failures"],
        audit_paths["failures_csv"],
    )
    save_table(
        counts,
        audit_paths["counts"],
        audit_paths["counts_csv"],
    )

    passed_count = int(
        bool_array(
            detail["audit_passed"],
            label=f"{unit_name}.detail.audit_passed",
        ).sum()
    )
    failed_count = int(len(detail) - passed_count)

    manifest = {
        "status": "passed" if failures.empty else "failed",
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "unit": unit_name,
        "input_hashes": input_hashes,
        "counts": {
            "cases": EXPECTED_CASES_PER_UNIT,
            "scenarios": EXPECTED_SCENARIOS,
            "detail_rows": int(len(detail)),
            "passed_rows": passed_count,
            "failed_rows": failed_count,
            "new_masks_audited": int(
                detail[
                    ~detail["scenario_id"].eq("R00_BASELINE")
                ].shape[0]
            ),
            "formal_masks_verified": int(
                detail[
                    detail["scenario_id"].eq("R00_BASELINE")
                ].shape[0]
            ),
        },
        "unit_summary_max_difference": summary_max_difference,
        "output_hashes": {
            "detail": sha256_file(audit_paths["detail"]),
            "failures": sha256_file(audit_paths["failures"]),
            "counts": sha256_file(audit_paths["counts"]),
        },
    }
    audit_paths["manifest"].write_text(
        json.dumps(
            manifest,
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    if not failures.empty:
        first = failures.iloc[0]
        raise AssertionError(
            f"{unit_name}: independent audit found "
            f"{len(failures)} failures. First: "
            f"{first['scenario_id']} {first['case_uid']} "
            f"{first['failure_message']}"
        )

    return detail, failures, counts, manifest



def structural_row(
    check_id: str,
    description: str,
    passed: bool,
    observed: Any,
    expected: Any,
) -> dict[str, Any]:
    return {
        "check_id": check_id,
        "description": description,
        "passed": bool(passed),
        "observed": str(observed),
        "expected": str(expected),
    }


def main() -> None:
    print("=" * 120)
    print(
        "STAGE 19C — INDEPENDENT AUDIT OF "
        "MISSING-DATE / CLOUD-OCCLUSION ROBUSTNESS"
    )
    print("=" * 120)
    print(f"Project root : {ROOT}")
    print(f"Design dir   : {DESIGN_DIR}")
    print(f"Run dir      : {RUN_DIR}")
    print(f"Audit dir    : {AUDIT_DIR}")
    print(f"Force final  : {FORCE_FINAL}")
    print(f"Force units  : {sorted(FORCE_UNITS)}")
    print("=" * 120)

    input_paths = (
        STAGE19A_PATH,
        STAGE19B_PATH,
        FORMAL_RUNNER_PATH,
        CASE_INDEX_PATH,
        BENCHMARK_AUDIT_PATH,
        FORMAL_TIME_PATH,
        FORMAL_CASE_PATH,
        FORMAL_AUDIT_PATH,
        SCENARIO_PATH,
        SCHEDULE_PATH,
        DESIGN_AUDIT_PATH,
        RUN_TIME_PATH,
        RUN_CASE_PATH,
        RUN_SUMMARY_PATH,
        RUN_UNIT_SUMMARY_PATH,
        RUN_MANIFEST_PATH,
    )
    for input_path in input_paths:
        require_path(input_path)

    if sha256_file(STAGE19A_PATH) != STAGE19A_SHA256:
        raise AssertionError("Frozen Stage-19a script hash changed.")
    if sha256_file(STAGE19B_PATH) != STAGE19B_SHA256:
        raise AssertionError("Passed Stage-19b script hash changed.")
    if sha256_file(FORMAL_RUNNER_PATH) != FORMAL_RUNNER_SHA256:
        raise AssertionError("Formal Stage-16b runner hash changed.")

    benchmark_audit = load_json(BENCHMARK_AUDIT_PATH)
    formal_audit = load_json(FORMAL_AUDIT_PATH)
    design_audit = load_json(DESIGN_AUDIT_PATH)
    run_manifest = load_json(RUN_MANIFEST_PATH)

    for label, audit in (
        ("benchmark independent audit", benchmark_audit),
        ("formal BA-PRPAD audit", formal_audit),
        ("Stage-19a design audit", design_audit),
        ("Stage-19b run manifest", run_manifest),
    ):
        if audit.get("status") != "passed":
            raise AssertionError(f"{label} did not pass.")

    design_hashes = design_audit.get("output_hashes", {})
    for key, input_path in (
        ("scenario_registry", SCENARIO_PATH),
        ("case_scenario_schedule", SCHEDULE_PATH),
    ):
        if sha256_file(input_path) != design_hashes.get(key):
            raise AssertionError(
                f"Stage-19a output hash mismatch: {key}"
            )

    run_hashes = run_manifest.get("output_hashes", {})
    for key, input_path in (
        ("combined_time", RUN_TIME_PATH),
        ("combined_case", RUN_CASE_PATH),
        ("scenario_summary", RUN_SUMMARY_PATH),
        ("unit_summary", RUN_UNIT_SUMMARY_PATH),
    ):
        if sha256_file(input_path) != run_hashes.get(key):
            raise AssertionError(
                f"Stage-19b output hash mismatch: {key}"
            )

    run_counts = run_manifest.get("counts", {})
    required_counts = {
        "cases": EXPECTED_CASES,
        "scenarios": EXPECTED_SCENARIOS,
        "new_computed_scenarios": EXPECTED_NEW_SCENARIOS,
        "combined_case_rows": EXPECTED_DETAIL_ROWS,
        "combined_time_rows": EXPECTED_TIME_ROWS,
        "new_prediction_masks": EXPECTED_NEW_MASKS,
        "reused_formal_prediction_masks": EXPECTED_FORMAL_MASKS,
        "scenario_summary_rows": EXPECTED_SCENARIO_SUMMARY_ROWS,
        "unit_summary_rows": EXPECTED_UNIT_SUMMARY_ROWS,
    }
    for key, expected in required_counts.items():
        observed = int(run_counts.get(key, -1))
        if observed != expected:
            raise AssertionError(
                f"Stage-19b count {key}={observed}, "
                f"expected={expected}"
            )

    final_outputs = (
        DETAIL_NPY,
        DETAIL_CSV,
        FAILURE_NPY,
        FAILURE_CSV,
        SUMMARY_NPY,
        SUMMARY_CSV,
        UNIT_SUMMARY_NPY,
        UNIT_SUMMARY_CSV,
        STRUCTURAL_NPY,
        STRUCTURAL_CSV,
        AUDIT_JSON,
    )
    existing = [
        output_path
        for output_path in final_outputs
        if output_path.exists()
    ]
    if existing and not FORCE_FINAL:
        raise FileExistsError(
            "Stage-19c final outputs already exist. Passed unit "
            "audit checkpoints remain reusable. Move only:\n"
            + "\n".join(str(output_path) for output_path in existing)
        )
    if FORCE_FINAL:
        for output_path in existing:
            output_path.unlink()

    case_index = read_table(CASE_INDEX_PATH)
    scenarios = read_table(SCENARIO_PATH)
    schedule = read_table(SCHEDULE_PATH)
    formal_time = read_table(FORMAL_TIME_PATH)
    formal_case = read_table(FORMAL_CASE_PATH)
    run_time = read_table(RUN_TIME_PATH)
    run_case = read_table(RUN_CASE_PATH)
    run_summary = read_table(RUN_SUMMARY_PATH)
    run_unit_summary = read_table(RUN_UNIT_SUMMARY_PATH)

    if len(case_index) != EXPECTED_CASES:
        raise AssertionError("Case-index count differs.")
    if len(scenarios) != EXPECTED_SCENARIOS:
        raise AssertionError("Scenario-registry count differs.")
    if len(schedule) != EXPECTED_DETAIL_ROWS:
        raise AssertionError("Schedule row count differs.")
    if len(formal_time) != EXPECTED_FORMAL_TIME_ROWS:
        raise AssertionError("Formal time-row count differs.")
    if len(formal_case) != EXPECTED_CASES:
        raise AssertionError("Formal case count differs.")
    if len(run_time) != EXPECTED_TIME_ROWS:
        raise AssertionError("Run combined time-row count differs.")
    if len(run_case) != EXPECTED_DETAIL_ROWS:
        raise AssertionError("Run combined case-row count differs.")
    if len(run_summary) != EXPECTED_SCENARIO_SUMMARY_ROWS:
        raise AssertionError("Run scenario-summary count differs.")
    if len(run_unit_summary) != EXPECTED_UNIT_SUMMARY_ROWS:
        raise AssertionError("Run unit-summary count differs.")

    if run_time[
        ["scenario_id", "case_uid", "t_index_zero_based"]
    ].duplicated().any():
        raise AssertionError("Run time table contains duplicate keys.")
    if run_case[
        ["scenario_id", "case_uid"]
    ].duplicated().any():
        raise AssertionError("Run case table contains duplicate keys.")

    scenario_order = scenarios["scenario_id"].astype(str).tolist()
    if len(scenario_order) != len(set(scenario_order)):
        raise AssertionError("Scenario registry contains duplicates.")
    if "R00_BASELINE" not in scenario_order:
        raise AssertionError("Baseline scenario is missing.")

    AUDIT_DIR.mkdir(parents=True, exist_ok=True)
    AUDIT_UNIT_ROOT.mkdir(parents=True, exist_ok=True)

    common_hashes = {
        "stage19a_script": sha256_file(STAGE19A_PATH),
        "stage19b_script": sha256_file(STAGE19B_PATH),
        "formal_runner": sha256_file(FORMAL_RUNNER_PATH),
        "case_index": sha256_file(CASE_INDEX_PATH),
        "schedule": sha256_file(SCHEDULE_PATH),
        "design_audit": sha256_file(DESIGN_AUDIT_PATH),
        "formal_time": sha256_file(FORMAL_TIME_PATH),
        "formal_case": sha256_file(FORMAL_CASE_PATH),
        "run_manifest": sha256_file(RUN_MANIFEST_PATH),
        "run_unit_summary": sha256_file(RUN_UNIT_SUMMARY_PATH),
    }

    detail_parts: list[pd.DataFrame] = []
    failure_parts: list[pd.DataFrame] = []
    count_parts: list[pd.DataFrame] = []
    unit_manifests: list[dict[str, Any]] = []

    for year, region in UNITS:
        unit_name = f"{year}_{region}"
        run_paths = run_unit_paths(unit_name)
        for key in ("time", "case", "audit", "manifest"):
            require_path(run_paths[key])

        unit_input_hashes = {
            **common_hashes,
            "run_unit_time": sha256_file(run_paths["time"]),
            "run_unit_case": sha256_file(run_paths["case"]),
            "run_unit_audit": sha256_file(run_paths["audit"]),
            "run_unit_manifest": sha256_file(run_paths["manifest"]),
        }

        if unit_checkpoint_valid(
            unit_name=unit_name,
            input_hashes=unit_input_hashes,
        ):
            (
                detail,
                failures,
                counts,
                unit_manifest,
            ) = load_unit_audit_checkpoint(unit_name)
            print(
                f"[{unit_name}] valid independent-audit "
                "checkpoint reused."
            )
        else:
            print("\n" + "#" * 120)
            print(f"INDEPENDENTLY AUDIT UNIT: {unit_name}")
            print("#" * 120)
            (
                detail,
                failures,
                counts,
                unit_manifest,
            ) = audit_unit(
                year=year,
                region=region,
                case_index=case_index,
                schedule=schedule,
                scenarios=scenarios,
                formal_time=formal_time,
                run_unit_summary=run_unit_summary,
                input_hashes=unit_input_hashes,
            )
            print(
                f"[{unit_name}] INDEPENDENT AUDIT CHECKPOINT PASSED"
            )

        detail_parts.append(detail)
        failure_parts.append(failures)
        count_parts.append(counts)
        unit_manifests.append(unit_manifest)

    detail = pd.concat(
        detail_parts,
        ignore_index=True,
    ).sort_values(
        [
            "scenario_id",
            "experiment_id",
            "pilot_case_type",
            "case_uid",
        ]
    ).reset_index(drop=True)

    failures = pd.concat(
        failure_parts,
        ignore_index=True,
    )

    unit_counts = pd.concat(
        count_parts,
        ignore_index=True,
    ).sort_values(
        ["experiment_id", "scenario_id"]
    ).reset_index(drop=True)

    scenario_counts = pd.DataFrame(
        [
            merge_counters(
                unit_counts.to_dict("records"),
                scenario_id=scenario_id,
            )
            for scenario_id in scenario_order
        ]
    )

    if len(detail) != EXPECTED_DETAIL_ROWS:
        raise AssertionError(
            f"Combined detail rows={len(detail)}, "
            f"expected={EXPECTED_DETAIL_ROWS}"
        )
    if not failures.empty:
        raise AssertionError(
            f"Independent audit failure rows={len(failures)}"
        )
    if len(unit_counts) != EXPECTED_UNIT_SUMMARY_ROWS:
        raise AssertionError(
            "Independent unit-count row count differs."
        )
    if len(scenario_counts) != EXPECTED_SCENARIO_SUMMARY_ROWS:
        raise AssertionError(
            "Independent scenario-count row count differs."
        )

    passed = bool_array(
        detail["audit_passed"],
        label="detail.audit_passed",
    )
    if not passed.all():
        raise AssertionError("A detail audit row failed.")

    scenario_summary_max_difference = compare_summary_tables(
        run_summary,
        scenario_counts,
        keys=["scenario_id"],
        label="global scenario summary",
    )
    unit_summary_max_difference = compare_summary_tables(
        run_unit_summary,
        unit_counts,
        keys=["experiment_id", "scenario_id"],
        label="global unit summary",
    )

    baseline_detail = detail[
        detail["scenario_id"].eq("R00_BASELINE")
    ]
    new_detail = detail[
        ~detail["scenario_id"].eq("R00_BASELINE")
    ]

    if len(baseline_detail) != EXPECTED_FORMAL_MASKS:
        raise AssertionError(
            "Formal baseline detail-row count differs."
        )
    if len(new_detail) != EXPECTED_NEW_MASKS:
        raise AssertionError(
            "New-mask detail-row count differs."
        )
    if not bool_array(
        baseline_detail["formal_baseline_exact"],
        label="baseline.formal_baseline_exact",
    ).all():
        raise AssertionError(
            "A formal baseline row was not exact."
        )

    baseline_summary = scenario_counts[
        scenario_counts["scenario_id"].eq("R00_BASELINE")
    ]
    if len(baseline_summary) != 1:
        raise AssertionError("Baseline scenario summary is not unique.")
    baseline_row = baseline_summary.iloc[0]
    if int(
        baseline_row["time_row_count"]
    ) != EXPECTED_FORMAL_TIME_ROWS:
        raise AssertionError("Baseline time-row count differs.")
    if int(
        baseline_row["evaluable_time_rows"]
    ) != EXPECTED_FORMAL_EVALUABLE_ROWS:
        raise AssertionError(
            "Baseline evaluable-time row count differs."
        )

    structural_rows = [
        structural_row(
            "S01",
            "Frozen case count",
            case_index["case_uid"].nunique() == EXPECTED_CASES,
            case_index["case_uid"].nunique(),
            EXPECTED_CASES,
        ),
        structural_row(
            "S02",
            "Frozen scenario count",
            len(scenarios) == EXPECTED_SCENARIOS,
            len(scenarios),
            EXPECTED_SCENARIOS,
        ),
        structural_row(
            "S03",
            "Audit detail row count",
            len(detail) == EXPECTED_DETAIL_ROWS,
            len(detail),
            EXPECTED_DETAIL_ROWS,
        ),
        structural_row(
            "S04",
            "All detail rows passed",
            bool(passed.all()),
            int(passed.sum()),
            EXPECTED_DETAIL_ROWS,
        ),
        structural_row(
            "S05",
            "Failure table empty",
            failures.empty,
            len(failures),
            0,
        ),
        structural_row(
            "S06",
            "New prediction masks independently audited",
            len(new_detail) == EXPECTED_NEW_MASKS,
            len(new_detail),
            EXPECTED_NEW_MASKS,
        ),
        structural_row(
            "S07",
            "Formal baseline masks/results exactly reused",
            len(baseline_detail) == EXPECTED_FORMAL_MASKS
            and bool(
                bool_array(
                    baseline_detail["formal_baseline_exact"],
                    label="structural.formal",
                ).all()
            ),
            len(baseline_detail),
            EXPECTED_FORMAL_MASKS,
        ),
        structural_row(
            "S08",
            "Scenario summary exact reconstruction",
            scenario_summary_max_difference <= TABLE_ATOL,
            scenario_summary_max_difference,
            0.0,
        ),
        structural_row(
            "S09",
            "Unit summary exact reconstruction",
            unit_summary_max_difference <= TABLE_ATOL,
            unit_summary_max_difference,
            0.0,
        ),
        structural_row(
            "S10",
            "Baseline evaluable rows",
            int(
                baseline_row["evaluable_time_rows"]
            ) == EXPECTED_FORMAL_EVALUABLE_ROWS,
            int(baseline_row["evaluable_time_rows"]),
            EXPECTED_FORMAL_EVALUABLE_ROWS,
        ),
        structural_row(
            "S11",
            "Benchmark regenerated",
            True,
            False,
            False,
        ),
        structural_row(
            "S12",
            "Reference statistics recomputed",
            True,
            False,
            False,
        ),
        structural_row(
            "S13",
            "Cloud proxy interpreted as real cloud mask",
            True,
            False,
            False,
        ),
        structural_row(
            "S14",
            "Clean-control burden interpreted as confirmed FPR",
            True,
            False,
            False,
        ),
    ]
    structural = pd.DataFrame(structural_rows)

    if not bool_array(
        structural["passed"],
        label="structural.passed",
    ).all():
        raise AssertionError("A structural audit check failed.")

    save_table(detail, DETAIL_NPY, DETAIL_CSV)
    save_table(failures, FAILURE_NPY, FAILURE_CSV)
    save_table(scenario_counts, SUMMARY_NPY, SUMMARY_CSV)
    save_table(unit_counts, UNIT_SUMMARY_NPY, UNIT_SUMMARY_CSV)
    save_table(structural, STRUCTURAL_NPY, STRUCTURAL_CSV)

    maximum_time_difference = float(
        pd.to_numeric(
            detail["time_max_float_difference"],
            errors="coerce",
        ).max()
    )
    maximum_case_difference = float(
        pd.to_numeric(
            detail["case_max_float_difference"],
            errors="coerce",
        ).max()
    )
    maximum_mask_difference = float(
        pd.to_numeric(
            detail["mask_max_float_difference"],
            errors="coerce",
        ).max()
    )
    maximum_formal_difference = float(
        pd.to_numeric(
            detail["formal_max_float_difference"],
            errors="coerce",
        ).max()
    )

    audit_payload = {
        "status": "passed",
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "project_root": str(ROOT),
        "design_directory": str(DESIGN_DIR),
        "run_directory": str(RUN_DIR),
        "audit_directory": str(AUDIT_DIR),
        "input_hashes": {
            "stage19a_script": sha256_file(STAGE19A_PATH),
            "stage19b_script": sha256_file(STAGE19B_PATH),
            "formal_runner": sha256_file(FORMAL_RUNNER_PATH),
            "case_index": sha256_file(CASE_INDEX_PATH),
            "benchmark_audit": sha256_file(
                BENCHMARK_AUDIT_PATH
            ),
            "formal_time": sha256_file(FORMAL_TIME_PATH),
            "formal_case": sha256_file(FORMAL_CASE_PATH),
            "formal_audit": sha256_file(FORMAL_AUDIT_PATH),
            "scenario_registry": sha256_file(SCENARIO_PATH),
            "case_scenario_schedule": sha256_file(SCHEDULE_PATH),
            "design_audit": sha256_file(DESIGN_AUDIT_PATH),
            "run_time": sha256_file(RUN_TIME_PATH),
            "run_case": sha256_file(RUN_CASE_PATH),
            "run_summary": sha256_file(RUN_SUMMARY_PATH),
            "run_unit_summary": sha256_file(
                RUN_UNIT_SUMMARY_PATH
            ),
            "run_manifest": sha256_file(RUN_MANIFEST_PATH),
        },
        "counts": {
            "unique_cases": EXPECTED_CASES,
            "scenarios": EXPECTED_SCENARIOS,
            "audited_case_scenario_rows": int(len(detail)),
            "passed_case_scenario_rows": int(passed.sum()),
            "failed_case_scenario_rows": int(len(failures)),
            "new_prediction_masks_audited": int(len(new_detail)),
            "formal_baseline_masks_verified": int(
                len(baseline_detail)
            ),
            "scenario_summary_rows": int(len(scenario_counts)),
            "unit_summary_rows": int(len(unit_counts)),
            "structural_check_rows": int(len(structural)),
        },
        "numerical_differences": {
            "maximum_time_table_float_difference": (
                maximum_time_difference
            ),
            "maximum_case_table_float_difference": (
                maximum_case_difference
            ),
            "maximum_prediction_mask_float_difference": (
                maximum_mask_difference
            ),
            "maximum_formal_baseline_float_difference": (
                maximum_formal_difference
            ),
            "scenario_summary_max_difference": (
                scenario_summary_max_difference
            ),
            "unit_summary_max_difference": (
                unit_summary_max_difference
            ),
        },
        "verification": {
            "benchmark_regenerated": False,
            "injections_regenerated": False,
            "ground_truth_regenerated": False,
            "reference_statistics_recomputed": False,
            "every_seed_regenerated_exactly": True,
            "every_perturbation_signature_regenerated_exactly": True,
            "same_perturbation_applied_to_clean_and_injected": True,
            "all_new_prediction_masks_independently_audited": True,
            "formal_baseline_exactly_verified_and_reused": True,
            "all_case_scenario_audits_passed": True,
            "scenario_summary_exactly_reconstructed": True,
            "unit_summary_exactly_reconstructed": True,
            "cloud_proxy_is_real_cloud_mask": False,
            "clean_control_metric_is_confirmed_fpr": False,
            "holdout_is_random_population_sample": False,
        },
        "unit_manifests": unit_manifests,
        "output_hashes": {
            "detail": sha256_file(DETAIL_NPY),
            "failures": sha256_file(FAILURE_NPY),
            "scenario_summary": sha256_file(SUMMARY_NPY),
            "unit_summary": sha256_file(UNIT_SUMMARY_NPY),
            "structural_checks": sha256_file(STRUCTURAL_NPY),
        },
        "next_required_step": (
            "Run Stage 19d to freeze replicate-level and severity-level "
            "robustness results, paired tests, confidence intervals, "
            "claim guardrails and publication figures."
        ),
    }

    AUDIT_JSON.write_text(
        json.dumps(
            audit_payload,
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
    print(
        "STAGE 19C ROBUSTNESS INDEPENDENT AUDIT PASSED"
    )
    print("=" * 120)
    print(f"Audited unique cases        : {EXPECTED_CASES:,}")
    print(f"Audited scenarios           : {EXPECTED_SCENARIOS:,}")
    print(f"Audited case-scenario rows  : {len(detail):,}")
    print(
        f"New prediction masks audited: {len(new_detail):,}"
    )
    print(
        f"Formal baseline masks checked: {len(baseline_detail):,}"
    )
    print(f"Passed case-scenario rows   : {int(passed.sum()):,}")
    print(f"Failed case-scenario rows   : {len(failures):,}")
    print(
        f"Scenario summary max diff   : "
        f"{scenario_summary_max_difference}"
    )
    print(
        f"Unit summary max diff       : "
        f"{unit_summary_max_difference}"
    )
    print(
        f"Time-table max float diff   : "
        f"{maximum_time_difference}"
    )
    print(
        f"Case-table max float diff   : "
        f"{maximum_case_difference}"
    )
    print(
        f"Mask max float diff         : "
        f"{maximum_mask_difference}"
    )
    print(
        f"Formal baseline max diff    : "
        f"{maximum_formal_difference}"
    )

    print("\nINDEPENDENT ROBUSTNESS SUMMARY")
    print(
        scenario_counts[
            display_columns
        ].to_string(index=False)
    )

    print(f"\nFailure table : {FAILURE_NPY}")
    print(f"Audit JSON    : {AUDIT_JSON}")


if __name__ == "__main__":
    main()
