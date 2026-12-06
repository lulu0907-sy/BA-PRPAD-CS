# Exact function bodies extracted from the user's historical Stage19b source.
from __future__ import annotations
import hashlib, math
from typing import Any
import numpy as np
import pandas as pd
K=2.0
TAU=.40
CENTER_WEIGHT=1.0
BOUNDARY_WEIGHT=1.5
MIN_REFERENCE_VALID_COUNT=10
MASTER_SEED_TEXT="BA_PRPAD_STAGE19_ROBUSTNESS_V1"
HISTORICAL_SHA256="21b9b35a7d16a8d1d088a0b6442cad2ccdd3bdd98518904f3540ddcb17506a3e"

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
