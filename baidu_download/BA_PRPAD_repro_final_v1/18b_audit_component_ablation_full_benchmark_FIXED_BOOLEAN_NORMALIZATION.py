# -*- coding: utf-8 -*-
"""Stage 18b fixed v3: independent audit of the complete component ablation.

Fixes
-----
1. Register the dynamically loaded frozen Stage-18a module in ``sys.modules``
   before executing it.
2. Compare A0/A1 parcel-level results by normalized values rather than
   ``DataFrame.equals``.
3. Normalize serialized boolean fields explicitly. Mixed A0/A1 tables may
   contain actual booleans, 0/1 values, or text values such as ``"False"``.
   Calling ``astype(bool)`` on the text ``"False"`` incorrectly yields True.
   This version parses every boolean field with a strict accepted-value map and
   rejects missing or unknown values before any structural or metric audit.

This stage does not rerun Stage-18a and does not regenerate the frozen
semisynthetic benchmark. It independently recomputes all six variants for the
same 576 cases, checks all 3,456 prediction masks, verifies exact A0 reuse of
the formal Stage-16b result, checks the expected A0/A1 parcel-level equality,
and independently rebuilds the overall and six-unit summaries.

Passed year-region checkpoints are reused. Incomplete checkpoints are archived.

Outputs
-------
output_npy_v1/18_component_ablation_v1/independent_audit_v1/
    component_ablation_independent_audit_detail.npy/.csv
    component_ablation_independent_audit_failures.npy/.csv
    component_ablation_independent_overall_summary.npy/.csv
    component_ablation_independent_unit_summary.npy/.csv
    component_ablation_structural_checks.npy/.csv
    component_ablation_independent_audit.json
"""

from __future__ import annotations

import gc
import hashlib
import importlib.util
import json
import shutil
import sys
import warnings
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from npy_table_io import read_table, save_dataframe_npy


STAGE18A_FILE = "18a_run_component_ablation_full_benchmark.py"
STAGE18A_SHA256 = (
    "37515f65a2366005b3d3d9e5e1aecd50"
    "c1b1339f731ec79def4e4d23ad204be7"
)
FORMAL_RUNNER_SHA256 = (
    "e6a316eacb7a46361d0ea9f8f7a7c30e"
    "117eafabc801b5010dd159166f0c43a5"
)

EXPECTED_CASES = 576
EXPECTED_CASES_PER_UNIT = 96
EXPECTED_VARIANTS = 6
EXPECTED_DETAIL_ROWS = 3456
EXPECTED_TIME_ROWS = 127998
EXPECTED_CASE_ROWS = 3456
EXPECTED_NEW_MASKS = 2880
EXPECTED_SUMMARY_ROWS = 6
EXPECTED_UNIT_SUMMARY_ROWS = 36

TIME_BOOLEAN_COLUMNS = (
    "injection_time_gt",
    "parcel_time_gt",
    "reference_time_valid",
    "clean_parcel_prediction_valid",
    "injected_parcel_prediction_valid",
    "evaluation_time_valid",
    "clean_parcel_prediction",
    "injected_parcel_prediction",
    "reuses_formal_result",
)

CASE_BOOLEAN_COLUMNS = (
    "reuses_formal_result",
    "event_reference_all_valid",
    "event_evaluation_all_valid",
    "event_detected_any",
    "event_detected_majority",
    "event_detected_all",
)

UNITS = (
    ("2019", "TCG"),
    ("2019", "TCF"),
    ("2019", "TDG"),
    ("2020", "TCG"),
    ("2020", "TCF"),
    ("2020", "TDG"),
)

FORCE_FINAL = False
FORCE_UNITS: set[str] = set()

ATOL = 2e-12
RTOL = 2e-12


def resolve_root() -> Path:
    here = Path(__file__).resolve()

    for root in (here.parent, here.parents[1]):
        if (
            (root / "output_npy_v1").exists()
            and (root / "npy_table_io.py").exists()
        ):
            return root

    raise FileNotFoundError("Project root not found.")


ROOT = resolve_root()
STAGE18A_PATH = ROOT / STAGE18A_FILE


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()

    with path.open("rb") as handle:
        for block in iter(
            lambda: handle.read(1024 * 1024),
            b"",
        ):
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
    frame.to_csv(
        csv_path,
        index=False,
        encoding="utf-8-sig",
    )


def import_stage18a() -> Any:
    if sha256_file(STAGE18A_PATH) != STAGE18A_SHA256:
        raise AssertionError("Stage-18a script hash changed.")

    spec = importlib.util.spec_from_file_location(
        "stage18a_frozen",
        STAGE18A_PATH,
    )

    if spec is None or spec.loader is None:
        raise ImportError("Could not import Stage-18a.")

    module = importlib.util.module_from_spec(spec)

    # Python 3.10 dataclasses resolve postponed annotations through
    # sys.modules while the class body is being processed.
    sys.modules[spec.name] = module

    try:
        spec.loader.exec_module(module)
    except Exception:
        sys.modules.pop(
            spec.name,
            None,
        )
        raise

    return module


S = import_stage18a()

RESULT_DIR = S.RESULT_DIR
TIME_PATH = S.TIME_NPY
CASE_PATH = S.CASE_NPY
SUMMARY_PATH = S.SUMMARY_NPY
UNIT_SUMMARY_PATH = S.UNIT_SUMMARY_NPY
RUN_MANIFEST_PATH = S.MANIFEST_JSON
CASE_INDEX_PATH = S.CASE_INDEX_PATH
BENCHMARK_AUDIT_PATH = S.BENCHMARK_AUDIT_PATH
FORMAL_TIME_PATH = S.FORMAL_TIME_PATH
FORMAL_CASE_PATH = S.FORMAL_CASE_PATH
FORMAL_AUDIT_PATH = S.FORMAL_AUDIT_PATH
FORMAL_RUNNER_PATH = S.FORMAL_RUNNER_PATH

AUDIT_DIR = RESULT_DIR / "independent_audit_v1"
UNIT_ROOT = AUDIT_DIR / "unit_runs"
INCOMPLETE_ROOT = AUDIT_DIR / "_incomplete_unit_audits"

DETAIL_NPY = AUDIT_DIR / "component_ablation_independent_audit_detail.npy"
DETAIL_CSV = AUDIT_DIR / "component_ablation_independent_audit_detail.csv"
FAIL_NPY = AUDIT_DIR / "component_ablation_independent_audit_failures.npy"
FAIL_CSV = AUDIT_DIR / "component_ablation_independent_audit_failures.csv"
SUMMARY_NPY = AUDIT_DIR / "component_ablation_independent_overall_summary.npy"
SUMMARY_CSV = AUDIT_DIR / "component_ablation_independent_overall_summary.csv"
UNIT_NPY = AUDIT_DIR / "component_ablation_independent_unit_summary.npy"
UNIT_CSV = AUDIT_DIR / "component_ablation_independent_unit_summary.csv"
STRUCT_NPY = AUDIT_DIR / "component_ablation_structural_checks.npy"
STRUCT_CSV = AUDIT_DIR / "component_ablation_structural_checks.csv"
AUDIT_JSON = AUDIT_DIR / "component_ablation_independent_audit.json"


TRUE_TEXT_VALUES = {
    "true",
    "t",
    "1",
    "yes",
    "y",
}
FALSE_TEXT_VALUES = {
    "false",
    "f",
    "0",
    "no",
    "n",
}


def parse_boolean_value(
    value: Any,
    *,
    label: str,
) -> bool:
    if isinstance(
        value,
        (
            bool,
            np.bool_,
        ),
    ):
        return bool(value)

    if isinstance(
        value,
        (
            int,
            np.integer,
        ),
    ):
        if int(value) in (
            0,
            1,
        ):
            return bool(
                int(value)
            )

        raise ValueError(
            f"{label}: integer boolean value must be 0 or 1, "
            f"got {value!r}"
        )

    if isinstance(
        value,
        (
            float,
            np.floating,
        ),
    ):
        if not np.isfinite(
            float(value)
        ):
            raise ValueError(
                f"{label}: missing/non-finite boolean value "
                f"{value!r}"
            )

        if float(value) in (
            0.0,
            1.0,
        ):
            return bool(
                int(
                    float(value)
                )
            )

        raise ValueError(
            f"{label}: floating boolean value must be 0.0 or 1.0, "
            f"got {value!r}"
        )

    if isinstance(
        value,
        str,
    ):
        normalized = (
            value.strip().lower()
        )

        if normalized in TRUE_TEXT_VALUES:
            return True

        if normalized in FALSE_TEXT_VALUES:
            return False

        raise ValueError(
            f"{label}: unknown text boolean value {value!r}"
        )

    if pd.isna(
        value
    ):
        raise ValueError(
            f"{label}: missing boolean value"
        )

    raise TypeError(
        f"{label}: unsupported boolean value type "
        f"{type(value).__name__}: {value!r}"
    )


def normalize_boolean_columns(
    frame: pd.DataFrame,
    columns: tuple[str, ...],
    *,
    frame_label: str,
) -> dict[str, Any]:
    audit: dict[str, Any] = {}

    for column in columns:
        if column not in frame.columns:
            continue

        original_dtype = str(
            frame[
                column
            ].dtype
        )

        original_values = frame[
            column
        ].copy()

        normalized = np.asarray(
            [
                parse_boolean_value(
                    value,
                    label=(
                        f"{frame_label}.{column}"
                    ),
                )
                for value in original_values.tolist()
            ],
            dtype=np.bool_,
        )

        frame[
            column
        ] = normalized

        audit[
            column
        ] = {
            "original_dtype": (
                original_dtype
            ),
            "normalized_dtype": str(
                frame[
                    column
                ].dtype
            ),
            "row_count": int(
                len(
                    normalized
                )
            ),
            "true_count": int(
                normalized.sum()
            ),
            "false_count": int(
                (
                    ~normalized
                ).sum()
            ),
            "text_value_count": int(
                sum(
                    isinstance(
                        value,
                        str,
                    )
                    for value in original_values.tolist()
                )
            ),
        }

    return audit


def safe_ratio(a: int | float, b: int | float) -> float:
    return float(a) / float(b) if b else np.nan


def safe_divide(
    numerator: np.ndarray,
    denominator: np.ndarray,
) -> np.ndarray:
    output = np.full(
        np.broadcast_shapes(
            np.asarray(numerator).shape,
            np.asarray(denominator).shape,
        ),
        np.nan,
        dtype=np.float64,
    )
    np.divide(
        numerator,
        denominator,
        out=output,
        where=np.asarray(denominator) > 0,
    )
    return output


def nanmedian_axis0(values: np.ndarray) -> np.ndarray:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanmedian(values, axis=0)


def sample_std_axis0(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=np.float64)
    count = np.isfinite(values).sum(axis=0)
    total = np.nansum(values, axis=0, dtype=np.float64)
    mean = np.full(values.shape[1], np.nan, dtype=np.float64)
    np.divide(total, count, out=mean, where=count > 0)
    centered = values - mean[None, :]
    ss = np.where(
        np.isfinite(values),
        centered * centered,
        0.0,
    ).sum(axis=0, dtype=np.float64)
    variance = np.full(values.shape[1], np.nan, dtype=np.float64)
    np.divide(
        ss,
        count - 1,
        out=variance,
        where=count >= 2,
    )
    variance[count == 1] = 0.0
    return np.sqrt(variance)


def assert_exact(actual: Any, expected: Any, label: str) -> None:
    actual = np.asarray(actual)
    expected = np.asarray(expected)

    if actual.shape != expected.shape:
        raise AssertionError(
            f"{label}: shape {actual.shape} != {expected.shape}"
        )

    if (
        np.issubdtype(actual.dtype, np.floating)
        or np.issubdtype(expected.dtype, np.floating)
    ):
        equal = np.array_equal(
            actual,
            expected,
            equal_nan=True,
        )
    else:
        equal = np.array_equal(actual, expected)

    if not equal:
        raise AssertionError(f"{label}: values differ.")


def assert_close(
    actual: Any,
    expected: Any,
    label: str,
    *,
    atol: float = ATOL,
    rtol: float = RTOL,
) -> float:
    actual = np.asarray(actual, dtype=np.float64)
    expected = np.asarray(expected, dtype=np.float64)

    if actual.shape != expected.shape:
        raise AssertionError(
            f"{label}: shape {actual.shape} != {expected.shape}"
        )

    if not np.allclose(
        actual,
        expected,
        atol=atol,
        rtol=rtol,
        equal_nan=True,
    ):
        difference = np.abs(actual - expected)
        finite = difference[np.isfinite(difference)]
        maximum = float(finite.max()) if finite.size else np.nan
        raise AssertionError(
            f"{label}: maximum absolute difference={maximum}"
        )

    difference = np.abs(actual - expected)
    finite = difference[np.isfinite(difference)]
    return float(finite.max()) if finite.size else 0.0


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


def binary_metrics(
    truth: np.ndarray,
    prediction: np.ndarray,
) -> dict[str, Any]:
    truth = np.asarray(truth, dtype=bool)
    prediction = np.asarray(prediction, dtype=bool)

    tp = int(np.sum(truth & prediction))
    fp = int(np.sum(~truth & prediction))
    fn = int(np.sum(truth & ~prediction))
    tn = int(np.sum(~truth & ~prediction))

    precision = safe_ratio(tp, tp + fp)
    recall = safe_ratio(tp, tp + fn)
    f1 = (
        safe_ratio(
            2.0 * precision * recall,
            precision + recall,
        )
        if np.isfinite(precision) and np.isfinite(recall)
        else np.nan
    )

    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }


def unit_paths(unit_name: str) -> dict[str, Path]:
    directory = UNIT_ROOT / unit_name
    return {
        "dir": directory,
        "detail": directory / "independent_audit_detail.npy",
        "manifest": directory / "independent_audit_manifest.json",
    }


def archive_incomplete(directory: Path) -> None:
    if not directory.exists():
        return

    INCOMPLETE_ROOT.mkdir(parents=True, exist_ok=True)
    destination = (
        INCOMPLETE_ROOT
        / (
            directory.name
            + "_"
            + datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        )
    )
    shutil.move(str(directory), str(destination))


def checkpoint_valid(
    *,
    unit_name: str,
    time_hash: str,
    case_hash: str,
    index_hash: str,
) -> bool:
    if unit_name in FORCE_UNITS:
        return False

    paths = unit_paths(unit_name)

    if not (
        paths["detail"].exists()
        and paths["manifest"].exists()
    ):
        return False

    try:
        manifest = load_json(paths["manifest"])
        detail = read_table(paths["detail"])

        return bool(
            manifest.get("status") == "passed"
            and manifest.get("unit") == unit_name
            and manifest.get("combined_time_sha256") == time_hash
            and manifest.get("combined_case_sha256") == case_hash
            and manifest.get("case_index_sha256") == index_hash
            and len(detail) == EXPECTED_CASES_PER_UNIT * EXPECTED_VARIANTS
            and detail["passed"].astype(bool).all()
            and sha256_file(paths["detail"])
            == manifest.get("detail_sha256")
        )

    except Exception:
        return False


def stage4_groups(
    unit_name: str,
) -> tuple[dict[int, pd.DataFrame], Path]:
    path = (
        ROOT
        / "output_npy_v1"
        / unit_name
        / "04_parcel_timeseries"
        / "parcel_center_timeseries_median.npy"
    )
    frame = read_table(path)

    if frame.duplicated(
        ["year", "region", "file", "parcel_id"],
        keep=False,
    ).any():
        raise AssertionError(
            f"{unit_name}: duplicate Stage-4 parcel keys."
        )

    crop = pd.to_numeric(
        frame["crop_label"],
        errors="coerce",
    )

    groups = {
        int(label): group.copy()
        for label, group in frame.groupby(crop, sort=False)
        if pd.notna(label)
    }

    return groups, path


def independent_meanstd(
    *,
    case_row: pd.Series,
    arrays: dict[str, Any],
    crop_groups: dict[int, pd.DataFrame],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    group = crop_groups[
        int(case_row["crop_label"])
    ]

    reference = group[
        ~(
            group["file"].astype(str).eq(
                str(case_row["file"])
            )
            & pd.to_numeric(
                group["parcel_id"],
                errors="coerce",
            ).eq(
                int(case_row["parcel_id"])
            )
        )
    ]

    values = reference[
        arrays["time_columns"]
    ].to_numpy(
        dtype=np.float64,
        copy=True,
    )

    count = np.isfinite(values).sum(axis=0).astype(np.int32)
    total = np.nansum(values, axis=0, dtype=np.float64)
    location = np.full(values.shape[1], np.nan, dtype=np.float64)
    np.divide(total, count, out=location, where=count > 0)
    scale = sample_std_axis0(values)

    return location, scale, count


def independent_predict(
    *,
    ndvi: np.ndarray,
    center_mask: np.ndarray,
    boundary_mask: np.ndarray,
    location: np.ndarray,
    scale: np.ndarray,
    count: np.ndarray,
    variant: Any,
) -> dict[str, np.ndarray]:
    ndvi = np.asarray(ndvi, dtype=np.float64)
    center_mask = np.asarray(center_mask, dtype=bool)
    boundary_mask = np.asarray(boundary_mask, dtype=bool)

    reference_valid = (
        np.isfinite(location)
        & np.isfinite(scale)
        & (scale > 0)
        & (count >= S.MIN_REFERENCE_VALID_COUNT)
    )

    weights = (
        np.where(
            center_mask,
            S.CENTER_WEIGHT,
            S.BOUNDARY_WEIGHT,
        ).astype(np.float64)
        if variant.weight_mode == "center1_boundary1p5"
        else np.ones(ndvi.shape[0], dtype=np.float64)
    )

    observation_valid = (
        np.isfinite(ndvi)
        & reference_valid[None, :]
    )

    score = np.full(ndvi.shape, np.nan, dtype=np.float64)
    np.divide(
        np.abs(ndvi - location[None, :]),
        scale[None, :] * weights[:, None],
        out=score,
        where=observation_valid,
    )

    pixel_anomaly = observation_valid & (score > S.K)

    output: dict[str, np.ndarray] = {
        "reference_time_valid": reference_valid,
        "anomaly_score": score,
        "pixel_anomaly": pixel_anomaly,
    }

    for zone, mask in (
        ("center", center_mask),
        ("boundary", boundary_mask),
        ("all", np.ones(ndvi.shape[0], dtype=bool)),
    ):
        valid_count = (
            observation_valid[mask, :]
            .sum(axis=0)
            .astype(np.int32)
        )
        anomaly_count = (
            pixel_anomaly[mask, :]
            .sum(axis=0)
            .astype(np.int32)
        )

        output[f"{zone}_valid_count"] = valid_count
        output[f"{zone}_anomaly_count"] = anomaly_count
        output[f"{zone}_anomaly_rate"] = safe_divide(
            anomaly_count,
            valid_count,
        )

    center_curve = nanmedian_axis0(
        ndvi[center_mask, :]
    )
    direct_score = np.full(
        ndvi.shape[1],
        np.nan,
        dtype=np.float64,
    )
    direct_valid = (
        reference_valid
        & np.isfinite(center_curve)
    )
    np.divide(
        np.abs(center_curve - location),
        scale,
        out=direct_score,
        where=direct_valid,
    )

    if variant.parcel_vote_mode == "center_fraction_tau":
        parcel_score = output["center_anomaly_rate"]
        prediction_valid = (
            reference_valid
            & np.isfinite(parcel_score)
        )
        prediction = (
            prediction_valid
            & (parcel_score >= S.TAU)
        )

    elif variant.parcel_vote_mode == "all_fraction_tau":
        parcel_score = output["all_anomaly_rate"]
        prediction_valid = (
            reference_valid
            & np.isfinite(parcel_score)
        )
        prediction = (
            prediction_valid
            & (parcel_score >= S.TAU)
        )

    elif variant.parcel_vote_mode == "direct_center_curve":
        parcel_score = direct_score
        prediction_valid = direct_valid
        prediction = (
            prediction_valid
            & (direct_score > S.K)
        )

    else:
        raise ValueError(variant.parcel_vote_mode)

    output.update(
        {
            "center_curve": center_curve,
            "direct_center_score": direct_score,
            "parcel_score": parcel_score,
            "parcel_prediction_valid": prediction_valid,
            "parcel_prediction": prediction,
        }
    )

    return output


def expected_case_values(
    *,
    arrays: dict[str, Any],
    clean: dict[str, np.ndarray],
    injected: dict[str, np.ndarray],
) -> dict[str, Any]:
    event = arrays["injection_time_gt"]
    non_event = ~event
    clean_pred = clean["parcel_prediction"]
    injected_pred = injected["parcel_prediction"]
    clean_event = clean_pred[event]
    injected_event = injected_pred[event]

    evaluation_valid = (
        clean["parcel_prediction_valid"]
        & injected["parcel_prediction_valid"]
    )

    pixel_eval = (
        arrays["valid_mask"]
        & clean["reference_time_valid"][None, :]
    )

    pixel = binary_metrics(
        arrays["phenological_pixel_gt"][pixel_eval],
        injected["pixel_anomaly"][pixel_eval],
    )

    return {
        "time_count": len(arrays["time_columns"]),
        "event_time_count": int(event.sum()),
        "reference_valid_time_count": int(
            clean["reference_time_valid"].sum()
        ),
        "reference_invalid_time_count": int(
            (~clean["reference_time_valid"]).sum()
        ),
        "evaluation_valid_time_count": int(
            evaluation_valid.sum()
        ),
        "evaluation_invalid_time_count": int(
            (~evaluation_valid).sum()
        ),
        "event_reference_all_valid": (
            bool(clean["reference_time_valid"][event].all())
            if event.any()
            else True
        ),
        "event_evaluation_all_valid": (
            bool(evaluation_valid[event].all())
            if event.any()
            else True
        ),
        "parcel_positive_gt_count": int(
            arrays["parcel_time_gt"].sum()
        ),
        "clean_parcel_positive_count": int(clean_pred.sum()),
        "injected_parcel_positive_count": int(injected_pred.sum()),
        "clean_event_positive_count": int(clean_event.sum()),
        "injected_event_positive_count": int(injected_event.sum()),
        "paired_event_zero_to_one": int(
            np.sum(~clean_event & injected_event)
        ),
        "paired_event_one_to_one": int(
            np.sum(clean_event & injected_event)
        ),
        "paired_event_zero_to_zero": int(
            np.sum(~clean_event & ~injected_event)
        ),
        "paired_event_one_to_zero": int(
            np.sum(clean_event & ~injected_event)
        ),
        "clean_non_event_positive_count": int(
            clean_pred[non_event].sum()
        ),
        "injected_non_event_positive_count": int(
            injected_pred[non_event].sum()
        ),
        "event_detected_any": (
            bool(injected_event.any()) if event.any() else False
        ),
        "event_detected_majority": (
            bool(
                injected_event.sum()
                >= np.ceil(event.sum() / 2.0)
            )
            if event.any()
            else False
        ),
        "event_detected_all": (
            bool(injected_event.all()) if event.any() else False
        ),
        "event_detection_fraction": (
            float(injected_event.mean()) if event.any() else np.nan
        ),
        "clean_max_center_anomaly_rate": float(
            np.nanmax(clean["center_anomaly_rate"])
        ),
        "injected_max_center_anomaly_rate": float(
            np.nanmax(injected["center_anomaly_rate"])
        ),
        "clean_max_boundary_anomaly_rate": float(
            np.nanmax(clean["boundary_anomaly_rate"])
        ),
        "injected_max_boundary_anomaly_rate": float(
            np.nanmax(injected["boundary_anomaly_rate"])
        ),
        "clean_max_all_anomaly_rate": float(
            np.nanmax(clean["all_anomaly_rate"])
        ),
        "injected_max_all_anomaly_rate": float(
            np.nanmax(injected["all_anomaly_rate"])
        ),
        "clean_max_parcel_segment_length": longest_true_run(clean_pred),
        "injected_max_parcel_segment_length": longest_true_run(
            injected_pred
        ),
        "pixel_tp": pixel["tp"],
        "pixel_fp": pixel["fp"],
        "pixel_fn": pixel["fn"],
        "pixel_tn": pixel["tn"],
        "pixel_precision": pixel["precision"],
        "pixel_recall": pixel["recall"],
        "pixel_f1": pixel["f1"],
    }


def compare_mask(
    *,
    variant: Any,
    case_row: pd.Series,
    arrays: dict[str, Any],
    location: np.ndarray,
    scale: np.ndarray,
    count: np.ndarray,
    clean: dict[str, np.ndarray],
    injected: dict[str, np.ndarray],
) -> float:
    mask_path = Path(str(case_row["prediction_mask_path"]))

    if sha256_file(mask_path) != str(
        case_row["prediction_mask_sha256"]
    ):
        raise AssertionError("Prediction mask hash mismatch.")

    maximum = 0.0

    with np.load(mask_path, allow_pickle=False) as mask:
        assert_exact(
            mask["clean_pixel_anomaly"],
            clean["pixel_anomaly"],
            "mask clean pixel anomaly",
        )
        assert_exact(
            mask["injected_pixel_anomaly"],
            injected["pixel_anomaly"],
            "mask injected pixel anomaly",
        )
        assert_exact(
            mask["clean_parcel_prediction"],
            clean["parcel_prediction"],
            "mask clean parcel prediction",
        )
        assert_exact(
            mask["injected_parcel_prediction"],
            injected["parcel_prediction"],
            "mask injected parcel prediction",
        )
        assert_exact(
            mask["reference_time_valid"],
            clean["reference_time_valid"],
            "mask reference validity",
        )
        assert_exact(mask["center_mask"], arrays["center_mask"], "center")
        assert_exact(
            mask["boundary_mask"],
            arrays["boundary_mask"],
            "boundary",
        )
        assert_exact(mask["valid_mask"], arrays["valid_mask"], "valid")
        assert_exact(
            mask["parcel_time_gt"],
            arrays["parcel_time_gt"],
            "parcel GT",
        )
        assert_exact(
            mask["injection_time_gt"],
            arrays["injection_time_gt"],
            "injection GT",
        )

        maximum = max(
            assert_close(
                np.asarray(
                    mask["clean_anomaly_score"],
                    dtype=np.float32,
                ),
                clean["anomaly_score"].astype(np.float32),
                "mask clean score",
                atol=0.0,
                rtol=0.0,
            ),
            assert_close(
                np.asarray(
                    mask["injected_anomaly_score"],
                    dtype=np.float32,
                ),
                injected["anomaly_score"].astype(np.float32),
                "mask injected score",
                atol=0.0,
                rtol=0.0,
            ),
        )

        if variant.reuses_formal_result:
            assert_exact(
                np.asarray(
                    mask["reference_median"],
                    dtype=np.float32,
                ),
                location.astype(np.float32),
                "formal reference location",
            )
            assert_exact(
                np.asarray(
                    mask["reference_sigma_raw"],
                    dtype=np.float32,
                ),
                scale.astype(np.float32),
                "formal reference scale",
            )
            assert_exact(
                mask["reference_valid_count"],
                count,
                "formal reference count",
            )

        else:
            if str(
                np.asarray(mask["variant_id"]).item()
            ) != variant.variant_id:
                raise AssertionError("Mask variant ID differs.")

            assert_exact(
                mask["clean_parcel_prediction_valid"],
                clean["parcel_prediction_valid"],
                "clean prediction validity",
            )
            assert_exact(
                mask["injected_parcel_prediction_valid"],
                injected["parcel_prediction_valid"],
                "injected prediction validity",
            )
            assert_exact(
                np.asarray(
                    mask["reference_location"],
                    dtype=np.float32,
                ),
                location.astype(np.float32),
                "reference location",
            )
            assert_exact(
                np.asarray(
                    mask["reference_scale"],
                    dtype=np.float32,
                ),
                scale.astype(np.float32),
                "reference scale",
            )
            assert_exact(
                mask["reference_count"],
                count,
                "reference count",
            )

    return maximum


def compare_time(
    *,
    variant: Any,
    rows: pd.DataFrame,
    arrays: dict[str, Any],
    location: np.ndarray,
    scale: np.ndarray,
    count: np.ndarray,
    clean: dict[str, np.ndarray],
    injected: dict[str, np.ndarray],
) -> float:
    rows = rows.sort_values(
        "t_index_zero_based"
    ).reset_index(drop=True)

    if len(rows) != len(arrays["time_columns"]):
        raise AssertionError("Time row count differs.")

    assert_exact(
        rows["clean_parcel_prediction"].astype(bool).to_numpy(),
        clean["parcel_prediction"],
        "time clean prediction",
    )
    assert_exact(
        rows["injected_parcel_prediction"].astype(bool).to_numpy(),
        injected["parcel_prediction"],
        "time injected prediction",
    )
    assert_exact(
        rows["reference_time_valid"].astype(bool).to_numpy(),
        clean["reference_time_valid"],
        "time reference validity",
    )
    assert_exact(
        pd.to_numeric(
            rows["reference_count"],
            errors="raise",
        ).to_numpy(dtype=np.int32),
        count,
        "time reference count",
    )

    maximum = max(
        assert_close(
            pd.to_numeric(
                rows["reference_location"],
                errors="coerce",
            ).to_numpy(dtype=np.float64),
            location,
            "time reference location",
        ),
        assert_close(
            pd.to_numeric(
                rows["reference_scale"],
                errors="coerce",
            ).to_numpy(dtype=np.float64),
            scale,
            "time reference scale",
        ),
    )

    for copy_name, result in (
        ("clean", clean),
        ("injected", injected),
    ):
        for zone in ("center", "boundary", "all"):
            assert_exact(
                pd.to_numeric(
                    rows[
                        f"{copy_name}_{zone}_valid_count"
                    ],
                    errors="raise",
                ).to_numpy(dtype=np.int32),
                result[f"{zone}_valid_count"],
                f"{copy_name} {zone} valid count",
            )
            assert_exact(
                pd.to_numeric(
                    rows[
                        f"{copy_name}_{zone}_anomaly_count"
                    ],
                    errors="raise",
                ).to_numpy(dtype=np.int32),
                result[f"{zone}_anomaly_count"],
                f"{copy_name} {zone} anomaly count",
            )
            maximum = max(
                maximum,
                assert_close(
                    pd.to_numeric(
                        rows[
                            f"{copy_name}_{zone}_anomaly_rate"
                        ],
                        errors="coerce",
                    ).to_numpy(dtype=np.float64),
                    result[f"{zone}_anomaly_rate"],
                    f"{copy_name} {zone} anomaly rate",
                ),
            )

    maximum = max(
        maximum,
        assert_close(
            pd.to_numeric(
                rows["clean_parcel_score"],
                errors="coerce",
            ).to_numpy(dtype=np.float64),
            clean["parcel_score"],
            "time clean parcel score",
        ),
        assert_close(
            pd.to_numeric(
                rows["injected_parcel_score"],
                errors="coerce",
            ).to_numpy(dtype=np.float64),
            injected["parcel_score"],
            "time injected parcel score",
        ),
    )

    if not variant.reuses_formal_result:
        assert_exact(
            rows[
                "clean_parcel_prediction_valid"
            ].astype(bool).to_numpy(),
            clean["parcel_prediction_valid"],
            "time clean valid",
        )
        assert_exact(
            rows[
                "injected_parcel_prediction_valid"
            ].astype(bool).to_numpy(),
            injected["parcel_prediction_valid"],
            "time injected valid",
        )
        maximum = max(
            maximum,
            assert_close(
                pd.to_numeric(
                    rows["clean_center_curve"],
                    errors="coerce",
                ).to_numpy(dtype=np.float64),
                clean["center_curve"],
                "clean center curve",
            ),
            assert_close(
                pd.to_numeric(
                    rows["injected_center_curve"],
                    errors="coerce",
                ).to_numpy(dtype=np.float64),
                injected["center_curve"],
                "injected center curve",
            ),
            assert_close(
                pd.to_numeric(
                    rows["clean_direct_center_score"],
                    errors="coerce",
                ).to_numpy(dtype=np.float64),
                clean["direct_center_score"],
                "clean direct score",
            ),
            assert_close(
                pd.to_numeric(
                    rows["injected_direct_center_score"],
                    errors="coerce",
                ).to_numpy(dtype=np.float64),
                injected["direct_center_score"],
                "injected direct score",
            ),
        )

    return maximum


def compare_case(
    *,
    variant: Any,
    row: pd.Series,
    expected: dict[str, Any],
) -> float:
    integer_columns = (
        "time_count",
        "event_time_count",
        "reference_valid_time_count",
        "reference_invalid_time_count",
        "evaluation_valid_time_count",
        "evaluation_invalid_time_count",
        "parcel_positive_gt_count",
        "clean_parcel_positive_count",
        "injected_parcel_positive_count",
        "clean_event_positive_count",
        "injected_event_positive_count",
        "paired_event_zero_to_one",
        "paired_event_one_to_one",
        "paired_event_zero_to_zero",
        "paired_event_one_to_zero",
        "clean_non_event_positive_count",
        "injected_non_event_positive_count",
        "clean_max_parcel_segment_length",
        "injected_max_parcel_segment_length",
        "pixel_tp",
        "pixel_fp",
        "pixel_fn",
        "pixel_tn",
    )
    bool_columns = (
        "event_reference_all_valid",
        "event_evaluation_all_valid",
        "event_detected_any",
        "event_detected_majority",
        "event_detected_all",
    )
    float_columns = [
        "event_detection_fraction",
        "clean_max_center_anomaly_rate",
        "injected_max_center_anomaly_rate",
        "clean_max_boundary_anomaly_rate",
        "injected_max_boundary_anomaly_rate",
        "pixel_precision",
        "pixel_recall",
        "pixel_f1",
    ]

    if not variant.reuses_formal_result:
        float_columns.extend(
            [
                "clean_max_all_anomaly_rate",
                "injected_max_all_anomaly_rate",
            ]
        )

    for column in integer_columns:
        observed = int(
            pd.to_numeric(
                pd.Series([row[column]]),
                errors="raise",
            ).iloc[0]
        )
        if observed != int(expected[column]):
            raise AssertionError(
                f"case {column}: {observed} != {expected[column]}"
            )

    for column in bool_columns:
        if bool(row[column]) != bool(expected[column]):
            raise AssertionError(f"case {column} differs.")

    maximum = 0.0

    for column in float_columns:
        maximum = max(
            maximum,
            assert_close(
                float(row[column]),
                float(expected[column]),
                f"case {column}",
            ),
        )

    return maximum


def audit_one(
    *,
    variant: Any,
    generated_row: pd.Series,
    case_row: pd.Series,
    time_rows: pd.DataFrame,
    arrays: dict[str, Any],
    crop_groups: dict[int, pd.DataFrame],
) -> dict[str, Any]:
    checks = {
        "source_hashes_match": False,
        "reference_match": False,
        "mask_match": False,
        "time_match": False,
        "case_match": False,
        "positive_gt_valid": False,
    }
    errors: list[str] = []
    reference_difference = np.nan
    mask_difference = np.nan
    time_difference = np.nan
    case_difference = np.nan

    try:
        checks["source_hashes_match"] = True

        if variant.reference_mode == "robust_median_mad":
            location = arrays["robust_location"]
            scale = arrays["robust_scale"]
            count = arrays["robust_count"]
        else:
            location, scale, count = independent_meanstd(
                case_row=generated_row,
                arrays=arrays,
                crop_groups=crop_groups,
            )

        ordered = time_rows.sort_values(
            "t_index_zero_based"
        ).reset_index(drop=True)

        reference_difference = max(
            assert_close(
                pd.to_numeric(
                    ordered["reference_location"],
                    errors="coerce",
                ).to_numpy(dtype=np.float64),
                location,
                "reference location",
            ),
            assert_close(
                pd.to_numeric(
                    ordered["reference_scale"],
                    errors="coerce",
                ).to_numpy(dtype=np.float64),
                scale,
                "reference scale",
                atol=ATOL,
                rtol=RTOL,
            ),
        )

        assert_exact(
            pd.to_numeric(
                ordered["reference_count"],
                errors="raise",
            ).to_numpy(dtype=np.int32),
            count,
            "reference count",
        )
        checks["reference_match"] = True

        clean = independent_predict(
            ndvi=arrays["ndvi_clean"],
            center_mask=arrays["center_mask"],
            boundary_mask=arrays["boundary_mask"],
            location=location,
            scale=scale,
            count=count,
            variant=variant,
        )
        injected = independent_predict(
            ndvi=arrays["ndvi_injected"],
            center_mask=arrays["center_mask"],
            boundary_mask=arrays["boundary_mask"],
            location=location,
            scale=scale,
            count=count,
            variant=variant,
        )

        positive_invalid = int(
            (
                arrays["parcel_time_gt"]
                & ~injected["parcel_prediction_valid"]
            ).sum()
        )
        injection_invalid = int(
            (
                arrays["injection_time_gt"]
                & ~injected["parcel_prediction_valid"]
            ).sum()
        )

        if positive_invalid or injection_invalid:
            raise AssertionError(
                "Positive GT occurs at invalid times."
            )

        checks["positive_gt_valid"] = True

        mask_difference = compare_mask(
            variant=variant,
            case_row=case_row,
            arrays=arrays,
            location=location,
            scale=scale,
            count=count,
            clean=clean,
            injected=injected,
        )
        checks["mask_match"] = True

        time_difference = compare_time(
            variant=variant,
            rows=time_rows,
            arrays=arrays,
            location=location,
            scale=scale,
            count=count,
            clean=clean,
            injected=injected,
        )
        checks["time_match"] = True

        case_difference = compare_case(
            variant=variant,
            row=case_row,
            expected=expected_case_values(
                arrays=arrays,
                clean=clean,
                injected=injected,
            ),
        )
        checks["case_match"] = True

    except Exception as exc:
        errors.append(
            f"{type(exc).__name__}: {exc}"
        )

    passed = (
        not errors
        and all(checks.values())
    )

    return {
        "year": S.normalize_year(generated_row["year"]),
        "region": str(generated_row["region"]),
        "experiment_id": str(
            generated_row["experiment_id"]
        ),
        "variant_id": variant.variant_id,
        "case_uid": str(generated_row["case_uid"]),
        "parcel_uid": str(generated_row["parcel_uid"]),
        "pilot_case_type": str(
            generated_row["pilot_case_type"]
        ),
        "passed": bool(passed),
        "error_count": len(errors),
        "errors": " | ".join(errors),
        **checks,
        "maximum_reference_difference": reference_difference,
        "maximum_mask_difference": mask_difference,
        "maximum_time_difference": time_difference,
        "maximum_case_difference": case_difference,
    }


def audit_unit(
    *,
    year: str,
    region: str,
    case_index: pd.DataFrame,
    combined_time: pd.DataFrame,
    combined_case: pd.DataFrame,
    time_hash: str,
    case_hash: str,
    index_hash: str,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    unit_name = f"{year}_{region}"
    paths = unit_paths(unit_name)

    if paths["dir"].exists():
        archive_incomplete(paths["dir"])

    paths["dir"].mkdir(
        parents=True,
        exist_ok=True,
    )

    unit_cases = case_index[
        case_index["year"].map(
            S.normalize_year
        ).eq(year)
        & case_index["region"].astype(str).eq(region)
    ].copy().sort_values("case_uid").reset_index(drop=True)

    unit_time = combined_time[
        combined_time["year"].map(
            S.normalize_year
        ).eq(year)
        & combined_time["region"].astype(str).eq(region)
    ]
    unit_case = combined_case[
        combined_case["year"].map(
            S.normalize_year
        ).eq(year)
        & combined_case["region"].astype(str).eq(region)
    ]

    crop_groups, stage4_path = stage4_groups(unit_name)

    detail_rows: list[dict[str, Any]] = []

    for position, generated_row in unit_cases.iterrows():
        arrays = S.load_case_arrays(generated_row)
        case_uid = str(generated_row["case_uid"])

        for variant in S.VARIANTS:
            case_matches = unit_case[
                unit_case["variant_id"].eq(
                    variant.variant_id
                )
                & unit_case["case_uid"].astype(str).eq(case_uid)
            ]
            time_matches = unit_time[
                unit_time["variant_id"].eq(
                    variant.variant_id
                )
                & unit_time["case_uid"].astype(str).eq(case_uid)
            ]

            if len(case_matches) != 1:
                raise AssertionError(
                    f"{unit_name}/{variant.variant_id}/"
                    f"{case_uid}: case rows={len(case_matches)}"
                )

            detail_rows.append(
                audit_one(
                    variant=variant,
                    generated_row=generated_row,
                    case_row=case_matches.iloc[0],
                    time_rows=time_matches,
                    arrays=arrays,
                    crop_groups=crop_groups,
                )
            )

        print(
            f"[{unit_name}] "
            f"[{position + 1:03d}/{EXPECTED_CASES_PER_UNIT:03d}] "
            f"audited {EXPECTED_VARIANTS} variants "
            f"{case_uid}"
        )

        del arrays
        gc.collect()

    detail = pd.DataFrame(detail_rows).sort_values(
        [
            "variant_id",
            "pilot_case_type",
            "case_uid",
        ]
    ).reset_index(drop=True)

    if len(detail) != (
        EXPECTED_CASES_PER_UNIT * EXPECTED_VARIANTS
    ):
        raise AssertionError(
            f"{unit_name}: detail rows={len(detail)}"
        )

    failures = int(
        (~detail["passed"].astype(bool)).sum()
    )

    save_table(
        detail,
        paths["detail"],
        paths["detail"].with_suffix(".csv"),
    )

    manifest = {
        "status": "passed" if failures == 0 else "failed",
        "created_at": datetime.now().isoformat(
            timespec="seconds"
        ),
        "unit": unit_name,
        "stage4_source_path": str(stage4_path.resolve()),
        "stage4_source_sha256": sha256_file(stage4_path),
        "combined_time_sha256": time_hash,
        "combined_case_sha256": case_hash,
        "case_index_sha256": index_hash,
        "detail_rows": len(detail),
        "passed_rows": int(detail["passed"].sum()),
        "failed_rows": failures,
        "detail_sha256": sha256_file(paths["detail"]),
    }

    paths["manifest"].write_text(
        json.dumps(
            manifest,
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    return detail, manifest


def formal_a0_equal(
    combined_time: pd.DataFrame,
    combined_case: pd.DataFrame,
) -> bool:
    formal_time = read_table(FORMAL_TIME_PATH).rename(
        columns={
            "reference_median": "reference_location",
            "reference_sigma_raw": "reference_scale",
            "reference_valid_count": "reference_count",
        }
    )
    formal_case = read_table(FORMAL_CASE_PATH)

    a0_time = combined_time[
        combined_time["variant_id"].eq("A0_full")
    ]
    a0_case = combined_case[
        combined_case["variant_id"].eq("A0_full")
    ]

    time_columns = [
        column
        for column in formal_time.columns
        if column in a0_time.columns
    ]
    case_columns = [
        column
        for column in formal_case.columns
        if column in a0_case.columns
    ]

    return bool(
        formal_time[
            time_columns
        ].sort_values(
            ["case_uid", "t_index_zero_based"]
        ).reset_index(drop=True).equals(
            a0_time[
                time_columns
            ].sort_values(
                ["case_uid", "t_index_zero_based"]
            ).reset_index(drop=True)
        )
        and formal_case[
            case_columns
        ].sort_values(
            "case_uid"
        ).reset_index(drop=True).equals(
            a0_case[
                case_columns
            ].sort_values(
                "case_uid"
            ).reset_index(drop=True)
        )
    )


def a0_a1_equal(
    combined_time: pd.DataFrame,
    combined_case: pd.DataFrame,
) -> bool:
    """Verify A0/A1 parcel outputs without pandas dtype false positives."""

    time_key_columns = [
        "case_uid",
        "t_index_zero_based",
    ]
    time_bool_columns = [
        "clean_parcel_prediction",
        "injected_parcel_prediction",
    ]
    time_float_columns = [
        "clean_center_anomaly_rate",
        "injected_center_anomaly_rate",
    ]

    case_key_columns = [
        "case_uid",
    ]
    case_integer_columns = [
        "clean_parcel_positive_count",
        "injected_parcel_positive_count",
        "clean_event_positive_count",
        "injected_event_positive_count",
        "paired_event_zero_to_one",
        "paired_event_one_to_one",
        "paired_event_zero_to_zero",
        "paired_event_one_to_zero",
    ]
    case_bool_columns = [
        "event_detected_any",
        "event_detected_majority",
        "event_detected_all",
    ]

    a0_time = combined_time[
        combined_time[
            "variant_id"
        ].eq(
            "A0_full"
        )
    ][
        time_key_columns
        + time_bool_columns
        + time_float_columns
    ].sort_values(
        time_key_columns
    ).reset_index(
        drop=True
    )

    a1_time = combined_time[
        combined_time[
            "variant_id"
        ].eq(
            "A1_no_boundary_weight"
        )
    ][
        time_key_columns
        + time_bool_columns
        + time_float_columns
    ].sort_values(
        time_key_columns
    ).reset_index(
        drop=True
    )

    if len(a0_time) != len(a1_time):
        raise AssertionError(
            f"A0/A1 time row counts differ: "
            f"{len(a0_time)} != {len(a1_time)}"
        )

    if not a0_time[
        "case_uid"
    ].astype(str).equals(
        a1_time[
            "case_uid"
        ].astype(str)
    ):
        raise AssertionError(
            "A0/A1 time case_uid keys differ."
        )

    assert_exact(
        pd.to_numeric(
            a0_time[
                "t_index_zero_based"
            ],
            errors="raise",
        ).to_numpy(
            dtype=np.int64
        ),
        pd.to_numeric(
            a1_time[
                "t_index_zero_based"
            ],
            errors="raise",
        ).to_numpy(
            dtype=np.int64
        ),
        "A0/A1 time indices",
    )

    for column in time_bool_columns:
        assert_exact(
            a0_time[
                column
            ].astype(bool).to_numpy(),
            a1_time[
                column
            ].astype(bool).to_numpy(),
            f"A0/A1 {column}",
        )

    for column in time_float_columns:
        assert_close(
            pd.to_numeric(
                a0_time[
                    column
                ],
                errors="coerce",
            ).to_numpy(
                dtype=np.float64
            ),
            pd.to_numeric(
                a1_time[
                    column
                ],
                errors="coerce",
            ).to_numpy(
                dtype=np.float64
            ),
            f"A0/A1 {column}",
            atol=ATOL,
            rtol=RTOL,
        )

    a0_case = combined_case[
        combined_case[
            "variant_id"
        ].eq(
            "A0_full"
        )
    ][
        case_key_columns
        + case_integer_columns
        + case_bool_columns
    ].sort_values(
        case_key_columns
    ).reset_index(
        drop=True
    )

    a1_case = combined_case[
        combined_case[
            "variant_id"
        ].eq(
            "A1_no_boundary_weight"
        )
    ][
        case_key_columns
        + case_integer_columns
        + case_bool_columns
    ].sort_values(
        case_key_columns
    ).reset_index(
        drop=True
    )

    if len(a0_case) != len(a1_case):
        raise AssertionError(
            f"A0/A1 case row counts differ: "
            f"{len(a0_case)} != {len(a1_case)}"
        )

    if not a0_case[
        "case_uid"
    ].astype(str).equals(
        a1_case[
            "case_uid"
        ].astype(str)
    ):
        raise AssertionError(
            "A0/A1 case_uid keys differ."
        )

    for column in case_integer_columns:
        assert_exact(
            pd.to_numeric(
                a0_case[
                    column
                ],
                errors="raise",
            ).to_numpy(
                dtype=np.int64
            ),
            pd.to_numeric(
                a1_case[
                    column
                ],
                errors="raise",
            ).to_numpy(
                dtype=np.int64
            ),
            f"A0/A1 {column}",
        )

    for column in case_bool_columns:
        assert_exact(
            a0_case[
                column
            ].astype(bool).to_numpy(),
            a1_case[
                column
            ].astype(bool).to_numpy(),
            f"A0/A1 {column}",
        )

    return True


def rebuild_overall_summary(
    *,
    time_frame: pd.DataFrame,
    case_frame: pd.DataFrame,
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []

    for variant in S.VARIANTS:
        times = time_frame[
            time_frame[
                "variant_id"
            ].eq(
                variant.variant_id
            )
        ]
        cases = case_frame[
            case_frame[
                "variant_id"
            ].eq(
                variant.variant_id
            )
        ]

        core_cases = cases[
            cases[
                "pilot_case_type"
            ].eq(
                "core_level_shift"
            )
        ]
        boundary_cases = cases[
            cases[
                "pilot_case_type"
            ].eq(
                "boundary_only"
            )
        ]
        clean_cases = cases[
            cases[
                "pilot_case_type"
            ].eq(
                "clean_control"
            )
        ]

        valid = times[
            "evaluation_time_valid"
        ].astype(bool)

        core_times = times[
            times[
                "pilot_case_type"
            ].eq(
                "core_level_shift"
            )
            & times[
                "injection_time_gt"
            ].astype(bool)
        ]

        clean_times = times[
            times[
                "pilot_case_type"
            ].eq(
                "clean_control"
            )
            & valid
        ]

        all_clean = times[
            valid
        ]

        boundary_z01 = int(
            boundary_cases[
                "paired_event_zero_to_one"
            ].sum()
        )
        boundary_clean_negative = int(
            (
                boundary_cases[
                    "paired_event_zero_to_one"
                ]
                + boundary_cases[
                    "paired_event_zero_to_zero"
                ]
            ).sum()
        )

        core_z01 = int(
            core_cases[
                "paired_event_zero_to_one"
            ].sum()
        )
        core_clean_negative = int(
            (
                core_cases[
                    "paired_event_zero_to_one"
                ]
                + core_cases[
                    "paired_event_zero_to_zero"
                ]
            ).sum()
        )

        rows.append(
            {
                "variant_id": variant.variant_id,
                "case_count": int(
                    len(cases)
                ),
                "time_row_count": int(
                    len(times)
                ),
                "evaluable_time_rows": int(
                    valid.sum()
                ),
                "invalid_time_rows": int(
                    (
                        ~valid
                    ).sum()
                ),
                "cases_with_invalid_times": int(
                    cases[
                        "evaluation_invalid_time_count"
                    ].gt(0).sum()
                ),
                "core_event_time_detected": int(
                    core_times[
                        "injected_parcel_prediction"
                    ].astype(bool).sum()
                ),
                "core_event_time_total": int(
                    len(core_times)
                ),
                "core_event_time_detection_rate": safe_ratio(
                    int(
                        core_times[
                            "injected_parcel_prediction"
                        ].astype(bool).sum()
                    ),
                    len(core_times),
                ),
                "core_event_any_detected": int(
                    core_cases[
                        "event_detected_any"
                    ].astype(bool).sum()
                ),
                "core_event_any_detection_rate": safe_ratio(
                    int(
                        core_cases[
                            "event_detected_any"
                        ].astype(bool).sum()
                    ),
                    len(core_cases),
                ),
                "core_event_majority_detected": int(
                    core_cases[
                        "event_detected_majority"
                    ].astype(bool).sum()
                ),
                "core_event_majority_detection_rate": safe_ratio(
                    int(
                        core_cases[
                            "event_detected_majority"
                        ].astype(bool).sum()
                    ),
                    len(core_cases),
                ),
                "core_event_complete_detected": int(
                    core_cases[
                        "event_detected_all"
                    ].astype(bool).sum()
                ),
                "core_event_complete_detection_rate": safe_ratio(
                    int(
                        core_cases[
                            "event_detected_all"
                        ].astype(bool).sum()
                    ),
                    len(core_cases),
                ),
                "core_conditional_new_activation_rate": safe_ratio(
                    core_z01,
                    core_clean_negative,
                ),
                "boundary_incremental_trigger_times": (
                    boundary_z01
                ),
                "boundary_clean_negative_event_times": (
                    boundary_clean_negative
                ),
                "boundary_conditional_incremental_trigger_rate": safe_ratio(
                    boundary_z01,
                    boundary_clean_negative,
                ),
                "boundary_cases_with_incremental_trigger": int(
                    boundary_cases[
                        "paired_event_zero_to_one"
                    ].gt(0).sum()
                ),
                "boundary_event_any_incremental_trigger_rate": safe_ratio(
                    int(
                        boundary_cases[
                            "paired_event_zero_to_one"
                        ].gt(0).sum()
                    ),
                    len(boundary_cases),
                ),
                "clean_control_evaluable_time_rows": int(
                    len(clean_times)
                ),
                "clean_control_alert_times": int(
                    clean_times[
                        "injected_parcel_prediction"
                    ].astype(bool).sum()
                ),
                "clean_control_background_alert_rate": safe_ratio(
                    int(
                        clean_times[
                            "injected_parcel_prediction"
                        ].astype(bool).sum()
                    ),
                    len(clean_times),
                ),
                "clean_control_cases_with_any_alert": int(
                    clean_times.groupby(
                        "case_uid"
                    )[
                        "injected_parcel_prediction"
                    ].any().sum()
                ),
                "clean_control_case_any_alert_rate": safe_ratio(
                    int(
                        clean_times.groupby(
                            "case_uid"
                        )[
                            "injected_parcel_prediction"
                        ].any().sum()
                    ),
                    len(clean_cases),
                ),
                "all_clean_copy_alert_times": int(
                    all_clean[
                        "clean_parcel_prediction"
                    ].astype(bool).sum()
                ),
                "all_clean_copy_background_alert_rate": safe_ratio(
                    int(
                        all_clean[
                            "clean_parcel_prediction"
                        ].astype(bool).sum()
                    ),
                    len(all_clean),
                ),
                "positive_parcel_gt_at_invalid_rows": int(
                    (
                        times[
                            "parcel_time_gt"
                        ].astype(bool)
                        & ~valid
                    ).sum()
                ),
                "injection_gt_at_invalid_rows": int(
                    (
                        times[
                            "injection_time_gt"
                        ].astype(bool)
                        & ~valid
                    ).sum()
                ),
            }
        )

    return pd.DataFrame(rows)


def rebuild_unit_summary(
    *,
    time_frame: pd.DataFrame,
    case_frame: pd.DataFrame,
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []

    for variant in S.VARIANTS:
        variant_time = time_frame[
            time_frame[
                "variant_id"
            ].eq(
                variant.variant_id
            )
        ]
        variant_case = case_frame[
            case_frame[
                "variant_id"
            ].eq(
                variant.variant_id
            )
        ]

        for year, region in UNITS:
            unit_name = f"{year}_{region}"
            times = variant_time[
                variant_time[
                    "experiment_id"
                ].astype(str).eq(
                    unit_name
                )
            ]
            cases = variant_case[
                variant_case[
                    "experiment_id"
                ].astype(str).eq(
                    unit_name
                )
            ]

            core_cases = cases[
                cases[
                    "pilot_case_type"
                ].eq(
                    "core_level_shift"
                )
            ]
            boundary_cases = cases[
                cases[
                    "pilot_case_type"
                ].eq(
                    "boundary_only"
                )
            ]
            clean_cases = cases[
                cases[
                    "pilot_case_type"
                ].eq(
                    "clean_control"
                )
            ]

            valid = times[
                "evaluation_time_valid"
            ].astype(bool)

            core_times = times[
                times[
                    "pilot_case_type"
                ].eq(
                    "core_level_shift"
                )
                & times[
                    "injection_time_gt"
                ].astype(bool)
            ]

            clean_times = times[
                times[
                    "pilot_case_type"
                ].eq(
                    "clean_control"
                )
                & valid
            ]

            boundary_z01 = int(
                boundary_cases[
                    "paired_event_zero_to_one"
                ].sum()
            )
            boundary_clean_negative = int(
                (
                    boundary_cases[
                        "paired_event_zero_to_one"
                    ]
                    + boundary_cases[
                        "paired_event_zero_to_zero"
                    ]
                ).sum()
            )

            rows.append(
                {
                    "variant_id": variant.variant_id,
                    "year": year,
                    "region": region,
                    "experiment_id": unit_name,
                    "case_count": int(
                        len(cases)
                    ),
                    "core_case_count": int(
                        len(core_cases)
                    ),
                    "boundary_case_count": int(
                        len(boundary_cases)
                    ),
                    "clean_case_count": int(
                        len(clean_cases)
                    ),
                    "core_event_time_detection_rate": safe_ratio(
                        int(
                            core_times[
                                "injected_parcel_prediction"
                            ].astype(bool).sum()
                        ),
                        len(core_times),
                    ),
                    "core_event_any_detected": int(
                        core_cases[
                            "event_detected_any"
                        ].astype(bool).sum()
                    ),
                    "core_event_majority_detected": int(
                        core_cases[
                            "event_detected_majority"
                        ].astype(bool).sum()
                    ),
                    "boundary_conditional_incremental_trigger_rate": safe_ratio(
                        boundary_z01,
                        boundary_clean_negative,
                    ),
                    "clean_control_background_alert_rate": safe_ratio(
                        int(
                            clean_times[
                                "injected_parcel_prediction"
                            ].astype(bool).sum()
                        ),
                        len(clean_times),
                    ),
                    "evaluable_time_rows": int(
                        valid.sum()
                    ),
                    "invalid_time_rows": int(
                        (
                            ~valid
                        ).sum()
                    ),
                }
            )

    return pd.DataFrame(rows)


def compare_summaries(
    recomputed: pd.DataFrame,
    original: pd.DataFrame,
    keys: list[str],
) -> float:
    left = recomputed.sort_values(keys).reset_index(drop=True)
    right = original.sort_values(keys).reset_index(drop=True)
    maximum = 0.0

    for column in left.columns:
        if column not in right.columns:
            continue

        if column in keys:
            if not left[column].astype(str).equals(
                right[column].astype(str)
            ):
                raise AssertionError(
                    f"Summary key differs: {column}"
                )
            continue

        left_numeric = pd.to_numeric(
            left[column],
            errors="coerce",
        )
        right_numeric = pd.to_numeric(
            right[column],
            errors="coerce",
        )

        if (
            left_numeric.notna().any()
            or right_numeric.notna().any()
        ):
            maximum = max(
                maximum,
                assert_close(
                    left_numeric.to_numpy(dtype=np.float64),
                    right_numeric.to_numpy(dtype=np.float64),
                    f"summary {column}",
                ),
            )

    return maximum


def main() -> None:
    print("=" * 120)
    print(
        "STAGE 18B — COMPONENT-ABLATION INDEPENDENT AUDIT"
    )
    print("=" * 120)
    print(f"Project root : {ROOT}")
    print(f"Result dir   : {RESULT_DIR}")
    print(f"Audit dir    : {AUDIT_DIR}")
    print(f"Variants     : {[v.variant_id for v in S.VARIANTS]}")
    print(
        "A0/A1 check : normalized-value comparison "
        "(dtype-independent)"
    )
    print(
        "Boolean read : strict bool/0/1/text normalization"
    )
    print("=" * 120)

    if sha256_file(FORMAL_RUNNER_PATH) != FORMAL_RUNNER_SHA256:
        raise AssertionError(
            "Frozen Stage-16b runner hash changed."
        )

    run_manifest = load_json(RUN_MANIFEST_PATH)
    benchmark_audit = load_json(BENCHMARK_AUDIT_PATH)
    formal_audit = load_json(FORMAL_AUDIT_PATH)

    for label, audit in (
        ("Stage-18a manifest", run_manifest),
        ("benchmark audit", benchmark_audit),
        ("formal audit", formal_audit),
    ):
        if audit.get("status") != "passed":
            raise AssertionError(f"{label} did not pass.")

    for key, path in {
        "combined_time": TIME_PATH,
        "combined_case": CASE_PATH,
        "overall_summary": SUMMARY_PATH,
        "unit_summary": UNIT_SUMMARY_PATH,
    }.items():
        if sha256_file(path) != run_manifest[
            "output_hashes"
        ][key]:
            raise AssertionError(
                f"Stage-18a hash mismatch: {key}"
            )

    outputs = (
        DETAIL_NPY,
        DETAIL_CSV,
        FAIL_NPY,
        FAIL_CSV,
        SUMMARY_NPY,
        SUMMARY_CSV,
        UNIT_NPY,
        UNIT_CSV,
        STRUCT_NPY,
        STRUCT_CSV,
        AUDIT_JSON,
    )
    existing = [path for path in outputs if path.exists()]

    if existing and not FORCE_FINAL:
        raise FileExistsError(
            "Stage-18b final outputs already exist. "
            "Move only these combined files before rebuilding:\n"
            + "\n".join(str(path) for path in existing)
        )

    if FORCE_FINAL:
        for path in existing:
            path.unlink()

    case_index = read_table(CASE_INDEX_PATH)
    combined_time = read_table(TIME_PATH)
    combined_case = read_table(CASE_PATH)
    original_summary = read_table(SUMMARY_PATH)
    original_unit = read_table(UNIT_SUMMARY_PATH)

    boolean_normalization_audit = {
        "combined_time": normalize_boolean_columns(
            combined_time,
            TIME_BOOLEAN_COLUMNS,
            frame_label="combined_time",
        ),
        "combined_case": normalize_boolean_columns(
            combined_case,
            CASE_BOOLEAN_COLUMNS,
            frame_label="combined_case",
        ),
    }

    print(
        "Boolean fields: strict normalization completed "
        "(bool/0/1/text true-false supported)"
    )

    if len(case_index) != EXPECTED_CASES:
        raise AssertionError("Case index count differs.")
    if len(combined_time) != EXPECTED_TIME_ROWS:
        raise AssertionError("Combined time count differs.")
    if len(combined_case) != EXPECTED_CASE_ROWS:
        raise AssertionError("Combined case count differs.")

    if len(
        list(S.MASK_ROOT.glob("*/*/*.npz"))
    ) != EXPECTED_NEW_MASKS:
        raise AssertionError("New mask count differs.")

    formal_equal = formal_a0_equal(
        combined_time,
        combined_case,
    )
    a0a1_equal = a0_a1_equal(
        combined_time,
        combined_case,
    )

    if not formal_equal:
        raise AssertionError(
            "A0 is not exactly equal to formal Stage-16b."
        )
    if not a0a1_equal:
        raise AssertionError(
            "A0/A1 parcel-level results differ."
        )

    AUDIT_DIR.mkdir(parents=True, exist_ok=True)
    UNIT_ROOT.mkdir(parents=True, exist_ok=True)

    time_hash = sha256_file(TIME_PATH)
    case_hash = sha256_file(CASE_PATH)
    index_hash = sha256_file(CASE_INDEX_PATH)

    detail_parts = []
    unit_manifests = []

    for year, region in UNITS:
        unit_name = f"{year}_{region}"
        paths = unit_paths(unit_name)

        if checkpoint_valid(
            unit_name=unit_name,
            time_hash=time_hash,
            case_hash=case_hash,
            index_hash=index_hash,
        ):
            detail = read_table(paths["detail"])
            manifest = load_json(paths["manifest"])
            print(
                f"[{unit_name}] valid independent-audit "
                "checkpoint reused."
            )
        else:
            detail, manifest = audit_unit(
                year=year,
                region=region,
                case_index=case_index,
                combined_time=combined_time,
                combined_case=combined_case,
                time_hash=time_hash,
                case_hash=case_hash,
                index_hash=index_hash,
            )
            print(
                f"[{unit_name}] COMPONENT-ABLATION "
                f"INDEPENDENT AUDIT {manifest['status'].upper()}"
            )

        detail_parts.append(detail)
        unit_manifests.append(manifest)

    detail_all = pd.concat(
        detail_parts,
        ignore_index=True,
    ).sort_values(
        [
            "variant_id",
            "experiment_id",
            "pilot_case_type",
            "case_uid",
        ]
    ).reset_index(drop=True)

    if len(detail_all) != EXPECTED_DETAIL_ROWS:
        raise AssertionError("Audit detail count differs.")

    failures = detail_all[
        ~detail_all["passed"].astype(bool)
    ].copy().reset_index(drop=True)

    recomputed_summary = rebuild_overall_summary(
        time_frame=combined_time,
        case_frame=combined_case,
    )
    recomputed_unit = rebuild_unit_summary(
        time_frame=combined_time,
        case_frame=combined_case,
    )

    summary_difference = compare_summaries(
        recomputed_summary,
        original_summary,
        ["variant_id"],
    )
    unit_difference = compare_summaries(
        recomputed_unit,
        original_unit,
        ["variant_id", "experiment_id"],
    )

    positive_gt_valid = bool(
        recomputed_summary[
            "positive_parcel_gt_at_invalid_rows"
        ].eq(0).all()
        and recomputed_summary[
            "injection_gt_at_invalid_rows"
        ].eq(0).all()
    )

    structural = pd.DataFrame(
        [
            {
                "check_id": "S01",
                "check_name": "formal_A0_exact_equality",
                "passed": formal_equal,
            },
            {
                "check_id": "S02",
                "check_name": "A0_A1_parcel_exact_equality",
                "passed": a0a1_equal,
            },
            {
                "check_id": "S03",
                "check_name": "positive_GT_at_invalid_rows_zero",
                "passed": positive_gt_valid,
            },
            {
                "check_id": "S04",
                "check_name": "all_variant_case_audits_pass",
                "passed": failures.empty,
            },
        ]
    )

    save_table(detail_all, DETAIL_NPY, DETAIL_CSV)
    save_table(failures, FAIL_NPY, FAIL_CSV)
    save_table(recomputed_summary, SUMMARY_NPY, SUMMARY_CSV)
    save_table(recomputed_unit, UNIT_NPY, UNIT_CSV)
    save_table(structural, STRUCT_NPY, STRUCT_CSV)

    status = (
        "passed"
        if (
            failures.empty
            and structural["passed"].astype(bool).all()
        )
        else "failed"
    )

    maximum_differences = {}

    for column in (
        "maximum_reference_difference",
        "maximum_mask_difference",
        "maximum_time_difference",
        "maximum_case_difference",
    ):
        value = pd.to_numeric(
            detail_all[column],
            errors="coerce",
        ).max()
        maximum_differences[column] = (
            float(value)
            if np.isfinite(value)
            else np.nan
        )

    payload = {
        "status": status,
        "created_at": datetime.now().isoformat(
            timespec="seconds"
        ),
        "project_root": str(ROOT),
        "result_directory": str(RESULT_DIR),
        "audit_directory": str(AUDIT_DIR),
        "variants": [
            variant.variant_id
            for variant in S.VARIANTS
        ],
        "input_hashes": {
            "stage18a_script": sha256_file(STAGE18A_PATH),
            "formal_runner": sha256_file(FORMAL_RUNNER_PATH),
            "case_index": index_hash,
            "combined_time": time_hash,
            "combined_case": case_hash,
            "stage18a_manifest": sha256_file(
                RUN_MANIFEST_PATH
            ),
        },
        "counts": {
            "unique_cases": int(
                case_index["case_uid"].nunique()
            ),
            "variants": int(
                detail_all["variant_id"].nunique()
            ),
            "audited_variant_case_rows": len(detail_all),
            "passed_variant_case_rows": int(
                detail_all["passed"].sum()
            ),
            "failed_variant_case_rows": len(failures),
            "prediction_masks_audited": len(detail_all),
            "combined_time_rows": len(combined_time),
            "overall_summary_rows": len(
                recomputed_summary
            ),
            "unit_summary_rows": len(recomputed_unit),
        },
        "maximum_differences": {
            **maximum_differences,
            "overall_summary": summary_difference,
            "unit_summary": unit_difference,
        },
        "boolean_normalization": (
            boolean_normalization_audit
        ),
        "verification": {
            "benchmark_regenerated": False,
            "detector_rerun_in_audit": False,
            "formal_A0_exactly_reused": formal_equal,
            "A0_A1_parcel_results_exactly_equal": (
                a0a1_equal
            ),
            "serialized_boolean_fields_strictly_normalized": True,
            "meanstd_reference_from_original_stage4": True,
            "all_positive_gt_valid": positive_gt_valid,
            "all_variant_case_audits_pass": failures.empty,
        },
        "unit_manifests": unit_manifests,
        "output_hashes": {
            "detail": sha256_file(DETAIL_NPY),
            "failures": sha256_file(FAIL_NPY),
            "overall_summary": sha256_file(SUMMARY_NPY),
            "unit_summary": sha256_file(UNIT_NPY),
            "structural_checks": sha256_file(STRUCT_NPY),
        },
        "next_required_step": (
            "Freeze component contributions, calculate paired "
            "comparisons and generate manuscript tables and figures."
            if status == "passed"
            else (
                "Resolve every audit failure before interpreting "
                "component contributions."
            )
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
    print(
        "STAGE 18B COMPONENT-ABLATION INDEPENDENT AUDIT "
        f"{status.upper()}"
    )
    print("=" * 120)
    print(
        f"Audited unique cases        : "
        f"{case_index['case_uid'].nunique():,}"
    )
    print(
        f"Audited variants            : "
        f"{detail_all['variant_id'].nunique():,}"
    )
    print(
        f"Audited variant-case rows   : "
        f"{len(detail_all):,}"
    )
    print(
        f"Prediction masks audited    : "
        f"{len(detail_all):,}"
    )
    print(
        f"Passed variant-case rows    : "
        f"{int(detail_all['passed'].sum()):,}"
    )
    print(
        f"Failed variant-case rows    : "
        f"{len(failures):,}"
    )
    print(
        f"Formal A0 exact equality    : {formal_equal}"
    )
    print(
        f"A0/A1 parcel exact equality : {a0a1_equal}"
    )
    print(
        f"Overall summary max diff    : "
        f"{summary_difference}"
    )
    print(
        f"Unit summary max diff       : "
        f"{unit_difference}"
    )
    print(f"Failure table               : {FAIL_NPY}")
    print(f"Audit JSON                  : {AUDIT_JSON}")

    if not failures.empty:
        print("\nFAILURE PREVIEW")
        print(
            failures[
                [
                    "experiment_id",
                    "variant_id",
                    "case_uid",
                    "pilot_case_type",
                    "errors",
                ]
            ].head(30).to_string(index=False)
        )

    if status != "passed":
        raise RuntimeError(
            "Stage-18b independent audit failed. "
            "Do not interpret component ablation."
        )


if __name__ == "__main__":
    main()
