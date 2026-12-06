# -*- coding: utf-8 -*-
"""Stage 18a: run the complete component ablation on the frozen benchmark.

The 576-case semisynthetic benchmark is already frozen and independently
audited. This stage does not regenerate benchmark membership, references,
injections or ground truth.

Ablation configurations
-----------------------
A0_full
    Frozen formal BA-PRPAD:
    robust crop leave-one-out median/MAD reference,
    center weight 1.0, boundary weight 1.5,
    center-pixel anomaly-fraction vote >= tau.
    The passed Stage-16b result is reused exactly.

A1_no_boundary_weight
    Only boundary weighting is removed:
    robust reference, all pixel weights 1.0,
    center-pixel anomaly-fraction vote >= tau.

A2_all_pixel_vote
    Only the center-only parcel vote is removed:
    robust reference, center weight 1.0, boundary weight 1.5,
    all-pixel anomaly-fraction vote >= tau.

A3_no_boundary_awareness
    Boundary awareness is removed jointly:
    robust reference, all pixel weights 1.0,
    all-pixel anomaly-fraction vote >= tau.

A4_meanstd_reference
    Only robust reference statistics are replaced:
    same-crop leave-one-out mean/std reference constructed from the original
    unmodified Stage-4 center population,
    center weight 1.0, boundary weight 1.5,
    center-pixel anomaly-fraction vote >= tau.

A5_direct_center_curve
    Pixel-to-parcel voting is removed:
    robust reference and the full weighted pixel response are retained for
    diagnostics, but parcel-time prediction is made directly from the target
    center-median curve:
        abs(center_curve - reference_median) > K * reference_sigma.

Fixed settings
--------------
K = 2.0
tau = 0.40 where a fraction vote is used
minimum valid same-crop references = 10
benchmark membership = frozen 576 cases
injection settings and event windows = frozen Stage-15e files

Leakage control
---------------
All reference statistics are derived from the original unmodified Stage-4
year-region population. Generated clean/injected copies are never included in
reference construction.

Resume behavior
---------------
Each year-region unit is checkpointed independently. Passed unit checkpoints
are reused. Incomplete unit directories are archived before rebuilding.

Outputs
-------
output_npy_v1/18_component_ablation_v1/
    unit_runs/<year_region>/
    prediction_masks/<year_region>/<variant>/
    component_ablation_full_time_predictions.npy/.csv
    component_ablation_full_case_diagnostics.npy/.csv
    component_ablation_overall_summary.npy/.csv
    component_ablation_unit_summary.npy/.csv
    component_ablation_run_manifest.json

This stage includes run-integrity checks. A separate Stage-18b script will
independently recompute every ablation result before interpretation.
"""

from __future__ import annotations

import gc
import hashlib
import json
import shutil
import warnings
from dataclasses import dataclass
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

EXPECTED_CASES = 576
EXPECTED_CASES_PER_UNIT = 96
EXPECTED_TIME_ROWS_PER_VARIANT = 21333
EXPECTED_CASES_PER_TYPE = 192

UNITS = (
    ("2019", "TCG"),
    ("2019", "TCF"),
    ("2019", "TDG"),
    ("2020", "TCG"),
    ("2020", "TCF"),
    ("2020", "TDG"),
)

CASE_TYPES = (
    "core_level_shift",
    "boundary_only",
    "clean_control",
)

FORMAL_RUNNER_FILENAME = (
    "16b_run_ba_prpad_full_benchmark_"
    "FIXED_INVALID_REFERENCE_TIMES.py"
)
FORMAL_RUNNER_SHA256 = (
    "e6a316eacb7a46361d0ea9f8f7a7c30e"
    "117eafabc801b5010dd159166f0c43a5"
)

FORCE_FINAL = False
FORCE_UNITS: set[str] = set()

EPS = 1e-12
TABLE_ATOL = 1e-12
TABLE_RTOL = 1e-12


@dataclass(frozen=True)
class Variant:
    variant_id: str
    variant_name: str
    reference_mode: str
    weight_mode: str
    parcel_vote_mode: str
    reuses_formal_result: bool
    changed_component: str


VARIANTS = (
    Variant(
        variant_id="A0_full",
        variant_name="Full BA-PRPAD",
        reference_mode="robust_median_mad",
        weight_mode="center1_boundary1p5",
        parcel_vote_mode="center_fraction_tau",
        reuses_formal_result=True,
        changed_component="none",
    ),
    Variant(
        variant_id="A1_no_boundary_weight",
        variant_name="No boundary weight",
        reference_mode="robust_median_mad",
        weight_mode="uniform1",
        parcel_vote_mode="center_fraction_tau",
        reuses_formal_result=False,
        changed_component="boundary_weight",
    ),
    Variant(
        variant_id="A2_all_pixel_vote",
        variant_name="All-pixel vote",
        reference_mode="robust_median_mad",
        weight_mode="center1_boundary1p5",
        parcel_vote_mode="all_fraction_tau",
        reuses_formal_result=False,
        changed_component="center_only_vote",
    ),
    Variant(
        variant_id="A3_no_boundary_awareness",
        variant_name="No boundary awareness",
        reference_mode="robust_median_mad",
        weight_mode="uniform1",
        parcel_vote_mode="all_fraction_tau",
        reuses_formal_result=False,
        changed_component=(
            "boundary_weight_and_center_only_vote"
        ),
    ),
    Variant(
        variant_id="A4_meanstd_reference",
        variant_name="Mean/std reference",
        reference_mode="leave_one_out_crop_mean_std",
        weight_mode="center1_boundary1p5",
        parcel_vote_mode="center_fraction_tau",
        reuses_formal_result=False,
        changed_component="robust_reference",
    ),
    Variant(
        variant_id="A5_direct_center_curve",
        variant_name="Direct center-curve decision",
        reference_mode="robust_median_mad",
        weight_mode="center1_boundary1p5",
        parcel_vote_mode="direct_center_curve",
        reuses_formal_result=False,
        changed_component="pixel_to_parcel_voting",
    ),
)

VARIANT_BY_ID = {
    variant.variant_id: variant
    for variant in VARIANTS
}

NEW_VARIANTS = tuple(
    variant
    for variant in VARIANTS
    if not variant.reuses_formal_result
)

EXPECTED_VARIANT_COUNT = len(VARIANTS)
EXPECTED_TOTAL_CASE_ROWS = (
    EXPECTED_CASES
    * EXPECTED_VARIANT_COUNT
)
EXPECTED_TOTAL_TIME_ROWS = (
    EXPECTED_TIME_ROWS_PER_VARIANT
    * EXPECTED_VARIANT_COUNT
)
EXPECTED_NEW_MASKS = (
    EXPECTED_CASES
    * len(NEW_VARIANTS)
)


def resolve_project_root() -> Path:
    here = Path(__file__).resolve()

    for candidate in (
        here.parent,
        here.parents[1],
    ):
        if (
            (candidate / "output_npy_v1").exists()
            and (candidate / "npy_table_io.py").exists()
        ):
            return candidate

    raise FileNotFoundError(
        "Could not locate the project root."
    )


PROJECT_ROOT = resolve_project_root()
OUTPUT_ROOT = PROJECT_ROOT / "output_npy_v1"

FORMAL_RUNNER_PATH = (
    PROJECT_ROOT
    / FORMAL_RUNNER_FILENAME
)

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
BENCHMARK_AUDIT_PATH = (
    BENCHMARK_DIR
    / "independent_audit_full_v1"
    / "full_benchmark_independent_audit.json"
)

FORMAL_ROOT = (
    OUTPUT_ROOT
    / "16_full_benchmark_results_v1"
    / "full_benchmark_five_methods"
)
FORMAL_DIR = (
    FORMAL_ROOT
    / "ba_prpad_k2p0_tau0p4_bw1p5"
)
FORMAL_TIME_PATH = (
    FORMAL_DIR
    / "ba_prpad_full_time_predictions.npy"
)
FORMAL_CASE_PATH = (
    FORMAL_DIR
    / "ba_prpad_full_case_summary.npy"
)
FORMAL_AUDIT_PATH = (
    FORMAL_DIR
    / "ba_prpad_full_run_audit.json"
)

K_FREEZE_AUDIT_PATH = (
    OUTPUT_ROOT
    / "17_k_sensitivity_v1"
    / "final_freeze_v1"
    / "k_sensitivity_final_freeze_audit.json"
)

RESULT_DIR = (
    OUTPUT_ROOT
    / "18_component_ablation_v1"
)
UNIT_ROOT = RESULT_DIR / "unit_runs"
MASK_ROOT = RESULT_DIR / "prediction_masks"
INCOMPLETE_ROOT = (
    RESULT_DIR
    / "_incomplete_unit_runs"
)

TIME_NPY = (
    RESULT_DIR
    / "component_ablation_full_time_predictions.npy"
)
TIME_CSV = (
    RESULT_DIR
    / "component_ablation_full_time_predictions.csv"
)

CASE_NPY = (
    RESULT_DIR
    / "component_ablation_full_case_diagnostics.npy"
)
CASE_CSV = (
    RESULT_DIR
    / "component_ablation_full_case_diagnostics.csv"
)

SUMMARY_NPY = (
    RESULT_DIR
    / "component_ablation_overall_summary.npy"
)
SUMMARY_CSV = (
    RESULT_DIR
    / "component_ablation_overall_summary.csv"
)

UNIT_SUMMARY_NPY = (
    RESULT_DIR
    / "component_ablation_unit_summary.npy"
)
UNIT_SUMMARY_CSV = (
    RESULT_DIR
    / "component_ablation_unit_summary.csv"
)

MANIFEST_JSON = (
    RESULT_DIR
    / "component_ablation_run_manifest.json"
)


def require_path(path: Path) -> None:
    if not path.exists():
        raise FileNotFoundError(path)


def require_columns(
    frame: pd.DataFrame,
    required: set[str],
    label: str,
) -> None:
    missing = sorted(
        required - set(frame.columns)
    )

    if missing:
        raise KeyError(
            f"{label} missing columns: {missing}"
        )


def sha256_file(
    path: Path,
    chunk_size: int = 1024 * 1024,
) -> str:
    digest = hashlib.sha256()

    with path.open("rb") as handle:
        while True:
            block = handle.read(chunk_size)

            if not block:
                break

            digest.update(block)

    return digest.hexdigest()


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(
        path.read_text(encoding="utf-8")
    )


def save_table(
    frame: pd.DataFrame,
    npy_path: Path,
    csv_path: Path,
) -> None:
    save_dataframe_npy(
        frame,
        npy_path,
    )
    frame.to_csv(
        csv_path,
        index=False,
        encoding="utf-8-sig",
    )


def scalar(
    data: np.lib.npyio.NpzFile,
    key: str,
) -> Any:
    return np.asarray(
        data[key]
    ).item()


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
    numerator = np.asarray(
        numerator,
        dtype=np.float64,
    )
    denominator = np.asarray(
        denominator,
        dtype=np.float64,
    )

    output = np.full(
        np.broadcast_shapes(
            numerator.shape,
            denominator.shape,
        ),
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


def nanmedian_axis0(
    values: np.ndarray,
) -> np.ndarray:
    with warnings.catch_warnings():
        warnings.simplefilter(
            "ignore",
            category=RuntimeWarning,
        )
        return np.nanmedian(
            values,
            axis=0,
        )


def nanmean_axis0(
    values: np.ndarray,
) -> np.ndarray:
    with warnings.catch_warnings():
        warnings.simplefilter(
            "ignore",
            category=RuntimeWarning,
        )
        return np.nanmean(
            values,
            axis=0,
        )


def nanstd_sample_axis0(
    values: np.ndarray,
) -> np.ndarray:
    values = np.asarray(
        values,
        dtype=np.float64,
    )

    valid_count = np.isfinite(
        values
    ).sum(
        axis=0
    )

    output = np.full(
        values.shape[1],
        np.nan,
        dtype=np.float64,
    )

    for index in range(
        values.shape[1]
    ):
        valid = values[
            np.isfinite(
                values[
                    :,
                    index,
                ]
            ),
            index,
        ]

        if valid.size >= 2:
            output[index] = float(
                np.std(
                    valid,
                    ddof=1,
                )
            )
        elif valid.size == 1:
            output[index] = 0.0

    return output


def longest_true_run(
    values: np.ndarray,
) -> int:
    best = 0
    current = 0

    for value in np.asarray(
        values,
        dtype=bool,
    ):
        if value:
            current += 1
            best = max(
                best,
                current,
            )
        else:
            current = 0

    return best


def binary_metrics(
    truth: np.ndarray,
    prediction: np.ndarray,
) -> dict[str, float | int]:
    truth = np.asarray(
        truth,
        dtype=bool,
    )
    prediction = np.asarray(
        prediction,
        dtype=bool,
    )

    if truth.shape != prediction.shape:
        raise AssertionError(
            "Truth/prediction shapes differ."
        )

    tp = int(
        np.sum(
            truth
            & prediction
        )
    )
    fp = int(
        np.sum(
            ~truth
            & prediction
        )
    )
    fn = int(
        np.sum(
            truth
            & ~prediction
        )
    )
    tn = int(
        np.sum(
            ~truth
            & ~prediction
        )
    )

    precision = safe_ratio(
        tp,
        tp + fp,
    )
    recall = safe_ratio(
        tp,
        tp + fn,
    )

    f1 = (
        safe_ratio(
            2.0
            * precision
            * recall,
            precision
            + recall,
        )
        if (
            np.isfinite(
                precision
            )
            and np.isfinite(
                recall
            )
        )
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


def normalize_year(
    value: Any,
) -> str:
    text = str(
        value
    )

    if text.endswith(
        ".0"
    ):
        text = text[
            :-2
        ]

    return text


def safe_variant_mask_filename(
    case_uid: str,
    variant_id: str,
) -> str:
    token = hashlib.sha256(
        (
            variant_id
            + "::"
            + case_uid
        ).encode(
            "utf-8"
        )
    ).hexdigest()[
        :24
    ]

    return (
        f"{variant_id}_{token}.npz"
    )


def variant_metadata(
    variant: Variant,
) -> dict[str, Any]:
    return {
        "variant_id": (
            variant.variant_id
        ),
        "variant_name": (
            variant.variant_name
        ),
        "changed_component": (
            variant.changed_component
        ),
        "reference_mode": (
            variant.reference_mode
        ),
        "weight_mode": (
            variant.weight_mode
        ),
        "parcel_vote_mode": (
            variant.parcel_vote_mode
        ),
        "reuses_formal_result": bool(
            variant.reuses_formal_result
        ),
        "k": K,
        "tau": (
            TAU
            if variant.parcel_vote_mode
            != "direct_center_curve"
            else np.nan
        ),
        "center_weight": (
            CENTER_WEIGHT
        ),
        "boundary_weight": (
            (
                BOUNDARY_WEIGHT
                if variant.weight_mode
                == "center1_boundary1p5"
                else 1.0
            )
        ),
        "minimum_reference_valid_count": (
            MIN_REFERENCE_VALID_COUNT
        ),
    }


def unit_paths(
    unit_name: str,
) -> dict[str, Path]:
    directory = (
        UNIT_ROOT
        / unit_name
    )

    return {
        "dir": directory,
        "time": (
            directory
            / "component_ablation_unit_time.npy"
        ),
        "case": (
            directory
            / "component_ablation_unit_case.npy"
        ),
        "audit": (
            directory
            / "component_ablation_unit_audit.npy"
        ),
        "manifest": (
            directory
            / "component_ablation_unit_manifest.json"
        ),
        "mask_dir": (
            MASK_ROOT
            / unit_name
        ),
    }


def archive_incomplete_path(
    path: Path,
    *,
    category: str,
) -> None:
    if not path.exists():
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
        / f"{category}_{path.name}_{stamp}"
    )

    shutil.move(
        str(path),
        str(destination),
    )


def checkpoint_is_valid(
    *,
    unit_name: str,
    case_index_sha256: str,
    benchmark_audit_sha256: str,
    formal_audit_sha256: str,
) -> bool:
    if unit_name in FORCE_UNITS:
        return False

    paths = unit_paths(
        unit_name
    )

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
            paths[
                "manifest"
            ]
        )

        if manifest.get(
            "status"
        ) != "passed":
            return False

        if manifest.get(
            "unit"
        ) != unit_name:
            return False

        if manifest.get(
            "case_index_sha256"
        ) != case_index_sha256:
            return False

        if manifest.get(
            "benchmark_audit_sha256"
        ) != benchmark_audit_sha256:
            return False

        if manifest.get(
            "formal_audit_sha256"
        ) != formal_audit_sha256:
            return False

        time_frame = read_table(
            paths[
                "time"
            ]
        )
        case_frame = read_table(
            paths[
                "case"
            ]
        )
        audit_frame = read_table(
            paths[
                "audit"
            ]
        )

        if len(
            case_frame
        ) != (
            EXPECTED_CASES_PER_UNIT
            * EXPECTED_VARIANT_COUNT
        ):
            return False

        if len(
            time_frame
        ) != int(
            case_frame[
                "time_count"
            ].sum()
        ):
            return False

        if len(
            audit_frame
        ) != (
            EXPECTED_CASES_PER_UNIT
            * EXPECTED_VARIANT_COUNT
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
                paths[
                    key
                ]
            ) != manifest.get(
                "output_hashes",
                {},
            ).get(
                key
            ):
                return False

        expected_new_masks = (
            EXPECTED_CASES_PER_UNIT
            * len(
                NEW_VARIANTS
            )
        )

        actual_new_masks = int(
            len(
                list(
                    paths[
                        "mask_dir"
                    ].glob(
                        "*/*.npz"
                    )
                )
            )
        )

        if actual_new_masks != (
            expected_new_masks
        ):
            return False

        if not case_frame[
            "prediction_mask_path"
        ].map(
            lambda value: Path(
                str(value)
            ).exists()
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
    paths = unit_paths(
        unit_name
    )

    return (
        read_table(
            paths[
                "time"
            ]
        ),
        read_table(
            paths[
                "case"
            ]
        ),
        read_table(
            paths[
                "audit"
            ]
        ),
        load_json(
            paths[
                "manifest"
            ]
        ),
    )


def load_case_arrays(
    row: pd.Series,
) -> dict[str, Any]:
    clean_path = Path(
        str(
            row[
                "clean_case_path"
            ]
        )
    )
    reference_path = Path(
        str(
            row[
                "reference_path"
            ]
        )
    )
    injected_path = Path(
        str(
            row[
                "injected_case_path"
            ]
        )
    )

    for path in (
        clean_path,
        reference_path,
        injected_path,
    ):
        require_path(
            path
        )

    if sha256_file(
        clean_path
    ) != str(
        row[
            "clean_case_sha256"
        ]
    ):
        raise AssertionError(
            "Clean case hash mismatch."
        )

    if sha256_file(
        reference_path
    ) != str(
        row[
            "reference_sha256"
        ]
    ):
        raise AssertionError(
            "Reference hash mismatch."
        )

    if sha256_file(
        injected_path
    ) != str(
        row[
            "injected_case_sha256"
        ]
    ):
        raise AssertionError(
            "Injected case hash mismatch."
        )

    with np.load(
        clean_path,
        allow_pickle=False,
    ) as clean:
        ndvi_clean = np.asarray(
            clean[
                "ndvi_clean"
            ],
            dtype=np.float64,
        )
        valid_mask = np.asarray(
            clean[
                "valid_mask"
            ],
            dtype=bool,
        )
        center_mask = np.asarray(
            clean[
                "center_mask"
            ],
            dtype=bool,
        )
        boundary_mask = np.asarray(
            clean[
                "boundary_mask"
            ],
            dtype=bool,
        )
        time_columns = [
            str(value)
            for value in np.asarray(
                clean[
                    "time_columns"
                ]
            ).tolist()
        ]

        clean_case_uid = str(
            scalar(
                clean,
                "case_uid",
            )
        )

    with np.load(
        reference_path,
        allow_pickle=False,
    ) as reference:
        robust_location = np.asarray(
            reference[
                "reference_median"
            ],
            dtype=np.float64,
        )
        robust_scale = np.asarray(
            reference[
                "reference_sigma_raw"
            ],
            dtype=np.float64,
        )
        robust_count = np.asarray(
            reference[
                "reference_valid_count"
            ],
            dtype=np.int32,
        )
        clean_center_curve_saved = np.asarray(
            reference[
                "target_clean_center_curve"
            ],
            dtype=np.float64,
        )

        reference_case_uid = str(
            scalar(
                reference,
                "case_uid",
            )
        )

    with np.load(
        injected_path,
        allow_pickle=False,
    ) as injected:
        ndvi_injected = np.asarray(
            injected[
                "ndvi_injected"
            ],
            dtype=np.float64,
        )
        injected_valid_mask = np.asarray(
            injected[
                "valid_mask"
            ],
            dtype=bool,
        )
        injected_center_mask = np.asarray(
            injected[
                "center_mask"
            ],
            dtype=bool,
        )
        injected_boundary_mask = np.asarray(
            injected[
                "boundary_mask"
            ],
            dtype=bool,
        )
        injection_time_gt = np.asarray(
            injected[
                "injection_time_gt"
            ],
            dtype=bool,
        )
        parcel_time_gt = np.asarray(
            injected[
                "parcel_time_gt"
            ],
            dtype=bool,
        )
        phenological_pixel_gt = np.asarray(
            injected[
                "phenological_pixel_gt"
            ],
            dtype=bool,
        )

        injected_case_uid = str(
            scalar(
                injected,
                "case_uid",
            )
        )

    case_uid = str(
        row[
            "case_uid"
        ]
    )

    if not (
        clean_case_uid
        == reference_case_uid
        == injected_case_uid
        == case_uid
    ):
        raise AssertionError(
            "Case UID differs across frozen NPZ files."
        )

    if ndvi_clean.shape != (
        ndvi_injected.shape
    ):
        raise AssertionError(
            "Clean/injected NDVI shapes differ."
        )

    if not np.array_equal(
        valid_mask,
        injected_valid_mask,
    ):
        raise AssertionError(
            "Clean/injected valid masks differ."
        )

    if not np.array_equal(
        center_mask,
        injected_center_mask,
    ):
        raise AssertionError(
            "Clean/injected center masks differ."
        )

    if not np.array_equal(
        boundary_mask,
        injected_boundary_mask,
    ):
        raise AssertionError(
            "Clean/injected boundary masks differ."
        )

    if not np.array_equal(
        valid_mask,
        np.isfinite(
            ndvi_clean
        ),
    ):
        raise AssertionError(
            "Clean valid mask differs from finite NDVI."
        )

    if not np.array_equal(
        valid_mask,
        np.isfinite(
            ndvi_injected
        ),
    ):
        raise AssertionError(
            "Injected valid mask differs from finite NDVI."
        )

    clean_center_curve = (
        nanmedian_axis0(
            ndvi_clean[
                center_mask,
                :,
            ]
        )
    )

    if not np.allclose(
        clean_center_curve,
        clean_center_curve_saved,
        rtol=2e-5,
        atol=2e-5,
        equal_nan=True,
    ):
        raise AssertionError(
            "Clean center curve differs from frozen reference NPZ."
        )

    injected_center_curve = (
        nanmedian_axis0(
            ndvi_injected[
                center_mask,
                :,
            ]
        )
    )

    return {
        "clean_path": clean_path,
        "reference_path": (
            reference_path
        ),
        "injected_path": (
            injected_path
        ),
        "ndvi_clean": (
            ndvi_clean
        ),
        "ndvi_injected": (
            ndvi_injected
        ),
        "valid_mask": (
            valid_mask
        ),
        "center_mask": (
            center_mask
        ),
        "boundary_mask": (
            boundary_mask
        ),
        "time_columns": (
            time_columns
        ),
        "injection_time_gt": (
            injection_time_gt
        ),
        "parcel_time_gt": (
            parcel_time_gt
        ),
        "phenological_pixel_gt": (
            phenological_pixel_gt
        ),
        "robust_location": (
            robust_location
        ),
        "robust_scale": (
            robust_scale
        ),
        "robust_count": (
            robust_count
        ),
        "clean_center_curve": (
            clean_center_curve
        ),
        "injected_center_curve": (
            injected_center_curve
        ),
    }


def build_stage4_crop_groups(
    *,
    unit_name: str,
) -> tuple[
    pd.DataFrame,
    dict[int, pd.DataFrame],
    Path,
]:
    path = (
        OUTPUT_ROOT
        / unit_name
        / "04_parcel_timeseries"
        / "parcel_center_timeseries_median.npy"
    )

    require_path(
        path
    )

    frame = read_table(
        path
    )

    require_columns(
        frame,
        {
            "year",
            "region",
            "file",
            "parcel_id",
            "crop_label",
        },
        f"{unit_name} Stage-4 center",
    )

    duplicate_rows = int(
        frame.duplicated(
            [
                "year",
                "region",
                "file",
                "parcel_id",
            ],
            keep=False,
        ).sum()
    )

    if duplicate_rows:
        raise AssertionError(
            f"{unit_name}: duplicate Stage-4 rows="
            f"{duplicate_rows}"
        )

    crop_numeric = pd.to_numeric(
        frame[
            "crop_label"
        ],
        errors="coerce",
    )

    groups = {
        int(crop_label): group.copy()
        for crop_label, group in frame.groupby(
            crop_numeric,
            sort=False,
        )
        if pd.notna(
            crop_label
        )
    }

    return (
        frame,
        groups,
        path,
    )


def build_meanstd_reference(
    *,
    case_row: pd.Series,
    arrays: dict[str, Any],
    crop_groups: dict[
        int,
        pd.DataFrame,
    ],
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    int,
]:
    crop_label = int(
        case_row[
            "crop_label"
        ]
    )
    file_name = str(
        case_row[
            "file"
        ]
    )
    parcel_id = int(
        case_row[
            "parcel_id"
        ]
    )
    time_columns = list(
        arrays[
            "time_columns"
        ]
    )

    crop_group = crop_groups.get(
        crop_label
    )

    if crop_group is None:
        raise AssertionError(
            f"Missing Stage-4 crop group: "
            f"{crop_label}"
        )

    missing_times = [
        column
        for column in time_columns
        if column not in crop_group.columns
    ]

    if missing_times:
        raise KeyError(
            f"Stage-4 missing selected times: "
            f"{missing_times}"
        )

    reference_group = crop_group[
        ~(
            crop_group[
                "file"
            ].astype(str).eq(
                file_name
            )
            & pd.to_numeric(
                crop_group[
                    "parcel_id"
                ],
                errors="coerce",
            ).eq(
                parcel_id
            )
        )
    ]

    reference_total_count = int(
        len(
            reference_group
        )
    )

    values = reference_group[
        time_columns
    ].to_numpy(
        dtype=np.float64,
        copy=True,
    )

    valid_count = np.isfinite(
        values
    ).sum(
        axis=0
    ).astype(
        np.int32
    )

    location = nanmean_axis0(
        values
    )
    scale = nanstd_sample_axis0(
        values
    )

    return (
        location,
        scale,
        valid_count,
        reference_total_count,
    )


def compute_predictions(
    *,
    ndvi: np.ndarray,
    center_mask: np.ndarray,
    boundary_mask: np.ndarray,
    reference_location: np.ndarray,
    reference_scale: np.ndarray,
    reference_count: np.ndarray,
    variant: Variant,
) -> dict[str, np.ndarray]:
    ndvi = np.asarray(
        ndvi,
        dtype=np.float64,
    )
    center_mask = np.asarray(
        center_mask,
        dtype=bool,
    )
    boundary_mask = np.asarray(
        boundary_mask,
        dtype=bool,
    )
    reference_location = np.asarray(
        reference_location,
        dtype=np.float64,
    )
    reference_scale = np.asarray(
        reference_scale,
        dtype=np.float64,
    )
    reference_count = np.asarray(
        reference_count,
        dtype=np.int32,
    )

    if ndvi.ndim != 2:
        raise AssertionError(
            f"NDVI must be 2-D: {ndvi.shape}"
        )

    pixel_count, time_count = (
        ndvi.shape
    )

    if center_mask.shape != (
        pixel_count,
    ):
        raise AssertionError(
            "Center mask shape differs."
        )

    if boundary_mask.shape != (
        pixel_count,
    ):
        raise AssertionError(
            "Boundary mask shape differs."
        )

    if np.any(
        center_mask
        & boundary_mask
    ):
        raise AssertionError(
            "Center/boundary masks overlap."
        )

    if not np.all(
        center_mask
        | boundary_mask
    ):
        raise AssertionError(
            "Center/boundary masks are not exhaustive."
        )

    for vector, label in (
        (
            reference_location,
            "reference location",
        ),
        (
            reference_scale,
            "reference scale",
        ),
        (
            reference_count,
            "reference count",
        ),
    ):
        if vector.shape != (
            time_count,
        ):
            raise AssertionError(
                f"{label} shape differs."
            )

    reference_time_valid = (
        np.isfinite(
            reference_location
        )
        & np.isfinite(
            reference_scale
        )
        & (
            reference_scale
            > 0
        )
        & (
            reference_count
            >= MIN_REFERENCE_VALID_COUNT
        )
    )

    if not reference_time_valid.any():
        raise AssertionError(
            f"{variant.variant_id}: no valid reference time."
        )

    if variant.weight_mode == (
        "center1_boundary1p5"
    ):
        weights = np.where(
            center_mask,
            CENTER_WEIGHT,
            BOUNDARY_WEIGHT,
        ).astype(
            np.float64
        )

    elif variant.weight_mode == (
        "uniform1"
    ):
        weights = np.ones(
            pixel_count,
            dtype=np.float64,
        )

    else:
        raise ValueError(
            f"Unknown weight mode: "
            f"{variant.weight_mode}"
        )

    valid_observation = (
        np.isfinite(
            ndvi
        )
        & reference_time_valid[
            None,
            :,
        ]
    )

    absolute_deviation = np.abs(
        ndvi
        - reference_location[
            None,
            :,
        ]
    )

    threshold = (
        K
        * reference_scale[
            None,
            :,
        ]
        * weights[
            :,
            None,
        ]
    )

    anomaly_score = np.full_like(
        absolute_deviation,
        np.nan,
        dtype=np.float64,
    )

    np.divide(
        absolute_deviation,
        reference_scale[
            None,
            :,
        ]
        * weights[
            :,
            None,
        ],
        out=anomaly_score,
        where=valid_observation,
    )

    pixel_anomaly = (
        valid_observation
        & (
            absolute_deviation
            > threshold
        )
    )

    center_valid_count = (
        valid_observation[
            center_mask,
            :,
        ].sum(
            axis=0
        ).astype(
            np.int32
        )
    )
    center_anomaly_count = (
        pixel_anomaly[
            center_mask,
            :,
        ].sum(
            axis=0
        ).astype(
            np.int32
        )
    )
    center_anomaly_rate = safe_divide(
        center_anomaly_count,
        center_valid_count,
    )

    boundary_valid_count = (
        valid_observation[
            boundary_mask,
            :,
        ].sum(
            axis=0
        ).astype(
            np.int32
        )
    )
    boundary_anomaly_count = (
        pixel_anomaly[
            boundary_mask,
            :,
        ].sum(
            axis=0
        ).astype(
            np.int32
        )
    )
    boundary_anomaly_rate = safe_divide(
        boundary_anomaly_count,
        boundary_valid_count,
    )

    all_valid_count = (
        valid_observation.sum(
            axis=0
        ).astype(
            np.int32
        )
    )
    all_anomaly_count = (
        pixel_anomaly.sum(
            axis=0
        ).astype(
            np.int32
        )
    )
    all_anomaly_rate = safe_divide(
        all_anomaly_count,
        all_valid_count,
    )

    center_curve = nanmedian_axis0(
        ndvi[
            center_mask,
            :,
        ]
    )

    direct_center_score = np.full(
        time_count,
        np.nan,
        dtype=np.float64,
    )

    direct_center_valid = (
        reference_time_valid
        & np.isfinite(
            center_curve
        )
    )

    np.divide(
        np.abs(
            center_curve
            - reference_location
        ),
        reference_scale,
        out=direct_center_score,
        where=direct_center_valid,
    )

    if variant.parcel_vote_mode == (
        "center_fraction_tau"
    ):
        parcel_prediction_valid = (
            reference_time_valid
            & np.isfinite(
                center_anomaly_rate
            )
        )
        parcel_score = (
            center_anomaly_rate
        )
        parcel_prediction = (
            parcel_prediction_valid
            & (
                center_anomaly_rate
                >= TAU
            )
        )

    elif variant.parcel_vote_mode == (
        "all_fraction_tau"
    ):
        parcel_prediction_valid = (
            reference_time_valid
            & np.isfinite(
                all_anomaly_rate
            )
        )
        parcel_score = (
            all_anomaly_rate
        )
        parcel_prediction = (
            parcel_prediction_valid
            & (
                all_anomaly_rate
                >= TAU
            )
        )

    elif variant.parcel_vote_mode == (
        "direct_center_curve"
    ):
        parcel_prediction_valid = (
            direct_center_valid
        )
        parcel_score = (
            direct_center_score
        )
        parcel_prediction = (
            parcel_prediction_valid
            & (
                direct_center_score
                > K
            )
        )

    else:
        raise ValueError(
            f"Unknown parcel vote mode: "
            f"{variant.parcel_vote_mode}"
        )

    return {
        "reference_time_valid": (
            reference_time_valid
        ),
        "parcel_prediction_valid": (
            parcel_prediction_valid
        ),
        "valid_observation": (
            valid_observation
        ),
        "threshold": (
            threshold
        ),
        "anomaly_score": (
            anomaly_score
        ),
        "pixel_anomaly": (
            pixel_anomaly
        ),
        "center_valid_count": (
            center_valid_count
        ),
        "center_anomaly_count": (
            center_anomaly_count
        ),
        "center_anomaly_rate": (
            center_anomaly_rate
        ),
        "boundary_valid_count": (
            boundary_valid_count
        ),
        "boundary_anomaly_count": (
            boundary_anomaly_count
        ),
        "boundary_anomaly_rate": (
            boundary_anomaly_rate
        ),
        "all_valid_count": (
            all_valid_count
        ),
        "all_anomaly_count": (
            all_anomaly_count
        ),
        "all_anomaly_rate": (
            all_anomaly_rate
        ),
        "center_curve": (
            center_curve
        ),
        "direct_center_score": (
            direct_center_score
        ),
        "parcel_score": (
            parcel_score
        ),
        "parcel_prediction": (
            parcel_prediction
        ),
    }


def save_prediction_mask(
    *,
    output_path: Path,
    variant: Variant,
    case_row: pd.Series,
    arrays: dict[str, Any],
    reference_location: np.ndarray,
    reference_scale: np.ndarray,
    reference_count: np.ndarray,
    clean_result: dict[str, np.ndarray],
    injected_result: dict[str, np.ndarray],
    stage4_source_path: Path,
    stage4_source_sha256: str,
) -> str:
    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    np.savez_compressed(
        output_path,
        variant_id=np.asarray(
            variant.variant_id,
            dtype="U64",
        ),
        variant_name=np.asarray(
            variant.variant_name,
            dtype="U128",
        ),
        changed_component=np.asarray(
            variant.changed_component,
            dtype="U128",
        ),
        reference_mode=np.asarray(
            variant.reference_mode,
            dtype="U128",
        ),
        weight_mode=np.asarray(
            variant.weight_mode,
            dtype="U64",
        ),
        parcel_vote_mode=np.asarray(
            variant.parcel_vote_mode,
            dtype="U64",
        ),
        k=np.asarray(
            K,
            dtype=np.float64,
        ),
        tau=np.asarray(
            (
                TAU
                if variant.parcel_vote_mode
                != "direct_center_curve"
                else np.nan
            ),
            dtype=np.float64,
        ),
        center_weight=np.asarray(
            CENTER_WEIGHT,
            dtype=np.float64,
        ),
        boundary_weight=np.asarray(
            (
                BOUNDARY_WEIGHT
                if variant.weight_mode
                == "center1_boundary1p5"
                else 1.0
            ),
            dtype=np.float64,
        ),
        minimum_reference_valid_count=np.asarray(
            MIN_REFERENCE_VALID_COUNT,
            dtype=np.int32,
        ),
        clean_pixel_anomaly=np.asarray(
            clean_result[
                "pixel_anomaly"
            ],
            dtype=np.bool_,
        ),
        injected_pixel_anomaly=np.asarray(
            injected_result[
                "pixel_anomaly"
            ],
            dtype=np.bool_,
        ),
        clean_anomaly_score=np.asarray(
            clean_result[
                "anomaly_score"
            ],
            dtype=np.float32,
        ),
        injected_anomaly_score=np.asarray(
            injected_result[
                "anomaly_score"
            ],
            dtype=np.float32,
        ),
        clean_parcel_prediction=np.asarray(
            clean_result[
                "parcel_prediction"
            ],
            dtype=np.bool_,
        ),
        injected_parcel_prediction=np.asarray(
            injected_result[
                "parcel_prediction"
            ],
            dtype=np.bool_,
        ),
        clean_parcel_prediction_valid=np.asarray(
            clean_result[
                "parcel_prediction_valid"
            ],
            dtype=np.bool_,
        ),
        injected_parcel_prediction_valid=np.asarray(
            injected_result[
                "parcel_prediction_valid"
            ],
            dtype=np.bool_,
        ),
        clean_parcel_score=np.asarray(
            clean_result[
                "parcel_score"
            ],
            dtype=np.float32,
        ),
        injected_parcel_score=np.asarray(
            injected_result[
                "parcel_score"
            ],
            dtype=np.float32,
        ),
        clean_center_curve=np.asarray(
            clean_result[
                "center_curve"
            ],
            dtype=np.float32,
        ),
        injected_center_curve=np.asarray(
            injected_result[
                "center_curve"
            ],
            dtype=np.float32,
        ),
        clean_direct_center_score=np.asarray(
            clean_result[
                "direct_center_score"
            ],
            dtype=np.float32,
        ),
        injected_direct_center_score=np.asarray(
            injected_result[
                "direct_center_score"
            ],
            dtype=np.float32,
        ),
        reference_location=np.asarray(
            reference_location,
            dtype=np.float32,
        ),
        reference_scale=np.asarray(
            reference_scale,
            dtype=np.float32,
        ),
        reference_count=np.asarray(
            reference_count,
            dtype=np.int32,
        ),
        reference_time_valid=np.asarray(
            clean_result[
                "reference_time_valid"
            ],
            dtype=np.bool_,
        ),
        clean_center_anomaly_rate=np.asarray(
            clean_result[
                "center_anomaly_rate"
            ],
            dtype=np.float32,
        ),
        injected_center_anomaly_rate=np.asarray(
            injected_result[
                "center_anomaly_rate"
            ],
            dtype=np.float32,
        ),
        clean_boundary_anomaly_rate=np.asarray(
            clean_result[
                "boundary_anomaly_rate"
            ],
            dtype=np.float32,
        ),
        injected_boundary_anomaly_rate=np.asarray(
            injected_result[
                "boundary_anomaly_rate"
            ],
            dtype=np.float32,
        ),
        clean_all_anomaly_rate=np.asarray(
            clean_result[
                "all_anomaly_rate"
            ],
            dtype=np.float32,
        ),
        injected_all_anomaly_rate=np.asarray(
            injected_result[
                "all_anomaly_rate"
            ],
            dtype=np.float32,
        ),
        center_mask=np.asarray(
            arrays[
                "center_mask"
            ],
            dtype=np.bool_,
        ),
        boundary_mask=np.asarray(
            arrays[
                "boundary_mask"
            ],
            dtype=np.bool_,
        ),
        valid_mask=np.asarray(
            arrays[
                "valid_mask"
            ],
            dtype=np.bool_,
        ),
        time_columns=np.asarray(
            arrays[
                "time_columns"
            ],
            dtype="U16",
        ),
        injection_time_gt=np.asarray(
            arrays[
                "injection_time_gt"
            ],
            dtype=np.bool_,
        ),
        parcel_time_gt=np.asarray(
            arrays[
                "parcel_time_gt"
            ],
            dtype=np.bool_,
        ),
        phenological_pixel_gt=np.asarray(
            arrays[
                "phenological_pixel_gt"
            ],
            dtype=np.bool_,
        ),
        case_uid=np.asarray(
            str(
                case_row[
                    "case_uid"
                ]
            ),
            dtype="U384",
        ),
        parcel_uid=np.asarray(
            str(
                case_row[
                    "parcel_uid"
                ]
            ),
            dtype="U256",
        ),
        pilot_case_type=np.asarray(
            str(
                case_row[
                    "pilot_case_type"
                ]
            ),
            dtype="U64",
        ),
        stage4_source_path=np.asarray(
            str(
                stage4_source_path.resolve()
            ),
            dtype="U512",
        ),
        stage4_source_sha256=np.asarray(
            stage4_source_sha256,
            dtype="U64",
        ),
        clean_case_sha256=np.asarray(
            str(
                case_row[
                    "clean_case_sha256"
                ]
            ),
            dtype="U64",
        ),
        reference_sha256=np.asarray(
            str(
                case_row[
                    "reference_sha256"
                ]
            ),
            dtype="U64",
        ),
        injected_case_sha256=np.asarray(
            str(
                case_row[
                    "injected_case_sha256"
                ]
            ),
            dtype="U64",
        ),
    )

    return sha256_file(
        output_path
    )


def append_time_rows(
    rows: list[
        dict[str, Any]
    ],
    *,
    variant: Variant,
    case_row: pd.Series,
    arrays: dict[str, Any],
    reference_location: np.ndarray,
    reference_scale: np.ndarray,
    reference_count: np.ndarray,
    clean_result: dict[str, np.ndarray],
    injected_result: dict[str, np.ndarray],
) -> None:
    metadata = variant_metadata(
        variant
    )

    for index, time_column in enumerate(
        arrays[
            "time_columns"
        ]
    ):
        row = {
            **metadata,
            "year": normalize_year(
                case_row[
                    "year"
                ]
            ),
            "region": str(
                case_row[
                    "region"
                ]
            ),
            "experiment_id": str(
                case_row[
                    "experiment_id"
                ]
            ),
            "file": str(
                case_row[
                    "file"
                ]
            ),
            "parcel_id": int(
                case_row[
                    "parcel_id"
                ]
            ),
            "crop_label": int(
                case_row[
                    "crop_label"
                ]
            ),
            "parcel_uid": str(
                case_row[
                    "parcel_uid"
                ]
            ),
            "case_uid": str(
                case_row[
                    "case_uid"
                ]
            ),
            "pilot_case_type": str(
                case_row[
                    "pilot_case_type"
                ]
            ),
            "case_type": str(
                case_row[
                    "pilot_case_type"
                ]
            ),
            "t_index_zero_based": (
                index
            ),
            "t_index_one_based": (
                index + 1
            ),
            "time_column": str(
                time_column
            ),
            "injection_time_gt": bool(
                arrays[
                    "injection_time_gt"
                ][
                    index
                ]
            ),
            "parcel_time_gt": bool(
                arrays[
                    "parcel_time_gt"
                ][
                    index
                ]
            ),
            "reference_location": float(
                reference_location[
                    index
                ]
            ),
            "reference_scale": float(
                reference_scale[
                    index
                ]
            ),
            "reference_count": int(
                reference_count[
                    index
                ]
            ),
            "reference_time_valid": bool(
                clean_result[
                    "reference_time_valid"
                ][
                    index
                ]
            ),
            "clean_parcel_prediction_valid": bool(
                clean_result[
                    "parcel_prediction_valid"
                ][
                    index
                ]
            ),
            "injected_parcel_prediction_valid": bool(
                injected_result[
                    "parcel_prediction_valid"
                ][
                    index
                ]
            ),
            "evaluation_time_valid": bool(
                clean_result[
                    "parcel_prediction_valid"
                ][
                    index
                ]
                and injected_result[
                    "parcel_prediction_valid"
                ][
                    index
                ]
            ),
            "clean_parcel_prediction": bool(
                clean_result[
                    "parcel_prediction"
                ][
                    index
                ]
            ),
            "injected_parcel_prediction": bool(
                injected_result[
                    "parcel_prediction"
                ][
                    index
                ]
            ),
            "clean_parcel_score": float(
                clean_result[
                    "parcel_score"
                ][
                    index
                ]
            ),
            "injected_parcel_score": float(
                injected_result[
                    "parcel_score"
                ][
                    index
                ]
            ),
            "clean_center_curve": float(
                clean_result[
                    "center_curve"
                ][
                    index
                ]
            ),
            "injected_center_curve": float(
                injected_result[
                    "center_curve"
                ][
                    index
                ]
            ),
            "clean_direct_center_score": float(
                clean_result[
                    "direct_center_score"
                ][
                    index
                ]
            ),
            "injected_direct_center_score": float(
                injected_result[
                    "direct_center_score"
                ][
                    index
                ]
            ),
        }

        for copy_name, result in (
            (
                "clean",
                clean_result,
            ),
            (
                "injected",
                injected_result,
            ),
        ):
            for zone in (
                "center",
                "boundary",
                "all",
            ):
                row[
                    f"{copy_name}_{zone}_valid_count"
                ] = int(
                    result[
                        f"{zone}_valid_count"
                    ][
                        index
                    ]
                )
                row[
                    f"{copy_name}_{zone}_anomaly_count"
                ] = int(
                    result[
                        f"{zone}_anomaly_count"
                    ][
                        index
                    ]
                )
                row[
                    f"{copy_name}_{zone}_anomaly_rate"
                ] = float(
                    result[
                        f"{zone}_anomaly_rate"
                    ][
                        index
                    ]
                )

        rows.append(
            row
        )


def build_case_summary_row(
    *,
    variant: Variant,
    case_row: pd.Series,
    arrays: dict[str, Any],
    clean_result: dict[str, np.ndarray],
    injected_result: dict[str, np.ndarray],
    prediction_mask_path: Path,
    prediction_mask_sha256: str,
    reference_total_count: int,
) -> dict[str, Any]:
    event_mask = np.asarray(
        arrays[
            "injection_time_gt"
        ],
        dtype=bool,
    )
    non_event_mask = (
        ~event_mask
    )

    clean_prediction = np.asarray(
        clean_result[
            "parcel_prediction"
        ],
        dtype=bool,
    )
    injected_prediction = np.asarray(
        injected_result[
            "parcel_prediction"
        ],
        dtype=bool,
    )

    clean_event = clean_prediction[
        event_mask
    ]
    injected_event = (
        injected_prediction[
            event_mask
        ]
    )

    zero_to_one = int(
        np.sum(
            ~clean_event
            & injected_event
        )
    )
    one_to_one = int(
        np.sum(
            clean_event
            & injected_event
        )
    )
    zero_to_zero = int(
        np.sum(
            ~clean_event
            & ~injected_event
        )
    )
    one_to_zero = int(
        np.sum(
            clean_event
            & ~injected_event
        )
    )

    reference_valid = (
        clean_result[
            "reference_time_valid"
        ]
    )
    evaluation_valid = (
        clean_result[
            "parcel_prediction_valid"
        ]
        & injected_result[
            "parcel_prediction_valid"
        ]
    )

    pixel_evaluation = (
        arrays[
            "valid_mask"
        ]
        & reference_valid[
            None,
            :,
        ]
    )

    pixel_metrics = binary_metrics(
        arrays[
            "phenological_pixel_gt"
        ][
            pixel_evaluation
        ],
        injected_result[
            "pixel_anomaly"
        ][
            pixel_evaluation
        ],
    )

    metadata = variant_metadata(
        variant
    )

    return {
        **metadata,
        "year": normalize_year(
            case_row[
                "year"
            ]
        ),
        "region": str(
            case_row[
                "region"
            ]
        ),
        "experiment_id": str(
            case_row[
                "experiment_id"
            ]
        ),
        "file": str(
            case_row[
                "file"
            ]
        ),
        "parcel_id": int(
            case_row[
                "parcel_id"
            ]
        ),
        "crop_label": int(
            case_row[
                "crop_label"
            ]
        ),
        "parcel_uid": str(
            case_row[
                "parcel_uid"
            ]
        ),
        "case_uid": str(
            case_row[
                "case_uid"
            ]
        ),
        "pilot_case_type": str(
            case_row[
                "pilot_case_type"
            ]
        ),
        "case_type": str(
            case_row[
                "pilot_case_type"
            ]
        ),
        "time_count": int(
            len(
                arrays[
                    "time_columns"
                ]
            )
        ),
        "event_time_count": int(
            event_mask.sum()
        ),
        "reference_total_count": int(
            reference_total_count
        ),
        "reference_valid_time_count": int(
            reference_valid.sum()
        ),
        "reference_invalid_time_count": int(
            (
                ~reference_valid
            ).sum()
        ),
        "evaluation_valid_time_count": int(
            evaluation_valid.sum()
        ),
        "evaluation_invalid_time_count": int(
            (
                ~evaluation_valid
            ).sum()
        ),
        "event_reference_all_valid": bool(
            reference_valid[
                event_mask
            ].all()
        )
        if event_mask.any()
        else True,
        "event_evaluation_all_valid": bool(
            evaluation_valid[
                event_mask
            ].all()
        )
        if event_mask.any()
        else True,
        "parcel_positive_gt_count": int(
            arrays[
                "parcel_time_gt"
            ].sum()
        ),
        "clean_parcel_positive_count": int(
            clean_prediction.sum()
        ),
        "injected_parcel_positive_count": int(
            injected_prediction.sum()
        ),
        "clean_event_positive_count": int(
            clean_event.sum()
        ),
        "injected_event_positive_count": int(
            injected_event.sum()
        ),
        "paired_event_zero_to_one": (
            zero_to_one
        ),
        "paired_event_one_to_one": (
            one_to_one
        ),
        "paired_event_zero_to_zero": (
            zero_to_zero
        ),
        "paired_event_one_to_zero": (
            one_to_zero
        ),
        "clean_non_event_positive_count": int(
            clean_prediction[
                non_event_mask
            ].sum()
        ),
        "injected_non_event_positive_count": int(
            injected_prediction[
                non_event_mask
            ].sum()
        ),
        "event_detected_any": bool(
            injected_event.any()
        )
        if event_mask.any()
        else False,
        "event_detected_majority": bool(
            injected_event.sum()
            >= np.ceil(
                event_mask.sum()
                / 2.0
            )
        )
        if event_mask.any()
        else False,
        "event_detected_all": bool(
            injected_event.all()
        )
        if event_mask.any()
        else False,
        "event_detection_fraction": (
            float(
                injected_event.mean()
            )
            if event_mask.any()
            else np.nan
        ),
        "clean_max_center_anomaly_rate": float(
            np.nanmax(
                clean_result[
                    "center_anomaly_rate"
                ]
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
        "clean_max_all_anomaly_rate": float(
            np.nanmax(
                clean_result[
                    "all_anomaly_rate"
                ]
            )
        ),
        "injected_max_all_anomaly_rate": float(
            np.nanmax(
                injected_result[
                    "all_anomaly_rate"
                ]
            )
        ),
        "clean_max_parcel_segment_length": (
            longest_true_run(
                clean_prediction
            )
        ),
        "injected_max_parcel_segment_length": (
            longest_true_run(
                injected_prediction
            )
        ),
        "pixel_tp": int(
            pixel_metrics[
                "tp"
            ]
        ),
        "pixel_fp": int(
            pixel_metrics[
                "fp"
            ]
        ),
        "pixel_fn": int(
            pixel_metrics[
                "fn"
            ]
        ),
        "pixel_tn": int(
            pixel_metrics[
                "tn"
            ]
        ),
        "pixel_precision": float(
            pixel_metrics[
                "precision"
            ]
        ),
        "pixel_recall": float(
            pixel_metrics[
                "recall"
            ]
        ),
        "pixel_f1": float(
            pixel_metrics[
                "f1"
            ]
        ),
        "prediction_mask_path": str(
            prediction_mask_path.resolve()
        ),
        "prediction_mask_sha256": (
            prediction_mask_sha256
        ),
    }


def normalize_formal_unit(
    *,
    formal_time: pd.DataFrame,
    formal_case: pd.DataFrame,
    year: str,
    region: str,
) -> tuple[
    pd.DataFrame,
    pd.DataFrame,
]:
    unit_name = (
        f"{year}_{region}"
    )
    variant = VARIANT_BY_ID[
        "A0_full"
    ]
    metadata = variant_metadata(
        variant
    )

    time = formal_time[
        formal_time[
            "year"
        ].map(
            normalize_year
        ).eq(
            year
        )
        & formal_time[
            "region"
        ].astype(str).eq(
            region
        )
    ].copy()

    case = formal_case[
        formal_case[
            "year"
        ].map(
            normalize_year
        ).eq(
            year
        )
        & formal_case[
            "region"
        ].astype(str).eq(
            region
        )
    ].copy()

    if len(case) != (
        EXPECTED_CASES_PER_UNIT
    ):
        raise AssertionError(
            f"{unit_name}: formal case rows="
            f"{len(case)}"
        )

    if len(time) != int(
        case[
            "time_count"
        ].sum()
    ):
        raise AssertionError(
            f"{unit_name}: formal time rows differ."
        )

    for key, value in (
        metadata.items()
    ):
        time[
            key
        ] = value
        case[
            key
        ] = value

    # Normalize names used by the new ablation tables.
    rename_time = {
        "reference_median": (
            "reference_location"
        ),
        "reference_sigma_raw": (
            "reference_scale"
        ),
        "reference_valid_count": (
            "reference_count"
        ),
    }

    time = time.rename(
        columns=rename_time
    )

    if "clean_parcel_score" not in time.columns:
        time[
            "clean_parcel_score"
        ] = time[
            "clean_center_anomaly_rate"
        ]

    if "injected_parcel_score" not in time.columns:
        time[
            "injected_parcel_score"
        ] = time[
            "injected_center_anomaly_rate"
        ]

    if "clean_center_curve" not in time.columns:
        time[
            "clean_center_curve"
        ] = np.nan

    if "injected_center_curve" not in time.columns:
        time[
            "injected_center_curve"
        ] = np.nan

    if "clean_direct_center_score" not in time.columns:
        time[
            "clean_direct_center_score"
        ] = np.nan

    if "injected_direct_center_score" not in time.columns:
        time[
            "injected_direct_center_score"
        ] = np.nan

    time[
        "clean_parcel_prediction_valid"
    ] = time[
        "reference_time_valid"
    ].astype(bool)

    time[
        "injected_parcel_prediction_valid"
    ] = time[
        "reference_time_valid"
    ].astype(bool)

    time[
        "evaluation_time_valid"
    ] = time[
        "reference_time_valid"
    ].astype(bool)

    case[
        "reference_total_count"
    ] = np.nan

    case[
        "evaluation_valid_time_count"
    ] = case[
        "reference_valid_time_count"
    ]

    case[
        "evaluation_invalid_time_count"
    ] = case[
        "reference_invalid_time_count"
    ]

    case[
        "event_evaluation_all_valid"
    ] = case[
        "event_reference_all_valid"
    ]

    case[
        "event_detected_majority"
    ] = (
        case[
            "injected_event_positive_count"
        ]
        >= np.ceil(
            case[
                "event_time_count"
            ]
            / 2.0
        )
    )

    case[
        "clean_max_all_anomaly_rate"
    ] = np.nan
    case[
        "injected_max_all_anomaly_rate"
    ] = np.nan

    return (
        time,
        case,
    )


def run_unit(
    *,
    year: str,
    region: str,
    all_cases: pd.DataFrame,
    formal_time: pd.DataFrame,
    formal_case: pd.DataFrame,
    case_index_sha256: str,
    benchmark_audit_sha256: str,
    formal_audit_sha256: str,
) -> tuple[
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame,
    dict[str, Any],
]:
    unit_name = (
        f"{year}_{region}"
    )
    paths = unit_paths(
        unit_name
    )

    if checkpoint_is_valid(
        unit_name=unit_name,
        case_index_sha256=(
            case_index_sha256
        ),
        benchmark_audit_sha256=(
            benchmark_audit_sha256
        ),
        formal_audit_sha256=(
            formal_audit_sha256
        ),
    ):
        print(
            f"[{unit_name}] valid component-ablation "
            "checkpoint reused."
        )
        return load_unit_checkpoint(
            unit_name
        )

    if paths[
        "dir"
    ].exists():
        archive_incomplete_path(
            paths[
                "dir"
            ],
            category="unit",
        )

    if paths[
        "mask_dir"
    ].exists():
        archive_incomplete_path(
            paths[
                "mask_dir"
            ],
            category="masks",
        )

    paths[
        "dir"
    ].mkdir(
        parents=True,
        exist_ok=True,
    )
    paths[
        "mask_dir"
    ].mkdir(
        parents=True,
        exist_ok=True,
    )

    unit_cases = all_cases[
        all_cases[
            "year"
        ].map(
            normalize_year
        ).eq(
            year
        )
        & all_cases[
            "region"
        ].astype(str).eq(
            region
        )
    ].copy().sort_values(
        [
            "pilot_case_type",
            "case_uid",
        ]
    ).reset_index(
        drop=True
    )

    if len(unit_cases) != (
        EXPECTED_CASES_PER_UNIT
    ):
        raise AssertionError(
            f"{unit_name}: cases="
            f"{len(unit_cases)}, expected="
            f"{EXPECTED_CASES_PER_UNIT}"
        )

    formal_unit_time, formal_unit_case = (
        normalize_formal_unit(
            formal_time=formal_time,
            formal_case=formal_case,
            year=year,
            region=region,
        )
    )

    (
        _,
        crop_groups,
        stage4_path,
    ) = build_stage4_crop_groups(
        unit_name=unit_name
    )

    stage4_sha256 = sha256_file(
        stage4_path
    )

    time_rows: list[
        dict[str, Any]
    ] = []
    case_rows: list[
        dict[str, Any]
    ] = []
    audit_rows: list[
        dict[str, Any]
    ] = []

    # A0 is reused exactly.
    time_rows.extend(
        formal_unit_time.to_dict(
            orient="records"
        )
    )
    case_rows.extend(
        formal_unit_case.to_dict(
            orient="records"
        )
    )

    for _, formal_row in (
        formal_unit_case.iterrows()
    ):
        audit_rows.append(
            {
                "year": year,
                "region": region,
                "experiment_id": (
                    unit_name
                ),
                "variant_id": (
                    "A0_full"
                ),
                "case_uid": str(
                    formal_row[
                        "case_uid"
                    ]
                ),
                "pilot_case_type": str(
                    formal_row[
                        "pilot_case_type"
                    ]
                ),
                "source_hash_match": True,
                "reference_constructed_from_original_stage4": True,
                "prediction_mask_exists": Path(
                    str(
                        formal_row[
                            "prediction_mask_path"
                        ]
                    )
                ).exists(),
                "positive_gt_at_invalid_rows": 0,
                "audit_passed": True,
                "audit_mode": (
                    "reused_passed_stage16b"
                ),
            }
        )

    for position, case_row in (
        unit_cases.iterrows()
    ):
        arrays = load_case_arrays(
            case_row
        )

        (
            mean_location,
            mean_scale,
            mean_count,
            mean_reference_total,
        ) = build_meanstd_reference(
            case_row=case_row,
            arrays=arrays,
            crop_groups=crop_groups,
        )

        robust_reference_total = int(
            case_row.get(
                "reference_total_count",
                case_row.get(
                    "reference_parcel_count",
                    -1,
                ),
            )
        )

        for variant in NEW_VARIANTS:
            if variant.reference_mode == (
                "robust_median_mad"
            ):
                reference_location = arrays[
                    "robust_location"
                ]
                reference_scale = arrays[
                    "robust_scale"
                ]
                reference_count = arrays[
                    "robust_count"
                ]
                reference_total_count = (
                    robust_reference_total
                )

            elif variant.reference_mode == (
                "leave_one_out_crop_mean_std"
            ):
                reference_location = (
                    mean_location
                )
                reference_scale = (
                    mean_scale
                )
                reference_count = (
                    mean_count
                )
                reference_total_count = (
                    mean_reference_total
                )

            else:
                raise ValueError(
                    variant.reference_mode
                )

            clean_result = compute_predictions(
                ndvi=arrays[
                    "ndvi_clean"
                ],
                center_mask=arrays[
                    "center_mask"
                ],
                boundary_mask=arrays[
                    "boundary_mask"
                ],
                reference_location=(
                    reference_location
                ),
                reference_scale=(
                    reference_scale
                ),
                reference_count=(
                    reference_count
                ),
                variant=variant,
            )

            injected_result = compute_predictions(
                ndvi=arrays[
                    "ndvi_injected"
                ],
                center_mask=arrays[
                    "center_mask"
                ],
                boundary_mask=arrays[
                    "boundary_mask"
                ],
                reference_location=(
                    reference_location
                ),
                reference_scale=(
                    reference_scale
                ),
                reference_count=(
                    reference_count
                ),
                variant=variant,
            )

            positive_gt_invalid = int(
                (
                    arrays[
                        "parcel_time_gt"
                    ]
                    & ~injected_result[
                        "parcel_prediction_valid"
                    ]
                ).sum()
            )

            injection_gt_invalid = int(
                (
                    arrays[
                        "injection_time_gt"
                    ]
                    & ~injected_result[
                        "parcel_prediction_valid"
                    ]
                ).sum()
            )

            if (
                positive_gt_invalid
                or injection_gt_invalid
            ):
                raise AssertionError(
                    f"{unit_name}/"
                    f"{variant.variant_id}/"
                    f"{case_row['case_uid']}: "
                    "positive GT occurs at invalid times."
                )

            variant_mask_dir = (
                paths[
                    "mask_dir"
                ]
                / variant.variant_id
            )
            mask_path = (
                variant_mask_dir
                / safe_variant_mask_filename(
                    str(
                        case_row[
                            "case_uid"
                        ]
                    ),
                    variant.variant_id,
                )
            )

            mask_sha256 = (
                save_prediction_mask(
                    output_path=(
                        mask_path
                    ),
                    variant=variant,
                    case_row=case_row,
                    arrays=arrays,
                    reference_location=(
                        reference_location
                    ),
                    reference_scale=(
                        reference_scale
                    ),
                    reference_count=(
                        reference_count
                    ),
                    clean_result=(
                        clean_result
                    ),
                    injected_result=(
                        injected_result
                    ),
                    stage4_source_path=(
                        stage4_path
                    ),
                    stage4_source_sha256=(
                        stage4_sha256
                    ),
                )
            )

            append_time_rows(
                time_rows,
                variant=variant,
                case_row=case_row,
                arrays=arrays,
                reference_location=(
                    reference_location
                ),
                reference_scale=(
                    reference_scale
                ),
                reference_count=(
                    reference_count
                ),
                clean_result=(
                    clean_result
                ),
                injected_result=(
                    injected_result
                ),
            )

            case_rows.append(
                build_case_summary_row(
                    variant=variant,
                    case_row=case_row,
                    arrays=arrays,
                    clean_result=(
                        clean_result
                    ),
                    injected_result=(
                        injected_result
                    ),
                    prediction_mask_path=(
                        mask_path
                    ),
                    prediction_mask_sha256=(
                        mask_sha256
                    ),
                    reference_total_count=(
                        reference_total_count
                    ),
                )
            )

            audit_rows.append(
                {
                    "year": year,
                    "region": region,
                    "experiment_id": (
                        unit_name
                    ),
                    "variant_id": (
                        variant.variant_id
                    ),
                    "case_uid": str(
                        case_row[
                            "case_uid"
                        ]
                    ),
                    "pilot_case_type": str(
                        case_row[
                            "pilot_case_type"
                        ]
                    ),
                    "source_hash_match": True,
                    "reference_constructed_from_original_stage4": True,
                    "prediction_mask_exists": (
                        mask_path.exists()
                    ),
                    "positive_gt_at_invalid_rows": (
                        positive_gt_invalid
                    ),
                    "injection_gt_at_invalid_rows": (
                        injection_gt_invalid
                    ),
                    "reference_valid_time_count": int(
                        clean_result[
                            "reference_time_valid"
                        ].sum()
                    ),
                    "prediction_valid_time_count": int(
                        (
                            clean_result[
                                "parcel_prediction_valid"
                            ]
                            & injected_result[
                                "parcel_prediction_valid"
                            ]
                        ).sum()
                    ),
                    "audit_passed": True,
                    "audit_mode": (
                        "stage18a_integrity"
                    ),
                }
            )

        print(
            f"[{unit_name}] "
            f"[{position + 1:03d}/"
            f"{EXPECTED_CASES_PER_UNIT:03d}] "
            f"ran {len(NEW_VARIANTS)} new variants "
            f"{case_row['pilot_case_type']:16s} "
            f"{case_row['case_uid']}"
        )

        del arrays
        gc.collect()

    unit_time = pd.DataFrame(
        time_rows
    ).sort_values(
        [
            "variant_id",
            "pilot_case_type",
            "case_uid",
            "t_index_zero_based",
        ]
    ).reset_index(
        drop=True
    )

    unit_case = pd.DataFrame(
        case_rows
    ).sort_values(
        [
            "variant_id",
            "pilot_case_type",
            "case_uid",
        ]
    ).reset_index(
        drop=True
    )

    unit_audit = pd.DataFrame(
        audit_rows
    ).sort_values(
        [
            "variant_id",
            "pilot_case_type",
            "case_uid",
        ]
    ).reset_index(
        drop=True
    )

    expected_case_rows = (
        EXPECTED_CASES_PER_UNIT
        * EXPECTED_VARIANT_COUNT
    )

    if len(unit_case) != (
        expected_case_rows
    ):
        raise AssertionError(
            f"{unit_name}: case rows="
            f"{len(unit_case)}, expected="
            f"{expected_case_rows}"
        )

    if len(unit_time) != int(
        unit_case[
            "time_count"
        ].sum()
    ):
        raise AssertionError(
            f"{unit_name}: time row total differs."
        )

    if len(unit_audit) != (
        expected_case_rows
    ):
        raise AssertionError(
            f"{unit_name}: audit rows differ."
        )

    if unit_case[
        [
            "variant_id",
            "case_uid",
        ]
    ].duplicated().any():
        raise AssertionError(
            f"{unit_name}: duplicate variant/case keys."
        )

    if unit_time[
        [
            "variant_id",
            "case_uid",
            "t_index_zero_based",
        ]
    ].duplicated().any():
        raise AssertionError(
            f"{unit_name}: duplicate variant/time keys."
        )

    if not unit_audit[
        "audit_passed"
    ].astype(bool).all():
        raise AssertionError(
            f"{unit_name}: integrity audit failure."
        )

    save_table(
        unit_time,
        paths[
            "time"
        ],
        paths[
            "time"
        ].with_suffix(
            ".csv"
        ),
    )
    save_table(
        unit_case,
        paths[
            "case"
        ],
        paths[
            "case"
        ].with_suffix(
            ".csv"
        ),
    )
    save_table(
        unit_audit,
        paths[
            "audit"
        ],
        paths[
            "audit"
        ].with_suffix(
            ".csv"
        ),
    )

    new_mask_count = int(
        len(
            list(
                paths[
                    "mask_dir"
                ].glob(
                    "*/*.npz"
                )
            )
        )
    )

    expected_new_mask_count = (
        EXPECTED_CASES_PER_UNIT
        * len(
            NEW_VARIANTS
        )
    )

    if new_mask_count != (
        expected_new_mask_count
    ):
        raise AssertionError(
            f"{unit_name}: new masks="
            f"{new_mask_count}, expected="
            f"{expected_new_mask_count}"
        )

    if not unit_case[
        "prediction_mask_path"
    ].map(
        lambda value: Path(
            str(value)
        ).exists()
    ).all():
        raise AssertionError(
            f"{unit_name}: missing prediction mask."
        )

    manifest = {
        "status": "passed",
        "created_at": datetime.now().isoformat(
            timespec="seconds"
        ),
        "unit": unit_name,
        "case_index_sha256": (
            case_index_sha256
        ),
        "benchmark_audit_sha256": (
            benchmark_audit_sha256
        ),
        "formal_audit_sha256": (
            formal_audit_sha256
        ),
        "stage4_source_path": str(
            stage4_path.resolve()
        ),
        "stage4_source_sha256": (
            stage4_sha256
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
        "new_prediction_masks": (
            new_mask_count
        ),
        "reused_formal_masks": (
            EXPECTED_CASES_PER_UNIT
        ),
        "positive_gt_at_invalid_rows": int(
            unit_audit.get(
                "positive_gt_at_invalid_rows",
                pd.Series(
                    dtype=np.int64
                ),
            ).fillna(
                0
            ).sum()
        ),
        "output_hashes": {
            "time": sha256_file(
                paths[
                    "time"
                ]
            ),
            "case": sha256_file(
                paths[
                    "case"
                ]
            ),
            "audit": sha256_file(
                paths[
                    "audit"
                ]
            ),
        },
    }

    paths[
        "manifest"
    ].write_text(
        json.dumps(
            manifest,
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    print(
        f"[{unit_name}] COMPONENT ABLATION "
        "UNIT CHECKPOINT PASSED"
    )

    return (
        unit_time,
        unit_case,
        unit_audit,
        manifest,
    )


def safe_rate(
    numerator: int,
    denominator: int,
) -> float:
    return safe_ratio(
        numerator,
        denominator,
    )


def build_overall_summary(
    *,
    time_frame: pd.DataFrame,
    case_frame: pd.DataFrame,
) -> pd.DataFrame:
    rows: list[
        dict[str, Any]
    ] = []

    for variant in VARIANTS:
        times = time_frame[
            time_frame[
                "variant_id"
            ].eq(
                variant.variant_id
            )
        ].copy()

        cases = case_frame[
            case_frame[
                "variant_id"
            ].eq(
                variant.variant_id
            )
        ].copy()

        if len(cases) != (
            EXPECTED_CASES
        ):
            raise AssertionError(
                f"{variant.variant_id}: "
                f"cases={len(cases)}"
            )

        if len(times) != (
            EXPECTED_TIME_ROWS_PER_VARIANT
        ):
            raise AssertionError(
                f"{variant.variant_id}: "
                f"time rows={len(times)}"
            )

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

        core_event_times = times[
            times[
                "pilot_case_type"
            ].eq(
                "core_level_shift"
            )
            & times[
                "injection_time_gt"
            ].astype(bool)
        ]

        boundary_event_times = times[
            times[
                "pilot_case_type"
            ].eq(
                "boundary_only"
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

        all_clean_times = times[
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
                **variant_metadata(
                    variant
                ),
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
                    core_event_times[
                        "injected_parcel_prediction"
                    ].astype(bool).sum()
                ),
                "core_event_time_total": int(
                    len(
                        core_event_times
                    )
                ),
                "core_event_time_detection_rate": (
                    safe_rate(
                        int(
                            core_event_times[
                                "injected_parcel_prediction"
                            ].astype(bool).sum()
                        ),
                        len(
                            core_event_times
                        ),
                    )
                ),
                "core_event_any_detected": int(
                    core_cases[
                        "event_detected_any"
                    ].astype(bool).sum()
                ),
                "core_event_any_detection_rate": (
                    safe_rate(
                        int(
                            core_cases[
                                "event_detected_any"
                            ].astype(bool).sum()
                        ),
                        len(
                            core_cases
                        ),
                    )
                ),
                "core_event_majority_detected": int(
                    core_cases[
                        "event_detected_majority"
                    ].astype(bool).sum()
                ),
                "core_event_majority_detection_rate": (
                    safe_rate(
                        int(
                            core_cases[
                                "event_detected_majority"
                            ].astype(bool).sum()
                        ),
                        len(
                            core_cases
                        ),
                    )
                ),
                "core_event_complete_detected": int(
                    core_cases[
                        "event_detected_all"
                    ].astype(bool).sum()
                ),
                "core_event_complete_detection_rate": (
                    safe_rate(
                        int(
                            core_cases[
                                "event_detected_all"
                            ].astype(bool).sum()
                        ),
                        len(
                            core_cases
                        ),
                    )
                ),
                "core_conditional_new_activation_rate": (
                    safe_rate(
                        core_z01,
                        core_clean_negative,
                    )
                ),
                "boundary_event_time_alerts_after_injection": int(
                    boundary_event_times[
                        "injected_parcel_prediction"
                    ].astype(bool).sum()
                ),
                "boundary_event_time_total": int(
                    len(
                        boundary_event_times
                    )
                ),
                "boundary_incremental_trigger_times": (
                    boundary_z01
                ),
                "boundary_clean_negative_event_times": (
                    boundary_clean_negative
                ),
                "boundary_conditional_incremental_trigger_rate": (
                    safe_rate(
                        boundary_z01,
                        boundary_clean_negative,
                    )
                ),
                "boundary_cases_with_incremental_trigger": int(
                    boundary_cases[
                        "paired_event_zero_to_one"
                    ].gt(0).sum()
                ),
                "boundary_event_any_incremental_trigger_rate": (
                    safe_rate(
                        int(
                            boundary_cases[
                                "paired_event_zero_to_one"
                            ].gt(0).sum()
                        ),
                        len(
                            boundary_cases
                        ),
                    )
                ),
                "clean_control_evaluable_time_rows": int(
                    len(
                        clean_times
                    )
                ),
                "clean_control_alert_times": int(
                    clean_times[
                        "injected_parcel_prediction"
                    ].astype(bool).sum()
                ),
                "clean_control_background_alert_rate": (
                    safe_rate(
                        int(
                            clean_times[
                                "injected_parcel_prediction"
                            ].astype(bool).sum()
                        ),
                        len(
                            clean_times
                        ),
                    )
                ),
                "clean_control_cases_with_any_alert": int(
                    clean_times.groupby(
                        "case_uid"
                    )[
                        "injected_parcel_prediction"
                    ].any().sum()
                ),
                "clean_control_case_any_alert_rate": (
                    safe_rate(
                        int(
                            clean_times.groupby(
                                "case_uid"
                            )[
                                "injected_parcel_prediction"
                            ].any().sum()
                        ),
                        len(
                            clean_cases
                        ),
                    )
                ),
                "all_clean_copy_alert_times": int(
                    all_clean_times[
                        "clean_parcel_prediction"
                    ].astype(bool).sum()
                ),
                "all_clean_copy_background_alert_rate": (
                    safe_rate(
                        int(
                            all_clean_times[
                                "clean_parcel_prediction"
                            ].astype(bool).sum()
                        ),
                        len(
                            all_clean_times
                        ),
                    )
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

    return pd.DataFrame(
        rows
    )


def build_unit_summary(
    *,
    time_frame: pd.DataFrame,
    case_frame: pd.DataFrame,
) -> pd.DataFrame:
    rows: list[
        dict[str, Any]
    ] = []

    for variant in VARIANTS:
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
            unit_name = (
                f"{year}_{region}"
            )

            times = variant_time[
                variant_time[
                    "experiment_id"
                ].eq(
                    unit_name
                )
            ]
            cases = variant_case[
                variant_case[
                    "experiment_id"
                ].eq(
                    unit_name
                )
            ]

            if len(cases) != (
                EXPECTED_CASES_PER_UNIT
            ):
                raise AssertionError(
                    f"{variant.variant_id}/"
                    f"{unit_name}: cases="
                    f"{len(cases)}"
                )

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
                    **variant_metadata(
                        variant
                    ),
                    "year": year,
                    "region": region,
                    "experiment_id": (
                        unit_name
                    ),
                    "case_count": int(
                        len(cases)
                    ),
                    "core_case_count": int(
                        len(
                            core_cases
                        )
                    ),
                    "boundary_case_count": int(
                        len(
                            boundary_cases
                        )
                    ),
                    "clean_case_count": int(
                        len(
                            clean_cases
                        )
                    ),
                    "core_event_time_detection_rate": (
                        safe_rate(
                            int(
                                core_times[
                                    "injected_parcel_prediction"
                                ].astype(bool).sum()
                            ),
                            len(
                                core_times
                            ),
                        )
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
                    "boundary_conditional_incremental_trigger_rate": (
                        safe_rate(
                            boundary_z01,
                            boundary_clean_negative,
                        )
                    ),
                    "clean_control_background_alert_rate": (
                        safe_rate(
                            int(
                                clean_times[
                                    "injected_parcel_prediction"
                                ].astype(bool).sum()
                            ),
                            len(
                                clean_times
                            ),
                        )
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

    return pd.DataFrame(
        rows
    )


def validate_common_keys(
    *,
    time_frame: pd.DataFrame,
    case_frame: pd.DataFrame,
) -> None:
    reference_variant = (
        "A0_full"
    )

    time_key_columns = [
        "case_uid",
        "t_index_zero_based",
        "time_column",
        "injection_time_gt",
        "parcel_time_gt",
    ]

    case_key_columns = [
        "case_uid",
        "parcel_uid",
        "year",
        "region",
        "pilot_case_type",
        "time_count",
        "event_time_count",
    ]

    reference_time = (
        time_frame[
            time_frame[
                "variant_id"
            ].eq(
                reference_variant
            )
        ][
            time_key_columns
        ]
        .sort_values(
            [
                "case_uid",
                "t_index_zero_based",
            ]
        )
        .reset_index(
            drop=True
        )
    )

    reference_case = (
        case_frame[
            case_frame[
                "variant_id"
            ].eq(
                reference_variant
            )
        ][
            case_key_columns
        ]
        .sort_values(
            "case_uid"
        )
        .reset_index(
            drop=True
        )
    )

    for variant in VARIANTS[
        1:
    ]:
        candidate_time = (
            time_frame[
                time_frame[
                    "variant_id"
                ].eq(
                    variant.variant_id
                )
            ][
                time_key_columns
            ]
            .sort_values(
                [
                    "case_uid",
                    "t_index_zero_based",
                ]
            )
            .reset_index(
                drop=True
            )
        )

        candidate_case = (
            case_frame[
                case_frame[
                    "variant_id"
                ].eq(
                    variant.variant_id
                )
            ][
                case_key_columns
            ]
            .sort_values(
                "case_uid"
            )
            .reset_index(
                drop=True
            )
        )

        if not reference_time.equals(
            candidate_time
        ):
            raise AssertionError(
                f"{variant.variant_id}: "
                "time keys or ground truth differ."
            )

        if not reference_case.equals(
            candidate_case
        ):
            raise AssertionError(
                f"{variant.variant_id}: "
                "case keys differ."
            )


def main() -> None:
    print("=" * 120)
    print(
        "STAGE 18A — COMPLETE COMPONENT ABLATION "
        "ON THE FROZEN 576-CASE BENCHMARK"
    )
    print("=" * 120)
    print(f"Project root : {PROJECT_ROOT}")
    print(f"Result dir   : {RESULT_DIR}")
    print(f"Variants     : {[v.variant_id for v in VARIANTS]}")
    print(f"New variants: {[v.variant_id for v in NEW_VARIANTS]}")
    print(f"Main K       : {K}")
    print(f"Tau          : {TAU}")
    print(f"Force final  : {FORCE_FINAL}")
    print(f"Force units  : {sorted(FORCE_UNITS)}")
    print("=" * 120)

    input_paths = (
        FORMAL_RUNNER_PATH,
        CASE_INDEX_PATH,
        TIME_GT_PATH,
        EVENT_GT_PATH,
        BENCHMARK_AUDIT_PATH,
        FORMAL_TIME_PATH,
        FORMAL_CASE_PATH,
        FORMAL_AUDIT_PATH,
        K_FREEZE_AUDIT_PATH,
    )

    for path in input_paths:
        require_path(
            path
        )

    if sha256_file(
        FORMAL_RUNNER_PATH
    ) != FORMAL_RUNNER_SHA256:
        raise AssertionError(
            "Frozen Stage-16b runner hash changed."
        )

    benchmark_audit = load_json(
        BENCHMARK_AUDIT_PATH
    )
    formal_audit = load_json(
        FORMAL_AUDIT_PATH
    )
    k_freeze_audit = load_json(
        K_FREEZE_AUDIT_PATH
    )

    for label, audit in (
        (
            "benchmark independent audit",
            benchmark_audit,
        ),
        (
            "formal BA-PRPAD audit",
            formal_audit,
        ),
        (
            "K-sensitivity final freeze",
            k_freeze_audit,
        ),
    ):
        if audit.get(
            "status"
        ) != "passed":
            raise AssertionError(
                f"{label} did not pass."
            )

    counts = benchmark_audit.get(
        "counts",
        {},
    )

    if int(
        counts.get(
            "audited_cases",
            -1,
        )
    ) != EXPECTED_CASES:
        raise AssertionError(
            "Benchmark case count is not 576."
        )

    if int(
        counts.get(
            "failed_cases",
            -1,
        )
    ) != 0:
        raise AssertionError(
            "Benchmark independent audit contains failures."
        )

    if int(
        formal_audit.get(
            "case_rows",
            -1,
        )
    ) != EXPECTED_CASES:
        raise AssertionError(
            "Formal BA-PRPAD case count differs."
        )

    if int(
        formal_audit.get(
            "failed_audit_rows",
            -1,
        )
    ) != 0:
        raise AssertionError(
            "Formal BA-PRPAD audit contains failures."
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
            "Stage-18a combined outputs already exist. "
            "Unit checkpoints are preserved. Move only the "
            "combined files before rebuilding:\n"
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
    MASK_ROOT.mkdir(
        parents=True,
        exist_ok=True,
    )

    all_cases = read_table(
        CASE_INDEX_PATH
    )
    formal_time = read_table(
        FORMAL_TIME_PATH
    )
    formal_case = read_table(
        FORMAL_CASE_PATH
    )

    require_columns(
        all_cases,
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

    if len(
        all_cases
    ) != EXPECTED_CASES:
        raise AssertionError(
            "Generated case index does not contain 576 cases."
        )

    case_index_sha256 = sha256_file(
        CASE_INDEX_PATH
    )
    benchmark_audit_sha256 = sha256_file(
        BENCHMARK_AUDIT_PATH
    )
    formal_audit_sha256 = sha256_file(
        FORMAL_AUDIT_PATH
    )

    time_parts: list[
        pd.DataFrame
    ] = []
    case_parts: list[
        pd.DataFrame
    ] = []
    audit_parts: list[
        pd.DataFrame
    ] = []
    unit_manifests: list[
        dict[str, Any]
    ] = []

    for year, region in UNITS:
        (
            unit_time,
            unit_case,
            unit_audit,
            unit_manifest,
        ) = run_unit(
            year=year,
            region=region,
            all_cases=all_cases,
            formal_time=formal_time,
            formal_case=formal_case,
            case_index_sha256=(
                case_index_sha256
            ),
            benchmark_audit_sha256=(
                benchmark_audit_sha256
            ),
            formal_audit_sha256=(
                formal_audit_sha256
            ),
        )

        time_parts.append(
            unit_time
        )
        case_parts.append(
            unit_case
        )
        audit_parts.append(
            unit_audit
        )
        unit_manifests.append(
            unit_manifest
        )

    combined_time = pd.concat(
        time_parts,
        ignore_index=True,
    ).sort_values(
        [
            "variant_id",
            "year",
            "region",
            "pilot_case_type",
            "case_uid",
            "t_index_zero_based",
        ]
    ).reset_index(
        drop=True
    )

    combined_case = pd.concat(
        case_parts,
        ignore_index=True,
    ).sort_values(
        [
            "variant_id",
            "year",
            "region",
            "pilot_case_type",
            "case_uid",
        ]
    ).reset_index(
        drop=True
    )

    combined_audit = pd.concat(
        audit_parts,
        ignore_index=True,
    ).sort_values(
        [
            "variant_id",
            "year",
            "region",
            "pilot_case_type",
            "case_uid",
        ]
    ).reset_index(
        drop=True
    )

    if len(
        combined_case
    ) != EXPECTED_TOTAL_CASE_ROWS:
        raise AssertionError(
            f"Combined case rows="
            f"{len(combined_case)}, expected="
            f"{EXPECTED_TOTAL_CASE_ROWS}"
        )

    if len(
        combined_time
    ) != EXPECTED_TOTAL_TIME_ROWS:
        raise AssertionError(
            f"Combined time rows="
            f"{len(combined_time)}, expected="
            f"{EXPECTED_TOTAL_TIME_ROWS}"
        )

    if len(
        combined_audit
    ) != EXPECTED_TOTAL_CASE_ROWS:
        raise AssertionError(
            "Combined audit row count differs."
        )

    if combined_case[
        [
            "variant_id",
            "case_uid",
        ]
    ].duplicated().any():
        raise AssertionError(
            "Duplicate combined variant/case keys."
        )

    if combined_time[
        [
            "variant_id",
            "case_uid",
            "t_index_zero_based",
        ]
    ].duplicated().any():
        raise AssertionError(
            "Duplicate combined variant/time keys."
        )

    if not combined_audit[
        "audit_passed"
    ].astype(bool).all():
        raise AssertionError(
            "Combined integrity audit contains failures."
        )

    validate_common_keys(
        time_frame=combined_time,
        case_frame=combined_case,
    )

    summary = build_overall_summary(
        time_frame=combined_time,
        case_frame=combined_case,
    )

    unit_summary = build_unit_summary(
        time_frame=combined_time,
        case_frame=combined_case,
    )

    if len(
        summary
    ) != EXPECTED_VARIANT_COUNT:
        raise AssertionError(
            "Overall summary row count differs."
        )

    if len(
        unit_summary
    ) != (
        EXPECTED_VARIANT_COUNT
        * len(
            UNITS
        )
    ):
        raise AssertionError(
            "Unit summary row count differs."
        )

    if not summary[
        "positive_parcel_gt_at_invalid_rows"
    ].eq(
        0
    ).all():
        raise AssertionError(
            "Positive parcel GT occurs at invalid rows."
        )

    if not summary[
        "injection_gt_at_invalid_rows"
    ].eq(
        0
    ).all():
        raise AssertionError(
            "Injection GT occurs at invalid rows."
        )

    save_table(
        combined_time,
        TIME_NPY,
        TIME_CSV,
    )
    save_table(
        combined_case,
        CASE_NPY,
        CASE_CSV,
    )
    save_table(
        summary,
        SUMMARY_NPY,
        SUMMARY_CSV,
    )
    save_table(
        unit_summary,
        UNIT_SUMMARY_NPY,
        UNIT_SUMMARY_CSV,
    )

    new_mask_count = int(
        len(
            list(
                MASK_ROOT.glob(
                    "*/*/*.npz"
                )
            )
        )
    )

    if new_mask_count != (
        EXPECTED_NEW_MASKS
    ):
        raise AssertionError(
            f"New prediction masks="
            f"{new_mask_count}, expected="
            f"{EXPECTED_NEW_MASKS}"
        )

    manifest = {
        "status": "passed",
        "created_at": datetime.now().isoformat(
            timespec="seconds"
        ),
        "project_root": str(
            PROJECT_ROOT
        ),
        "result_directory": str(
            RESULT_DIR
        ),
        "benchmark_regenerated": False,
        "injection_regenerated": False,
        "ground_truth_regenerated": False,
        "detector_variants": [
            {
                **variant_metadata(
                    variant
                ),
            }
            for variant in VARIANTS
        ],
        "fixed_parameters": {
            "k": K,
            "tau": TAU,
            "center_weight": (
                CENTER_WEIGHT
            ),
            "boundary_weight": (
                BOUNDARY_WEIGHT
            ),
            "minimum_reference_valid_count": (
                MIN_REFERENCE_VALID_COUNT
            ),
        },
        "input_hashes": {
            "formal_runner": sha256_file(
                FORMAL_RUNNER_PATH
            ),
            "case_index": (
                case_index_sha256
            ),
            "time_ground_truth": sha256_file(
                TIME_GT_PATH
            ),
            "event_ground_truth": sha256_file(
                EVENT_GT_PATH
            ),
            "benchmark_audit": (
                benchmark_audit_sha256
            ),
            "formal_time": sha256_file(
                FORMAL_TIME_PATH
            ),
            "formal_case": sha256_file(
                FORMAL_CASE_PATH
            ),
            "formal_audit": (
                formal_audit_sha256
            ),
            "k_sensitivity_freeze_audit": sha256_file(
                K_FREEZE_AUDIT_PATH
            ),
        },
        "counts": {
            "variants": int(
                EXPECTED_VARIANT_COUNT
            ),
            "reused_formal_variants": 1,
            "new_computed_variants": int(
                len(
                    NEW_VARIANTS
                )
            ),
            "cases_per_variant": (
                EXPECTED_CASES
            ),
            "time_rows_per_variant": (
                EXPECTED_TIME_ROWS_PER_VARIANT
            ),
            "combined_case_rows": int(
                len(
                    combined_case
                )
            ),
            "combined_time_rows": int(
                len(
                    combined_time
                )
            ),
            "new_prediction_masks": (
                new_mask_count
            ),
            "reused_formal_prediction_masks": (
                EXPECTED_CASES
            ),
            "overall_summary_rows": int(
                len(
                    summary
                )
            ),
            "unit_summary_rows": int(
                len(
                    unit_summary
                )
            ),
        },
        "verification": {
            "same_case_keys_all_variants": True,
            "same_time_keys_all_variants": True,
            "same_ground_truth_all_variants": True,
            "formal_A0_reused_without_rerun": True,
            "references_fitted_from_generated_data": False,
            "meanstd_reference_from_original_stage4": True,
            "positive_gt_at_invalid_rows": 0,
            "all_prediction_masks_exist": True,
        },
        "unit_manifests": (
            unit_manifests
        ),
        "output_hashes": {
            "combined_time": sha256_file(
                TIME_NPY
            ),
            "combined_case": sha256_file(
                CASE_NPY
            ),
            "overall_summary": sha256_file(
                SUMMARY_NPY
            ),
            "unit_summary": sha256_file(
                UNIT_SUMMARY_NPY
            ),
        },
        "next_required_step": (
            "Independently recompute all six ablation variants, "
            "audit every prediction mask and verify exact A0 equality "
            "with Stage-16b before interpreting component contributions."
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

    print("\n" + "=" * 120)
    print(
        "STAGE 18A COMPLETE COMPONENT ABLATION PASSED"
    )
    print("=" * 120)
    print(
        f"Variants               : "
        f"{[v.variant_id for v in VARIANTS]}"
    )
    print(
        f"Reused formal variants : 1"
    )
    print(
        f"New computed variants  : "
        f"{len(NEW_VARIANTS)}"
    )
    print(
        f"Cases per variant      : "
        f"{EXPECTED_CASES:,}"
    )
    print(
        f"Time rows per variant  : "
        f"{EXPECTED_TIME_ROWS_PER_VARIANT:,}"
    )
    print(
        f"Combined case rows     : "
        f"{len(combined_case):,}"
    )
    print(
        f"Combined time rows     : "
        f"{len(combined_time):,}"
    )
    print(
        f"New prediction masks   : "
        f"{new_mask_count:,}"
    )
    print(
        f"Overall summary rows   : "
        f"{len(summary):,}"
    )
    print(
        f"Unit summary rows      : "
        f"{len(unit_summary):,}"
    )

    display_columns = [
        "variant_id",
        "core_event_time_detection_rate",
        "core_event_any_detection_rate",
        "core_event_majority_detection_rate",
        "boundary_conditional_incremental_trigger_rate",
        "clean_control_background_alert_rate",
        "all_clean_copy_background_alert_rate",
        "invalid_time_rows",
    ]

    print(
        "\nCOMPONENT ABLATION OVERALL SUMMARY"
    )

    print(
        summary[
            display_columns
        ].to_string(
            index=False
        )
    )

    print(
        f"\nSummary NPY  : {SUMMARY_NPY}"
    )
    print(
        f"Manifest JSON: {MANIFEST_JSON}"
    )


if __name__ == "__main__":
    main()
