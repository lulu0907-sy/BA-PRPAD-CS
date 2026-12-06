# -*- coding: utf-8 -*-
"""Stage 19a: preflight and freeze the missing-date/cloud-occlusion design.

This stage does not rerun BA-PRPAD and does not regenerate the frozen
semisynthetic benchmark. It validates the passed benchmark/formal-result/
component-ablation chain, then freezes a deterministic robustness design for
the same 576 cases.

Perturbation families
---------------------
R00
    Frozen unperturbed baseline.

D10, D20, D30
    Remove 10%, 20%, or 30% of originally evaluable parcel dates. Entire
    parcel dates are made unavailable. Three deterministic replicates are
    frozen for each level.

C10, C20, C30
    Mask 10%, 20%, or 30% of valid target-parcel pixels at every retained
    date. Center and boundary pixels are sampled separately so the original
    zone proportions are preserved. Three deterministic replicates are frozen
    for each level.

DC20C20
    Combined stress condition: remove 20% of evaluable dates and mask 20% of
    valid pixels at every remaining date. Three deterministic replicates are
    frozen.

Total conditions
----------------
1 baseline + 9 date-dropout + 9 cloud-occlusion + 3 combined = 22.

The frozen benchmark contains 21,333 parcel-time rows. The formal BA-PRPAD
reference-valid subset contains 20,693 evaluable rows and 640 invalid rows.
Stage 19 preserves this distinction explicitly.

Important interpretation
------------------------
- The cloud experiment is a deterministic, temporally varying,
  center/boundary-stratified valid-pixel occlusion proxy. It is not claimed to
  reproduce the geometry or radiometry of real cloud masks.
- Date removal is allowed to remove injected-event dates. Later metrics must
  report event-observation retention and evaluate event detection only on
  retained/evaluable event dates.
- Reference statistics remain frozen and are never fitted from perturbed or
  generated observations.
- The same frozen 576 cases, injections, event windows, K=2.0, tau=0.40,
  center weight=1.0, and boundary weight=1.5 are retained.
- Clean-control alert rate remains background alert burden, not confirmed FPR.

Outputs
-------
output_npy_v1/19_missing_cloud_robustness_v1/design_freeze_v1/
    robustness_scenario_registry.npy/.csv
    robustness_case_scenario_schedule.npy/.csv
    robustness_scenario_summary.npy/.csv
    robustness_unit_scenario_summary.npy/.csv
    robustness_design_freeze_audit.json

The schedule table stores deterministic seeds, date-drop indices and compact
occlusion hashes. Stage 19b will independently regenerate the exact masks from
these frozen seeds and execute the detector.
"""

from __future__ import annotations

import hashlib
import json
import math
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from npy_table_io import read_table, save_dataframe_npy


MASTER_SEED_TEXT = "BA_PRPAD_STAGE19_ROBUSTNESS_V1"
MASTER_SEED_SHA256 = hashlib.sha256(
    MASTER_SEED_TEXT.encode("utf-8")
).hexdigest()

MISSING_LEVELS = (
    0.10,
    0.20,
    0.30,
)
CLOUD_LEVELS = (
    0.10,
    0.20,
    0.30,
)
REPLICATES = (
    1,
    2,
    3,
)

COMBINED_MISSING_RATE = 0.20
COMBINED_CLOUD_RATE = 0.20

EXPECTED_CASES = 576
EXPECTED_CASES_PER_UNIT = 96
EXPECTED_CASES_PER_TYPE = 192
EXPECTED_SCENARIOS = 22
EXPECTED_CASE_SCENARIO_ROWS = (
    EXPECTED_CASES
    * EXPECTED_SCENARIOS
)
EXPECTED_UNIT_SCENARIO_ROWS = (
    6
    * EXPECTED_SCENARIOS
)
EXPECTED_BASELINE_TIME_ROWS = 21333
EXPECTED_BASELINE_EVALUABLE_TIME_ROWS = 20693
EXPECTED_BASELINE_INVALID_TIME_ROWS = 640

MIN_RETAINED_CENTER_PIXELS = 1
MIN_RETAINED_BOUNDARY_PIXELS = 1
MAX_EVENT_ALL_DROPPED_RATE = 0.15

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

FORCE = False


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


ROOT = resolve_project_root()
OUTPUT_ROOT = ROOT / "output_npy_v1"

BENCHMARK_ROOT = (
    OUTPUT_ROOT
    / "12_semisynthetic_benchmark_v1"
)
GENERATED_ROOT = (
    BENCHMARK_ROOT
    / "generated_cases_v1"
)
CASE_INDEX_PATH = (
    GENERATED_ROOT
    / "full_generated_case_index.npy"
)
BENCHMARK_AUDIT_PATH = (
    BENCHMARK_ROOT
    / "independent_audit_full_v1"
    / "full_benchmark_independent_audit.json"
)

FORMAL_ROOT = (
    OUTPUT_ROOT
    / "16_full_benchmark_results_v1"
    / "full_benchmark_five_methods"
    / "ba_prpad_k2p0_tau0p4_bw1p5"
)
FORMAL_TIME_PATH = (
    FORMAL_ROOT
    / "ba_prpad_full_time_predictions.npy"
)
FORMAL_CASE_PATH = (
    FORMAL_ROOT
    / "ba_prpad_full_case_summary.npy"
)
FORMAL_AUDIT_PATH = (
    FORMAL_ROOT
    / "ba_prpad_full_run_audit.json"
)

STAGE18C_AUDIT_PATH = (
    OUTPUT_ROOT
    / "18_component_ablation_v1"
    / "final_freeze_v1"
    / "component_ablation_final_freeze_audit.json"
)

RESULT_ROOT = (
    OUTPUT_ROOT
    / "19_missing_cloud_robustness_v1"
)
OUT_DIR = (
    RESULT_ROOT
    / "design_freeze_v1"
)

SCENARIO_NPY = (
    OUT_DIR
    / "robustness_scenario_registry.npy"
)
SCENARIO_CSV = (
    OUT_DIR
    / "robustness_scenario_registry.csv"
)

SCHEDULE_NPY = (
    OUT_DIR
    / "robustness_case_scenario_schedule.npy"
)
SCHEDULE_CSV = (
    OUT_DIR
    / "robustness_case_scenario_schedule.csv"
)

SUMMARY_NPY = (
    OUT_DIR
    / "robustness_scenario_summary.npy"
)
SUMMARY_CSV = (
    OUT_DIR
    / "robustness_scenario_summary.csv"
)

UNIT_SUMMARY_NPY = (
    OUT_DIR
    / "robustness_unit_scenario_summary.npy"
)
UNIT_SUMMARY_CSV = (
    OUT_DIR
    / "robustness_unit_scenario_summary.csv"
)

AUDIT_JSON = (
    OUT_DIR
    / "robustness_design_freeze_audit.json"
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


def normalize_year(value: Any) -> str:
    text = str(value)

    if text.endswith(".0"):
        text = text[:-2]

    return text


def scalar(
    data: np.lib.npyio.NpzFile,
    key: str,
) -> Any:
    return np.asarray(
        data[key]
    ).item()


def deterministic_seed(
    *,
    case_uid: str,
    scenario_id: str,
) -> int:
    payload = (
        MASTER_SEED_TEXT
        + "::"
        + case_uid
        + "::"
        + scenario_id
    ).encode("utf-8")

    digest = hashlib.sha256(
        payload
    ).digest()

    return int.from_bytes(
        digest[:8],
        byteorder="little",
        signed=False,
    ) % (
        2**32
    )


def encode_indices(
    indices: np.ndarray,
) -> str:
    indices = np.asarray(
        indices,
        dtype=np.int64,
    )

    if indices.size == 0:
        return ""

    return ",".join(
        str(
            int(value)
        )
        for value in indices.tolist()
    )


def mask_signature(
    *,
    dropped_dates: np.ndarray,
    cloud_masks: list[
        tuple[int, np.ndarray]
    ],
) -> str:
    digest = hashlib.sha256()
    digest.update(
        np.asarray(
            dropped_dates,
            dtype=np.int32,
        ).tobytes()
    )

    for time_index, pixel_indices in (
        cloud_masks
    ):
        digest.update(
            np.asarray(
                [time_index],
                dtype=np.int32,
            ).tobytes()
        )
        digest.update(
            np.asarray(
                pixel_indices,
                dtype=np.int32,
            ).tobytes()
        )

    return digest.hexdigest()


def scenario_registry() -> pd.DataFrame:
    rows: list[
        dict[str, Any]
    ] = [
        {
            "scenario_id": "R00_BASELINE",
            "family": "baseline",
            "severity_label": "0%",
            "replicate": 0,
            "missing_date_rate": 0.0,
            "cloud_pixel_rate": 0.0,
            "is_baseline": True,
            "description": (
                "Frozen unperturbed BA-PRPAD baseline; "
                "formal Stage-16b result will be reused."
            ),
        }
    ]

    for level in MISSING_LEVELS:
        percent = int(
            round(
                100.0
                * level
            )
        )

        for replicate in REPLICATES:
            rows.append(
                {
                    "scenario_id": (
                        f"D{percent:02d}_R{replicate}"
                    ),
                    "family": (
                        "missing_dates"
                    ),
                    "severity_label": (
                        f"{percent}%"
                    ),
                    "replicate": (
                        replicate
                    ),
                    "missing_date_rate": (
                        level
                    ),
                    "cloud_pixel_rate": 0.0,
                    "is_baseline": False,
                    "description": (
                        f"Drop {percent}% of originally "
                        "evaluable parcel dates."
                    ),
                }
            )

    for level in CLOUD_LEVELS:
        percent = int(
            round(
                100.0
                * level
            )
        )

        for replicate in REPLICATES:
            rows.append(
                {
                    "scenario_id": (
                        f"C{percent:02d}_R{replicate}"
                    ),
                    "family": (
                        "cloud_occlusion_proxy"
                    ),
                    "severity_label": (
                        f"{percent}%"
                    ),
                    "replicate": (
                        replicate
                    ),
                    "missing_date_rate": 0.0,
                    "cloud_pixel_rate": (
                        level
                    ),
                    "is_baseline": False,
                    "description": (
                        f"Mask {percent}% of valid target-parcel "
                        "pixels at every retained date, sampled "
                        "separately within center and boundary zones."
                    ),
                }
            )

    for replicate in REPLICATES:
        rows.append(
            {
                "scenario_id": (
                    f"DC20C20_R{replicate}"
                ),
                "family": (
                    "combined_missing_cloud"
                ),
                "severity_label": (
                    "20% dates + 20% pixels"
                ),
                "replicate": (
                    replicate
                ),
                "missing_date_rate": (
                    COMBINED_MISSING_RATE
                ),
                "cloud_pixel_rate": (
                    COMBINED_CLOUD_RATE
                ),
                "is_baseline": False,
                "description": (
                    "Drop 20% of evaluable dates and mask "
                    "20% of valid pixels on retained dates."
                ),
            }
        )

    frame = pd.DataFrame(
        rows
    )

    if len(frame) != (
        EXPECTED_SCENARIOS
    ):
        raise AssertionError(
            f"Scenario count={len(frame)}, "
            f"expected={EXPECTED_SCENARIOS}"
        )

    if frame[
        "scenario_id"
    ].duplicated().any():
        raise AssertionError(
            "Duplicate scenario IDs."
        )

    return frame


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
            "Clean-case SHA256 mismatch."
        )

    if sha256_file(
        reference_path
    ) != str(
        row[
            "reference_sha256"
        ]
    ):
        raise AssertionError(
            "Reference SHA256 mismatch."
        )

    if sha256_file(
        injected_path
    ) != str(
        row[
            "injected_case_sha256"
        ]
    ):
        raise AssertionError(
            "Injected-case SHA256 mismatch."
        )

    with np.load(
        clean_path,
        allow_pickle=False,
    ) as clean:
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
        clean_uid = str(
            scalar(
                clean,
                "case_uid",
            )
        )

    with np.load(
        reference_path,
        allow_pickle=False,
    ) as reference:
        reference_location = np.asarray(
            reference[
                "reference_median"
            ],
            dtype=np.float64,
        )
        reference_scale = np.asarray(
            reference[
                "reference_sigma_raw"
            ],
            dtype=np.float64,
        )
        reference_count = np.asarray(
            reference[
                "reference_valid_count"
            ],
            dtype=np.int32,
        )
        reference_uid = str(
            scalar(
                reference,
                "case_uid",
            )
        )

    with np.load(
        injected_path,
        allow_pickle=False,
    ) as injected:
        injected_valid_mask = np.asarray(
            injected[
                "valid_mask"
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
        injected_uid = str(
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
        clean_uid
        == reference_uid
        == injected_uid
        == case_uid
    ):
        raise AssertionError(
            "Case UID differs across frozen files."
        )

    if not np.array_equal(
        valid_mask,
        injected_valid_mask,
    ):
        raise AssertionError(
            "Clean/injected valid masks differ."
        )

    if valid_mask.ndim != 2:
        raise AssertionError(
            f"Valid mask must be 2-D: {valid_mask.shape}"
        )

    if center_mask.shape != (
        valid_mask.shape[
            0
        ],
    ):
        raise AssertionError(
            "Center-mask shape differs."
        )

    if boundary_mask.shape != (
        valid_mask.shape[
            0
        ],
    ):
        raise AssertionError(
            "Boundary-mask shape differs."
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

    time_count = (
        valid_mask.shape[
            1
        ]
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
        (
            injection_time_gt,
            "injection GT",
        ),
        (
            parcel_time_gt,
            "parcel GT",
        ),
    ):
        if vector.shape != (
            time_count,
        ):
            raise AssertionError(
                f"{label} shape differs."
            )

    reference_valid = (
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
            >= 10
        )
    )

    center_valid_count = (
        valid_mask[
            center_mask,
            :,
        ].sum(
            axis=0
        ).astype(
            np.int32
        )
    )
    boundary_valid_count = (
        valid_mask[
            boundary_mask,
            :,
        ].sum(
            axis=0
        ).astype(
            np.int32
        )
    )

    baseline_evaluable = (
        reference_valid
        & (
            center_valid_count
            > 0
        )
    )

    return {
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
        "reference_valid": (
            reference_valid
        ),
        "baseline_evaluable": (
            baseline_evaluable
        ),
        "center_valid_count": (
            center_valid_count
        ),
        "boundary_valid_count": (
            boundary_valid_count
        ),
        "injection_time_gt": (
            injection_time_gt
        ),
        "parcel_time_gt": (
            parcel_time_gt
        ),
    }


def choose_drop_dates(
    *,
    rng: np.random.Generator,
    baseline_evaluable: np.ndarray,
    missing_rate: float,
) -> np.ndarray:
    eligible = np.flatnonzero(
        baseline_evaluable
    )

    if missing_rate <= 0.0:
        return np.empty(
            0,
            dtype=np.int32,
        )

    if eligible.size <= 1:
        raise AssertionError(
            "Cannot drop dates while retaining at least one "
            "evaluable observation."
        )

    requested = int(
        math.floor(
            missing_rate
            * eligible.size
            + 0.5
        )
    )
    drop_count = min(
        max(
            requested,
            1,
        ),
        eligible.size - 1,
    )

    selected = np.sort(
        rng.choice(
            eligible,
            size=drop_count,
            replace=False,
        ).astype(
            np.int32
        )
    )

    return selected


def choose_zone_mask(
    *,
    rng: np.random.Generator,
    valid_indices: np.ndarray,
    rate: float,
    minimum_retained: int,
) -> np.ndarray:
    valid_indices = np.asarray(
        valid_indices,
        dtype=np.int32,
    )

    if rate <= 0.0 or (
        valid_indices.size == 0
    ):
        return np.empty(
            0,
            dtype=np.int32,
        )

    maximum_maskable = max(
        0,
        valid_indices.size
        - minimum_retained,
    )

    if maximum_maskable == 0:
        return np.empty(
            0,
            dtype=np.int32,
        )

    requested = int(
        math.floor(
            rate
            * valid_indices.size
            + 0.5
        )
    )
    mask_count = min(
        max(
            requested,
            1,
        ),
        maximum_maskable,
    )

    return np.sort(
        rng.choice(
            valid_indices,
            size=mask_count,
            replace=False,
        ).astype(
            np.int32
        )
    )


def build_case_scenario_row(
    *,
    case_row: pd.Series,
    arrays: dict[str, Any],
    scenario_row: pd.Series,
) -> dict[str, Any]:
    scenario_id = str(
        scenario_row[
            "scenario_id"
        ]
    )
    missing_rate = float(
        scenario_row[
            "missing_date_rate"
        ]
    )
    cloud_rate = float(
        scenario_row[
            "cloud_pixel_rate"
        ]
    )
    case_uid = str(
        case_row[
            "case_uid"
        ]
    )
    seed = deterministic_seed(
        case_uid=case_uid,
        scenario_id=scenario_id,
    )
    rng = np.random.default_rng(
        seed
    )

    baseline_evaluable = np.asarray(
        arrays[
            "baseline_evaluable"
        ],
        dtype=bool,
    )
    valid_mask = np.asarray(
        arrays[
            "valid_mask"
        ],
        dtype=bool,
    )
    center_mask = np.asarray(
        arrays[
            "center_mask"
        ],
        dtype=bool,
    )
    boundary_mask = np.asarray(
        arrays[
            "boundary_mask"
        ],
        dtype=bool,
    )
    injection_time_gt = np.asarray(
        arrays[
            "injection_time_gt"
        ],
        dtype=bool,
    )
    parcel_time_gt = np.asarray(
        arrays[
            "parcel_time_gt"
        ],
        dtype=bool,
    )

    dropped_dates = choose_drop_dates(
        rng=rng,
        baseline_evaluable=(
            baseline_evaluable
        ),
        missing_rate=(
            missing_rate
        ),
    )

    perturbed_valid = valid_mask.copy()

    if dropped_dates.size:
        perturbed_valid[
            :,
            dropped_dates,
        ] = False

    cloud_masks: list[
        tuple[int, np.ndarray]
    ] = []
    cloud_masked_observations = 0

    if cloud_rate > 0.0:
        dropped_set = set(
            int(
                value
            )
            for value in dropped_dates.tolist()
        )

        for time_index in np.flatnonzero(
            baseline_evaluable
        ):
            time_index = int(
                time_index
            )

            if time_index in dropped_set:
                continue

            center_valid_indices = np.flatnonzero(
                perturbed_valid[
                    :,
                    time_index,
                ]
                & center_mask
            ).astype(
                np.int32
            )
            boundary_valid_indices = np.flatnonzero(
                perturbed_valid[
                    :,
                    time_index,
                ]
                & boundary_mask
            ).astype(
                np.int32
            )

            center_to_mask = choose_zone_mask(
                rng=rng,
                valid_indices=(
                    center_valid_indices
                ),
                rate=cloud_rate,
                minimum_retained=(
                    MIN_RETAINED_CENTER_PIXELS
                ),
            )
            boundary_to_mask = choose_zone_mask(
                rng=rng,
                valid_indices=(
                    boundary_valid_indices
                ),
                rate=cloud_rate,
                minimum_retained=(
                    MIN_RETAINED_BOUNDARY_PIXELS
                ),
            )

            masked_pixels = np.sort(
                np.concatenate(
                    [
                        center_to_mask,
                        boundary_to_mask,
                    ]
                ).astype(
                    np.int32
                )
            )

            if masked_pixels.size:
                if not perturbed_valid[
                    masked_pixels,
                    time_index,
                ].all():
                    raise AssertionError(
                        "Cloud proxy selected an invalid observation."
                    )

                perturbed_valid[
                    masked_pixels,
                    time_index,
                ] = False
                cloud_masked_observations += int(
                    masked_pixels.size
                )
                cloud_masks.append(
                    (
                        time_index,
                        masked_pixels,
                    )
                )

    perturbed_center_count = (
        perturbed_valid[
            center_mask,
            :,
        ].sum(
            axis=0
        ).astype(
            np.int32
        )
    )
    perturbed_boundary_count = (
        perturbed_valid[
            boundary_mask,
            :,
        ].sum(
            axis=0
        ).astype(
            np.int32
        )
    )

    perturbed_evaluable = (
        arrays[
            "reference_valid"
        ]
        & (
            perturbed_center_count
            > 0
        )
    )

    baseline_evaluable_count = int(
        baseline_evaluable.sum()
    )
    perturbed_evaluable_count = int(
        perturbed_evaluable.sum()
    )

    baseline_valid_observations = int(
        valid_mask.sum()
    )
    retained_valid_observations = int(
        perturbed_valid.sum()
    )

    event_total = int(
        (
            injection_time_gt
            & baseline_evaluable
        ).sum()
    )
    retained_event = int(
        (
            injection_time_gt
            & perturbed_evaluable
        ).sum()
    )

    parcel_gt_total = int(
        (
            parcel_time_gt
            & baseline_evaluable
        ).sum()
    )
    retained_parcel_gt = int(
        (
            parcel_time_gt
            & perturbed_evaluable
        ).sum()
    )

    retained_center_on_evaluable = (
        perturbed_center_count[
            perturbed_evaluable
        ]
    )
    retained_boundary_on_evaluable = (
        perturbed_boundary_count[
            perturbed_evaluable
        ]
    )

    if retained_center_on_evaluable.size == 0:
        raise AssertionError(
            "Scenario removed all evaluable times."
        )

    if int(
        retained_center_on_evaluable.min()
    ) < MIN_RETAINED_CENTER_PIXELS:
        raise AssertionError(
            "Retained center-pixel minimum violated."
        )

    signature = mask_signature(
        dropped_dates=dropped_dates,
        cloud_masks=cloud_masks,
    )

    return {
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
        "parcel_uid": str(
            case_row[
                "parcel_uid"
            ]
        ),
        "case_uid": (
            case_uid
        ),
        "pilot_case_type": str(
            case_row[
                "pilot_case_type"
            ]
        ),
        "scenario_id": (
            scenario_id
        ),
        "family": str(
            scenario_row[
                "family"
            ]
        ),
        "severity_label": str(
            scenario_row[
                "severity_label"
            ]
        ),
        "replicate": int(
            scenario_row[
                "replicate"
            ]
        ),
        "missing_date_rate": (
            missing_rate
        ),
        "cloud_pixel_rate": (
            cloud_rate
        ),
        "deterministic_seed": (
            seed
        ),
        "baseline_time_count": int(
            len(
                arrays[
                    "time_columns"
                ]
            )
        ),
        "baseline_evaluable_time_count": (
            baseline_evaluable_count
        ),
        "dropped_date_count": int(
            dropped_dates.size
        ),
        "dropped_date_indices_zero_based": (
            encode_indices(
                dropped_dates
            )
        ),
        "perturbed_evaluable_time_count": (
            perturbed_evaluable_count
        ),
        "retained_evaluable_time_fraction": safe_ratio(
            perturbed_evaluable_count,
            baseline_evaluable_count,
        ),
        "baseline_valid_observations": (
            baseline_valid_observations
        ),
        "cloud_masked_valid_observations": (
            cloud_masked_observations
        ),
        "retained_valid_observations": (
            retained_valid_observations
        ),
        "retained_valid_observation_fraction": safe_ratio(
            retained_valid_observations,
            baseline_valid_observations,
        ),
        "event_time_count_baseline_evaluable": (
            event_total
        ),
        "event_time_count_retained": (
            retained_event
        ),
        "event_time_retention_fraction": (
            safe_ratio(
                retained_event,
                event_total,
            )
            if event_total > 0
            else np.nan
        ),
        "event_all_dropped": bool(
            event_total > 0
            and retained_event == 0
        ),
        "parcel_positive_gt_count_baseline_evaluable": (
            parcel_gt_total
        ),
        "parcel_positive_gt_count_retained": (
            retained_parcel_gt
        ),
        "parcel_positive_gt_retention_fraction": (
            safe_ratio(
                retained_parcel_gt,
                parcel_gt_total,
            )
            if parcel_gt_total > 0
            else np.nan
        ),
        "minimum_retained_center_pixels": int(
            retained_center_on_evaluable.min()
        ),
        "median_retained_center_pixels": float(
            np.median(
                retained_center_on_evaluable
            )
        ),
        "minimum_retained_boundary_pixels": (
            int(
                retained_boundary_on_evaluable.min()
            )
            if retained_boundary_on_evaluable.size
            else 0
        ),
        "median_retained_boundary_pixels": (
            float(
                np.median(
                    retained_boundary_on_evaluable
                )
            )
            if retained_boundary_on_evaluable.size
            else 0.0
        ),
        "cloud_affected_time_count": int(
            len(
                cloud_masks
            )
        ),
        "perturbation_signature_sha256": (
            signature
        ),
        "clean_case_sha256": str(
            case_row[
                "clean_case_sha256"
            ]
        ),
        "reference_sha256": str(
            case_row[
                "reference_sha256"
            ]
        ),
        "injected_case_sha256": str(
            case_row[
                "injected_case_sha256"
            ]
        ),
    }


def safe_ratio(
    numerator: int | float,
    denominator: int | float,
) -> float:
    if not denominator:
        return np.nan

    return float(
        numerator
    ) / float(
        denominator
    )


def summarize_schedule(
    schedule: pd.DataFrame,
) -> pd.DataFrame:
    rows: list[
        dict[str, Any]
    ] = []

    for scenario_id, subset in (
        schedule.groupby(
            "scenario_id",
            sort=False,
        )
    ):
        core = subset[
            subset[
                "pilot_case_type"
            ].eq(
                "core_level_shift"
            )
        ]
        boundary = subset[
            subset[
                "pilot_case_type"
            ].eq(
                "boundary_only"
            )
        ]

        rows.append(
            {
                "scenario_id": (
                    scenario_id
                ),
                "family": str(
                    subset[
                        "family"
                    ].iloc[
                        0
                    ]
                ),
                "severity_label": str(
                    subset[
                        "severity_label"
                    ].iloc[
                        0
                    ]
                ),
                "replicate": int(
                    subset[
                        "replicate"
                    ].iloc[
                        0
                    ]
                ),
                "missing_date_rate": float(
                    subset[
                        "missing_date_rate"
                    ].iloc[
                        0
                    ]
                ),
                "cloud_pixel_rate": float(
                    subset[
                        "cloud_pixel_rate"
                    ].iloc[
                        0
                    ]
                ),
                "case_count": int(
                    len(
                        subset
                    )
                ),
                "baseline_evaluable_time_rows": int(
                    subset[
                        "baseline_evaluable_time_count"
                    ].sum()
                ),
                "perturbed_evaluable_time_rows": int(
                    subset[
                        "perturbed_evaluable_time_count"
                    ].sum()
                ),
                "retained_evaluable_time_fraction": safe_ratio(
                    int(
                        subset[
                            "perturbed_evaluable_time_count"
                        ].sum()
                    ),
                    int(
                        subset[
                            "baseline_evaluable_time_count"
                        ].sum()
                    ),
                ),
                "baseline_valid_observations": int(
                    subset[
                        "baseline_valid_observations"
                    ].sum()
                ),
                "retained_valid_observations": int(
                    subset[
                        "retained_valid_observations"
                    ].sum()
                ),
                "retained_valid_observation_fraction": safe_ratio(
                    int(
                        subset[
                            "retained_valid_observations"
                        ].sum()
                    ),
                    int(
                        subset[
                            "baseline_valid_observations"
                        ].sum()
                    ),
                ),
                "cloud_masked_valid_observations": int(
                    subset[
                        "cloud_masked_valid_observations"
                    ].sum()
                ),
                "core_event_times_baseline": int(
                    core[
                        "event_time_count_baseline_evaluable"
                    ].sum()
                ),
                "core_event_times_retained": int(
                    core[
                        "event_time_count_retained"
                    ].sum()
                ),
                "core_event_time_retention_fraction": safe_ratio(
                    int(
                        core[
                            "event_time_count_retained"
                        ].sum()
                    ),
                    int(
                        core[
                            "event_time_count_baseline_evaluable"
                        ].sum()
                    ),
                ),
                "core_cases_with_all_event_times_dropped": int(
                    core[
                        "event_all_dropped"
                    ].astype(bool).sum()
                ),
                "core_event_all_dropped_case_rate": safe_ratio(
                    int(
                        core[
                            "event_all_dropped"
                        ].astype(bool).sum()
                    ),
                    len(
                        core
                    ),
                ),
                "boundary_cases_with_all_event_times_dropped": int(
                    boundary[
                        "event_all_dropped"
                    ].astype(bool).sum()
                ),
                "minimum_retained_center_pixels": int(
                    subset[
                        "minimum_retained_center_pixels"
                    ].min()
                ),
                "minimum_retained_boundary_pixels": int(
                    subset[
                        "minimum_retained_boundary_pixels"
                    ].min()
                ),
                "unique_perturbation_signatures": int(
                    subset[
                        "perturbation_signature_sha256"
                    ].nunique()
                ),
            }
        )

    return pd.DataFrame(
        rows
    )


def summarize_units(
    schedule: pd.DataFrame,
) -> pd.DataFrame:
    rows: list[
        dict[str, Any]
    ] = []

    for (
        experiment_id,
        scenario_id,
    ), subset in schedule.groupby(
        [
            "experiment_id",
            "scenario_id",
        ],
        sort=False,
    ):
        core = subset[
            subset[
                "pilot_case_type"
            ].eq(
                "core_level_shift"
            )
        ]

        rows.append(
            {
                "experiment_id": (
                    experiment_id
                ),
                "scenario_id": (
                    scenario_id
                ),
                "family": str(
                    subset[
                        "family"
                    ].iloc[
                        0
                    ]
                ),
                "severity_label": str(
                    subset[
                        "severity_label"
                    ].iloc[
                        0
                    ]
                ),
                "replicate": int(
                    subset[
                        "replicate"
                    ].iloc[
                        0
                    ]
                ),
                "case_count": int(
                    len(
                        subset
                    )
                ),
                "retained_evaluable_time_fraction": safe_ratio(
                    int(
                        subset[
                            "perturbed_evaluable_time_count"
                        ].sum()
                    ),
                    int(
                        subset[
                            "baseline_evaluable_time_count"
                        ].sum()
                    ),
                ),
                "retained_valid_observation_fraction": safe_ratio(
                    int(
                        subset[
                            "retained_valid_observations"
                        ].sum()
                    ),
                    int(
                        subset[
                            "baseline_valid_observations"
                        ].sum()
                    ),
                ),
                "core_event_time_retention_fraction": safe_ratio(
                    int(
                        core[
                            "event_time_count_retained"
                        ].sum()
                    ),
                    int(
                        core[
                            "event_time_count_baseline_evaluable"
                        ].sum()
                    ),
                ),
                "core_cases_with_all_event_times_dropped": int(
                    core[
                        "event_all_dropped"
                    ].astype(bool).sum()
                ),
                "minimum_retained_center_pixels": int(
                    subset[
                        "minimum_retained_center_pixels"
                    ].min()
                ),
            }
        )

    return pd.DataFrame(
        rows
    )


def validate_design(
    *,
    scenarios: pd.DataFrame,
    schedule: pd.DataFrame,
    summary: pd.DataFrame,
    unit_summary: pd.DataFrame,
) -> dict[str, Any]:
    if len(
        schedule
    ) != EXPECTED_CASE_SCENARIO_ROWS:
        raise AssertionError(
            f"Case-scenario rows={len(schedule)}, "
            f"expected={EXPECTED_CASE_SCENARIO_ROWS}"
        )

    if len(
        summary
    ) != EXPECTED_SCENARIOS:
        raise AssertionError(
            "Scenario-summary row count differs."
        )

    if len(
        unit_summary
    ) != EXPECTED_UNIT_SCENARIO_ROWS:
        raise AssertionError(
            "Unit-scenario row count differs."
        )

    if schedule[
        [
            "case_uid",
            "scenario_id",
        ]
    ].duplicated().any():
        raise AssertionError(
            "Duplicate case/scenario keys."
        )

    cases_per_scenario = schedule.groupby(
        "scenario_id"
    )[
        "case_uid"
    ].nunique()

    if not cases_per_scenario.eq(
        EXPECTED_CASES
    ).all():
        raise AssertionError(
            "A scenario does not contain all 576 cases."
        )

    scenarios_per_case = schedule.groupby(
        "case_uid"
    )[
        "scenario_id"
    ].nunique()

    if not scenarios_per_case.eq(
        EXPECTED_SCENARIOS
    ).all():
        raise AssertionError(
            "A case does not contain all 22 scenarios."
        )

    unit_case_counts = schedule.groupby(
        [
            "experiment_id",
            "scenario_id",
        ]
    )[
        "case_uid"
    ].nunique()

    if not unit_case_counts.eq(
        EXPECTED_CASES_PER_UNIT
    ).all():
        raise AssertionError(
            "A unit/scenario does not contain 96 cases."
        )

    type_counts = schedule.groupby(
        [
            "scenario_id",
            "pilot_case_type",
        ]
    )[
        "case_uid"
    ].nunique()

    if not type_counts.eq(
        EXPECTED_CASES_PER_TYPE
    ).all():
        raise AssertionError(
            "A scenario/case-type cell does not contain 192 cases."
        )

    if not schedule[
        "minimum_retained_center_pixels"
    ].ge(
        MIN_RETAINED_CENTER_PIXELS
    ).all():
        raise AssertionError(
            "A scenario violates retained-center-pixel policy."
        )

    baseline = summary[
        summary[
            "scenario_id"
        ].eq(
            "R00_BASELINE"
        )
    ]

    if len(
        baseline
    ) != 1:
        raise AssertionError(
            "Baseline scenario is not unique."
        )

    baseline_row = baseline.iloc[
        0
    ]

    if int(
        baseline_row[
            "baseline_evaluable_time_rows"
        ]
    ) != EXPECTED_BASELINE_EVALUABLE_TIME_ROWS:
        raise AssertionError(
            f"Baseline evaluable rows="
            f"{int(baseline_row['baseline_evaluable_time_rows'])}, "
            f"expected={EXPECTED_BASELINE_EVALUABLE_TIME_ROWS}"
        )

    if int(
        baseline_row[
            "perturbed_evaluable_time_rows"
        ]
    ) != EXPECTED_BASELINE_EVALUABLE_TIME_ROWS:
        raise AssertionError(
            f"Baseline perturbed-evaluable rows="
            f"{int(baseline_row['perturbed_evaluable_time_rows'])}, "
            f"expected={EXPECTED_BASELINE_EVALUABLE_TIME_ROWS}"
        )

    baseline_total_time_rows = int(
        schedule[
            schedule[
                "scenario_id"
            ].eq(
                "R00_BASELINE"
            )
        ][
            "baseline_time_count"
        ].sum()
    )

    if baseline_total_time_rows != EXPECTED_BASELINE_TIME_ROWS:
        raise AssertionError(
            f"Baseline total time rows={baseline_total_time_rows}, "
            f"expected={EXPECTED_BASELINE_TIME_ROWS}"
        )

    if (
        baseline_total_time_rows
        - int(
            baseline_row[
                "baseline_evaluable_time_rows"
            ]
        )
    ) != EXPECTED_BASELINE_INVALID_TIME_ROWS:
        raise AssertionError(
            "Baseline invalid-time total differs from the "
            "formal 640-row count."
        )

    if int(
        baseline_row[
            "cloud_masked_valid_observations"
        ]
    ) != 0:
        raise AssertionError(
            "Baseline contains cloud masking."
        )

    if not summary[
        "core_event_all_dropped_case_rate"
    ].le(
        MAX_EVENT_ALL_DROPPED_RATE
        + 1e-12
    ).all():
        offenders = summary[
            summary[
                "core_event_all_dropped_case_rate"
            ].gt(
                MAX_EVENT_ALL_DROPPED_RATE
                + 1e-12
            )
        ][
            [
                "scenario_id",
                "core_event_all_dropped_case_rate",
            ]
        ]

        raise AssertionError(
            "Event-all-dropped rate exceeds design limit:\n"
            + offenders.to_string(
                index=False
            )
        )

    # Replicates should not collapse to the same full perturbation schedule.
    duplicate_replicate_groups = []

    nonbaseline = schedule[
        ~schedule[
            "scenario_id"
        ].eq(
            "R00_BASELINE"
        )
    ].copy()

    nonbaseline[
        "severity_key"
    ] = (
        nonbaseline[
            "family"
        ].astype(str)
        + "::"
        + nonbaseline[
            "missing_date_rate"
        ].map(
            lambda value: (
                f"{float(value):.2f}"
            )
        )
        + "::"
        + nonbaseline[
            "cloud_pixel_rate"
        ].map(
            lambda value: (
                f"{float(value):.2f}"
            )
        )
    )

    for (
        case_uid,
        severity_key,
    ), subset in nonbaseline.groupby(
        [
            "case_uid",
            "severity_key",
        ]
    ):
        if len(
            subset
        ) != 3:
            raise AssertionError(
                "Replicate group does not contain three rows."
            )

        if subset[
            "perturbation_signature_sha256"
        ].nunique() < 2:
            duplicate_replicate_groups.append(
                (
                    case_uid,
                    severity_key,
                )
            )

    duplicate_rate = safe_ratio(
        len(
            duplicate_replicate_groups
        ),
        int(
            nonbaseline.groupby(
                [
                    "case_uid",
                    "severity_key",
                ]
            ).ngroups
        ),
    )

    if duplicate_rate > 0.01:
        raise AssertionError(
            f"Too many replicate groups collapsed to identical "
            f"schedules: {duplicate_rate:.4%}"
        )

    return {
        "scenario_count": int(
            len(
                scenarios
            )
        ),
        "case_scenario_rows": int(
            len(
                schedule
            )
        ),
        "unit_scenario_rows": int(
            len(
                unit_summary
            )
        ),
        "baseline_total_time_rows": (
            baseline_total_time_rows
        ),
        "baseline_evaluable_time_rows": int(
            baseline_row[
                "perturbed_evaluable_time_rows"
            ]
        ),
        "baseline_invalid_time_rows": (
            EXPECTED_BASELINE_INVALID_TIME_ROWS
        ),
        "maximum_core_event_all_dropped_case_rate": float(
            summary[
                "core_event_all_dropped_case_rate"
            ].max()
        ),
        "minimum_retained_center_pixels": int(
            schedule[
                "minimum_retained_center_pixels"
            ].min()
        ),
        "minimum_retained_boundary_pixels": int(
            schedule[
                "minimum_retained_boundary_pixels"
            ].min()
        ),
        "replicate_groups_with_identical_full_schedule": int(
            len(
                duplicate_replicate_groups
            )
        ),
        "replicate_duplicate_group_rate": (
            duplicate_rate
        ),
    }


def main() -> None:
    print("=" * 120)
    print(
        "STAGE 19A — PREFLIGHT AND FREEZE "
        "MISSING-DATE / CLOUD-OCCLUSION ROBUSTNESS DESIGN"
    )
    print("=" * 120)
    print(f"Project root : {ROOT}")
    print(f"Output dir   : {OUT_DIR}")
    print(f"Master seed  : {MASTER_SEED_SHA256}")
    print(f"Force        : {FORCE}")
    print("=" * 120)

    inputs = (
        CASE_INDEX_PATH,
        BENCHMARK_AUDIT_PATH,
        FORMAL_TIME_PATH,
        FORMAL_CASE_PATH,
        FORMAL_AUDIT_PATH,
        STAGE18C_AUDIT_PATH,
    )

    for path in inputs:
        require_path(
            path
        )

    benchmark_audit = load_json(
        BENCHMARK_AUDIT_PATH
    )
    formal_audit = load_json(
        FORMAL_AUDIT_PATH
    )
    stage18c_audit = load_json(
        STAGE18C_AUDIT_PATH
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
            "Stage-18c final freeze",
            stage18c_audit,
        ),
    ):
        if audit.get(
            "status"
        ) != "passed":
            raise AssertionError(
                f"{label} did not pass."
            )

    final_outputs = (
        SCENARIO_NPY,
        SCENARIO_CSV,
        SCHEDULE_NPY,
        SCHEDULE_CSV,
        SUMMARY_NPY,
        SUMMARY_CSV,
        UNIT_SUMMARY_NPY,
        UNIT_SUMMARY_CSV,
        AUDIT_JSON,
    )

    existing = [
        path
        for path in final_outputs
        if path.exists()
    ]

    if existing and not FORCE:
        raise FileExistsError(
            "Stage-19a frozen design outputs already exist. "
            "Move only these files before rebuilding:\n"
            + "\n".join(
                str(
                    path
                )
                for path in existing
            )
        )

    if FORCE:
        for path in existing:
            path.unlink()

    case_index = read_table(
        CASE_INDEX_PATH
    )
    formal_time = read_table(
        FORMAL_TIME_PATH
    )
    formal_case = read_table(
        FORMAL_CASE_PATH
    )

    require_columns(
        case_index,
        {
            "year",
            "region",
            "experiment_id",
            "file",
            "parcel_id",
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
        case_index
    ) != EXPECTED_CASES:
        raise AssertionError(
            f"Generated cases={len(case_index)}, "
            f"expected={EXPECTED_CASES}"
        )

    if len(
        formal_case
    ) != EXPECTED_CASES:
        raise AssertionError(
            "Formal BA case count differs."
        )

    if len(
        formal_time
    ) != EXPECTED_BASELINE_TIME_ROWS:
        raise AssertionError(
            f"Formal BA time rows={len(formal_time)}, "
            f"expected={EXPECTED_BASELINE_TIME_ROWS}"
        )

    scenarios = scenario_registry()

    schedule_rows: list[
        dict[str, Any]
    ] = []

    ordered_cases = case_index.sort_values(
        [
            "year",
            "region",
            "pilot_case_type",
            "case_uid",
        ]
    ).reset_index(
        drop=True
    )

    for case_position, case_row in (
        ordered_cases.iterrows()
    ):
        arrays = load_case_arrays(
            case_row
        )

        for _, scenario_row in (
            scenarios.iterrows()
        ):
            schedule_rows.append(
                build_case_scenario_row(
                    case_row=case_row,
                    arrays=arrays,
                    scenario_row=scenario_row,
                )
            )

        print(
            f"[{case_position + 1:03d}/"
            f"{EXPECTED_CASES:03d}] "
            f"froze {EXPECTED_SCENARIOS} scenarios "
            f"{case_row['case_uid']}"
        )

    schedule = pd.DataFrame(
        schedule_rows
    ).sort_values(
        [
            "scenario_id",
            "year",
            "region",
            "pilot_case_type",
            "case_uid",
        ]
    ).reset_index(
        drop=True
    )

    summary = summarize_schedule(
        schedule
    )
    unit_summary = summarize_units(
        schedule
    )

    design_validation = validate_design(
        scenarios=scenarios,
        schedule=schedule,
        summary=summary,
        unit_summary=unit_summary,
    )

    OUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    save_table(
        scenarios,
        SCENARIO_NPY,
        SCENARIO_CSV,
    )
    save_table(
        schedule,
        SCHEDULE_NPY,
        SCHEDULE_CSV,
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

    audit_payload = {
        "status": "passed",
        "created_at": datetime.now().isoformat(
            timespec="seconds"
        ),
        "project_root": str(
            ROOT
        ),
        "output_directory": str(
            OUT_DIR
        ),
        "master_seed_text": (
            MASTER_SEED_TEXT
        ),
        "master_seed_sha256": (
            MASTER_SEED_SHA256
        ),
        "fixed_method_parameters": {
            "k": 2.0,
            "tau": 0.40,
            "center_weight": 1.0,
            "boundary_weight": 1.5,
            "minimum_reference_valid_count": 10,
        },
        "design": {
            "missing_date_levels": list(
                MISSING_LEVELS
            ),
            "cloud_pixel_levels": list(
                CLOUD_LEVELS
            ),
            "replicates_per_level": list(
                REPLICATES
            ),
            "combined_missing_rate": (
                COMBINED_MISSING_RATE
            ),
            "combined_cloud_rate": (
                COMBINED_CLOUD_RATE
            ),
            "scenario_count": (
                EXPECTED_SCENARIOS
            ),
            "cloud_model": (
                "Target-parcel valid-pixel occlusion proxy, "
                "sampled independently by retained date and "
                "stratified between center and boundary zones."
            ),
            "missing_date_model": (
                "Whole-date removal sampled from originally "
                "evaluable parcel dates."
            ),
            "event_dates_protected": False,
            "reference_statistics_recomputed": False,
        },
        "input_hashes": {
            "case_index": sha256_file(
                CASE_INDEX_PATH
            ),
            "benchmark_audit": sha256_file(
                BENCHMARK_AUDIT_PATH
            ),
            "formal_time": sha256_file(
                FORMAL_TIME_PATH
            ),
            "formal_case": sha256_file(
                FORMAL_CASE_PATH
            ),
            "formal_audit": sha256_file(
                FORMAL_AUDIT_PATH
            ),
            "stage18c_final_audit": sha256_file(
                STAGE18C_AUDIT_PATH
            ),
        },
        "counts": {
            **design_validation,
            "unique_cases": int(
                schedule[
                    "case_uid"
                ].nunique()
            ),
            "unique_units": int(
                schedule[
                    "experiment_id"
                ].nunique()
            ),
            "unique_case_types": int(
                schedule[
                    "pilot_case_type"
                ].nunique()
            ),
        },
        "verification": {
            "benchmark_regenerated": False,
            "injections_regenerated": False,
            "ground_truth_regenerated": False,
            "detector_rerun": False,
            "all_source_hashes_verified": True,
            "all_cases_have_all_scenarios": True,
            "all_unit_scenario_cells_have_96_cases": True,
            "all_scenario_case_type_cells_have_192_cases": True,
            "event_dates_protected": False,
            "positive_event_observation_retention_reported": True,
            "minimum_retained_center_pixel_policy_passed": True,
            "clean_control_metric_is_confirmed_fpr": False,
            "cloud_proxy_is_real_cloud_mask": False,
        },
        "output_hashes": {
            "scenario_registry": sha256_file(
                SCENARIO_NPY
            ),
            "case_scenario_schedule": sha256_file(
                SCHEDULE_NPY
            ),
            "scenario_summary": sha256_file(
                SUMMARY_NPY
            ),
            "unit_scenario_summary": sha256_file(
                UNIT_SUMMARY_NPY
            ),
        },
        "next_required_step": (
            "Run Stage 19b: independently regenerate every frozen "
            "date-drop/cloud mask from the stored seeds, apply the "
            "perturbations to clean and injected copies, execute "
            "BA-PRPAD, and checkpoint each year-region/scenario."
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
        "family",
        "missing_date_rate",
        "cloud_pixel_rate",
        "retained_evaluable_time_fraction",
        "retained_valid_observation_fraction",
        "core_event_time_retention_fraction",
        "core_cases_with_all_event_times_dropped",
        "minimum_retained_center_pixels",
    ]

    print("\n" + "=" * 120)
    print(
        "STAGE 19A ROBUSTNESS DESIGN FREEZE PASSED"
    )
    print("=" * 120)
    print(
        f"Frozen cases                  : "
        f"{EXPECTED_CASES:,}"
    )
    print(
        f"Frozen scenarios              : "
        f"{EXPECTED_SCENARIOS:,}"
    )
    print(
        f"Case-scenario rows            : "
        f"{len(schedule):,}"
    )
    print(
        f"Unit-scenario rows            : "
        f"{len(unit_summary):,}"
    )
    print(
        f"Baseline evaluable time rows  : "
        f"{design_validation['baseline_evaluable_time_rows']:,}"
    )
    print(
        f"Maximum event-all-dropped rate: "
        f"{design_validation['maximum_core_event_all_dropped_case_rate']:.6f}"
    )
    print(
        f"Minimum retained center pixels: "
        f"{design_validation['minimum_retained_center_pixels']}"
    )
    print(
        f"Replicate duplicate-group rate: "
        f"{design_validation['replicate_duplicate_group_rate']:.6f}"
    )

    print(
        "\nROBUSTNESS SCENARIO SUMMARY"
    )
    print(
        summary[
            display_columns
        ].to_string(
            index=False
        )
    )

    print(
        f"\nScenario NPY: {SCENARIO_NPY}"
    )
    print(
        f"Schedule NPY: {SCHEDULE_NPY}"
    )
    print(
        f"Audit JSON  : {AUDIT_JSON}"
    )


if __name__ == "__main__":
    main()
