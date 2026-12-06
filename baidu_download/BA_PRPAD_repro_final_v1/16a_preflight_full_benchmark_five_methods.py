# -*- coding: utf-8 -*-
"""Stage 16a: preflight for five frozen methods on the full benchmark.

This step is read-only. It verifies:
- Stage-15d final assignment audit;
- Stage-15e generation audit;
- Stage-15f independent audit with 576/576 passed cases;
- exact hashes of all frozen formal source files;
- availability and signatures of formal baseline functions;
- generated benchmark indexes, ground truth and NPZ paths;
- six full-population year-region inputs through load_required_tables();
- all 576 target parcels and same-crop support in formal inputs;
- no collision with planned Stage-16 result directories.

No detector is run.

Outputs
-------
output_npy_v1/16_full_benchmark_results_v1/
    full_benchmark_five_methods/preflight/
        full_five_method_preflight_unit_summary.npy/.csv
        full_five_method_preflight_case_support.npy/.csv
        full_five_method_preflight_manifest.json
"""

from __future__ import annotations

import hashlib
import inspect
import json
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from npy_table_io import read_table, save_dataframe_npy


UNITS = (
    ("2019", "TCG"),
    ("2019", "TCF"),
    ("2019", "TDG"),
    ("2020", "TCG"),
    ("2020", "TCF"),
    ("2020", "TDG"),
)

EXPECTED_SOURCE_HASHES = {
    "stage6_anomaly_detection.py": (
        "d2a374378169caf5049d8d49f6bf6dd55d0d4608eb2913ac59d992cfb42fefc6"
    ),
    "run_prpad_threshold_sensitivity_fast.py": (
        "1f20464b1c2969ea9c46d8ecda5bbfa999ec0e4f60bb84f69d131838211d7c09"
    ),
    "stage6_additional_baselines.py": (
        "abd2e3a443ad7b958aa97ed3f0926f8191ba7b84acb596e14cb92bfe0ffebde9"
    ),
    "config.py": (
        "cee80f17f9597e19f3e296474a6cc01a34f05e49a4b88252e96ac4220a2bc4aa"
    ),
    "pycharm_run.py": (
        "5956697026af4cf2b61b8ab8b429624b98477a5019a014ced0b8b185502beb23"
    ),
}

REQUIRED_ADDITIONAL_FUNCTIONS = (
    "load_required_tables",
    "build_reference_stats",
    "long_predict_meanstd",
    "summarize_pixel_records",
    "fit_iforest_models",
    "long_predict_iforest",
)

EXPECTED_CASES = 576
EXPECTED_CASES_PER_UNIT = 96
EXPECTED_CASES_PER_TYPE = 192
EXPECTED_TIME_ROWS = 21333
EXPECTED_EVENT_ROWS = 576
EXPECTED_AUDIT_ROWS = 576

MIN_MEANSTD_REFERENCE = 3
MIN_EXTRA_REFERENCE = 5

BA_K = 2.0
BA_TAU = 0.40
BA_CENTER_WEIGHT = 1.0
BA_BOUNDARY_WEIGHT = 1.5
MIN_REFERENCE_VALID_COUNT = 10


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
        "Could not locate project root. Store this script in the project "
        "root or its semisynthetic subdirectory."
    )


PROJECT_ROOT = resolve_project_root()
OUTPUT_ROOT = PROJECT_ROOT / "output_npy_v1"

BENCHMARK_DIR = (
    OUTPUT_ROOT
    / "12_semisynthetic_benchmark_v1"
)

ASSIGNMENT_DIR = (
    BENCHMARK_DIR
    / "final_assignment_v1"
)
ASSIGNMENT_PATH = (
    ASSIGNMENT_DIR
    / "full_benchmark_final_assignment_manifest.npy"
)
ASSIGNMENT_AUDIT_PATH = (
    ASSIGNMENT_DIR
    / "full_benchmark_assignment_audit.json"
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
GENERATION_AUDIT_PATH = (
    GENERATED_DIR
    / "full_generation_audit.json"
)

INDEPENDENT_AUDIT_DIR = (
    BENCHMARK_DIR
    / "independent_audit_full_v1"
)
INDEPENDENT_DETAIL_PATH = (
    INDEPENDENT_AUDIT_DIR
    / "full_benchmark_independent_audit_detail.npy"
)
INDEPENDENT_FAILURE_PATH = (
    INDEPENDENT_AUDIT_DIR
    / "full_benchmark_independent_audit_failures.npy"
)
INDEPENDENT_AUDIT_PATH = (
    INDEPENDENT_AUDIT_DIR
    / "full_benchmark_independent_audit.json"
)

RESULT_ROOT = (
    OUTPUT_ROOT
    / "16_full_benchmark_results_v1"
)
FIVE_METHOD_ROOT = (
    RESULT_ROOT
    / "full_benchmark_five_methods"
)
PREFLIGHT_DIR = (
    FIVE_METHOD_ROOT
    / "preflight"
)

UNIT_NPY = (
    PREFLIGHT_DIR
    / "full_five_method_preflight_unit_summary.npy"
)
UNIT_CSV = (
    PREFLIGHT_DIR
    / "full_five_method_preflight_unit_summary.csv"
)

CASE_NPY = (
    PREFLIGHT_DIR
    / "full_five_method_preflight_case_support.npy"
)
CASE_CSV = (
    PREFLIGHT_DIR
    / "full_five_method_preflight_case_support.csv"
)

MANIFEST_JSON = (
    PREFLIGHT_DIR
    / "full_five_method_preflight_manifest.json"
)


def sha256_file(
    path: Path,
    chunk_size: int = 1024 * 1024,
) -> str:
    digest = hashlib.sha256()

    with path.open("rb") as handle:
        while True:
            block = handle.read(
                chunk_size
            )

            if not block:
                break

            digest.update(
                block
            )

    return digest.hexdigest()


def require_path(
    path: Path,
) -> None:
    if not path.exists():
        raise FileNotFoundError(
            path
        )


def require_columns(
    frame: pd.DataFrame,
    required: set[str],
    label: str,
) -> None:
    missing = sorted(
        required - set(
            frame.columns
        )
    )

    if missing:
        raise KeyError(
            f"{label} missing columns: {missing}"
        )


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


def normalize_region(
    value: Any,
) -> str:
    return str(
        value
    ).strip()


def normalize_file(
    value: Any,
) -> str:
    return str(
        value
    )


def normalize_parcel_id(
    value: Any,
) -> int:
    return int(
        float(
            value
        )
    )


def pick_crop_column(
    frame: pd.DataFrame,
) -> str:
    for name in (
        "crop_id",
        "crop_label",
    ):
        if name in (
            frame.columns
        ):
            return name

    raise KeyError(
        "Could not find crop column. Expected crop_id or crop_label."
    )


def pick_key_columns(
    frame: pd.DataFrame,
) -> list[str]:
    require_columns(
        frame,
        {
            "file",
            "parcel_id",
        },
        "formal baseline table",
    )

    keys: list[str] = []

    for optional in (
        "year",
        "region",
        "experiment_id",
    ):
        if optional in (
            frame.columns
        ):
            keys.append(
                optional
            )

    keys.extend(
        [
            "file",
            "parcel_id",
        ]
    )

    return keys


def case_match_mask(
    frame: pd.DataFrame,
    *,
    year: str,
    region: str,
    file_name: str,
    parcel_id: int,
) -> pd.Series:
    mask = (
        frame[
            "file"
        ].astype(
            str
        ).eq(
            file_name
        )
        & pd.to_numeric(
            frame[
                "parcel_id"
            ],
            errors="coerce",
        ).eq(
            parcel_id
        )
    )

    if "year" in (
        frame.columns
    ):
        mask &= (
            frame[
                "year"
            ]
            .map(
                normalize_year
            )
            .eq(
                year
            )
        )

    if "region" in (
        frame.columns
    ):
        mask &= (
            frame[
                "region"
            ]
            .map(
                normalize_region
            )
            .eq(
                region
            )
        )

    return mask


def unique_parcel_crop_support(
    frame: pd.DataFrame,
    *,
    crop_column: str,
    crop_value: Any,
) -> int:
    crop_numeric = pd.to_numeric(
        frame[
            crop_column
        ],
        errors="coerce",
    )

    try:
        target_crop = float(
            crop_value
        )
        crop_mask = (
            crop_numeric.eq(
                target_crop
            )
        )

    except (
        TypeError,
        ValueError,
    ):
        crop_mask = (
            frame[
                crop_column
            ]
            .astype(
                str
            )
            .eq(
                str(
                    crop_value
                )
            )
        )

    subset = frame[
        crop_mask
    ].copy()

    if subset.empty:
        return 0

    keys = pick_key_columns(
        subset
    )

    return int(
        subset[
            keys
        ].drop_duplicates().shape[
            0
        ]
    )


def load_json(
    path: Path,
) -> dict[str, Any]:
    return json.loads(
        path.read_text(
            encoding="utf-8"
        )
    )


def check_output_collisions() -> list[str]:
    planned = (
        FIVE_METHOD_ROOT
        / "ba_prpad_k2p0_tau0p4_bw1p5"
        / "ba_prpad_full_time_predictions.npy",
        FIVE_METHOD_ROOT
        / "four_baselines"
        / "four_baseline_time_predictions.npy",
        FIVE_METHOD_ROOT
        / "five_method_comparison"
        / "five_method_time_predictions.npy",
    )

    return [
        str(
            path
        )
        for path in planned
        if path.exists()
    ]


def main() -> None:
    print(
        "=" * 120
    )
    print(
        "STAGE 16A — FIVE-METHOD FULL-BENCHMARK PREFLIGHT"
    )
    print(
        "=" * 120
    )
    print(
        f"Project root       : {PROJECT_ROOT}"
    )
    print(
        f"Benchmark directory: {BENCHMARK_DIR}"
    )
    print(
        f"Planned result root: {FIVE_METHOD_ROOT}"
    )
    print(
        "=" * 120
    )

    for path in (
        ASSIGNMENT_PATH,
        ASSIGNMENT_AUDIT_PATH,
        CASE_INDEX_PATH,
        TIME_GT_PATH,
        EVENT_GT_PATH,
        GENERATION_AUDIT_PATH,
        INDEPENDENT_DETAIL_PATH,
        INDEPENDENT_FAILURE_PATH,
        INDEPENDENT_AUDIT_PATH,
    ):
        require_path(
            path
        )

    assignment_audit = load_json(
        ASSIGNMENT_AUDIT_PATH
    )
    generation_audit = load_json(
        GENERATION_AUDIT_PATH
    )
    independent_audit = load_json(
        INDEPENDENT_AUDIT_PATH
    )

    if assignment_audit.get(
        "status"
    ) != "passed":
        raise AssertionError(
            "Stage-15d assignment audit did not pass."
        )

    if generation_audit.get(
        "status"
    ) != "passed":
        raise AssertionError(
            "Stage-15e generation audit did not pass."
        )

    if independent_audit.get(
        "status"
    ) != "passed":
        raise AssertionError(
            "Stage-15f independent audit did not pass."
        )

    if not bool(
        independent_audit.get(
            "independent_audit_completed",
            False,
        )
    ):
        raise AssertionError(
            "Stage-15f is not marked as completed."
        )

    if bool(
        independent_audit.get(
            "detector_run",
            True,
        )
    ):
        raise AssertionError(
            "Stage-15f indicates a detector already ran."
        )

    independent_counts = (
        independent_audit.get(
            "counts",
            {}
        )
    )

    if int(
        independent_counts.get(
            "audited_cases",
            -1,
        )
    ) != EXPECTED_CASES:
        raise AssertionError(
            "Independent-audit case count is not 576."
        )

    if int(
        independent_counts.get(
            "failed_cases",
            -1,
        )
    ) != 0:
        raise AssertionError(
            "Independent audit contains failures."
        )

    assignment = read_table(
        ASSIGNMENT_PATH
    )
    cases = read_table(
        CASE_INDEX_PATH
    )
    time_gt = read_table(
        TIME_GT_PATH
    )
    event_gt = read_table(
        EVENT_GT_PATH
    )
    audit_detail = read_table(
        INDEPENDENT_DETAIL_PATH
    )
    failures = read_table(
        INDEPENDENT_FAILURE_PATH
    )

    require_columns(
        cases,
        {
            "year",
            "region",
            "experiment_id",
            "file",
            "parcel_id",
            "crop_label",
            "parcel_uid",
            "case_uid",
            "case_type",
            "pilot_case_type",
            "clean_case_path",
            "reference_path",
            "injected_case_path",
            "clean_case_sha256",
            "reference_sha256",
            "injected_case_sha256",
            "time_count",
            "reference_total_count",
        },
        "full generated case index",
    )

    if len(
        assignment
    ) != EXPECTED_CASES:
        raise AssertionError(
            f"Assignment rows={len(assignment)}, expected=576."
        )

    if len(
        cases
    ) != EXPECTED_CASES:
        raise AssertionError(
            f"Generated cases={len(cases)}, expected=576."
        )

    if len(
        time_gt
    ) != EXPECTED_TIME_ROWS:
        raise AssertionError(
            f"Time-GT rows={len(time_gt)}, expected={EXPECTED_TIME_ROWS}."
        )

    if len(
        event_gt
    ) != EXPECTED_EVENT_ROWS:
        raise AssertionError(
            f"Event-GT rows={len(event_gt)}, expected=576."
        )

    if len(
        audit_detail
    ) != EXPECTED_AUDIT_ROWS:
        raise AssertionError(
            f"Audit-detail rows={len(audit_detail)}, expected=576."
        )

    if not failures.empty:
        raise AssertionError(
            f"Independent failure table is not empty: {len(failures)} rows."
        )

    if not audit_detail[
        "passed"
    ].astype(
        bool
    ).all():
        raise AssertionError(
            "At least one independent audit detail row failed."
        )

    if cases[
        "case_uid"
    ].nunique() != (
        EXPECTED_CASES
    ):
        raise AssertionError(
            "Generated case_uid is not unique."
        )

    if cases[
        "parcel_uid"
    ].nunique() != (
        EXPECTED_CASES
    ):
        raise AssertionError(
            "Generated parcel_uid is not unique."
        )

    case_type_counts = (
        cases[
            "case_type"
        ].value_counts()
    )

    for case_type in (
        "core_level_shift",
        "boundary_only",
        "clean_control",
    ):
        if int(
            case_type_counts.get(
                case_type,
                0,
            )
        ) != EXPECTED_CASES_PER_TYPE:
            raise AssertionError(
                f"{case_type} count differs from 192."
            )

    if int(
        time_gt[
            "injection_time_gt"
        ].sum()
    ) != 1152:
        raise AssertionError(
            "Injection-positive time count differs from 1,152."
        )

    if int(
        time_gt[
            "parcel_time_gt"
        ].sum()
    ) != 576:
        raise AssertionError(
            "Parcel-positive time count differs from 576."
        )

    missing_paths: list[
        str
    ] = []

    for column in (
        "clean_case_path",
        "reference_path",
        "injected_case_path",
    ):
        for value in cases[
            column
        ].astype(
            str
        ):
            if not Path(
                value
            ).exists():
                missing_paths.append(
                    value
                )

    if missing_paths:
        raise FileNotFoundError(
            "Generated NPZ paths are missing:\n"
            + "\n".join(
                missing_paths[
                    :50
                ]
            )
        )

    source_hashes: dict[
        str,
        dict[str, Any],
    ] = {}

    for (
        filename,
        expected_hash,
    ) in EXPECTED_SOURCE_HASHES.items():
        path = (
            PROJECT_ROOT
            / filename
        )
        require_path(
            path
        )

        actual_hash = sha256_file(
            path
        )

        source_hashes[
            filename
        ] = {
            "path": str(
                path
            ),
            "expected_sha256": (
                expected_hash
            ),
            "actual_sha256": (
                actual_hash
            ),
            "match": bool(
                actual_hash
                == expected_hash
            ),
        }

        print(
            f"{filename:42s} "
            f"hash_match="
            f"{actual_hash == expected_hash}"
        )

        if actual_hash != (
            expected_hash
        ):
            raise AssertionError(
                f"Frozen source changed: {filename}\n"
                f"expected={expected_hash}\n"
                f"actual={actual_hash}"
            )

    import stage6_additional_baselines as additional

    function_signatures: dict[
        str,
        str,
    ] = {}

    for name in (
        REQUIRED_ADDITIONAL_FUNCTIONS
    ):
        function = getattr(
            additional,
            name,
            None,
        )

        if (
            function is None
            or not callable(
                function
            )
        ):
            raise AttributeError(
                f"stage6_additional_baselines.{name} is missing."
            )

        function_signatures[
            name
        ] = str(
            inspect.signature(
                function
            )
        )

    unit_rows: list[
        dict[str, Any]
    ] = []

    case_rows: list[
        dict[str, Any]
    ] = []

    input_paths: dict[
        str,
        dict[str, str],
    ] = {}

    for year, region in (
        UNITS
    ):
        unit_name = (
            f"{year}_{region}"
        )

        experiment_dir = (
            OUTPUT_ROOT
            / unit_name
        )
        require_path(
            experiment_dir
        )

        print(
            "\n" + "-" * 120
        )
        print(
            f"LOAD FORMAL METHOD INPUTS: {unit_name}"
        )
        print(
            "-" * 120
        )

        tables = (
            additional.load_required_tables(
                experiment_dir
            )
        )

        required_names = (
            "center_df",
            "boundary_df",
            "all_df",
            "time_cols",
            "paths",
        )

        missing_names = [
            name
            for name in required_names
            if name not in (
                tables
            )
        ]

        if missing_names:
            raise KeyError(
                f"{unit_name}: load_required_tables missing "
                f"{missing_names}"
            )

        center_df = tables[
            "center_df"
        ]
        boundary_df = tables[
            "boundary_df"
        ]
        all_df = tables[
            "all_df"
        ]
        time_cols = list(
            tables[
                "time_cols"
            ]
        )
        paths = {
            str(
                key
            ): str(
                value
            )
            for (
                key,
                value,
            ) in dict(
                tables[
                    "paths"
                ]
            ).items()
        }

        for frame, label in (
            (
                center_df,
                "center_df",
            ),
            (
                boundary_df,
                "boundary_df",
            ),
            (
                all_df,
                "all_df",
            ),
        ):
            if not isinstance(
                frame,
                pd.DataFrame,
            ):
                raise TypeError(
                    f"{unit_name}: {label} is not a DataFrame."
                )

        if center_df.empty:
            raise AssertionError(
                f"{unit_name}: center_df is empty."
            )

        if all_df.empty:
            raise AssertionError(
                f"{unit_name}: all_df is empty."
            )

        if not time_cols:
            raise AssertionError(
                f"{unit_name}: no formal time columns."
            )

        for column in (
            time_cols
        ):
            if column not in (
                center_df.columns
            ):
                raise KeyError(
                    f"{unit_name}: center_df missing {column}."
                )

            if column not in (
                all_df.columns
            ):
                raise KeyError(
                    f"{unit_name}: all_df missing {column}."
                )

        crop_column = pick_crop_column(
            center_df
        )

        require_columns(
            center_df,
            {
                "file",
                "parcel_id",
                crop_column,
            },
            f"{unit_name} center_df",
        )

        unit_cases = cases[
            cases[
                "year"
            ].map(
                normalize_year
            ).eq(
                year
            )
            & cases[
                "region"
            ].map(
                normalize_region
            ).eq(
                region
            )
        ].copy()

        if len(
            unit_cases
        ) != EXPECTED_CASES_PER_UNIT:
            raise AssertionError(
                f"{unit_name}: cases={len(unit_cases)}, expected=96."
            )

        missing_targets = 0
        insufficient_meanstd = 0
        insufficient_extra = 0
        incompatible_time_count = 0
        minimum_same_crop = (
            np.inf
        )

        for _, case in (
            unit_cases.iterrows()
        ):
            file_name = (
                normalize_file(
                    case[
                        "file"
                    ]
                )
            )
            parcel_id = (
                normalize_parcel_id(
                    case[
                        "parcel_id"
                    ]
                )
            )
            crop_label = case[
                "crop_label"
            ]
            case_time_count = int(
                case[
                    "time_count"
                ]
            )

            target_rows = center_df[
                case_match_mask(
                    center_df,
                    year=year,
                    region=region,
                    file_name=file_name,
                    parcel_id=parcel_id,
                )
            ]

            target_present = (
                not target_rows.empty
            )

            if not target_present:
                missing_targets += 1
                target_crop_value = (
                    crop_label
                )
            else:
                crop_values = (
                    target_rows[
                        crop_column
                    ]
                    .dropna()
                    .unique()
                )

                if len(
                    crop_values
                ) != 1:
                    raise AssertionError(
                        f"{case['parcel_uid']}: formal target crop "
                        f"values={crop_values}"
                    )

                target_crop_value = (
                    crop_values[
                        0
                    ]
                )

            same_crop_parcels = (
                unique_parcel_crop_support(
                    center_df,
                    crop_column=(
                        crop_column
                    ),
                    crop_value=(
                        target_crop_value
                    ),
                )
            )
            loo_reference_count = max(
                0,
                same_crop_parcels
                - 1,
            )

            minimum_same_crop = min(
                minimum_same_crop,
                same_crop_parcels,
            )

            meanstd_ok = (
                loo_reference_count
                >= MIN_MEANSTD_REFERENCE
            )
            extra_ok = (
                same_crop_parcels
                >= MIN_EXTRA_REFERENCE
            )
            time_count_ok = (
                case_time_count
                <= len(
                    time_cols
                )
            )

            insufficient_meanstd += int(
                not meanstd_ok
            )
            insufficient_extra += int(
                not extra_ok
            )
            incompatible_time_count += int(
                not time_count_ok
            )

            case_rows.append(
                {
                    "year": year,
                    "region": region,
                    "experiment_id": (
                        unit_name
                    ),
                    "case_uid": str(
                        case[
                            "case_uid"
                        ]
                    ),
                    "parcel_uid": str(
                        case[
                            "parcel_uid"
                        ]
                    ),
                    "case_type": str(
                        case[
                            "case_type"
                        ]
                    ),
                    "file": file_name,
                    "parcel_id": (
                        parcel_id
                    ),
                    "crop_label_manifest": (
                        crop_label
                    ),
                    "formal_crop_column": (
                        crop_column
                    ),
                    "formal_crop_value": (
                        target_crop_value
                    ),
                    "target_present_in_formal_center": (
                        target_present
                    ),
                    "same_crop_unique_parcels": (
                        same_crop_parcels
                    ),
                    "loo_reference_count": (
                        loo_reference_count
                    ),
                    "generated_reference_total_count": int(
                        case[
                            "reference_total_count"
                        ]
                    ),
                    "meanstd_min3_ok": (
                        meanstd_ok
                    ),
                    "parcelmeanstd_iforest_min5_ok": (
                        extra_ok
                    ),
                    "case_time_count": (
                        case_time_count
                    ),
                    "formal_time_column_count": (
                        len(
                            time_cols
                        )
                    ),
                    "time_count_compatible": (
                        time_count_ok
                    ),
                    "clean_case_exists": bool(
                        Path(
                            str(
                                case[
                                    "clean_case_path"
                                ]
                            )
                        ).exists()
                    ),
                    "reference_exists": bool(
                        Path(
                            str(
                                case[
                                    "reference_path"
                                ]
                            )
                        ).exists()
                    ),
                    "injected_case_exists": bool(
                        Path(
                            str(
                                case[
                                    "injected_case_path"
                                ]
                            )
                        ).exists()
                    ),
                }
            )

        if missing_targets:
            raise AssertionError(
                f"{unit_name}: {missing_targets} targets missing "
                "from formal center input."
            )

        if insufficient_meanstd:
            raise AssertionError(
                f"{unit_name}: {insufficient_meanstd} cases have "
                "<3 leave-one-out references."
            )

        if insufficient_extra:
            raise AssertionError(
                f"{unit_name}: {insufficient_extra} cases have "
                "<5 same-crop parcels."
            )

        if incompatible_time_count:
            raise AssertionError(
                f"{unit_name}: {incompatible_time_count} cases have "
                "incompatible time counts."
            )

        path_hashes: dict[
            str,
            str,
        ] = {}

        for key, value in (
            paths.items()
        ):
            path = Path(
                value
            )
            require_path(
                path
            )
            path_hashes[
                key
            ] = sha256_file(
                path
            )

        input_paths[
            unit_name
        ] = {
            key: value
            for (
                key,
                value,
            ) in paths.items()
        }

        unit_rows.append(
            {
                "year": year,
                "region": region,
                "experiment_id": (
                    unit_name
                ),
                "case_count": int(
                    len(
                        unit_cases
                    )
                ),
                "center_rows": int(
                    len(
                        center_df
                    )
                ),
                "boundary_rows": int(
                    len(
                        boundary_df
                    )
                ),
                "all_rows": int(
                    len(
                        all_df
                    )
                ),
                "time_column_count": int(
                    len(
                        time_cols
                    )
                ),
                "first_time_column": str(
                    time_cols[
                        0
                    ]
                ),
                "last_time_column": str(
                    time_cols[
                        -1
                    ]
                ),
                "crop_column": (
                    crop_column
                ),
                "unique_center_parcels": int(
                    center_df[
                        pick_key_columns(
                            center_df
                        )
                    ].drop_duplicates().shape[
                        0
                    ]
                ),
                "minimum_same_crop_unique_parcels": int(
                    minimum_same_crop
                ),
                "missing_target_cases": int(
                    missing_targets
                ),
                "insufficient_meanstd_cases": int(
                    insufficient_meanstd
                ),
                "insufficient_extra_cases": int(
                    insufficient_extra
                ),
                "incompatible_time_count_cases": int(
                    incompatible_time_count
                ),
                "input_path_count": int(
                    len(
                        paths
                    )
                ),
                "input_hash_count": int(
                    len(
                        path_hashes
                    )
                ),
                "preflight_passed": True,
            }
        )

        print(
            f"{unit_name}: "
            f"cases={len(unit_cases)}, "
            f"center={len(center_df):,}, "
            f"boundary={len(boundary_df):,}, "
            f"all={len(all_df):,}, "
            f"times={len(time_cols)}, "
            f"min_same_crop={int(minimum_same_crop)}"
        )

    unit_summary = pd.DataFrame(
        unit_rows
    )
    case_support = pd.DataFrame(
        case_rows
    )

    if len(
        unit_summary
    ) != 6:
        raise AssertionError(
            f"Unit summary rows={len(unit_summary)}, expected=6."
        )

    if len(
        case_support
    ) != EXPECTED_CASES:
        raise AssertionError(
            f"Case-support rows={len(case_support)}, expected=576."
        )

    required_case_checks = (
        "target_present_in_formal_center",
        "meanstd_min3_ok",
        "parcelmeanstd_iforest_min5_ok",
        "time_count_compatible",
        "clean_case_exists",
        "reference_exists",
        "injected_case_exists",
    )

    for column in (
        required_case_checks
    ):
        if not case_support[
            column
        ].astype(
            bool
        ).all():
            raise AssertionError(
                f"Case support check failed: {column}"
            )

    collisions = (
        check_output_collisions()
    )

    if collisions:
        raise FileExistsError(
            "Planned Stage-16 result outputs already exist. "
            "Archive only the corresponding Stage-16 result directory:\n"
            + "\n".join(
                collisions
            )
        )

    PREFLIGHT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    save_dataframe_npy(
        unit_summary,
        UNIT_NPY,
    )
    unit_summary.to_csv(
        UNIT_CSV,
        index=False,
        encoding="utf-8-sig",
    )

    save_dataframe_npy(
        case_support,
        CASE_NPY,
    )
    case_support.to_csv(
        CASE_CSV,
        index=False,
        encoding="utf-8-sig",
    )

    manifest = {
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
        "planned_result_root": str(
            FIVE_METHOD_ROOT
        ),
        "method_settings": {
            "BA_PRPAD": {
                "K": BA_K,
                "tau": BA_TAU,
                "center_weight": (
                    BA_CENTER_WEIGHT
                ),
                "boundary_weight": (
                    BA_BOUNDARY_WEIGHT
                ),
                "minimum_reference_valid_count": (
                    MIN_REFERENCE_VALID_COUNT
                ),
            },
            "MeanSTD": {
                "K": 2.0,
            },
            "MedianMAD": {
                "K": 2.0,
                "MAD_scale": 1.4826,
            },
            "ParcelMeanSTD": {
                "tau": 0.40,
            },
            "IForestTime": {
                "contamination": 0.10,
                "random_state": 42,
                "n_estimators": 100,
                "n_jobs": 1,
            },
        },
        "input_counts": {
            "assignment_rows": int(
                len(
                    assignment
                )
            ),
            "case_rows": int(
                len(
                    cases
                )
            ),
            "time_ground_truth_rows": int(
                len(
                    time_gt
                )
            ),
            "event_ground_truth_rows": int(
                len(
                    event_gt
                )
            ),
            "independent_audit_rows": int(
                len(
                    audit_detail
                )
            ),
            "independent_failure_rows": int(
                len(
                    failures
                )
            ),
        },
        "input_hashes": {
            "assignment": sha256_file(
                ASSIGNMENT_PATH
            ),
            "assignment_audit": sha256_file(
                ASSIGNMENT_AUDIT_PATH
            ),
            "case_index": sha256_file(
                CASE_INDEX_PATH
            ),
            "time_ground_truth": sha256_file(
                TIME_GT_PATH
            ),
            "event_ground_truth": sha256_file(
                EVENT_GT_PATH
            ),
            "generation_audit": sha256_file(
                GENERATION_AUDIT_PATH
            ),
            "independent_detail": sha256_file(
                INDEPENDENT_DETAIL_PATH
            ),
            "independent_failures": sha256_file(
                INDEPENDENT_FAILURE_PATH
            ),
            "independent_audit": sha256_file(
                INDEPENDENT_AUDIT_PATH
            ),
        },
        "source_hashes": (
            source_hashes
        ),
        "formal_function_signatures": (
            function_signatures
        ),
        "unit_count": int(
            len(
                unit_summary
            )
        ),
        "case_support_rows": int(
            len(
                case_support
            )
        ),
        "input_paths": (
            input_paths
        ),
        "all_sources_frozen": True,
        "all_cases_independently_audited": True,
        "all_targets_present_in_formal_inputs": True,
        "all_reference_support_sufficient": True,
        "all_time_counts_compatible": True,
        "detector_run": False,
        "next_required_step": (
            "Run BA-PRPAD and the four frozen formal baselines on the "
            "independently audited 576-case benchmark with unit checkpoints."
        ),
        "preflight_outputs": {
            "unit_summary": str(
                UNIT_NPY
            ),
            "case_support": str(
                CASE_NPY
            ),
        },
    }

    MANIFEST_JSON.write_text(
        json.dumps(
            manifest,
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    print(
        "\n" + "=" * 120
    )
    print(
        "STAGE 16A FIVE-METHOD FULL-BENCHMARK PREFLIGHT PASSED"
    )
    print(
        "=" * 120
    )
    print(
        f"Cases                  : {len(cases)}"
    )
    print(
        f"Time-GT rows           : {len(time_gt):,}"
    )
    print(
        f"Units                  : {len(unit_summary)}"
    )
    print(
        f"Case-support rows      : {len(case_support)}"
    )
    print(
        "Frozen source hashes  : matched"
    )
    print(
        "Independent audit     : 576/576 passed"
    )
    print(
        "Formal targets        : all present"
    )
    print(
        "Reference support     : sufficient"
    )
    print(
        f"Unit summary NPY       : {UNIT_NPY}"
    )
    print(
        f"Case support NPY       : {CASE_NPY}"
    )
    print(
        f"Manifest JSON          : {MANIFEST_JSON}"
    )


if __name__ == "__main__":
    main()
