# -*- coding: utf-8 -*-
"""Repair one derived Stage-18a A0 case flag without rerunning detectors.

Fixed version
-------------
Defines the previously omitted ``EXPECTED_CASES_PER_UNIT = 96`` constant used
by the per-unit preflight validation. No repair formula, target field, safety
check, file replacement rule, or manifest update rule is changed.

Problem
-------
Stage-18a reused the formal A0 case table and added
``event_detected_majority`` with the unconditional expression:

    injected_event_positive_count >= ceil(event_time_count / 2)

For clean-control cases, ``event_time_count == 0`` and
``injected_event_positive_count == 0``. The expression therefore evaluates
to ``0 >= 0``, i.e. True. Newly computed variants correctly use False when no
event exists.

Scope
-----
This repair changes only the derived A0 case-level boolean field
``event_detected_majority`` for no-event clean-control cases.

It does not change:
- frozen benchmark cases or ground truth;
- reference statistics;
- pixel anomaly masks or scores;
- parcel-time predictions;
- event-time counts;
- Stage-18a overall/unit summaries;
- any detector output or prediction-mask NPZ.

Safety
------
- Verifies the frozen Stage-18a script SHA256.
- Verifies current Stage-18a outputs against the run manifest.
- Requires exactly 192 affected A0 clean-control rows globally and 32 per unit.
- Requires zero event-bearing A0 rows to need correction.
- Requires A0/A1 parcel-time predictions and event counts to be identical.
- Backs up every replaced file.
- Writes temporary files first and replaces originals only after validation.
- Updates only the affected combined/unit case hashes in the manifests.

Output
------
output_npy_v1/18_component_ablation_v1/
    repair_audits/
        a0_clean_control_majority_repair_<timestamp>/
            backup/
            component_ablation_a0_majority_repair_audit.json
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from npy_table_io import read_table, save_dataframe_npy


REPAIR_ID = "R18A_A0_CLEAN_CONTROL_MAJORITY_V1"

STAGE18A_FILENAME = (
    "18a_run_component_ablation_full_benchmark.py"
)
STAGE18A_SHA256 = (
    "37515f65a2366005b3d3d9e5e1aecd50"
    "c1b1339f731ec79def4e4d23ad204be7"
)

EXPECTED_A0_ROWS = 576
EXPECTED_CASES_PER_UNIT = 96
EXPECTED_CLEAN_CONTROL_ROWS = 192
EXPECTED_CHANGED_PER_UNIT = 32

UNITS = (
    "2019_TCG",
    "2019_TCF",
    "2019_TDG",
    "2020_TCG",
    "2020_TCF",
    "2020_TDG",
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


ROOT = resolve_project_root()
OUTPUT_ROOT = ROOT / "output_npy_v1"
STAGE18A_PATH = ROOT / STAGE18A_FILENAME

RESULT_DIR = (
    OUTPUT_ROOT
    / "18_component_ablation_v1"
)

COMBINED_CASE_NPY = (
    RESULT_DIR
    / "component_ablation_full_case_diagnostics.npy"
)
COMBINED_CASE_CSV = (
    RESULT_DIR
    / "component_ablation_full_case_diagnostics.csv"
)
COMBINED_TIME_NPY = (
    RESULT_DIR
    / "component_ablation_full_time_predictions.npy"
)
SUMMARY_NPY = (
    RESULT_DIR
    / "component_ablation_overall_summary.npy"
)
UNIT_SUMMARY_NPY = (
    RESULT_DIR
    / "component_ablation_unit_summary.npy"
)
RUN_MANIFEST = (
    RESULT_DIR
    / "component_ablation_run_manifest.json"
)
UNIT_ROOT = RESULT_DIR / "unit_runs"
REPAIR_ROOT = RESULT_DIR / "repair_audits"


TRUE_TEXT = {
    "true",
    "t",
    "1",
    "yes",
    "y",
}
FALSE_TEXT = {
    "false",
    "f",
    "0",
    "no",
    "n",
}


def require_path(path: Path) -> None:
    if not path.exists():
        raise FileNotFoundError(path)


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


def parse_bool(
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

    if isinstance(
        value,
        (
            float,
            np.floating,
        ),
    ):
        if np.isfinite(
            float(value)
        ) and float(value) in (
            0.0,
            1.0,
        ):
            return bool(
                int(
                    float(value)
                )
            )

    if isinstance(
        value,
        str,
    ):
        normalized = (
            value.strip().lower()
        )

        if normalized in TRUE_TEXT:
            return True

        if normalized in FALSE_TEXT:
            return False

    raise ValueError(
        f"{label}: unsupported boolean value {value!r}"
    )


def bool_array(
    series: pd.Series,
    *,
    label: str,
) -> np.ndarray:
    return np.asarray(
        [
            parse_bool(
                value,
                label=label,
            )
            for value in series.tolist()
        ],
        dtype=np.bool_,
    )


def save_table_temp(
    frame: pd.DataFrame,
    npy_temp: Path,
    csv_temp: Path,
) -> None:
    save_dataframe_npy(
        frame,
        npy_temp,
    )
    frame.to_csv(
        csv_temp,
        index=False,
        encoding="utf-8-sig",
    )


def expected_majority(
    frame: pd.DataFrame,
) -> np.ndarray:
    event_count = pd.to_numeric(
        frame[
            "event_time_count"
        ],
        errors="raise",
    ).to_numpy(
        dtype=np.int64
    )

    positive_count = pd.to_numeric(
        frame[
            "injected_event_positive_count"
        ],
        errors="raise",
    ).to_numpy(
        dtype=np.int64
    )

    return (
        (event_count > 0)
        & (
            positive_count
            >= np.ceil(
                event_count
                / 2.0
            )
        )
    )


def validate_a0_a1_structure(
    frame: pd.DataFrame,
    *,
    expected_rows: int,
    expected_mismatches: int,
) -> dict[str, Any]:
    columns = [
        "case_uid",
        "pilot_case_type",
        "event_time_count",
        "clean_parcel_positive_count",
        "injected_parcel_positive_count",
        "clean_event_positive_count",
        "injected_event_positive_count",
        "paired_event_zero_to_one",
        "paired_event_one_to_one",
        "paired_event_zero_to_zero",
        "paired_event_one_to_zero",
        "event_detected_any",
        "event_detected_all",
        "event_detected_majority",
    ]

    a0 = (
        frame[
            frame[
                "variant_id"
            ].eq(
                "A0_full"
            )
        ][
            columns
        ]
        .sort_values(
            "case_uid"
        )
        .reset_index(
            drop=True
        )
    )

    a1 = (
        frame[
            frame[
                "variant_id"
            ].eq(
                "A1_no_boundary_weight"
            )
        ][
            columns
        ]
        .sort_values(
            "case_uid"
        )
        .reset_index(
            drop=True
        )
    )

    if len(a0) != expected_rows:
        raise AssertionError(
            f"A0 rows={len(a0)}, "
            f"expected={expected_rows}"
        )

    if len(a1) != expected_rows:
        raise AssertionError(
            f"A1 rows={len(a1)}, "
            f"expected={expected_rows}"
        )

    if not a0[
        "case_uid"
    ].astype(str).equals(
        a1[
            "case_uid"
        ].astype(str)
    ):
        raise AssertionError(
            "A0/A1 case_uid keys differ."
        )

    integer_columns = [
        "event_time_count",
        "clean_parcel_positive_count",
        "injected_parcel_positive_count",
        "clean_event_positive_count",
        "injected_event_positive_count",
        "paired_event_zero_to_one",
        "paired_event_one_to_one",
        "paired_event_zero_to_zero",
        "paired_event_one_to_zero",
    ]

    for column in integer_columns:
        left = pd.to_numeric(
            a0[
                column
            ],
            errors="raise",
        ).to_numpy(
            dtype=np.int64
        )
        right = pd.to_numeric(
            a1[
                column
            ],
            errors="raise",
        ).to_numpy(
            dtype=np.int64
        )

        if not np.array_equal(
            left,
            right,
        ):
            mismatch_count = int(
                (
                    left
                    != right
                ).sum()
            )

            raise AssertionError(
                f"A0/A1 {column} differs in "
                f"{mismatch_count} rows."
            )

    for column in (
        "event_detected_any",
        "event_detected_all",
    ):
        left = bool_array(
            a0[
                column
            ],
            label=f"A0.{column}",
        )
        right = bool_array(
            a1[
                column
            ],
            label=f"A1.{column}",
        )

        if not np.array_equal(
            left,
            right,
        ):
            raise AssertionError(
                f"A0/A1 {column} differs."
            )

    a0_expected = expected_majority(
        a0
    )
    a1_expected = expected_majority(
        a1
    )

    a0_observed = bool_array(
        a0[
            "event_detected_majority"
        ],
        label=(
            "A0.event_detected_majority"
        ),
    )
    a1_observed = bool_array(
        a1[
            "event_detected_majority"
        ],
        label=(
            "A1.event_detected_majority"
        ),
    )

    if not np.array_equal(
        a1_observed,
        a1_expected,
    ):
        raise AssertionError(
            "A1 majority field is not internally consistent."
        )

    a0_mismatch = (
        a0_observed
        != a0_expected
    )

    mismatch_count = int(
        a0_mismatch.sum()
    )

    mismatch_rows = a0.loc[
        a0_mismatch
    ].copy()

    if mismatch_count != expected_mismatches:
        raise AssertionError(
            f"A0 majority mismatches="
            f"{mismatch_count}, expected="
            f"{expected_mismatches}"
        )

    if not mismatch_rows[
        "pilot_case_type"
    ].astype(str).eq(
        "clean_control"
    ).all():
        raise AssertionError(
            "A0 majority mismatches are not restricted "
            "to clean controls."
        )

    if not pd.to_numeric(
        mismatch_rows[
            "event_time_count"
        ],
        errors="raise",
    ).eq(
        0
    ).all():
        raise AssertionError(
            "A0 majority mismatches include event-bearing cases."
        )

    if not bool_array(
        mismatch_rows[
            "event_detected_majority"
        ],
        label=(
            "A0 mismatched majority"
        ),
    ).all():
        raise AssertionError(
            "Expected erroneous A0 clean-control flags are not all True."
        )

    return {
        "a0_rows": int(
            len(a0)
        ),
        "a1_rows": int(
            len(a1)
        ),
        "a0_majority_mismatch_rows": (
            mismatch_count
        ),
        "mismatches_only_clean_control": True,
        "mismatches_only_zero_event_rows": True,
        "a1_majority_internally_consistent": True,
        "a0_event_bearing_majority_internally_consistent": bool(
            np.array_equal(
                a0_observed[
                    ~a0_mismatch
                ],
                a0_expected[
                    ~a0_mismatch
                ],
            )
        ),
    }


def corrected_case_table(
    frame: pd.DataFrame,
) -> tuple[
    pd.DataFrame,
    int,
]:
    output = frame.copy()

    a0_mask = output[
        "variant_id"
    ].eq(
        "A0_full"
    )

    a0 = output.loc[
        a0_mask
    ].copy()

    observed = bool_array(
        a0[
            "event_detected_majority"
        ],
        label=(
            "A0.event_detected_majority"
        ),
    )
    expected = expected_majority(
        a0
    )

    changed = int(
        (
            observed
            != expected
        ).sum()
    )

    if changed != (
        EXPECTED_CLEAN_CONTROL_ROWS
    ):
        raise AssertionError(
            f"Global changed rows={changed}, "
            f"expected={EXPECTED_CLEAN_CONTROL_ROWS}"
        )

    output.loc[
        a0_mask,
        "event_detected_majority",
    ] = expected.astype(
        np.bool_
    )

    return output, changed


def main() -> None:
    print("=" * 120)
    print(
        "STAGE 18A REPAIR — A0 CLEAN-CONTROL "
        "EVENT_DETECTED_MAJORITY FLAG"
    )
    print("=" * 120)
    print(f"Project root : {ROOT}")
    print(f"Result dir   : {RESULT_DIR}")
    print(f"Repair ID    : {REPAIR_ID}")
    print("=" * 120)

    required = (
        STAGE18A_PATH,
        COMBINED_CASE_NPY,
        COMBINED_CASE_CSV,
        COMBINED_TIME_NPY,
        SUMMARY_NPY,
        UNIT_SUMMARY_NPY,
        RUN_MANIFEST,
    )

    for path in required:
        require_path(path)

    if sha256_file(
        STAGE18A_PATH
    ) != STAGE18A_SHA256:
        raise AssertionError(
            "Frozen Stage-18a script hash changed."
        )

    manifest = load_json(
        RUN_MANIFEST
    )

    if manifest.get(
        "status"
    ) != "passed":
        raise AssertionError(
            "Stage-18a manifest did not pass."
        )

    prior_repairs = manifest.get(
        "repair_history",
        []
    )

    if any(
        entry.get(
            "repair_id"
        ) == REPAIR_ID
        for entry in prior_repairs
    ):
        repaired = read_table(
            COMBINED_CASE_NPY
        )

        a0 = repaired[
            repaired[
                "variant_id"
            ].eq(
                "A0_full"
            )
        ]

        if not np.array_equal(
            bool_array(
                a0[
                    "event_detected_majority"
                ],
                label=(
                    "repaired A0 majority"
                ),
            ),
            expected_majority(
                a0
            ),
        ):
            raise AssertionError(
                "Repair is recorded but the field is inconsistent."
            )

        print(
            "\nRepair already applied and verified."
        )
        print(
            "STAGE 18A DERIVED-FIELD REPAIR PASSED"
        )
        return

    output_hashes = manifest.get(
        "output_hashes",
        {}
    )

    current_hash_mapping = {
        "combined_time": (
            COMBINED_TIME_NPY
        ),
        "combined_case": (
            COMBINED_CASE_NPY
        ),
        "overall_summary": (
            SUMMARY_NPY
        ),
        "unit_summary": (
            UNIT_SUMMARY_NPY
        ),
    }

    for key, path in (
        current_hash_mapping.items()
    ):
        expected_hash = output_hashes.get(
            key
        )

        if not expected_hash:
            raise KeyError(
                f"Manifest missing output hash: {key}"
            )

        actual_hash = sha256_file(
            path
        )

        if actual_hash != (
            expected_hash
        ):
            raise AssertionError(
                f"Current Stage-18a output hash mismatch: {key}"
            )

    combined_case = read_table(
        COMBINED_CASE_NPY
    )

    structure_audit = (
        validate_a0_a1_structure(
            combined_case,
            expected_rows=(
                EXPECTED_A0_ROWS
            ),
            expected_mismatches=(
                EXPECTED_CLEAN_CONTROL_ROWS
            ),
        )
    )

    corrected_combined, global_changed = (
        corrected_case_table(
            combined_case
        )
    )

    corrected_structure = (
        validate_a0_a1_structure_after_fix(
            corrected_combined
        )
    )

    stamp = datetime.now().strftime(
        "%Y%m%d_%H%M%S_%f"
    )
    repair_dir = (
        REPAIR_ROOT
        / (
            "a0_clean_control_majority_repair_"
            + stamp
        )
    )
    backup_dir = (
        repair_dir
        / "backup"
    )
    backup_dir.mkdir(
        parents=True,
        exist_ok=False,
    )

    affected_files: list[
        Path
    ] = [
        COMBINED_CASE_NPY,
        COMBINED_CASE_CSV,
        RUN_MANIFEST,
    ]

    unit_payloads: list[
        dict[str, Any]
    ] = []

    for unit_name in UNITS:
        unit_dir = (
            UNIT_ROOT
            / unit_name
        )
        unit_case_npy = (
            unit_dir
            / "component_ablation_unit_case.npy"
        )
        unit_case_csv = (
            unit_dir
            / "component_ablation_unit_case.csv"
        )
        unit_manifest_path = (
            unit_dir
            / "component_ablation_unit_manifest.json"
        )

        for path in (
            unit_case_npy,
            unit_case_csv,
            unit_manifest_path,
        ):
            require_path(path)
            affected_files.append(
                path
            )

        unit_manifest = load_json(
            unit_manifest_path
        )

        if unit_manifest.get(
            "status"
        ) != "passed":
            raise AssertionError(
                f"{unit_name}: unit manifest did not pass."
            )

        current_unit_case_hash = (
            sha256_file(
                unit_case_npy
            )
        )

        if current_unit_case_hash != (
            unit_manifest.get(
                "output_hashes",
                {},
            ).get(
                "case"
            )
        ):
            raise AssertionError(
                f"{unit_name}: unit case hash mismatch."
            )

        unit_case = read_table(
            unit_case_npy
        )

        unit_structure = (
            validate_a0_a1_structure_unit(
                unit_case,
                unit_name=unit_name,
            )
        )

        corrected_unit = (
            unit_case.copy()
        )

        unit_a0_mask = (
            corrected_unit[
                "variant_id"
            ].eq(
                "A0_full"
            )
        )

        unit_a0 = corrected_unit.loc[
            unit_a0_mask
        ].copy()

        observed = bool_array(
            unit_a0[
                "event_detected_majority"
            ],
            label=(
                f"{unit_name}.A0.majority"
            ),
        )
        expected = expected_majority(
            unit_a0
        )

        unit_changed = int(
            (
                observed
                != expected
            ).sum()
        )

        if unit_changed != (
            EXPECTED_CHANGED_PER_UNIT
        ):
            raise AssertionError(
                f"{unit_name}: changed rows="
                f"{unit_changed}, expected="
                f"{EXPECTED_CHANGED_PER_UNIT}"
            )

        corrected_unit.loc[
            unit_a0_mask,
            "event_detected_majority",
        ] = expected.astype(
            np.bool_
        )

        validate_a0_a1_structure_after_fix(
            corrected_unit
        )

        unit_payloads.append(
            {
                "unit_name": (
                    unit_name
                ),
                "case_npy": (
                    unit_case_npy
                ),
                "case_csv": (
                    unit_case_csv
                ),
                "manifest_path": (
                    unit_manifest_path
                ),
                "manifest": (
                    unit_manifest
                ),
                "corrected": (
                    corrected_unit
                ),
                "changed_rows": (
                    unit_changed
                ),
                "structure_before": (
                    unit_structure
                ),
            }
        )

    # Back up all files before writing any replacement.
    for path in affected_files:
        relative = path.relative_to(
            RESULT_DIR
        )
        destination = (
            backup_dir
            / relative
        )
        destination.parent.mkdir(
            parents=True,
            exist_ok=True,
        )
        shutil.copy2(
            path,
            destination,
        )

    temp_files: list[
        Path
    ] = []

    try:
        combined_npy_temp = (
            COMBINED_CASE_NPY.with_name(
                COMBINED_CASE_NPY.stem
                + ".repair_tmp.npy"
            )
        )
        combined_csv_temp = (
            COMBINED_CASE_CSV.with_name(
                COMBINED_CASE_CSV.stem
                + ".repair_tmp.csv"
            )
        )

        save_table_temp(
            corrected_combined,
            combined_npy_temp,
            combined_csv_temp,
        )
        temp_files.extend(
            [
                combined_npy_temp,
                combined_csv_temp,
            ]
        )

        new_combined_hash = (
            sha256_file(
                combined_npy_temp
            )
        )

        unit_replacement_records = []

        for payload in unit_payloads:
            case_npy = payload[
                "case_npy"
            ]
            case_csv = payload[
                "case_csv"
            ]

            npy_temp = case_npy.with_name(
                case_npy.stem
                + ".repair_tmp.npy"
            )
            csv_temp = case_csv.with_name(
                case_csv.stem
                + ".repair_tmp.csv"
            )

            save_table_temp(
                payload[
                    "corrected"
                ],
                npy_temp,
                csv_temp,
            )
            temp_files.extend(
                [
                    npy_temp,
                    csv_temp,
                ]
            )

            new_case_hash = (
                sha256_file(
                    npy_temp
                )
            )

            unit_manifest = dict(
                payload[
                    "manifest"
                ]
            )
            unit_manifest[
                "output_hashes"
            ] = dict(
                unit_manifest.get(
                    "output_hashes",
                    {}
                )
            )
            unit_manifest[
                "output_hashes"
            ][
                "case"
            ] = new_case_hash
            unit_manifest.setdefault(
                "repair_history",
                [],
            ).append(
                {
                    "repair_id": (
                        REPAIR_ID
                    ),
                    "applied_at": datetime.now().isoformat(
                        timespec="seconds"
                    ),
                    "changed_rows": int(
                        payload[
                            "changed_rows"
                        ]
                    ),
                    "field": (
                        "event_detected_majority"
                    ),
                    "variant": (
                        "A0_full"
                    ),
                    "affected_case_type": (
                        "clean_control"
                    ),
                    "detector_rerun": False,
                    "prediction_masks_changed": False,
                    "time_table_changed": False,
                }
            )

            manifest_temp = (
                payload[
                    "manifest_path"
                ].with_name(
                    payload[
                        "manifest_path"
                    ].stem
                    + ".repair_tmp.json"
                )
            )
            manifest_temp.write_text(
                json.dumps(
                    unit_manifest,
                    ensure_ascii=False,
                    indent=2,
                ),
                encoding="utf-8",
            )
            temp_files.append(
                manifest_temp
            )

            unit_replacement_records.append(
                {
                    **payload,
                    "npy_temp": (
                        npy_temp
                    ),
                    "csv_temp": (
                        csv_temp
                    ),
                    "manifest_temp": (
                        manifest_temp
                    ),
                    "new_case_hash": (
                        new_case_hash
                    ),
                }
            )

        repaired_manifest = dict(
            manifest
        )
        repaired_manifest[
            "output_hashes"
        ] = dict(
            repaired_manifest.get(
                "output_hashes",
                {}
            )
        )
        repaired_manifest[
            "output_hashes"
        ][
            "combined_case"
        ] = new_combined_hash

        repair_record = {
            "repair_id": REPAIR_ID,
            "applied_at": datetime.now().isoformat(
                timespec="seconds"
            ),
            "field": (
                "event_detected_majority"
            ),
            "variant": (
                "A0_full"
            ),
            "affected_case_type": (
                "clean_control"
            ),
            "cause": (
                "Unconditional majority expression evaluated "
                "0 >= ceil(0/2) as True for no-event cases."
            ),
            "global_changed_rows": (
                global_changed
            ),
            "changed_rows_per_unit": {
                record[
                    "unit_name"
                ]: int(
                    record[
                        "changed_rows"
                    ]
                )
                for record in (
                    unit_replacement_records
                )
            },
            "backup_directory": str(
                backup_dir.resolve()
            ),
            "detector_rerun": False,
            "benchmark_regenerated": False,
            "reference_statistics_changed": False,
            "prediction_masks_changed": False,
            "time_predictions_changed": False,
            "overall_summary_changed": False,
            "unit_summary_changed": False,
            "old_combined_case_sha256": (
                output_hashes[
                    "combined_case"
                ]
            ),
            "new_combined_case_sha256": (
                new_combined_hash
            ),
        }

        repaired_manifest.setdefault(
            "repair_history",
            [],
        ).append(
            repair_record
        )

        manifest_temp = (
            RUN_MANIFEST.with_name(
                RUN_MANIFEST.stem
                + ".repair_tmp.json"
            )
        )
        manifest_temp.write_text(
            json.dumps(
                repaired_manifest,
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
        temp_files.append(
            manifest_temp
        )

        repair_audit = {
            "status": "passed",
            "created_at": datetime.now().isoformat(
                timespec="seconds"
            ),
            "repair_id": REPAIR_ID,
            "project_root": str(
                ROOT
            ),
            "result_directory": str(
                RESULT_DIR
            ),
            "backup_directory": str(
                backup_dir
            ),
            "stage18a_script_sha256": (
                sha256_file(
                    STAGE18A_PATH
                )
            ),
            "before": (
                structure_audit
            ),
            "after": (
                corrected_structure
            ),
            "global_changed_rows": (
                global_changed
            ),
            "changed_rows_per_unit": {
                record[
                    "unit_name"
                ]: int(
                    record[
                        "changed_rows"
                    ]
                )
                for record in (
                    unit_replacement_records
                )
            },
            "old_hashes": {
                "combined_case": (
                    output_hashes[
                        "combined_case"
                    ]
                ),
                "combined_time": (
                    output_hashes[
                        "combined_time"
                    ]
                ),
                "overall_summary": (
                    output_hashes[
                        "overall_summary"
                    ]
                ),
                "unit_summary": (
                    output_hashes[
                        "unit_summary"
                    ]
                ),
            },
            "new_hashes": {
                "combined_case": (
                    new_combined_hash
                ),
                "combined_time": (
                    sha256_file(
                        COMBINED_TIME_NPY
                    )
                ),
                "overall_summary": (
                    sha256_file(
                        SUMMARY_NPY
                    )
                ),
                "unit_summary": (
                    sha256_file(
                        UNIT_SUMMARY_NPY
                    )
                ),
            },
            "unchanged_artifacts": {
                "combined_time": True,
                "overall_summary": True,
                "unit_summary": True,
                "prediction_masks": True,
                "benchmark": True,
                "references": True,
            },
        }

        audit_path = (
            repair_dir
            / "component_ablation_a0_majority_repair_audit.json"
        )
        audit_path.write_text(
            json.dumps(
                repair_audit,
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )

        # Commit unit replacements.
        for record in (
            unit_replacement_records
        ):
            os.replace(
                record[
                    "npy_temp"
                ],
                record[
                    "case_npy"
                ],
            )
            os.replace(
                record[
                    "csv_temp"
                ],
                record[
                    "case_csv"
                ],
            )
            os.replace(
                record[
                    "manifest_temp"
                ],
                record[
                    "manifest_path"
                ],
            )

        # Commit combined case and main manifest last.
        os.replace(
            combined_npy_temp,
            COMBINED_CASE_NPY,
        )
        os.replace(
            combined_csv_temp,
            COMBINED_CASE_CSV,
        )
        os.replace(
            manifest_temp,
            RUN_MANIFEST,
        )

    finally:
        for path in temp_files:
            if path.exists():
                path.unlink()

    final_manifest = load_json(
        RUN_MANIFEST
    )

    if final_manifest[
        "output_hashes"
    ][
        "combined_case"
    ] != sha256_file(
        COMBINED_CASE_NPY
    ):
        raise AssertionError(
            "Final combined-case manifest hash mismatch."
        )

    final_case = read_table(
        COMBINED_CASE_NPY
    )

    final_validation = (
        validate_a0_a1_structure_after_fix(
            final_case
        )
    )

    print("\n" + "=" * 120)
    print(
        "STAGE 18A DERIVED-FIELD REPAIR PASSED"
    )
    print("=" * 120)
    print(
        f"Global corrected rows   : "
        f"{global_changed}"
    )
    print(
        f"Corrected rows per unit : "
        f"{EXPECTED_CHANGED_PER_UNIT}"
    )
    print(
        "Changed field           : "
        "A0_full.event_detected_majority"
    )
    print(
        "Affected cases          : "
        "clean_control with event_time_count=0"
    )
    print(
        "Detector rerun          : False"
    )
    print(
        "Prediction masks changed: False"
    )
    print(
        "Time predictions changed: False"
    )
    print(
        f"Backup directory        : "
        f"{backup_dir}"
    )
    print(
        f"Repair audit            : "
        f"{audit_path}"
    )
    print(
        f"New combined case SHA256: "
        f"{sha256_file(COMBINED_CASE_NPY)}"
    )
    print(
        "A0/A1 majority after fix: "
        f"{final_validation['A0_A1_majority_exact_equal']}"
    )


def validate_a0_a1_structure_unit(
    frame: pd.DataFrame,
    *,
    unit_name: str,
) -> dict[str, Any]:
    audit = validate_a0_a1_structure(
        frame,
        expected_rows=(
            EXPECTED_CASES_PER_UNIT
        ),
        expected_mismatches=(
            EXPECTED_CHANGED_PER_UNIT
        ),
    )

    if audit[
        "a0_rows"
    ] != EXPECTED_CASES_PER_UNIT:
        raise AssertionError(
            f"{unit_name}: A0 rows="
            f"{audit['a0_rows']}, expected="
            f"{EXPECTED_CASES_PER_UNIT}"
        )

    if audit[
        "a0_majority_mismatch_rows"
    ] != EXPECTED_CHANGED_PER_UNIT:
        raise AssertionError(
            f"{unit_name}: majority mismatches="
            f"{audit['a0_majority_mismatch_rows']}, "
            f"expected={EXPECTED_CHANGED_PER_UNIT}"
        )

    return audit


def validate_a0_a1_structure_after_fix(
    frame: pd.DataFrame,
) -> dict[str, Any]:
    a0 = (
        frame[
            frame[
                "variant_id"
            ].eq(
                "A0_full"
            )
        ]
        .sort_values(
            "case_uid"
        )
        .reset_index(
            drop=True
        )
    )
    a1 = (
        frame[
            frame[
                "variant_id"
            ].eq(
                "A1_no_boundary_weight"
            )
        ]
        .sort_values(
            "case_uid"
        )
        .reset_index(
            drop=True
        )
    )

    if len(a0) != len(a1):
        raise AssertionError(
            "A0/A1 row counts differ after repair."
        )

    if not a0[
        "case_uid"
    ].astype(str).equals(
        a1[
            "case_uid"
        ].astype(str)
    ):
        raise AssertionError(
            "A0/A1 keys differ after repair."
        )

    a0_majority = bool_array(
        a0[
            "event_detected_majority"
        ],
        label=(
            "repaired A0 majority"
        ),
    )
    a1_majority = bool_array(
        a1[
            "event_detected_majority"
        ],
        label=(
            "A1 majority"
        ),
    )

    a0_expected = expected_majority(
        a0
    )
    a1_expected = expected_majority(
        a1
    )

    if not np.array_equal(
        a0_majority,
        a0_expected,
    ):
        raise AssertionError(
            "Repaired A0 majority remains inconsistent."
        )

    if not np.array_equal(
        a1_majority,
        a1_expected,
    ):
        raise AssertionError(
            "A1 majority is inconsistent."
        )

    if not np.array_equal(
        a0_majority,
        a1_majority,
    ):
        raise AssertionError(
            "A0/A1 majority fields differ after repair."
        )

    return {
        "A0_majority_internally_consistent": True,
        "A1_majority_internally_consistent": True,
        "A0_A1_majority_exact_equal": True,
        "row_count": int(
            len(a0)
        ),
    }


if __name__ == "__main__":
    main()
