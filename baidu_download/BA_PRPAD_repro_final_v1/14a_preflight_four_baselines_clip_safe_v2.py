# -*- coding: utf-8 -*-
"""Preflight for the four formal baselines on clip-safe pilot v2.

This step is read-only. It verifies:
- independently audited clip-safe-v2 benchmark;
- completed BA-PRPAD result needed for the later five-method comparison;
- exact hashes of the frozen formal baseline source files;
- availability and signatures of formal baseline functions;
- six full-population year-region inputs through load_required_tables();
- pilot parcel presence and same-crop reference support in each unit;
- no output collision for the planned four-baseline result directory.

Outputs
-------
output_npy_v1/13_semisynthetic_results_v1/
    pilot_clip_safe_v2_four_baselines/
        preflight/
            four_baseline_preflight_unit_summary.npy/.csv
            four_baseline_preflight_case_support.npy/.csv
            four_baseline_preflight_manifest.json

Run from project root:
    python .\14a_preflight_four_baselines_clip_safe_v2.py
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


YEARS = ("2019", "2020")
REGIONS = ("TCG", "TCF", "TDG")
UNITS = tuple(
    (year, region)
    for year in YEARS
    for region in REGIONS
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

MIN_MEANSTD_REFERENCE = 3
MIN_EXTRA_REFERENCE = 5

PLANNED_RESULT_NAME = "pilot_clip_safe_v2_four_baselines"


def resolve_project_root() -> Path:
    here = Path(__file__).resolve()
    for candidate in (here.parent, here.parents[1]):
        if (
            (candidate / "output_npy_v1").exists()
            and (candidate / "npy_table_io.py").exists()
        ):
            return candidate
    raise FileNotFoundError(
        "Could not locate project root. Store this script in the project root "
        "or in its semisynthetic subdirectory."
    )


PROJECT_ROOT = resolve_project_root()
OUTPUT_ROOT = PROJECT_ROOT / "output_npy_v1"

PILOT_DIR = OUTPUT_ROOT / "12_semisynthetic_pilot_clip_safe_v2"
CASE_INDEX_PATH = PILOT_DIR / "pilot_generated_case_index.npy"
TIME_GT_PATH = PILOT_DIR / "pilot_parcel_time_ground_truth.npy"
EVENT_GT_PATH = PILOT_DIR / "pilot_event_ground_truth.npy"
PILOT_AUDIT_PATH = PILOT_DIR / "clip_safe_v2_independent_audit.json"

BA_DIR = (
    OUTPUT_ROOT
    / "13_semisynthetic_results_v1"
    / "pilot_clip_safe_v2_ba_prpad_k2p0_tau0p4_bw1p5"
)
BA_TIME_PATH = BA_DIR / "ba_prpad_clip_safe_v2_time_predictions.npy"
BA_CASE_PATH = BA_DIR / "ba_prpad_clip_safe_v2_case_summary.npy"
BA_METRICS_PATH = BA_DIR / "ba_prpad_clip_safe_v2_interpretable_metrics.npy"
BA_RUN_AUDIT_PATH = BA_DIR / "ba_prpad_clip_safe_v2_run_audit.json"
BA_INTERPRET_AUDIT_PATH = (
    BA_DIR / "ba_prpad_clip_safe_v2_interpretation_audit.json"
)

RESULT_DIR = (
    OUTPUT_ROOT
    / "13_semisynthetic_results_v1"
    / PLANNED_RESULT_NAME
)
PREFLIGHT_DIR = RESULT_DIR / "preflight"

UNIT_NPY = PREFLIGHT_DIR / "four_baseline_preflight_unit_summary.npy"
UNIT_CSV = PREFLIGHT_DIR / "four_baseline_preflight_unit_summary.csv"

CASE_NPY = PREFLIGHT_DIR / "four_baseline_preflight_case_support.npy"
CASE_CSV = PREFLIGHT_DIR / "four_baseline_preflight_case_support.csv"

MANIFEST_JSON = PREFLIGHT_DIR / "four_baseline_preflight_manifest.json"


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            block = handle.read(chunk_size)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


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


def pick_crop_column(frame: pd.DataFrame) -> str:
    for name in ("crop_id", "crop_label"):
        if name in frame.columns:
            return name
    raise KeyError(
        "Could not find crop column. Expected crop_id or crop_label."
    )


def pick_key_columns(frame: pd.DataFrame) -> list[str]:
    required = ["file", "parcel_id"]
    require_columns(frame, set(required), "baseline input table")
    keys = []
    for optional in ("year", "region", "experiment_id"):
        if optional in frame.columns:
            keys.append(optional)
    keys.extend(required)
    return keys


def normalize_year(value: Any) -> str:
    text = str(value)
    if text.endswith(".0"):
        text = text[:-2]
    return text


def normalize_region(value: Any) -> str:
    return str(value).strip()


def normalize_file(value: Any) -> str:
    return str(value)


def normalize_parcel_id(value: Any) -> int:
    return int(float(value))


def case_match_mask(
    frame: pd.DataFrame,
    *,
    year: str,
    region: str,
    file_name: str,
    parcel_id: int,
) -> pd.Series:
    mask = (
        frame["file"].astype(str).eq(file_name)
        & pd.to_numeric(
            frame["parcel_id"],
            errors="coerce",
        ).eq(parcel_id)
    )
    if "year" in frame.columns:
        mask &= frame["year"].map(normalize_year).eq(year)
    if "region" in frame.columns:
        mask &= frame["region"].map(normalize_region).eq(region)
    return mask


def unique_parcel_crop_support(
    frame: pd.DataFrame,
    *,
    crop_column: str,
    crop_value: Any,
) -> int:
    crop_numeric = pd.to_numeric(frame[crop_column], errors="coerce")
    try:
        target_crop = float(crop_value)
        crop_mask = crop_numeric.eq(target_crop)
    except (TypeError, ValueError):
        crop_mask = frame[crop_column].astype(str).eq(str(crop_value))

    sub = frame[crop_mask].copy()
    if sub.empty:
        return 0

    keys = pick_key_columns(sub)
    return int(sub[keys].drop_duplicates().shape[0])


def main() -> None:
    print("=" * 120)
    print("PREFLIGHT — FOUR FORMAL BASELINES ON CLIP-SAFE PILOT V2")
    print("=" * 120)
    print(f"Project root   : {PROJECT_ROOT}")
    print(f"Pilot dir      : {PILOT_DIR}")
    print(f"BA result dir  : {BA_DIR}")
    print(f"Planned result : {RESULT_DIR}")
    print("=" * 120)

    for path in (
        CASE_INDEX_PATH,
        TIME_GT_PATH,
        EVENT_GT_PATH,
        PILOT_AUDIT_PATH,
        BA_TIME_PATH,
        BA_CASE_PATH,
        BA_METRICS_PATH,
        BA_RUN_AUDIT_PATH,
        BA_INTERPRET_AUDIT_PATH,
    ):
        require_path(path)

    pilot_audit = json.loads(
        PILOT_AUDIT_PATH.read_text(encoding="utf-8")
    )
    if pilot_audit.get("status") != "passed":
        raise AssertionError("Clip-safe-v2 independent audit did not pass.")
    if int(pilot_audit.get("audited_cases", -1)) != 120:
        raise AssertionError("Clip-safe-v2 audited_cases is not 120.")
    if int(pilot_audit.get("failed_case_rows", -1)) != 0:
        raise AssertionError("Clip-safe-v2 independent audit has failures.")

    ba_run_audit = json.loads(
        BA_RUN_AUDIT_PATH.read_text(encoding="utf-8")
    )
    ba_interpret_audit = json.loads(
        BA_INTERPRET_AUDIT_PATH.read_text(encoding="utf-8")
    )
    if ba_run_audit.get("status") != "passed":
        raise AssertionError("BA-PRPAD run audit did not pass.")
    if ba_interpret_audit.get("status") != "passed":
        raise AssertionError("BA-PRPAD interpretation audit did not pass.")

    cases = read_table(CASE_INDEX_PATH)
    time_gt = read_table(TIME_GT_PATH)
    event_gt = read_table(EVENT_GT_PATH)
    ba_time = read_table(BA_TIME_PATH)
    ba_case = read_table(BA_CASE_PATH)
    ba_metrics = read_table(BA_METRICS_PATH)

    require_columns(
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
            "clean_case_path",
            "injected_case_path",
            "reference_path",
        },
        "clip-safe-v2 case index",
    )

    if len(cases) != 120:
        raise AssertionError(f"Pilot cases={len(cases)}, expected=120.")
    if cases["case_uid"].nunique() != 120:
        raise AssertionError("Pilot case_uid is not unique.")
    if cases["parcel_uid"].nunique() != 120:
        raise AssertionError("Pilot parcel_uid is not unique.")

    if len(ba_case) != 120:
        raise AssertionError(f"BA case rows={len(ba_case)}, expected=120.")
    if ba_case["case_uid"].nunique() != 120:
        raise AssertionError("BA case_uid is not unique.")

    source_hashes: dict[str, dict[str, Any]] = {}
    for filename, expected_hash in EXPECTED_SOURCE_HASHES.items():
        path = PROJECT_ROOT / filename
        require_path(path)
        actual_hash = sha256_file(path)
        source_hashes[filename] = {
            "path": str(path),
            "expected_sha256": expected_hash,
            "actual_sha256": actual_hash,
            "match": actual_hash == expected_hash,
        }
        print(
            f"{filename:42s} "
            f"hash_match={actual_hash == expected_hash}"
        )
        if actual_hash != expected_hash:
            raise AssertionError(
                f"Frozen source changed: {filename}\n"
                f"expected={expected_hash}\nactual={actual_hash}"
            )

    import stage6_additional_baselines as additional

    function_signatures: dict[str, str] = {}
    for name in REQUIRED_ADDITIONAL_FUNCTIONS:
        function = getattr(additional, name, None)
        if function is None or not callable(function):
            raise AttributeError(
                f"stage6_additional_baselines.{name} is missing."
            )
        function_signatures[name] = str(inspect.signature(function))

    unit_rows: list[dict[str, Any]] = []
    case_rows: list[dict[str, Any]] = []
    input_paths: dict[str, dict[str, str]] = {}

    for year, region in UNITS:
        unit_name = f"{year}_{region}"
        experiment_dir = OUTPUT_ROOT / unit_name
        require_path(experiment_dir)

        print("\n" + "-" * 120)
        print(f"LOAD FORMAL BASELINE INPUTS: {unit_name}")
        print("-" * 120)

        tables = additional.load_required_tables(experiment_dir)

        required_table_names = (
            "center_df",
            "boundary_df",
            "all_df",
            "time_cols",
            "paths",
        )
        missing_table_names = [
            name for name in required_table_names if name not in tables
        ]
        if missing_table_names:
            raise KeyError(
                f"{unit_name}: load_required_tables missing "
                f"{missing_table_names}"
            )

        center_df = tables["center_df"]
        boundary_df = tables["boundary_df"]
        all_df = tables["all_df"]
        time_cols = list(tables["time_cols"])
        paths = {
            str(key): str(value)
            for key, value in dict(tables["paths"]).items()
        }

        if not isinstance(center_df, pd.DataFrame):
            raise TypeError(f"{unit_name}: center_df is not a DataFrame.")
        if not isinstance(boundary_df, pd.DataFrame):
            raise TypeError(f"{unit_name}: boundary_df is not a DataFrame.")
        if not isinstance(all_df, pd.DataFrame):
            raise TypeError(f"{unit_name}: all_df is not a DataFrame.")
        if center_df.empty:
            raise AssertionError(f"{unit_name}: center_df is empty.")
        if all_df.empty:
            raise AssertionError(f"{unit_name}: all_df is empty.")
        if not time_cols:
            raise AssertionError(f"{unit_name}: no time columns.")

        for column in time_cols:
            if column not in center_df.columns:
                raise KeyError(
                    f"{unit_name}: center_df missing time column {column}"
                )
            if column not in all_df.columns:
                raise KeyError(
                    f"{unit_name}: all_df missing time column {column}"
                )

        crop_column = pick_crop_column(center_df)
        require_columns(
            center_df,
            {"file", "parcel_id", crop_column},
            f"{unit_name} center_df",
        )

        unit_cases = cases[
            cases["year"].map(normalize_year).eq(year)
            & cases["region"].map(normalize_region).eq(region)
        ].copy()

        if len(unit_cases) != 20:
            raise AssertionError(
                f"{unit_name}: pilot cases={len(unit_cases)}, expected=20."
            )

        min_same_crop_parcels = np.inf
        missing_pilot_parcels = 0
        insufficient_meanstd = 0
        insufficient_extra = 0

        for _, case in unit_cases.iterrows():
            file_name = normalize_file(case["file"])
            parcel_id = normalize_parcel_id(case["parcel_id"])
            crop_label = case["crop_label"]

            target_rows = center_df[
                case_match_mask(
                    center_df,
                    year=year,
                    region=region,
                    file_name=file_name,
                    parcel_id=parcel_id,
                )
            ]

            target_present = not target_rows.empty
            if not target_present:
                missing_pilot_parcels += 1
                target_crop_value = crop_label
            else:
                crop_values = target_rows[crop_column].dropna().unique()
                if len(crop_values) != 1:
                    raise AssertionError(
                        f"{case['parcel_uid']}: target crop rows "
                        f"have values={crop_values}"
                    )
                target_crop_value = crop_values[0]

            same_crop_parcels = unique_parcel_crop_support(
                center_df,
                crop_column=crop_column,
                crop_value=target_crop_value,
            )
            loo_reference_count = max(0, same_crop_parcels - 1)
            min_same_crop_parcels = min(
                min_same_crop_parcels,
                same_crop_parcels,
            )

            meanstd_ok = loo_reference_count >= MIN_MEANSTD_REFERENCE
            extra_ok = same_crop_parcels >= MIN_EXTRA_REFERENCE

            insufficient_meanstd += int(not meanstd_ok)
            insufficient_extra += int(not extra_ok)

            case_rows.append(
                {
                    "year": year,
                    "region": region,
                    "experiment_id": unit_name,
                    "case_uid": str(case["case_uid"]),
                    "parcel_uid": str(case["parcel_uid"]),
                    "pilot_case_type": str(case["pilot_case_type"]),
                    "file": file_name,
                    "parcel_id": parcel_id,
                    "crop_label_manifest": crop_label,
                    "formal_crop_column": crop_column,
                    "formal_crop_value": target_crop_value,
                    "target_present_in_formal_center": target_present,
                    "same_crop_unique_parcels": same_crop_parcels,
                    "loo_reference_count": loo_reference_count,
                    "meanstd_min3_ok": meanstd_ok,
                    "parcelmeanstd_iforest_min5_ok": extra_ok,
                    "time_column_count": len(time_cols),
                }
            )

        if missing_pilot_parcels:
            raise AssertionError(
                f"{unit_name}: {missing_pilot_parcels} pilot parcels "
                "missing from formal center input."
            )
        if insufficient_meanstd:
            raise AssertionError(
                f"{unit_name}: {insufficient_meanstd} cases have <3 LOO refs."
            )
        if insufficient_extra:
            raise AssertionError(
                f"{unit_name}: {insufficient_extra} cases have <5 crop refs."
            )

        path_hashes: dict[str, str] = {}
        for key, value in paths.items():
            path = Path(value)
            require_path(path)
            path_hashes[key] = sha256_file(path)

        input_paths[unit_name] = {
            key: value for key, value in paths.items()
        }

        unit_rows.append(
            {
                "year": year,
                "region": region,
                "experiment_id": unit_name,
                "experiment_dir": str(experiment_dir),
                "pilot_case_count": int(len(unit_cases)),
                "center_rows": int(len(center_df)),
                "boundary_rows": int(len(boundary_df)),
                "all_rows": int(len(all_df)),
                "time_column_count": int(len(time_cols)),
                "first_time_column": str(time_cols[0]),
                "last_time_column": str(time_cols[-1]),
                "crop_column": crop_column,
                "unique_center_parcels": int(
                    center_df[
                        pick_key_columns(center_df)
                    ].drop_duplicates().shape[0]
                ),
                "minimum_same_crop_unique_parcels_for_pilot": int(
                    min_same_crop_parcels
                ),
                "missing_pilot_parcels": int(missing_pilot_parcels),
                "insufficient_meanstd_cases": int(insufficient_meanstd),
                "insufficient_extra_cases": int(insufficient_extra),
                "input_path_count": int(len(paths)),
                "input_hash_count": int(len(path_hashes)),
                "preflight_passed": True,
            }
        )

        print(
            f"{unit_name}: center={len(center_df):,}, "
            f"boundary={len(boundary_df):,}, all={len(all_df):,}, "
            f"times={len(time_cols)}, pilot=20, "
            f"min_same_crop={int(min_same_crop_parcels)}"
        )

    unit_summary = pd.DataFrame(unit_rows)
    case_support = pd.DataFrame(case_rows)

    if len(unit_summary) != 6:
        raise AssertionError(
            f"Unit summary rows={len(unit_summary)}, expected=6."
        )
    if len(case_support) != 120:
        raise AssertionError(
            f"Case support rows={len(case_support)}, expected=120."
        )
    if not case_support["target_present_in_formal_center"].all():
        raise AssertionError("Some pilot targets are absent.")
    if not case_support["meanstd_min3_ok"].all():
        raise AssertionError("Some MeanSTD/MedianMAD references are insufficient.")
    if not case_support["parcelmeanstd_iforest_min5_ok"].all():
        raise AssertionError("Some ParcelMeanSTD/IForest supports are insufficient.")

    planned_outputs = [
        RESULT_DIR / name
        for name in (
            "four_baseline_time_predictions.npy",
            "four_baseline_case_summary.npy",
            "four_baseline_interpretable_metrics.npy",
            "five_method_comparison.npy",
        )
    ]
    collisions = [str(path) for path in planned_outputs if path.exists()]
    if collisions:
        raise FileExistsError(
            "Planned four-baseline outputs already exist. Archive only the "
            "planned result directory before a new run:\n"
            + "\n".join(collisions)
        )

    PREFLIGHT_DIR.mkdir(parents=True, exist_ok=True)

    save_dataframe_npy(unit_summary, UNIT_NPY)
    unit_summary.to_csv(
        UNIT_CSV,
        index=False,
        encoding="utf-8-sig",
    )

    save_dataframe_npy(case_support, CASE_NPY)
    case_support.to_csv(
        CASE_CSV,
        index=False,
        encoding="utf-8-sig",
    )

    manifest = {
        "status": "passed",
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "project_root": str(PROJECT_ROOT),
        "pilot_directory": str(PILOT_DIR),
        "ba_result_directory": str(BA_DIR),
        "planned_result_directory": str(RESULT_DIR),
        "pilot_case_count": int(len(cases)),
        "pilot_time_rows": int(len(time_gt)),
        "pilot_event_rows": int(len(event_gt)),
        "ba_time_rows": int(len(ba_time)),
        "ba_case_rows": int(len(ba_case)),
        "ba_metric_rows": int(len(ba_metrics)),
        "source_hashes": source_hashes,
        "formal_function_signatures": function_signatures,
        "unit_count": int(len(unit_summary)),
        "case_support_rows": int(len(case_support)),
        "input_paths": input_paths,
        "preflight_outputs": {
            "unit_summary": str(UNIT_NPY),
            "case_support": str(CASE_NPY),
        },
    }

    MANIFEST_JSON.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print("\n" + "=" * 120)
    print("FOUR-BASELINE PREFLIGHT PASSED")
    print("=" * 120)
    print(f"Pilot cases          : {len(cases)}")
    print(f"Units                : {len(unit_summary)}")
    print(f"Case-support rows    : {len(case_support)}")
    print(f"All source hashes    : matched")
    print(f"All pilot targets    : present")
    print(f"All reference support: sufficient")
    print(f"Unit summary NPY     : {UNIT_NPY}")
    print(f"Case support NPY     : {CASE_NPY}")
    print(f"Manifest JSON        : {MANIFEST_JSON}")


if __name__ == "__main__":
    main()
