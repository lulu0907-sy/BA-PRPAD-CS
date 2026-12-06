# -*- coding: utf-8 -*-
"""Read-only clipping-feasibility scan for the semi-synthetic pilot.

Purpose
-------
The current production-range pilot clips a substantial fraction of injected
observations to NDVI_MIN. This script does NOT regenerate or modify any case.
Instead, it enumerates all candidate 3-time windows under the same eligibility
rules as 12e and measures the minimum achievable floor-clipping burden for each
of the 84 injected pilot parcels.

Decision rule evaluated
-----------------------
Primary target:
- case-level floor clipping ratio <= 5%
- maximum per-time floor clipping ratio <= 10%

Selection priority:
1. desired early/middle/late stage;
2. any stage as an explicit stage fallback;
3. otherwise the parcel requires replacement.

Outputs
-------
output_npy_v1/12_semisynthetic_pilot_v1/clip_feasibility_v1/
    pilot_clip_feasibility_by_case.npy/.csv
    pilot_clip_feasibility_candidates.npy/.csv
    pilot_clip_feasibility_summary.npy/.csv
    pilot_clip_feasibility_audit.json

Run from the project root:
    python .\12g_scan_clip_feasibility.py
"""

from __future__ import annotations

import hashlib
import json
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from config import NDVI_MIN
from npy_table_io import read_table, save_dataframe_npy


INJECTION_SEED = 42
MIN_REFERENCE_VALID_COUNT = 10

WINDOW_TIERS = (
    ("strict", 1.0, 0.80),
    ("relaxed_1p5", 1.5, 0.80),
    ("relaxed_2p0", 2.0, 0.70),
)

STAGES = ("early", "middle", "late")

PRIMARY_MAX_CASE_CLIP_RATIO = 0.05
PRIMARY_MAX_TIME_CLIP_RATIO = 0.10

REPORT_THRESHOLDS = (
    0.00,
    0.01,
    0.05,
    0.10,
    0.20,
)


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
PILOT_DIR = (
    PROJECT_ROOT
    / "output_npy_v1"
    / "12_semisynthetic_pilot_v1"
)

PILOT_MANIFEST_PATH = PILOT_DIR / "pilot_parcel_manifest.npy"
CLEAN_INDEX_PATH = PILOT_DIR / "clean_case_index.npy"
REFERENCE_INDEX_PATH = PILOT_DIR / "clean_reference_index.npy"

OUT_DIR = PILOT_DIR / "clip_feasibility_v1"

CASE_NPY = OUT_DIR / "pilot_clip_feasibility_by_case.npy"
CASE_CSV = OUT_DIR / "pilot_clip_feasibility_by_case.csv"

CANDIDATE_NPY = OUT_DIR / "pilot_clip_feasibility_candidates.npy"
CANDIDATE_CSV = OUT_DIR / "pilot_clip_feasibility_candidates.csv"

SUMMARY_NPY = OUT_DIR / "pilot_clip_feasibility_summary.npy"
SUMMARY_CSV = OUT_DIR / "pilot_clip_feasibility_summary.csv"

AUDIT_JSON = OUT_DIR / "pilot_clip_feasibility_audit.json"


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


def stable_rng(seed: int, text: str) -> np.random.Generator:
    digest = hashlib.sha256(
        f"{seed}|{text}".encode("utf-8")
    ).digest()
    derived_seed = int.from_bytes(
        digest[:8],
        byteorder="little",
        signed=False,
    )
    return np.random.default_rng(derived_seed)


def assign_desired_stages(targets: pd.DataFrame) -> pd.DataFrame:
    targets = targets.copy()
    targets["desired_event_stage"] = "none"

    injection_rows = targets[
        targets["pilot_case_type"].isin(
            ["core_level_shift", "boundary_only"]
        )
    ]

    for (_, _, case_type), group in injection_rows.groupby(
        ["year", "region", "pilot_case_type"],
        sort=True,
    ):
        ordered_indices = (
            group.sort_values(["parcel_uid", "case_uid"])
            .index
            .to_list()
        )
        sequence = [
            STAGES[position % len(STAGES)]
            for position in range(len(ordered_indices))
        ]
        targets.loc[
            ordered_indices,
            "desired_event_stage",
        ] = sequence

    return targets


def stage_of_window(
    start: int,
    duration: int,
    time_count: int,
) -> str:
    midpoint = start + (duration - 1) / 2.0
    relative = (midpoint + 0.5) / float(time_count)

    if relative < 1.0 / 3.0:
        return "early"
    if relative < 2.0 / 3.0:
        return "middle"
    return "late"


def candidate_starts(
    eligible: np.ndarray,
    duration: int,
) -> list[int]:
    starts: list[int] = []
    stop = len(eligible) - duration + 1
    for start in range(max(0, stop)):
        if bool(
            np.all(
                eligible[start : start + duration]
            )
        ):
            starts.append(start)
    return starts


def load_scalar(
    data: np.lib.npyio.NpzFile,
    key: str,
) -> Any:
    return data[key].item()


def evaluate_window(
    *,
    ndvi_clean: np.ndarray,
    valid_mask: np.ndarray,
    target_region_mask: np.ndarray,
    reference_sigma: np.ndarray,
    event_indices: np.ndarray,
    severity_sigma: float,
) -> dict[str, Any]:
    total_intended = 0
    total_clipped = 0
    per_time_intended: list[int] = []
    per_time_clipped: list[int] = []
    per_time_ratios: list[float] = []

    for time_index in event_indices:
        intended_pixels = (
            target_region_mask
            & valid_mask[:, time_index]
        )
        intended_count = int(intended_pixels.sum())

        if intended_count <= 0:
            raise AssertionError(
                f"No intended valid pixels at time index {time_index}"
            )

        shift = severity_sigma * reference_sigma[time_index]
        before = ndvi_clean[
            intended_pixels,
            time_index,
        ]
        clipped_count = int(
            np.sum(
                (before - shift) < NDVI_MIN
            )
        )

        total_intended += intended_count
        total_clipped += clipped_count
        per_time_intended.append(intended_count)
        per_time_clipped.append(clipped_count)
        per_time_ratios.append(
            clipped_count / intended_count
        )

    return {
        "intended_observation_count": total_intended,
        "floor_clipped_observation_count": total_clipped,
        "case_clip_ratio": (
            total_clipped / total_intended
            if total_intended
            else np.nan
        ),
        "max_time_clip_ratio": float(
            max(per_time_ratios)
        ),
        "mean_time_clip_ratio": float(
            np.mean(per_time_ratios)
        ),
        "per_time_intended": per_time_intended,
        "per_time_clipped": per_time_clipped,
        "per_time_clip_ratios": per_time_ratios,
    }


def best_candidate(
    frame: pd.DataFrame,
) -> pd.Series | None:
    if frame.empty:
        return None

    ordered = frame.sort_values(
        [
            "case_clip_ratio",
            "max_time_clip_ratio",
            "window_tier_index",
            "event_start_index",
        ],
        ascending=[True, True, True, True],
    )
    return ordered.iloc[0]


def value_or_default(
    row: pd.Series | None,
    column: str,
    default: Any,
) -> Any:
    if row is None:
        return default
    return row[column]


def main() -> None:
    print("=" * 120)
    print("READ-ONLY SEMI-SYNTHETIC CLIPPING FEASIBILITY SCAN")
    print("=" * 120)
    print(f"Project root      : {PROJECT_ROOT}")
    print(f"Pilot manifest    : {PILOT_MANIFEST_PATH}")
    print(f"Clean index       : {CLEAN_INDEX_PATH}")
    print(f"Reference index   : {REFERENCE_INDEX_PATH}")
    print(f"NDVI floor        : {NDVI_MIN}")
    print(
        f"Primary criterion : case <= "
        f"{PRIMARY_MAX_CASE_CLIP_RATIO:.0%}, "
        f"each time <= {PRIMARY_MAX_TIME_CLIP_RATIO:.0%}"
    )
    print("=" * 120)

    for path in (
        PILOT_MANIFEST_PATH,
        CLEAN_INDEX_PATH,
        REFERENCE_INDEX_PATH,
    ):
        if not path.exists():
            raise FileNotFoundError(path)

    pilot = read_table(PILOT_MANIFEST_PATH)
    clean_index = read_table(CLEAN_INDEX_PATH)
    reference_index = read_table(
        REFERENCE_INDEX_PATH
    )

    validate_required_columns(
        pilot,
        {
            "year",
            "region",
            "file",
            "parcel_id",
            "crop_label",
            "parcel_uid",
            "case_uid",
            "pilot_case_type",
            "severity_sigma",
            "duration_valid_times",
            "time_count",
        },
        "pilot manifest",
    )

    validate_required_columns(
        clean_index,
        {
            "parcel_uid",
            "case_uid",
            "clean_case_path",
            "clean_case_sha256",
        },
        "clean index",
    )

    validate_required_columns(
        reference_index,
        {
            "parcel_uid",
            "case_uid",
            "reference_path",
            "reference_sha256",
            "reference_count_match",
            "target_curve_match",
        },
        "reference index",
    )

    targets = (
        pilot.merge(
            clean_index[
                [
                    "parcel_uid",
                    "case_uid",
                    "clean_case_path",
                    "clean_case_sha256",
                ]
            ],
            on=["parcel_uid", "case_uid"],
            how="left",
            validate="one_to_one",
        )
        .merge(
            reference_index[
                [
                    "parcel_uid",
                    "case_uid",
                    "reference_path",
                    "reference_sha256",
                    "reference_count_match",
                    "target_curve_match",
                ]
            ],
            on=["parcel_uid", "case_uid"],
            how="left",
            validate="one_to_one",
        )
    )

    if len(targets) != 120:
        raise AssertionError(
            f"Expected 120 targets, found {len(targets)}"
        )

    if not targets["reference_count_match"].all():
        raise AssertionError(
            "Some reference-count checks failed."
        )
    if not targets["target_curve_match"].all():
        raise AssertionError(
            "Some target-curve checks failed."
        )

    targets = assign_desired_stages(targets)

    injection_targets = targets[
        targets["pilot_case_type"].isin(
            ["core_level_shift", "boundary_only"]
        )
    ].sort_values(
        ["year", "region", "pilot_case_type", "parcel_uid"]
    )

    if len(injection_targets) != 84:
        raise AssertionError(
            f"Expected 84 injection targets, found "
            f"{len(injection_targets)}"
        )

    candidate_rows: list[dict[str, Any]] = []

    for position, row in enumerate(
        injection_targets.itertuples(index=False),
        start=1,
    ):
        parcel_uid = str(row.parcel_uid)
        case_uid = str(row.case_uid)
        case_type = str(row.pilot_case_type)
        desired_stage = str(row.desired_event_stage)
        severity_sigma = float(row.severity_sigma)
        duration = int(row.duration_valid_times)

        clean_path = Path(str(row.clean_case_path))
        reference_path = Path(str(row.reference_path))

        if sha256_file(clean_path) != str(
            row.clean_case_sha256
        ):
            raise AssertionError(
                f"{parcel_uid}: clean-case SHA256 changed"
            )
        if sha256_file(reference_path) != str(
            row.reference_sha256
        ):
            raise AssertionError(
                f"{parcel_uid}: reference SHA256 changed"
            )

        with np.load(
            clean_path,
            allow_pickle=False,
        ) as clean:
            ndvi_clean = clean["ndvi_clean"].astype(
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
            time_columns = clean["time_columns"].astype(
                str
            )

            if str(
                load_scalar(clean, "parcel_uid")
            ) != parcel_uid:
                raise AssertionError(
                    f"{parcel_uid}: clean parcel_uid mismatch"
                )

        with np.load(
            reference_path,
            allow_pickle=False,
        ) as ref:
            target_core_curve = ref[
                "target_clean_center_curve"
            ].astype(np.float64, copy=True)
            reference_median = ref[
                "reference_median"
            ].astype(np.float64, copy=True)
            reference_sigma = ref[
                "reference_sigma_raw"
            ].astype(np.float64, copy=True)
            reference_valid_count = ref[
                "reference_valid_count"
            ].astype(np.int32, copy=True)
            ref_time_columns = ref[
                "time_columns"
            ].astype(str)

        if not np.array_equal(
            time_columns,
            ref_time_columns,
        ):
            raise AssertionError(
                f"{parcel_uid}: time columns differ"
            )

        if case_type == "core_level_shift":
            target_region_mask = center_mask
        elif case_type == "boundary_only":
            target_region_mask = boundary_mask
        else:
            raise ValueError(case_type)

        center_valid_ratio = valid_mask[
            center_mask,
            :
        ].mean(axis=0)
        target_valid_ratio = valid_mask[
            target_region_mask,
            :
        ].mean(axis=0)

        finite = (
            np.isfinite(target_core_curve)
            & np.isfinite(reference_median)
            & np.isfinite(reference_sigma)
            & (reference_sigma > 0)
            & (
                reference_valid_count
                >= MIN_REFERENCE_VALID_COUNT
            )
        )

        z_score = np.full(
            target_core_curve.shape,
            np.nan,
            dtype=np.float64,
        )
        z_score[finite] = np.abs(
            target_core_curve[finite]
            - reference_median[finite]
        ) / reference_sigma[finite]

        parcel_candidate_count = 0

        for tier_index, (
            tier_name,
            max_abs_z,
            min_valid_ratio,
        ) in enumerate(WINDOW_TIERS, start=1):
            eligible = (
                finite
                & (z_score <= max_abs_z)
                & (
                    center_valid_ratio
                    >= min_valid_ratio
                )
                & (
                    target_valid_ratio
                    >= min_valid_ratio
                )
            )

            for start in candidate_starts(
                eligible,
                duration,
            ):
                event_indices = np.arange(
                    start,
                    start + duration,
                    dtype=np.int32,
                )
                actual_stage = stage_of_window(
                    start,
                    duration,
                    len(eligible),
                )

                evaluated = evaluate_window(
                    ndvi_clean=ndvi_clean,
                    valid_mask=valid_mask,
                    target_region_mask=target_region_mask,
                    reference_sigma=reference_sigma,
                    event_indices=event_indices,
                    severity_sigma=severity_sigma,
                )

                candidate_rows.append(
                    {
                        "year": str(row.year),
                        "region": str(row.region),
                        "experiment_id": (
                            f"{row.year}_{row.region}"
                        ),
                        "file": str(row.file),
                        "parcel_id": int(row.parcel_id),
                        "crop_label": int(row.crop_label),
                        "parcel_uid": parcel_uid,
                        "case_uid": case_uid,
                        "pilot_case_type": case_type,
                        "severity_sigma": severity_sigma,
                        "duration_valid_times": duration,
                        "desired_event_stage": desired_stage,
                        "actual_event_stage": actual_stage,
                        "desired_stage_match": (
                            actual_stage == desired_stage
                        ),
                        "window_tier": tier_name,
                        "window_tier_index": tier_index,
                        "window_max_abs_z_limit": (
                            max_abs_z
                        ),
                        "window_min_valid_ratio": (
                            min_valid_ratio
                        ),
                        "window_actual_max_abs_z": float(
                            np.max(
                                z_score[event_indices]
                            )
                        ),
                        "event_start_index": start,
                        "event_end_index": (
                            start + duration - 1
                        ),
                        "event_start_time_column": str(
                            time_columns[start]
                        ),
                        "event_end_time_column": str(
                            time_columns[
                                start + duration - 1
                            ]
                        ),
                        **evaluated,
                        "meets_primary_case_clip": (
                            evaluated[
                                "case_clip_ratio"
                            ]
                            <= PRIMARY_MAX_CASE_CLIP_RATIO
                        ),
                        "meets_primary_time_clip": (
                            evaluated[
                                "max_time_clip_ratio"
                            ]
                            <= PRIMARY_MAX_TIME_CLIP_RATIO
                        ),
                        "meets_primary_both": (
                            evaluated[
                                "case_clip_ratio"
                            ]
                            <= PRIMARY_MAX_CASE_CLIP_RATIO
                            and evaluated[
                                "max_time_clip_ratio"
                            ]
                            <= PRIMARY_MAX_TIME_CLIP_RATIO
                        ),
                    }
                )
                parcel_candidate_count += 1

        print(
            f"[{position:02d}/84] "
            f"{row.year}_{row.region} "
            f"{case_type:16s} "
            f"candidates={parcel_candidate_count}"
        )

    candidates = pd.DataFrame(candidate_rows)

    if candidates.empty:
        raise RuntimeError(
            "No candidate windows were found."
        )

    case_rows: list[dict[str, Any]] = []

    for case_uid, group in candidates.groupby(
        "case_uid",
        sort=True,
    ):
        first = group.iloc[0]
        desired_group = group[
            group["desired_stage_match"]
        ]
        any_primary = group[
            group["meets_primary_both"]
        ]
        desired_primary = desired_group[
            desired_group["meets_primary_both"]
        ]

        best_any = best_candidate(group)
        best_desired = best_candidate(
            desired_group
        )
        best_primary_any = best_candidate(
            any_primary
        )
        best_primary_desired = best_candidate(
            desired_primary
        )

        if best_primary_desired is not None:
            recommended = best_primary_desired
            recommendation = (
                "keep_parcel_desired_stage"
            )
        elif best_primary_any is not None:
            recommended = best_primary_any
            recommendation = (
                "keep_parcel_stage_fallback"
            )
        else:
            recommended = best_any
            recommendation = "replace_parcel"

        record: dict[str, Any] = {
            "year": str(first["year"]),
            "region": str(first["region"]),
            "experiment_id": str(
                first["experiment_id"]
            ),
            "file": str(first["file"]),
            "parcel_id": int(first["parcel_id"]),
            "crop_label": int(
                first["crop_label"]
            ),
            "parcel_uid": str(first["parcel_uid"]),
            "case_uid": str(case_uid),
            "pilot_case_type": str(
                first["pilot_case_type"]
            ),
            "desired_event_stage": str(
                first["desired_event_stage"]
            ),
            "candidate_window_count": int(
                len(group)
            ),
            "desired_stage_candidate_count": int(
                len(desired_group)
            ),
            "primary_candidate_count_any_stage": int(
                len(any_primary)
            ),
            "primary_candidate_count_desired_stage": int(
                len(desired_primary)
            ),
            "recommendation": recommendation,
            "replacement_required": (
                recommendation == "replace_parcel"
            ),
        }

        for threshold in REPORT_THRESHOLDS:
            label = str(threshold).replace(
                ".",
                "p",
            )
            record[
                f"candidate_count_case_clip_le_{label}"
            ] = int(
                (
                    group["case_clip_ratio"]
                    <= threshold
                ).sum()
            )

        for prefix, selected in (
            ("best_any", best_any),
            ("best_desired", best_desired),
            (
                "best_primary_any",
                best_primary_any,
            ),
            (
                "best_primary_desired",
                best_primary_desired,
            ),
            ("recommended", recommended),
        ):
            record[
                f"{prefix}_case_clip_ratio"
            ] = value_or_default(
                selected,
                "case_clip_ratio",
                np.nan,
            )
            record[
                f"{prefix}_max_time_clip_ratio"
            ] = value_or_default(
                selected,
                "max_time_clip_ratio",
                np.nan,
            )
            record[
                f"{prefix}_window_tier"
            ] = value_or_default(
                selected,
                "window_tier",
                "",
            )
            record[
                f"{prefix}_event_start_index"
            ] = value_or_default(
                selected,
                "event_start_index",
                -1,
            )
            record[
                f"{prefix}_event_end_index"
            ] = value_or_default(
                selected,
                "event_end_index",
                -1,
            )
            record[
                f"{prefix}_actual_event_stage"
            ] = value_or_default(
                selected,
                "actual_event_stage",
                "",
            )
            record[
                f"{prefix}_desired_stage_match"
            ] = value_or_default(
                selected,
                "desired_stage_match",
                False,
            )

        case_rows.append(record)

    by_case = pd.DataFrame(case_rows)

    if len(by_case) != 84:
        raise AssertionError(
            f"Expected 84 case rows, found "
            f"{len(by_case)}"
        )

    summary_rows: list[dict[str, Any]] = []

    for case_type, group in by_case.groupby(
        "pilot_case_type",
        sort=True,
    ):
        summary_rows.append(
            {
                "pilot_case_type": case_type,
                "case_count": int(len(group)),
                "keep_desired_stage": int(
                    group["recommendation"]
                    .eq(
                        "keep_parcel_desired_stage"
                    )
                    .sum()
                ),
                "keep_stage_fallback": int(
                    group["recommendation"]
                    .eq(
                        "keep_parcel_stage_fallback"
                    )
                    .sum()
                ),
                "replacement_required": int(
                    group["replacement_required"]
                    .sum()
                ),
                "median_best_any_case_clip_ratio": float(
                    group[
                        "best_any_case_clip_ratio"
                    ].median()
                ),
                "max_best_any_case_clip_ratio": float(
                    group[
                        "best_any_case_clip_ratio"
                    ].max()
                ),
                "median_recommended_case_clip_ratio": float(
                    group[
                        "recommended_case_clip_ratio"
                    ].median()
                ),
                "max_recommended_case_clip_ratio": float(
                    group[
                        "recommended_case_clip_ratio"
                    ].max()
                ),
            }
        )

    summary = pd.DataFrame(summary_rows)

    OUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    save_dataframe_npy(by_case, CASE_NPY)
    by_case.to_csv(
        CASE_CSV,
        index=False,
        encoding="utf-8-sig",
    )

    save_dataframe_npy(candidates, CANDIDATE_NPY)
    candidates.to_csv(
        CANDIDATE_CSV,
        index=False,
        encoding="utf-8-sig",
    )

    save_dataframe_npy(summary, SUMMARY_NPY)
    summary.to_csv(
        SUMMARY_CSV,
        index=False,
        encoding="utf-8-sig",
    )

    payload = {
        "status": "passed",
        "created_at": datetime.now().isoformat(
            timespec="seconds"
        ),
        "project_root": str(PROJECT_ROOT),
        "pilot_directory": str(PILOT_DIR),
        "ndvi_min": float(NDVI_MIN),
        "injection_case_count": int(
            len(by_case)
        ),
        "candidate_window_count": int(
            len(candidates)
        ),
        "primary_criterion": {
            "max_case_clip_ratio": (
                PRIMARY_MAX_CASE_CLIP_RATIO
            ),
            "max_time_clip_ratio": (
                PRIMARY_MAX_TIME_CLIP_RATIO
            ),
        },
        "recommendation_counts": {
            str(key): int(value)
            for key, value in (
                by_case["recommendation"]
                .value_counts()
                .to_dict()
                .items()
            )
        },
        "replacement_required": int(
            by_case[
                "replacement_required"
            ].sum()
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
    print("CLIPPING FEASIBILITY SCAN PASSED")
    print("=" * 120)
    print(f"Injection cases       : {len(by_case)}")
    print(f"Candidate windows     : {len(candidates):,}")
    print(
        "Recommendations      : "
        + str(
            by_case["recommendation"]
            .value_counts()
            .to_dict()
        )
    )
    print(
        f"Replacement required  : "
        f"{int(by_case['replacement_required'].sum())}/84"
    )
    print(f"By-case NPY           : {CASE_NPY}")
    print(f"Candidate NPY         : {CANDIDATE_NPY}")
    print(f"Summary NPY           : {SUMMARY_NPY}")
    print(f"Audit JSON            : {AUDIT_JSON}")


if __name__ == "__main__":
    main()
