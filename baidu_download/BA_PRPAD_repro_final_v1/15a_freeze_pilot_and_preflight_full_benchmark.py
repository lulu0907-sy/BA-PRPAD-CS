# -*- coding: utf-8 -*-
"""Freeze the audited clip-safe-v2 pilot and preflight the full benchmark workspace.

This is the first step of the next experimental stage after the five-method
pilot comparison. It does not generate paper figures and does not modify any
existing prediction.

The script performs two tasks:

1. Freeze the completed pilot-v2 experiment
   - verify the 14e five-method comparison audit;
   - verify exact row counts and common-method coverage;
   - hash the critical pilot, four-baseline, BA-PRPAD and five-method files;
   - hash the experiment scripts that exist in the project root;
   - write a reproducibility manifest.

2. Inspect the workspace for the full semi-synthetic benchmark
   - inventory semisynthetic source files and benchmark files;
   - probe likely manifest/candidate/index/summary tables;
   - report row counts, columns and available year-region/case/crop fields;
   - do not select or inject any new case yet.

Outputs
-------
output_npy_v1/15_full_benchmark_preflight_v1/
    pilot_clip_safe_v2_freeze_manifest.npy/.csv
    pilot_clip_safe_v2_freeze_manifest.json
    full_benchmark_workspace_inventory.npy/.csv
    full_benchmark_candidate_table_summary.npy/.csv
    full_benchmark_preflight_audit.json
    NEXT_STAGE_README.txt

Run from project root:
    python .\15a_freeze_pilot_and_preflight_full_benchmark.py
"""

from __future__ import annotations

import hashlib
import json
import os
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from npy_table_io import read_table, save_dataframe_npy


FORCE = False

METHODS = (
    "MeanSTD",
    "MedianMAD",
    "ParcelMeanSTD",
    "IForestTime",
    "BA-PRPAD",
)

EXPECTED_COUNTS = {
    "five_method_time_rows": 22845,
    "time_rows_per_method": 4569,
    "five_method_case_rows": 600,
    "cases_per_method": 120,
    "metric_rows": 115,
    "metrics_per_method": 23,
    "unit_rows": 30,
    "transition_rows": 10,
    "pairwise_rows": 30,
}

TABLE_KEYWORDS = (
    "manifest",
    "candidate",
    "index",
    "summary",
    "audit",
    "feasibility",
    "benchmark",
    "pilot",
    "replacement",
    "clip",
)

MAX_TABLE_PROBE_BYTES = 350 * 1024 * 1024
MAX_HASH_BYTES = 500 * 1024 * 1024


def resolve_project_root() -> Path:
    here = Path(__file__).resolve()
    for candidate in (here.parent, here.parents[1]):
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

PILOT_DIR = OUTPUT_ROOT / "12_semisynthetic_pilot_clip_safe_v2"
BENCHMARK_WORKSPACE = OUTPUT_ROOT / "12_semisynthetic_benchmark_v1"
SEMISYNTHETIC_SOURCE_DIR = PROJECT_ROOT / "semisynthetic"

BASELINE_DIR = (
    OUTPUT_ROOT
    / "13_semisynthetic_results_v1"
    / "pilot_clip_safe_v2_four_baselines"
)
BA_DIR = (
    OUTPUT_ROOT
    / "13_semisynthetic_results_v1"
    / "pilot_clip_safe_v2_ba_prpad_k2p0_tau0p4_bw1p5"
)
COMPARE_DIR = (
    OUTPUT_ROOT
    / "13_semisynthetic_results_v1"
    / "pilot_clip_safe_v2_five_method_comparison"
)

COMPARE_AUDIT_PATH = COMPARE_DIR / "five_method_comparison_audit.json"
BASELINE_AUDIT_PATH = (
    BASELINE_DIR / "four_baseline_independent_audit.json"
)
BA_AUDIT_PATH = (
    BA_DIR / "ba_prpad_clip_safe_v2_interpretation_audit.json"
)
PILOT_AUDIT_PATH = PILOT_DIR / "clip_safe_v2_independent_audit.json"

TIME_PATH = COMPARE_DIR / "five_method_time_predictions.npy"
CASE_PATH = COMPARE_DIR / "five_method_case_diagnostics.npy"
METRICS_PATH = COMPARE_DIR / "five_method_interpretable_metrics.npy"
UNIT_PATH = COMPARE_DIR / "five_method_unit_summary.npy"
TRANSITION_PATH = COMPARE_DIR / "five_method_transition_summary.npy"
PAIRWISE_PATH = COMPARE_DIR / "five_method_pairwise_event_tests.npy"

OUTPUT_DIR = OUTPUT_ROOT / "15_full_benchmark_preflight_v1"

FREEZE_NPY = OUTPUT_DIR / "pilot_clip_safe_v2_freeze_manifest.npy"
FREEZE_CSV = OUTPUT_DIR / "pilot_clip_safe_v2_freeze_manifest.csv"
FREEZE_JSON = OUTPUT_DIR / "pilot_clip_safe_v2_freeze_manifest.json"

INVENTORY_NPY = OUTPUT_DIR / "full_benchmark_workspace_inventory.npy"
INVENTORY_CSV = OUTPUT_DIR / "full_benchmark_workspace_inventory.csv"

TABLE_SUMMARY_NPY = (
    OUTPUT_DIR / "full_benchmark_candidate_table_summary.npy"
)
TABLE_SUMMARY_CSV = (
    OUTPUT_DIR / "full_benchmark_candidate_table_summary.csv"
)

AUDIT_JSON = OUTPUT_DIR / "full_benchmark_preflight_audit.json"
README_PATH = OUTPUT_DIR / "NEXT_STAGE_README.txt"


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


def safe_sha256(path: Path) -> str:
    try:
        if path.stat().st_size > MAX_HASH_BYTES:
            return "SKIPPED_LARGE_FILE"
        return sha256_file(path)
    except Exception as exc:
        return f"ERROR:{type(exc).__name__}:{exc}"


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(
        path.read_text(encoding="utf-8")
    )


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


def normalize_year(value: Any) -> str:
    text = str(value)
    if text.endswith(".0"):
        text = text[:-2]
    return text


def normalize_region(value: Any) -> str:
    return str(value).strip()


def verify_completed_comparison() -> dict[str, Any]:
    for path in (
        COMPARE_AUDIT_PATH,
        BASELINE_AUDIT_PATH,
        BA_AUDIT_PATH,
        PILOT_AUDIT_PATH,
        TIME_PATH,
        CASE_PATH,
        METRICS_PATH,
        UNIT_PATH,
        TRANSITION_PATH,
        PAIRWISE_PATH,
    ):
        require_path(path)

    compare_audit = load_json(COMPARE_AUDIT_PATH)
    baseline_audit = load_json(BASELINE_AUDIT_PATH)
    ba_audit = load_json(BA_AUDIT_PATH)
    pilot_audit = load_json(PILOT_AUDIT_PATH)

    for name, audit in (
        ("five_method_comparison", compare_audit),
        ("four_baseline_independent", baseline_audit),
        ("ba_prpad_interpretation", ba_audit),
        ("pilot_independent", pilot_audit),
    ):
        if audit.get("status") != "passed":
            raise AssertionError(
                f"Required audit did not pass: {name}"
            )

    times = read_table(TIME_PATH)
    cases = read_table(CASE_PATH)
    metrics = read_table(METRICS_PATH)
    units = read_table(UNIT_PATH)
    transitions = read_table(TRANSITION_PATH)
    pairwise = read_table(PAIRWISE_PATH)

    if len(times) != EXPECTED_COUNTS["five_method_time_rows"]:
        raise AssertionError(
            f"Five-method time rows={len(times)}, expected="
            f"{EXPECTED_COUNTS['five_method_time_rows']}"
        )
    if len(cases) != EXPECTED_COUNTS["five_method_case_rows"]:
        raise AssertionError(
            f"Five-method case rows={len(cases)}, expected="
            f"{EXPECTED_COUNTS['five_method_case_rows']}"
        )
    if len(metrics) != EXPECTED_COUNTS["metric_rows"]:
        raise AssertionError(
            f"Metric rows={len(metrics)}, expected="
            f"{EXPECTED_COUNTS['metric_rows']}"
        )
    if len(units) != EXPECTED_COUNTS["unit_rows"]:
        raise AssertionError(
            f"Unit rows={len(units)}, expected="
            f"{EXPECTED_COUNTS['unit_rows']}"
        )
    if len(transitions) != EXPECTED_COUNTS["transition_rows"]:
        raise AssertionError(
            f"Transition rows={len(transitions)}, expected="
            f"{EXPECTED_COUNTS['transition_rows']}"
        )
    if len(pairwise) != EXPECTED_COUNTS["pairwise_rows"]:
        raise AssertionError(
            f"Pairwise rows={len(pairwise)}, expected="
            f"{EXPECTED_COUNTS['pairwise_rows']}"
        )

    for frame, expected_per_method, label in (
        (
            times,
            EXPECTED_COUNTS["time_rows_per_method"],
            "time",
        ),
        (
            cases,
            EXPECTED_COUNTS["cases_per_method"],
            "case",
        ),
        (
            metrics,
            EXPECTED_COUNTS["metrics_per_method"],
            "metric",
        ),
    ):
        counts = (
            frame["method"]
            .astype(str)
            .value_counts()
            .reindex(METHODS)
        )
        if counts.isna().any():
            raise AssertionError(
                f"{label}: missing method rows:\n{counts}"
            )
        if not counts.eq(expected_per_method).all():
            raise AssertionError(
                f"{label}: method counts differ:\n{counts}"
            )

    if times[
        ["method", "case_uid", "t_index_zero_based"]
    ].duplicated().any():
        raise AssertionError(
            "Duplicate method/case/time rows in five-method output."
        )
    if cases[
        ["method", "case_uid"]
    ].duplicated().any():
        raise AssertionError(
            "Duplicate method/case rows in five-method output."
        )
    if metrics[
        ["method", "metric_name"]
    ].duplicated().any():
        raise AssertionError(
            "Duplicate method/metric rows in five-method output."
        )

    return {
        "compare_audit": compare_audit,
        "baseline_audit": baseline_audit,
        "ba_audit": ba_audit,
        "pilot_audit": pilot_audit,
        "time_rows": len(times),
        "case_rows": len(cases),
        "metric_rows": len(metrics),
        "unit_rows": len(units),
        "transition_rows": len(transitions),
        "pairwise_rows": len(pairwise),
    }


def collect_critical_files() -> list[tuple[str, Path]]:
    files: list[tuple[str, Path]] = []

    top_level_specs = (
        (
            "pilot_v2",
            PILOT_DIR,
            (
                "*.npy",
                "*.json",
                "*.csv",
            ),
        ),
        (
            "four_baseline",
            BASELINE_DIR,
            (
                "four_baseline*.npy",
                "four_baseline*.json",
                "four_baseline*.csv",
            ),
        ),
        (
            "ba_prpad",
            BA_DIR,
            (
                "ba_prpad*.npy",
                "ba_prpad*.json",
                "ba_prpad*.csv",
            ),
        ),
        (
            "five_method",
            COMPARE_DIR,
            (
                "five_method*.npy",
                "five_method*.json",
                "five_method*.csv",
            ),
        ),
    )

    seen: set[Path] = set()

    for category, directory, patterns in top_level_specs:
        if not directory.exists():
            continue
        for pattern in patterns:
            for path in sorted(directory.glob(pattern)):
                if path.is_file() and path not in seen:
                    files.append((category, path))
                    seen.add(path)

    script_patterns = (
        "12*.py",
        "13*.py",
        "14*.py",
        "15*.py",
    )
    for pattern in script_patterns:
        for path in sorted(PROJECT_ROOT.glob(pattern)):
            if path.is_file() and path not in seen:
                files.append(("experiment_script", path))
                seen.add(path)

    fixed_sources = (
        "config.py",
        "npy_table_io.py",
        "stage6_anomaly_detection.py",
        "run_prpad_threshold_sensitivity_fast.py",
        "stage6_additional_baselines.py",
        "pycharm_run.py",
    )
    for name in fixed_sources:
        path = PROJECT_ROOT / name
        if path.exists() and path.is_file() and path not in seen:
            files.append(("formal_source", path))
            seen.add(path)

    return files


def build_freeze_manifest(
    critical_files: list[tuple[str, Path]],
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []

    for category, path in critical_files:
        stat = path.stat()
        rows.append(
            {
                "category": category,
                "path": str(path.resolve()),
                "relative_to_project": str(
                    path.resolve().relative_to(
                        PROJECT_ROOT.resolve()
                    )
                ),
                "filename": path.name,
                "extension": path.suffix.lower(),
                "size_bytes": int(stat.st_size),
                "modified_time": datetime.fromtimestamp(
                    stat.st_mtime
                ).isoformat(timespec="seconds"),
                "sha256": safe_sha256(path),
            }
        )

    manifest = pd.DataFrame(rows)

    if manifest.empty:
        raise AssertionError(
            "Freeze manifest contains no files."
        )

    if manifest["path"].duplicated().any():
        raise AssertionError(
            "Duplicate paths in freeze manifest."
        )

    return manifest.sort_values(
        ["category", "relative_to_project"]
    ).reset_index(drop=True)


def inventory_directory(
    root: Path,
    workspace_name: str,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []

    if not root.exists():
        rows.append(
            {
                "workspace": workspace_name,
                "workspace_root": str(root.resolve()),
                "exists": False,
                "relative_path": "",
                "filename": "",
                "extension": "",
                "size_bytes": 0,
                "modified_time": "",
                "sha256": "",
                "likely_table": False,
            }
        )
        return rows

    for path in sorted(root.rglob("*")):
        if not path.is_file():
            continue

        stat = path.stat()
        name_lower = path.name.lower()
        likely_table = (
            path.suffix.lower() in {".npy", ".csv", ".json"}
            and any(
                keyword in name_lower
                for keyword in TABLE_KEYWORDS
            )
        )

        rows.append(
            {
                "workspace": workspace_name,
                "workspace_root": str(root.resolve()),
                "exists": True,
                "relative_path": str(
                    path.relative_to(root)
                ),
                "filename": path.name,
                "extension": path.suffix.lower(),
                "size_bytes": int(stat.st_size),
                "modified_time": datetime.fromtimestamp(
                    stat.st_mtime
                ).isoformat(timespec="seconds"),
                "sha256": (
                    safe_sha256(path)
                    if likely_table
                    else ""
                ),
                "likely_table": bool(likely_table),
            }
        )

    if not rows:
        rows.append(
            {
                "workspace": workspace_name,
                "workspace_root": str(root.resolve()),
                "exists": True,
                "relative_path": "",
                "filename": "",
                "extension": "",
                "size_bytes": 0,
                "modified_time": "",
                "sha256": "",
                "likely_table": False,
            }
        )

    return rows


def infer_distribution(
    frame: pd.DataFrame,
    columns: tuple[str, ...],
) -> dict[str, Any]:
    output: dict[str, Any] = {}

    for column in columns:
        if column not in frame.columns:
            continue

        values = frame[column]
        output[f"{column}_non_null"] = int(
            values.notna().sum()
        )
        output[f"{column}_unique"] = int(
            values.nunique(dropna=True)
        )

        counts = (
            values.astype(str)
            .value_counts(dropna=False)
            .head(20)
            .to_dict()
        )
        output[f"{column}_top_counts"] = json.dumps(
            counts,
            ensure_ascii=False,
            sort_keys=True,
        )

    return output


def probe_table(path: Path) -> dict[str, Any]:
    row: dict[str, Any] = {
        "path": str(path.resolve()),
        "filename": path.name,
        "extension": path.suffix.lower(),
        "size_bytes": int(path.stat().st_size),
        "probe_status": "not_probed",
        "row_count": np.nan,
        "column_count": np.nan,
        "columns": "",
        "year_region_units": "",
        "error": "",
    }

    if path.stat().st_size > MAX_TABLE_PROBE_BYTES:
        row["probe_status"] = "skipped_large_file"
        return row

    try:
        if path.suffix.lower() == ".npy":
            frame = read_table(path)
        elif path.suffix.lower() == ".csv":
            frame = pd.read_csv(
                path,
                low_memory=False,
            )
        else:
            row["probe_status"] = "unsupported_extension"
            return row

        if not isinstance(frame, pd.DataFrame):
            row["probe_status"] = "not_dataframe"
            return row

        row["probe_status"] = "success"
        row["row_count"] = int(len(frame))
        row["column_count"] = int(len(frame.columns))
        row["columns"] = json.dumps(
            [str(column) for column in frame.columns],
            ensure_ascii=False,
        )

        if "year" in frame.columns and "region" in frame.columns:
            units = sorted(
                {
                    f"{normalize_year(year)}_"
                    f"{normalize_region(region)}"
                    for year, region in zip(
                        frame["year"],
                        frame["region"],
                    )
                    if pd.notna(year) and pd.notna(region)
                }
            )
            row["year_region_units"] = json.dumps(
                units,
                ensure_ascii=False,
            )

        row.update(
            infer_distribution(
                frame,
                (
                    "year",
                    "region",
                    "experiment_id",
                    "pilot_case_type",
                    "case_type",
                    "event_type",
                    "crop_label",
                    "crop_id",
                    "boundary_quartile",
                    "size_quartile",
                    "status",
                    "selected",
                ),
            )
        )

    except Exception as exc:
        row["probe_status"] = "error"
        row["error"] = (
            f"{type(exc).__name__}: {exc}"
        )

    return row


def build_candidate_table_summary(
    inventory: pd.DataFrame,
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []

    candidates = inventory[
        inventory["likely_table"].astype(bool)
        & inventory["exists"].astype(bool)
    ].copy()

    for _, item in candidates.iterrows():
        path = (
            Path(str(item["workspace_root"]))
            / str(item["relative_path"])
        )
        if path.suffix.lower() not in {".npy", ".csv"}:
            continue

        row = probe_table(path)
        row["workspace"] = str(item["workspace"])
        row["relative_path"] = str(
            item["relative_path"]
        )
        rows.append(row)

    if not rows:
        return pd.DataFrame(
            columns=[
                "workspace",
                "relative_path",
                "path",
                "filename",
                "extension",
                "size_bytes",
                "probe_status",
                "row_count",
                "column_count",
                "columns",
                "year_region_units",
                "error",
            ]
        )

    return pd.DataFrame(rows).sort_values(
        [
            "probe_status",
            "workspace",
            "relative_path",
        ]
    ).reset_index(drop=True)


def main() -> None:
    print("=" * 120)
    print("STAGE 15A — FREEZE PILOT V2 AND PREFLIGHT FULL SEMI-SYNTHETIC BENCHMARK")
    print("=" * 120)
    print(f"Project root        : {PROJECT_ROOT}")
    print(f"Pilot v2 dir        : {PILOT_DIR}")
    print(f"Benchmark workspace : {BENCHMARK_WORKSPACE}")
    print(f"Semisynthetic source: {SEMISYNTHETIC_SOURCE_DIR}")
    print(f"Output dir          : {OUTPUT_DIR}")
    print(f"Force               : {FORCE}")
    print("=" * 120)

    output_paths = (
        FREEZE_NPY,
        FREEZE_CSV,
        FREEZE_JSON,
        INVENTORY_NPY,
        INVENTORY_CSV,
        TABLE_SUMMARY_NPY,
        TABLE_SUMMARY_CSV,
        AUDIT_JSON,
        README_PATH,
    )
    existing = [
        path
        for path in output_paths
        if path.exists()
    ]
    if existing and not FORCE:
        raise FileExistsError(
            "15a outputs already exist. Move the 15_full_benchmark_preflight_v1 "
            "directory aside before rerunning:\n"
            + "\n".join(str(path) for path in existing)
        )
    if FORCE:
        for path in existing:
            path.unlink()

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    verified = verify_completed_comparison()

    critical_files = collect_critical_files()
    freeze_manifest = build_freeze_manifest(
        critical_files
    )

    inventory_rows: list[dict[str, Any]] = []
    inventory_rows.extend(
        inventory_directory(
            BENCHMARK_WORKSPACE,
            "benchmark_workspace",
        )
    )
    inventory_rows.extend(
        inventory_directory(
            SEMISYNTHETIC_SOURCE_DIR,
            "semisynthetic_source",
        )
    )
    inventory_rows.extend(
        inventory_directory(
            PILOT_DIR,
            "pilot_clip_safe_v2",
        )
    )

    inventory = pd.DataFrame(
        inventory_rows
    ).sort_values(
        ["workspace", "relative_path"]
    ).reset_index(drop=True)

    candidate_tables = (
        build_candidate_table_summary(
            inventory
        )
    )

    save_table(
        freeze_manifest,
        FREEZE_NPY,
        FREEZE_CSV,
    )
    save_table(
        inventory,
        INVENTORY_NPY,
        INVENTORY_CSV,
    )
    save_table(
        candidate_tables,
        TABLE_SUMMARY_NPY,
        TABLE_SUMMARY_CSV,
    )

    category_summary = (
        freeze_manifest.groupby(
            "category",
            as_index=False,
        )
        .agg(
            file_count=("path", "size"),
            total_size_bytes=(
                "size_bytes",
                "sum",
            ),
            hashed_files=(
                "sha256",
                lambda values: int(
                    values.astype(str)
                    .str.fullmatch(
                        r"[0-9a-f]{64}"
                    )
                    .sum()
                ),
            ),
        )
    )

    freeze_payload = {
        "status": "frozen",
        "created_at": datetime.now().isoformat(
            timespec="seconds"
        ),
        "project_root": str(PROJECT_ROOT),
        "pilot_directory": str(PILOT_DIR),
        "four_baseline_directory": str(BASELINE_DIR),
        "ba_prpad_directory": str(BA_DIR),
        "five_method_comparison_directory": str(COMPARE_DIR),
        "manifest_file_count": int(
            len(freeze_manifest)
        ),
        "manifest_sha256": sha256_file(
            FREEZE_NPY
        ),
        "category_summary": (
            category_summary.to_dict(
                orient="records"
            )
        ),
        "verified_counts": {
            key: value
            for key, value in verified.items()
            if isinstance(value, int)
        },
        "freeze_scope": (
            "Critical top-level result tables, audit files, experiment scripts "
            "and formal source files are hashed. Existing large prediction "
            "mask directories remain covered by their passed independent audits."
        ),
    }

    FREEZE_JSON.write_text(
        json.dumps(
            freeze_payload,
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    successful_tables = candidate_tables[
        candidate_tables["probe_status"].eq(
            "success"
        )
    ].copy()

    audit_payload = {
        "status": "passed",
        "created_at": datetime.now().isoformat(
            timespec="seconds"
        ),
        "project_root": str(PROJECT_ROOT),
        "stage": "15a_full_benchmark_preflight",
        "pilot_v2_frozen": True,
        "five_method_comparison_verified": True,
        "five_method_time_rows": verified["time_rows"],
        "five_method_case_rows": verified["case_rows"],
        "five_method_metric_rows": verified["metric_rows"],
        "freeze_manifest_rows": int(
            len(freeze_manifest)
        ),
        "workspace_inventory_rows": int(
            len(inventory)
        ),
        "likely_table_files": int(
            inventory["likely_table"]
            .astype(bool)
            .sum()
        ),
        "candidate_table_probe_rows": int(
            len(candidate_tables)
        ),
        "candidate_tables_successfully_read": int(
            len(successful_tables)
        ),
        "benchmark_workspace_exists": bool(
            BENCHMARK_WORKSPACE.exists()
        ),
        "semisynthetic_source_exists": bool(
            SEMISYNTHETIC_SOURCE_DIR.exists()
        ),
        "no_new_cases_selected": True,
        "no_new_injection_generated": True,
        "next_required_step": (
            "Use the actual candidate-table schemas and counts from this "
            "preflight to define a balanced full-benchmark selection manifest."
        ),
        "output_hashes": {
            "freeze_manifest": sha256_file(
                FREEZE_NPY
            ),
            "workspace_inventory": sha256_file(
                INVENTORY_NPY
            ),
            "candidate_table_summary": sha256_file(
                TABLE_SUMMARY_NPY
            ),
            "freeze_json": sha256_file(
                FREEZE_JSON
            ),
        },
    }

    AUDIT_JSON.write_text(
        json.dumps(
            audit_payload,
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    readme = f"""STAGE 15A COMPLETED

The audited clip-safe-v2 five-method pilot has been frozen by a reproducibility
manifest. No paper tables or figures were generated.

Verified pilot results:
- five methods
- 120 cases per method
- 4,569 time rows per method
- 22,845 total method-time rows
- 600 total method-case rows
- 115 interpretable metric rows

Full-benchmark workspace:
- benchmark workspace exists: {BENCHMARK_WORKSPACE.exists()}
- semisynthetic source exists: {SEMISYNTHETIC_SOURCE_DIR.exists()}
- inventory rows: {len(inventory)}
- likely table files: {int(inventory['likely_table'].astype(bool).sum())}
- successfully probed tables: {len(successful_tables)}

NEXT STEP
Build 15b balanced full-benchmark selection from the actual candidate schemas
and counts recorded in:
{TABLE_SUMMARY_CSV}

Do not copy the 120-case pilot design to the full benchmark blindly. The full
selection size must be based on the minimum feasible count across year-region,
event type, crop support, boundary quartile, size quartile and clip-safe
injection constraints.
"""

    README_PATH.write_text(
        readme,
        encoding="utf-8",
    )

    print("\n" + "=" * 120)
    print("STAGE 15A FULL-BENCHMARK PREFLIGHT PASSED")
    print("=" * 120)
    print("Pilot v2 frozen             : True")
    print(
        f"Freeze manifest rows        : "
        f"{len(freeze_manifest)}"
    )
    print(
        f"Workspace inventory rows    : "
        f"{len(inventory)}"
    )
    print(
        f"Likely table files          : "
        f"{int(inventory['likely_table'].astype(bool).sum())}"
    )
    print(
        f"Candidate table probe rows  : "
        f"{len(candidate_tables)}"
    )
    print(
        f"Successfully read tables    : "
        f"{len(successful_tables)}"
    )
    print(
        f"Benchmark workspace exists  : "
        f"{BENCHMARK_WORKSPACE.exists()}"
    )
    print(
        f"Semisynthetic source exists : "
        f"{SEMISYNTHETIC_SOURCE_DIR.exists()}"
    )
    print(f"Freeze manifest CSV         : {FREEZE_CSV}")
    print(f"Candidate summary CSV       : {TABLE_SUMMARY_CSV}")
    print(f"Preflight audit JSON        : {AUDIT_JSON}")

    if not successful_tables.empty:
        display_columns = [
            column
            for column in (
                "workspace",
                "relative_path",
                "probe_status",
                "row_count",
                "column_count",
                "year_region_units",
            )
            if column in successful_tables.columns
        ]
        print("\nSUCCESSFULLY PROBED TABLES")
        print(
            successful_tables[
                display_columns
            ].to_string(index=False)
        )
    else:
        print(
            "\nNo candidate/index table was successfully read. "
            "The inventory CSV still records all discovered files."
        )


if __name__ == "__main__":
    main()
