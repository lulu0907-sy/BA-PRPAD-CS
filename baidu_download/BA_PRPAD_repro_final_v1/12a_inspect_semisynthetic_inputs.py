# -*- coding: utf-8 -*-
"""Inspect exact inputs before implementing the semi-synthetic benchmark.

Read-only. Run from the project root:
    python .\semisynthetic\12a_inspect_semisynthetic_inputs.py
"""

from __future__ import annotations

import json
import traceback
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from npy_table_io import read_table


PROJECT_ROOT = Path(__file__).resolve().parent
OUTPUT_ROOT = PROJECT_ROOT / "output_npy_v1"
COMMON_MANIFEST = (
    OUTPUT_ROOT
    / "common_set_summary_2019-2020_TCG-TCF-TDG_6units"
    / "common_set_parcel_manifest.npy"
)

UNITS = (
    "2019_TCG",
    "2019_TCF",
    "2019_TDG",
    "2020_TCG",
    "2020_TCF",
    "2020_TDG",
)

REPORT_DIR = OUTPUT_ROOT / "12_semisynthetic_pilot_v1"
REPORT_TXT = REPORT_DIR / "12a_input_inspection_report.txt"
REPORT_JSON = REPORT_DIR / "12a_input_inspection_report.json"

REPORT_LINES: list[str] = []
REPORT: dict[str, Any] = {
    "project_root": str(PROJECT_ROOT),
    "output_root": str(OUTPUT_ROOT),
    "common_manifest": {},
    "units": {},
}


def log(text: str = "") -> None:
    print(text)
    REPORT_LINES.append(text)


def preview(value: Any, max_chars: int = 400) -> str:
    text = repr(value)
    return text if len(text) <= max_chars else text[:max_chars] + "...<truncated>"


def describe_dataframe(df: pd.DataFrame, label: str) -> dict[str, Any]:
    info = {
        "kind": "DataFrame",
        "shape": list(df.shape),
        "columns": [str(c) for c in df.columns],
        "dtypes": {str(c): str(t) for c, t in df.dtypes.items()},
    }
    log(f"[{label}] shape={df.shape}")
    log(f"[{label}] columns={list(df.columns)}")
    log(f"[{label}] dtypes={info['dtypes']}")
    log(f"[{label}] head:")
    log(df.head(3).to_string(index=False))
    return info


def describe_object(obj: Any, label: str) -> dict[str, Any]:
    info: dict[str, Any] = {"python_type": type(obj).__name__}

    if isinstance(obj, pd.DataFrame):
        info.update(describe_dataframe(obj, label))
        return info

    if isinstance(obj, dict):
        info["kind"] = "dict"
        info["keys"] = [str(k) for k in obj.keys()]
        info["values"] = {}
        log(f"[{label}] dict keys={list(obj.keys())}")
        for key, value in obj.items():
            entry: dict[str, Any] = {"python_type": type(value).__name__}
            if isinstance(value, np.ndarray):
                entry["shape"] = list(value.shape)
                entry["dtype"] = str(value.dtype)
                if value.size:
                    entry["preview"] = preview(value.reshape(-1)[0])
            else:
                entry["preview"] = preview(value)
            info["values"][str(key)] = entry
            log(
                f"[{label}] key={key!r}, type={entry['python_type']}, "
                f"shape={entry.get('shape')}, dtype={entry.get('dtype')}, "
                f"preview={entry.get('preview')}"
            )
        return info

    if isinstance(obj, np.ndarray):
        info["kind"] = "ndarray"
        info["shape"] = list(obj.shape)
        info["dtype"] = str(obj.dtype)
        info["structured_names"] = list(obj.dtype.names) if obj.dtype.names else None
        log(
            f"[{label}] ndarray shape={obj.shape}, dtype={obj.dtype}, "
            f"names={obj.dtype.names}"
        )
        if obj.size:
            if obj.dtype == object and obj.shape == ():
                item = obj.item()
                log(f"[{label}] scalar object item type={type(item).__name__}")
                info["item"] = describe_object(item, label + ".item")
            else:
                log(f"[{label}] first={preview(obj.reshape(-1)[0])}")
        return info

    info["kind"] = "other"
    info["preview"] = preview(obj)
    log(f"[{label}] type={type(obj).__name__}, preview={info['preview']}")
    return info


def inspect_file(path: Path, label: str) -> dict[str, Any]:
    log("-" * 120)
    log(label)
    log(f"path={path}")
    log(f"exists={path.exists()}")

    result: dict[str, Any] = {
        "label": label,
        "path": str(path),
        "exists": path.exists(),
    }

    if not path.exists():
        return result

    result["bytes"] = path.stat().st_size
    log(f"bytes={result['bytes']:,}")

    try:
        table = read_table(path)
        if isinstance(table, pd.DataFrame):
            result["reader"] = "npy_table_io.read_table"
            result["description"] = describe_dataframe(table, label)
            return result
    except Exception as exc:
        result["read_table_error"] = repr(exc)
        log(f"read_table failed: {exc!r}")

    try:
        loaded = np.load(path, allow_pickle=True)
        result["reader"] = "numpy.load"
        result["description"] = describe_object(loaded, label)
    except Exception as exc:
        result["numpy_load_error"] = repr(exc)
        log(f"numpy.load failed: {exc!r}")
        log(traceback.format_exc())

    return result


def find_column(df: pd.DataFrame, candidates: tuple[str, ...]) -> str | None:
    lower_map = {str(c).lower(): str(c) for c in df.columns}
    for candidate in candidates:
        if candidate.lower() in lower_map:
            return lower_map[candidate.lower()]
    return None


def file_stem(value: Any) -> str:
    return Path(Path(str(value)).name).stem


REPORT_DIR.mkdir(parents=True, exist_ok=True)

log("=" * 120)
log("SEMI-SYNTHETIC INPUT INSPECTION — READ ONLY")
log("=" * 120)
log(f"Project root : {PROJECT_ROOT}")
log(f"Output root  : {OUTPUT_ROOT}")
log(f"Common file  : {COMMON_MANIFEST}")

if not COMMON_MANIFEST.exists():
    raise FileNotFoundError(COMMON_MANIFEST)

manifest_df = read_table(COMMON_MANIFEST)
if not isinstance(manifest_df, pd.DataFrame):
    raise TypeError("Common manifest did not load as a DataFrame.")

REPORT["common_manifest"] = describe_dataframe(
    manifest_df,
    "common_set_parcel_manifest",
)

year_col = find_column(manifest_df, ("year",))
region_col = find_column(manifest_df, ("region",))
file_col = find_column(manifest_df, ("file", "filename", "source_file", "nc_file"))
parcel_col = find_column(manifest_df, ("parcel_id", "parcel", "id"))
uid_col = find_column(manifest_df, ("parcel_uid", "uid", "full_uid"))

log("-" * 120)
log(
    "Resolved manifest columns: "
    f"year={year_col}, region={region_col}, file={file_col}, "
    f"parcel_id={parcel_col}, parcel_uid={uid_col}"
)

if year_col is None or region_col is None or file_col is None:
    raise KeyError("Could not resolve year/region/file columns.")

for unit in UNITS:
    year, region = unit.split("_", 1)
    unit_dir = OUTPUT_ROOT / unit
    unit_info: dict[str, Any] = {
        "unit_dir": str(unit_dir),
        "top_directories": [],
        "representative_row": None,
        "inspected_files": [],
    }
    REPORT["units"][unit] = unit_info

    log("\n" + "#" * 120)
    log(f"UNIT {unit}")
    log("#" * 120)

    if not unit_dir.exists():
        log(f"[ERROR] missing unit directory: {unit_dir}")
        continue

    top_dirs = sorted(p.name for p in unit_dir.iterdir() if p.is_dir())
    unit_info["top_directories"] = top_dirs
    log(f"Top-level directories ({len(top_dirs)}):")
    for name in top_dirs:
        log(f"  {name}")

    subset = manifest_df[
        (manifest_df[year_col].astype(str) == year)
        & (manifest_df[region_col].astype(str) == region)
    ].copy()

    log(f"Common-manifest rows for {unit}: {len(subset):,}")
    if subset.empty:
        log(f"[ERROR] no common rows for {unit}")
        continue

    sort_cols = [file_col] + ([parcel_col] if parcel_col else [])
    representative = subset.sort_values(sort_cols).iloc[0]
    unit_info["representative_row"] = {
        str(c): preview(representative[c], 180) for c in manifest_df.columns
    }

    source_file = str(representative[file_col])
    source_stem = file_stem(source_file)

    log("Representative manifest row:")
    log(representative.to_string())
    log(f"source_file={source_file}")
    log(f"source_stem={source_stem}")

    stage3_dir = unit_dir / "03_pixel_timeseries"
    stage3_manifest = stage3_dir / "chunk_manifest.npy"
    stage3_chunk = stage3_dir / "chunks" / f"{source_stem}.npy"

    unit_info["inspected_files"].append(
        inspect_file(stage3_manifest, f"{unit} Stage-3 chunk manifest")
    )

    if not stage3_chunk.exists():
        candidates = sorted((stage3_dir / "chunks").glob(f"*{source_stem}*.npy"))
        if candidates:
            stage3_chunk = candidates[0]
            log(f"Using candidate Stage-3 chunk: {stage3_chunk.name}")

    unit_info["inspected_files"].append(
        inspect_file(stage3_chunk, f"{unit} representative Stage-3 chunk")
    )

    stage4_dir = unit_dir / "04_parcel_timeseries"
    for name in (
        "parcel_center_timeseries_median.npy",
        "parcel_boundary_timeseries_median.npy",
        "parcel_all_timeseries_median.npy",
    ):
        unit_info["inspected_files"].append(
            inspect_file(stage4_dir / name, f"{unit} Stage-4 {name}")
        )

    candidate_ref_dirs = sorted(
        [
            p for p in unit_dir.iterdir()
            if p.is_dir()
            and (
                p.name.startswith("05")
                or "reference" in p.name.lower()
                or "crop" in p.name.lower()
            )
        ],
        key=lambda p: p.name,
    )

    log("-" * 120)
    log(f"{unit} candidate reference directories:")
    if not candidate_ref_dirs:
        log("  <none found>")
    else:
        for ref_dir in candidate_ref_dirs:
            log(f"  {ref_dir.name}")
            npy_files = sorted(ref_dir.rglob("*.npy"))
            log(f"    npy files={len(npy_files)}")
            for file_path in npy_files[:20]:
                log(
                    f"    {file_path.relative_to(unit_dir)} "
                    f"bytes={file_path.stat().st_size:,}"
                )
            if npy_files:
                unit_info["inspected_files"].append(
                    inspect_file(
                        npy_files[0],
                        f"{unit} first candidate reference file",
                    )
                )

    ba_path = (
        unit_dir
        / "06_ba_prpad_k2p0_tau0p4_bw1p5"
        / "pixel_vs_parcel_anomaly_comparison.npy"
    )
    unit_info["inspected_files"].append(
        inspect_file(ba_path, f"{unit} formal BA-PRPAD comparison")
    )

REPORT_TXT.write_text("\n".join(REPORT_LINES) + "\n", encoding="utf-8")
REPORT_JSON.write_text(
    json.dumps(REPORT, ensure_ascii=False, indent=2),
    encoding="utf-8",
)

log("\n" + "=" * 120)
log("INSPECTION COMPLETED")
log("=" * 120)
log(f"Text report: {REPORT_TXT}")
log(f"JSON report: {REPORT_JSON}")
