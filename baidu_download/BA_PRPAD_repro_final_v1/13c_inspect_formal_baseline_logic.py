# -*- coding: utf-8 -*-
"""Inspect and freeze the formal four-baseline implementations.

This is a read-only source-code inspection step before adapting the methods to
the semi-synthetic NPY pilot benchmark. It does not run any detector and does
not modify formal experiment outputs.

Inspected modules
-----------------
- stage6_anomaly_detection.py
- run_prpad_threshold_sensitivity_fast.py
- stage6_additional_baselines.py
- config.py
- pycharm_run.py

Outputs
-------
output_npy_v1/13_semisynthetic_results_v1/
    baseline_logic_inspection/
        formal_baseline_logic_report.txt
        formal_baseline_logic_manifest.json

Run from the project root:
    python .\13c_inspect_formal_baseline_logic.py
"""

from __future__ import annotations

import ast
import hashlib
import json
from datetime import datetime
from pathlib import Path
from typing import Any


TARGET_FILES = (
    "stage6_anomaly_detection.py",
    "run_prpad_threshold_sensitivity_fast.py",
    "stage6_additional_baselines.py",
    "config.py",
    "pycharm_run.py",
)

TARGET_FUNCTIONS = {
    "stage6_anomaly_detection.py": (
        "run_anomaly_detection",
    ),
    "run_prpad_threshold_sensitivity_fast.py": (
        "robust_median_mad",
        "compute_pixel_prpad_multi_k",
        "compute_parcel_prpad_multi_k",
        "save_prpad_multi_k_outputs",
        "run_prpad_multi_k_fast",
    ),
    "stage6_additional_baselines.py": (
        "build_core_parcel_curves",
        "build_reference_stats",
        "long_predict_meanstd",
        "summarize_pixel_records",
        "_parcel_meanstd_references",
        "_leave_one_out_meanstd",
        "run_parcel_meanstd",
        "run_parcel_meanstd_baseline",
        "fit_iforest_models",
        "long_predict_iforest",
        "run_iforest_time",
        "run_iforest_time_baseline",
    ),
    "pycharm_run.py": (
        "run_sen4_task",
    ),
}

IMPORTANT_CONSTANTS = {
    "config.py": (
        "NDVI_MIN",
        "NDVI_MAX",
        "MIN_STD",
        "ROBUST_SCALE",
        "EPS",
        "MAIN_K",
    ),
    "stage6_additional_baselines.py": (
        "DEFAULT_K",
        "DEFAULT_TAU",
        "DEFAULT_CONTAMINATION",
        "DEFAULT_IFOREST_CONTAMINATION",
        "DEFAULT_RANDOM_STATE",
        "DEFAULT_MIN_REFERENCE_PARCELS",
        "MIN_REFERENCE_PARCELS",
        "ROBUST_EPS",
        "EPS",
    ),
    "pycharm_run.py": (
        "K",
        "TAU",
        "CENTER_WEIGHT",
        "BOUNDARY_WEIGHT",
        "IFOREST_CONTAMINATION",
        "RANDOM_STATE",
    ),
}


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
OUT_DIR = (
    PROJECT_ROOT
    / "output_npy_v1"
    / "13_semisynthetic_results_v1"
    / "baseline_logic_inspection"
)
REPORT_PATH = OUT_DIR / "formal_baseline_logic_report.txt"
JSON_PATH = OUT_DIR / "formal_baseline_logic_manifest.json"


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            block = handle.read(chunk_size)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


def source_segment(
    lines: list[str],
    node: ast.AST,
) -> str:
    start = int(getattr(node, "lineno", 1))
    end = int(getattr(node, "end_lineno", start))
    numbered = [
        f"{line_number:05d}: {lines[line_number - 1]}"
        for line_number in range(start, end + 1)
    ]
    return "\n".join(numbered)


def signature_text(node: ast.FunctionDef | ast.AsyncFunctionDef) -> str:
    arguments = []

    positional = list(node.args.posonlyargs) + list(node.args.args)
    default_offset = len(positional) - len(node.args.defaults)

    for index, argument in enumerate(positional):
        text = argument.arg
        if argument.annotation is not None:
            text += f": {ast.unparse(argument.annotation)}"
        if index >= default_offset:
            default = node.args.defaults[index - default_offset]
            text += f" = {ast.unparse(default)}"
        arguments.append(text)

    if node.args.vararg is not None:
        arguments.append(f"*{node.args.vararg.arg}")
    elif node.args.kwonlyargs:
        arguments.append("*")

    for argument, default in zip(
        node.args.kwonlyargs,
        node.args.kw_defaults,
    ):
        text = argument.arg
        if argument.annotation is not None:
            text += f": {ast.unparse(argument.annotation)}"
        if default is not None:
            text += f" = {ast.unparse(default)}"
        arguments.append(text)

    if node.args.kwarg is not None:
        arguments.append(f"**{node.args.kwarg.arg}")

    returns = (
        f" -> {ast.unparse(node.returns)}"
        if node.returns is not None
        else ""
    )
    return f"{node.name}({', '.join(arguments)}){returns}"


def assignment_map(tree: ast.Module) -> dict[str, str]:
    values: dict[str, str] = {}

    for node in tree.body:
        if isinstance(node, ast.Assign):
            try:
                value = ast.unparse(node.value)
            except Exception:
                value = "<unparse failed>"
            for target in node.targets:
                if isinstance(target, ast.Name):
                    values[target.id] = value

        elif isinstance(node, ast.AnnAssign):
            if isinstance(node.target, ast.Name):
                try:
                    value = (
                        ast.unparse(node.value)
                        if node.value is not None
                        else "<no value>"
                    )
                except Exception:
                    value = "<unparse failed>"
                values[node.target.id] = value

    return values


def import_lines(tree: ast.Module) -> list[str]:
    output: list[str] = []
    for node in tree.body:
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            output.append(ast.unparse(node))
    return output


def function_nodes(
    tree: ast.Module,
) -> dict[str, ast.FunctionDef | ast.AsyncFunctionDef]:
    output: dict[str, ast.FunctionDef | ast.AsyncFunctionDef] = {}
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            output[node.name] = node
    return output


def called_names(node: ast.AST) -> list[str]:
    names: set[str] = set()
    for child in ast.walk(node):
        if isinstance(child, ast.Call):
            if isinstance(child.func, ast.Name):
                names.add(child.func.id)
            elif isinstance(child.func, ast.Attribute):
                names.add(child.func.attr)
    return sorted(names)


def main() -> None:
    print("=" * 120)
    print("FORMAL BASELINE LOGIC INSPECTION — READ ONLY")
    print("=" * 120)
    print(f"Project root : {PROJECT_ROOT}")
    print(f"Output dir   : {OUT_DIR}")
    print("=" * 120)

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    report: list[str] = []
    manifest: dict[str, Any] = {
        "status": "passed",
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "project_root": str(PROJECT_ROOT),
        "files": {},
    }

    missing_files: list[str] = []

    for filename in TARGET_FILES:
        path = PROJECT_ROOT / filename

        print(f"{filename}: exists={path.exists()}")

        report.append("\n" + "#" * 120)
        report.append(f"FILE: {filename}")
        report.append("#" * 120)
        report.append(f"path={path}")
        report.append(f"exists={path.exists()}")

        if not path.exists():
            missing_files.append(filename)
            manifest["files"][filename] = {
                "path": str(path),
                "exists": False,
            }
            continue

        raw_text = path.read_text(encoding="utf-8-sig")
        lines = raw_text.splitlines()
        tree = ast.parse(raw_text, filename=str(path))

        digest = sha256_file(path)
        assignments = assignment_map(tree)
        functions = function_nodes(tree)
        imports = import_lines(tree)

        file_record: dict[str, Any] = {
            "path": str(path.resolve()),
            "exists": True,
            "size_bytes": int(path.stat().st_size),
            "sha256": digest,
            "line_count": len(lines),
            "imports": imports,
            "constants": {},
            "functions": {},
        }

        report.append(f"size_bytes={path.stat().st_size}")
        report.append(f"line_count={len(lines)}")
        report.append(f"sha256={digest}")

        report.append("\nIMPORTS")
        report.append("-" * 120)
        report.extend(imports or ["<none>"])

        report.append("\nIMPORTANT CONSTANTS")
        report.append("-" * 120)
        for constant in IMPORTANT_CONSTANTS.get(filename, ()):
            value = assignments.get(constant, "<not found>")
            report.append(f"{constant} = {value}")
            file_record["constants"][constant] = value

        report.append("\nALL TOP-LEVEL FUNCTION SIGNATURES")
        report.append("-" * 120)
        for name, node in functions.items():
            signature = signature_text(node)
            report.append(signature)
            file_record["functions"][name] = {
                "signature": signature,
                "line_start": int(node.lineno),
                "line_end": int(node.end_lineno or node.lineno),
                "called_names": called_names(node),
                "selected_for_full_source": False,
            }

        requested_functions = TARGET_FUNCTIONS.get(filename, ())
        present_requested = [
            name for name in requested_functions if name in functions
        ]

        report.append("\nSELECTED FORMAL LOGIC — FULL SOURCE")
        report.append("-" * 120)

        if not present_requested:
            report.append(
                "<none of the requested function names were found>"
            )

        for function_name in present_requested:
            node = functions[function_name]
            file_record["functions"][function_name][
                "selected_for_full_source"
            ] = True

            report.append("\n" + "=" * 120)
            report.append(
                f"FUNCTION: {signature_text(node)}"
            )
            report.append(
                "CALLED NAMES: "
                + ", ".join(called_names(node))
            )
            report.append("=" * 120)
            report.append(source_segment(lines, node))

        manifest["files"][filename] = file_record

    manifest["missing_files"] = missing_files
    manifest["missing_file_count"] = len(missing_files)

    if missing_files:
        manifest["status"] = "failed_missing_files"

    REPORT_PATH.write_text(
        "\n".join(report) + "\n",
        encoding="utf-8",
    )
    JSON_PATH.write_text(
        json.dumps(
            manifest,
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    print("\n" + "=" * 120)
    if missing_files:
        print("BASELINE LOGIC INSPECTION INCOMPLETE")
        print("Missing files:", missing_files)
    else:
        print("BASELINE LOGIC INSPECTION PASSED")
    print("=" * 120)
    print(f"Report : {REPORT_PATH}")
    print(f"JSON   : {JSON_PATH}")

    if missing_files:
        raise FileNotFoundError(
            "Missing formal source files: "
            + ", ".join(missing_files)
        )


if __name__ == "__main__":
    main()
