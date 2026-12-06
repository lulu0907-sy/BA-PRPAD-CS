# -*- coding: utf-8 -*-
"""Verify that the production-range 12e/12f source files are installed."""
from __future__ import annotations

import ast
import hashlib
from pathlib import Path

EXPECTED = {
    "12e_generate_pilot_cases.py": "df55896e118ba86b687de5fa1d6c724a422a80d452194f1b7876679cb4cf9bad",
    "12f_audit_pilot_benchmark.py": "3f9677ede0f9080879fd6cc2e5655b1be0f3a6ace0bafe2916f6cf1828b6d65e",
}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def inspect_source(path: Path) -> None:
    text = path.read_text(encoding="utf-8-sig")
    tree = ast.parse(text, filename=str(path))

    imported = set()
    assigned = set()
    for node in tree.body:
        if isinstance(node, ast.ImportFrom) and node.module == "config":
            imported.update(alias.name for alias in node.names)
        elif isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name):
                    assigned.add(target.id)
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            assigned.add(node.target.id)

    assert {"NDVI_MIN", "NDVI_MAX"}.issubset(imported), (
        f"{path.name}: does not import NDVI_MIN/NDVI_MAX from config.py"
    )
    assert not ({"NDVI_MIN", "NDVI_MAX"} & assigned), (
        f"{path.name}: locally reassigns NDVI_MIN/NDVI_MAX"
    )
    assert "NDVI_MIN = -1.0" not in text, (
        f"{path.name}: still contains the old -1.0 lower bound"
    )
    assert "floor_clipped_mask" in text, (
        f"{path.name}: missing floor_clipped_mask"
    )
    assert "floor_clipped_observation_count" in text, (
        f"{path.name}: missing floor-clipped count"
    )
    compile(text, str(path), "exec")


def main() -> None:
    root = Path.cwd()
    print("project root:", root)

    for name, expected in EXPECTED.items():
        path = root / name
        print("\nfile:", path)
        print("exists:", path.exists())
        if not path.exists():
            raise FileNotFoundError(path)

        actual = sha256(path)
        print("sha256:", actual)
        print("expected:", expected)
        assert actual == expected, f"{name}: SHA256 mismatch"

        inspect_source(path)
        print("source checks: PASSED")

    from config import NDVI_MAX, NDVI_MIN

    print("\nconfig NDVI_MIN:", NDVI_MIN)
    print("config NDVI_MAX:", NDVI_MAX)
    assert float(NDVI_MIN) == -0.1
    assert float(NDVI_MAX) == 1.0

    print("\nPRODUCTION RANGE SOURCE CHECK PASSED")


if __name__ == "__main__":
    main()
