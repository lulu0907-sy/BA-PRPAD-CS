"""Run the archived R4 evaluator with local paths and a fresh output directory."""
import argparse
import ast
import hashlib
import json
from pathlib import Path
import zipfile

SOURCE = Path(__file__).with_name("run_r4_90_86_and_a03.py")
FINAL = SOURCE.parents[1] / "IJDE_A01_A04_FINAL"
ARCHIVE = "IJDE_A03_EVIDENCE_20261218_210742_54503.tar.gz"
RESULT = "r4_a03_and_90_86_verified.json"


def digest(path):
    with path.open("rb") as stream:
        return hashlib.sha256(stream.read()).hexdigest()


def validate_inputs(paths):
    for name in ("A01_ZIP", "A03_TAR", "L1_ZIP"):
        if not paths[name].is_file():
            raise FileNotFoundError(paths[name])
    if not paths["A03_DIR"].is_dir():
        raise NotADirectoryError(paths["A03_DIR"])
    if paths["OUT"].exists():
        raise FileExistsError(paths["OUT"])
    if paths["OUT"].is_relative_to(paths["A03_DIR"]) or paths["OUT"].is_relative_to(FINAL.parent):
        raise ValueError("Choose an output directory outside the IJDE evidence directories")

    checks = dict(line.split(maxsplit=1)[::-1] for line in
                  (FINAL / "SHA256SUMS.txt").read_text().splitlines())
    if digest(paths["A03_TAR"]) != checks[ARCHIVE]:
        raise ValueError("A03 archive hash mismatch")
    for name in ("A03_support.csv", "A03_vs_A02.csv", "A03_fit_count_comparison.csv",
                 "A03_HOLD_bootstrap.csv"):
        if digest(paths["A03_DIR"] / name) != checks["results/A03_replay/" + name]:
            raise ValueError(f"A03 table hash mismatch: {name}")

    with zipfile.ZipFile(paths["A01_ZIP"]) as archive:
        edge = "selected_parcel_edge_flags.csv.gz"
        matches = [name for name in archive.namelist() if name.endswith(edge)]
        if len(matches) != 1:
            raise ValueError(f"Expected one {edge} in the A01 archive")
        table = archive.read(matches[0])
        if hashlib.sha256(table).hexdigest() != digest(FINAL.parent / "IJDE_A01_A04/inputs" / edge):
            raise ValueError("A01 edge table hash mismatch")
    if digest(paths["L1_ZIP"]) != "6ec4309259738f22fa98ed21b174fdbfd4950b9c310966e996e755ecd87a2b88":
        raise ValueError("Level 1 archive hash mismatch")


def run(paths):
    # The original creates OUT at import time. Bind only its five path
    # assignments before execution, leaving the scientific functions intact.
    tree = ast.parse(SOURCE.read_bytes(), filename=str(SOURCE))
    pending = set(paths)
    for node in tree.body:
        if not isinstance(node, ast.Assign) or len(node.targets) != 1:
            continue
        target = node.targets[0]
        if isinstance(target, ast.Name) and target.id in pending:
            if not (isinstance(node.value, ast.Call)
                    and isinstance(node.value.func, ast.Name)
                    and node.value.func.id == "Path"
                    and len(node.value.args) == 1
                    and not node.value.keywords):
                raise ValueError(f"Unexpected assignment to {target.id}")
            node.value.args = [ast.Constant(str(paths[target.id]))]
            pending.remove(target.id)
    if pending:
        raise ValueError(f"Missing original path assignments: {sorted(pending)}")
    code = compile(ast.fix_missing_locations(tree), str(SOURCE), "exec")
    paths["OUT"].mkdir(parents=True, exist_ok=False)
    exec(code, {"__name__": "__main__", "__file__": str(SOURCE)})
    result = json.loads((paths["OUT"] / RESULT).read_text(encoding="utf-8"))
    sensitivity = result["sensitivity"]
    for key, expected in (("nonborder_90_cal96", 90), ("nonborder_90_cal95", 90),
                          ("zero_clip_86_cal96", 86)):
        if sensitivity[key]["cases"] != expected:
            raise ValueError(f"Unexpected case count for {key}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--a01-zip", type=Path, required=True)
    parser.add_argument("--level1", type=Path, required=True)
    parser.add_argument("--a03-dir", type=Path, default=FINAL / "results/A03_replay")
    parser.add_argument("--a03-tar", type=Path, default=FINAL / ARCHIVE)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if not __debug__:
        parser.error("R4 requires assertions. Run without -O.")
    paths = {"A01_ZIP": args.a01_zip, "L1_ZIP": args.level1, "A03_DIR": args.a03_dir,
             "A03_TAR": args.a03_tar, "OUT": args.out}
    paths = {name: path.resolve() for name, path in paths.items()}
    try:
        validate_inputs(paths)
    except (OSError, ValueError, zipfile.BadZipFile) as exc:
        parser.error(str(exc))
    run(paths)


if __name__ == "__main__":
    main()
