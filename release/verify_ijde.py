"""Verify public IJDE files and, on request, the separately held evidence."""
import argparse
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "tools/IJDE"
FINAL = ROOT / "IJDE_A01_A04_FINAL"
ARCHIVE = "IJDE_A03_EVIDENCE_20261218_210742_54503.tar.gz"
EXPECTED = "d0e02aea3d488e5dc254cd296af0bf44e32c85a069a501e066145bc2edded4df"


def verify(directory, *, omit_archive=False):
    entries = {}
    for line in (directory / "SHA256SUMS.txt").read_text(encoding="utf-8").splitlines():
        expected, name = line.split(maxsplit=1)
        path = (directory / name).resolve()
        if not path.is_relative_to(directory) or path in entries:
            raise ValueError(f"Invalid manifest entry {name}")
        if omit_archive and path == FINAL / ARCHIVE:
            if expected != EXPECTED:
                raise ValueError("Unexpected A03 archive digest in manifest")
            entries[path] = expected
            continue
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(block)
        actual = digest.hexdigest()
        if actual != expected:
            raise ValueError(f"SHA-256 mismatch for {path}")
        entries[path] = actual
    if not entries:
        raise ValueError(f"Empty manifest in {directory}")
    if omit_archive:
        if FINAL / ARCHIVE not in entries:
            raise ValueError("Missing A03 archive pin")
        print(f"{directory.relative_to(ROOT)}: {len(entries) - 1} verified, "
              "A03 archive pin only (use --private to check archive bytes)")
    else:
        print(f"{directory.relative_to(ROOT)}: {len(entries)} verified")
    return entries


def compare_replay(directory, entries):
    reference = FINAL / "results/A03_replay"
    tables = [path for path in entries if path.parent == reference and path.suffix == ".csv"]
    if len(tables) != 9 or reference / "status.json" not in entries:
        raise ValueError("Expected nine A03 tables and status.json")
    exact = 0
    for path in [*tables, reference / "status.json"]:
        original = path.read_bytes()
        replay = (directory / path.name).read_bytes()
        if original.replace(b"\r\n", b"\n") != replay.replace(b"\r\n", b"\n"):
            raise ValueError(f"Replay mismatch for {path.name}")
        if path.suffix == ".csv":
            exact += original == replay
    print(f"A03 CSV byte matches: {exact}/9. After CRLF to LF: 9/9 and status.json.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--private", action="store_true",
                        help="Require and verify the private A03 archive and local audit and R4 results")
    parser.add_argument("--replay", type=Path, help="New output directory from evaluate.py")
    args = parser.parse_args()
    for name in ("IJDE_A01_A04", "IJDE_PRE_SUBMISSION_AUDIT"):
        verify(ROOT / name)
    if args.private:
        for name in ("IJDE_PRE_SUBMISSION_AUDIT/results", "r4_pre_submission_audit/results"):
            verify(ROOT / name)
    entries = verify(FINAL, omit_archive=not args.private)
    if entries.get(FINAL / ARCHIVE) != EXPECTED:
        raise ValueError("Unexpected A03 archive digest")
    status = json.loads((FINAL / "STATUS.json").read_text(encoding="utf-8"))
    expected = {"A01": "COMPLETE", "A02": "COMPLETE",
                "A03": "COMPLETE_INDEPENDENT_EVALUATION_REPLAY", "A04": "COMPLETE",
                "a03_archive_sha256": EXPECTED, "csv_exact_matches": 9,
                "original_vectors_verified": False, "global_spatial_disjointness_verified": False}
    if any(status.get(k) != v for k, v in expected.items()):
        raise ValueError("Unexpected A01–A04 status")
    if args.replay:
        compare_replay(args.replay, entries)


if __name__ == "__main__":
    main()
