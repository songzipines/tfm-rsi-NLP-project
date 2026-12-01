"""Verify the complete checked-in data download using only the standard library."""

import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "datasets"


def digest(path):
    result = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            result.update(chunk)
    return result.hexdigest()


def main():
    manifest = json.loads((DATA / "checksums.json").read_text(encoding="utf-8"))
    failures = []
    total_bytes = 0
    for index, (relative, expected) in enumerate(manifest["files"].items(), 1):
        path = (ROOT / relative).resolve()
        if ROOT not in path.parents:
            failures.append(f"Invalid manifest path: {relative}")
            continue
        if not path.is_file():
            failures.append(f"Missing: {relative}")
            continue
        actual_size = path.stat().st_size
        total_bytes += actual_size
        if actual_size != expected["bytes"] or digest(path) != expected["sha256"]:
            failures.append(f"Size or SHA-256 mismatch: {relative}")
        if index % 500 == 0:
            print(f"Checked {index}/{len(manifest['files'])} files", flush=True)

    expected_paths = set(manifest["files"])
    actual_paths = {
        path.relative_to(ROOT).as_posix()
        for path in DATA.rglob("*")
        if path.is_file() and path != DATA / "checksums.json"
    }
    if actual_paths != expected_paths:
        failures.append(
            f"File inventory differs: {len(expected_paths - actual_paths)} missing, "
            f"{len(actual_paths - expected_paths)} unexpected"
        )

    arena_root = DATA / "TabArena" / "tasks"
    talent_root = DATA / "TALENT" / "dataset-250115" / "data"
    arena_count = len(list(arena_root.glob("*/metadata.json")))
    talent_count = len(list(talent_root.glob("*/info.json")))
    if (arena_count, talent_count) != (51, 300):
        failures.append(f"Wrong task counts: TabArena={arena_count}, TALENT={talent_count}")
    if failures:
        print("FAIL")
        for failure in failures:
            print(f"  {failure}")
        return 1
    print(
        f"PASS: {len(manifest['files'])} files, {total_bytes / 1024**2:.2f} MiB; "
        f"TabArena={arena_count}, TALENT={talent_count}. All SHA-256 checks match."
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
