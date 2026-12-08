"""Minimal offline readers for the two included benchmarks; no model training."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def verify_files(paths):
    records = json.loads(
        (ROOT / "datasets" / "checksums.json").read_text(encoding="utf-8")
    )["files"]
    for path in paths:
        relative = path.relative_to(ROOT).as_posix()
        expected = records[relative]
        hasher = hashlib.sha256()
        with path.open("rb") as handle:
            for block in iter(lambda: handle.read(1024 * 1024), b""):
                hasher.update(block)
        if path.stat().st_size != expected["bytes"] or hasher.hexdigest() != expected["sha256"]:
            raise ValueError(f"Data checksum mismatch: {relative}")


def load_tabarena(task="363612", repeat=0, fold=0, sample=0, *, partitions=("train", "test")):
    if not str(task).isdigit():
        raise ValueError("TabArena task must be a numeric task ID")
    directory = ROOT / "datasets" / "TabArena" / "tasks" / str(task)
    verify_files(directory / name for name in (
        "metadata.json", "X.parquet", "y.parquet", "splits.npz"
    ))
    metadata = json.loads((directory / "metadata.json").read_text(encoding="utf-8"))
    X = pd.read_parquet(directory / "X.parquet")
    y = pd.read_parquet(directory / "y.parquet")["target"]
    prefix = f"r{repeat}_f{fold}_s{sample}"
    with np.load(directory / "splits.npz", allow_pickle=False) as splits:
        selected = {}
        for part in partitions:
            indices = splits[f"{prefix}_{part}"]
            selected[part] = (X.iloc[indices], y.iloc[indices])
    return metadata, selected


def load_talent(name="cpu_act", *, partitions=("train", "val", "test")):
    base = ROOT / "datasets" / "TALENT" / "dataset-250115" / "data"
    directory = (base / name).resolve()
    if directory.parent != base or not directory.is_dir():
        raise ValueError("Select a dataset name inside the TALENT data directory")
    # Verify every array before allowing pickle for known upstream object arrays.
    paths = [directory / f"{kind}_{part}.npy" for part in partitions for kind in ("N", "C", "y")]
    verify_files([directory / "info.json"] + [path for path in paths if path.is_file()])
    metadata = json.loads((directory / "info.json").read_text(encoding="utf-8"))
    result = {}
    for split in partitions:
        arrays = {}
        for prefix in ("N", "C", "y"):
            path = directory / f"{prefix}_{split}.npy"
            arrays[prefix] = np.load(path, allow_pickle=True) if path.is_file() else None
        y = arrays["y"]
        if y is None:
            raise ValueError(f"Missing {split} labels")
        if y.ndim == 2 and y.shape[1] == 1:
            y = y[:, 0]
        if y.ndim != 1:
            raise ValueError(f"Unexpected label shape: {y.shape}")
        for prefix in ("N", "C"):
            if arrays[prefix] is not None and len(arrays[prefix]) != len(y):
                raise ValueError(f"Feature/label length mismatch in {split}")
        result[split] = {"numeric": arrays["N"], "categorical": arrays["C"], "y": y}
    return metadata, result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark", choices=("tabarena", "talent"), required=True)
    parser.add_argument("--task", default="363612")
    parser.add_argument("--dataset", default="cpu_act")
    parser.add_argument("--repeat", type=int, default=0)
    parser.add_argument("--fold", type=int, default=0)
    parser.add_argument("--sample", type=int, default=0)
    args = parser.parse_args()
    if args.benchmark == "tabarena":
        metadata, splits = load_tabarena(args.task, args.repeat, args.fold, args.sample)
        print(f"TabArena: {metadata['dataset_name']} (task {metadata['task_id']})")
        for split, (X, y) in splits.items():
            print(f"  {split}: X={X.shape}, y={y.shape}")
    else:
        metadata, splits = load_talent(args.dataset)
        print(f"TALENT: {metadata.get('name', args.dataset)} ({metadata['task_type']})")
        for split, arrays in splits.items():
            shapes = {key: None if array is None else array.shape for key, array in arrays.items()}
            print(f"  {split}: {shapes}")


if __name__ == "__main__":
    main()
