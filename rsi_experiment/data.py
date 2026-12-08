"""Benchmark loading and deterministic selection of development and test partitions."""

import hashlib
import json
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

from scripts.read_example import ROOT, load_tabarena, load_talent


def read_config():
    path = ROOT / "configs" / "experiment.json"
    return json.loads(path.read_text(encoding="utf-8"))


def row_hash(index):
    return hashlib.sha256(np.asarray(index, dtype="<i8").tobytes()).hexdigest()


def talent_frame(arrays, offset):
    columns = {}
    for kind, prefix in (("numeric", "N"), ("categorical", "C")):
        values = arrays[kind]
        if values is not None:
            columns.update({f"{prefix}{i}": values[:, i] for i in range(values.shape[1])})
    index = pd.RangeIndex(offset, offset + len(arrays["y"]))
    return pd.DataFrame(columns, index=index), pd.Series(arrays["y"], index=index)


@dataclass
class ExperimentSplit:
    X_fit: pd.DataFrame
    y_fit: np.ndarray
    X_query: pd.DataFrame
    y_query: np.ndarray
    info: dict


def load_split(config, benchmark, task, seed, phase):
    if seed not in config["seeds"]:
        raise ValueError(f"Use one of the protocol seeds: {config['seeds']}")
    if phase not in {"validation", "test"}:
        raise ValueError(f"Unknown phase: {phase}")

    if benchmark == "tabarena":
        split = config["tabarena_split"]
        partitions = ("train",) if phase == "validation" else ("train", "test")
        metadata, data = load_tabarena(task, split["repeat"], split["fold"], split["sample"], partitions=partitions)
        X_train, y_train = data["train"]
        dataset = metadata["dataset_name"]
        is_regression = metadata["task_type_id"] == 2
        if phase == "validation":
            fit, query = train_test_split(
                np.arange(len(X_train)), test_size=split["validation_fraction"],
                random_state=seed, stratify=None if is_regression else y_train,
            )
            X_fit, y_fit = X_train.iloc[fit], y_train.iloc[fit]
            X_query, y_query = X_train.iloc[query], y_train.iloc[query]
        else:
            X_fit, y_fit = X_train, y_train
            X_query, y_query = data["test"]
    elif benchmark == "talent":
        partitions = ("train", "val") if phase == "validation" else ("train", "val", "test")
        metadata, data = load_talent(task, partitions=partitions)
        dataset = task
        is_regression = metadata["task_type"] == "regression"
        X_train, y_train = talent_frame(data["train"], 0)
        X_val, y_val = talent_frame(data["val"], len(X_train))
        if phase == "validation":
            X_fit, y_fit, X_query, y_query = X_train, y_train, X_val, y_val
        else:
            X_fit, y_fit = pd.concat([X_train, X_val]), pd.concat([y_train, y_val])
            X_query, y_query = talent_frame(data["test"], len(X_fit))
    else:
        raise ValueError(f"Unknown benchmark: {benchmark}")

    if not X_fit.index.is_unique or not X_query.index.is_unique or len(X_fit.index.intersection(X_query.index)):
        raise ValueError("Duplicate or overlapping row IDs in fit and query")
    if not X_fit.columns.is_unique or not X_fit.columns.equals(X_query.columns):
        raise ValueError("The fit/query schemas must align and have unique column names")
    if y_fit.isna().any() or y_query.isna().any():
        raise ValueError("Missing labels in the selected split")
    if is_regression:
        task_type, classes = "regression", []
        fit_labels, query_labels = y_fit.to_numpy(dtype=float), y_query.to_numpy(dtype=float)
    else:
        encoding = LabelEncoder().fit(y_fit)
        classes = encoding.classes_.tolist()
        if len(classes) < 2:
            raise ValueError("At least two training classes are required")
        task_type = "binary" if len(classes) == 2 else "multiclass"
        fit_labels, query_labels = encoding.transform(y_fit), encoding.transform(y_query)
        if task_type == "binary" and len(np.unique(query_labels)) < 2:
            raise ValueError("ROC-AUC requires both classes in the query partition")

    info = {"benchmark": benchmark, "task": task, "dataset": dataset, "task_type": task_type,
            "classes": classes, "seed": seed, "phase": phase, "features": X_fit.shape[1],
            "fit_rows": len(X_fit), "query_rows": len(X_query),
            "fit_rows_sha256": row_hash(X_fit.index), "query_rows_sha256": row_hash(X_query.index)}
    return ExperimentSplit(X_fit, fit_labels, X_query, query_labels, info)
