"""Validate and execute the same small operation vocabulary in all search arms."""

from collections import Counter

import numpy as np
from pandas.api.types import is_bool_dtype, is_numeric_dtype


class InvalidPipeline(ValueError):
    """A proposed configuration cannot be executed on the supplied data."""


STAGES = {"impute": "cleaning", "clip": "cleaning", "log1p": "features", "ratio": "features"}
FIELDS = {
    "impute": {"op", "column"},
    "clip": {"op", "column", "lower", "upper"},
    "log1p": {"op", "column", "output"},
    "ratio": {"op", "numerator", "denominator", "output"},
}


def validate_candidate(candidate, method, limit):
    if not isinstance(candidate, dict):
        raise InvalidPipeline("Expected a JSON object")
    if method == "free" and candidate.keys() == {"operations"}:
        sections = [(None, candidate["operations"])]
    elif method in {"structured", "rsi"} and candidate.keys() == {"cleaning", "features"}:
        sections = [(stage, candidate[stage]) for stage in ("cleaning", "features")]
    else:
        raise InvalidPipeline("Wrong keys for the selected group")

    operations = []
    counts = Counter()
    for stage, members in sections:
        if not isinstance(members, list) or len(members) > limit * (1 if stage else 2):
            raise InvalidPipeline("Invalid operation list length")
        for operation in members:
            if not isinstance(operation, dict) or not isinstance(operation.get("op"), str):
                raise InvalidPipeline("An operation must have a string 'op' field")
            name = operation["op"]
            if name not in FIELDS or operation.keys() != FIELDS[name]:
                raise InvalidPipeline(f"Invalid operation or fields for {name}")
            group = STAGES[name]
            if stage is not None and group != stage:
                raise InvalidPipeline(f"{name} belongs in {group}")
            counts[group] += 1
            if counts[group] > limit:
                raise InvalidPipeline(f"Too many {group} operations")
            for key in FIELDS[name] - {"op", "lower", "upper"}:
                if not isinstance(operation[key], str) or not operation[key].strip():
                    raise InvalidPipeline(f"{key} must be a nonempty string")
            if name == "clip":
                lower, upper = operation["lower"], operation["upper"]
                if (type(lower) not in (int, float) or type(upper) not in (int, float)
                        or not 0 <= lower < upper <= 1):
                    raise InvalidPipeline("Clip quantiles must satisfy 0 <= lower < upper <= 1")
            operations.append(operation)
    return operations


def numeric(column):
    return is_numeric_dtype(column.dtype) and not is_bool_dtype(column.dtype)


def numeric_values(frame, column):
    if not numeric(frame[column]):
        raise InvalidPipeline(f"A numeric column is required: {column}")
    values = frame[column].to_numpy(dtype=float, na_value=np.nan, copy=True)
    values[~np.isfinite(values)] = np.nan
    return values


def execute(operations, X_fit, X_query):
    """Fit each transformation using only the current training frame."""
    if not operations:
        return X_fit, X_query
    train, query = X_fit.copy(), X_query.copy()
    for operation in operations:
        name = operation["op"]
        names = (operation["numerator"], operation["denominator"]) if name == "ratio" else (operation["column"],)
        if any(column not in train.columns for column in names):
            raise InvalidPipeline(f"Unknown operand in {names}")
        output = operation.get("output")
        if output is not None and output in train.columns:
            raise InvalidPipeline(f"A feature output cannot overwrite {output}")
        column = names[0]
        if name == "impute":
            if numeric(train[column]):
                fit = numeric_values(train, column)
                observed = fit[np.isfinite(fit)]
                value = float(np.median(observed)) if observed.size else 0.0
                for frame in (train, query):
                    values = numeric_values(frame, column)
                    frame[column] = np.where(np.isnan(values), value, values)
            else:
                modes = train[column].astype("object").mode(dropna=True)
                value = modes.iloc[0] if not modes.empty else "__missing__"
                for frame in (train, query):
                    frame[column] = frame[column].astype("object").fillna(value)
        elif name == "clip":
            fit = numeric_values(train, column)
            observed = fit[np.isfinite(fit)]
            if not observed.size:
                raise InvalidPipeline(f"No finite training values to clip: {column}")
            bounds = np.quantile(observed, [operation["lower"], operation["upper"]])
            for frame in (train, query):
                frame[column] = np.clip(numeric_values(frame, column), *bounds)
        elif name == "log1p":
            for frame in (train, query):
                values = numeric_values(frame, column)
                frame[output] = np.sign(values) * np.log1p(np.abs(values))
        else:
            for frame in (train, query):
                top = numeric_values(frame, column)
                bottom = numeric_values(frame, names[1])
                with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
                    ratio = np.divide(top, bottom, out=np.full_like(top, np.nan), where=np.abs(bottom) > 1e-12)
                ratio[~np.isfinite(ratio)] = np.nan
                frame[output] = ratio
    return train, query
