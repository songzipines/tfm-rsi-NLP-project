"""Fixed-budget search and frozen final evaluation."""

import hashlib
import json
import time
from pathlib import Path
from tempfile import NamedTemporaryFile

from . import llm
from .data import load_split
from .pipeline import InvalidPipeline, execute, validate_candidate
from .scoring import score


def json_text(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False, sort_keys=True)


def reject_constant(value):
    raise ValueError(f"Invalid JSON constant {value}")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"), parse_constant=reject_constant)


def signature(value):
    return hashlib.sha256(json_text(value).encode()).hexdigest()


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2) + "\n"
    with NamedTemporaryFile(dir=path.parent, delete=False) as handle:
        temporary = Path(handle.name)
    try:
        temporary.write_text(text, encoding="utf-8")
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def evaluate_operations(split, model, operations):
    X_fit, X_query = execute(operations, split.X_fit, split.X_query)
    prediction = model.predict(X_fit, split.y_fit, X_query)
    return score(split.info["task_type"], split.y_query, prediction, len(split.info["classes"]))


def best_record(state):
    eligible = [state["baseline"]] + [row for row in state["attempts"] if row["status"] == "evaluated"]
    return min(eligible, key=lambda row: row["scores"]["loss"])


def try_candidate(record, method, limit, split, model, cache):
    try:
        operations = validate_candidate(record["candidate"], method, limit)
        key = signature(operations)
        record["operations"] = operations
        if key in cache:
            record.update(status="duplicate", duplicate_of=cache[key]["round"], scores=cache[key]["scores"])
            return
        record.update(status="evaluated", scores=evaluate_operations(split, model, operations))
        cache[key] = record
    except InvalidPipeline as exc:
        record.update(status="invalid", error=str(exc))
    except (ValueError, RuntimeError) as exc:
        record.update(status="evaluation_error", error=str(exc).splitlines()[0][:240])


def search(config, split, model, method, out, candidates=None, first_from=None):
    budget = config["budget"]
    count, limit = budget["attempts"], budget["max_per_stage"]
    offline = read_json(candidates) if candidates else None
    if candidates is not None and (not isinstance(offline, list) or len(offline) != count):
        raise ValueError(f"Offline candidates must be a JSON list of exactly {count} proposals")
    provenance = {"type": "offline", "sha256": signature(offline)} if offline is not None else {
        "type": "deepseek", "model": llm.MODEL}
    identity = {"protocol": config["protocol"], "config_sha256": signature(config), "split": split.info,
                "tabicl": model.info, "method": method, "budget": budget, "source": provenance}

    first = None
    if first_from:
        if method != "rsi" or offline is not None:
            raise ValueError("--first-from is available for live RSI search")
        parent = read_json(first_from)
        if parent["identity"] != {**identity, "method": "structured"} or not parent["attempts"]:
            raise ValueError("First candidate must come from structured search with the same settings")
        first = parent["attempts"][0]
        if "candidate" not in first or first["candidate"] is None:
            raise ValueError("Structured search did not return a usable JSON proposal in its first round")
        identity["first_proposal_sha256"] = signature(first["candidate"])

    state = read_json(out) if out.exists() else None
    if state is not None:
        if state["identity"] != identity:
            raise ValueError("Output already belongs to a different search. Choose a new --out path.")
        if state["complete"]:
            return state
    key = llm.get_api_key() if offline is None else None
    if state is None:
        started = time.perf_counter()
        baseline = {"round": 0, "operations": [], "scores": evaluate_operations(split, model, []),
                    "seconds": time.perf_counter() - started}
        state = {"identity": identity, "baseline": baseline, "attempts": [], "complete": False}
        write_json(out, state)

    cache = {signature(state["baseline"]["operations"]): state["baseline"]}
    for row in state["attempts"]:
        if row["status"] == "evaluated":
            cache[signature(row["operations"])] = row

    profile = llm.describe(split)
    for offset in range(len(state["attempts"]), count):
        record = {"round": offset + 1, "api_calls": 0}
        started = time.perf_counter()
        request_failed = False
        if offline is not None:
            record["candidate"] = offline[offset]
        elif offset == 0 and first is not None:
            record.update(candidate=first["candidate"], request_model=first.get("request_model"), shared=True)
        else:
            feedback = None
            if method == "rsi" and offset > 0:
                best = best_record(state)
                previous = state["attempts"][-1]
                feedback = {"best": {"operations": best["operations"], "scores": best["scores"]},
                            "previous": {field: previous[field] for field in ("candidate", "status", "scores", "error")
                                         if field in previous}}
            prompts = llm.messages(profile, method, limit, feedback)
            record["api_calls"] = 1
            try:
                result = llm.propose(key, prompts, budget["max_output_tokens"])
                record.update(request_model=result["model"], usage=result["usage"])
                record["candidate"] = json.loads(result["content"], parse_constant=reject_constant)
            except ValueError:
                record.update(candidate=None, status="invalid", error="Response was not a valid JSON object")
            except RuntimeError as exc:
                record.update(status="request_error", error=str(exc))
                request_failed = True
        if "status" not in record:
            try_candidate(record, method, limit, split, model, cache)
        record["seconds"] = time.perf_counter() - started
        state["attempts"].append(record)
        state["complete"] = len(state["attempts"]) == count
        write_json(out, state)
        print(f"Round {record['round']}/{count}: {record['status']}", flush=True)
        if request_failed:
            raise RuntimeError(f"{record['error']}. This round was recorded in {out}.")
    return state


def frozen_operations(config, benchmark, task, seed, method, model, from_search):
    if method == "baseline":
        if from_search is not None:
            raise ValueError("Baseline uses the identity pipeline")
        return [], None
    if from_search is None:
        raise ValueError("Final evaluation requires --from-search from a completed validation search")
    state = read_json(from_search)
    identity = state["identity"]
    expected = load_split(config, benchmark, task, seed, "validation").info
    if (identity["config_sha256"] != signature(config) or identity["method"] != method
            or identity["split"] != expected or identity["tabicl"] != model.info
            or not state["complete"] or len(state["attempts"]) != config["budget"]["attempts"]):
        raise ValueError("Search artifact does not match this evaluation protocol or is incomplete")
    winner = best_record(state)
    # The baseline is always the identity. Revalidate generated candidates before using them on test.
    operations = [] if winner["round"] == 0 else validate_candidate(
        winner["candidate"], method, config["budget"]["max_per_stage"])
    return operations, {"sha256": signature(state), "round": winner["round"], "validation": winner["scores"],
                        "source": identity["source"], "api_calls": sum(row["api_calls"] for row in state["attempts"])}
