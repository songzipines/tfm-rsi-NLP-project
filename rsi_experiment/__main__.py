"""Use `python -m rsi_experiment --help` from the repository root."""

import argparse
import json
import time
from pathlib import Path

from .data import load_split, read_config
from .experiment import best_record, evaluate_operations, frozen_operations, search, signature, write_json
from .tabicl_model import TabICLModel


def parser():
    root = argparse.ArgumentParser(description=__doc__)
    commands = root.add_subparsers(dest="command", required=True)
    for name in ("prepare", "search", "evaluate"):
        command = commands.add_parser(name)
        command.add_argument("--benchmark", choices=("tabarena", "talent"), default="tabarena")
        command.add_argument("--task", required=True, help="TabArena task ID or TALENT folder name")
        command.add_argument("--seed", type=int, default=42)
        if name == "prepare":
            continue
        command.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
        command.add_argument("--threads", type=int, default=4)
        command.add_argument("--weights-dir", type=Path, help="Directory containing existing pinned checkpoints")
        command.add_argument("--out", required=True, type=Path)
    groups = ("free", "structured", "rsi")
    run = commands.choices["search"]
    run.add_argument("--method", choices=groups, required=True)
    run.add_argument("--candidates", type=Path, help="Use a local JSON array of six proposals instead of the API")
    run.add_argument("--first-from", type=Path, help="Share the first proposal from a structured search for RSI")
    final = commands.choices["evaluate"]
    final.add_argument("--method", choices=("baseline", *groups), default="baseline")
    final.add_argument("--from-search", type=Path)
    return root


def main():
    cli = parser()
    args = cli.parse_args()
    config = read_config()
    try:
        # The search entry point only loads training and validation data.
        validation = load_split(config, args.benchmark, args.task, args.seed, "validation")
        if args.command == "prepare":
            print(json.dumps(validation.info, indent=2))
            return
        if args.threads < 1:
            raise ValueError("--threads must be positive")
        model = TabICLModel(config["tabicl"], validation.info["task_type"], args.seed,
                            args.device, args.threads, args.weights_dir)
        if args.command == "search":
            state = search(config, validation, model, args.method, args.out, args.candidates, args.first_from)
            print(json.dumps({"best": best_record(state)["scores"], "output": str(args.out)}, indent=2))
            return
        if args.out.exists():
            raise ValueError(f"Final output already exists: {args.out}")
        operations, source = frozen_operations(config, args.benchmark, args.task, args.seed,
                                               args.method, model, args.from_search)
        final = load_split(config, args.benchmark, args.task, args.seed, "test")
        start = time.perf_counter()
        result = {"protocol": config["protocol"], "config_sha256": signature(config), "method": args.method,
                  "split": final.info, "tabicl": model.info, "operations": operations, "search": source,
                  "scores": evaluate_operations(final, model, operations)}
        result["seconds"] = time.perf_counter() - start
        write_json(args.out, result)
        print(json.dumps({"test": result["scores"], "output": str(args.out)}, indent=2))
    except (OSError, ValueError, RuntimeError, ImportError) as exc:
        cli.exit(1, f"Error: {exc}\n")


if __name__ == "__main__":
    main()
