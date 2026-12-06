"""Register one Run record without modifying other Runs or generated summaries."""

import argparse
from repository import repository_lock
import json
from pathlib import Path

from repository import (ROOT, experiments, json_object, new_run_id, run_records, topics, verify_run,
                        write_new)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--topic")
    parser.add_argument("--experiment")
    parser.add_argument("--record", type=Path, help="Path to the Run JSON")
    parser.add_argument("--host", help="Run host. Used to generate the ID if record.run_id is absent.")
    parser.add_argument("--new-id", action="store_true", help="Allocate a Run ID before starting a job")
    args = parser.parse_args()
    if args.new_id:
        if not args.host:
            parser.error("--new-id requires --host")
        try:
            print(new_run_id(args.host))
        except ValueError as error:
            parser.error(str(error))
        return
    if not (args.topic and args.experiment and args.record):
        parser.error("registration requires --topic, --experiment and --record")
    root = args.root.resolve()
    try:
        with repository_lock(root):
            portfolio = topics(root)
            if args.topic not in portfolio:
                raise ValueError(f"Unknown Topic: {args.topic}")
            topic, _ = portfolio[args.topic]
            group = experiments(topic)
            if args.experiment not in group:
                raise ValueError(f"Unknown Experiment: {args.topic}/{args.experiment}")
            record = json_object(args.record)
            record.setdefault("experiment_id", args.experiment)
            record.setdefault("parent_run_ids", [])
            if "run_id" not in record:
                if not args.host:
                    raise ValueError("Pass --host when no Run ID has been assigned")
                record["run_id"] = new_run_id(args.host)

            known_runs = {}
            for folder, _ in portfolio.values():
                for identifier, (experiment, _) in experiments(folder).items():
                    for stored_path, stored in run_records(root, experiment, identifier):
                        known_runs[stored["run_id"]] = stored_path

            experiment, _ = group[args.experiment]
            run_id = record["run_id"]
            if not isinstance(run_id, str) or "/" in run_id or "\\" in run_id:
                raise ValueError("Invalid Run ID")
            path = experiment / "results" / "runs" / f"{run_id}.json"
            verify_run(path, record, args.experiment, root)
            if run_id in known_runs:
                current_path = known_runs[run_id]
                if current_path == path and json_object(path) == record:
                    print(path.relative_to(root).as_posix())
                    return
                raise ValueError(f"Run ID {run_id} is already recorded in {current_path}")
            for parent in record["parent_run_ids"]:
                if parent not in known_runs:
                    raise ValueError(f"Unknown parent Run: {parent}")

            serialized = json.dumps(record, ensure_ascii=False, sort_keys=True, indent=2,
                                    allow_nan=False) + "\n"
            path.parent.mkdir(parents=True, exist_ok=True)
            write_new(path, serialized)
    except (OSError, ValueError) as error:
        parser.exit(1, f"{error}\n")
    print(path.relative_to(root).as_posix())


if __name__ == "__main__":
    main()
