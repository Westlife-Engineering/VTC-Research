"""Summarize scored runs and verify their common inputs before comparison."""

import argparse
import json
from collections import defaultdict
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", nargs="+", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    tasks = defaultdict(dict)
    profiles = []
    for root in args.roots:
        for path in sorted(root.expanduser().rglob("done.json")):
            record = json.loads(path.read_text())
            if record.get("state") != "passed":
                continue
            arm = record["arm"]
            if "records" in record:
                profiles.append({k: record[k] for k in
                                 ("arm", "uuids", "prompt", "pixels", "budget", "path")})
            for task, result in record.get("scores", {}).items():
                group = task, record["chunk"], result["n"]
                arms = tasks[group]
                if arm in arms:
                    raise ValueError(f"Multiple accepted results for {group}/{arm}; select one run root")
                arms[arm] = dict(result, input_signature=record["paired_inputs"][task], path=record["path"])

    mismatches = []
    all_groups = []
    for (task, chunk, count), arms in sorted(tasks.items()):
        paired = len({entry["input_signature"] for entry in arms.values()}) == 1
        block = dict(task=task, chunk=chunk, n=count, paired=paired, arms=arms)
        all_groups.append(block)
        if not paired:
            mismatches.append([task, chunk, count])

    rec = defaultdict(dict)
    for block in all_groups:
        if block["task"] == "refcoco_val_offline_rec" and block["n"] > 5:
            for arm, row in block["arms"].items():
                rec[arm][block["chunk"]] = row
    refcoco = {}
    for arm, blocks in rec.items():
        if set(blocks) != {f"{i:03d}" for i in range(36)}:
            continue
        n = sum(row["n"] for row in blocks.values())
        if n != 25080:
            raise ValueError(f"RefCOCO unexpected total for {arm}: {n}")
        first = next(iter(blocks.values()))["metrics"]
        scores = {metric: sum(row["n"] * row["metrics"][metric] for row in blocks.values()) / n
                  for metric in first}
        refcoco[arm] = dict(n=n, scores=scores)
    out = dict(groups=all_groups, unmatched_input_groups=mismatches, profile_runs=profiles,
               refcoco_full=refcoco)
    data = json.dumps(out, ensure_ascii=False, indent=2) + "\n"
    if args.output:
        args.output.expanduser().write_text(data)
    else:
        print(data, end="")
    if mismatches:
        raise SystemExit(f"Input signatures differ for {mismatches}")


if __name__ == "__main__":
    main()
