"""Run the local CPU scorers in a fresh evidence directory with immutable input pointers."""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time

from .job import new_id, snapshot
from .spec import E1, RUNS, command, put, read, sha


def run(name, inputs, parent):
    op = ["taskset", "-c", "121-123", sys.executable, "-B", "-u", "-m", "ivt." + name]
    base = RUNS / "analysis"
    if parent:
        assert (base / parent / "exit.json").is_file()
    if name in ("agreement", "attention", "explore", "discrimination", "alarm_check"):
        assert len(inputs) == 1
        path = base / inputs[0]
        expected = "alarms" if name == "alarm_check" else "downstream"
        assert read(path / "request.json")["module"] == expected
        state = read(path / "exit.json")
        assert state["rc"] == 0
        key = "output/shards.csv" if name in ("explore","discrimination") else "output/timed-join.json"
        if name == "alarm_check":
            key = "output/binary-pairs.csv"
        assert sha(path / key) == state["files"][key][1]
        op.append(str(path / "output"))
    elif name == "tables":
        from .evidence import FAMILIES
        assert inputs and set(inputs) <= set(FAMILIES) and len(inputs) == len(set(inputs))
    else:
        assert not inputs
    root = base / new_id()
    root.mkdir(parents=True)
    out = root / "output"
    op.append(str(out))
    if name == "tables":
        op.extend(inputs)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="")
    req = dict(run_id=root.name, parent=parent, module=name, inputs=inputs,
               cwd=str(E1), cmd=op, source=snapshot(root), git=command("git","rev-parse","HEAD"),
               matrices={f.name:sha(f) for f in sorted((RUNS/"matrix").glob("*.json"))},
               manifest=sha(RUNS/"mmad/manifest.jsonl"), start=time.time())
    put(root / "request.json", req)
    print(root, flush=True)
    with (root/"output.log").open("x") as handle:
        rc = subprocess.call(op, cwd=E1, env=env, stdout=handle, stderr=subprocess.STDOUT)
    end = time.time()
    files = {str(p.relative_to(root)):[p.stat().st_size,sha(p)] for p in sorted(root.rglob("*"))
             if p.is_file() and "code" not in p.relative_to(root).parts}
    put(root/"exit.json", dict(rc=rc, run_id=root.name, end=end, seconds=end-req["start"], files=files,
                               bytes=sum(p.stat().st_size for p in root.rglob("*") if p.is_file())))
    print("end", root.name, rc, round(end-req["start"], 2), flush=True)
    return rc


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--parent")
    p.add_argument("name", choices=("tables","alarms","downstream","agreement","ledger","attention",
                                    "soft_cost","explore","discrimination","alarm_check"))
    p.add_argument("inputs", nargs="*")
    args = p.parse_args()
    sys.exit(run(args.name, args.inputs, args.parent))
