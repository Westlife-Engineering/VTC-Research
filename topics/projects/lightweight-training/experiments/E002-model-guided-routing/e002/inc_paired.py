"""Combine already checked case tables for matched controls, for inc_stats only."""
import argparse
import csv
import json
from pathlib import Path

from .config import digest
from .inc_account import table
from .runlog import write_json


def join(inputs, arms, out):
    assert len(set(arms)) == len(arms) and not out.exists()
    runs = {}
    ids = {}
    selected = {}
    for path in inputs:
        log = path.with_name("audit.json")
        proof = json.loads(log.read_bytes())
        assert proof["sha"][path.name] == digest(path)
        ref = proof["manifest"]
        assert not runs or next(iter(runs.values()))["manifest"] == ref
        runs[str(path)] = dict(sha=digest(path),audit=digest(log),manifest=ref)
        visits = set()
        with path.open() as stream:
            rows = list(csv.DictReader(stream))
        for row in rows:
            arm = row["arm"]
            if arm not in arms:
                continue
            pid = row["pair_id"]
            k = arm, pid
            assert k not in visits
            visits.add(k)
            attrs = tuple(row[key] for key in ("product","camera","bin","code"))
            assert ids.setdefault(pid,attrs)==attrs
            assert k not in selected, "choose distinct controls"
            selected[k] = row
    assert ids and len(selected)==len(ids)*len(arms)
    out.mkdir(parents=True)
    table(out/"cases.csv",[selected[a,k] for a in arms for k in sorted(ids)])
    write_json(out/"audit.json",dict(n=len(ids),manifest=ref,inputs=runs,
               arms=arms,reader=digest(__file__),sha={"cases.csv":digest(out/"cases.csv")}))
    print(len(ids),"pairs",len(arms),"arms")


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--inputs",nargs="+",type=Path,required=True)
    p.add_argument("--arms",nargs="+",required=True)
    p.add_argument("--out",type=Path,required=True)
    join(**vars(p.parse_args()))
