"""Contrasts across all cells of a matched AQT, SW or slot factorial.

Coefficients average over omitted factors. A two-way effect is the raw
difference in differences, twice the diagonal-vs-crossed *mean* contrast.
The same product multiplicities and re-estimated thresholds are used for
every cell, including the rows which had previously been generated.
"""
from __future__ import annotations

import argparse
from itertools import product, combinations
import json
from pathlib import Path
import numpy as np

from .config import digest
from .inc_account import table
from .inc_stats import bootstrap, read, results
from .runlog import write_json


def effects(by, names):
    assert set(by)==set(product((0,1),repeat=len(names)))
    for i in range(1,len(names)+1):
        for ids in combinations(range(len(names)),i):
            delta = sum(np.prod([2*k[j]-1 for j in ids])*v for k,v in by.items())
            yield "".join(names[j] for j in ids),delta / 2**(len(names)-len(ids))


def run(cases, out, factors, arms, draws=4000, seed=42, split_ids=None):
    path = cases.with_name("audit.json")
    meta = json.loads(path.read_bytes())
    assert meta["sha"]["cases.csv"]==digest(cases)
    assert len(set(factors))==len(factors) and 2<=len(factors)<=3 and out.suffix==".csv"
    grid = list(product((0,1), repeat=len(factors)))
    assert len(set(arms))==len(arms)==len(grid)
    data = read(cases,arms)
    assert set(data)==set(arms)
    pids = sorted(data[arms[0]])
    for arm, rows in data.items():
        assert sorted(rows)==pids
        for k in ("product","camera","bin","code"):
            assert all(rows[i][k]==data[arms[0]][i][k] for i in pids)
    products,g = np.unique([data[arms[0]][pid]["product"] for pid in pids],return_inverse=True)
    assert len(products)==18
    w = bootstrap(len(products),draws,seed)
    batches = None
    if split_ids:
        batches = {}
        for split in split_ids:
            for i in json.loads(split.read_bytes()):
                assert i not in batches
                batches[i] = split.stem
        assert set(batches)==set(pids)
    stats = {k:results(data[arm],pids,g,w,batches=batches) for k,arm in zip(grid,arms)}
    rows = []
    shared = set.intersection(*(set(x[0]) for x in stats.values()))
    for key in sorted(shared):
        if key in ("coverage", "type_E_control", "location_E_control"):
            continue
        assert len({t[2][key] for t in stats.values()})==1
        size=stats[grid[0]][2][key]
        for label, values in effects({k:t[0][key] for k,t in stats.items()},factors):
            lo,hi = np.nanpercentile(values[1:], [2.5,97.5])
            rows.append(dict(metric=key,contrast=label,n=size,value=float(values[0]),lo=float(lo),hi=float(hi),
                             draws=int(np.isfinite(values[1:]).sum())))
    assert not out.exists()
    table(out,rows)
    write_json(out.with_suffix(".json"),dict(reader=digest(__file__),source=digest(path),path=str(cases),
              cases=digest(cases),table=digest(out),factors=factors,arms=arms,seed=seed,draws=draws,
              split_ids={str(f):digest(f) for f in split_ids or ()},
              definition="Signed difference of differences averaged over absent factors. Refit by product."))
    print(len(rows), "factorial summaries")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--factors",required=True)
    parser.add_argument("--arms",nargs="+",required=True)
    parser.add_argument("--split-ids",type=Path,nargs="+")
    run(**vars(parser.parse_args()))
