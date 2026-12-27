"""Audited tables shared by score-only runs. These summaries are development-only."""
import csv
import json
import numpy as np
from common import OUT, cutoff, parent_file, save


def parents():
    return json.loads((OUT/"config.json").read_text())["parent_run_ids"]


def read(run, name="summary.json"):
    return json.loads(parent_file(run,name).read_bytes())


def table(name,rows):
    assert rows and name.endswith(".csv")
    fields=list(dict.fromkeys(key for row in rows for key in row))
    with (OUT/name).open("x",newline="") as f:
        w=csv.DictWriter(f,fieldnames=fields,lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def metric(task,split,arm,name,value,unit,source):
    return dict(task=task,split=split,arm=arm,name=name,value=float(value),unit=unit,
                source=source+"#"+arm)


def roc_weights(scores,negative):
    """Expected decision at 5% empirical FPR. Interpolate ties among *all* groups.

    The operating point uses evaluation negatives and is a retrospective diagnostic,
    not a threshold one could apply to the next image.
    """
    z=np.asarray(scores,dtype=float)
    neg=z[negative]
    cut=cutoff(neg)
    frac=(.05*len(neg)-(neg>cut).sum())/(neg==cut).sum()
    assert -1e-9<=frac<=1+1e-9
    w=(z>cut).astype(float)+np.clip(frac,0,1)*(z==cut)
    assert abs(w[negative].mean()-.05)<1e-9
    return w


def dump_metrics(items):
    save("report-metrics.json",items)
