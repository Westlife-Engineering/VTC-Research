"""V4. Verify natural parents, V2 doses, physical intervention and binary responses."""
import argparse
from collections import defaultdict
from pathlib import Path
import shlex
import sys

import numpy as np

from . import inc_magnitude as w, inc_recipient_check as c
from .config import digest
from .inc_account import table
from .inc_fuse import require
from .runlog import write_json


def summarize(doses):
    groups = defaultdict(list)
    for z in doses:
        groups[z["model"],z["support"],z["region"],z["arm"],z["role"]].append(z)
    for (m,s,g,a,r),records in sorted(groups.items()):
        require(len(records)==351,"dose coverage")
        row = dict(model=m,support=s,region=g,arm=a,role=r,n=len(records))
        fields = [k for k in records[0] if k not in
                  ("model","support","region","arm","role","pair_id","view_id","product","sha")]
        for k in fields:
            x = np.array([z[k] for z in records],float)
            require(np.isfinite(x).all(),"invalid dose summary")
            row.update({k:float(x.mean()),k+"_min":float(x.min()),k+"_max":float(x.max())})
        row.update(same_open=sum(z["changed_rows"]==0 for z in records),
                   same_closed=sum(z["changed_x_rows"]==0 for z in records))
        yield row


def save(root,stage,out):
    require(__debug__ and stage=="magnitude01" and out==root/"summary/magnitude" and not out.exists(),"fresh V4")
    study = w.Magnitude(root)
    proof,total,outputs,parsers,doses = c.audit(root,stage,study)
    summary = list(summarize(doses))
    require(len(outputs)==16848 and len(doses)==33696 and len(summary)==96,"V4 coverage")
    out.mkdir()
    for k,rows in (("cases",outputs),("parsers",parsers),("geometry",summary),("doses",doses)):
        table(out/(k+".csv"),rows)
    write_json(out/"audit.json",dict(command=shlex.join(sys.orig_argv),root=str(root),manifest=w.base.X_MANIFEST,
        stage=stage,n=351,counts=dict(total),inputs=proof,module=digest(__file__),
        modules={str(m.__file__):digest(m.__file__) for m in
                 (w,w.base,w.op,w.v,c,c.prior,c.iso,c.b8,c.gain,c.c,w.base.design,w.base.vision)},
        sha={p.name:digest(p) for p in out.glob("*.csv")},
        scope="V4, S9 X. In each region x closed, r open, h true contraction by pair, b blind, "
              "f same fixed contraction across pairs and both models, d fixed-dose blind. "
              "Only the full U and 576 normal rows are read. No comparison rows. Both real and "
              "blind arms start at the same open endpoint. A is the mean absolute change from x. "
              "dose2 is the realized squared distance from r. Offline analysis only."))
    print(out,len(outputs),dict(total))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",required=True,type=Path)
    p.add_argument("--stage",default="magnitude01")
    p.add_argument("--out",required=True,type=Path)
    save(**vars(p.parse_args()))
