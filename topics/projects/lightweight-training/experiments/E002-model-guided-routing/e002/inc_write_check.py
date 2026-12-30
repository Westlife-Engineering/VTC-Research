"""V5. Verify all four-factor writes and recover their physical donors and answers."""
import argparse
from pathlib import Path
import shlex
import sys

from . import inc_write as w, inc_recipient_check as c
from .config import digest
from .inc_account import table
from .inc_fuse import require
from .runlog import write_json


def normalize(outputs,parsers,doses,graph):
    for rows in (outputs,parsers,doses):
        for z in rows:
            z["arm"] = w.BITS[z["arm"]]
    pairs = {z["pair_id"] for z in outputs}
    same = {i:int(graph[i,"R1"][0]["placebo"]==graph[i,"R2"][0]["placebo"]) for i in pairs}
    for z in outputs:
        z["same_p"] = same[z["pair_id"]]
    return sum(same.values())


def cross_check(records,same,field,measurements):
    # For same P, the U and the donor windows are identical. Compare only U
    # hashes. Non-U digests may include two different reference images.
    seen = {}
    for z in records:
        if z["pair_id"] not in same:
            continue
        key = tuple(z[k] for k in ("model","pair_id","view_id","region",field))
        capture = tuple(z[k] for k in measurements)
        values = seen.setdefault(key,{})
        require(z["support"] not in values,"duplicate U")
        values[z["support"]] = capture
    require(all(set(v)=={"R1","R2"} and v["R1"]==v["R2"] for v in seen.values()),"same P U changed")
    return len(seen)


def save(root,stage,out):
    require(__debug__ and stage=="write01" and out==root/"summary/write" and not out.exists(),"fresh V5")
    study = w.Writes()
    proof,total,outputs,parsers,doses = c.audit(root,stage,study)
    n = normalize(outputs,parsers,doses,w.base.design.index(root))
    require(n==227 and len(outputs)==44928 and len(doses)==89856 and len(parsers)==256
            and len(study.stages)==101088,"V5 coverage")
    same = {z["pair_id"] for z in outputs if z["same_p"]}
    common = ("rows","changed_rows","median_abs")
    check = dict(stages=cross_check(study.stages,same,"tap",(*common,"x","y","mean_abs")),
                 outputs=cross_check(doses,same,"arm",(*common,"sha","A")))
    require(check==dict(stages=n*8*18,outputs=n*8*16),"same P sample")
    out.mkdir()
    for k,rows in (("cases",outputs),("parsers",parsers),("stages",study.stages),("doses",doses)):
        table(out/(k+".csv"),rows)
    write_json(out/"audit.json",dict(command=shlex.join(sys.orig_argv),root=str(root),manifest=w.base.X_MANIFEST,
        stage=stage,n=351,same_p=check,counts=dict(total),inputs=proof,module=digest(__file__),
        modules={str(m.__file__):digest(m.__file__) for m in
                 (w,w.vi,w.base,c,c.prior,c.iso,c.b8,c.gain,c.c,w.base.design,w.base.vision)},
        sha={p.name:digest(p) for p in out.glob("*.csv")},
        scope="V5, S9 X. Bits 8,16,24,32 denote the original projected global writes into U from "
              "the sealed (0) or order-matched open (1) run. Outside U all follow the sealed path. "
              "The four donors were collected from two complete non-hybrid runs. Normal 576, binary U, "
              "no comparison rows, original coordinates. A is mean absolute change from 0000."))
    print(out,len(outputs),dict(total))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",required=True,type=Path)
    p.add_argument("--stage",default="write01")
    p.add_argument("--out",required=True,type=Path)
    save(**vars(p.parse_args()))
