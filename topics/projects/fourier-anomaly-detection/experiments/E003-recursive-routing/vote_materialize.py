"""D100r. Recover per-reference votes before appending labels to any scoring task."""
from pathlib import Path
import sys

import numpy as np
import action_matrix as am
import donor_vote as dv
import paired
import study as st


def config(name="D100r"):
    return dict(name=name,program="vote_materialize.py",kind="analysis",
                parents=list(dv.PARENTS),pred=[],samples=["support","A","calibration"],
                outputs=["summary.json","signals.npz","audit.json"],seed=42,
                code=["donor_vote.py","test_donor_vote.py","DONOR_VOTE.md","map_store.py",
                      "action_matrix.py","paired.py"], decision="records/R100.md",
                reserve_bytes=50_000_000, columns=list(dv.FIELDS))


def main(path):
    state=st.get(path)
    assert state["config"]==config(state["name"])
    rows,data=am.reload()
    results,audit=dv.build(state,rows,data)
    folder=path.parent/"out"
    folder.mkdir()
    assert tuple(results)==dv.FIELDS
    x=np.column_stack(list(results.values()))
    assert x.shape==(12221,len(dv.FIELDS)) and np.isfinite(x).all()
    assert x.dtype==np.float64 and np.all(x>=0)
    for ds,prod,ai,ci in am.grouped(rows):
        meta=audit["products"][ds+"/"+prod]
        ix=np.concatenate([ai,ci])
        n=meta["n"]
        for k in dv.FIELDS:
            bound = n*(n-1) if k!="vote16_n8" else 56
            if k in ("mean16","nearest16"):
                assert results[k][ix].max()<=2
            else:
                v=results[k][ix]
                assert v.max()<=bound and (v==v.astype(int)).all()
    np.savez(folder/"signals.npz",ids=data["ids"],columns=np.asarray(dv.FIELDS),x=x)
    paired.write(folder/"audit.json",audit)
    paired.write(folder/"summary.json",dict(checks=["d8","d16"],products=len(audit["products"]),
                 roles=audit["roles"],columns=list(results),signals=st.sha(folder/"signals.npz"),
                 witness=st.sha(folder/"audit.json")))
    print("roles",audit["roles"],"taps and donors checked",len(audit["products"]))


if __name__=="__main__":
    main(Path(sys.argv[1]))
