"""PY01b. Which order relations survive a common decision boundary?"""
import numpy as np

from common import parent_file, read_jsonl, save
from gaugeqa.read import ARMS, MODES, cells
from scorecard import parents, read, table


def diagnostics(d):
    truth = np.array([[0,0],[1,0],[1,1]],dtype=bool)
    signed = np.where(truth,1,-1)
    assert d.shape[1:]==truth.shape and np.isfinite(d).all()
    raw = d*signed>0
    centered = (d-d.mean((1,2),keepdims=True))*signed>0
    separated = d[:,truth].min(-1)>d[:,~truth].max(-1)
    assert (separated | ~raw.all((1,2))).all()
    assert (separated | ~centered.all((1,2))).all()
    return dict(raw=raw,raw_all=raw.all((1,2)),centered=centered,centered_all=centered.all((1,2)),
                separated=separated)


def main():
    ids = parents()
    prior = read(ids[2])
    assert prior["inputs"][:2]==ids[:2]
    rows = read_jsonl(parent_file(ids[1],"read.jsonl"))
    data = {(m,a):[] for m in MODES for a in ARMS}
    for (cell,r),row in zip(cells(ids[0]),rows,strict=True):
        assert cell==row["cell"] and cell["larger"]==(cell["i"]>cell["j"])
        for a in ARMS:
            lo,sh = [x["scores"] for x in row["arms"][a]["answers"]]
            data[cell["mode"],a].append(lo[0]-lo[1]-sh[0]+sh[1])
    result,changes = [],[]
    for mode in MODES:
        for a in ARMS:
            d = np.array(data[mode,a]).reshape(15,3,2)
            additive = d.mean(2,keepdims=True)+d.mean(1,keepdims=True)-d.mean((1,2),keepdims=True)
            stats = diagnostics(d)
            stats["additive"] = diagnostics(additive)["separated"]
            result.append(dict(mode=mode,arm=a,groups=len(d),cells=d.size,ties=int((d==0).sum()),
                  **{k:int(v.sum()) for k,v in stats.items()},
                  both=int((stats["separated"] & stats["additive"]).sum())))
            if a=="full":
                base = stats
            else:
                for key,s in stats.items():
                    changes.append(dict(mode=mode,metric=key,n=s.size,full=int(base[key].sum()),mean=int(s.sum()),
                            won=int((s & ~base[key]).sum()),lost=int((~s & base[key]).sum())))
    table("boundary.csv",result)
    table("moves.csv",changes)
    save("summary.json",dict(inputs=ids,results=result))


if __name__=="__main__":
    main()
