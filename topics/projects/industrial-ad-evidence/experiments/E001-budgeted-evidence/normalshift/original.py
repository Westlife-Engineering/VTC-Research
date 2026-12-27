"""DINO6a. Score only the disjoint original fit pool plus trainfit reproduction controls."""
import numpy as np
import torch
from common import expired,save,sha
from evidence.verify import groups
from roles.data import load_rgb
from scorecard import parents,read,table
from smalltower.encoder import Small
from smalltower.grid import Memory
from stability.repeat import P,PRODUCTS,original
from vision.analyze import reduce

SIZES=(336,672,896)


@torch.inference_mode()
def main():
    probe,curves=parents()[:2]
    cfg=read(curves)
    model=Small(read(probe)["asset"])
    index={};checks=[]
    for p in P:
        rows,h,g,refs=groups(p)
        fit=original(p)
        assert all(r["official_pool"]=="test" for r in rows[16:] if not r["label"])
        assert all(r["official_pool"]=="train" for r in rows[:16]+refs)
        for key in ("id","group","rgb_sha256","file_sha256"):
            assert len(set(r[key] for r in rows+h+fit+refs))==len(rows+h+fit+refs)
        baseline=read(curves,p+".json")
        assert baseline["ids"]==[r["id"] for r in rows+h]
        ids=[r["id"] for r in refs]
        entry=dict(fit=[r["id"] for r in fit],refs=ids,source=fit[0]["official_pool"],scores={})
        for side in SIZES:
            expired()
            src=read(cfg["index"][p][str(side)],"design.json")
            assert src["probe"]==probe and src["refs"]==ids and src["ids"]==baseline["ids"]
            def feat(r):
                return model.features(load_rgb(r),side,(12,))[12]
            bank=Memory([feat(r) for r in refs],side)
            vals=[]
            for j,r in enumerate([rows[0]]+fit):
                expired()
                x=bank(feat(r),check=j==0)[2].cpu().numpy()
                v=float(reduce(x.max(-1),2))
                vals.append(v)
                checks.append(dict(product=p,side=side,id=r["id"],role=r["role"],score=v,sha=sha(x.tobytes())))
            assert vals[0]==baseline["scores"][f"{side}.half.b12.global.cell2"][0]
            entry["scores"][side]=vals[1:]
            print(p,side,fit[0]["official_pool"],vals[0],flush=True)
            del bank
        index[p]=entry
    table("checks.csv",checks)
    save("summary.json",dict(curves=curves,probe=probe,index=index,controls=18,fit=96,
        side=SIZES,peak_mib=torch.cuda.max_memory_allocated()/2**20))


if __name__=="__main__":
    main()
