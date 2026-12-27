"""OV03. Can sign of an image-specific change disagree with its product's mean direction at fixed defect density?"""
import numpy as np

from common import expired,save,sha,parent_file,read_jsonl
from handbook.panel import CHAPTERS
from leanlayout.rules import panel
from locofields.freeze import dump
from multitask.release import BOX,load
from scorecard import parents,read,table
from semanticbudget.layout import MASKS
from semanticbudget.score import overlap

MODES = ("against","together","free")
CRITERION = "largest_min_raw_gap_with_own_positive_v1"


def choice(own,other,touched,frozen,sign):
    x = own[:,None]-own
    y = sign*(other[:,None]-other)
    u = MASKS[:,touched]
    matched = np.all(u[:,None]==u[None,:],axis=-1)
    acceptable = (x>0)&(y>0)
    if frozen:
        acceptable &= matched
    if not acceptable.any():
        return None
    strength = np.minimum(x,y)
    i,j = np.unravel_index(np.where(acceptable,strength,-np.inf).argmax(),x.shape)
    assert (not frozen or matched[i,j]) and min(x[i,j],y[i,j])>0
    return dict(pair=[int(i),int(j)],own=float(x[i,j]),other=float(sign*y[i,j]),
               strength=float(strength[i,j]),eligible=int(acceptable.sum()),locked=bool(matched[i,j]),
               cells=int(touched.sum()),moved=int((MASKS[i]!=MASKS[j]).sum()))


def plan(uid,sid):
    q,t,book,first,d = panel(uid,sid)
    boxes = load("mmad_bbox.json",BOX)
    out = []
    for r,b,v in zip(q,t,d,strict=True):
        expired()
        assert r["ticket"]==b["ticket"]==v["ticket"]
        # A separate set of photographs supplies the common product tendency. Outcomes are never loaded.
        peers = [w["candidate"] for w in d if w["category"]==r["category"] and w["split"]!=r["split"]]
        assert len(peers)==(8 if r["split"]=="pilot" else 4)
        own,other = np.array(v["candidate"]),np.mean(peers,axis=0)
        mass = overlap(boxes[b["uid"]])
        touched = mass>0
        assert touched.sum()>0
        modes = {k:choice(own,other,touched,k!="free",1 if k=="together" else -1) for k in MODES}
        out.append(dict(ticket=r["ticket"],split=r["split"],category=r["category"],cells=int(touched.sum()),
            modes=modes,span=float(np.ptp(own))))
    return q,t,book,out,d


def locked(uid,sid,rid):
    h = read(rid)
    assert h["inputs"][:2]==[uid,sid] and h["criterion"]==CRITERION
    data = plan(uid,sid)
    p = parent_file(rid,"requests.jsonl")
    assert sha(p.read_bytes())==h["requests"] and read_jsonl(p)==data[3]
    return data


def main():
    ids = parents()
    _,_,_,out,_ = plan(*ids[:2])
    fields = []
    for phase in ("pilot","rest","all"):
        for c in ("all",*CHAPTERS):
            group = [r for r in out if phase in (r["split"],"all") and c in ("all",r["category"])]
            for k in MODES:
                rows = [(r,r["modes"][k]) for r in group if r["modes"][k] is not None]
                def avg(tag):
                    return float(np.mean([v[tag] for r,v in rows])) if rows else ""
                fields.append(dict(phase=phase,category=c,policy=k,n=len(group),able=len(rows),
                    both=sum(r["modes"]["together"] is not None and r["modes"]["against"] is not None for r in group),
                    locked=sum(z["locked"] for r,z in rows),cells=avg("cells"),own=avg("own"),other=avg("other"),
                    span=np.mean([z["own"]/r["span"] for r,z in rows]) if rows else "",
                    moves=avg("moved"),strength=avg("strength"),pairs=avg("eligible"),
                    average_cells=np.mean([r["cells"] for r in group])))
    table("coverage.csv",fields)
    save("summary.json",dict(inputs=ids,criterion=CRITERION,n=len(out),requests=dump("requests",out)))


if __name__=="__main__":
    main()
