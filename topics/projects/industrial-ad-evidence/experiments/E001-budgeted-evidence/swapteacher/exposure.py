"""D51b. Post hoc only. Compare natural and synthetic footprint exposure."""
import numpy as np
from common import expired, parent_file, save
from contrast.score import P
from evidence.verify import groups,mask_cells
from reexpand.propose import NAMES
from scorecard import parents,read,table
from structuretest.policies import selections
from swapteacher.check import rows
from swapteacher.run import R


def report(p,source,counts,score,half,alert):
    size=counts.sum(1)
    assert np.all(size>0)
    rank=np.argsort(np.argsort(-score,axis=1,kind="stable"),axis=1)
    def total(k):
        return (counts*(rank<k)).sum(1)
    anchor=total(66)
    kept=total(98)
    reachable=total(130)
    mass=np.where((rank>=66)&(rank<130),counts,-1)
    largest=mass.max(1)
    best=np.where(mass==largest[:,None],rank,9999).min(1)
    assert len(half)==len(alert)==len(counts)
    rec=[]
    for i in range(len(size)):
        rec.append(dict(product=p,domain=source,area=int(size[i]),alert=int(alert[i]),half=int(half[i]),
            joint=int(alert[i] and half[i]),eligible=int(reachable[i]>anchor[i]),
            top=int(anchor[i]>0),excluded=int(reachable[i]>kept[i]),tail=int(reachable[i]<size[i]),
            inside=int(largest[i]>0 and best[i]<98),outside=int(largest[i]>0 and best[i]>=98),
            original_any=int(kept[i]>0),original_half=int(2*kept[i]>=size[i]),
            gain_half=int(2*kept[i]<size[i]<=2*reachable[i]),
            primary=int(anchor[i]*2>=size[i]),exhaust=int(reachable[i]*2<size[i]),
            top_mass=anchor[i]/size[i],kept_mass=kept[i]/size[i],band_mass=(reachable[i]-anchor[i])/size[i],
            add_mass=(reachable[i]-kept[i])/size[i],tail_mass=1-reachable[i]/size[i]))
    return rec


def product(p,depth,raw,scored,job):
    expired()
    allrows,h,g,ref=groups(p)
    tiny=g["pos"][g["tiny"][g["pos"]]]
    ids=[r["id"] for r in allrows+h]
    refs=[r["id"] for r in ref]
    assert read(depth,p+".json")["ids"]==refs+ids and read(depth)["depth"]==3
    assert read(scored,p+".json")==read(raw,p+".json")==dict(ids=ids,refs=refs)
    u=np.load(parent_file(depth,p+".npy"))[8:,NAMES.index("aligned")]
    with np.load(parent_file(raw,p+".npz")) as f:
        m=selections(f[R.name+".kept"],98)
        np.testing.assert_array_equal(m,np.argsort(np.argsort(-u,axis=1,kind="stable"),axis=1)<98)
    with np.load(parent_file(scored,p+".npz")) as z:
        s=z[R.name+".s"]
        half=z[R.name+".quality"][tiny-16,1,1,1]
    real=report(p,"real",mask_cells([allrows[i] for i in tiny],28),u[tiny],half,s[tiny]>max(s[:16]))
    cfg=read(job)
    assert cfg["product"]==p and max(s[:16])==cfg["norm"][2]
    # Synthetic masks were previously audited and sums for each rank partition
    # follow exactly from the footprint under aligned and saturated layouts.
    edited=rows(job,"edits")
    obs={(int(r["index"]),r["arm"]):r for r in rows(job,"scores")}
    bins=[]
    for i,d in enumerate(edited):
        total=int(d["changed"])
        orig=obs[i,"aligned"]
        included=int(obs[i,"include"]["protected"])
        top=int(obs[i,"remove"]["protected"])
        kept=int(orig["protected"])
        assert included-top==int(d["footprint"])
        bins.append((top,kept-top,included-kept,total-included))
    # Synthetic inside/outside use actual highest-mass eligible cell from metadata.
    masks=np.zeros((len(bins),784),int)
    masks[:,[0,66,98,130]]=np.asarray(bins)
    events=report(p,"synthetic",masks,np.broadcast_to(-np.arange(784,dtype=float),masks.shape),
        [2*int(obs[i,"aligned"]["hits"])>=int(d["changed"]) for i,d in enumerate(edited)],
        [float(obs[i,"aligned"]["score"])>cfg["norm"][2] for i in range(len(edited))])
    for v,d in zip(events,edited,strict=True):
        v["inside"]=int(0<int(d["rank"])<=98)
        v["outside"]=int(int(d["rank"])>98)
        assert v["eligible"]==v["inside"]+v["outside"]
    return real+events


def main():
    depth,raw,scored,*jobs=parents()[:9]
    data=[d for p,j in zip(P,jobs,strict=True) for d in product(p,depth,raw,scored,j)]
    groups_=[]
    for domain in ("real","synthetic"):
        eligible=[v for v in data if v["domain"]==domain]
        for name,pred in [("all",lambda v:True),("miss",lambda v:not v["alert"]),
                ("local_fail",lambda v:v["alert"] and not v["half"]),("joint_fail",lambda v:not v["joint"]),
                ("joint_pass",lambda v:v["joint"]),("eligible",lambda v:v["eligible"]),
                ("excluded",lambda v:v["excluded"]),("area_lt128",lambda v:v["area"]<128),
                ("area_128_639",lambda v:128<=v["area"]<640),("area_ge640",lambda v:v["area"]>=640)]:
            for p in ("all",*P):
                x=[v for v in eligible if (p=="all" or v["product"]==p) and pred(v)]
                if not x:
                    continue
                r=dict(domain=domain,group=name,product=p,n=len(x))
                for k in x[0]:
                    if k in r:
                        continue
                    z=[v[k] for v in x]
                    r[k]=np.mean(z) if k.endswith("mass") or k=="area" else sum(z)
                assert r["inside"]+r["outside"]==r["eligible"]
                groups_.append(r)
    table("by.csv",groups_)
    table("overall.csv",[v for v in groups_ if v["product"]=="all"])
    save("summary.json",dict(depth=depth,raw=raw,scored=scored,synthetic=jobs,
             denominator="per natural tiny item or per edited image. Same underlying fit can recur.",
             scope="Descriptive exposure only. No threshold or teacher fitting."))


if __name__=="__main__":
    main()
