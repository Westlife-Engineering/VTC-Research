"""C13c. Cross fixed centres with fixed shapes. Conditional permutations within product."""
import csv
import numpy as np
from common import PRODUCTS,EXPAND,save,expired,parent_file,read_jsonl,product_rows
from scorecard import read,table,metric,parents,dump_metrics
from evidence.verify import mask_pixels
from semanticpair.box import TRANSPOSE
from semanticpair.score_box import touch,P

R=4096
EXTRA=("raw_square","raw_dynamic","peak_square","peak_dynamic")


def permutation(f,p,conditional,seed):
    rng=np.random.default_rng(seed)
    out=np.tile(f,(R,1))
    for name in P:
        keep=(p==name)
        if conditional:
            keep&=f!=0
        ix=np.flatnonzero(keep)
        values=f[ix][np.argsort(rng.random((R,len(ix))),axis=1)]
        assert np.array_equal(np.sort(values[0]),np.sort(f[ix]))
        out[:,ix]=values
    if conditional:
        assert np.all((out==0)==(f==0))
    return out


def bounds(d):
    return np.quantile(d,[.025,.975]).tolist()


def draw(y,shape,ids,offset):
    return y[ids,offset+shape[:,ids]]


def panel(meta,y):
    f=np.array([m["k"] for m in meta])
    p=np.array([m["product"] for m in meta])
    interior=np.array([m["interior"] for m in meta])
    tiny=np.array([m["tiny"] for m in meta])
    labelled=np.array([m["label"] for m in meta])
    n=len(p)
    assert y.shape==(n,6+len(EXTRA))
    arms={arm:y[:,i] for i,arm in enumerate(("QS","QW","QTall","AS","AW","ATall",*EXTRA))}
    for centre,start in (("Q",0),("A",3)):
        arms[centre+"D"]=y[np.arange(n),start+f]
        arms[centre+"T"]=y[np.arange(n),start+np.array(TRANSPOSE)[f]]
    total=[]
    effects=[]
    shuffled=[]
    draws={name:permutation(f,p,flag,31313+int(flag)) for name,flag in (("shape",False),("direction",True))}
    unchanged=(f==0)
    for arm in ("QD","AS","AD"):
        assert np.array_equal(arms[arm][unchanged],arms["QS"][unchanged])
    for pool,take in (("all",labelled),("tiny",tiny),("large",labelled&~tiny)):
        for group,ok in (("all",True),("long",~unchanged),("fixed",unchanged),
                         ("long_interior",interior&~unchanged),("long_shift",~interior&~unchanged)):
            ids=np.flatnonzero(take&ok)
            if not len(ids):
                continue
            a=dict(pool=pool,group=group,n=len(ids))
            rng=np.random.default_rng(73131)
            boot=np.hstack([rng.choice(ids[p[ids]==name],(R,int((p[ids]==name).sum())))
                   for name in P if (p[ids]==name).any()])
            for code,u in arms.items():
                z=u[ids]
                total.append(dict(**a,arm=code,cover=z.mean(),half=int((z>.5).sum()),full=int((z==1).sum()),
                                  hit=int((z>0).sum())))
            for arm,base in (("AD","QS"),("AD","AS"),("QD","QS"),("AD","QD"),("AS","QS"),
                             ("AD","AT"),("QD","QT"),("AD","raw_dynamic"),("QS","raw_square"),
                             ("raw_dynamic","raw_square"),("AD","peak_dynamic")):
                u,v=arms[arm],arms[base]
                d=u-v
                half=(u>.5).astype(int)-(v>.5)
                lo,hi=bounds(d[boot].mean(1))
                hl,hh=bounds(half[boot].sum(1))
                effects.append(dict(**a,arm=arm,base=base,delta=d[ids].mean(),up=int((d[ids]>0).sum()),
                    down=int((d[ids]<0).sum()),lo=lo,hi=hi,half_gain=int((half[ids]>0).sum()),
                    half_loss=int((half[ids]<0).sum()),half_lo=hl,half_hi=hh))
            for name,k in draws.items():
                for anchor,start in (("Q",0),("A",3)):
                    actual=arms[anchor+"D"][ids]
                    guess=draw(y,k,ids,start)
                    d=guess.mean(1)
                    h=(guess>.5).sum(1)
                    lo,hi=bounds(d)
                    hl,hh=bounds(h)
                    shuffled.append(dict(**a,centre=anchor,shuffle=name,observed=actual.mean(),mean=d.mean(),
                        lo=lo,hi=hi,ge=int((d>=actual.mean()-1.e-12).sum()),half=int((actual>.5).sum()),
                        half_mean=h.mean(),half_lo=hl,half_hi=hh))
    return total,effects,shuffled,arms


def main():
    source,old=parents()[:2]
    rows=read_jsonl(parent_file(source,"predictions.jsonl"))
    with parent_file(old,"coverage.csv").open() as f:
        base={r["id"]:r for r in csv.DictReader(f)}
    source_ids={r["id"] for r in rows}
    settings=read(source)
    assert settings["run"]==read(old)["run"] and len(base)==275 and len(source_ids)==len(rows)==506
    dev={r["id"]:r for p in P for r in product_rows(p,"manifest" if p in PRODUCTS else "extension",("dev",))["dev"]}
    assert source_ids==set(dev)
    y=[]
    info=[]
    for row in rows:
        r=dev[row["id"]]
        assert r["product"]==row["product"]
        coords=np.array(row["centres"]["Q"]+row["centres"]["A"]+[row["extra"][k] for k in EXTRA])
        assert coords.min()>=0 and coords.max()<=1024 and np.all(np.prod(coords[:,2:]-coords[:,:2],1)==21316)
        vals=np.zeros(len(coords))
        i=row["k"]
        if r["label"]:
            xy=mask_pixels(r["mask_path"],r["mask_sha256"])
            vals=touch(xy,coords)/float(len(xy[0]))
            u=base.pop(row["id"])
            assert vals[0]==float(u["free20.square"]) and vals[3+i]==float(u["free20.dynamic"])
            assert vals[-1]==float(u["b20.peak.dynamic"]) and vals[-2]==float(u["b20.peak.square"])
        info.append(dict(id=row["id"],product=r["product"],label=bool(r["label"]),tiny=bool(r["tiny"]),
                         k=i,interior=row["interior"]))
        y.append(vals)
    assert not base
    totals,effects,null,arms=panel(info,np.array(y))
    table("panel.csv",totals)
    table("effects.csv",effects)
    table("shuffle.csv",null)
    table("items.csv",[dict(**r,**{k:x[i] for k,x in arms.items()}) for i,r in enumerate(info) if r["label"]])
    main=[r for r in totals if r["pool"]==r["group"]=="all"]
    dump_metrics([metric("C13c","dev",r["arm"],"coverage",r["cover"],"fraction","panel.csv") for r in main])
    save("summary.json",dict(source=source,prior=old,n=275,draws=R,main=main,
         groups="fixed is square unchanged and centre unchanged. Same shape between Q and A means QS vs AS or QD vs AD."))
if __name__=="__main__":
    main()
