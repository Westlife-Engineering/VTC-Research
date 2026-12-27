"""DINO71b. Compare whole-patch spacing at phases zero and half."""
import numpy as np
from common import parent_file,expired,save,OUT
from reexpand.split_cross import draw,BOOT
from scorecard import parents,read,table
from shiftphase.design import MODES,SHIFTS,sources
from shiftphase.geometry import Ordered
from shiftphase.pairs import package,pair,merge,describe,total,coords

SEED=7102
VIEWS={"half":(1,2),"full":(3,4),"one":(5,6),"wide":(7,8),"vertical":(9,10),"pad":(11,12)}
CONTRASTS=(("half","half-pair"),("half-pair","full"),("one-pair","half-pair"),("vertical","vertical-pair"),
           ("pad","pad-pair"),("half","full"))
REPORT=("half","flip","micro","fp","pure","pure_flip","common_flip","rank_half","rank_flip","region")
GROUP=("mode","arm","ruler","view")

def load(z,k,t,cond,side,engine,tiny,neg):
    slot=cond if k else "base"
    pref=f"{k}.{slot}.{t}."
    kind,y,x=SHIFTS[k]
    dy,dx=(y,x) if "Q" in slot else (0,0)
    pt=z[pref+"point"][tiny]
    pos=coords(pt,side,dy,dx)
    area=np.stack([engine(p,side,kind,dy,dx) for p in pt])
    s=z[pref+"score"]
    decision=s>z[pref+"tr"].max()
    np.testing.assert_array_equal(z[pref+"micro"],decision&tiny)
    np.testing.assert_array_equal(z[pref+"fp"],decision&neg)
    return package(s,neg,z[pref+"pure"],decision,pos,area)

def product(p,dev,mode,job,engine):
    side=672 if mode=="672" else 784
    assert [r["id"] for r in dev]==read(job,p+".json")["ids"]
    assert read(job)["engine"]["source"]==engine.meta["source"]
    out=[];arrays={}
    with np.load(parent_file(job,p+".npz")) as z:
        tiny,neg=z["tiny"],~z["pos"]
        for t in ("fit","lock"):
            base=load(z,0,t,"base",side,engine,tiny,neg)
            for arm in ("QR","Q","R"):
                for name,js in VIEWS.items():
                    expired()
                    aa,bb=[load(z,j,t,arm,side,engine,tiny,neg) for j in js]
                    cross=pair(aa,bb,tiny,neg,base)
                    origin=merge([pair(q,base,tiny,neg,base) for q in (aa,bb)])
                    for k in ("flip","gain","loss","half","pure","micro","fp","region"):
                        field="overlap" if k=="region" else k
                        gold=np.mean([z[f"{j}.{arm}.{t}."+field].sum() for j in js])
                        np.testing.assert_allclose(origin[k].sum(),gold,atol=1.e-9)
                    for view,x in ((name,origin),(name+"-pair",cross)):
                        row=dict(product=p,mode=mode,arm=arm,ruler=t,view=view,tiny=tiny.sum(),
                                 **describe(x,tiny.sum()))
                        out.append(row)
                        v=[]
                        for k in REPORT:
                            col=x[k]
                            if len(col)==tiny.sum():
                                full=np.zeros(len(dev))
                                full[tiny]=col
                                col=full
                            v.append(col)
                        arrays[(mode,arm,t,view)]=np.stack(v,axis=1)
    return out,arrays


def contrasts(a,weights):
    rows=[];parts=[]
    for mode in MODES:
        for arm in ("Q","QR","R"):
            for t in ("fit","lock"):
                def x(name):
                    return a[mode,arm,t,name]
                for left,right in CONTRASTS:
                    rows.append(dict(mode=mode,arm=arm,ruler=t,compare=left+" vs "+right))
                    parts.append(x(left)-x(right))
    for arm in ("Q","QR","R"):
        for t in ("fit","lock"):
            v=lambda m:a[m,arm,t,"half"]-a[m,arm,t,"full"]
            parts.append(v("mean")-v("784"))
            rows.append(dict(mode="mean-784",arm=arm,ruler=t,compare="half vs full"))
    mat=np.stack(parts,axis=1)
    lo,hi=np.percentile((weights@mat.reshape(506,-1)).reshape(BOOT,len(rows),len(REPORT)),[2.5,97.5],axis=0)
    vals=mat.sum(0)
    for i,r in enumerate(rows):
        for j,label in enumerate(REPORT):
            r[label]=vals[i,j]
            r[label+"_lo"]=lo[i,j]
            r[label+"_hi"]=hi[i,j]
    return rows


def main():
    jobs={read(j)["mode"]:j for j in parents()[3:6]}
    assert set(jobs)==set(MODES)
    engine=Ordered()
    out=[]
    values=[];weights=[]
    rng=np.random.default_rng(SEED)
    for p,(rows,_) in sources(parents()[0]).items():
        dev=rows[16:]
        weights.append(draw(rng,dev))
        local={}
        for mode,job in jobs.items():
            data,tmp=product(p,dev,mode,job,engine)
            out.extend(data)
            local.update(tmp)
        values.append(local)
        print(p,len(out),flush=True)
    complete={k:np.concatenate([a[k] for a in values]) for k in values[0]}
    stats=contrasts(complete,np.concatenate(weights,axis=1).astype(float))
    sums=total(out,GROUP)
    table("by.csv",out)
    table("all.csv",sums)
    table("contrast.csv",stats)
    table("qr.csv",[r for r in sums if r["arm"]=="QR"])
    table("products.csv",[r for r in out if r["arm"]=="QR" and r["ruler"]=="fit" and r["view"] in ("half","half-pair","full")])
    save("summary.json",dict(source=jobs,draws=BOOT,seed=SEED,views=VIEWS,engine=engine.meta,
          scope="*-pair compares positive to negative directly. Other rows average their changes against zero.",
          uncertainty="Conditional on products, T16, fitted head, bank and empirical m14 normal pool."))
if __name__=="__main__":
    main()
