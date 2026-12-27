"""D59b. T16 and per-item changes on 49 paired phase choices."""
import numpy as np
from common import OUT,expired,parent_file,save
from contrast.score import P
from lattice.keys import MODES,SHIFT,BLOCK
from lattice.phase import setup,movement,ARMS,MAIN
from mapfusion.subpixel import SUB
from reexpand.dense import head,centers
from reexpand.robust import quality_at
from reviewpath.cpu import Review
from scale.score import alerts
from scorecard import parents,read,table


HEADS=("median","zero","VH")
ROWS=("all",)+MODES
FIELDS=MAIN+("win","either_change","fp_oldcut","half_oldcut","old_alarm","old_pos","common","only_new","only_old",
             "gain","loss","touch","cover_pure","micro_oldcut","first_change","half512","twocircle")


def load_evidence(p,arm,source):
    key=ARMS[arm]
    with np.load(parent_file(source,p+".npz")) as f:
        if arm=="anchor":
            data={a:f[key+"."+a][None] for a in ("score","ix","near","third")}
        else:
            data={a:f[a] for a in ("score","ix","near","third","weights")}
    return data


def measure(p,arm,job,old,engine):
    cfg=read(job)
    actual=cfg["job"] if arm!="anchor" else job
    n=48 if arm=="anchor" else 56
    rows,h,g,refs,tiny,truth,labels=setup(p)
    truth={i:v for i,v in truth.items() if tiny[i]}
    labels=labels[n]
    y=np.asarray([v["label"] for v in rows[16:]],bool)
    sel=slice(16,len(rows))
    ids=[v["id"] for v in rows+h]
    meta=read(job,p+".json")
    assert ids==meta["ids"] and [v["id"] for v in refs]==meta["refs"]
    model=head(cfg["fit"],p)
    source=load_evidence(p,arm,job)
    with np.load(parent_file(actual,p+".npz")) as f:
        prior=f[ARMS[arm]+".point"]
    with np.load(parent_file(old,p+".npz")) as f:
        check=f[arm+".data"]
    outputs=[];cache={};records=[];points=[]
    ix0=source["ix"][0].astype(int)
    s0=source["score"][0]
    original=s0[sel]>s0[:16].max()
    base={}
    for j,s in enumerate(source["score"]):
        expired()
        ix=source["ix"][j].astype(int)
        near=source["near"][j]
        t=source["third"][source["weights"][j]] if "weights" in source else source["third"][j]
        assert t.shape==(len(ids),2,384)
        loc=movement(near,ix,s,n)
        loc["VH"]=centers((near.astype(float)-s[:16].mean())/s[:16].std(),ix,t,n,model)
        if not j:
            np.testing.assert_array_equal(prior,loc["VH"])
        points.append(np.stack(list(loc.values())))
        alarm=s[sel]>s[:16].max()
        oldcut=s[sel]>s0[:16].max()
        win=np.zeros(len(tiny))
        win[g["ix"]-16]=s[g["ix"]]>s[len(rows):]
        m=alerts(s[sel,None]>s[sel][~y],14)*tiny/(len(P)*tiny.sum())
        hit=labels[np.arange(len(tiny))[:,None],ix[sel]]>0
        phase=(j-1)%BLOCK if j else -1
        mode=MODES[(j-1)//BLOCK] if j else "all"
        group=[]
        for a,hd in enumerate(HEADS):
            q,c=quality_at(truth,loc[hd][sel],n*SUB,tiny,engine,cache)
            pure=q[:,1,1]
            ref=base.setdefault(hd,pure)
            curr=alarm*pure;prev=original*ref
            vals=np.stack((y&alarm,(~y)&alarm,tiny&alarm,curr,alarm*q[:,1,2]/213,pure,hit[:,0],hit.any(1),
                   m,m*pure,win,(ix[sel]!=ix0[sel]).any(1),(~y)&oldcut,pure*oldcut,
                   original*pure,alarm*ref,(original&alarm)*(pure-ref),(alarm&~original)*pure,(original&~alarm)*ref,
                   curr*(1-prev),prev*(1-curr),alarm*q[:,1,0],q[:,1,2]/213,tiny&oldcut,
                   ix[sel,0]!=ix0[sel,0],alarm*q[:,0,1],alarm*c[:,1,1]),1)
            np.testing.assert_array_equal(curr-prev,vals[:,16]+vals[:,17]-vals[:,18])
            if j<len(check) and hd!="VH":
                np.testing.assert_array_equal(vals[:,:len(MAIN)],check[j,a])
            stats=dict(zip(FIELDS,vals.sum(0),strict=True))
            records.append(dict(product=p,arm=arm,mode=mode,phase=phase,head=hd,threshold=max(s[:16]),**stats))
            group.append(vals)
        outputs.append(np.stack(group))
    print(p,arm,len(cache),flush=True)
    return records,np.stack(outputs),np.stack(points),ids[16:len(rows)]


def main():
    job=parents()[0]
    cfg=read(job)
    arm=cfg["arm"]
    old=cfg["before"]
    assert cfg["modes"]==list(MODES) and cfg["shift"]==SHIFT
    jobs={arm:job}
    if arm=="native":
        jobs["anchor"]=cfg["job"]
    engine=Review()
    by=[]
    for p in P:
        record={}
        for k,source in jobs.items():
            v,record[k],record[k+".points"],ids=measure(p,k,source,old,engine)
            by.extend(v)
        save(p+".json",dict(ids=ids))
        np.savez_compressed(OUT/(p+".npz"),**record)
    table("by.csv",by)
    save("summary.json",dict(job=job,before=old,arms=list(jobs),fields=FIELDS,rows=ROWS,heads=HEADS,engine=engine.meta))


if __name__=="__main__":
    main()
