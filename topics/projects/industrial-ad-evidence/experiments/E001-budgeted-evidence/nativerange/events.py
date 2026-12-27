"""D53c. Recover item-wise expected alarms under matched finite normal draws."""
import numpy as np
from common import OUT,expired,parent_file,save
from contrast.score import P
from evidence.verify import groups
from mapfusion.subpixel import SUB
from nativerange.live import paths
from nativerange.dense import TARGET
from productmix.upper import load_csv
from reexpand.robust import quality_at
from reexpand.service import truth
from reservoir.guard import targets
from reviewpath.cpu import Review
from scale.score import alerts
from scorecard import parents,read,table
from validationcost.law import ranklaw,joint

RAWS=("micro","fp","tp","half","hit","cover","pure","half512","circle","all_half","ends","m14","m14_half",
      "macro_micro","macro_half","macro_fp")
FLIPS=("micro","fp","tp","half")
PAIR=("common_half","left_half","right_half")+tuple(k+"_"+way for k in FLIPS for way in ("up","down"))
OUTCOMES=RAWS+PAIR
RULES=("T16","R30","R30c")


def effects(a,b,q,v,y,tiny,rule):
    # Shape (dev items, outputs). The left arm is always compressed B11.
    x,z,t=a
    u,l,r=b
    n=len(y)
    if rule=="T16":
        alert=(x>t).astype(float)
        comp=(u>r).astype(float)
        share=alert*comp
    else:
        rank=2 if rule=="R30" else 1
        az,p=ranklaw(z,30,rank)
        al,w=ranklaw(l,30,rank)
        left,right=x[:,None]>az,u[:,None]>al
        alert=left@p
        comp=right@w
        share=((left@joint(z,l,30,rank))*right).sum(1)
    assert np.all(share<=np.minimum(alert,comp)+1.e-10)
    take=q[0][:,1,1]
    other=v[0][:,1,1]
    m14=alerts(u[:,None]>u[~y],14)*tiny
    values=dict(micro=tiny*comp,fp=(~y)*comp,tp=y*comp,half=other*comp,
       hit=v[0][:,1,0]*comp,cover=v[0][:,1,2]*comp/213,pure=other,half512=v[0][:,0,1]*comp,
       circle=v[1][:,1,1]*comp,all_half=v[0][:,1,3]*comp,ends=v[0][:,1,7]*comp,
       m14=m14/(len(P)*tiny.sum()),m14_half=m14*other/(len(P)*tiny.sum()),
       macro_micro=tiny*comp/(len(P)*tiny.sum()),macro_half=other*comp/(len(P)*tiny.sum()),
       macro_fp=(~y)*comp/(len(P)*(~y).sum()),common_half=share*(take-other),
       left_half=(alert-share)*take,right_half=(comp-share)*other)
    for k,(s,h) in dict(micro=(tiny,tiny),fp=(~y,~y),tp=(y,y),half=(take,other)).items():
        values[k+"_up"]=alert*s-share*s*h
        values[k+"_down"]=comp*h-share*s*h
        np.testing.assert_allclose(values[k+"_up"]-values[k+"_down"],alert*s-comp*h,atol=1e-12,rtol=0)
    np.testing.assert_allclose(values["common_half"]+values["left_half"]-values["right_half"],
                               alert*take-comp*other,atol=1e-12,rtol=0)
    out=np.stack([values[k] for k in OUTCOMES],axis=1)
    assert out.shape==(n,len(OUTCOMES)) and np.isfinite(out).all()
    return out


def observations(p,sources,choices,old,engine):
    rows,h,_,refs=groups(p)
    batch=rows+h
    ids=[r["id"] for r in batch]
    truth0=truth(p,choices,ids,[r["id"] for r in refs])
    selected=slice(16,len(rows))
    y=np.array([r["label"] for r in rows[16:]],bool)
    tiny=np.array([r["tiny"] for r in rows[16:]],bool)
    masks=targets(rows[16:])
    native={}
    members=None
    for job in sources[:5]:
        cfg=read(job,p+".json")
        assert cfg["ids"]==ids and cfg["refs"]==[r["id"] for r in refs]
        members=cfg["members"] if members is None else members
        assert cfg["members"]==members and len(set(members))==64
        native[job]=dict(np.load(parent_file(job,p+".npz")))
    data=[]
    counts=[]
    cache={}
    for fold,job in enumerate(old):
        expired()
        x=read(job,p+".json")
        k=8*fold
        assert read(job)["fold"]==fold
        assert x["ids"]==ids and x["refs"]==members[k:k+8] and x["rest"]==members[:k]+members[k+8:]
        src=read(job)["job"]
        scores={};quality={}
        with np.load(parent_file(job,p+".npz")) as checked,np.load(parent_file(src,p+".npz")) as raw:
            for r,source in choices.items():
                name=r.name
                if r.side==784:
                    s=checked[name+".s"]
                    point=raw[name+".point"][:len(ids)]
                    ix=raw[name+".ix"][:len(ids)]
                    q=checked[name+".q"],checked[name+".circle"]
                else:
                    z=native[source]
                    base=f"f{fold}.{name}."
                    s,point,ix=[z[base+a] for a in ("s","point","ix")]
                    q=quality_at(masks,point[selected],r.side//14*SUB,tiny,engine,cache)
                    if name+".s" in checked:
                        np.testing.assert_array_equal(s,checked[name+".s"])
                        np.testing.assert_array_equal(q[0],checked[name+".q"])
                if fold==0:
                    for a,b in zip((s[:len(ids)],ix,point),truth0[name][:3],strict=True):
                        np.testing.assert_array_equal(a,b)
                assert s.shape==(len(ids)+56,)
                scores[name]=(s[selected],s[-56:],s[:16].max())
                quality[name]=q
        arm=TARGET.name
        fold_rows=[]
        for cut in RULES:
            matrix=np.stack([effects(scores[arm],scores[k],quality[arm],quality[k],y,tiny,cut) for k in scores])
            fold_rows.append(matrix)
            for name,v in zip(scores,matrix,strict=True):
                counts.append(dict(product=p,fold=fold,rule=cut,arm=name,**dict(zip(OUTCOMES,v.sum(0)))))
        data.append(np.stack(fold_rows))
    print(p,len(cache),flush=True)
    np.save(OUT/(p+".npy"),np.stack(data))
    save(p+".json",dict(ids=ids[16:len(rows)]))
    return counts


def main():
    sources=parents()[:7]
    old=parents()[7:15]
    choices=paths(sources)
    engine=Review()
    by=[v for p in P for v in observations(p,sources,choices,old,engine)]
    check={(v["fold"],v["arm"],v["product"],v["rule"]):v for v in by}
    reg=0
    for j,job in enumerate(old):
        for entry in load_csv(job,"by"):
            if entry["arm"] not in {r.name for r in choices}:
                continue
            for rule in RULES:
                v=check[j,entry["arm"],entry["product"],rule]
                pref="T" if rule=="T16" else rule
                for name,raw in (("tp","tp"),("micro","micro"),("fp","fp"),("half","half2048")):
                    assert abs(float(entry[pref+"_"+raw])-v[name])<1.e-9
                    reg+=1
    assert reg==8*4*6*3*4
    table("events_by.csv",by)
    save("summary.json",dict(sources=sources,d43=old,verified=reg,engine=engine.meta,rules=RULES,
      keys=[r.name for r in choices],items=506,fields=OUTCOMES,
      order="fold,rule,arm,dev item,metric. Changes from specified arm to compressed. Shares exact R donor indices."))

if __name__=="__main__":
    main()
