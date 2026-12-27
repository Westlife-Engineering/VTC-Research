"""DINO68d1. Apply D69 without tuning to the three contracted schedules."""
from itertools import product
import numpy as np
from accelerated.tail import bootstrap
from common import OUT,expired,parent_file,save
from contrast.score import P
from evidence.verify import groups
from lateexit.collect import FEATURES,OPTIONS,CORE,FIXED,RULES,control,standard,policy
from lateexit.randomized import chance
from productmix.upper import load_csv
from reexpand.progressive import CONFIGS,key,MODES,work
from scorecard import parents,read,table

INDEX=(0,1,4)
PLAN=tuple(product(INDEX,(11,10),("band","neg"),("refit","original")))
METRICS=FEATURES+("random_half","random_fp","random_micro")
COMP=("self","full","b11","map10","map11","fixed392","map392","exit392","shuffle","balanced","tickets")


def arm(k,d):
    return key(CONFIGS[k],d if isinstance(d,tuple) else (d,))


def ident(index,rule):
    k,d,mode,fit=PLAN[index]
    return dict(schedule=CONFIGS[k].name,config=k,first=d,mode=mode,cut=fit,rule=rule)


def random(x,y,u,v,pos,tiny,p,rule):
    scores=np.stack((x,y))[:,16:16+len(pos)]
    a,b=chance(scores,x[-56:],y[-56:],float(p),30,2 if rule=="R30" else 1) if rule!="T" else chance(scores,x[:16],y[:16],float(p),16,1)
    prob=(1-p)*a+p*b
    return np.column_stack(((1-p)*a*u+p*b*v,prob*~pos,prob*tiny))


def clean(job,source,raw,p,fold,rows,wanted):
    cfg=read(source)
    meta=read(source,p+".json")
    assert not cfg["probe"] and cfg["fold"]==fold and read(job,p+".json")["ids"]==meta["ids"]
    assert meta["observed"]==meta["ids"]+meta["rest"] and len(set(meta["refs"]+meta["rest"]))==64
    assert [r["id"] for r in rows]==meta["ids"][16:16+len(rows)]
    pos=np.array([r["label"] for r in rows],bool)
    tiny=np.array([r["tiny"] for r in rows],bool)
    obs={};static={}
    with np.load(parent_file(source,p+".npz")) as check:
        for k,t in product(INDEX,MODES):
            name=arm(k,t)
            stem=f"f{fold}.{name}."
            s=raw[stem+"s"]
            np.testing.assert_array_equal(check[name+".s"],s)
            m=check[name+".near"][:,:,4].astype(float).mean(1)
            np.testing.assert_array_equal(m,s)
            q=raw[stem+"q"][:,1,1].astype(bool)
            obs[name]=standard(s,"max"),q
            base=np.stack([control(s,q,r,pos,tiny) for r in RULES])
            h=wanted[fold,p,name]
            expected=[[float(h[r+"_"+v]) for v in ("half2048","micro","fp","tp")] for r in RULES]
            np.testing.assert_allclose(base.sum(1),expected,atol=1.e-8,rtol=0)
            static[k,t]=base
    panel=[]
    for k,d,mode,fit in PLAN:
        x,u=obs[arm(k,d)]
        y,v=obs[arm(k,(d,d+1))]
        tests=[]
        for rule in RULES:
            z=policy(x,y,u,v,pos,tiny,rule,1.,mode,fit)
            p0=z[:,FEATURES.index("calls")].mean()
            diag=random(x,y,u,v,pos,tiny,p0,rule)
            tests.append(np.column_stack((z,diag)))
        panel.append(np.stack(tests))
    return np.stack(panel),np.stack([static[k,t] for k,t in product(INDEX,MODES)]),meta


def main():
    job,old=parents()[:2]
    prior=read(job)
    assert prior["jobs"]==parents()[2:10] and prior["plain"]==read(old)["jobs"]
    expected={(int(v["fold"]),v["product"],v["arm"]):v for v in load_csv(job,"by")}
    full=[];fixed=[];anchor=[];flat=[];rows=[]
    for p in P:
        expired()
        batch=groups(p)[0][16:]
        rows+=batch
        with np.load(parent_file(job,p+".npz")) as raw:
            outcomes=[clean(job,v,raw,p,f,batch,expected) for f,v in enumerate(prior["jobs"])]
        z=np.stack([v[0] for v in outcomes])
        ctl=np.stack([v[1] for v in outcomes])
        meta=read(old,p+".json")
        for i,(_,_,q) in enumerate(outcomes):
            members=meta["members"]
            assert q["refs"]==members[8*i:8*i+8] and q["rest"]==members[:8*i]+members[8*i+8:]
        assert meta["ids"]==[r["id"] for r in batch]
        with np.load(parent_file(old,p+".npz")) as f:
            anchor.append(f["controls"].mean(0))
            needed=[OPTIONS.index((("b"+str(d),f"map.{d}.{d+1}"),"max",1.,m,c)) for _,d,m,c in PLAN]
            flat.append(f["panel"][:,needed].mean(0))
        np.savez_compressed(OUT/(p+".npz"),panel=z,controls=ctl)
        save(p+".json",meta)
        full.append(z)
        fixed.append(ctl)
        print(p,z.shape,flush=True)
    panel=np.concatenate(full,axis=3)
    base=np.concatenate(fixed,axis=3)
    old=np.concatenate(anchor,axis=2)
    previous=np.concatenate(flat,axis=2)
    assert panel.shape[:4]==(8,len(PLAN),len(RULES),506)
    u=bootstrap(rows).astype(float)
    labels=np.array([[v["product"]==p for v in rows] for p in P])
    summaries=[];pairs=[];folds=[];prods=[];all_fixed=[]
    order=list(product(INDEX,MODES))
    for i,(k,t) in enumerate(order):
        for j,r in enumerate(RULES):
            all_fixed.append(dict(schedule=CONFIGS[k].name,config=k,arm=arm(k,t),rule=r,
                  **dict(zip(CORE,base[:,i,j].mean(0).sum(0),strict=True)),**work(CONFIGS[k],t)))
    for i,(k,d,m,c) in enumerate(PLAN):
        expired()
        for j,r in enumerate(RULES):
            hdr=ident(i,r)
            data=panel[:,i,j]
            z=data.mean(0)
            current={f:z[:,a] for a,f in enumerate(METRICS)}
            first=base[:,order.index((k,(d,))),j]
            last=base[:,order.index((k,(d,d+1))),j]
            a=first.mean(0);b=last.mean(0)
            row={v:x.sum() for v,x in current.items()}
            row.update(base_half=a[:,0].sum(),base_fp=a[:,2].sum(),full_half=b[:,0].sum(),full_fp=b[:,2].sum(),
                       vs_base=row["half"]-a[:,0].sum(),vs_full=row["half"]-b[:,0].sum(),
                       recut=row["full_same_cut"]-b[:,0].sum(),cap=row["deep_half"]-row["full_same_cut"],
                       location=row["half"]-row["deep_half"],vs_shuffle=row["half"]-row["shuffled"],
                       vs_tickets=row["half"]-row["random_half"],prior1=.99*row["normal"]/231+.01*row["positive"]/275)
            for label in ("positions","pairs"):
                first_work=work(CONFIGS[k],(d,))[label]
                last_work=work(CONFIGS[k],(d,d+1))[label]
                row[label]=first_work+(last_work-first_work)*row["calls"]/506
            assert abs(row["vs_full"]-row["location"]-row["recut"]-row["cap"])<1.e-8
            summaries.append(dict(**hdr,**row))
            if r!="R30":
                continue
            for f,x in enumerate(data):
                ft=x.sum(0)
                folds.append(dict(**hdr,fold=f,**dict(zip(METRICS,ft,strict=True)),vs_full=ft[0]-last[f,:,0].sum(),
                                  vs_base=ft[0]-first[f,:,0].sum()))
            for p,sel in zip(P,labels,strict=True):
                pt=z[sel].sum(0)
                prods.append(dict(**hdr,product=p,**dict(zip(METRICS,pt,strict=True)),
                      vs_full=pt[0]-b[sel,0].sum(),vs_base=pt[0]-a[sel,0].sum()))
            def compare(t):
                return base[:,order.index((k,t)),j].mean(0)
            others=(a,b,compare((11,)),compare((10,11)),compare((11,12)),old[FIXED.index("b11"),j],
                    old[FIXED.index("map.11.12"),j],previous[i,j])
            metrics=[v[:,[0,2,1]] for v in others]
            for columns in (("shuffled","shuf_fp","shuf_micro"),("balanced","bal_fp","bal_micro"),
                            ("random_half","random_fp","random_micro")):
                metrics.append(np.column_stack([current[v] for v in columns]))
            for ref,x in zip(COMP,metrics,strict=True):
                gap=z[:,[0,2,1]]-x
                ci=np.percentile(u@gap,[2.5,97.5],axis=0)
                vals={}
                for a1,col in enumerate(("half","fp","micro")):
                    vals[col]=gap[:,a1].sum()
                    vals[col+"_lo"],vals[col+"_hi"]=ci[:,a1]
                vals["products"]=(labels@gap[:,0]>1.e-9).sum()
                vals["worst5"]=vals["half"]-(labels@gap[:,0]).max()
                pairs.append(dict(**hdr,baseline=ref,**vals))
    for name,z in dict(schedule=summaries,schedule_pairs=pairs,schedule_static=all_fixed,
                       schedule_folds=folds,schedule_products=prods).items():
        table(name+".csv",z)
    save("summary.json",dict(source=job,baseline=parents()[1],jobs=prior["jobs"],fields=METRICS,
        plans=PLAN,rules=RULES,static=order,note="R30 main. D69 exact query permutations and independent tickets, same fit. Eight folds and 506 items."))


if __name__=="__main__":
    main()
