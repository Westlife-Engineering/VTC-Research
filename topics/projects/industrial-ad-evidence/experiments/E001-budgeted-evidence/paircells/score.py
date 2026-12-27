"""DINO79. Fixed cost tests, common normal-threshold draws and phased 4/1 controls."""
import sys
import numpy as np
from common import OUT,expired,parent_file,save
from contrast.score import P
from paircells.coupling import plan,legacy
from reexpand.dense import centers,head
from reexpand.panel import Panel,EVENTS
from reexpand.split_cross import draw
from reexpand.streamline import switch
from reviewpath.cpu import Review
from validationcost.law import joint,ranklaw
from scorecard import read,parents,table,metric,dump_metrics

BASE={f"b{k}":legacy(k).name for k in (98,196,392)}
OLD={"down":switch(294,98).name,"ordered196":switch(196,196).name,"b294":switch(294,294).name}
PHASE=[f"k196.phase{i}" for i in range(3)]
PAIRS=("k196.same","k196.repeat","k196.rotate","k196.opposite","k196.tail",
       "k196.row","k196.col","k196.diag","k392.same","k392.repeat")
STATS=("half_common","half_only_plus","half_only_minus","half_up","half_down","micro_up","micro_down","fp_up","fp_down")


def comparisons(arms):
    for a in PAIRS:
        if a not in arms:
            continue
        main=a.endswith(".same")
        others=("b392","k392.repeat","b294","down") if a.startswith("k392") else (
            ("b196","down","b98","k196.repeat","k196.rotate","k196.opposite","k196.row","k196.col","k196.diag","k196.tail","b294",*PHASE)
            if main else ("b196","down","k196.repeat",*PHASE))
        for b in others:
            if b in arms and a!=b:
                yield ("pair",a,b)


def zones(panel,ranks):
    out=np.zeros((len(panel.dev),4))
    reverse=ranks.argsort(1)
    for i in np.flatnonzero(panel.tiny):
        mask=panel.truth[i][0].astype(np.int64)
        y,x=np.divmod(mask,1024)
        cells=(y*28//1024)*28+x*28//1024
        group=np.searchsorted([98,196,392],reverse[i,cells],side="right")
        out[i]=np.bincount(group,minlength=4)/len(cells)
    np.testing.assert_allclose(out.sum(1),panel.tiny,atol=1.e-12)
    return out



def decompose(panel,a,b):
    x,_,_,u,_=panel.raw[a]
    y,_,_,v,_=panel.raw[b]
    ax,px=ranklaw(x[-56:],30,2)
    ay,py=ranklaw(y[-56:],30,2)
    w=joint(x[-56:],y[-56:],30,2)
    fx=x[panel.sel,None]>ax
    fy=y[panel.sel,None]>ay
    ex,ey=fx@px,fy@py
    common=((fx@w)*fy).sum(1)
    delta=ex*u[:,1]-ey*v[:,1]
    both=common*(u[:,1]-v[:,1])
    plus=(ex-common)*u[:,1]
    minus=(ey-common)*v[:,1]
    np.testing.assert_allclose(delta,both+plus-minus,atol=1.e-10)
    return np.stack((delta,both,plus,minus,ex-ey,u[:,1]-v[:,1]),1)


def areas_for(panel,box):
    rows=[]
    a="k196.same"
    for b in ("b196","down","k196.repeat","k196.rotate","mixture"):
        refs=PHASE if b=="mixture" else [b]
        v=np.mean([decompose(panel,a,r) for r in refs],axis=0)
        core=box[:,0]
        for zone,w in (("core",core),("elsewhere",1-core),("inside",core==1),("outside",core<1)):
            wt=w.astype(float)*panel.tiny
            cols=("half","common","plus","minus","micro","pure")
            rows.append(dict(product=panel.p,fold=panel.fold,arm=a,ref=b,region=zone,n=wt.sum(),**dict(zip(cols,wt@v))))
    return rows


def one(panel,i,job,rules,arms,plans):
    panel.start(i)
    cfg=read(job)
    assert cfg["fold"]==i and not cfg["probe"]
    old,back=cfg["job"],cfg["base"]
    p=panel.p
    meta=read(job,p+".json")
    assert meta==read(back,p+".json") and meta["ids"]==panel.ids and meta["observed"]==meta["ids"]+meta["rest"]
    assert dict(read(old,p+".json"),observed=meta["observed"])==meta
    reg=head(cfg["fit"],p)
    usage=[]
    with np.load(parent_file(job,p+".npz")) as f,np.load(parent_file(old,p+".npz")) as a,np.load(parent_file(back,p+".npz")) as b:
        ranks=np.argsort(-a["aligned"][panel.sel],axis=1,kind="stable")
        box=zones(panel,ranks)
        np.testing.assert_array_equal(f["support"],b[OLD["down"]+".support"])
        for key in arms:
            if key=="mixture":
                continue
            source,stem=(a,BASE[key]) if key in BASE else (b,OLD[key]) if key in OLD else (f,key)
            s,ix,t,near,h=(source[stem+"."+n] for n in ("s","ix","point","near","third"))
            np.testing.assert_array_equal(s,near[:,:,4].astype(float).mean(1))
            model=centers((near.astype(float)-s[:16].mean())/s[:16].std(),ix,h,56,reg)
            np.testing.assert_array_equal(t,model)
            panel.add(key,s,ix,t,keep=True)
            if key in rules and rules[key].pairs and rules[key].method in ("same","opposite","tail","rotate"):
                c=f[key+".choice"][panel.sel]
                assert c.shape==(len(panel.dev),294)
                for tag,mask in (("normal",~panel.pos),("tiny",panel.tiny),("other",panel.pos&~panel.tiny)):
                    z=np.bincount(c[mask].flatten(),minlength=3)
                    usage.append(dict(product=p,fold=i,arm=key,group=tag,items=mask.sum(),row=z[0],col=z[1],diag=z[2]))
    panel.compare(plans)
    vals={k:v[-1] for k,v in panel.raw.items()}
    if "mixture" in arms:
        vals["mixture"]=np.stack([vals[k] for k in PHASE]).mean(0)
    extras={}
    for key in ("win","visible","m14_half","roc05_half","T_fp","R30c_fp"):
        a={k:v[key] for k,v in panel.values.items()}
        if "mixture" in arms:
            a["mixture"]=np.mean([a[k] for k in PHASE])
        extras[key]=np.array([a[k] for k in arms])
    return np.stack([vals[k] for k in arms],axis=1),extras,box,usage,areas_for(panel,box)


def main():
    first="first" in sys.argv
    jobs=parents()[:1 if first else 8]
    assert len(jobs)==(1 if first else 8)
    rules={v.name:v for v in plan() if all(v.name in read(j)["arms"] for j in jobs)}
    arms=list(BASE)+list(OLD)+list(rules)
    if set(PHASE)<=set(arms):
        arms.append("mixture")
    plans=list(comparisons(arms))
    extra=[];batches=[];areas=[];boot=[];usage=[];detail=[];by=[]
    regions=[]
    engine=Review()
    rng=np.random.default_rng(7901)
    for p in P:
        panel=Panel(p,engine)
        parts=[one(panel,i,j,rules,arms,plans) for i,j in enumerate(jobs)]
        for v in parts:
            usage.extend(v[3])
            regions.extend(v[4])
        batches.append(np.stack([v[0] for v in parts]))
        areas.append(np.stack([v[2] for v in parts]))
        extra.append({k:np.stack([v[1][k] for v in parts]) for k in parts[0][1]})
        boot.append(draw(rng,panel.dev))
        detail.extend(panel.diffs)
        by.extend(panel.by)
        save(p+".json",dict(ids=panel.ids))
        np.savez_compressed(OUT/(p+".npz"),**panel.saved,weights=areas[-1])
        print(p,len(panel.dev),flush=True)
    u=np.concatenate(boot,axis=1)
    data=np.concatenate(batches,axis=1)
    area=np.concatenate(areas,axis=1)
    assert data.shape==(len(jobs),506,len(arms),len(EVENTS))
    assert np.isclose(area.sum(1).sum(1).mean(),213)
    metrics=[];pairs=[];folds=[];blocks=[]
    for j,key in enumerate(arms):
        v=data[:,:,j].sum(1)
        x={}
        for field in extra[0]:
            vals=np.stack([g[field][:,j] for g in extra]).mean(1)
            x[field]=vals.mean() if field in ("m14_half","roc05_half") else vals.sum()
        metrics.append(dict(arm=key,**dict(zip(EVENTS,v.mean(0))),**x))
        for i,row in enumerate(v):
            folds.append(dict(arm=key,fold=i,**dict(zip(EVENTS,row))))
    specs=[(a,b) for _,a,b in plans]
    if "mixture" in arms:
        specs.extend((a,"mixture") for a in PAIRS if a.startswith("k196") and a in rules)
    for a,b in specs:
        expired()
        diff=data[:,:,arms.index(a)]-data[:,:,arms.index(b)]
        vals=diff.mean(0)
        fold=diff.sum(1)
        ci=np.quantile(u@vals,[.025,.975],axis=0)
        groups=np.stack([d[:,:,arms.index(a)].mean(0).sum(0)-d[:,:,arms.index(b)].mean(0).sum(0) for d in batches])
        row=dict(arm=a,ref=b,positive_folds=(fold[:,0]>1.e-9).sum(),positive_products=(groups[:,0]>1.e-9).sum(),
                  worst5=vals[:,0].sum()-groups[:,0].max(),other7=fold[1:,0].mean() if len(jobs)>1 else None)
        for j,event in enumerate(EVENTS):
            row[event]=vals[:,j].sum()
            row[event+"_lo"],row[event+"_hi"]=ci[:,j]
        targets=PHASE if b=="mixture" else [b]
        included=[r for r in detail if r["arm"]==a and r["ref"] in targets]
        assert len(included)==6*len(targets)*len(jobs)
        for field in STATS:
            row[field]=sum(t[field] for t in included)/len(jobs)/len(targets)
        np.testing.assert_allclose(row["half"],row["half_up"]-row["half_down"],atol=1.e-9)
        pairs.append(row)
        for k in range(4):
            w=area[:,:,k]
            z=(diff*w[:,:,None]).mean(0)
            ci2=np.quantile(u@z[:,0],[.025,.975])
            blocks.append(dict(arm=a,ref=b,band=k,n=w.sum()/len(jobs),half=z[:,0].sum(),pure=z[:,3].sum(),
                       micro=z[:,1].sum(),lo=ci2[0],hi=ci2[1]))
        np.testing.assert_allclose(sum(d["half"] for d in blocks[-4:]),row["half"],atol=1.e-9)
    summed=[]
    for ref in sorted({r["ref"] for r in regions}):
        for region in ("core","elsewhere","inside","outside"):
            selected=[r for r in regions if r["ref"]==ref and r["region"]==region]
            assert len(selected)==6*len(jobs)
            summed.append(dict(arm="k196.same",ref=ref,region=region,
                   **{k:sum(r[k] for r in selected)/len(jobs) for k in ("n","half","common","plus","minus","micro","pure")}))
        row=next(r for r in pairs if r["arm"]=="k196.same" and r["ref"]==ref)
        for a,b in (summed[-4:-2],summed[-2:]):
            assert np.isclose(a["n"]+b["n"],213)
            for k,t in (("half","half"),("common","half_common"),("plus","half_only_plus"),("minus","half_only_minus")):
                assert np.isclose(a[k]+b[k],row[t])
    table("areas.csv",summed)
    table("regions.csv",regions)
    for name,records in dict(metrics=metrics,pairs=pairs,bands=blocks,by=by,folds=folds,usage=usage).items():
        table(name+".csv",records)
    dump_metrics([metric("DINO79","six-dev",v["arm"],"R30_half",v["half"],"items","metrics.csv") for v in metrics])
    save("summary.json",dict(jobs=jobs,first=first,arms=arms,events=EVENTS,items=506,engine=engine.meta,
          seed=7901,bootstrap=4096,comparisons=len(specs),note="Phase mixture is the average of independently fitted 4/1 policies."))
if __name__=="__main__":
    main()
