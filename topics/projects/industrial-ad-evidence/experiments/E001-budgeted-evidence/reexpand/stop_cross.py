"""DINO58d. Evaluate a fixed prefix exit with paid or censored calibration scores."""
import csv
import numpy as np
from common import expired,save,parent_file
from contrast.score import P
from reexpand.ceiling import ceiling
from reexpand.panel import Panel,BOOT,EVENTS,merge
from reexpand.robust import chances
from reexpand.stop_live import LAST,route
from reexpand.streamline import switch
from reexpand.stage import Route
from scorecard import parents,read,table
from validationcost.law import joint

FULL=LAST.name
FIXED=Route(784,11,3,11,196,"mean").name
BASE=switch(294,294).name
EARLY=switch(294,98).name
OTHER=switch(392,98,3).name
ROUTES=(FULL,FIXED,BASE,EARLY,OTHER)
GATES=("rank2","refit2","rank4","refit4")


def comparisons():
    for n in (2,4):
        for ref in ROUTES:
            yield "paid",f"rank{n}",ref
            yield "censored",f"refit{n}",ref
        yield "calibration",f"refit{n}",f"rank{n}"
    yield "quota","rank4","rank2"
    yield "quota","refit4","refit2"
    yield "control",BASE,FULL


def quantity(panel,take,donors):
    return dict(calls=take.sum(),normal_calls=take[~panel.pos].sum(),positive_calls=take[panel.pos].sum(),
                tiny_calls=take[panel.tiny].sum(),inactive_pool=56-donors.sum())


def load(job,other,panel,plans,fold,checks):
    panel.start(fold)
    p=panel.p
    meta=read(job,p+".json")
    assert meta==read(other,p+".json") and meta["ids"]==panel.ids
    n=len(panel.dev)
    allgo=np.ones(n,bool)
    fulldonor=np.ones(56,bool)
    with np.load(parent_file(job,p+".npz")) as f,np.load(parent_file(other,p+".npz")) as g:
        for k in ROUTES:
            data=f if k in (FULL,FIXED) else g
            s,q=data[k+".s"],data[k+".q"]
            panel.add(k,s,q=q,extra=quantity(panel,allgo,fulldonor))
        original=f[FULL+".s"]
        q=f[FULL+".q"]
        raw=ceiling(f["aligned"],2)
    assert np.all(original>-4.)
    rates=[];random=[]
    x=original[panel.sel]
    full=panel.raw[FULL][-1]
    for k in GATES:
        rank=int(k[-1])
        threshold=np.sort(raw[:16])[rank-1]
        eligible=raw>threshold
        take=eligible[panel.sel]
        # -4 falls below every real score. Rank heads keep the original
        # T16 and pool scores and censor only the queries (including G02).
        s=np.where(eligible,original,-4.)
        active=eligible[-56:]
        censored=k.startswith("refit")
        if not censored:
            s[:16]=original[:16]
            s[-56:]=original[-56:]
        panel.add(k,s,q=q,extra=quantity(panel,take,active if censored else fulldonor))
        w=panel.raw[k][-1]
        np.testing.assert_allclose(w[:,0],chances(x,s[-56:],30,2)*q[:,1,1]*take)
        assert not w[~take,0].any()
        prob=joint(original[-56:],s[-56:],30,2)
        d=np.sort(original[-56:])[::-1,None]-np.sort(s[-56:])[None,::-1]
        assert prob[d<0].sum()<1.e-13
        cut=np.sort(s[-56:-26])[-2]
        a=s[panel.sel]>cut
        if fold==0:
            b=checks[p,k]
            assert float(b["gate"])==threshold and int(b["paid"])==take.sum()
            assert float(b["cut"])==cut and int(b["alerts"])==a.sum()
        rates.append(dict(arm=k,fold=fold,product=p,gate=threshold,n=n,calls=take.sum(),
                          stopped_pos=(~take&panel.pos).sum(),stopped_tiny=(~take&panel.tiny).sum(),
                          pool_stops=(~active).sum(),cut_lower=prob[d>0].sum(),cut_drop=(prob*d).sum(),
                          first30_half=a@q[:,1,1],first30_fp=a@(~panel.pos).astype(int)))
        # Exact mean of all within-product same-quota permutations for query gates.
        # Thresholds unchanged. Pure (unconditional localization) excluded.
        random.append(w-take.mean()*np.column_stack([chances(x,s[-56:],30,2)*q[:,1,1],
            chances(x,s[-56:],30,2)*panel.tiny,chances(x,s[-56:],30,2)*(~panel.pos),
            np.zeros(n),chances(x,s[-56:],30,2)*panel.pos,chances(x,s[-56:],30,2)*q[:,1,2],
            chances(x,s[-56:],30,2)*q[:,1,3],chances(x,s[-56:],30,2)*q[:,0,1],
            chances(x,s[-56:],30,1)*q[:,1,1],(x>s[:16].max())*q[:,1,1]]))
        if not censored:
            np.testing.assert_array_equal(w[:,:3],full[:,:3]*take[:,None])
        else:
            assert np.all(w[:,:3]>=panel.raw["rank"+str(rank)][-1][:,:3]-1.e-12)
    panel.compare(plans)
    return rates,np.stack(random,axis=1)


def main():
    jobs,others,live=parents()[:8],parents()[8:16],parents()[16]
    assert [read(j)["fold"] for j in jobs]==[read(j)["fold"] for j in others]==list(range(8))
    with parent_file(live,"cuts.csv").open() as f:
        checks={(v["product"],v["arm"]):v for v in csv.DictReader(f)}
    rng=np.random.default_rng(5804)
    result=[];random=[];rates=[]
    plans=list(comparisons())
    for p in P:
        panel=Panel(p)
        data=[]
        for fold,(j,k) in enumerate(zip(jobs,others,strict=True)):
            expired()
            d,z=load(j,k,panel,plans,fold,checks)
            rates.extend(d)
            data.append(z)
        random.append(np.mean(data,axis=0))
        result.append(panel.finish(rng))
    whole,paired=merge(result,plans,"DINO58d",extra=("calls",))
    index={r["arm"]:r for r in whole}
    counts=np.concatenate([v[3] for v in result],1)
    unit=np.concatenate(random)
    sim=(counts@unit.reshape(506,-1)).reshape(BOOT,len(GATES),-1)
    effects=[]
    for i,k in enumerate(GATES):
        r=dict(arm=k,calls=index[k]["calls"])
        for j,key in enumerate(EVENTS):
            if key=="pure":
                continue
            r[key]=unit[:,i,j].sum()
            r[key+"_lo"],r[key+"_hi"]=np.quantile(sim[:,i,j],[.025,.975])
        r["random_half"]=index[k]["R30_half2048"]-r["half"]
        r["random_micro"]=index[k]["R30_micro"]-r["micro"]
        r["random_fp"]=index[k]["R30_fp"]-r["fp"]
        r["cut_lower"]=np.mean([v["cut_lower"] for v in rates if v["arm"]==k])
        effects.append(r)
    table("random.csv",effects)
    table("gates.csv",rates)
    save("summary.json",dict(jobs=jobs,other=others,live=live,arms=len(whole),seed=5804,draws=BOOT,
        design="Paid leaves donors full. Refit censors donors and T16, same test exits. Strict >. Query-only shuffle conditional on gate counts.",
        caveat="Pure always uses the full counterfactual center. Numeric -4 denotes halted, never emits a score. m14 and roc use censored comparisons."))


if __name__=="__main__":
    main()
