"""U20. How much of a decision change comes from the chosen threshold?

Keep the two original fitted standardizations and enumerate counterfactual
score / threshold combinations. Separate realized trainfit thresholds from
integrating over 14 dev controls with a common fully-read cutoff per draw.
"""
from itertools import product
import csv
import numpy as np
from common import expired,parent_file,save
from contrast.cascade import plans
from contrast.score import P
from evidence.verify import groups
from scale.score import alerts
from scorecard import parents,read,table,dump_metrics,metric


def data(source):
    for p in P:
        expired()
        rows,h,g,_=groups(p)
        old=read(source,p+".json")
        assert old["ids"]==[r["id"] for r in rows+h]
        assert all(r["role"]=="trainfit" for r in rows[:16])
        pos,neg=g["pos"],g["neg"]
        tiny=pos[g["tiny"][pos]]
        parts=dict(allpos=pos,neg=neg,tiny=tiny)
        assert sorted(np.r_[pos,neg])==list(range(16,len(rows)))
        for a,b in plans():
            x,y=(np.asarray(old["z"][q],dtype=float) for q in (a,b))
            assert all(abs(z[:16].mean())<1.e-10 and abs(z[:16].std()-1)<1.e-10 for z in (x,y))
            key=a+"+"+b
            go=np.abs(x-max(x[:16]))<=1
            assert np.flatnonzero(go).tolist()==old["plans"][key]["actions"]
            yield p,key,x,y,go,parts,g,len(rows)


def difference(a,b,parts):
    d={}
    for label,ix in parts.items():
        d[label+"_up"]=int((~a[ix]&b[ix]).sum())
        d[label+"_down"]=int((a[ix]&~b[ix]).sum())
    return d


def expected(x,f,z,go,neg,ix,kind):
    # Dev negatives never serve as their own control.
    def pass_table(values):
        beats=values[ix,None]>f[neg]
        if kind=="neg":
            assert np.array_equal(ix,neg)
            beats=beats[~np.eye(len(neg),dtype=bool)].reshape(len(neg),-1)
        return beats
    a,b,c=map(pass_table,(x,f,z))
    u,v,w=map(lambda t:alerts(t,14),(a,b,c))
    shared=alerts(a&b,14)
    covered=alerts(c&b,14)
    delta=u+v-2*shared
    assert np.allclose(w+v-2*covered,delta*(~go[ix]))
    return dict(first=u.sum(),full=v.sum(),band=w.sum(),can_flip=delta.sum(),
                taken=(delta*go[ix]).sum(),left=(delta*(~go[ix])).sum(),
                band_minus_full=(w-v).sum(),miss=(v-covered).sum(),excess=(w-covered).sum())


def main():
    source=parents()[0]
    control={r["arm"]:r for r in csv.DictReader(parent_file(source,"macro.csv").open())}
    obs=[];bridges=[];stress=[];cuts=[]
    for p,key,x,y,go,parts,g,n in data(source):
        f=.5*(x+y)
        z=np.where(go,f,x)
        scores=dict(first=x,band=z,full=f)
        t={label:u[:16].max() for label,u in scores.items()}
        cuts.append(dict(product=p,plan=key,**t,full_minus_first=t["full"]-t["first"],band_minus_full=t["band"]-t["full"]))
        # All nine states. s,c respectively denote score and threshold source.
        act={(s,c):scores[s]>t[c] for s,c in product(scores,repeat=2)}
        for k in scores:
            assert np.array_equal(act["band",k],np.where(go,act["full",k],act["first",k]))
        for name in parts:
            ix=parts[name]
            stress.append(dict(plan=key,product=p,group_name=name,**expected(x,f,z,go,parts["neg"],ix,name)))
        count=lambda w:int(w[16:n].sum())
        a=act["first","full"]
        b=act["full","full"]
        c=act["band","full"]
        q=dict(product=p,plan=key,calls=count(go),can_flip=count(a!=b),used=count((a!=b)&go),
               unused=count((a==b)&go),skipped=count((a!=b)&~go),all_disagreements=count(b!=act["band","band"]),
               expected_random_used=count(go)*count(a!=b)/(n-16))
        assert q["skipped"]==count(c!=b) and q["used"]+q["unused"]==q["calls"]
        for name in scores:
            for group,ix in parts.items():
                q[name+"_"+group]=int(act[name,name][ix].sum())
        for label,ix in parts.items():
            # Additive two-factor attribution: score first and threshold first.
            for out in ("band","full"):
                v00,v01,v10,v11=[int(act[i,j][ix].sum()) for i,j in product(("first",out),repeat=2)]
                q[out+"_"+label+"_from_score"]=.5*((v10-v00)+(v11-v01))
                q[out+"_"+label+"_from_cut"]=.5*((v01-v00)+(v11-v10))
                assert q[out+"_"+label+"_from_score"]+q[out+"_"+label+"_from_cut"]==v11-v00
        obs.append(q)
        steps=dict(cut_only=(("first","first"),("first","full")),
                   chosen_updates=(("first","full"),("band","full")),
                   missed_updates=(("band","full"),("full","full")),
                   refit_mixed=(("band","full"),("band","band")),
                   mixed_vs_full=(("full","full"),("band","band")),
                   all_updates_old_cut=(("first","first"),("full","first")),
                   chosen_updates_old_cut=(("first","first"),("band","first")),
                   fixed_refit=(("full","first"),("full","full")),
                   overall_mixed=(("first","first"),("band","band")),
                   overall_fixed=(("first","first"),("full","full")))
        for label,(left,right) in steps.items():
            bridges.append(dict(product=p,plan=key,step=label,**difference(act[left],act[right],parts)))
    def pool(items,primary):
        out=[]
        for group in dict.fromkeys(tuple(r[k] for k in primary) for r in items):
            q=[r for r in items if tuple(r[k] for k in primary)==group]
            assert len(q)==6 and {r["product"] for r in q}==set(P)
            out.append({**dict(zip(primary,group)),**{k:sum(r[k] for r in q) for k in q[0] if k not in primary and k!="product"}})
        return out
    total=pool(obs,["plan"])
    metrics=[]
    for d in total:
        key=d["plan"]
        for label,suffix in (("first","stop"),("band","band"),("full","always")):
            ref=control[key+"/"+suffix]
            for name,col in (("allpos","tp"),("tiny","micro"),("neg","fp")):
                assert d[label+"_"+name]==int(ref[col])
        assert d["calls"]==int(control[key+"/band"]["calls"])
        print(key,*(d[k] for k in "calls can_flip used skipped all_disagreements band_tiny_from_score band_tiny_from_cut".split()))
        metrics.append(metric("U20","six-dev",key,"updates_that_flip_at_full_cut",d["used"],"items","macro.csv"))
    table("macro.csv",total)
    table("product.csv",obs)
    table("steps.csv",pool(bridges,["plan","step"]))
    table("paired.csv",bridges)
    table("cuts.csv",cuts)
    table("random14.csv",pool(stress,["plan","group_name"]))
    table("random14-product.csv",stress)
    dump_metrics(metrics)
    save("summary.json",dict(source=source,n=506,products=P,plans=len(total),controls="M04 stop/always/band alarms and calls",
        used="Actual call changing the decision at full-score trainfit cutoff, not necessarily improving it.",
        random14="Same 14 dev controls set the full score maximum for all three predictors. Leave own normal out.",
        attribution="Average first changing threshold and first changing score. Net count allocation, not independent effects."))


if __name__=="__main__":
    main()
