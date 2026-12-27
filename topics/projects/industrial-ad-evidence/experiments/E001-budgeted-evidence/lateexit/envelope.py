"""DINO69b. Same-board break-even accounting with exact matching T16 outputs.

This script does not time an adaptive path. It reads the fixed D62e observations.
"""
import numpy as np
from common import OUT,expired,save,parent_file
from contrast.score import P
from evidence.verify import groups
from lateexit.collect import standard,decide,OPTIONS,FEATURES,PAIRS,FIXED
from productmix.upper import load_csv
from scorecard import parents,read,table

SINGLE={f"b{d}":f"s784.b{d}.l3-{d}.n392.mean.none.aligned" for d in (10,11,12)}
FACTORS=(0.,.25,.5,.75,1.)
KEYS=("forward","reverse","alert","cover2048","full_queries","lookup","early","layer_positions",
      "attention_pairs","dots","local_dots","rounds")


def observations(time):
    names={SINGLE.get(k,k):k for k in FIXED}
    data={(r["product"],r["id"],names[r["arm"]]):r for r in load_csv(time,"all") if r["arm"] in names}
    assert len(data)==506*len(FIXED)
    return data


def arrays(data,p,rows,arm):
    rows0=[data[p,r["id"],arm] for r in rows]
    assert all(int(v["positive"])==int(r["label"]) and int(v["tiny"])==int(bool(r["tiny"])) for r,v in zip(rows,rows0,strict=True))
    a={key:np.array([float(v[key] or 0) for v in rows0]) for key in KEYS}
    a["mean"]=(a["forward"]+a["reverse"])*.5
    assert (a["early"]==100352).all()
    assert np.array_equal(a["lookup"]+a["early"],a["dots"])
    return a


def by_product(p,job,base,same,logs,ids):
    rows=groups(p)[0][16:]
    n=len(rows)
    assert read(job,p+".json")["ids"]==[r["id"] for r in rows]
    tiny=np.array([r["tiny"] for r in rows],bool)
    y=np.array([r["label"] for r in rows],bool)
    obs={k:arrays(logs,p,rows,k) for k in FIXED}
    values={}
    with np.load(parent_file(job,p+".npz")) as new,np.load(parent_file(base,p+".npz")) as f,np.load(parent_file(same,p+".npz")) as g:
        tt=new["panel"][0,:,1]
        for k in FIXED:
            archive,stem=(g,"f0."+k) if k.startswith("image") else (f,k)
            v=standard(archive[stem+".s"],"max")[16:16+n]
            values[k]=v
            np.testing.assert_array_equal(obs[k]["alert"],v>0)
            np.testing.assert_array_equal((obs[k]["cover2048"]>=.5)&tiny,(v>0)&(archive[stem+".q"][:,1,1]>0))
    out={}
    for i in ids:
        (first,last),_,r,policy,_=OPTIONS[i]
        e,f=obs[first],obs[last]
        lo,hi,call,alarm=decide(values[first],values[last],0.,r,policy)
        use=lambda field:np.where(call,f[field],e[field])
        np.testing.assert_array_equal(call,tt[i,:,FEATURES.index("calls")])
        np.testing.assert_array_equal(alarm,use("alert"))
        np.testing.assert_array_equal((use("cover2048")>=.5)&tiny,tt[i,:,FEATURES.index("half")])
        np.testing.assert_array_equal(alarm&~y,tt[i,:,FEATURES.index("fp")])
        # Continued requests perform the early peak search, but not its 18 localization rows.
        pre=e["full_queries"]-18*e["alert"]
        assert np.isin(pre,[64,320,3456]).all()
        tile=e["local_dots"]-e["early"]
        assert (tile==64*8*3136).all()
        extra=call*(tile+pre*8*3136)
        np.testing.assert_array_equal(extra,call*(e["lookup"]-18*e["alert"]*8*3136))
        out[i]=dict(call=call,early=hi,low=lo,positive=y,tiny=tiny,fp=alarm&~y,half=(use("cover2048")>=.5)&tiny,
          forward=use("forward"),reverse=use("reverse"),mixed=use("mean"),full=f["mean"],first=e["mean"],
          added_dots=extra,repeat_dots=extra+use("dots"),reuse_tile=extra+use("dots")-call*tile,
          layers=use("layer_positions"),pairs=use("attention_pairs"),fixed_dots=f["dots"],
          full_queries=use("full_queries")+call*pre,
          **{k:obs[k]["mean"] for k in FIXED})
    return out


def report(i,z,scenario,weight):
    (first,last),_,r,policy,_=OPTIONS[i]
    metrics={k:weight@v for k,v in z.items()}
    control=metrics["full"]
    prob=metrics["call"]
    value=metrics["mixed"]
    out=dict(first_arm=first,last=last,r=r,policy=policy,scenario=scenario,**metrics)
    out.update(headroom=control-value,break_even=(control-value)/prob if prob>0 else None,
               max_extra_always=control-value,ratio_dots=metrics["repeat_dots"]/metrics["fixed_dots"])
    for h in FACTORS:
        out["cost_"+str(int(h*100))]=value+h*prob
    for k in ("b11","map.10.11","add.11.12"):
        out["vs_"+k]=(metrics[k]-value)/prob if prob>0 else None
    return out


def main():
    job,timing=parents()[:2]
    cfg=read(job)
    meta=read(timing)
    assert meta["batch"]==1 and meta["requests"]==7590
    assert read(meta["source"])["jobs"][0]==read(cfg["jobs"][0])["job"]
    data=observations(timing)
    ids=[i for i,opt in enumerate(OPTIONS) if opt[1]=="max" and opt[-1]=="original"]
    pieces=[by_product(p,job,cfg["jobs"][0],cfg["same"],data,ids) for p in P]
    rows=[]
    measured={row["arm"]:row for row in load_csv(timing,"macro")}
    for i in ids:
        expired()
        z={k:np.concatenate([part[i][k] for part in pieces]) for k in pieces[0][i]}
        positive=z["positive"]
        assert len(positive)==506 and positive.sum()==275
        for k in FIXED:
            actual=measured[SINGLE.get(k,k)]
            np.testing.assert_allclose(z[k].mean(),float(actual["mean_ms"]),atol=1.e-9)
        groups=dict(batch=np.ones(506)/506,normals=(~positive)/231,positives=positive/275,
                   prior1=.01*positive/275+.99*(~positive)/231)
        for group,weight in groups.items():
            rows.append(report(i,z,group,weight))
    table("headroom.csv",rows)
    save("summary.json",dict(job=job,timing=timing,events=meta["events"],uuid=meta["uuid"],items=506,arms=len(ids),
         note="T16 original zero marginal thresholds only. Fixed-arm proxy; adaptive route not timed. Continued requests repeat early peak but not localization."))


if __name__=="__main__":
    main()
