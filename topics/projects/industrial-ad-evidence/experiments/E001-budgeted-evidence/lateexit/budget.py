"""DINO68d2. Matched static T16 logs for break-even sensitivity only."""
from itertools import product
import numpy as np
from common import parent_file,save,expired
from contrast.score import P
from evidence.verify import groups
from lateexit.collect import standard,decide
from lateexit.envelope import arrays
from lateexit.schedules import METRICS,PLAN,INDEX,arm,ident
from productmix.upper import load_csv
from reexpand.blend_live import basic
from scorecard import parents,read,table

NAMES={arm(k,t):f"k{k}_"+"_".join(map(str,t)) for k,t in product(INDEX,((10,),(11,),(10,11),(11,12)))}
NAMES[basic(11).name]="fixed392"
NAMES["map.11.12"]="map392"


def build(job,p,logs,raw,ids):
    rows=groups(p)[0][16:]
    assert read(job,p+".json")["ids"]==[r["id"] for r in rows]
    n=len(rows)
    y=np.array([v["label"] for v in rows],bool)
    tiny=np.array([v["tiny"] for v in rows],bool)
    obs={k:arrays(logs,p,rows,k) for k in NAMES}
    with np.load(parent_file(job,p+".npz")) as z,np.load(parent_file(raw,p+".npz")) as f:
        panel=z["panel"][0,:,1]
        scores={}
        for k in NAMES:
            if not k.startswith("carry."):
                continue
            scores[k]=standard(f["f0."+k+".s"],"max")[16:16+n]
            np.testing.assert_array_equal(obs[k]["alert"],scores[k]>0)
            np.testing.assert_array_equal((obs[k]["cover2048"]>=.5)&tiny,(scores[k]>0)&(f["f0."+k+".q"][:,1,1]>0))
    out={}
    for i in ids:
        k,d,mode,_=PLAN[i]
        first,last=arm(k,d),arm(k,(d,d+1))
        e,f=obs[first],obs[last]
        lo,hi,go,alarm=decide(scores[first],scores[last],0.,1.,mode)
        use=lambda col:np.where(go,f[col],e[col])
        assert (use("alert")==alarm).all()
        half=(use("cover2048")>=.5)&tiny
        fp=alarm&~y
        for name,actual in dict(calls=go,half=half,fp=fp).items():
            np.testing.assert_array_equal(actual,panel[i,:,METRICS.index(name)])
        pre=e["full_queries"]-18*e["alert"]
        assert np.isin(pre,[64,320,3456]).all()
        repeat=go*(pre+64)*3136*8
        np.testing.assert_array_equal(repeat,go*(e["lookup"]-18*e["alert"]*3136*8))
        out[i]=dict(calls=go,positive=y,fp=fp,half=half,mixed=use("mean"),forward=use("forward"),reverse=use("reverse"),
             mixed_dots=use("dots")+repeat,pre_dots=repeat,full_dots=f["dots"],high=hi,low=lo,
             first_ms=e["mean"],full=f["mean"],positions=use("layer_positions"),pairs=use("attention_pairs"),
             full_queries=use("full_queries")+go*pre,**{label:obs[name]["mean"] for name,label in NAMES.items()})
    return out


def main():
    job,live,stress=parents()[:3]
    j=read(job)
    proof=read(live)
    assert proof["batch"]==1 and proof["requests"]==506*25
    assert read(proof["source"])["jobs"][0]==j["jobs"][0] and j["rules"][1]=="T"
    extra,=[float(v["excess_go"]) for v in load_csv(stress,"actions") if v["arm"]=="always" and v["group"]=="all"]
    data={(r["product"],r["id"],r["arm"]):r for r in load_csv(live,"all") if r["arm"] in NAMES}
    assert len(data)==506*len(NAMES)
    ids=[i for i,t in enumerate(PLAN) if t[-1]=="original"]
    pieces=[build(job,p,data,j["source"],ids) for p in P]
    controls={r["arm"]:float(r["mean_ms"]) for r in load_csv(live,"macro")}
    rows=[]
    for i in ids:
        expired()
        z={k:np.concatenate([part[i][k] for part in pieces]) for k in pieces[0][i]}
        for k,name in NAMES.items():
            np.testing.assert_allclose(z[name].mean(),controls[k],rtol=0,atol=1e-9)
        y=z["positive"]
        assert y.sum()==275 and len(y)==506
        weights=dict(batch=np.ones(506)/506,normals=(~y)/231,positives=y/275,prior1=.99*(~y)/231+.01*y/275)
        for scenario,w in weights.items():
            means={name:w@v for name,v in z.items()}
            f=means["calls"]
            row=dict(**ident(i,"T"),scenario=scenario,**means)
            for base in ("full","fixed392","map392","k4_11","k0_11"):
                row["room_"+base]=(means[base]-means["mixed"])/f if f else None
            row["stress"]=means["mixed"]+extra*f
            for c in (.25,.5,.75,1.):
                row["proxy_"+str(int(c*100))]=means["mixed"]+c*f
            rows.append(row)
    table("schedule_timing.csv",rows)
    save("summary.json",dict(source=job,timing=live,stress=stress,extra_ms=extra,items=506,uuid=proof["uuid"],
          stress_uuid=read(stress)["uuid"],note="T16 original. Static logs plus first lookup on paid continuations. No adaptive service time measured."))


if __name__=="__main__":
    main()
