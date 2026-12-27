"""D70a. Align all prior fixed service reports. Read only existing development queries and train normals."""
from functools import lru_cache
from pathlib import Path
import numpy as np
import pandas as pd
from common import OUT,EXPAND,PRODUCTS,expired,parent_file,save
from contrast.score import P
from evidence.verify import groups
from reexpand.stage import Route
from reservoir.distances import extension
from scale.score import alerts
from scorecard import parents,read,table
from validationcost.law import ranklaw

ARMS={
 "M392":(0,Route(784,11,3,11,392,"mean").name),
 "native672":(3,Route(672,11).name),
 "native784":(0,Route(784,11).name),
 "M196":(0,Route(784,11,3,11,196,"mean").name),
 "stage":(1,"carry.294x4.98x4"),
 "M294b10":(3,Route(784,10,3,10,294,"mean").name),
 "map10":(2,"map.10.11"),
 "map11":(2,"map.11.12"),
 "image11":(4,"image.11.12")}
PAIRS=(("M392","native672"),("M392","native784"),("map11","M392"),
       ("map10","M392"),("map11","map10"),("image11","map11"),
       ("M392","M196"),("M392","stage"),("M392","M294b10"),("stage","M196"))
RULES={"R30":(30,2),"R30c":(30,1),"M14":(14,1)}


@lru_cache(None)
def lookup(job):
    df=pd.read_csv(parent_file(job,"by.csv")).set_index(["arm","product","fold"])
    assert df.index.is_unique
    return df


def main():
    jobs=parents()
    desc={j:read(j) for j in jobs[:27]}
    assert desc[jobs[25]]["prior"]==jobs[16:24]
    records=[];support=[];tests=0;count=0
    for p in P:
        rows,h,g,bank=groups(p)
        members=bank+extension(jobs[26],p)
        dev=rows[16:]
        assert len(members)==64 and all(not r["label"] and r["official_pool"]=="train" for r in members)
        assert all(r["official_pool"]=="test" and r["role"]=="dev" for r in dev)
        assert all(len(set(x[k] for x in members+rows))==len(members+rows) for k in ("group","id","file_sha256"))
        ids=[v["id"] for v in rows+h]
        norm=np.array([not r["label"] for r in dev])
        tiny=np.array([r["tiny"] for r in dev],bool)
        n=len(dev)
        records.append(dict(product=p,n=n,official_test_normal=norm.sum(),positive=(~norm).sum(),tiny=tiny.sum(),
                            expanded=p in EXPAND))
        print(records[-1],flush=True)
        assert norm.sum()>=15 and (p not in EXPAND or norm.sum()>=31)
        arrays=[];areas=[]
        for f in range(8):
            expired()
            src=[jobs[f],jobs[8+f],jobs[16+f],jobs[24],jobs[25]]
            assert all(desc[j]["fold"]==f for j in src[:3])
            rr=[x["id"] for x in members]
            meta=dict(ids=ids,refs=rr[8*f:8*f+8],rest=rr[:8*f]+rr[8*f+8:])
            assert len(meta["rest"])==56
            for j in src[:3]:
                old=read(j,p+".json")
                assert all(old[k]==v for k,v in meta.items())
            assert all(read(j,p+".json")["ids"]==ids for j in src[3:])
            scores=[];quality=[]
            for label,(idx,arm) in ARMS.items():
                prefix=("f"+str(f)+"." if idx>=3 else "")+arm+"."
                with np.load(parent_file(src[idx],p+".npz")) as z:
                    s=z[prefix+"s"]
                    q=z[prefix+"q"][:,1,:3]
                assert len(s)==len(ids)+56 and q.shape==(n,3) and np.isfinite(s).all()
                assert not q[~tiny].any() and np.array_equal(q[:,1],q[:,2]>=.5)
                x=s[16:16+n]
                donor=s[-56:]
                checks={}
                for rule in ("R30","R30c"):
                    t,m=ranklaw(donor,*RULES[rule])
                    a=(x[:,None]>t)@m
                    checks.update({rule+"_micro":a@tiny,rule+"_fp":a@norm,rule+"_half2048":a@q[:,1]})
                pr=alerts(x[tiny,None]>x[norm],14)
                checks.update(m14=pr.mean(),m14_half=pr@q[tiny,1]/tiny.sum(),pure=q[:,1].sum())
                old=lookup(src[idx]).loc[arm,p,f]
                for key,v in checks.items():
                    assert abs(v-float(old[key]))<1.e-9,(label,p,f,key,v,old[key])
                    tests+=1
                scores.append(np.r_[x,donor])
                quality.append(q)
                support.append(dict(product=p,fold=f,arm=label,ties_dev=int(norm.sum()-len(np.unique(x[norm]))),
                                    ties_train=56-len(np.unique(donor)),query_dev=(x[tiny,None]==x[norm]).sum(),
                                    query_train=(x[tiny,None]==donor).sum()))
            arrays.append(np.stack(scores));areas.append(np.stack(quality))
        save(p+".json",dict(dev=[r["id"] for r in dev],members=[r["id"] for r in members]))
        np.savez_compressed(OUT/(p+".npz"),scores=arrays,quality=areas,normal=norm,tiny=tiny)
        count+=n
    assert count==506
    table("cohort.csv",records)
    table("ties.csv",support)
    save("summary.json",dict(inputs=jobs,arms=list(ARMS),checks=tests,items=count,folds=8,pairs=PAIRS,rules=RULES))


if __name__=="__main__":
    main()
