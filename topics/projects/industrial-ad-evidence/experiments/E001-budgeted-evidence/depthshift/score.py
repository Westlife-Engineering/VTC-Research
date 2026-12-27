"""D41a/b. Exact conditional allocation control and shared-unseen-donor rank law."""
import csv,sys
import numpy as np
from collections import defaultdict
from common import expired,save,parent_file
from contrast.score import P
from depthshift.policy import ARMS,STATIC,RANDOM,LEVEL,SPLITS,domains,target,outcomes
from scorecard import read,parents,table
from validationcost.compare import total,comparison,aggregate
from validationcost.guard import simulate
from validationcost.law import joint,verify

BASELINE={"small":"fixed588","mid":"fixed11","late":"fixed12","mix":"mixed",
          "far11":"far11","full11":"high11","display11":"axis11"}
PRIOR={"mix":"d784.mix","aligned":"d784.positive","farAligned":"d784.farWide","late":"s784","small":"s588"}


def trials(proj,p,k):
    with np.load(parent_file(proj,p+"."+k+".npz")) as f:
        return {j:f[j] for j in f.files}


def verify_old(p,k,rule,d,outputs,old,actual):
    if k=="8x0" and rule=="T":
        for arm,key in BASELINE.items():
            r=outputs[arm]
            for i,uid in enumerate(d["queries"][16:16+len(d["y"])]):
                a=actual[uid,key]
                assert (r["flag"][0,i],r["call"][0,i],r["paid"][0,i])==tuple(
                        bool(int(a[j])) for j in ("alert","called","paid"))
            assert [v["id"] for v in actual.values() if v["product"]==p and v["arm"]==key]==d[
                    "queries"][16:16+len(d["y"])].tolist()
            observed=[float(actual[u,key]["cover2048"]) for u in d["queries"][16:16+len(d["y"])]]
            np.testing.assert_array_equal(r["record"][5][0],np.asarray(observed)[d["tiny"]]>=.5)
    for arm,key in PRIOR.items():
        if (p,k,rule,key) not in old:
            continue
        ref=old[p,k,rule,key]
        row=outputs[arm]["record"][2]
        for field in ("micro","fp","calls","half","ends_hit","ends_half","two_hit","macro_half"):
            assert abs(row[field]-float(ref[field]))<1.e-9,(p,k,rule,key,field,row[field],ref[field])


def pairs():
    for k in ("mix","far11","display11","union11","full11"):
        for b in ("small","mid","late","cache11"):
            yield k,b
    for k in ("far","display","union","full"):
        yield k+"11",k+"12"
    for a,b in (("mid","late"),("cache11","late"),("display11","far11"),("union11","far11"),
                ("union11","display11"),("union11","mix"),("union11","full11"),("full11","mix"),
                ("far11","mix"),("display11","mix")):
        yield a,b


def match(d,obs):
    m=domains(d)
    n=len(d["y"])
    v=d["values"]
    first=obs["mix"]
    early=first["early"]
    w=first["record"][1]
    for k in (*RANDOM,"add_display","add_far"):
        if k=="add_display":
            pool,take=~m["far"],m["display"]
        elif k=="add_far":
            pool,take=~m["display"],m["far"]
        else:
            pool,take=np.ones_like(m["far"]),m[k[:-2]]
        alt=2 if k.endswith("12") else 3
        delta=v[:,alt,1][:,[1,6]]-v[:,0,1][:,[1,6]]
        z,law=simulate(early,w,pool[:n],take[:n],delta,d)
        a="union11" if k.startswith("add") else k
        b={"add_far":"display11","add_display":"far11"}.get(k,"mix")
        top=obs[a]["record"][2];bottom=obs[b]["record"][2]
        for name,j in (("k","paid"),("obs","half"),("ends","ends_hit")):
            assert abs(z[name]-top[j]+bottom[j])<1.e-10
        z.update(shuffle=bottom["half"]+z["random"],half=top["half"],base=bottom["half"])
        yield k,z,law


def stratum(d,obs):
    m=domains(d)
    n=len(d["y"])
    v=d["values"]
    early=obs["mix"]["early"]
    w=obs["mix"]["record"][1]
    shift=v[:,3,1,1]-v[:,0,1,1]
    for key in SPLITS:
        use=early&m[key][:n]
        val=use*shift
        yield key,dict(cases=w@use.sum(1),tiny=w@use[:,d["tiny"]].sum(1),normal=w@use[:,~d["y"]].sum(1),
                  up=w@(val>0).sum(1),down=w@(val<0).sum(1),delta=w@val.sum(1),
                  ends=w@((v[:,3,1,6]-v[:,0,1,6])*use).sum(1))


def main():
    proj,actual_job=parents()[:2]
    cfg=read(proj)
    rules=sys.argv[1:]
    assert set(rules)<=set(LEVEL) and rules
    cases=verify()
    with parent_file(cfg["prior"],"by.csv").open() as f:
        old={(r["product"],r["block"],r["rule"],r["arm"]):r for r in csv.DictReader(f) if r["shape"]=="inverse"}
    with parent_file(actual_job,"all.csv").open() as f:
        actual={(r["id"],r["arm"]):r for r in csv.DictReader(f)}
    by=[];summary=[];relative=[];controls=[];controlp=[];split=[];splitp=[];change=[]
    for block in cfg["blocks"]:
        data=[trials(proj,p,block) for p in P]
        for rule in rules:
            if block=="64x0" and rule!="T":
                continue
            expired()
            key=dict(block=block,rule=rule)
            pool=defaultdict(list);sample=defaultdict(list);strata=defaultdict(list)
            catalog=[]
            for p,d in zip(P,data,strict=True):
                obs={a:outcomes(d,a,rule) for a in ARMS}
                verify_old(p,block,rule,d,obs,old,actual)
                catalog.append(obs)
                for name,z,law in match(d,obs):
                    pool[name].append(z)
                    sample[name].append(law)
                    controlp.append(dict(**key,product=p,arm=name,**z))
                for name,z in stratum(d,obs):
                    strata[name].append(z)
                    splitp.append(dict(**key,product=p,part=name,**z))
            for k,x in strata.items():
                split.append(dict(**key,part=k,**aggregate(x)))
            for k,x in pool.items():
                row=aggregate(x,("macro",))
                macro=[r["macro"] for r in x]
                ci=total(sample[k])
                assert abs(ci["avg"]-row["gain"])<1.e-10
                controls.append(dict(**key,arm=k,**row,**ci,better=sum(r>1.e-8 for r in macro),
                    min5=(sum(macro)-max(macro))/5,max5=(sum(macro)-min(macro))/5))
            for k in ARMS:
                records=[group[k]["record"][2] for group in catalog]
                for p,r in zip(P,records,strict=True):
                    by.append(dict(**key,arm=k,product=p,**r))
                row=aggregate(records)
                row["within5"]=np.prod([r["within5"] for r in records])
                summary.append(dict(**key,arm=k,**row))
                if rule!="T":
                    shifts=[]
                    for d,obs in zip(data,catalog,strict=True):
                        t=outcomes(d,k,"T")
                        v=obs[k];w=v["record"][1]
                        detail={}
                        for var in ("call","paid","early","flag"):
                            x,y=t[var],v[var]
                            detail[var+"_up"]=w@(y&~x).sum(1)
                            detail[var+"_down"]=w@(x&~y).sum(1)
                        shifts.append(detail)
                    change.append(dict(**key,arm=k,**aggregate(shifts)))
            cache={}
            for a,b in pairs():
                parts=defaultdict(list);rows=[]
                for p,obs in zip(P,catalog,strict=True):
                    x,y=obs[a]["record"],obs[b]["record"]
                    src=(p,target(a),target(b))
                    if src not in cache:
                        cache[src]=joint(x[0],y[0],*LEVEL[rule])
                    detail,h=comparison(x,y,cache[src])
                    detail["macro"]=x[2]["macro_half"]-y[2]["macro_half"]
                    rows.append(detail)
                    for k,v in h.items():
                        parts[k].append(v)
                q=aggregate(rows,("macro",))
                ci=total(parts["half"])
                assert abs(q["geo"]+q["one"]-ci["avg"])<1.e-10
                relative.append(dict(**key,arm=a,ref=b,**q,**ci))
            print(block,rule,len(summary),flush=True)
    for name,items in dict(summary=summary,by=by,paired=relative,matched=controls,matched_by=controlp,
                           parts=split,parts_by=splitp,shifts=change).items():
        if items:
            table(name+".csv",items)
    if "T" in rules:
        first={v["arm"]:v for v in summary if v["block"]=="8x0" and v["rule"]=="T"}
        assert (first["union11"]["paid"],first["union11"]["half"])==(69,128)
        assert (first["display11"]["paid"],first["display11"]["half"])==(36,125)
    save("summary.json",dict(source=proj,checked=actual_job,rules=rules,arms=ARMS,ranks_checked=cases,
         records=len(summary),pairs=len(relative),matched=len(controls)))

if __name__=="__main__":
    main()
