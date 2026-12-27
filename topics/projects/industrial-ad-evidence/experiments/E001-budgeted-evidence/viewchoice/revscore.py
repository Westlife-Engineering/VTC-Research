"""NM02. Separate question-independent preference from evidence about a particular side."""
import sys

import numpy as np

from common import expired,parent_file,read_jsonl,save
from scorecard import parents,read,table,metric,dump_metrics
from viewchoice.read import panel,ORDERS
from viewchoice.reverse import QUESTIONS,PAIRS,ARMS
from viewchoice.score import TRUTH,FIRST,unpack


def extract(run,p,signatures,info):
    h = read(run)
    assert h["inputs"][0]==h["panel"]==p and h["methods"]==list(ARMS) and h["cap"]==8
    assert h["orders"]==list(map(list,ORDERS)) and h["repeats"]=={k:list(v) for k,v in PAIRS.items()}
    assert info.setdefault("model",h["model"])==h["model"]
    assert info.setdefault("tokens",h["tokens"])==h["tokens"]
    rows = panel(p,h["part"])
    orig = read_jsonl(parent_file(h["inputs"][1],"choices.jsonl"))
    output = read_jsonl(parent_file(run,"reverse.jsonl"))
    assert h["n"]==len(rows) and h["calls"]==len(rows)*36
    checks,items = [],[]
    for i,(d,r,x) in enumerate(zip(rows,orig,output,strict=True)):
        expired()
        assert x["uid"]==r["uid"]==d["uid"] and len(x["cases"])==2
        readings = {}
        for j,(old,z) in enumerate(zip(r["cases"],x["cases"],strict=True)):
            assert len(z["audits"])==(18 if not i and not j else 0)
            checks.extend(z["audits"])
            for scene in PAIRS:
                for q in QUESTIONS:
                    a = z["conditions"][scene][q]
                    assert signatures.setdefault(q,a["templates"])==a["templates"]
                    assert (old["templates"]==a["templates"])==(q=="defect")
                    for arm in ARMS:
                        y = a["arms"][arm]
                        if q=="defect" and scene=="real":
                            assert y==old["arms"][arm]["answers"]
                        readings.setdefault((scene,q,arm),[]).append(
                            [unpack(v,k,m,h["tokens"])[:2] for v,(k,m) in zip(y,ORDERS,strict=True)])
        items.append(dict(uid=d["uid"],part=h["part"],product=d["product"],data=readings))
    assert max(t["err"] for t in checks)<.2
    return items,dict(part=h["part"],n=len(items),replay=len(checks),err=max(t["err"] for t in checks),
                      top=sum(t["top"] for t in checks),prior=24*len(items))


def compare(d,c):
    # Displacement is positive if the response favors the longer side, for either question.
    def delta(t):
        return (t["copy0"][...,0]-t["copy1"][...,0])/2
    sd,sc = delta(d),delta(c)
    return dict(defect=sd,clean=sc,shared=(sd+sc)/2,polarity=(sd-sc)/2)


def select(arr,scene,q):
    if scene=="real":
        return {arm:arr[scene,q,arm] for arm in ARMS}
    # Both images are identical. Keep only one input order (both answer orderings)
    # per intervention, removing the two algebraically redundant comparisons.
    stack = {}
    for arm in ARMS:
        x = np.stack([arr[k,q,arm][:,:,:2,:] for k in ("first","other")],2)
        assert x.shape[1:]==(2,2,2,2)
        idx = np.arange(2)
        stack[arm] = x[:,idx,idx if scene=="marked" else 1-idx]
    return stack


def report(data,group):
    n = len(data)
    draws = np.random.default_rng(271629).integers(n,size=(5000,n))
    def stat(x):
        x = np.asarray(x).reshape(n,-1).mean(1)
        a,b = np.quantile(x[draws].mean(1),[.025,.975])
        return dict(avg=float(x.mean()),lo=a,hi=b,positive=int((x>0).sum()),negative=int((x<0).sum()))
    z = {k:np.array([d["data"][k] for d in data]) for k in data[0]["data"]}
    assert all(a.shape==(n,2,4,2) for a in z.values())
    effects,changes,real,checks = [],[],[],[]
    # Reversal of the input order together with the allocation is a redundant
    # input within duplicates. Report numerical and selection discrepancies.
    for scene in ("first","other"):
        for q in QUESTIONS:
            for a,b in (("mean","mean"),("copy0","copy1")):
                s,t = z[scene,q,a],z[scene,q,b][:,:,[2,3,0,1]]
                checks.append(dict(group=group,scene=scene,q=q,arm=a,n=n,total=n*8,
                                   diff=float(np.abs(s[...,0]+t[...,0]).max()),
                                   mismatch=int((s[...,1]!=-t[...,1]).sum())))
    for scene in ("real","marked","unmarked"):
        defect,clean = [select(z,scene,q) for q in QUESTIONS]
        d = compare(defect,clean)
        size = int(d["shared"].size)
        for k,v in d.items():
            effects.append(dict(group=group,scene=scene,arm=k,n=n,total=size,**stat(v)))
        for q,a in zip(QUESTIONS,(defect,clean),strict=True):
            u,w = a["copy0"][...,1],a["copy1"][...,1]
            changes.append(dict(group=group,scene=scene,arm=q,n=n,total=size,
                                to_more=int(((u==1)&(w==-1)).sum()),to_less=int(((u==-1)&(w==1)).sum()),
                                stayed=int(((u==w)&(w!=0)).sum()),invalid=int(((u==0)|(w==0)).sum())))
        if scene!="real":
            continue
        for arm in ARMS:
            a,b = defect[arm],clean[arm]
            u,v = a[...,1],b[...,1]
            du,cu = a[...,0],b[...,0]
            truth = TRUTH[None,:,:]
            invert = ((u!=0)&(u==-v))
            strict = (u*truth==1)&(v*truth==-1)
            real.append(dict(group=group,arm=arm,n=n,total=u.size,
                             d_hit=int((u*truth==1).sum()),c_hit=int((v*truth==-1).sum()),
                             invert=int(invert.sum()),both=int(strict.sum()),all_both=int(strict.all((1,2)).sum()),
                             d_effect=float((du*truth).mean()),c_effect=float((-cu*truth).mean()),
                             d_first=float((du*FIRST).mean()),c_first=float((cu*FIRST).mean()),
                             d_valid=int((u!=0).sum()),c_valid=int((v!=0).sum())))
    return effects,changes,real,checks


def main():
    ids = parents()
    signatures,info,items,checks = {},{},[],[]
    for run in ids[1:1+int(sys.argv[1])]:
        data,audit = extract(run,ids[0],signatures,info)
        items.extend(data)
        checks.append(audit)
    assert len({r["uid"] for r in items})==len(items)
    groups = [("all",items)]
    if len(checks)>1:
        groups.extend((name,[d for d in items if d["part"]==name]) for name in ("pilot","rest"))
    all_results = [report(r,t) for t,r in groups]
    for name,rows in zip(("effects","changes","real","duplicate"),zip(*all_results,strict=True),strict=True):
        table(name+".csv",[v for chunk in rows for v in chunk])
    table("checks.csv",checks)
    dump_metrics([metric("reverse questions "+info["model"],"dev/visibility",v["arm"],"toward_rich",v["avg"],
                         "logit","effects.csv") for v in all_results[0][0] if v["scene"]=="real"])
    save("summary.json",dict(inputs=ids,n=len(items),signatures=signatures,panels=checks,
                             unit="two paired objects",interval="pairs B=5000 percentile seed=271629",**info))


if __name__=="__main__":
    main()
