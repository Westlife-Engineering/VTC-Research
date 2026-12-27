"""MC03. Read primary and crossed decisions after all jobs are frozen."""
from collections import defaultdict
import sys
import numpy as np
from common import OUT,PRODUCTS,EXPAND,parent_file,read_jsonl,save,expired
from scorecard import read,parents,table,metric,dump_metrics
from evidence.verify import load_map,mask_cells
from semanticpair.extract import responses
from semanticpair.design import WORDS,CODES,blind_order
from bias.exchange import pair_table,propose
from spillover.natural import ARMS,REG,assign

ALL=PRODUCTS+EXPAND
METHODS=ARMS+("other3",)
RATIOS=("D","N","Q","C","common","abs_C","abs_Q","distinct","D_main","N_main","Q_main",
        "C_main","D_label","D_slot","D_unbound","D_abs_label","D_abs_slot","D_abs_unbound","D_abs_bound",
        "N_label","N_slot","N_unbound","N_abs_label","N_abs_slot","N_abs_unbound","N_abs_bound")
COUNT=("single","free","tie","normal_h","dual","joint","all8","D_pair","D_all","reverse","recode","reverse_recode",
        "D_swap","D_balanced","Q_positive","N_balanced","red_U","blue_U","primary_left")
FIELDS=COUNT+RATIOS
PAIRS=(("target","full"),("target","other3"),("target","opposite"),("target","omit"),
       ("mid","full"),("flip","full"),("repeat","full"),("repeat","target"),("omit","full"),
       ("other3","full"),("mid","target"),("flip","target"))


def outcome(events,labels,arm):
    pack=[]
    for r in events:
        sub={k[len(arm)+1:]:v for k,v in r["obs"].items() if k.startswith(arm+".")}
        assert len(sub)==8 and {w+"."+c for w in WORDS for c in CODES}==set(sub)
        pack.append(dict(primary=r["primary"],order=r["order"],obs=sub))
    arr=responses(pack,labels)
    d,n,r,b=(arr[w] for w in ("defective","normal","red","blue"))
    first=next(z for z in pack if z["primary"])
    assert first["order"] in (1,-1)
    s=first["obs"]["defective.LR.p.p"]["gap"]
    assert first["order"]*s==d["single"]
    row=dict(single=d["single"]>0,tie=d["single"]==0,free=d["free"]>0,normal_h=n["single"]<0,
        primary_left=s>0,dual=d["single"]>0 and n["single"]<0,
        D_pair=d["single"]>0 and d["reverse"]>0,D_all=d["unanimous"]==1,
        joint=all(d[j]>0 and n[j]<0 for j in ("single","reverse")),
        all8=d["unanimous"]==1 and n["unanimous"]==-1,
        reverse=d["reverse"]>0,recode=d["recode"]>0,reverse_recode=d["both"]>0,
        D_swap=d["swap"]>0,D_balanced=d["balanced"]>0,N_balanced=n["balanced"]<0,
        red_U=r["single"]>0,blue_U=b["single"]>0)
    for sign,where in (("_main","swap"),("","balanced")):
        row["D"+sign]=d[where]
        row["N"+sign]=n[where]
        row["Q"+sign]=(d[where]-n[where])/2
        row["C"+sign]=(r[where]-b[where])/2
    row.update(common=(row["D"]+row["N"])/2,Q_positive=row["Q"]>0,
              abs_C=abs(row["C"]),abs_Q=abs(row["Q"]),distinct=row["Q"]-abs(row["C"]))
    for key,word in (("D","defective"),("N","normal")):
        M=np.array([[1,1,1,1],[1,-1,1,-1],[1,1,-1,-1],[1,-1,-1,1]])
        seq={z["order"]:z["obs"] for z in pack}
        z=np.array([seq[o][word+"."+c]["gap"] for o in (1,-1) for c in CODES])
        u=M@z/4
        np.testing.assert_allclose(M.T@u,z)
        assert np.isclose(u[3],row[key])
        for k,v in zip(("label","slot","unbound","bound"),u,strict=True):
            row[key+"_abs_"+k]=abs(v)
            if k!="bound":
                row[key+"_"+k]=v
    assert set(row)==set(FIELDS)
    return np.array([row[k] for k in FIELDS],float)


def records(job,audit,use_masks=True):
    cfg=read(job)
    assert cfg["probe"]==audit and cfg["arms"]==list(ARMS)
    old=read(cfg["old"])
    assert cfg["protocol"]==old["protocol"] and cfg["source"]==old["parents"][2]
    p,side,rows,h,g,names,maps=load_map(cfg["source"])
    assert p==cfg["part"] and side==392
    allrows=rows+h
    source=maps[:,names.index("16.raw.eight")]
    current=read_jsonl(parent_file(job,"events.jsonl"))
    prev=read_jsonl(parent_file(cfg["old"],"events.jsonl"))
    pc={(r["j"],r["order"]):r for r in prev if r["loc"]=="hot" and r["shade"]=="rgb"}
    cc={(r["j"],r["order"]):r for r in current}
    assert len(current)==len(cc)==2*cfg["paired"]
    pairs=pair_table(rows,h,g)
    assert len(pc)==2*len(pairs)
    data=[]
    for j,(kind,u,v) in enumerate(pairs):
        if audit and j not in (0,len(pairs)-1):
            continue
        ids=[allrows[i]["id"] for i in (u,v)]
        a,b=source[u],source[v]
        t=blind_order(ids)
        q,heat=assign(a,b,pc[j,t])
        hot=propose(a,b)[0]["hot"]
        events=[cc[j,t],cc[j,-t]]
        for e in events:
            y=pc[j,e["order"]]
            assert e["kind"]==kind and e["product"]==p and e["ids"]==ids
            assert (e["q"],e["heat"],e["window"])==(q,heat,hot)
            assert e["primary"]==(e["order"]==t)==y["primary"]
            assert y["hash"]==e["image"] and len(e["obs"])==len(ARMS)*8
            for k,val in y["obs"].items():
                assert e["obs"]["full."+k]==val
        vis=kind=="visibility"
        meta=dict(product=p,j=j,vis=vis,order=t,q=q,tie=int(heat.count(max(heat))>1))
        if vis:
            assert allrows[v]["matched_id"]==ids[0]
            meta.update(near=allrows[v]["time_gap"]<=300,tiny=bool(allrows[u]["tiny"]))
            if not audit and use_masks:
                count=mask_cells([allrows[u]],14)[0]
                n=count[hot[q]]
                m=count[hot].sum()
                assert 0<=n<=m<=count.sum()
                meta.update(hit=n>0,hot=m>0,coverage=n/count.sum(),hotcoverage=m/count.sum())
        x=np.stack([outcome(events,cfg["protocol"]["labels"],key) for key in ARMS])
        extra=x[[ARMS.index(k) for k in REG[1:]]].mean(0)
        data.append((meta,np.vstack([x,extra])))
        expired()
    assert len(data)==len(current)//2
    return data


def scope(meta):
    x=["visible" if meta["vis"] else "normal"]
    if meta["vis"]:
        x.append("u_first" if meta["order"]==1 else "u_second")
        if meta["near"]:
            x.append("near")
        if meta["tiny"]:
            x.append("tiny")
        if "hit" in meta:
            x.append("target_hit" if meta["hit"] else "rest_hit" if meta["hot"] else "outside")
            if meta["hot"]:
                x.append("hot")
    return x


def main():
    audit="probe" in sys.argv
    if "preview" in sys.argv:
        jobs=parents()[:2]
        checks=[]
        for job in jobs:
            out=records(job,False,use_masks=False)
            for vis in (True,False):
                subset=[v for m,v in out if m["vis"]==vis]
                for i,label in enumerate(METHODS):
                    vals=np.stack(subset)[:,i]
                    checks.append(dict(product=read(job)["part"],visible=vis,arm=label,n=len(vals),
                          **{f:(vals[:,j].sum() if f in COUNT else vals[:,j].mean()) for j,f in enumerate(FIELDS)}))
        table("preview.csv",checks)
        save("summary.json",dict(probe=True,preview=True,jobs=jobs,fields=FIELDS))
        return
    jobs=parents()[:1 if audit else 6]
    if not audit:
        assert tuple(read(j)["part"] for j in jobs)==ALL
        prior=parents()[6]
        assert read(prior)["probe"]
        small=read_jsonl(parent_file(prior,"events.jsonl"))
        full=read_jsonl(parent_file(jobs[0],"events.jsonl"))
        assert small==full[:2]+full[-2:]
        assert read(prior,"checks.json")==read(jobs[0],"checks.json")
    lengths=[]
    for job in jobs:
        c=read(job,"checks.json")
        for arm,n in zip(ARMS,(64,16,16,16,16,48,64,64,64),strict=True):
            for word in WORDS:
                for code in CODES:
                    key=word+"."+code
                    if arm in REG or arm=="omit":
                        row=c[arm+"."+key]
                        assert len(row["coords"])==2*n and len(set(row["coords"]))==2*n
                        size=row["first"]
                    else:
                        row=c[arm][key]
                        size=row["first_length"]
                        if arm=="full":
                            assert row["logits"]==c["native."+key]
                    assert size==45+2*n
            lengths.append(dict(product=read(job)["part"],arm=arm,vision=2*n,text=45,total=45+2*n,
                              prompts=8,items=read(job)["paired"]))
    table("lengths.csv",lengths)
    items=sum((records(j,audit) for j in jobs),[])
    assert len(items)==(2 if audit else 286)
    tags,data=zip(*items,strict=True)
    x=np.stack(data)
    np.savez_compressed(OUT/"paired.npz",x=x)
    table("meta.csv",tags)
    if audit:
        save("summary.json",dict(probe=True,jobs=jobs,items=len(items),arms=METHODS,fields=FIELDS))
        return
    scopes=defaultdict(list)
    for j,z in enumerate(tags):
        for s in scope(z):
            scopes[s].append(j)
    assert [len(scopes[s]) for s in ("visible","normal","near","hot")]==[172,114,163,89]
    mapping=[]
    for label,indices in scopes.items():
        obs=[tags[i] for i in indices]
        rec=dict(scope=label,n=len(indices),ties=sum(x["tie"] for x in obs),
                 **{"q"+str(i):sum(int(z["q"]==i) for z in obs) for i in range(4)})
        if label!="normal":
            rec.update(hit=sum(int(z["hit"]) for z in obs),hot=sum(int(z["hot"]) for z in obs),
                       coverage=np.mean([z["coverage"] for z in obs]),hotcoverage=np.mean([z["hotcoverage"] for z in obs]))
        mapping.append(rec)
    table("mapping.csv",mapping)
    assert x[scopes["visible"],0,FIELDS.index("single")].sum()==109
    assert x[scopes["visible"],0,FIELDS.index("tie")].sum()==6
    assert x[scopes["normal"],0,FIELDS.index("single")].sum()==59
    assert x[scopes["visible"],0,FIELDS.index("D_balanced")].sum()==123
    rng=np.random.default_rng(79003)
    totals=[]
    groups=[]
    contrasts=[]
    detail=[]
    def measures(label,p,indices):
        z=x[indices]
        for ix,arm in enumerate(METHODS):
            u=z[:,ix]
            row=dict(scope=label,product=p,arm=arm,n=len(indices))
            row.update({f:(u[:,k].sum() if f in COUNT else u[:,k].mean()) for k,f in enumerate(FIELDS)})
            yield row
    for label,indices in scopes.items():
        expired()
        totals.extend(measures(label,"all",indices))
        z=x[indices]
        draws=[]
        for p in ALL:
            where=[j for j,i in enumerate(indices) if tags[i]["product"]==p]
            if where:
                if label in ("visible","normal","target_hit","rest_hit","outside"):
                    groups.extend(measures(label,p,[indices[j] for j in where]))
                draws.append(rng.choice(where,size=(4096,len(where)),replace=True))
        picks=np.concatenate(draws,1)
        assert picks.shape==(4096,len(indices))
        weight=np.stack([np.bincount(d,minlength=len(indices)) for d in picks])
        for a,b in PAIRS:
            u=z[:,METHODS.index(a)]-z[:,METHODS.index(b)]
            sim=weight@u/len(indices)
            lo,hi=np.quantile(sim,[.025,.975],axis=0)
            for j,k in enumerate(FIELDS):
                change=u[:,j]
                row=dict(scope=label,arm=a,ref=b,field=k,n=len(indices),mean=change.mean(),lo=lo[j],hi=hi[j],
                         plus=(change>0).sum(),minus=(change<0).sum())
                if k in COUNT:
                    row.update(net=change.sum(),gain=np.maximum(change,0).sum(),loss=np.maximum(-change,0).sum())
                contrasts.append(row)
        if label in ("visible","normal"):
            for m in indices:
                for a in METHODS:
                    detail.append(dict(product=tags[m]["product"],j=tags[m]["j"],arm=a,**dict(zip(FIELDS,x[m,METHODS.index(a)]))))
    for name,seq in dict(natural=totals,products=groups,comparisons=contrasts,detail=detail).items():
        table(name+".csv",seq)
    dump_metrics([metric("MC03","six-visible",v["arm"],"single",v["single"],"pairs","natural.csv")
                 for v in totals if v["scope"]=="visible"])
    save("summary.json",dict(jobs=jobs,items=len(items),arms=METHODS,fields=FIELDS,bootstrap=4096,seed=79003,
          samples={k:len(v) for k,v in scopes.items()},queries=sum(read(j)["queries"] for j in jobs)))


if __name__=="__main__":
    main()
