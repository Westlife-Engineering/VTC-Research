"""MV01. Reuse MQ01 letter logit contrasts. Group the resampling by image."""
from pathlib import Path
import runpy

import numpy as np

from attentionqa.score import onearm
from common import parent_file,read_jsonl,save
from crossmass.weights import ARMS
from multitask.grade import bootstrap,TASK
from multitask.panel import panel
from scorecard import dump_metrics,metric,parents,read,table


def entries(raw):
    h=read(raw)
    assert h["model"]=="LLaVA7" and h["arms"]==list(ARMS) and h["audited_layers"]==32
    rows=panel(h["panel"],"pilot","0123")
    obs=read_jsonl(parent_file(raw,"mass.jsonl"))
    assert len(obs)==len(rows)==h["n"]==24
    tokens=h["tokens"]
    assert len(set(tokens))==5
    audits=[]
    native=[]
    outputs=[]
    for r,ex in zip(rows,obs,strict=True):
        assert r["id"]==ex["id"] and r["sha256"]==ex["image"] and r["reference_sha256"]==ex["normal"]
        assert ex["questions"]==[q["id"] for q in r["questions"]]
        assert ex["options"]==[len(q["options"]) for q in r["questions"]]
        n=len(ex["questions"])
        for role in ("query","reference"):
            d=ex[role]
            assert list(d)==list(ARMS)
            for name in ARMS:
                b=d[name]
                assert len(b["pair"])==len(b["top"])==n and b["k"]==(576 if name=="full" else 144)
                ref=d["tight_mean" if name.startswith("tight_") else "mean"]
                if name!="full":
                    assert all(b[k]==ref[k] for k in ("content","position","layout"))
            assert d["mean"]["content"]==d["tight_mean"]["content"]
            assert d["mean"]["layout"]!=d["tight_mean"]["layout"]
            for arm,test in ex["audit"][role].items():
                target=native if arm=="native" else audits
                target.append(dict(id=r["id"],role=role,arm=arm,questions=n,**test))
        for i,q in enumerate(r["questions"]):
            task=TASK[q["task"]]
            if task=="ad":
                task += ".bad" if r["status"]=="abnormal" else ".good"
            num=len(q["options"])
            goal=tokens[ord(q["answer"])-ord("A")]
            by={}
            for arm in ARMS:
                m=onearm(ex,arm,i,q)
                top=ex["query"][arm]["top"][i]
                other=ex["reference"][arm]["top"][i]
                m.update(valid=int(top in tokens[:num]),normal_valid=int(other in tokens[:num]),
                         first=int(top==goal),r_first=int(other==goal),
                         changed=int(top!=other),ref_mass=ex["reference"][arm]["mass"][i])
                # Separate additive effects on either side of the image substitution.
                for role,key in (("query","q"),("reference","r")):
                    z=np.asarray(ex[role][arm]["pair"][i][:num])
                    gold=tokens.index(goal)
                    m[key]=float(z[gold]-np.delete(z,gold).mean())
                assert abs(m["q"]-m["r"]-m["response"])<1e-10
                by[arm]=m
            for arm,m in by.items():
                m["full_error"]=abs(m["response"]-by["full"]["response"])
            outputs.append((r,task,q["id"],by))
    assert len(native)==8 and len(audits)==144 and len(outputs)==h["questions"]==119
    return outputs,native,audits


def summarize(data,label):
    byid={r["id"]:r["source"] for r,_,_,_ in data}
    idx={k:i for i,k in enumerate(byid)}
    ids=[idx[r["id"]] for r,_,_,_ in data]
    draws=bootstrap(list(byid.values()))
    den=np.bincount(ids)[draws].sum(1)
    raw={a:{k:np.array([b[a][k] for r,t,q,b in data]) for k in data[0][-1][a]} for a in ARMS}
    sums=("yes","tie","normal_yes","relative","valid","normal_valid","first","r_first","changed")
    ans=[]
    moves=[]
    for arm in ARMS:
        row=dict(group=label,arm=arm,n=len(data),images=len(byid))
        for k,v in raw[arm].items():
            row[k]=v.sum() if k in sums else v.mean()
        ans.append(row)
        baselines=[("tight_mean" if arm.startswith("tight_") else "mean")]
        if arm in ("post","tight_post"):
            baselines.append(arm.replace("post","visual"))
        if arm.startswith("tight_"):
            baselines.append(arm.removeprefix("tight_"))
        for ref in baselines:
            if arm==ref:
                continue
            for key in ("response","q","r","yes","first","full_error","size"):
                diff=raw[arm][key]-raw[ref][key]
                total=np.bincount(ids,weights=diff)
                samples=total[draws].sum(1)/den
                lo,hi=np.percentile(samples,[2.5,97.5])
                moves.append(dict(group=label,arm=arm,ref=ref,measure=key,n=len(ids),
                                  delta=diff.mean(),lo=lo,hi=hi,up=(diff>0).sum(),down=(diff<0).sum(),
                                  image_up=(total>0).sum(),image_down=(total<0).sum()))
    return ans,moves


def profile(abnormal):
    # Count how often the joint directional hypothesis holds on the same unit.
    image={r["id"]:r["source"] for r,_,_,_ in abnormal}
    names=list(image)
    assert len(names)==16
    source=np.array(list(image.values()))
    idx=np.array([names.index(r["id"]) for r,_,_,_ in abnormal])
    assert (np.bincount(idx)==5).all()
    draws=bootstrap(list(source))
    for prefix in ("","tight_"):
        z=np.array([[b[prefix+a]["response"] for a in ("mean","post","visual","both")]
                    for _,_,_,b in abnormal])
        m,p,v,b=z.T
        diff=np.stack((p-m,v-m,b-m,p-v,b-p-v+m),axis=1)
        image_avg=np.stack([diff[idx==i].mean(0) for i in range(len(names))])
        for key in ("all",*sorted(set(source))):
            use=np.ones(len(names),bool) if key=="all" else source==key
            u=image_avg[use]
            d=diff[use[idx]]
            row=dict(position=prefix or "original",subset=key,images=len(u),questions=len(d),
                     on_image=int(((u[:,0]>0)&(u[:,1]<0)).sum()),
                     on_question=int(((d[:,0]>0)&(d[:,1]<0)).sum()))
            for j,field in enumerate(("post","visual","both","contrast","interaction")):
                row[field]=u[:,j].mean()
                if key=="all":
                    lo,hi=np.percentile(image_avg[draws,j].mean(1),[2.5,97.5])
                    row[field+"_lo"]=lo
                    row[field+"_hi"]=hi
                else:
                    row[field+"_without"]=image_avg[~use,j].mean()
            yield row


def main():
    test=Path(__file__).resolve().parents[1]/"tests/test_crossmass.py"
    runpy.run_path(str(test))["test_positions_and_causality"]()
    data,native,audits=entries(parents()[0])
    table("native.csv",native)
    table("audits.csv",audits)
    groups={"all":data}
    for r,t,q,b in data:
        for key in (r["status"],t):
            groups.setdefault(key,[]).append((r,t,q,b))
    assert len(groups["abnormal"])==80
    table("direction.csv",list(profile(groups["abnormal"])))
    rows=[]
    changes=[]
    for label,items in groups.items():
        a,m=summarize(items,label)
        rows+=a
        changes+=m
    table("answers.csv",rows)
    table("moves.csv",changes)
    table("items.csv",[dict(image=r["id"],source=r["source"],status=r["status"],task=t,question=q,arm=a,**v)
                       for r,t,q,b in data for a,v in b.items()])
    metrics=[metric("mmad.mv01."+r["group"],"mmad",r["arm"],"response",r["response"],
                    "logit","answers.csv") for r in rows]
    dump_metrics(metrics)
    save("summary.json",dict(inputs=parents(),seed=2481,bootstrap=4096,model="LLaVA7",arms=ARMS,
        images=24,n=len(data),abnormal=80,tests=True,top=sum(a["top"] for a in audits),
        exact=sum(a["exact"] for a in audits),checks=sum(a["questions"] for a in audits),
        pair_max=max(a["pair"] for a in audits),single_native=len(native),single_top=sum(a["batch_top"] for a in native),
        single_pair_max=max(a["batch_pair"] for a in native),groups={k:len(d) for k,d in groups.items()}))


if __name__=="__main__":
    main()
