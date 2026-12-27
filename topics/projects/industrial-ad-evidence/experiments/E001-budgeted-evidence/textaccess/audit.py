"""Score MT01 after the same-budget replacement arms have been recorded."""
import numpy as np
import torch
from common import read_jsonl,parent_file,save
from multitask.panel import panel
from multitask.grade import item,TASK
from prefixreuse.audit2 import group,draw
from textaccess.collect import SINGLE,slots,swap
from scorecard import parents,read,table,metric,dump_metrics


def check():
    # Changed positions must be exactly the chosen two out of the entire history.
    seq=torch.arange(2*167*4).reshape(1,2,167,4)
    a=((seq,seq+1),(seq+2,seq+3))
    b=tuple(tuple(x+15 for x in kv) for kv in a)
    for ids in ([2],[3,40]):
        p=swap(a,b,ids)
        for old,delta in zip(a,p,strict=True):
            for state,t in zip(old,delta,strict=True):
                expected=state.clone()
                expected[:,:,[125+j for j in ids]]+=15
                assert torch.equal(expected,t)
                assert t.data_ptr()!=state.data_ptr()


def records(job,cfg):
    cohort=panel(parents()[0],"pilot")[:cfg["items"]]
    event=read_jsonl(parent_file(job,"events.jsonl"))
    layout=read_jsonl(parent_file(cfg["positions"],"roles.jsonl"))[:cfg["items"]]
    assert len(event)==len(cohort)
    tokens=cfg["tokens"]
    rows=[]
    for i,(row,source,index) in enumerate(zip(cohort,event,layout,strict=True)):
        assert row["id"]==source["id"] and source["qids"]==[q["id"] for q in row["questions"]]
        for j,(q,response,rec) in enumerate(zip(row["questions"],source["events"],index["roles"],strict=True)):
            roles=dict(slots(rec))
            actual={name:item(q,r["answer"],tokens) for name,r in response.items()}
            assert set(actual)=={"full","text","pre","addO",*roles}
            assert len(actual)==23
            s,t=rec["slots"]
            assert s["adjacent"] and t["adjacent"] and s["bare"]==t["bare"]
            assert all(x["begin"]-x["dot"]==1 and x["end"]+1==x["newline"] for x in (s,t))
            task=TASK[q["task"]]
            if task=="ad":
                task+=".bad" if row["status"]=="abnormal" else ".good"
            pre,full,opt=actual["pre"],actual["full"],actual["addO"]
            info=dict(i=i,j=j,source=row["source"],task=task,status=row["status"],nopts=rec["num"],
                      breaks="bare" if s["bare"] else "combined",
                      short=sum(a["begin"]==a["end"] for a in (s,t)))
            ends=rec["ends"]
            # Equal index sets are required to give equal complete outputs.
            seen={}
            for m,v in actual.items():
                meta=dict(mode=m,budget=-1)
                if m in roles:
                    positions=tuple(roles[m])
                    if positions in seen:
                        assert response[m]==response[seen[positions]]
                    seen[positions]=m
                    meta.update(budget=len(positions),mean_dist=ends["T"]-np.mean(positions),
                             near=ends["T"]-max(positions),far=ends["T"]-min(positions))
                elif m=="text":
                    meta.update(budget=ends["T"])
                elif m=="addO":
                    meta.update(budget=ends["O"]-ends["S"])
                elif m=="pre":
                    meta.update(budget=0)
                rows.append(dict(**info,**meta,**v,won=v["hit"]>pre["hit"],lost=v["hit"]<pre["hit"],
                     changed=v["resp"]!=pre["resp"],different=v["resp"]!=full["resp"],
                     toward=v["resp"]==full["resp"]!=pre["resp"],
                     away=v["resp"]!=full["resp"]==pre["resp"],
                     abs_full=abs(v["margin"]-full["margin"]),abs_opt=abs(v["margin"]-opt["margin"]),
                     abs_pre=abs(v["margin"]-pre["margin"]),shift=v["margin"]-pre["margin"]))
    return rows


def selections(rows):
    groups=dict(all=rows)
    for name in ("task","breaks","status","source"):
        groups.update({k[0]:z for k,z in group(rows,name).items()})
    groups.update({f"single{int(k[0])}":z for k,z in group(rows,"short").items()})
    groups.update({f"choices{int(k[0])}":z for k,z in group(rows,"nopts").items()})
    return groups


def mean(x,k):
    return np.mean([t[k] for t in x])


def aggregate(rows):
    by_mode=group(rows,"mode")
    score=[]
    distance=[]
    contrasts=[]
    for (mode,),data in sorted(by_mode.items()):
        for scope,g in selections(data).items():
            clusters=group(g,"i")
            meta=dict(scope=scope,mode=mode,items=len(clusters),n=len(g))
            score.append(dict(**meta,complete=sum(all(t["hit"] for t in s) for s in clusters.values()),
                          **{k:sum(t[k] for t in g) for k in ("hit","valid","tie","token","strict","won","lost",
                                       "changed","different","toward","away")},
                          **{k:mean(g,k) for k in ("budget","margin","shift","abs_pre","abs_full","abs_opt")}))
            if "mean_dist" in g[0]:
                distance.append(dict(**meta,**{k:mean(g,k) for k in ("near","far","mean_dist","budget")}))
    idx={(t["i"],t["j"],t["mode"]):t for t in rows}
    assert len(idx)==len(rows)
    pairs=[(m,"pre") for m, in sorted(by_mode) if m!="pre"]
    primary=[("end","newline"),("label","dot"),("begin","dot"),("end","template"),
             ("end","stem"),("end","uniform"),("end","begin"),("newline","template")]
    pairs+=primary+[("last."+m,"first."+m) for m in SINGLE]
    pairs+=[(pos+x,pos+y) for pos in ("last.","first.") for x,y in primary[:3]]
    for a,b in pairs:
        both=("all","bare","combined","single0","single2","choices2","choices4") if (a,b) in primary else ("all",)
        slices=selections(by_mode[a,])
        for scope in both:
            if scope not in slices:
                continue
            v=slices[scope]
            def ref(t):
                return idx[t["i"],t["j"],b]
            if b!="pre":
                assert all(t["budget"]==ref(t)["budget"] for t in v)
            for field in ("hit","margin","abs_full","abs_opt","abs_pre","different"):
                def change(t):
                    return int(t[field])-int(ref(t)[field]) if field=="different" else t[field]-ref(t)[field]
                d,lo,hi=draw(v,change,field not in ("hit","different"))
                contrasts.append(dict(mode=a,ref=b,field=field,scope=scope,items=len(group(v,"i")),
                   n=len(v),up=sum(change(t)>0 for t in v),down=sum(change(t)<0 for t in v),
                   value=d,lo=lo,hi=hi))
    return score,distance,contrasts


def main():
    job=parents()[2]
    cfg=read(job)
    assert cfg["inputs"][:2]==parents()[:2]
    assert cfg["cap"]==8 and cfg["tokens"]==read(parents()[1])["tokens"]
    check()
    rows=records(job,cfg)
    assert len(rows)==23*cfg["questions"]
    scores,dist,contrasts=aggregate(rows)
    for name,data in dict(score=scores,distances=dist,differences=contrasts,raw=rows).items():
        table(name+".csv",data)
    dump_metrics([metric("MT01","mmad",v["mode"],"hit",v["hit"],"answers","score.csv")
                  for v in scores if v["scope"]=="all"])
    save("summary.json",dict(job=job,items=cfg["items"],questions=cfg["questions"],probe=cfg["probe"],
           variants=cfg["variants"],checks=cfg["checks"],seed=2481,draws=4096))


if __name__=="__main__":
    main()
