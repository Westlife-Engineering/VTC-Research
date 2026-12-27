"""MI03. Read shared and question-conditioned answers after collection closes."""
import numpy as np
from common import parent_file,read_jsonl,save
from multitask.panel import panel
from prefixreuse.audit2 import grade_event,counts,draw,group,clocks
from scorecard import parents,read,table,metric,dump_metrics

KINDS="USOT"
ACTUAL=("pre","post","full")


def collect(job,rows,events,cfg):
    all_rows=[]
    costs=[]
    spans=[]
    for i,(row,event) in enumerate(zip(rows,events,strict=True)):
        assert row["id"]==event["id"] and event["qids"]==[q["id"] for q in row["questions"]]
        q=len(row["questions"])
        for j,ends in enumerate(event["ends"]):
            assert tuple(ends)==tuple(KINDS) and ends["U"]==9 and ends["T"]-ends["O"]==4
            n=0
            for k in KINDS:
                spans.append(dict(i=i,j=j,kind=k,width=ends[k]-n,prefix=ends[k]))
                assert ends[k]>n
                n=ends[k]
        for k in KINDS:
            blocks=[b for b in event["blocks"] if b["kind"]==k]
            setup={m:0. for m in ("pre","full","cut")}
            times={m:[] for m in ACTUAL}
            assert len(blocks)==(1 if k=="U" else q)
            seen=[]
            for block in blocks:
                assert block["reverse"]==i%2
                for name in setup:
                    setup[name]+=block["clocks"][name]
                for label,record in block["events"].items():
                    j=int(label)
                    assert block["after"]==event["ends"][j][k]
                    seen.append(j)
                    modes=set(ACTUAL)
                    if k=="T":
                        modes.update(("copy","text",*(name+t for name in ("add","drop") for t in KINDS)))
                        assert block["digests"]["copy"]==block["digests"]["pre"]
                        for f in ("answer","digest"):
                            assert record["copy"][f]==record["pre"][f]
                    assert set(record)==modes
                    for mode,values in record.items():
                        info=grade_event(row,row["questions"][j],values,cfg["tokens"])
                        z=dict(i=i,j=j,kind=k,mode=mode,arm="local",source=row["source"],status=row["status"],**info)
                        all_rows.append(z)
                        if mode in ACTUAL:
                            times[mode].append(z)
            assert sorted(seen)==list(range(q))
            for m,y in times.items():
                build=setup["pre" if m=="pre" else "full"]
                cut=setup["cut"] if m=="post" else 0.
                mem=[(b["after"]+(272 if m=="full" else 125))*36864 for b in blocks]
                ask=counts(y,"prefill")
                gen=counts(y,"generate")
                costs.append(dict(i=i,source=row["source"],arm="local",kind=k,mode=m,rev=i%2,
                    questions=q,builds=len(blocks),prepare=build,cut=cut,ask=ask,gen=gen,tokens=counts(y,"length"),
                    ttft=build+cut+ask,total=build+cut+ask+gen,bytes_min=min(mem),bytes_max=max(mem)))
    return all_rows,costs,spans


def compare(raw):
    idx={(z["i"],z["j"],z["kind"],z["mode"]):z for z in raw}
    assert len(idx)==len(raw)
    def get(t,m,k=None):
        return idx[(t["i"],t["j"],k or t["kind"],m)]
    scores=[]
    contrasts=[]
    for (k,m),vals in sorted(group(raw,"kind","mode").items()):
        def pre(t):
            return get(t,"pre")
        def full(t):
            return get(t,"full")
        for scope in ("all","abnormal","normal",*sorted(set(t["task"] for t in vals)),
                      *sorted(set("source."+t["source"] for t in vals))):
            y=[t for t in vals if scope in ("all",t["status"],t["task"],"source."+t["source"])]
            if not y:
                continue
            sub=group(y,"i")
            meta=dict(kind=k,mode=m,scope=scope,n=len(y),items=len(sub))
            s=dict(**meta,**{field:counts(y,field) for field in ("hit","valid","token","strict","tie","limit")},
                 complete=sum(all(t["hit"] for t in s) for s in sub.values()),
                 resp=sum(t["resp"]!=pre(t)["resp"] for t in y),
                 won=sum(t["hit"]>pre(t)["hit"] for t in y),
                 lost=sum(t["hit"]<pre(t)["hit"] for t in y),
                 toward=sum(t["resp"]==full(t)["resp"]!=pre(t)["resp"] for t in y),
                 away=sum(t["resp"]!=full(t)["resp"]==pre(t)["resp"] for t in y),
                 margin=counts(y,"margin")/len(y),
                 abs_full=np.mean([abs(t["margin"]-full(t)["margin"]) for t in y]),
                 abs_pre=np.mean([abs(t["margin"]-pre(t)["margin"]) for t in y]),
                 diff_full=sum(t["resp"]!=full(t)["resp"] for t in y),
                 diff_text=sum(t["resp"]!=get(t,"text","T")["resp"] for t in y),
                 diff_postT=sum(t["resp"]!=get(t,"post","T")["resp"] for t in y))
            if m in ACTUAL:
                s["diff_selfT"]=sum(t["resp"]!=get(t,m,"T")["resp"] for t in y)
                s["max_letterT"]=max(np.max(abs(t["score"]-get(t,m,"T")["score"])) for t in y)
            scores.append(s)
            if scope!="all":
                continue
            for field in ("hit","margin","abs_full"):
                def metric_at(t,mode,c=None):
                    r=get(t,mode,c)
                    if field=="abs_full":
                        return abs(r["margin"]-get(t,"full",c)["margin"])
                    return r[field]
                # Evidence measured relative to the same cut and short prefix.
                def vector(t):
                    return metric_at(t,m)-metric_at(t,"pre")
                def append(term,func):
                    d,lo,hi=draw(y,func,field!="hit")
                    contrasts.append(dict(**meta,field=field,term=term,value=d,lo=lo,hi=hi))
                    return d
                if m not in ("copy","pre"):
                    append("minus_pre",vector)
                if m=="post" and k!="U":
                    last=KINDS[KINDS.index(k)-1]
                    for ref in dict.fromkeys(("U",last)):
                        append("minus_"+ref,lambda t:vector(t)-metric_at(t,"post",ref)+metric_at(t,"pre",ref))
                if m.startswith("add"):
                    def remove(t):
                        return metric_at(t,"text")-metric_at(t,"drop"+m[-1])
                    u=append("removed",remove)
                    v=append("orders",lambda t:(vector(t)+remove(t))/2)
                    w=append("interaction",lambda t:remove(t)-vector(t))
                    assert np.isclose(w,2*(u-v))
    return scores,contrasts


def main():
    pilot,ref,job=parents()[:3]
    cfg=read(job)
    assert cfg["inputs"][:2]==[pilot,ref] and cfg["arm"]=="local" and cfg["kinds"]==KINDS
    assert cfg["tokens"]==read(ref)["tokens"]
    rows=panel(pilot,"pilot")[:cfg["items"]]
    records=read_jsonl(parent_file(job,"events.jsonl"))
    raw,costs,spans=collect(job,rows,records,cfg)
    assert len(raw)==22*cfg["questions"] and len(spans)==4*cfg["questions"]
    scores,contrasts=compare(raw)
    times=[]
    for rev in (-1,0,1):
        s=[z for z in costs if rev in (-1,z["rev"])]
        if s:
            timing,_=clocks(s,[])
            times.extend(dict(rev=rev,**t) for t in timing)
    widths=[dict(kind=k,n=len(s),width=counts(s,"width")/len(s),minimum=min(t["width"] for t in s),
                 maximum=max(t["width"] for t in s),after=counts(s,"prefix")/len(s))
              for (k,),s in group(spans,"kind").items()]
    for name,data in dict(segment_score=scores,segment_diff=contrasts,segment_time=times,
                         segment_width=widths,raw=raw,charges=costs,spans=spans).items():
        table(name+".csv",data)
    dump_metrics([metric("MI03","mmad",z["kind"]+"."+z["mode"],"hit",
                  z["hit"],"answers","segment_score.csv") for z in scores if z["scope"]=="all"])
    save("summary.json",dict(inputs=parents(),items=len(rows),questions=cfg["questions"],
         probe=cfg["probe"],answers=len(raw),seed=2481,draws=4096))


if __name__=="__main__":
    main()
