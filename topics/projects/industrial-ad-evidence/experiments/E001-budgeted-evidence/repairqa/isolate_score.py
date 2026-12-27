"""NQ03. Read all action-word treatments, score both reports and test the negative controls."""
from collections import defaultdict
import numpy as np

from common import parent_file,read_jsonl,save
from repairqa.control import TOKENS,parse_control,semantic_gap,action
from repairqa.isolate import readers,prompts,ROWS,CASES,PLAIN,VIS,METHODS
from scorecard import parents,read,table,metric,dump_metrics


def matrix(values):
    assert len(values)==8
    assert all(len(r["tokens"])<=10 and np.isfinite(r["scores"]).all() for r in values)
    preds=[parse_control(r["raw"],"word",o) for r,(_,f,d,o) in zip(values,CASES)]
    gaps=[semantic_gap(r["scores"],f,o,d) for r,(_,f,d,o) in zip(values,CASES)]
    gold=[action(int(t)-6,d) for t,_,d,_ in CASES]
    reshape=lambda v:np.asarray(v).reshape(2,2,2)
    return dict(choice=reshape(preds),ok=reshape(preds)==reshape(gold),
                gap=reshape(gaps),scores=np.array([r["scores"] for r in values]),
                tokens=tuple(tuple(r["tokens"]) for r in values))


def compare(checks,arm,ref,x,y):
    checks[arm,ref].append((sum(a==b for a,b in zip(x["tokens"],y["tokens"])),
                            np.abs(x["scores"]-y["scores"]).max(),np.abs(x["gap"]-y["gap"]).max()))


def collect(panel,rid,tests):
    meta=read(rid)
    assert meta["inputs"][0]==panel and read(tests)["tests"]==16
    scope=read(panel)
    fields,old=scope["inputs"][:2]
    assert meta["prompts"]==prompts() and meta["words"]==list(TOKENS) and len(meta["checks"])==2
    images,good=readers(panel)
    raw=read_jsonl(parent_file(rid,"access.jsonl"))
    assert [r["ticket"] for r in raw]==[a["ticket"] for a in images]+[good["ticket"],"gray"]
    byticket={q["ticket"]:q for q in read_jsonl(parent_file(fields,"review.jsonl"))}
    origins={r["ticket"]:r for r in read_jsonl(parent_file(old,"control.jsonl"))}
    reports=np.array([int(byticket[r["ticket"]]["delta"]>0) for r in images])
    assert reports.sum()==4
    assert len({
               (byticket[r["ticket"]]["part"],byticket[r["ticket"]]["delta"]) for r in images})==8
    sources=defaultdict(list)
    controls=defaultdict(list)
    plain=read(rid,"text.json")
    assert set(plain)==set(PLAIN)
    for k in PLAIN:
        sources["fixed","text",k].append(matrix(plain[k]["answers"]))
    def previous(segments):
        vals=[r for batch in segments for r in batch["answers"]]
        return matrix([vals[j] for j in ROWS])
    base=previous(read(old,"blind-control.json"))
    compare(controls,"text","NQ02",sources["fixed","text","text"][0],base)
    full={}
    for name in METHODS:
        key=read(rid,"zero-"+name+".json")
        for mode,r in key.items():
            sources["zero",name,mode].append(matrix(r["answers"]))
        full[name]=sources["zero",name,"sealed"][0]
    calls=6+2+2*len(VIS)
    for i,u in enumerate(raw):
        source="real" if i<8 else "good" if i==8 else "gray"
        for name in METHODS:
            entry=u["inputs"][name]
            modes=entry["modes"]
            assert set(modes)==(set(VIS) if i<2 else {"native","sealed","skip_end","only_end"})
            calls+=len(modes)
            for mode,r in modes.items():
                if mode!="native":
                    assert len(r["steps"])==max(len(x["tokens"]) for x in r["answers"])
                    assert all(v==r["steps"][0]+j for j,v in enumerate(r["steps"]))
                a=matrix(r["answers"])
                sources[source,name,mode].append(a)
                if source=="real" and mode=="native":
                    compare(controls,name,"NQ02",a,previous(origins[u["ticket"]]["arms"][name]))
                if mode=="sealed":
                    compare(controls,name,"sealed_vs_zero_sealed",a,full[name])
    assert calls==meta["calls"]
    for (source,arm,mode),vals in list(sources.items()):
        if mode=="open":
            assert len(vals)==(2 if source=="real" else 1)
            for a,b in zip(vals,sources[source,arm,"native"][:len(vals)],strict=True):
                compare(controls,arm,"open_vs_native",a,b)
        if mode in ("sealed","sealed_all"):
            target="marks16" if mode=="sealed" else "gap16"
            for a in vals:
                compare(controls,arm,mode+"_vs_"+target,a,sources["fixed","text",target][0])
    checks=[dict(arm=arm,ref=ref,n=8*len(vals),same=sum(a for a,b,c in vals),
                 maxlogit=max(b for a,b,c in vals),maxgap=max(c for a,b,c in vals))
            for (arm,ref),vals in controls.items()]
    # Compare each fixed control with all already measured responses.
    # This is agreement, never an independent sample of fixed controls.
    fixed=[]
    assert len(origins)==48
    for width in METHODS:
        old_answers=[previous(x["arms"][width]) for x in origins.values()]
        choice=np.stack([v["choice"] for v in old_answers])
        gap=np.stack([v["gap"] for v in old_answers])
        for (source,arm,mode),vals in sources.items():
            if source=="real" or arm not in (width,"text"):
                continue
            value,=vals
            agreement=choice==value["choice"]
            fixed.append(dict(source=source,width=width,mode=mode,n=48,comparisons=choice.size,
                           match=agreement.sum(),all_match=agreement.all((1,2,3)).sum(),
                           absolute=np.abs(gap-value["gap"]).mean()))
    table("isofixed.csv",fixed)
    return sources,reports,checks


def one(key,vals,reports):
    source,arm,mode=key
    n=len(vals)
    mat=lambda name:np.stack([a[name] for a in vals])
    ok=mat("ok")
    actions=mat("choice")
    margin=mat("gap")
    same=(actions==actions[:1]).all(0)
    meta=dict(source=source,arm=arm,mode=mode,n=n)
    row=dict(**meta,questions=8*n,valid=(actions>=0).sum(),correct=ok.sum(),perfect=ok.all((1,2,3)).sum(),
             repair=ok[:,:,0,:].sum(),copy=ok[:,:,1,:].sum(),remove=(actions==1).sum(),
             follow=ok.all(1).sum(),both_orders=ok.all(3).sum(),vary=(~same).sum(),
             spans=np.ptp(margin,axis=0).mean(),variants=len({v["tokens"] for v in vals}))
    if source=="real":
        idx=np.arange(n)
        m=reports[:n]
        for label,pick in (("true",m),("wrong",1-m)):
            use=ok[idx,pick]
            row[label+"_report"]=use.sum()
            row[label+"_four"]=use.all((1,2)).sum()
            row[label+"_photo"]=use.sum() if label=="true" else ((~use)&(actions[idx,pick]>=0)).sum()
    rows=[]
    for i,task in enumerate(("repair","copy")):
        for o in (0,1):
            z=margin[:,:,i,o]
            change=z[:,1]-z[:,0]
            rows.append(dict(**meta,task=task,order=o,reported5=ok[:,0,i,o].sum(),
                 reported7=ok[:,1,i,o].sum(),follow=ok[:,:,i,o].all(1).sum(),
                 gap5=z[:,0].mean(),gap7=z[:,1].mean(),gap_change=change.mean(),
                 low=change.min(),high=change.max(),positive=(change>0).sum()))
    return row,rows


def main():
    ids=parents()
    src,rep,checks=collect(*ids[:3])
    totals,byq=[],[]
    for key,values in src.items():
        row,detail=one(key,values,rep)
        totals.append(row)
        byq+=detail
    table("isolate.csv",totals)
    table("isotasks.csv",byq)
    table("isocheck.csv",checks)
    dump_metrics([metric("mmad.access","mmad",r["arm"]+"."+r["mode"],"report_correct",r["correct"],
                         "count","isolate.csv") for r in totals if r["source"]=="real"])
    save("summary.json",dict(inputs=ids,checks=checks,real=len(rep),arms=len(totals)))


if __name__=="__main__":
    main()
