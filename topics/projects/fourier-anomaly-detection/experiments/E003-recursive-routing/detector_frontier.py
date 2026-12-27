"""GL03. Project the observed six endpoints, keeping distinct output types and cost evidence."""
import sys
from collections import defaultdict
from pathlib import Path
import json

import frontier as f
from control import lock

B01=f.CONFIG/"ledger_b01.txt"
REF=f.CONFIG/"ledger_b01.csv"
SCORED=("S68",)
REST=("D96","D100","D101")
LM=("uniform","Full",f.P,f.M)


def derived(evidence,tag,report):
    folder=f.BASE/tag
    file=folder/(report+".csv")
    record=folder/"source.json"
    meta=json.loads(record.read_text())
    assert f.digest(file)==meta["tables"][file.name]
    stamp=meta["sources"][tag+"/"+file.name]
    sid=stamp["source"]
    reg=json.loads((f.BASE/"runs"/(sid+".json")).read_text())
    assert reg["status"]=="passed" and reg["phase"]==tag
    evidence[str(file.relative_to(f.E))]=dict(run=sid,sha256=f.digest(file),
        upstream=stamp["sha256"],provenance=f.digest(record))
    return f.csvread(file)


def extend(evidence,q,paths,tag):
    counts=defaultdict(dict)
    for r in derived(evidence,tag,"quality"):
        d,m,a=r["dataset"],r["metric"],r["arm"]
        if m not in f.METRICS:
            assert m=="macro_auroc"
            continue
        k=f.DB.index(d)*3+f.METRICS.index(m)
        n=int(r["denominator"])
        x=int(r["numerator"])
        assert n==f.DEN[k] and 0<=x<=n and k not in counts[a]
        assert abs(float(r["point"])-x*100/n)<1.e-5
        counts[a][k]=x
    for a,by in counts.items():
        v=tuple(by[j] for j in range(6))
        assert q.setdefault(a,v)==v
        paths.setdefault(a,[]).append(tag)


def base(arm):
    # Output (first layer count, uses merger bank, middle fields, support count,
    # independent real-valued constants, fitted normal scalars, selection operation).
    if arm in LM:
        if arm==f.P:
            return (32,1,(8,16,24),32,11,None,"lm_192_five_actions")
        if arm==f.M:
            return (32,1,(),32,11,None,"lm_192_five_actions")
        return (32,0,(),0,0,0,"lm_576" if arm=="Full" else "lm_192")
    if arm in ("PKB_p","PKB_m"):
        return (32,1,(8,16,24) if arm=="PKB_p" else (),32,2,10 if arm=="PKB_p" else 4,"peak_and_mean")
    if arm.startswith("d"):
        stem,_,op=arm.partition("_")
        mids={"d8d16":(8,16),"d16":(16,),"d8":(8,),"d24":(24,)}[stem]
        assert op in ("","sub","add","relative","bg","adapt","null")
        return (max(mids),0,mids,32,0,4*int(len(mids)==2)+int(op in ("adapt","null")),op or "peak2")
    n=8 if arm.endswith("_n8") else 32
    tap=8 if arm=="vote8" else 16
    rule=arm.split("_")[0]
    assert rule in ("vote8","vote16","split16","shift16","mean16","nearest16")
    return (tap,0,(tap,),n,0,0 if rule in ("mean16","nearest16") else n*(n-1),rule)


def diagnostic(arm,routes):
    route=routes.get(arm)
    first=route["first"] if route else arm
    last=route["second"] if route else first
    a,b=base(first),base(last)
    n=max(a[3],b[3])
    merged=max(a[1],b[1])
    middle=sorted(set(a[2])|set(b[2]))
    # For a second decision only the additional stage is conditional. Peak footprint assumes all stages.
    m=n*merged*576*576
    t=n*len(middle)*2304*2304
    lm=int(last in LM)
    # These fields exclude host preparation and any model weights.
    h=a[4] if not route else 1+max(a[4],b[4])
    freq=(sum(route[d] for d in f.DB) if route else 2381)
    return dict(first=first,second=last if route else "",first_op=a[-1],second_op=b[-1] if route else "",
                min_blocks=a[0],max_blocks=max(a[0],b[0]),n32=n,taps="|".join(map(str,middle)),
                merger_bank=merged,all_paths_B32=n*(merged*f.MERGE+len(middle)*f.MID),
                all_paths_retrieval_MAC32=m*3584+t*1280,extra_calls_A=freq if route else 0,
                mandatory_lm_calls_A=lm*freq,branches=2 if route else 1,h_real=h,
                fitted_scalars32=a[5] if not route else None)


def build(name):
    assert name.isalnum()
    evidence={}
    tags=B01.read_text().split()+list(SCORED)
    q,paths=f.gather(evidence,tags)
    lm=set(q)
    orig=list(f.qrows(q,paths))
    for t in REST:
        extend(evidence,q,paths,t)
    allrows=list(f.qrows(q,paths))
    extra=set(q)-lm
    routes={}
    for r in derived(evidence,"D96","cost"):
        if r["size"]!="all" or r["product"]!="*":
            continue
        a=r["arm"]
        v=routes.setdefault(a,dict(first=r["first"],second=r["second"]))
        assert (v["first"],v["second"])==(r["first"],r["second"])
        v[r["dataset"]]=int(r["calls"])
    assert len(routes)==11 and routes.keys()<=extra
    for r in allrows:
        r["scope"]="language" if r["arm"] in lm else "independent_binary_replay"
    rows=[]
    for r in allrows:
        a=r["arm"]
        if a in extra:
            rows.append(dict(**r,**diagnostic(a,routes)))
    time,paired=f.timing(evidence,"TA01")
    lm_catalog=f.csvread(REF)
    for a in sorted(lm):
        if a.startswith("r68_"):
            lm_catalog.append(dict(arm=a,quality_id=a,h_real=0,branches=1,actions=1,merger_n32=32,
                middle_8_16_24="---",selector="centered_gram",edge=672,k=192,path="R68",modifier=a[4:]))
    dated=list(f.catalogue(lm_catalog,{a:q[a] for a in lm},time,paired))
    audit={}
    for tag,c in (("lm",orig),("all",allrows),("added",rows)):
        audit[tag]=dict(arms=len(c),distinct=len({q[r["arm"]] for r in c}),front=sum(r["quality_front"] for r in c),
            pass_P=sum(r["p61_guard"] for r in c),both=sum(r["p61_guard"]*r["quality_front"] for r in c))
    print(audit,flush=True)
    print("new surviving points",[r["arm"] for r in rows if r["p61_guard"]])
    dest=f.BASE/name
    dest.mkdir(exist_ok=False)
    payload={k+".csv":f.write(dest,k,t) for k,t in (("inventory",allrows),("candidates",dated),("binary",rows))}
    doc=dict(tables=payload,counts=audit,sources=evidence,config={p.name:f.digest(p) for p in (
             B01,REF,Path(f.__file__),Path(__file__))},command=f'"$PY" -B detector_frontier.py {name}')
    (dest/"source.json").write_text(json.dumps(doc,indent=2,sort_keys=True)+"\n")


if __name__=="__main__":
    with lock("timing",shared=True):
        build(sys.argv[1])
