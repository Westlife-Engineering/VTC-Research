"""D65c. Receipt-only acceptance. Never open label, mask, source route, or earlier predictions."""
from collections import Counter
from copy import deepcopy
import json
from pathlib import Path
import sys
import numpy as np
from blind.guard import require,digest,dump,fetch,stable
from common import OUT,expired,save
from scorecard import parents,table
from sealproof.attestation import package,verify_host
from sealproof.attest_event import (ARMS,concordance,confirm_selection,elapsed,independent,
                                   result,rules,score,transaction)
from sealproof.custody import verified,verify_stream
from sealstage.rules import binary


def same(a,b,msg):
    require(stable(a)==stable(b),msg)


def frozen(v):
    return {k:x for k,x in v.items() if k!="latency"}


def faults(examples,run,h,rgb,head):
    hits=[]
    def rejects(test,func):
        try:
            func()
        except ValueError as exc:
            hits.append(dict(fault=test,reason=str(exc)[:100]))
        else:
            raise AssertionError("accepted "+test)
    step,item,mode,rule,d=examples["alarm"]
    def replay(v):
        transaction(stable(v)+b"\n",step,item,mode,run,h,rgb,rule)
    def edit(name,field,key,value):
        z=deepcopy(d)
        if field=="top":
            z[key]=value
        else:
            z[field][key]=value
        rejects(name,lambda:replay(z))
    for key,value in (("ordinal",step+1),("phase","other"),("batch","0"*32),("arm","other"),("ticket","0"*32),
                      ("sent","f"*64),("received","f"*64),("extra",1)):
        edit("input_"+key,"input",key,value)
    for key,value in (("nonce","d"*64),("command","d"*64),("received","d"*64),("binding","d"*64),("extra",1)):
        edit("reply_"+key,"response",key,value)
    edit("nonce","action","nonce","a"*64)
    edit("rule","action","rule",dict(rule,cut=rule["cut"]+.001))
    edit("dense","action","dense",not d["action"]["dense"])
    edit("extra","top","extra",True)
    edit("roundtrip","top","roundtrip_ms",0.)
    z=deepcopy(d)
    z["response"]["result"]["score"]+=.002
    rejects("stale_result",lambda:replay(z))
    z=deepcopy(d)
    z["input"]["sent"]=z["input"]["received"]=z["response"]["received"]="c"*64
    z["response"]["binding"]=digest(stable({k:v for k,v in z["response"].items() if k!="binding"}))
    rejects("coordinated_wrong_image",lambda:replay(z))
    z=d["response"]["result"]
    def change(k,x):
        bad=dict(z)
        bad[k]=x
        rejects("delivery_"+k,lambda:result(bad,item[2],mode=="dense",rule,head))
    def reverse(data):
        return "A"+data[1:] if data[0]!="A" else "B"+data[1:]
    for k,x in (("alert",False),("strict",not z["strict"]),("rounds",False),("work",z["work"]+1),
                ("ix",[1,1]),("center",[0,1]),("shape","wrong"),("extra",0),("score",z["score"]-.001),
                ("latency",dict(z["latency"],cpu_ms=0.)),("near",z["near"][:-4]),("tap",z["tap"][:-4]),
                ("ordered",reverse(z["ordered"])),("selection","bad")):
        change(k,x)
    rejects("dense_mismatch",lambda:concordance(z,dict(z,score=z["score"]+.001)))
    return hits


def review(mode,rid,chain,receipt,expect,panel,rgb,h,head):
    with binary(chain,"journal.jsonl").open("rb") as f:
        lines=list(f)
    batches=panel[:1] if mode=="probe" else panel
    layout=sum([independent(b,i,mode) for i,b in enumerate(batches)],[])
    same(layout,expect,"independent request plan")
    require(len(layout)==receipt["count"]==len(lines),"coverage")
    normal={};setups={};data={};params={};events=[];unique=set();examples={};seen=Counter()
    ids={b["batch"]:b for b in batches}
    for j,(line,item) in enumerate(zip(lines,layout,strict=True)):
        if j%50==0:
            expired()
        bid,p,k,q=item
        if k!="all" and bid not in params:
            params[bid]=rules(ids[bid],normal[bid])
        sub=None if k=="all" else params[bid][k]
        row=transaction(line,j,item,mode,rid,h,rgb,sub)
        require(row["action"]["nonce"] not in unique,"nonce repetition")
        unique.add(row["action"]["nonce"])
        events.append(row["input"])
        v=row["response"]["result"]
        if p=="support":
            if q!=ids[bid]["ref"][-1]:
                require(v is None,"premature support build")
                continue
            require(set(v)=={"selection","latency","resident_mib"} and set(v["selection"])==set(ARMS),"bank schema")
            elapsed(v["latency"],True)
            require(v["resident_mib"]>0,"residency")
            for key,t in v["selection"].items():
                confirm_selection(key,t)
            setups[bid]=v["selection"]
        elif p=="sample":
            require(set(v)=={"scores","latency"} and set(v["scores"])==set(ARMS),"fit schema")
            elapsed(v["latency"],True)
            require(all(map(score,v["scores"].values())),"score values")
            prior=normal.setdefault(bid,{}).setdefault(q,v["scores"])
            same(prior,v["scores"],"padded observation disagreement")
        else:
            result(v,k,mode=="dense",sub,head)
            pair=(q,k)
            seen[pair]+=1
            same(data.setdefault(pair,frozen(v)),frozen(v),"unstable repeat")
            if v["alert"]:
                examples.setdefault("alarm",(j,item,mode,sub,row))
    verify_stream(panel,rgb,layout,events)
    same(params,fetch(chain,"settings.json"),"rule replay")
    expected=30 if mode=="probe" else 1518
    require(len(seen)==expected and len(normal)==len(setups)==len(batches),"counts")
    require(set(seen.values())==({"probe":{3},"live":{2,3},"dense":{1}}[mode]),"repeat counts")
    negatives=sum(not v["alert"] for v in data.values())
    rec=dict(mode=mode,n=len(lines),expected=expected,batches=len(batches),unique=len(unique),setups=len(setups),
             score_vectors=sum(map(len,normal.values())),alarms=expected-negatives,negative=negatives)
    print(mode,rec,flush=True)
    return dict(normal=normal,selection=setups,params=params,data=data,summary=rec,examples=examples)


def reconcile(partial,whole):
    for field in ("normal","selection","params"):
        for k,v in partial[field].items():
            same(v,whole[field][k],field+" disagreement")
    for k,v in partial["data"].items():
        concordance(v,whole["data"][k])


def main():
    export,check,build,pilot=parents()[:4]
    initial="probe" in sys.argv
    source,c,h=package(build,export,check)
    custody,panel,rgb=verified(export,check)
    require(c["panel"]==custody[1]["panel.json"]["sha256"] and c["rgb"]==custody[1]["private/rgb.json"]["sha256"],"inputs")
    jobs={"probe":pilot}
    if not initial:
        jobs.update(zip(("live","dense"),parents()[4:6],strict=True))
    plan=fetch(source,"plans.json")
    with np.load(binary(source,"bundle/head.npz")) as arr:
        head=arr["w"],arr["b"]
    audits={}
    records=[]
    for k,rid in jobs.items():
        chain,info=verify_host(rid,k,build,c,h,pilot)
        for prior in records:
            require(info["launch"]==prior["launch"] and info["runtime"]==prior["runtime"],"runtime lock")
        records.append(info)
        audits[k]=review(k,rid,chain,info,plan[k],panel,rgb,h,head)
    if not initial:
        reconcile(audits["probe"],audits["live"])
        reconcile(audits["live"],audits["dense"])
    mode="probe" if initial else "live"
    rejects=faults(audits[mode]["examples"],jobs[mode],h,rgb,head)
    table("faults.csv",rejects)
    table("checks.csv",[r["summary"] for r in audits.values()])
    ticket=dict(build=build,export=export,check=check,checks=records,contract=h,source=jobs,complete=not initial,
                panel=c["panel"],rgb=c["rgb"],locks={k:custody[1]["private/"+k+".json"]["sha256"] for k in ("labels","shuffle")})
    code=dump(OUT/"accepted.json",ticket)
    save("summary.json",dict(accepted=code,source=jobs,contract=h,faults=len(rejects),complete=not initial,
                            note="No label or old prediction table accessed. Runtime signatures normalized only for the autogenerated torch remote module filename."))


if __name__=="__main__":
    main()
