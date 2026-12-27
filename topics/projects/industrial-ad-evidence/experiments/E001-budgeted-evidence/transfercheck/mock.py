"""D81a. No input API, no images, files, target labels or model inference.

In-memory dummy identifiers, toy scores and receipt shapes only. This is NOT
a release gate. All expected values are regenerated from constants below.
"""
from collections import Counter
from copy import deepcopy
import json
from math import comb, nextafter
import os
from pathlib import Path
import sys
import numpy as np
from blind.guard import require,stable,digest
from sealproof.events import ARMS,plan,setting,command
from sealproof.attest_event import independent,rules,transaction
from scorecard import table

# Pair lengths only from the published W01 aggregate. No per-row material.
DIMS=((31,107),(27,107),(32,104),(29,113),(30,109),(30,105))
SLOTS=("ref","train","donors","dev")
ORDER=(2,0,5,1,4,3)
UNITS=968
TOTAL={"live":4386,"dense":2271}
SESSION={"live":"dummy-L","dense":"dummy-D"}


def token(*parts):
    return digest(stable(["D81a toy",*parts]))


def fixtures():
    batches=[]
    rgb={}
    for i in ORDER:
        n,q=DIMS[i]
        b=dict(batch=token(i)[:32])
        for field,length in zip(SLOTS,(8,16,n,q),strict=True):
            b[field]=[token(i,field,j)[:32] for j in range(length)]
            for raw in b[field]:
                rgb[raw]=token("not an image",raw)
        b["dev"].sort(key=lambda u:token("order",u))
        batches.append(b)
    return batches,rgb


def replay_material(panel,rgb):
    # Equivalent dummy source created from numbered positions independently.
    wanted={}
    for i,(n,q) in enumerate(DIMS):
        bid=token(i)[:32]
        wanted[bid]={s:[token(i,s,j)[:32] for j in range(num)] for s,num in
                     (("ref",8),("train",16),("donors",n),("dev",q))}
        wanted[bid]["dev"]=sorted(wanted[bid]["dev"],key=lambda t:token("order",t))
    require([b["batch"] for b in panel]==[token(i)[:32] for i in ORDER],"ordered batch identity")
    used=set(wanted)
    for b in panel:
        require(set(b)=={"batch",*SLOTS},"batch schema")
        for s in SLOTS:
            require(stable(b[s])==stable(wanted[b["batch"]][s]),"source role, recipient or order")
            for a in b[s]:
                require(a not in used and rgb.get(a)==token("not an image",a),"ticket or mock digest")
                used.add(a)
    require(len(used)==UNITS+6 and len(rgb)==len(set(rgb.values()))==UNITS,"material scope")


def synthetic(b,offset=0.):
    # Identical arm scores in one branch, tied top donors in the last arm.
    values={}
    for i,q in enumerate(b["train"]):
        values[q]={k:float(i+1)/64 for k in ARMS}
    for i,q in enumerate(b["donors"]):
        values[q]={k:offset+float(i-(k=="m392" and i==len(b["donors"])-1))/64 for k in ARMS}
    return values


def thresholds(b):
    values=synthetic(b)
    r=setting(b,values)
    require(stable(r)==stable(rules(b,values)),"rank replay")
    altered=setting(b,synthetic(b,.25))
    for k,z in r.items():
        d=sorted(values[u][k] for u in b["donors"])
        require(z["cut"]==d[-2] and z["strict"]==d[-1],"nominal or sensitivity")
        require((z["cut"]==z["strict"])==(k=="m392"),"tie")
        for cut in (z["cut"],z["strict"]):
            require([v>cut for v in (nextafter(cut,-1.),cut,nextafter(cut,2.))]==[False,False,True],"strict exceedance")
        require(z["mean"]==altered[k]["mean"] and z["sd"]==altered[k]["sd"] and
                altered[k]["cut"]==z["cut"]+.25,"donor isolation")
    return r


def layouts(panel):
    out={}
    for mode in TOTAL:
        a=plan(panel,mode)
        b=[r for i,t in enumerate(panel) for r in independent(t,i,mode)]
        require(a==b and len(a)==TOTAL[mode],"event plan")
        for batch in panel:
            z=[v for v in a if v[0]==batch["batch"]]
            m=len(batch["dev"])
            require([r[3] for r in z[:8]]==batch["ref"],"support order")
            train=Counter(r[3] for r in z if r[1]=="sample")
            require(sum(train.values())==48 and set(train)==set(batch["train"]+batch["donors"]),"setup")
            require(all(train[q]==1 for q in batch["donors"]),"duplicated donor")
            if mode=="live":
                warm=[r[2:] for r in z if r[1]=="warm"]
                f=[r[2:] for r in z if r[1]=="forward"]
                rev=[r[2:] for r in z if r[1]=="reverse"]
                require(len(f)==m*3 and warm==f[:30] and rev==f[::-1],"schedule")
            else:
                f=[r[2:] for r in z if r[1]=="dense"]
            require(Counter(f)==Counter((k,q) for k in ARMS for q in batch["dev"]),"full rectangle")
        out[mode]=a
    return out


def metadata(panel,rgb,layout):
    return dict(schema="D81a simulation only",sessions=SESSION,actor="mock-1",runtime="mock-runtime",
                panel=token(panel),rgb=token(rgb),plans=token(layout),screen="pass",roles="pass",
                source="dummy-source-1",pack="dummy-pack-1",scorer="dummy-scorer-1",prior="dummy-approval-1",
                waits=False,uuid="device-test",coverage=True,no_probe=True)


def make(item,j,mode,policy,rgb,lookup):
    b,phase,k,q=item
    rule=None if k=="all" else lookup[b][k]
    act=command(mode,SESSION[mode],token(policy),j,item,rule)
    # Only exercise transaction framing. The toy outcome carries no signal.
    inp=dict(batch=b,phase=phase,arm=k,ticket=q,ordinal=j,sent=rgb[q],received=rgb[q])
    body=dict(command=digest(stable(act)),nonce=act["nonce"],received=rgb[q],
              result=dict(latency=dict(ms=1.),alert=False))
    return dict(input=inp,action=act,response=dict(**body,binding=digest(stable(body))),roundtrip_ms=2.)


def validate(policy,panel,rgb,traces,baseline,layout,lookup):
    require(stable(policy)==stable(baseline),"prior contract")
    require(set(traces)==set(SESSION),"exactly two streams")
    replay_material(panel,rgb)
    seen=set()
    pairs={}
    for mode,items in layout.items():
        require(len(traces[mode])==len(items),"event count")
        pairs[mode]=set()
        for i,(item,v) in enumerate(zip(items,traces[mode],strict=True)):
            b,phase,k,q=item
            rule=None if k=="all" else lookup[b][k]
            d=transaction(stable(v)+b"\n",i,item,mode,SESSION[mode],token(policy),rgb,rule)
            n=d["action"]["nonce"]
            require(n not in seen,"replay")
            seen.add(n)
            if k!="all":
                pairs[mode].add((q,k))
    require(pairs["live"]==pairs["dense"] and len(pairs["live"])==1935,"cross-mode")
    return len(seen)


def reject(log,case,func):
    try:
        func()
    except ValueError as e:
        log.append(dict(case=case,reason=str(e)))
        return
    raise AssertionError("unexpected acceptance "+case)


def tests(panel,rgb,policy,layout,lookup,traces):
    out=[]
    def test(name,mats=panel,content=rgb,model=policy,seq=traces):
        reject(out,name,lambda:validate(model,mats,content,seq,policy,layout,lookup))
    for field in ("uuid","source","scorer","prior","runtime","pack","coverage","roles","screen",
                  "schema","sessions","no_probe","actor","rgb","plans"):
        test("change_"+field,model=policy|{field:None})
    # Swaps retain lengths and all original tokens. Case 2 and 3 have equal lengths.
    for a,b,s,t in ((0,1,"train","train"),(1,3,"dev","dev"),(2,4,"donors","donors"),
                    (0,0,"ref","train"),(3,3,"train","donors"),(4,4,"dev","donors")):
        z=deepcopy(panel)
        require(s!=t or len(z[a][s])==len(z[b][t]),"swap dimension")
        z[a][s],z[b][t]=z[b][t],z[a][s]
        test(f"swap_{s}_{t}_{a}_{b}",mats=z)
    z=deepcopy(panel)
    z[0]["train"].reverse()
    test("order",mats=z)
    z=deepcopy(panel)
    z[0]["dev"][1]=z[0]["dev"][0]
    test("repeated",mats=z)
    z=deepcopy(panel)
    z[0]["aux"]=True
    test("field",mats=z)
    z=deepcopy(rgb)
    a,b=panel[0]["train"][:2]
    z[a],z[b]=z[b],z[a]
    test("substitute_content",content=z)
    test("extra_probe",seq=traces|{"probe":[]})
    test("omit_stream",seq={"live":traces["live"]})
    test("short_stream",seq=traces|{"dense":traces["dense"][:-1]})
    def edit(name,i,fn):
        entries=traces["live"].copy()
        d=deepcopy(entries[i]);fn(d)
        entries[i]=d
        test(name,seq=traces|{"live":entries})
    def wrong(d):
        other=token("different")
        d["input"].update(sent=other,received=other)
        r=d["response"]
        r.update(received=other)
        r["binding"]=digest(stable({k:v for k,v in r.items() if k!="binding"}))
    edit("both_workers_same_wrong",0,wrong)
    edit("bool_ordinal",0,lambda d:d["input"].update(ordinal=False))
    edit("old_session",1,lambda d:d["action"].update(nonce=traces["live"][0]["action"]["nonce"]))
    edit("changed_cut",56,lambda d:d["action"]["rule"].update(cut=.91))
    edit("extra_identity",56,lambda d:d["action"].update(product="tag"))
    edit("unwanted_label",56,lambda d:d["input"].update(label=0))
    edit("cross_mode",0,lambda d:d.update(traces["dense"][0]))
    edit("order_only",1,lambda d:d.update(traces["live"][2]))
    return out


def main():
    require(len(sys.argv)==1,"no input supported")
    p,r=fixtures()
    replay_material(p,r)
    layout=layouts(p)
    settings={b["batch"]:thresholds(b) for b in p}
    policy=metadata(p,r,layout)
    traces={mode:[make(item,j,mode,policy,r,settings) for j,item in enumerate(seq)] for mode,seq in layout.items()}
    count=validate(deepcopy(policy),p,r,traces,policy,layout,settings)
    faults=tests(p,r,policy,layout,settings,traces)
    table("faults.csv",faults)
    counts=[dict(mock=i,query=q,cal=n,unique=24+n+q,nominal=n-1,strict=n,padding=32-n,
                 live=86+6*q,dense=56+3*q,unique_predictions=3*q,within_pairs=comb(24+n+q,2))
            for i,(n,q) in enumerate(DIMS)]
    table("dimensions.csv",counts)
    summary=dict(dataset="synthetic",split="mock",source="published aggregate lengths only",events=count,
                 per_stream=TOTAL,predictions=1935,pairs=comb(UNITS,2),within=sum(r["within_pairs"] for r in counts),
                 rejected=len(faults),note="Transaction envelope and synthetic schedule only. No inference or permission.")
    (Path(os.environ["IED_OUT"])/"summary.json").write_bytes(stable(summary)+b"\n")
    print(summary,flush=True)
if __name__=="__main__":
    main()
