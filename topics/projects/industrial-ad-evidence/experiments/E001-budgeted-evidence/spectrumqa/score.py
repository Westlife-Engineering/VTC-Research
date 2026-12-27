"""OP01. Strict sample replay, paired changes and shared failures. No model selection."""
import json
import re
import runpy
from itertools import combinations
from pathlib import Path

from common import ROOT, sha, parent_file, read_jsonl, save
from scorecard import parents, read, table
from multitask.panel import panel
from multitask.grade import ALL, TASK, item
from spectrumqa.pins import PANEL, MF, verify as verify_assets

L,H,D,F = ARMS = ("B392","B588","B_DCT","F_DCT")


def moves(a,b):
    assert len(a)==len(b) and set(a+b)<={0,1}
    g=sum(not x and y for x,y in zip(a,b))
    l=sum(x and not y for x,y in zip(a,b))
    assert sum(b)-sum(a)==g-l
    return dict(gain=g,loss=l,net=g-l)


def transition(groups,a,b):
    rows=sum(groups,[])
    ys=[([q[a]["hit"] for q in g],[q[b]["hit"] for q in g]) for g in groups]
    x,y=([q[t]["hit"] for q in rows] for t in (a,b))
    m=[moves(j,k) for j,k in ys]
    return dict(before=a,after=b,n=len(rows),images=len(groups),**moves(x,y),
                changed=sum(q[a]["resp"]!=q[b]["resp"] for q in rows),
                images_mixed=sum(bool(v["gain"] and v["loss"]) for v in m),
                images_net_up=sum(v["net"]>0 for v in m),images_net_down=sum(v["net"]<0 for v in m))


def shared(rows,anchor):
    def c(x,y,z):
        return sum((q[anchor]["hit"],q[D]["hit"],q[F]["hit"])==(x,y,z) for q in rows)
    return dict(anchor=anchor,n=len(rows),gain_both=c(0,1,1),gain_base=c(0,1,0),
                gain_adapted=c(0,0,1),loss_both=c(1,0,0),loss_base=c(1,0,1),
                loss_adapted=c(1,1,0),all_ok=c(1,1,1),all_fail=c(0,0,0))


def counts(groups,a):
    vals=[q[a] for g in groups for q in g]
    return dict(arm=a,n=len(vals),images=len(groups),correct=sum(v["hit"] for v in vals),
        valid=sum(v["valid"] for v in vals),bare=sum(v["bare"] for v in vals),
        canonical=sum(v["canonical"] for v in vals),cap=sum(v["limit"] for v in vals),
        strict=sum(v["strict"] for v in vals),tie=sum(v["tie"] for v in vals),
        all_ok=sum(all(q[a]["hit"] for q in g) for g in groups),
        generated=sum(v["steps"] for v in vals),text=sum(v["text"] for v in vals),
        visual=sum(v["rows"] for v in vals))


def verify(arms,j,old,s,qs):
    assert set(arms)==set(ARMS)
    for a,t in arms.items():
        n=21 if a==H else 14
        assert t["rows"]==n*n and t["grid"]==[1,2*n,2*n]
        assert t["template"]==old["template"] and t["text"]==old["text"]
        assert len(t["answers"])==len(t["text"])==len(t["ids"])==len(t["pos"])==len(qs)
        if a!=H:
            assert t["ids"]==arms[L]["ids"] and t["pos"]==arms[L]["pos"]
        if a!=L:
            assert t["pixels"]==arms[H]["pixels"]
    assert arms[D]["before"]==arms[H]["visual"]==arms[H]["before"]
    assert arms[L]["before"]==arms[L]["visual"]==old["visual"]
    if j==0:
        assert all(arms[F][k]==v for k,v in s["arm"].items())
        assert s["before"]==arms[F]["before"]
        assert s["q"]==qs[0] and s["id"]==old["id"] and s["image"]==old["image"]


def failed_prefix(run,final):
    root=ROOT/"runs"/run
    rec=json.loads((root/"run.json").read_bytes())
    assert rec["run_id"]==run and rec["status"]=="failed"
    art=(root/"artifacts.json").read_bytes()
    assert sha(art)==rec["evidence"][0]["sha256"]
    path=root/"answers.jsonl"
    assert sha(path.read_bytes())==json.loads(art)["answers.jsonl"]["sha256"]
    rows=read_jsonl(path)
    assert len(rows)==13 and rows==final[:13]
    return len(rows)


def collect():
    p,mf,lock,sm,b,f=parents()[:6]
    assert p==PANEL and mf==MF and read(lock)["n"]==24
    meta,smoke,base,adapt=map(read,[mf,sm,b,f])
    assert smoke["generation"]==smoke["helper"]["tokens"] and smoke["official"]
    assert base["mode"]=="base" and adapt["mode"]=="adapted"
    assert base["tokens"]==adapt["tokens"]==meta["tokens"]
    assert base["calls"]==72 and adapt["calls"]==24 and meta["cap"]==8
    assert base["parents"][:3]==adapt["parents"][:3]==[p,lock,sm]
    assert adapt["checks"][0]["b1"]==smoke["checks"][0]["b1"]
    groups=panel(p,"pilot")
    logs=[read_jsonl(parent_file(r,"answers.jsonl")) for r in (mf,b,f)]
    prefixes=[failed_prefix(i,logs[2]) for i in parents()[6:8]]
    assert len(prefixes)==2 and len(adapt["repairs"])>0
    repaired={r["id"] for r in adapt["repairs"]}
    assert groups[13]["id"] in repaired
    dataset=[]
    replay=[]
    for j,(r,old,u,w) in enumerate(zip(groups,*logs,strict=True)):
        qs=[q["id"] for q in r["questions"]]
        for v in (old,u,w):
            assert (v["id"],v["image"],v["questions"])==(r["id"],r["sha256"],qs)
        assert set(u["arms"])=={L,H,D} and set(w["arms"])=={F}
        arms={**u["arms"],**w["arms"]}
        verify(arms,j,old,smoke,qs)
        group=[]
        for i,q in enumerate(r["questions"]):
            label=TASK[q["task"]]
            if label=="ad":
                label+=".bad" if r["status"]=="abnormal" else ".good"
            row=dict(task=label,source=r["source"],id=q["id"],image=j,status=r["status"],numerical="repaired" if r["id"] in repaired else "unrepaired")
            for a,t in arms.items():
                z=t["answers"][i]
                assert 1<=len(z["tokens"])<=8 and (z["stop"]=="eos")==(z["tokens"][-1] in {151643,151645})
                scored=item(q,z,meta["tokens"])
                opt=f"[A-{chr(64+len(q['options']))}]"
                row[a]=dict(**scored,steps=len(z["tokens"]),rows=t["rows"],text=t["text"][i],
                        bare=bool(re.fullmatch(opt,z["raw"].strip())),
                        canonical=bool(re.fullmatch(opt+r"\.?\s*",z["raw"].strip())))
            oldz=old["arms"]["full"]["answers"][i]
            new=arms[L]["answers"][i]
            replay.append(dict(q=q["id"],tokens=oldz["tokens"]==new["tokens"],exact=oldz==new,
                    max_abs=max(abs(l-r) for l,r in zip(oldz["scores"],new["scores"],strict=True))))
            group.append(row)
        dataset.append(group)
    assert len(dataset)==24 and len(replay)==len({q["q"] for q in replay})==119
    save("replay.json",replay)
    assert all(s["tokens"] for s in replay)
    checks=base["checks"]+adapt["checks"]
    audit=dict(prefixes=prefixes,repaired=len(repaired),mf_tokens=sum(s["tokens"] for s in replay),mf_exact=sum(s["exact"] for s in replay),
               mf_err=max(s["max_abs"] for s in replay),checks=len(checks),native=sum(z["native"] for z in checks),
               b1_top=sum(z["top_match"] for z in checks),batch_diff=max(z["diff"] for z in checks),
               letter_diff=max(z["pair"] for z in checks),smoke_greedy_match=logs[2][0]["arms"][F]["answers"][0]["tokens"]==smoke["generation"])
    return dataset,audit


def main():
    assert verify_assets(False)==read(parents()[2])["validated"]
    suite=runpy.run_path(str(Path(__file__).resolve().parents[1]/"tests/test_spectrumqa.py"))
    tests=sorted(k for k in suite if k.startswith("test_"))
    for k in tests:
        suite[k]()
    groups,audit=collect()
    save("scored.json",groups)
    summary=[]
    change=[]
    overlap=[]
    for scope in ("all","unrepaired","repaired",*ALL,"abnormal","normal",*sorted({g[0]["source"] for g in groups})):
        gs=[[q for q in g if scope in {"all",q["task"],q["source"],q["status"],q["numerical"]}] for g in groups]
        gs=[g for g in gs if g]
        assert gs
        summary.extend(dict(scope=scope,**counts(gs,a)) for a in ARMS)
        change.extend(dict(scope=scope,**transition(gs,a,b)) for a,b in combinations(ARMS,2))
        overlap.extend(dict(scope=scope,**shared(sum(gs,[]),a)) for a in (L,H))
    table("counts.csv",summary)
    table("paired.csv",change)
    table("shared.csv",overlap)
    save("summary.json",dict(parents=parents(),audit=audit,tests=tests,summary=summary[:4]))


if __name__=="__main__":
    main()
