"""C15d. Current decoded RGB to far32 score and one requested rectangle at B1."""
import json,sys
import numpy as np
import torch
import torch.nn.functional as F
from common import OUT,save,expired,parent_file,read_jsonl
from scorecard import read,parents,table
from accelerated.bench import timed
from fastpixels import prepare,device_rgb
from smalltower.stream import Program,request
from smalltower.service import upload
from smalltower.peaks import PeakBank
from smalltower.encoder import Small
from roles.data import load_rgb
from timing import observe,stat
from semanticpair.cert_plan import P,original
from semanticpair.cert import SIDE,readout
from semanticpair.cert_runtime import ROWS,run,query
from semanticpair.dino_box import points,peak_menu

SIZES=(336,784)
METHODS=("dense.median","exact.median","dense.p25","exact.p25","peaks.safe",
         "alarm.median","alarm.p25","redo.median","redo.p25","direct.median","direct.p25","shown.safe")
ARMS={f"D{s}.{k}":(s,k) for s in SIZES for k in METHODS}


def simple(z,n):
    a,b,k,ok=peak_menu(points(np.array(z["positions"]),n),SIDE)
    return dict(**z,rect=(b[k] if ok else a[0]).tolist())


def peaks(bank,feat):
    v,loc,work,r=bank.complete(feat,"far32")
    return dict(positions=loc.tolist(),score=float(v)),([64,256][:r-1]+[work-sum([64,256][:r-1])])


def infer(program,bank,im,method,cut):
    kind,mode=method.split(".")
    feat=upload(program,device_rgb(im))
    n=program.side//14
    if kind in ("alarm","exact","dense"):
        z,steps,_,_=run(bank,feat,method,cut)
    elif kind=="direct":
        q=F.normalize(feat.float().reshape(-1,384),dim=-1)
        d=bank.whole(q).cpu().numpy()[ROWS[n]].reshape(n,n)
        z=query(d)
        if z["score"]>cut:
            z=readout(d,mode,None)
        steps=[n*n]
    else:
        z,steps=peaks(bank,feat)
        if kind=="peaks" or (kind=="shown" and z["score"]>cut):
            z=simple(z,n)
        elif kind=="redo" and z["score"]>cut:
            z,j,_,_=run(bank,feat,"dense."+mode,cut)
            steps+=j
    return dict(**z,alert=z["score"]>cut,rounds=steps,work=sum(steps))


def actual(bank,prog,im,method,cut,raw):
    report,lat=request(lambda image:infer(prog,bank,image,method,cut),im)
    kind,mode=method.split(".")
    check=raw[mode]
    if kind in ("alarm","shown","direct","redo") and raw["pair"]["score"]<=cut:
        check=raw["pair"]
    assert all(report[k]==v for k,v in check.items()) and ("rect" in report)==("rect" in check),(program.side,method,report,check)
    assert report["alert"]==(raw["pair"]["score"]>cut)
    return dict(**report,**lat)


def product(p,programs,curve,freeze,archives,log,pilot):
    banks={};cuts={};gold={};setup=[]
    for s,prog in programs.items():
        rows,refs,x,_,_=original(curve,p,s)
        imgs=list(map(load_rgb,refs))
        def build():
            f=torch.stack([upload(prog,device_rgb(im)).clone() for im in imgs])
            return PeakBank(f,s,tile=4)
        bank,prep=timed(build)
        banks[s]=bank
        top=[query(d) for d in x]
        fitted,fit=timed(lambda:[peaks(bank,upload(prog,device_rgb(im)))[0] for im in map(load_rgb,rows[:16])])
        assert fitted==top[:16]
        cut=max(v["score"] for v in fitted)
        cuts[s]=cut
        setup.append(dict(product=p,side=s,bank_s=prep["seconds"],fit_s=fit["seconds"],full=bank.keys.untyped_storage().nbytes(),
                          extra=bank.bytes()[4],cut=cut))
        for i,r in enumerate(rows[16:],16):
            uid=r["id"]
            tag="D"+str(s)
            original_result=archives[uid]
            assert original_result["maps"][tag]["threshold"]==cut
            boxes=original_result["arms"][str(SIDE)][tag]["rect"]
            ref=dict(pair=top[i],safe=simple(top[i],s//14),median=readout(x[i],"median",None),p25=readout(x[i],"p25",None))
            assert boxes["safe"]==ref["safe"]["rect"] and boxes["AD"]==ref["median"]["rect"]
            if s==784:
                assert all(freeze[uid]["pred"]["p25"][k]==v for k,v in ref["p25"].items())
            gold[s,uid]=ref
    emit=[]
    for i,r in enumerate(rows[16:24] if pilot else rows[16:]):
        expired()
        uid=r["id"]
        image=load_rgb(r)
        offset=i%len(ARMS)
        order=list(ARMS)[offset:]+list(ARMS)[:offset]
        for phase in ("forward","reverse"):
            for arm in order:
                s,method=ARMS[arm]
                e=actual(banks[s],programs[s],image,method,cuts[s],gold[s,uid])
                e.update(product=p,id=uid,phase=phase,arm=arm)
                print(json.dumps(e,allow_nan=False),file=log)
                emit.append(e)
            order.reverse()
        if i%20==0:
            print(p,i,len(emit),flush=True)
    return emit,setup


@torch.inference_mode()
def main():
    asset,source,service,pixel=parents()[:4]
    pilot="pilot" in sys.argv
    assert read(service)["source"]==source and not read(service)["pilot"]
    assert all(not read(pixel)["different"][str(s)]["gpu"] for s in SIZES)
    cfg=read(source)
    curve=read(cfg["curve"])
    freeze={q["id"]:q for q in read_jsonl(parent_file(source,"predictions.jsonl"))}
    archives={q["id"]:q for q in read_jsonl(parent_file(cfg["source"],"predictions.jsonl"))}
    events=[];info=[];graphs={}
    with observe(),(OUT/"timing.jsonl").open("x") as log:
        tower,t=timed(lambda:Small(asset))
        _,px=timed(lambda:prepare(SIZES))
        progs={}
        for side in SIZES:
            progs[side],graphs[side]=timed(lambda:Program(tower,side))
        for p in P[:1] if pilot else P:
            res,setup=product(p,progs,curve,freeze,archives,log,pilot)
            events+=res
            info+=setup
    assert len(events)==(8 if pilot else 506)*2*len(ARMS)
    times=[]
    for arm in ARMS:
        for name in ("all","alert","noalert"):
            es=[e for e in events if e["arm"]==arm and (name=="all" or e["alert"]==(name=="alert"))]
            if not es:
                continue
            r=dict(arm=arm,pool=name,**stat([e["ms"] for e in es]),cpu_ms=np.mean([e["cpu_ms"] for e in es]),
                   work=np.mean([e["work"] for e in es]),peak_mib=max(e["peak_mib"] for e in es),
                   windows=sum("rect" in e for e in es))
            times.append(r)
            if name=="all":
                print(arm,*(round(r[k],3) for k in ("mean_ms","p95_ms","windows")))
    table("times.csv",times)
    table("setup.csv",info)
    save("summary.json",dict(source=source,service=service,pilot=pilot,arms=list(ARMS),checks=len(events),
          graph=graphs,tower=t,pixels=px,note="B1 decoded RGB to decision, both peaks, optional rectangle. No disk I/O."))

if __name__=="__main__":
    main()
