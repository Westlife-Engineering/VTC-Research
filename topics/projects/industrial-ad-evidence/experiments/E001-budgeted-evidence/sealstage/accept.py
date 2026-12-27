"""DINO54d. Verify anonymous outputs, without opening routes, labels, origins or masks."""
from pathlib import Path
import re
import numpy as np
from accelerated.verify import exclusive
from blind.guard import digest,dump,fetch,require,stable
from common import OUT,expired,save
from mapfusion.subpixel import SUB
from reviewpath.audit import pairs
from scorecard import parents,read,table
from sealstage.rules import ARMS,ASSET,SIZES,binary,panel_for,trusted

FIELDS={"alert","arm","center","dense","ix","latency","neighborhood","phase","pixels","rounds","score",
        "selection","shape","strict","tap","ticket","work"}
DELIVERY={"neighborhood","tap","center","shape","pixels"}
HEADER={"actor","asset","batches","digests","labels_read","live","mode","model","panel","pixels","wrapper"}
MATCH=("score","ix","alert","strict","selection")
SOURCE=("sealstage/actor.py","sealstage/supervisor.py","sealstage/rules.py","blind/guard.py","roles/data.py",
        "smalltower/encoder.py","smalltower/stream.py","smalltower/peaks.py","smalltower/service.py",
        "reexpand/stage.py","reexpand/core.py","reservoir/bank.py","reviewpath/pixels.cpp","reviewpath/live.py",
        "reviewpath/cpu.py","subpatch/service.py","subpatch/online.py","subpatch/features.py","common.py",
        "mapfusion/subpixel.py","timing.py","fastpixels/__init__.py")


def fingerprint(x):
    require(isinstance(x,str) and re.fullmatch("[0-9a-f]{64}",x),"fingerprint")


def bounded(v):
    return type(v) is float and np.isfinite(v) and -1.e-5<=v<=2.00001


def rulecheck(q,n):
    require(set(q)=={"train","donors","cut","strict","mean","sd","chosen"},"threshold keys")
    fingerprint(q["chosen"])
    require(n in SIZES and len(q["donors"])==n and len(q["train"])==16,"calibration sample sizes")
    require(all(bounded(x) for x in q["train"]+q["donors"]),"calibration scores")
    require(q["mean"]==np.mean(q["train"]) and q["sd"]==np.std(q["train"]) and q["sd"]>1.e-8,"train scale")
    require([q["cut"],q["strict"]]==sorted(q["donors"])[-2:],"wrong ranks")


def alignment(i,ids,mode):
    # Reverse the entire strided list, independently of the producer's nested loops.
    sequence=[(ARMS[(i+j+k)%2],uid) for j,uid in enumerate(ids) for k in range(2)]
    if mode=="live":
        yield from (("warm",k,u) for k,u in sequence[:20])
        yield from (("forward",k,u) for k,u in sequence)
        yield from (("reverse",k,u) for k,u in sequence[::-1])
    else:
        require(mode=="dense","mode")
        yield from (("dense",k,u) for k in ARMS for u in ids[::-1])


def validate(v,key,rule):
    require(set(v)==FIELDS,"event fields")
    require((v["phase"],v["arm"],v["ticket"])==key,"unpaired event")
    dense=key[0]=="dense"
    require(v["dense"] is dense,"dense mode")
    require(bounded(v["score"]),"score")
    for k,threshold in (("alert","cut"),("strict","strict")):
        require(v[k] is (v["score"]>rule[threshold]),"alert threshold")
    fingerprint(v["selection"])
    if key[1]=="native":
        require(v["selection"]==digest(b""),"native selected")
    else:
        require(v["selection"]!=digest(b""),"empty selection")
    l=v["latency"]
    require(set(l)=={"ms","cpu_ms","peak_mib","reserved_mib"} and
            all(type(x) in (float,int) and np.isfinite(x) and x>0 for x in l.values()),"latency")
    require(l["peak_mib"]<=l["reserved_mib"],"memory")
    steps=v["rounds"]
    require(type(steps) is int and steps in (1,2,3) and (not dense or steps==1),"search stages")
    work=3136 if dense else (0,64,320,3456)[steps]+18*v["alert"]
    require(type(v["work"]) is int and v["work"]==work,"search work")
    ix=v["ix"]
    require(type(ix) is list and len(ix)==2 and all(type(x) is int and 0<=x<3136 for x in ix),"peak index")
    def sq(a,b,n):
        return (a//n-b//n)**2+(a%n-b%n)**2
    require(sq(*ix,56)*1024**2>(32*56)**2,"peak distance")
    if dense or v["alert"]:
        for k in ("neighborhood","tap","pixels"):
            fingerprint(v[k])
        p=v["center"]
        n=56*SUB
        require(type(p) is list and len(p)==2 and all(type(x) is int and 0<=x<n*n for x in p),"center")
        require([(x//n//SUB)*56+x%n//SUB for x in p]==ix,"displacement")
        shape="axis" if sq(*p,n)*1024**2*np.pi>4096*n*n else "circle"
        require(v["shape"]==shape,"shape")
    else:
        require(all(v[k] is None for k in DELIVERY),"unrequested delivery")


def events(b,j,group,mode):
    require(set(group)=={"batch","init","events"} and group["batch"]==b["batch"],"batch map")
    rules=group["init"]["rules"]
    require(set(rules)==set(ARMS),"routes")
    for rule in rules.values():
        rulecheck(rule,len(b["donors"]))
    seen={}
    sequence=list(alignment(j,b["dev"],mode))
    require(len(sequence)==len(group["events"]),"coverage")
    for k,v in zip(sequence,group["events"],strict=True):
        validate(v,k,rules[k[1]])
        pred={name:x for name,x in v.items() if name not in ("phase","latency")}
        require(stable(seen.setdefault(k[1:],pred))==stable(pred),"non-repeatable event")
    require(len(seen)==2*len(b["dev"]),"per-ticket coverage")
    return seen


def cross(live,dense):
    require(set(live)==set(dense),"dense scope")
    for k,v in live.items():
        require(all(v[name]==dense[k][name] for name in MATCH),"dense mismatch")
        if v["alert"]:
            require(all(v[name]==dense[k][name] for name in DELIVERY),"dense pixel mismatch")


def pixels(chain,seal):
    path=binary(chain,"pixels.npy")
    require(chain[1]["pixels.npy"]["sha256"]==seal["pixels"],"pixel file")
    a=np.load(path,allow_pickle=False)
    names=seal["digests"]
    require(names==sorted(set(names)) and a.shape==(len(names),2048) and a.dtype==np.int32,"pixel archive")
    for x,name in zip(a,names,strict=True):
        require(digest(x.tobytes())==name and len(set(x))==2048 and x.min()>=0 and x.max()<1024**2,"pixel list")
    return dict(zip(names,a,strict=True))


def read_seal(run,mode,source,head,model,panel,live=None):
    chain=trusted(run,"DINO54c-"+mode)
    seal=fetch(chain,"seal.json")
    s=read(run)
    require(set(seal)==HEADER and seal["mode"]==mode and seal["asset"]==ASSET and seal["panel"]==panel,"seal")
    require(seal["labels_read"] is False and seal["model"]==model and seal["live"]==live,"provenance")
    require(chain[1]["actor/head.npz"]["sha256"]==model==read(run,"runtime.json")["head"],"head")
    require(s["seal"]==chain[1]["seal.json"]["sha256"] and s["source"]==source and s["head"]==head,"run")
    cfg=read(run,"config.json")
    require(cfg["command"][-2:]==[str(chain[0]/"source/sealstage/supervisor.py"),mode],"command")
    src=read(run,"source.json")
    for k in SOURCE:
        require(src[k]==digest((chain[0]/"source"/k).read_bytes())==digest((Path(__file__).resolve().parents[1]/k).read_bytes()),
                "unmatched file "+k)
    require(src[SOURCE[0]]==seal["actor"] and src[SOURCE[1]]==seal["wrapper"],"code")
    uuid,obs=exclusive(run)
    return seal,pixels(chain,seal),s["seal"],dict(mode=mode,gpu=uuid,samples=obs)


def main():
    source,head,live,dense=parents()[:4]
    manifest,panel=panel_for(source)
    model=trusted(head,"DINO54a-head")[1]["head.npz"]["sha256"]
    phash=manifest[1]["panel.json"]["sha256"]
    a,x,ah,u=read_seal(live,"live",source,head,model,phash)
    b,y,bh,v=read_seal(dense,"dense",source,head,model,phash,ah)
    checks=[]
    old=set()
    cache={}
    for j,(p,g,h) in enumerate(zip(panel,a["batches"],b["batches"],strict=True)):
        expired()
        q=events(p,j,g,"live")
        r=events(p,j,h,"dense")
        require(stable(g["init"]["rules"])==stable(h["init"]["rules"]),"bank or thresholds")
        cross(q,r)
        for e in r.values():
            pairs(dict(side=784,style=e["shape"],center=e["center"],digest=e["pixels"]),y,cache)
            old.add(e["pixels"])
        checks.append(dict(batch=j,dev=len(p["dev"]),donors=len(p["donors"]),live=len(g["events"]),
                  dense=len(h["events"]),agreements=len(q),pixels_rebuilt=len(r),repeated=len(g["events"])-len(q)))
    require(set(y)==old and set(x)=={e["pixels"] for g in a["batches"] for e in g["events"] if e["alert"]},"pixel coverage")
    for name,arr in x.items():
        require(np.array_equal(y[name],arr),"live vs dense blob")
    gate=dict(source=source,panel=phash,model=model,head=head,asset=ASSET,actor=a["actor"],wrapper=a["wrapper"],
              live=live,dense=dense,live_seal=ah,dense_seal=bh,labels_read=False,accepted=True,checks=checks)
    receipt=dump(OUT/"accept.json",gate)
    table("batches.csv",checks)
    table("devices.csv",[u,v])
    save("summary.json",dict(**gate,receipt=receipt,
        limits="Development. No role lookup or private labels used. Same account. A separate score run must verify this receipt."))


if __name__=="__main__":
    main()
