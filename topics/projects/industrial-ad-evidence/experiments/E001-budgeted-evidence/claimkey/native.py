"""PZ. Fit two directions on 24 pairs. Encode the reserved 105 development pairs independently."""
import sys
import os
import time
import json
os.environ["IED_LATEJOIN_FAMILY"]=sys.argv[1]
import latejoin.replay as r
import torch
from PIL import Image

from claimkey.axis import extract,inject,center,fit,encode,geometry,letter_scores
from common import OUT,expired,save,parent_file,read_jsonl,sha
from identical.freeze import restore
from latejoin.core import join,mask,distance
from latejoin.rebind import native_trig
from latejoin.markers import signature
from multitask.panel import rgb
from scorecard import parents,read


def endpoint(tail,pos,banks,pre,k,arm,run):
    n=tail.shape[1]
    state=tuple(tuple(t.expand(2,-1,-1,-1) for t in kv) for kv in banks["M" if arm=="mean" else "F"])
    m=mask(tail,pre,k,pre+k,n,[] if arm=="none" else list(range(n))).expand(2,-1,-1,-1)
    return run(tail,pos,state,m,True)


def last(run,banks,tail,pos,pre,text):
    # Only the image-independent prefix and the given text states are available.
    n=tail.shape[1]
    pure=tuple(tuple(t[:,:,:pre] for t in kv) for kv in banks["F"])
    ctx=join(pure,text,n-1)
    m=mask(tail,pre,0,pre+n-1,1,(0,)).expand(2,-1,-1,-1)
    return run(tail[:,-1:],pos[...,-1:],ctx,m,False)[0]


def checked(rid,filename="join.jsonl"):
    p=parent_file(rid,filename)
    assert sha(p.read_bytes())==read(rid)["digest"]
    return read_jsonl(p)


def source(ids,part):
    model=sys.argv[1]
    frozen,base,assets,tests,slots,control=ids[:6]
    assert read(tests)["passed"]==3 and read(base)["inputs"][:2]==[frozen,assets]
    ref,meta=read(base),read(assets)
    assert ref["model"]==read(control)["model"]==model==read(slots)["model"]
    assert read(control)["inputs"][:3]==[frozen,base,assets]
    assert read(control)["inputs"][4]==slots and read(control)["part"]==part
    marks=checked(slots,"slots.jsonl")
    data=restore(frozen,part)
    raw=read_jsonl(parent_file(base,"depth.jsonl"))
    old=checked(control)
    assert len(data)==len(old)==len(marks)==len(raw)==(24 if part=="pilot" else 105)
    if r.LL:
        rd=None
    else:
        e=r.Sharded(meta["source"])
        rd=r.Answer(e)
        assert rd.ids==ref["tokens"]
    for i,((d,rs),a,b,v) in enumerate(zip(data,raw,marks,old,strict=True)):
        expired()
        assert a["uid"]==b["uid"]==v["uid"]==d["uid"]
        assert d["digests"]==[u["sha256"] for u in rs]
        if r.LL:
            qs=[dict(prompt=r.PROMPT+t["prompt"],answers=list(r.ABC)) for t in d["views"]]
            if i==0:
                e=r.Native(meta,qs)
                assert e.mapping==ref["map"] and meta["freeze"]==ref["freeze"]
            else:
                e.questions(qs)
            assert all(a1==ref["tokens"] for a1 in e.tokens)
            assert [sha(q["text"].encode()) for q in e.opts]==a["templates"]
        def run(*args):
            return r.ll_forward(e,*args) if r.LL else r.q_forward(e,rd,*args)
        yield e,rd,run,d,rs,a,b["records"],v


def build(e,rd,d,obj,base,slots,audit):
    assert obj["sha256"]==base["image"]
    im=rgb(obj).resize((392,392),Image.Resampling.BICUBIC)
    pre,w,tail,pos,banks,tokens=r.make(e,rd,im,d,base,audit)
    assert [signature(t) for t in tokens]==[u["digest"] for u in slots]
    geo=geometry(*native_trig(e,r.LL,tail,pos),slots)
    return pre,w,tail,pos,banks,geo


def loadaxis(rid):
    src=parent_file(rid,"axis.pt")
    h=read(rid)
    assert h["model"]==sys.argv[1] and h["part"]=="pilot" and h["axis_hash"]==sha(src.read_bytes())
    return torch.load(src,map_location="cpu",weights_only=True)


@torch.inference_mode()
def main():
    model,part=sys.argv[1:3]
    assert part in ("pilot","rest")
    training=part=="pilot"
    ids=parents()
    if not training:
        axes=loadaxis(ids[6])
        assert read(ids[6])["inputs"][0]==ids[0]
    train_x,train_y=[],[]
    path=OUT/"keys.jsonl"
    tic=time.monotonic()
    with path.open("x") as f:
        for i,(e,rd,run,d,rs,raw,slots,baseline) in enumerate(source(ids,part)):
            answers=[]
            for j,(obj,orig,ctrl) in enumerate(zip(rs,raw["cases"],baseline["cases"],strict=True)):
                assert obj["sha256"]==ctrl["image"]
                pre,w,tail,pos,banks,geo=build(e,rd,d,obj,orig,slots,i<2 and j==0)
                arms,states,checks={}, {}, {}
                for u in ("full","mean","none"):
                    k=w//4 if u=="mean" else w
                    arms[u],states[u]=endpoint(tail,pos,banks,pre,k,u,run)
                    checks[u]=distance(arms[u],ctrl["arms"][u])
                records={}
                for arm in ("full","mean"):
                    delta=extract(states[arm],states["none"],geo)
                    logit=letter_scores(arms[arm])-letter_scores(arms["none"])
                    if arm=="full":
                        arms["k"]=last(run,banks,tail,pos,pre,inject(states["none"],delta,geo))
                        arms["center"]=last(run,banks,tail,pos,pre,inject(states["none"],center(delta),geo))
                        if training:
                            checks["k"]=distance(arms["k"],ctrl["arms"]["own.k.0"])
                            train_x.append(delta.cpu())
                            train_y.append(logit)
                    if not training:
                        sent=encode(delta.cpu(),logit,axes)
                        assert all(torch.isfinite(t).all() for t in sent.values())
                        records[arm]={k:v.tolist() for k,v in sent.items()}
                assert max(v["max_error"] for v in checks.values())<.25,checks
                answers.append(dict(image=orig["image"],arms=arms,records=records,checks=checks))
                del states,banks
            print(json.dumps(dict(uid=d["uid"],cases=answers),allow_nan=False,separators=(",",":")),file=f,flush=True)
            if i%10==0:
                print(i+1,part,d["task"],round(time.monotonic()-tic,2),answers[0]["checks"],flush=True)
    extra={}
    if training:
        x,y=torch.cat(train_x),torch.cat(train_y)
        assert x.shape==(96,4,131072 if r.LL else 14336)
        axes,stats=fit(x,y)
        dest=OUT/"axis.pt"
        torch.save(axes,dest)
        extra=dict(stats=stats,axis_hash=sha(dest.read_bytes()),dim=x.shape[-1],scale=float(axes["logit_scale"]))
    save("summary.json",dict(inputs=ids,model=model,part=part,n=i+1,tokens=read(ids[1])["tokens"],arms=list(arms),
        digest=sha(path.read_bytes()),peak=[torch.cuda.max_memory_allocated(k) for k in range(2)],**extra))


if __name__=="__main__":
    main()
