"""PH00–01. MU, one image at a time. The two orderings share a single prefix."""
import json
import sys
import time

# Preserve native llava environment before importing torch.
from crossmass.replay import ABC, ENV, Native, PROMPT, digest, output
import torch
from PIL import Image
from common import OUT, expired, parent_file, read_jsonl, save, sha
from crossdensity.replay import single
from identical.freeze import restore
from llavadepth.core import names, readout, widths
from multitask.panel import rgb
from scorecard import parents, read


def record(e,z):
    assert torch.isfinite(z).all()
    return dict(scores=z.gather(1,e.tokix).tolist(),top=z.argmax(-1).tolist(),
                mass=z.softmax(-1).gather(1,e.tokix[:,:4]).sum(-1).tolist())


def difference(e,z,r):
    delta = (z-r).abs()
    result = dict(max=float(delta.max()),choice=float(delta.gather(1,e.tokix[:,:4]).max()),
                  same=int((z.argmax(-1)==r.argmax(-1)).sum()))
    assert result["choice"]<.25 and result["max"]<.5,result
    return result


def one(e,row,audit,arms_to_run):
    im = rgb(row).resize((392,392),Image.Resampling.BICUBIC)
    pix,v = e.visual(im)
    ix = torch.arange(576,device=e.dev)
    x,pos,pad = e.feed(v,ix,False)
    pre = e.prefix+576
    assert torch.equal(x[0,:pre],x[1,:pre]) and pad[:,:pre].all()
    assert (pos==torch.arange(x.shape[1],device=e.dev)).all()
    for i,(a,b) in enumerate(e.ref):
        assert torch.equal(x[i,:e.prefix],a) and torch.equal(x[i,pre:pre+len(b)],b)
        assert int(pad[i].sum())==pre+len(b)
    base = output(e,x,pos,pad)
    checks = single(e,pix,x,pos,pad,base,True) if audit else []
    cache = e.lm(inputs_embeds=x[:1,:pre],position_ids=pos[:1,:pre],use_cache=True).past_key_values
    assert all(t.shape==(1,32,pre,128) for kv in cache for t in kv)
    arms = dict(native=record(e,base))
    verify = {}
    for arm in arms_to_run:
        expired()
        z = readout(e,x,pos,pad,cache,arm)
        arms[arm] = record(e,z)
        if arm=="full":
            verify["native"] = difference(e,z,base)
        if audit and arm!="full":
            verify[arm] = difference(e,z,readout(e,x,pos,pad,cache,arm,padded=True))
    avg = v.float().view(12,2,12,2,-1).mean((1,3)).reshape(144,-1).half()
    small = e.feed(avg,ix.view(24,24)[::2,::2].reshape(-1),False)
    assert torch.equal(small[1][:,e.prefix+144:],pos[:,pre:])
    arms["mean"] = record(e,output(e,*small))
    return dict(image=row["sha256"],rgb=sha(im.tobytes()),pixels=digest(pix),visual=digest(v),
                position=digest(pos),arms=arms,verify=verify,single=checks)


@torch.inference_mode()
def main():
    part, = sys.argv[1:]
    frozen,assets,mv,ni = parents()[:4]
    config,ref = read(assets),read(mv)
    assert ref["inputs"][0]==assets and ref["freeze"]==config["freeze"] and ref["prompt"]==PROMPT
    assert read(ni)["part"]==part and read(ni)["inputs"][:3]==[frozen,assets,mv]
    archive = {r["uid"]:r for r in read_jsonl(parent_file(ni,"density.jsonl"))}
    jobs = restore(frozen,part)
    assert len(jobs)=={"pilot":24,"rest":105}[part]
    t = time.monotonic()
    seen = set()
    with (OUT/"depth.jsonl").open("x") as f:
        for i,(d,rs) in enumerate(jobs):
            expired()
            qs = [dict(prompt=PROMPT+a["prompt"],answers=list(ABC)) for a in d["views"]]
            assert len(qs)==2 and all(len(a["options"])==4 for a in d["views"])
            if i==0:
                e = Native(config,qs)
                assert e.mapping==ref["map"]
            else:
                e.questions(qs)
            assert all(toks==ref["tokens"] for toks in e.tokens)
            audit = d["task"] not in seen and (part=="pilot" or i<2)
            cases = [one(e,r,audit and j==0,names(part)) for j,r in enumerate(rs)]
            seen.add(d["task"])
            assert cases[0]["arms"]["none"]==cases[1]["arms"]["none"]
            assert cases[0]["position"]==cases[1]["position"]
            row = dict(uid=d["uid"],cases=cases,text=e.text,prefix=e.prefix,
                       templates=[sha(t["text"].encode()) for t in e.opts])
            if d["task"] not in ("analysis","object"):
                old = archive.pop(d["uid"])
                assert all(row[k]==old[k] for k in ("prefix","text","templates"))
                for a,b in zip(cases,old["cases"],strict=True):
                    assert all(a[k]==b[k] for k in ("image","rgb","pixels"))
                    assert a["visual"]==b["arms"]["full"]["content"]
                    for k,other in (("native","full"),("mean","mean")):
                        assert all(v==b["arms"][other][field] for field,v in a["arms"][k].items())
            print(json.dumps(row,allow_nan=False,separators=(",",":")),file=f,flush=True)
            if i%4==0:
                print(part,i+1,d["task"],round(time.monotonic()-t,2),cases[0]["verify"]["native"],flush=True)
    assert not archive
    save("summary.json",dict(inputs=parents(),model="LLaVA7",tokens=ref["tokens"],prompt=PROMPT,
         widths={a:widths(a) for a in names(part)},part=part,n=len(jobs),env=ENV,freeze=config["freeze"],
         map=e.mapping,side=336,peak=[torch.cuda.max_memory_allocated(i) for i in range(2)]))


if __name__=="__main__":
    main()
