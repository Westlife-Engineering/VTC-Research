"""RE02. Intervene on one obsolete glyph only. Re-encode both endpoints independently."""
import json
import time
import torch
from PIL import ImageChops

from batchcode.design import base, restore
from common import OUT, expired, parent_file, read_jsonl, save, sha
from engine import tensor_hash
from fruitqa.read import setup, templates
from reallocateqa.measure import pooling
from retake.partial import WORDS
from retakeupdate.panel import OO, SEED, box, combine, frame, latest, load
from retakeupdate.read import layout, prompts, update
from scorecard import parents, read

ARMS = ("U", "K", "P")
PREV = "20261227T132204Z-gpu39-84367441a9f34174a0f3202890fb7631"


def previous(rid):
    assert rid==PREV
    h = read(rid)
    rows = read_jsonl(parent_file(rid, "pred.jsonl"))
    assert [r["case"] for r in rows]==load(h["inputs"][0])
    assert h["prompts"][0]==prompts(False) and h["model"]=="3B"
    selected = [r for r in rows if r["case"]["mode"]=="edit"]
    assert len(selected)==len({r["case"]["uid"] for r in selected})==48
    return h, selected


def intervene(g):
    c = g["role"][2]
    old, new = g["words"]
    v = sorted("0123456789", key=lambda z:sha(f"{SEED}/{g['id']}/{z}".encode()))[6]
    assert len({old[c],new[c],v})==3 and v not in new
    alt = old[:c]+v+old[c+1:]
    assert latest([alt,new],g["masks"])==g["goal"]
    return alt


def triple(rgb,g):
    old, new = g["words"]
    alt = intervene(g)
    face = g["face"]
    m,n = g["masks"]
    x = frame(rgb,face,old,m)
    z = frame(rgb,face,alt,m)
    y = frame(rgb,face,new,n)
    l,t,r,b = box(g["role"][2])
    L,T,R,B = ImageChops.difference(x,z).getbbox()
    assert l<=L<R<=r and t<=T<B<=b
    px,pz = combine(x,y,n),combine(z,y,n)
    assert px.tobytes()==pz.tobytes()
    assert [sha(i.tobytes()) for i in (x,y,px)]==g["images"]
    return [(x,y,px),(z,y,pz)]


def trace(e,rd,t,v,ix,a):
    # Native model forward, no past cache, one sequence. Verify the greedy path
    # token by token under the same causal mask, including the EOS decision.
    data = e.assemble(t,v,ix)
    ids = torch.tensor([a["tokens"]],device=e.device)
    n = ids.size(1)
    if n>1:
        x = e.model.get_input_embeddings()(ids[:,:-1])
        data["inputs_embeds"] = torch.cat([data["inputs_embeds"],x],1)
        pos = data["position_ids"]
        data["position_ids"] = torch.cat([pos,pos[:,:,-1:]+torch.arange(1,n,device=e.device)],2)
        mask = data["attention_mask"]
        data["attention_mask"] = torch.cat([mask,mask.new_ones((1,n-1))],1)
    z = e.model(**data).logits[0,-n:].float()
    assert torch.isfinite(z).all()
    which = z.argmax(-1)
    first = z[0,rd.letter]
    signed = z.gather(1,ids.T).flatten()
    z.scatter_(1,ids.T,-torch.inf)
    return dict(greedy=which.tolist(), lead=(signed-z.amax(-1)).tolist(), scores=first.tolist())


@torch.inference_mode()
def main():
    ids=parents()
    h,rows=previous(ids[0])
    rgbs={r["id"]:base(r) for r,_ in restore(read(OO)["inputs"][0])}
    e,rd=setup("3B",ids,WORDS)
    spans, slots = layout()
    ix = torch.tensor([s[0] for s,_ in spans],device=e.device)
    assert h["positions"]==ix.tolist() and h["slots"]==slots and h["tokens"]==rd.ids and h["lock"]==e.lock
    start = time.monotonic()
    ts = None
    signatures = {}

    def observe(im):
        nonlocal ts
        key = sha(im.tobytes())
        p = e.prepare(im,392)
        assert torch.isfinite(p["visual"]).all()
        (v,_),coord,_ = pooling(p["visual"],spans)
        assert torch.equal(coord,ix)
        if ts is None:
            ts = templates(e,p,im,prompts(False),True,WORDS,True)
            assert h["templates"]["single"]==[[u["template"],u["text"]] for u in ts]
        sig = dict(native=tensor_hash(p["visual"]),content=tensor_hash(v),pixels=tensor_hash(p["pixels"]))
        if key in h["images"]:
            assert sig==h["images"][key]
        assert sig==signatures.setdefault(key,sig)
        return v,key

    with (OUT/"withdraw.jsonl").open("x") as f:
        for i,r in enumerate(rows):
            expired()
            g = r["case"]
            c = g["role"][2]
            keep = g["masks"][1]
            records = []
            for k,ims in enumerate(triple(rgbs[g["id"]],g)):
                (x,a),(y,b),(p,d) = [observe(im) for im in ims]
                views = update(x,y,slots,keep,c)
                views["P"] = p
                if k==0:
                    prior = views
                arms = {}
                for name in ARMS:
                    v = views[name]
                    digest = tensor_hash(v)
                    if not k:
                        assert digest==r["arms"][name]["digest"]
                    changed = (v!=prior[name]).any(1).nonzero().flatten().tolist()
                    if k:
                        assert changed==dict(P=[],U=[slots[keep]],K=sorted([slots[keep],slots[c]]))[name]
                    ans = rd.run(None,ts,v,ix,name,cap=8)
                    replay = {q:trace(e,rd,ts[j],v,ix,ans[j]) for q,j in (("code",0),("c",c+1))}
                    arms[name] = dict(digest=digest,changed=changed,answers=ans,trace=replay)
                records.append(dict(images=[a,b,d],donor=tensor_hash(x[slots[keep]]),arms=arms))
            print(json.dumps(dict(uid=g["uid"],alt=intervene(g),records=records),
                             separators=(",",":"),allow_nan=False),file=f,flush=True)
            if (i+1)%8==0:
                print(i+1,rd.calls,round(time.monotonic()-start,1))
    assert rd.calls==288
    save("summary.json",dict(inputs=ids,n=len(rows),calls=rd.calls,model="3B",arms=ARMS,images=signatures,
              slots=slots,positions=ix.tolist(),words=WORDS,tokens=rd.ids,prompts=prompts(False),
              templates=h["templates"]["single"],cap=8,peak=torch.cuda.max_memory_allocated()))


if __name__=="__main__":
    main()
