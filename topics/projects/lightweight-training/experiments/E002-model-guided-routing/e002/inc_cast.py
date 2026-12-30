"""C6. Transfer a leave-window-out direction from V or N into a fixed third receiver."""
import argparse
from pathlib import Path

import torch

from . import inc_sender_input as data, inc_recipient as b, inc_normalaxis as normal
from .inc_recipient import (Sample, EXP, digest, run_dir, load, require, selected, Store, Ledger,
                            progress, stage, tensor_digest, write_json, op)
from .inc_sender_input import MODELS, SUPPORTS, RECEIVERS

ARMS = tuple("VNvn")
FILES = sorted(set(normal.FILES + ["e002/inc_cast.py","e002/inc_sender_input.py","e002/inc_decode_path.py"]))


def header(source,pairs,s,model,files=None):
    return dict(schema="C6-v1",manifest=b.X_MANIFEST,model=model,support=s,source=str(source),pairs=digest(pairs),
                parent=b.header(source,pairs,s,model,files),receivers=RECEIVERS,arms=list(ARMS),
                files={k:digest(EXP/k) if files is None else files[k] for k in FILES})


def unit(x):
    return x/op._norm(x)


def gram(x):
    # Accumulate the pairwise audit in FP64. This never changes a readout tensor.
    q = unit(x.double())
    return q @ q.T


def rms(x):
    return float(x.square().mean().sqrt())


def donor(x,y,ids):
    require(x.dtype==y.dtype==torch.bfloat16 and x.shape==y.shape and len(x)==len(ids),"donor endpoints")
    return op._means(y.float()-x.float(),ids)


def apply(x,y,means,ids):
    require(set(means)==set("VN") and len(ids)==len(x)==len(y) and x.shape==y.shape and
            x.dtype==y.dtype==torch.bfloat16 and x.size(1)%2==0 and x.device==y.device,"receiver endpoints")
    a,r = x.float(),y.float()
    nx,ny = op._norm(a),op._norm(r)
    e = a/nx
    center = (r*e).sum(1,keepdim=True)*e
    size = op._norm(r-center)
    theta = 2*torch.atan2(op._norm(r/ny-e),op._norm(r/ny+e))
    require(((nx>0)&(ny>0)&(size>op._EPS*ny)).all(),"invalid receiver rotation")
    natural = unit(op._project(r,e))
    out,dose,directions,grams = {},{},{},{}
    base = gram(r)
    for arm in ARMS:
        mu = means[arm.upper()]
        require(mu.shape==(len(ids)//16,x.size(1)) and mu.dtype==torch.float32,"donor dimensions")
        if arm.islower():
            mu = mu.roll(x.size(1)//2,1)
        source = mu.index_select(0,ids.to(x.device))
        pr = op._project(source,e)
        require((op._norm(pr)>op._EPS*op._norm(source)).all(),"invalid donor direction")
        h = unit(pr)
        z = (center+size*h).bfloat16()
        out[arm] = z
        directions[arm] = unit(op._project(z.float(),e))
        grams[arm] = gram(z)
        # C1 reserves the name n for a zero-angle control. All C6 donors are rotated.
        d = op._dose("b",z,a,e,nx,ny,theta,natural)
        require(max(d["angle_error_max"],d["norm_error_max"])<op.LIMIT and d["changed_rows"]==len(x),
                "dose after BF16 conversion")
        dose[arm] = dict(d,gram_rms=rms(grams[arm]-base),projected=float((op._norm(pr)/op._norm(source)).mean()))
    for k,d in dose.items():
        alt = dict(V="N",N="V",v="n",n="v")[k]
        d["other_cos"] = float((directions[k]*directions[alt]).sum(1).mean())
        d["blind_cos"] = float((directions[k]*directions[k.swapcase()]).sum(1).mean())
        d["switch_rms"] = rms(grams[k]-grams[alt])
    require(len(set(d["sha"] for d in dose.values()))==4,"duplicate intervention")
    proof = dict(columns=x.size(1),x=tensor_digest(x),r=tensor_digest(y),
                 means={k:tensor_digest(z) for k,z in means.items()},dose=dose)
    proof["checksum"] = op._checksum(proof)
    return out,proof


class Pathway:
    name = "cast"
    arms = ARMS
    header = staticmethod(header)

    def __init__(self,store,i,r,ref,states,means,ids,trace,first=True):
        self.store,self.partition,self.receiver = store,i,r
        self.ref,self.states,self.means,self.ids,self.trace = ref,states,means,ids,trace

        self.skip = not first and r in "VN"
        if self.skip:
            self.arms = tuple(a for a in ARMS if a!=r)

    def put(self,key,row):
        self.store.put((self.partition,self.receiver,*key),dict(row,partition=self.partition,receiver=self.receiver))

    def tower(self,host,pixels,query,ad,trial,entry):
        require(self.partition==trial["pair_id"] and self.trace["hashes"]["a"]["z"]==entry["query_sha"],
                "physical receiver")
        values = {g:apply(x,y,self.means[g],self.ids) for g,(x,y) in self.states.items()}
        if self.skip:
            self.omitted = {g:z.pop(self.receiver) for g,(z,witness) in values.items()}
        return self.ref,values,dict(trials=[self.trace],counts=normal.reads(ad,trial,1))


    def identity(self,result,host,ad,entry,q,ref,trial):
        """Rebuild the exact omitted packed input; the checker requires equality with C1."""
        lm = host.lm
        ids = host.ids(q["body"]) if ad else lm.ids_for(lm.template(q["body"]),[576,576])
        pos = lm.positions(ids,host.grid(2) if ad else b.grid(host.device))
        vi = torch.tensor(trial["readable"],device=host.device)
        ri = torch.arange(576,device=host.device)
        for g,z in self.omitted.items():
            inp = self.ref if ad else ref,ri,z,vi,{}
            _,sel = b.packed_input(host,q,ids,pos,inp,dict(row_hashes=b.inc_native.identity(inp),
                support=entry["support"],support_view_id=entry["ref"]))
            result["regions"][g]["links"][self.receiver] = dict(origin="reuse",selection=sel,alias=None)


def one(model,sample,host,pair,peer,s,trial,entries,fp,ledger,store,first):
    ad = model=="ad"
    i = pair["pair_id"]
    views = data.receivers(pair,peer)
    rid = pair["support"][s]
    px = load(sample.support_image(rid),host.device)
    ref = None if ad else host.features(*px,taps=(16,24))["z"]
    ledger.add(supports=1,ref_tower=int(not ad))
    images = {r:sample.items[v] for r,v in views.items()}
    queries = {r:load(sample.data/a["image"],host.device) for r,a in images.items()}
    stages = {r:normal.endpoints(host,px,q,ad,trial) for r,q in queries.items()}
    _,ids,_ = op._layout(trial["readable"])
    means = {g:{a:donor(*stages[a][1][g],ids) for a in "VN"} for g in b.REGIONS}
    receivers = {}
    for r,v in views.items():
        q = sample.by_question[v+"::binary"]
        e = entries[model,s,v]
        z,states,trace = stages[r]
        context = Pathway(store,i,r,z,states,means,ids,trace,first)
        result = b.question(host,model,px,ref,queries[r],q,e,[trial],False,fp,ledger,context,context)
        if context.skip:
            context.identity(result,host,ad,e,q,ref,trial)
            ledger.add(reuse=2)
        elif r in "VN":
            ledger.add(self_replays=2)
        receivers[r] = dict(result,view_id=v,image=images[r]["image_sha256"],pair_id=q["pair_id"],role=q["role"])
        ledger.add(queries=1,tests=len(b.REGIONS)*len(ARMS))
    return dict(model=model,support=s,pair_id=i,peer=peer["pair_id"],receivers=receivers,fingerprint=fp)


@torch.no_grad()
def run(source,pairs,model,support):
    from .qwen import QwenHost
    from .adcopilot import ADHost
    out = run_dir()
    root = out.parents[2]
    require(__debug__ and source==root/"dataset" and out.parent==root/"work/cast01b" and
            pairs.resolve()==out/"pairs.json","private shard")
    torch.set_float32_matmul_precision("highest")
    sample = Sample(source)
    require(sample.manifest_sha256==b.X_MANIFEST and len(sample.pairs)==360,"X only")
    graph = b.design.index(root)
    entries,_ = b.b8.index(root)
    lookup = {p["pair_id"]:p for p in sample.pairs}
    nxt = data.cycle(lookup)
    batch = selected(sample,pairs)
    proof = out/"provenance/cast.json"
    cert = Store(out/"provenance/items.jsonl")
    store = Store(out/"answers/cast.jsonl")
    require(not any(p.exists() for p in (proof,store.path,cert.path)),"new shard")
    write_json(proof,header(source,pairs,support,model))
    fp = digest(proof)
    ledger = Ledger("inc-cast",run=out,extra=dict(fingerprint=fp))
    with stage(ledger,pairs=len(batch)):
        host = ADHost() if model=="ad" else QwenHost()
        require(host.lm.text.config._attn_implementation=="sdpa","attention")
        for j,p in enumerate(batch):
            i = p["pair_id"]
            trial = graph[i,support][0]
            require(not trial["peer"] and i==trial["pair_id"] and support==trial["support"],"partition")
            cert.put((i,),one(model,sample,host,p,lookup[nxt[i]],support,trial,entries,fp,ledger,store,j==0))
            progress(f"C6 {model} {support} {j+1}/{len(batch)} {len(store.keys)}")
        require(len(cert.keys)==len(batch) and len(store.keys)==20*len(batch)+4 and
                ledger.counts["new"]==len(store.keys),"coverage and aliases")
        ledger.notes(answers=digest(store.path),certificates=digest(cert.path),n=len(store.keys))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source",type=Path,required=True)
    p.add_argument("--pairs",type=Path,required=True)
    p.add_argument("--support",choices=SUPPORTS,required=True)
    p.add_argument("--model",choices=MODELS,required=True)
    run(**vars(p.parse_args()))
