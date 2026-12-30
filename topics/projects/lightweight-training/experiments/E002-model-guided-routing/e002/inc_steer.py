"""C7. Native signed write from the periphery. No annotations enter the selector."""
import argparse
from pathlib import Path

import torch

from . import inc_influence as v6, inc_steer_op as op, inc_restore_vision as vision
from . import inc_terminal as tm, signals
from .cohort import Sample
from .config import EXP,digest,run_dir
from .images import load
from .inc_cascade import ARM,X_MANIFEST
from .inc_fuse import require
from .inc_relay import selected
from .records import Store
from .runlog import Ledger,progress,stage,tensor_digest,write_json

ARMS = op.ARMS
TEST = "inc-steer"
FILES = sorted(set(tm.FILES+v6.FILES+["e002/"+k+".py" for k in
    ("inc_steer","inc_steer_op","inc_restore_vision","inc_rank")]))


def header(source,pairs,s,files=None):
    return dict(schema="C7-v1",source=str(source),manifest=X_MANIFEST,model="qwen",support=s,
                pairs=digest(pairs),arm=ARM,arms=list(ARMS),axis_order=list(op.AXES),top=6,
                cells=12,angle=op.ANGLE,limit=op.LIMIT,bytes=op.BYTES,tf32=False,
                parents={k:digest(source.parent/f"summary/{k}/audit.json") for k in
                         ("mlp","short","subspace-design","subspace-proof")},
                files={k:digest(EXP/k) if files is None else files[k] for k in FILES})


def inputs(host,query,ref,tape):
    """Uses only a single raw query/support pair, with separate diagnosis passes."""
    stock = {a:host.features(*image,taps=(16,24)) for a,image in (("query",query),("ref",ref))}
    scores = torch.stack([signals.local_deviation(stock["query"][k],stock["ref"][k],(24,24))[0]
                          for k in ("h16","h24")])
    design = op.plan(scores)
    info = dict(design=design)
    result = {}
    for name,image in (("query",query),("ref",ref)):
        _,(states,),trace = vision.encode(host,None,image,False,design["target"],[design["place"]])
        require(torch.equal(stock[name]["z"],states["a"]),"unaltered merger replay")
        for k in ("h16","h24"):
            require(tensor_digest(stock[name][k])==trace["trials"][0]["hashes"]["a"][k],"selector replay")
        info[name] = dict(pixels=tensor_digest(image[0]),z=tensor_digest(states["a"]),trace=trace)
        result[name] = states
    cells = sorted(design["order"])
    qi = torch.tensor(cells,device=host.device)
    core = result["query"]["a"].index_select(0,qi)
    packet = op.encode(core,result["query"],result["ref"],design)
    rotated,data = op.rotate(packet)
    require(torch.equal(rotated["a"].to(host.device),core),"unchanged core")
    info.update(data,offset=tape.tell())
    require(tape.write(packet)==op.BYTES,"short packet")
    r,ri = signals.pool_reference(result["ref"]["a"],(24,24),4,4)
    return {a:(r,ri,rotated[a].to(host.device),qi,dict(ref_anchors=ri.tolist(),query_cells=cells))
            for a in ARMS},info


def counts(design):
    physical = vision.counts(False,[design["place"]])
    return dict(queries=1,selector_vision=2,**{k:2*v for k,v in physical.items()})


@torch.no_grad()
def run(source,pairs,support):
    from .qwen import QwenHost
    out = run_dir()
    root = out.parents[2]
    require(__debug__ and source==root/"dataset" and out.parent==root/"work/steer01"
            and pairs.resolve()==out/"pairs.json","private shard")
    sample = Sample(source)
    require(sample.manifest_sha256==X_MANIFEST and len(sample.pairs)==360,"X")
    batch = selected(sample,pairs)
    entries,_ = v6.b8.index(root)
    front = out/"provenance"
    cfg = front/"steer.json"
    store = Store(out/"answers/steer.jsonl")
    cert = Store(front/"items.jsonl")
    data = front/"rotation.bin"
    require(not any(p.exists() for p in (cfg,cert.path,store.path,data)),"new shard")
    write_json(cfg,header(source,pairs,support))
    fp = digest(cfg)
    ledger = Ledger(TEST,run=out,extra=dict(fingerprint=fp))
    torch.set_num_threads(1)
    with stage(ledger,pairs=len(batch)),data.open("xb") as tape:
        host = QwenHost()
        require(not torch.backends.cuda.matmul.allow_tf32 and host.lm.text.config._attn_implementation=="sdpa",
                "arithmetic")
        for j,p in enumerate(batch):
            i = p["pair_id"]
            rid = p["support"][support]
            ref = load(sample.support_image(rid),host.device)
            for role,obj in sample.sides(p):
                v = obj["view_id"]
                entry = entries["qwen",support,v]
                variants,info = inputs(host,load(sample.data/obj["image"],host.device),ref,tape)
                require(entry["ref"]==rid and sorted(info["design"]["order"])==entry["query_cells"] and
                    (info["query"]["pixels"],info["query"]["z"])==(entry["query_pixels"],entry["query_sha"]) and
                    (info["ref"]["pixels"],info["ref"]["z"])==(entry["ref_pixels"],entry["ref_z_sha"]) and
                    info["rows"]["a"]==entry["row_hashes"][2],"M7 inputs")
                plan = {q["question_id"]:tm.read_out(host,"qwen",variants,entry,q,j==0,fp,store,ledger,
                        arms=ARMS,test=TEST) for q in sample.questions_of(v)}
                cert.put((v,),dict(view_id=v,pair_id=i,role=role,image=obj["image_sha256"],model="qwen",
                    fingerprint=fp,support=support,ref=rid,trace=info,row_sha=entry["row_sha"],questions=plan))
                ledger.add(**counts(info["design"]))
            progress(f"steer {support} {j+1}/{len(batch)} {len(store.keys)}")
        require(len(cert.keys)==len(batch)*2 and tape.tell()==len(cert.keys)*op.BYTES,"coverage")
        tape.flush()
        ledger.notes(certificates=digest(cert.path),answers=digest(store.path),rotation=digest(data),n=len(store.keys))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source",type=Path,required=True)
    p.add_argument("--pairs",type=Path,required=True)
    p.add_argument("--support",choices=("R1","R2"),required=True)
    run(**vars(p.parse_args()))
