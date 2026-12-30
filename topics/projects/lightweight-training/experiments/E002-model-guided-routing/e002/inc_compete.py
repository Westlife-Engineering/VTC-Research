"""V7. Reallocate outside-window reads at block 32 for fixed native 16+12 inputs."""
import argparse
from collections import Counter
from pathlib import Path

import torch

from . import inc_influence as v6, inc_compete_op as op, inc_compete_vision as vision
from . import inc_terminal as tm, signals
from .inc_resume import history
from .cohort import Sample
from .config import EXP,digest,run_dir
from .images import load
from .inc_cascade import ARM,X_MANIFEST
from .inc_fuse import require
from .inc_relay import selected
from .records import Store
from .runlog import Ledger,progress,stage,tensor_digest,write_json

ARMS = ("a",*op.ARMS)
TEST = "inc-compete"
FILES = sorted(set(["e002/inc_resume.py"]+tm.FILES+v6.FILES+["e002/"+k+".py" for k in
    ("inc_compete","inc_compete_vision","inc_compete_op")]))


def header(source,pairs,s,files=None):
    require(ARMS==vision.ARMS,"visual arms")
    return dict(schema="V7-v1",source=str(source),manifest=X_MANIFEST,model="qwen",support=s,
                pairs=digest(pairs),arm=ARM,arms=list(ARMS),refs=list(v6.SUP[s]),block=32,
                cells=12,query=48,heads=16,outside=2240,tf32=False,
                parents={k:digest(history(source.parent)/f"summary/{k}/audit.json") for k in
                         ("mlp","short","subspace-design","subspace-proof")},
                files={k:digest(EXP/k) if files is None else files[k] for k in FILES})


def references(host,sample,rid,checks):
    path = sample.support_image(rid)
    require(digest(path)==sample.support_rows[rid]["image_sha256"],"support image")
    features,bank,trace = v6.vi.stock(host,load(path,host.device))
    require((trace["pixels"],trace["z"])==checks[rid],"support replay")
    return {"z":features["z"]},{32:bank[32]},trace


def inputs(host,sample,obj,entry,ref,wrong):
    path = sample.data/obj["image"]
    require(digest(path)==obj["image_sha256"],"query image")
    cells = entry["query_cells"]
    current,trace = vision.encode(host,load(path,host.device),ref,wrong,cells)
    require((trace["query"]["pixels"],trace["query"]["z"])==(entry["query_pixels"],entry["query_sha"])
            and (trace["ref"]["pixels"],trace["ref"]["z"])==(entry["ref_pixels"],entry["ref_z_sha"]),
            "M7 natural paths")
    require(tensor_digest(current["a"])==entry["row_hashes"][2],"M7 query")
    r,ri = signals.pool_reference(ref[0]["z"],(24,24),4,4)
    require(ri.tolist()==entry["ref_anchors"],"M7 anchors")
    qi = torch.tensor(cells,device=host.device)
    return {a:(r,ri,current[a],qi,dict(ref_anchors=ri.tolist(),query_cells=cells)) for a in ARMS},trace


@torch.inference_mode()
def run(source,pairs,support):
    from .qwen import QwenHost
    out = run_dir()
    root = out.parents[2]
    require(__debug__ and source==root/"dataset" and out.parent==root/"work/compete01"
            and pairs.resolve()==out/"pairs.json","private shard")
    sample = Sample(source)
    require(sample.manifest_sha256==X_MANIFEST and len(sample.pairs)==360,"X")
    batch = selected(sample,pairs)
    entries,_ = v6.b8.index(history(root))
    checks = v6.parents(entries)
    donors = v6.views.allocation(sample)
    front = out/"provenance"
    cfg = front/"compete.json"
    store = Store(out/"answers/compete.jsonl")
    cert = Store(front/"items.jsonl")
    require(not any(p.exists() for p in (cfg,cert.path,store.path)),"new shard")
    write_json(cfg,header(source,pairs,support))
    fp = digest(cfg)
    ledger = Ledger(TEST,run=out,extra=dict(fingerprint=fp))
    with stage(ledger,pairs=len(batch)):
        host = QwenHost()
        require(not torch.backends.cuda.matmul.allow_tf32 and
                host.lm.text.config._attn_implementation=="sdpa","attention")
        keys = v6.SUP[support]
        left = Counter(donors[p["pair_id"]][k] for p in batch for k in keys)
        cache = {}
        for j,p in enumerate(batch):
            i = p["pair_id"]
            refs = [donors[i][k] for k in keys]
            require(refs[0]==p["support"][support] and refs[0]!=refs[1],"normal donors")
            for rid in refs:
                if rid not in cache:
                    cache[rid] = references(host,sample,rid,checks)
                    ledger.add(references=1)
            for role,obj in sample.sides(p):
                v = obj["view_id"]
                entry = entries["qwen",support,v]
                require(entry["ref"]==refs[0],"support assignment")
                variants,trace = inputs(host,sample,obj,entry,cache[refs[0]],cache[refs[1]])
                plan = {}
                for q in sample.questions_of(v):
                    plan[q["question_id"]] = tm.read_out(host,"qwen",variants,entry,q,j==0,fp,store,ledger,
                                                         arms=ARMS,test=TEST)
                cert.put((v,),dict(view_id=v,pair_id=i,role=role,image=obj["image_sha256"],
                    fingerprint=fp,support=support,refs=refs,model="qwen",trace=trace,row_sha=entry["row_sha"],
                    cells=entry["query_cells"],questions=plan))
                # Counts use a 16-head [48 receiver,2304 source] unit. _read runs on
                # query, true, shifted and self. Verification AVs cover inside,
                # joint (two units) and stock. Projection through merger is full length.
                ledger.add(queries=1,projection_replays=len(ARMS),mlp_replays=len(ARMS),merger_replays=len(ARMS),
                           true_qk=1,true_av=1,query_qk=1,query_av=1,wrong_qk=1,wrong_av=1,
                           verification_qk=1,verification_av=5)
            for rid in refs:
                left[rid]-=1
                if not left[rid]:
                    del cache[rid]
            progress(f"compete {support} {j+1}/{len(batch)} {len(store.keys)}")
        require(not cache and len(cert.keys)==len(batch)*2,"coverage")
        ledger.notes(certificates=digest(cert.path),answers=digest(store.path),n=len(store.keys))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source",type=Path,required=True)
    p.add_argument("--pairs",type=Path,required=True)
    p.add_argument("--support",choices=("R1","R2"),required=True)
    run(**vars(p.parse_args()))
