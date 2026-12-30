"""B8. Read only frozen 16+12 tensors. M7 is the source of all identity runs."""
import argparse
from collections import defaultdict
import json
from pathlib import Path

import torch

from . import inc_native, inc_subspace_design as design
from .cohort import Sample
from .config import EXP, digest, run_dir
from .inc_ablate import packed_input
from .inc_cascade import X_MANIFEST
from .inc_fuse import require, sha
from .inc_relay import selected
from .main_table import answer_record, grid
from .records import Store
from .runlog import Ledger, progress, stage, write_json

FILES=["e002/"+s+".py" for s in ("inc_subspace","inc_subspace_verify","inc_subspace_design","inc_subspace_op","inc_relay",
       "inc_ablate","inc_native","inc_fuse","inc_cascade","config","qwen","adcopilot","cohort","lm",
       "main_table","records","runlog")]+["pilot.json"]
KEEP=("question_id","view_id","pair_id","product","camera","role","kind","small_batch","defect_code",
      "area_bin","truth_letter","truth_semantic","asked_id","body_sha256","input","answer","scores","margin")


def index(root):
    base=root/"summary/subspace-design"
    meta=json.loads((base/"audit.json").read_bytes())
    require(meta["manifest"]==X_MANIFEST and meta["stage"]=="subspace-design" and
            meta["arms"]==list(design.ARMS) and meta["length"]==design.LENGTH and
            meta["module"]==digest(design.__file__),"design provenance")
    data=(base/"inputs.jsonl").read_bytes()
    require(sha(data)==meta["sha"]["inputs.jsonl"],"B8 input index")
    inputs={}
    for row in map(json.loads,data.splitlines()):
        k=row["model"],row["support"],row["view_id"]
        require(k not in inputs,"duplicate packet")
        inputs[k]=row
    require(meta["packets"]==len(inputs)==2880 and
            sorted(z["offset"] for z in inputs.values())==list(range(0,2880*design.LENGTH,design.LENGTH))
            and (base/"rows.bin").stat().st_size==len(inputs)*design.LENGTH,"packet offsets")
    return inputs,meta


def parents(root,entries):
    locations=defaultdict(dict)
    for z in entries:
        k=z["model"],z["support"],z["view_id"]
        path=root/"work/mlp01"/z["shard"]/"answers/mlp.jsonl"
        require(path.resolve()==path and path.is_relative_to(root/"work/mlp01"),"invalid parent path")
        require(z["line"] not in locations[path],"duplicate M7 line")
        locations[path][z["line"]]=k,z
    answers={}
    for path,numbered in locations.items():
        with path.open("rb") as f:
            for i,b in enumerate(f,1):
                if i not in numbered:
                    continue
                k,z=numbered[i]
                require(sha(b.rstrip(b"\r\n"))==z["row_sha"],"M7 row")
                v=json.loads(b)
                require(k not in answers and v["key"]==["a",k[-1]+"::binary"] and
                        (v["model"],v["support"],v["view_id"])==k and v["test"]=="inc-mlp" and
                        v["selection"]["row_hashes"]==z["row_hashes"] and
                        v["selection"]["support_view_id"]==z["ref"],"baseline mismatch")
                answers[k]={a:v[a] for a in (*KEEP,"selection")}
    require(len(answers)==len(entries),"missing M7 parent")
    return answers


def metadata(source,pairs,model,support,files=None):
    base=source.parent/"summary/subspace-design"
    checked=source.parent/"summary/subspace-proof/audit.json"
    review=json.loads(checked.read_bytes())
    require(review["inputs"][str(base/"audit.json")]==digest(base/"audit.json") and
            review["packets"]==2880 and review["gate"][model],"unverified packets")
    return dict(schema="e002/B8-v1",source=str(source),manifest=X_MANIFEST,
                pairs=digest(pairs),model=model,support=support,arms=list(design.ARMS),
                rows=design.LENGTH,design=digest(base/"audit.json"),proof=digest(checked),
                files={k:digest(EXP/k) if files is None else files[k] for k in FILES})


def comparison(model):
    return "off" if model=="ad" else "absent"


def process(host,model,support,q,entry,old,r16,values,first,fp,ledger,store):
    refid=entry["ref"]
    lm=host.lm
    require(q["prefix"]==lm.prefix and q["kind"]=="binary","binary template")
    ad=model=="ad"
    ids=host.ids(q["body"]) if ad else lm.ids_for(lm.template(q["body"]),[576,576])
    pos=lm.positions(ids,host.grid(2) if ad else grid(host.device))
    cells=entry["query_cells"]
    ri=torch.tensor(design.POOL,device=host.device)
    qi=torch.tensor(cells,device=host.device)
    prev={}
    for a in design.ARMS:
        inp=(r16.to(host.device),ri,values[a].to(host.device),qi,dict(ref_anchors=design.POOL,query_cells=cells))
        packet=inc_native.identity(inp)
        expected=list(entry["row_hashes"])
        expected[2]=entry["arms"][a]
        require(expected==packet,"intervention changed shape or content")
        info=dict(support=support,support_view_id=refid,comparison=comparison(model),row_hashes=packet)
        packed,sel=packed_input(host,q,ids,pos,inp,info)
        require(all(sel[k]==old["selection"][k] for k in sel if k not in ("embeds_sha256","row_hashes")),
                "position or template changed")
        if a=="a":
            require(sel["embeds_sha256"]==old["selection"]["embeds_sha256"],"M7 endpoint")
        alias=prev.get(sel["embeds_sha256"])
        reuse=old if a=="a" else alias
        replay=first and a=="a"
        if reuse is None or replay:
            rec=answer_record(lm,packed,q,sel,a,support)
            require(rec["answer"]["decode_ok"],"decode positions")
            if replay:
                canonical=json.loads(json.dumps(rec))
                require(all(canonical[k]==old[k] for k in KEEP),"B8 replay drift")
            origin="replay" if replay else "new"
            ledger.add(generations=1,generated_tokens=rec["answer"]["steps"])
        else:
            require(reuse["selection"]["row_hashes"]==sel["row_hashes"],"alias collision")
            rec={k:reuse[k] for k in KEEP}
            rec.update(variant=a,selection=sel,seconds=0.,support=support)
            origin="reuse" if a=="a" else "alias"
        rec.update(test="inc-subspace",model=model,arm=a,fingerprint=fp,origin=origin,
                   alias=alias["arm"] if alias else None,source_sha256=entry["row_sha"],packet_sha256=entry["sha"])
        store.put((a,q["question_id"]),rec)
        prev.setdefault(sel["embeds_sha256"],rec)
        ledger.add(records=1,**{origin:1})


@torch.no_grad()
def run(source,pairs,model,support):
    from .qwen import QwenHost
    from .adcopilot import ADHost
    root=source.parent
    out=run_dir()
    require(__debug__ and out.parents[2]==root and source==root/"dataset" and pairs==out/"pairs.json","shard")
    sample=Sample(source)
    require(sample.manifest_sha256==X_MANIFEST,"X manifest")
    data=selected(sample,pairs)
    views=[z["view_id"] for p in data for _,z in sample.sides(p)]
    inventory,audit=index(root)
    require(audit["gate"][model] and audit["dependencies"][design.op.__name__]==digest(design.op.__file__),
            "model did not pass geometry gate")
    entries=[inventory[model,support,v] for v in views]
    old=parents(root,entries)
    header=out/"provenance/subspace.json"
    write_json(header,metadata(source,pairs,model,support))
    fp=digest(header)
    store=Store(out/"answers/subspace.jsonl")
    require(not store.keys,"use a fresh attempt")
    ledger=Ledger("inc-subspace",run=out,extra=dict(fingerprint=fp))
    with stage(ledger,pairs=len(data)):
        host=ADHost() if model=="ad" else QwenHost()
        require(host.lm.text.config._attn_implementation=="sdpa","attention")
        with (root/"summary/subspace-design/rows.bin").open("rb") as stream:
            for j,p in enumerate(data):
                for role,item in sample.sides(p):
                    view=item["view_id"]
                    k=model,support,view
                    z=inventory[k]
                    require(z["ref"]==p["support"][support] and old[k]["role"]==role,"view join")
                    ref,query=design.read_rows(root,stream,z)
                    process(host,model,support,sample.by_question[view+"::binary"],z,old[k],ref,query,
                            j==0,fp,ledger,store)
                progress(f"{model} {support} B8 {j+1}/{len(data)} {len(store.keys)}",run=out)
        require(len(store.keys)==10*len(data),"missing answers")
        ledger.notes(answers=digest(store.path),n=len(store.keys))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source",type=Path,required=True)
    p.add_argument("--pairs",type=Path,required=True)
    p.add_argument("--model",choices=design.MODELS,required=True)
    p.add_argument("--support",choices=design.SUPPORTS,required=True)
    run(**vars(p.parse_args()))
