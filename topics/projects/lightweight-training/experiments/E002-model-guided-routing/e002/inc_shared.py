"""U1. Use one question to nominate activation changes, then actually ask all five prompts.

No weights, prompts, labels, reference features, orders or selection change.
The donor is only consulted for the matched-control activation change.
"""
import argparse
from collections import defaultdict
import json
from pathlib import Path

import torch

from . import inc_shared_input as source12, inc_shared_tangent as op, inc_subspace as packet
from . import inc_native
from .cohort import Sample
from .config import EXP, digest, run_dir
from .inc_ablate import packed_input
from .inc_cascade import X_MANIFEST
from .inc_relay import selected
from .inc_fuse import require, sha
from .main_table import answer_record,grid
from .records import Store
from .runlog import Ledger, progress, stage, tensor_digest, write_json

FILES=packet.FILES+["e002/"+m+".py" for m in ("inc_shared","inc_shared_tangent","inc_shared_input",
                    "inc_gain","inc_rank","questions","signals","features")]


def job_ids(root):
    """Keep camera cycles local, including identical donor and recipient binary nominations."""
    entries=source12.index(root)
    groups=defaultdict(list)
    for (s,_),z in entries.items():
        if s=="R1" and z["role"]=="visible":
            groups[z["product"]].append(z["pair_id"])
    by=defaultdict(list)
    for _,chunk in sorted(groups.items()):
        by[len(chunk)].append(sorted(chunk))
    require(len(by[4])==8 and len(by[3])==10,"U1 sharding")
    shards=[u+v for u,v in zip(by[4],by[3][:8],strict=True)]+[by[3][8]+by[3][9]]
    return [row[j] for j in range(7) for row in shards if j<len(row)]


def metadata(root,pairs,s,files=None):
    design={k:digest(root/"summary"/k/"audit.json") for k in
            ("shared-input","subspace-design","subspace-proof","short")}
    check=json.loads((root/"summary/subspace-proof/audit.json").read_bytes())
    require(check["packets"]==2880 and check["inputs"][str(root/"summary/subspace-design/audit.json")]==
            design["subspace-design"] and design["short"]==source12.SHORT,"accepted starting values")
    return dict(schema="e002/shared-v1",source=str(root/"dataset"),manifest=X_MANIFEST,
                support=s,arms=list(op.ARMS),angle=op.ANGLE,targets=list(source12.TARGETS),
                design=design,pairs=digest(pairs),files={k:files[k] if files else digest(EXP/k) for k in FILES})


def read_state(root,sample,s,ids,proof):
    mapping=source12.index(root)
    old=source12.parents(root,sample,s,set(ids),proof)
    bank,meta=packet.index(root)
    result={}
    with (root/"summary/subspace-design/rows.bin").open("rb") as stream:
        for (u,v),a in mapping.items():
            if u!=s or a["pair_id"] not in ids:
                continue
            e=bank["qwen",s,v]
            require(a["donor_id"] in ids and a["row_hashes"]==e["row_hashes"] and
                    a["cells"]==e["query_cells"] and a["support_view_id"]==e["ref"],"M7 endpoints")
            r,states=packet.design.read_rows(root,stream,e)
            result[v]=(a,r,states["a"])
            for k,q in source12.questions(sample,v).items():
                if k in source12.KIND:
                    before,loc=old[q["question_id"]]
                    require(a["parents"][k]==loc and before["selection"]["row_hashes"]==a["row_hashes"],
                            "original answer source")
    require(len(result)==2*len(ids),"camera or donor missing")
    return result,old


def encode(host,q):
    lm=host.lm
    require(q["prefix"]==lm.prefix,"prefix")
    ids=lm.ids_for(lm.template(q["body"]),[576,576])
    return ids,lm.positions(ids,grid(host.device))


def pack(host,q,x,ref,z,ids,pos):
    cells=x["cells"]
    anchors=packet.design.POOL
    inp=(ref.to(host.device),torch.tensor(anchors,device=host.device),z.to(host.device),
         torch.tensor(cells,device=host.device),dict(query_cells=cells,ref_anchors=anchors))
    rows=inc_native.identity(inp)
    require(rows[:2]+rows[3:]==x["row_hashes"][:2]+x["row_hashes"][3:],"support or geometry")
    info=dict(row_hashes=rows,support=x["support"],support_view_id=x["support_view_id"])
    return packed_input(host,q,ids,pos,inp,info)


def propose(host,qset,tokens,state,cache,tape,ledger):
    info,ref,x=state
    grads,details={},{}
    for k in "btl":
        q=qset[k]
        packed,sel=pack(host,q,info,ref,x,*tokens[k])
        require(sel["row_hashes"]==info["row_hashes"],"input changed before differentiation")
        key=tuple(sel[t] for t in ("template_sha256","pos_sha256","embeds_sha256"))+(q["truth_letter"],)
        if key not in cache:
            gradient,stats=op.nominate(host.lm,packed,q)
            require(tensor_digest(gradient)==stats["grad_sha256"] and
                    all(p.grad is None for p in host.lm.model.parameters()),"unexpected parameter gradient")
            stats.update(offset=tape.tell(),selection=sel,source_view=info["view_id"])
            tape.write(gradient.contiguous().numpy().astype("<f4",copy=False).tobytes())
            cache[key]=(gradient,stats)
            ledger.add(nominations=1)
        else:
            ledger.add(gradient_reuse=1)
        grads[k],details[k]=cache[key]
    return grads,details


def item(host,sample,states,old,v,first,cache,gradients,attest,answers,ledger,fp):
    lm=host.lm
    row,ref,x=states[v]
    donor=row["donor_view"]
    alt,ref2,y=states[donor]
    require(alt["role"]==row["role"] and alt["pair_id"]==row["donor_id"] and
            torch.equal(ref,ref2) and alt["support_view_id"]==row["support_view_id"],"same support")
    qs=source12.questions(sample,v)
    tokens={k:encode(host,q) for k,q in qs.items()}
    own,w=propose(host,qs,tokens,states[v],cache,gradients,ledger)
    other,u=propose(host,qs,tokens,states[donor],cache,gradients,ledger)
    arms,doses=op.geometry(x,y,own,other,row["order"],alt["order"])
    ids={k:tensor_digest(z) for k,z in arms.items()}
    require(len(set(ids.values()))==len(op.ARMS) and ids["a"]==row["row_hashes"][2],"ineffective direction")
    actual={}
    for label,q in qs.items():
        for arm,z in arms.items():
            key=label,arm,v
            packed,sel=pack(host,q,row,ref,z,*tokens[label])
            require(sel["row_hashes"][2]==ids[arm],"activation changed")
            base=arm=="a" and label in source12.KIND
            replay=base and first
            parent,loc=old[q["question_id"]] if base else (None,None)
            if base:
                require(all(sel[k]==parent["selection"][k] for k in ("template_sha256","pos_sha256",
                        "row_hashes","query_cells","ref_anchors","support_view_id","support")) and
                        w[label]["selection"]==sel,"parent or nomination mismatch")
            if base and not replay:
                rec={k:parent[k] for k in packet.KEEP}
                rec.update(selection=sel,seconds=0.,support=row["support"],variant=arm)
                ledger.add(reused=1)
            else:
                rec=answer_record(lm,packed,q,sel,arm,row["support"])
                require(rec["answer"]["decode_ok"],"decode")
                if replay:
                    got=json.loads(json.dumps(rec))
                    require(all(got[k]==parent[k] for k in packet.KEEP),"identity answer drift")
                ledger.add(replays=int(replay),generations=1,generated_tokens=rec["answer"]["steps"])
            if base:
                actual[label]=max(abs(t-w[label]["scores"][a]) for a,t in rec["scores"].items())
            rec.update(arm=arm,target=label,test="inc-shared",fingerprint=fp,parent=loc,
                       donor_id=row["donor_id"],origin="replay" if replay else "reuse" if base else "new")
            answers.put(key,rec)
            ledger.add(records=1)
    attest.put((v,),dict(view_id=v,donor_view=donor,support=row["support"],own=w,other=u,dose=doses,
                         arms=ids,drift=actual,fingerprint=fp))


@torch.no_grad()
def run(source,pairs,support):
    from .qwen import QwenHost
    out=run_dir()
    root=source.parent
    require(__debug__ and source==out.parents[2]/"dataset" and pairs==out/"pairs.json","private X")
    sample=Sample(source)
    data=selected(sample,pairs)
    require(sample.manifest_sha256==X_MANIFEST and len(data) in (6,7),"shared cohort")
    src=out/"provenance"
    path=src/"shared.json"
    require(not path.exists(),"fresh stage")
    write_json(path,metadata(root,pairs,support))
    fp=digest(path)
    ledger=Ledger("inc-shared",run=out,extra=dict(fingerprint=fp))
    store=Store(out/"answers/shared.jsonl")
    witness=Store(src/"activation.jsonl")
    tape=src/"gradients.bin"
    with stage(ledger,pairs=len(data)),tape.open("xb") as gradients:
        states,old=read_state(root,sample,support,{z["pair_id"] for z in data},{})
        host=QwenHost()
        require(not torch.is_inference_mode_enabled() and not host.lm.model.training,"frozen eval")
        cache={}
        for j,p in enumerate(data):
            for role in source12.ROLES:
                item(host,sample,states,old,p[role]["view_id"],j==0,cache,gradients,witness,store,ledger,fp)
            progress(f"{support} {j+1}/{len(data)} {len(store.keys)}",run=out)
        require(len(store.keys)==210*len(data) and len(witness.keys)==2*len(data),"incomplete outputs")
        gradients.flush()
        ledger.notes(answers=digest(store.path),gradients=digest(tape),witnesses=digest(witness.path),
                     peak_bytes=torch.cuda.max_memory_allocated())


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source",type=Path,required=True)
    p.add_argument("--pairs",type=Path,required=True)
    p.add_argument("--support",choices=("R1","R2"),required=True)
    run(**vars(p.parse_args()))
