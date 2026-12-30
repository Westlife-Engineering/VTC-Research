"""J10. Same-camera two-way support substitution in the existing 16+12 detector.

The selecting image S determines the query cells. R determines the 16 support
rows sent to the decoder. Keep positions, question, and all query values fixed.
Only S!=R is new. The checker verifies the anchor replays against both diagonals.
"""
import argparse
import json
from pathlib import Path

import torch

from .cohort import Sample,view_key
from .config import digest,run_dir
from .features import TAPS
from .images import load
from .inc_context import route
from .inc_native import identity,assemble
from .main_table import grid,answer_record
from .records import Store
from .runlog import tensor_digest,progress,write_json,stage,Ledger

ARM="core12.pool"
SUP=("R1","R2")


def layouts(query,refz,reading):
    """Create both inputs and assert actual values/changes, without using any score."""
    diag,off=reading,("R2" if reading=="R1" else "R1")
    assert torch.equal(query[diag]["z"],query[off]["z"])
    rows={s:route(ARM,query[s],refz,None) for s in (diag,off)}
    assert all(torch.equal(rows[diag][j],rows[off][j]) for j in (0,1))
    cells={s:set(rows[s][3].tolist()) for s in SUP}
    overlap=len(cells[diag]&cells[off])
    assert all(len(v)==12 for v in cells.values())
    assert (overlap==12)==torch.equal(rows[diag][3],rows[off][3])
    return rows,overlap


def features(device,source,cache,manifest,pair,item):
    all_values,signatures={},{}
    view=item["view_id"]
    for s in SUP:
        folder=cache/("features" if s=="R1" else "features-r2")/"qwen"
        path=folder/(view_key(view)+".pt")
        assert path.resolve().is_relative_to(cache) and path.is_file()
        signature=digest(path)
        assert signature==manifest[s][str(path)]
        x=torch.load(path,map_location=device,weights_only=True)
        assert x["view_id"]==view and x["support_view_id"]==pair["support"][s] and x["support"]==s
        assert x["manifest"]==source.manifest_sha256 and x["image"]==item["image_sha256"]
        assert tuple(x["taps"])==TAPS and x["z"].shape==(576,3584) and x["z"].dtype==torch.bfloat16
        all_values[s],signatures[s]=x,signature
    return all_values,signatures


@torch.no_grad()
def run(source,pairs,support):
    from .qwen import QwenHost

    folder,source=run_dir(),source.resolve(strict=True)
    root=folder.parents[2]
    assert source==root/"dataset" and pairs.resolve()==folder/"pairs.json"
    sample=Sample(source)
    ids=json.loads(pairs.read_text())
    members={x["pair_id"]:x for x in sample.pairs}
    assert ids and len(set(ids))==len(ids) and set(ids)<=members.keys()
    cache={}
    docs={}
    for s,name in zip(SUP,("direct","direct2"),strict=True):
        fp=root/"summary"/name/"audit.json"
        doc=json.loads(fp.read_bytes())
        assert doc["manifest"]==sample.manifest_sha256 and doc["support"]==s
        cache[s]=doc["hashes"]
        docs[s]=digest(fp)
    cert=folder/"provenance/switch.json"
    write_json(cert,dict(module=digest(__file__),input=digest(pairs),support=support,cache=docs,
                         manifest=sample.manifest_sha256,source=str(source)))
    fp=digest(cert)
    ledger=Ledger("inc-switch",run=folder,extra=dict(fingerprint=fp))
    store=Store(folder/"answers/switch.jsonl")
    assert not store.keys
    variant="base" if support=="R1" else "r2"
    with stage(ledger,pairs=len(ids)):
        host=QwenHost()
        ref={}
        for j,pid in enumerate(ids):
            pair=members[pid]
            rid=pair["support"][support]
            if rid not in ref:
                ref[rid]=host.features(*load(sample.support_image(rid),host.device),taps=())["z"]
                ledger.add(ref_vision=1)
            z=ref[rid]
            for role,item in sample.sides(pair):
                view=item["view_id"]
                x,sig=features(host.device,sample,root/"cache",cache,pair,item)
                assert x[support]["ref_z"]==tensor_digest(z)
                rows,common=layouts(x,z,support)
                question,=[q for q in sample.questions_of(view) if q["kind"]=="binary"]
                idsq=host.lm.ids_for(host.lm.template(question["body"]),[576,576])
                pos=host.lm.positions(idsq,grid(host.device))
                for s,inp in rows.items():
                    # If all query rows coincide, the off-diagonal answer is the diagonal.
                    if s==support and j or s!=support and common==12:
                        continue
                    packed=assemble(host,question,idsq,pos,inp)
                    sel=dict(inp[-1],row_hashes=identity(inp),template_sha256=tensor_digest(idsq),
                             pos_sha256=tensor_digest(packed.pos))
                    data=answer_record(host.lm,packed,question,sel,variant,support)
                    assert data["answer"]["decode_ok"]
                    data.update(arm=ARM,fingerprint=fp,S=s,R=support,S_view=pair["support"][s],R_view=rid,
                                test="inc-switch",overlap=common,cache=sig)
                    store.put((s,support,view),data)
                    ledger.add(replay=int(s==support),new=int(s!=support))
            if j%20==0:
                progress(f"J10 {support} {j+1}/{len(ids)}")
        ledger.notes(answers_sha=digest(store.path),manifest=sample.manifest_sha256)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source",type=Path,required=True)
    p.add_argument("--pairs",type=Path,required=True)
    p.add_argument("--support",choices=SUP,required=True)
    run(**vars(p.parse_args()))
