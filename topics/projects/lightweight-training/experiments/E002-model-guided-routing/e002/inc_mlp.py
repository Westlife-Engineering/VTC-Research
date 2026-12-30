"""M7. Matched cell coordinates, two frozen models, within-cell MLP interventions.

Always attend over the original input. Qwen also supplies the coordinates
for AD, not the hidden states that AD or its language model reads.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from . import inc_gain as parent, inc_mlp_hook as hook, inc_native as native, signals
from .cohort import Sample
from .config import EXP, digest, run_dir
from .images import load
from .inc_ablate import packed_input
from .inc_cascade import X_MANIFEST
from .inc_relay import selected
from .main_table import answer_record, grid
from .records import Store
from .runlog import Ledger, progress, stage, tensor_digest, write_json

TAPS = (16,24,31,32)
FILES = list(dict.fromkeys(parent.FILES+["e002/inc_mlp.py","e002/inc_mlp_hook.py"]))


def provenance(sample, split, model, support):
    assert sample.manifest_sha256 == X_MANIFEST
    return dict(schema="inc-mlp/1", source=str(sample.run), manifest=X_MANIFEST, model=model, support=support,
        coordinate_source="Qwen H16,H24 core12", ref="4x4 pooled, no compare rows", modes=list(hook.MODES),
        taps=list(TAPS), pairs=digest(split), files={k:digest(EXP/k) for k in FILES},
        parents={m:parent.PARENTS[m][1] for m in {"qwen",model}})


def forward(host,ad,mode,x,y,ref):
    with hook.patch(host.vi,mode,ad) as trace:
        if ad:
            views = host.pair(x[0],y[0],taps=TAPS)
            ref, query = views["ref"],views["qry"]
        else:
            query = host.features(*y,taps=TAPS)
    return ref,query,trace


def measure(ref,query):
    values = []
    for layer in (31,32):
        a,b = query[f"h{layer}"],ref[f"h{layer}"]
        assert a.shape==b.shape==(576,4,1280)
        values.append(1.-F.cosine_similarity(a.float(),b.float(),dim=-1))
    array = torch.stack(values).cpu().numpy().astype("<f4",copy=False)
    assert np.isfinite(array).all() and array.min() >= -2e-6 and array.max()<=2.000002
    return array


def summary(features):
    return {k:tensor_digest(features[k]) for k in ("h16","h24","h31","h32","z")}


def cache_clean(path, tensor):
    """Retain only original, unmodified merger rows for the separate B8 audit."""
    assert tensor.dtype==torch.bfloat16 and tensor.shape in ((576,3584),(16,3584))
    data=tensor.detach().contiguous().view(torch.uint8).cpu().numpy().tobytes()
    target=path/(hashlib.sha256(data).hexdigest()+".bf16")
    if target.exists():
        assert target.read_bytes()==data
    else:
        with target.open("xb") as stream:
            assert stream.write(data)==len(data)


def item_run(host,ad,pixels,query,ref,old,cells,q,support,rid,first,fp,ledger,tape,store):
    lm = host.lm
    assert q["kind"]=="binary" and q["prefix"]==lm.prefix
    s = old["selection"]
    ids = host.ids(q["body"]) if ad else lm.ids_for(lm.template(q["body"]),[576,576])
    pos = lm.positions(ids,host.grid(2) if ad else grid(host.device))
    ri_cells = torch.tensor(cells,device=host.device,dtype=torch.long)
    assert len(cells)==12 and cells==sorted(set(cells))
    baseline = None
    previous = {}
    r_px,q_px = tensor_digest(pixels[0]),tensor_digest(query[0])
    r_old = None
    for mode in hook.MODES:
        current,live,trace = forward(host,ad,mode,pixels,query,ref)
        r,h = summary(current),summary(live)
        if mode == "a":
            r_old,baseline = r,h
            if ad:
                assert s["ref_pixels"]==r_px and s["query_pixels"]==q_px and s["comparison"]=="off"
                assert s["row_hashes"][::2]==[r["z"],h["z"]]
        assert r==r_old and all(h[k]==baseline[k] for k in ("h16","h24"))
        if mode!="a":
            assert h["z"]!=baseline["z"] and h["h31"]!=baseline["h31"]
        r16,ri = signals.pool_reference(current["z"],(24,24),4,4)
        if mode == "a":
            cache_clean(Path(tape.name).parent/"baseline",r16)
            if ad and support=="R1":
                cache_clean(Path(tape.name).parent/"baseline",live["z"])
        vals = r16,ri,live["z"].index_select(0,ri_cells),ri_cells
        inp = (*vals,dict(ref_anchors=ri.tolist(),query_cells=cells))
        meta = dict(support=support,support_view_id=rid,comparison="off" if ad else "absent",
            ref_pixels=r_px,query_pixels=q_px,ref_features=r,query_features=h,row_hashes=native.identity(inp))
        packed,sel = packed_input(host,q,ids,pos,inp,meta)
        if not ad and mode=="a":
            parent.endpoint(old,sel)
        key = mode,q["question_id"]
        ident = sel["template_sha256"],sel["pos_sha256"],sel["embeds_sha256"]
        same = previous.get(ident)
        canonical = not ad and mode=="a"
        replay = canonical and first
        reference = old if canonical else same
        if reference is None or replay:
            record = answer_record(lm,packed,q,sel,mode,support)
            assert record["answer"]["decode_ok"]
            if replay:
                assert native.same(record,old) and json.loads(json.dumps(record["answer"]))==old["answer"]
                assert record["margin"]==old["margin"]
            ledger.add(generations=1,replays=int(replay),generated_tokens=record["answer"]["steps"])
        else:
            assert sel["row_hashes"]==reference["selection"]["row_hashes"]
            record = {k:reference[k] for k in (
                "question_id","view_id","pair_id","product","camera","role","kind","small_batch","defect_code",
                "area_bin","truth_letter","truth_semantic","asked_id","body_sha256","input","answer","scores","margin")}
            record.update(support=support,selection=sel,seconds=0.)
            ledger.add(reused=1)
        distance = measure(current,live).tobytes()
        offset = tape.tell()
        assert tape.write(distance)==len(distance)
        record.update(variant=mode,test="inc-mlp",fingerprint=fp,arm=mode,model="ad" if ad else "qwen",
                      alias=same["variant"] if same is not None else None,replay=replay,trace=trace,
                      distance=dict(offset=offset,length=len(distance),sha=hashlib.sha256(distance).hexdigest()))
        previous.setdefault(ident,record)
        store.put(key,record)
        ledger.add(records=1,paired_tower=int(ad),query_tower=int(not ad))


@torch.no_grad()
def run(source,pairs,support,model):
    from .adcopilot import ADHost
    from .qwen import QwenHost
    assert __debug__
    out = run_dir()
    assert source==out.parents[2]/"dataset" and pairs.resolve()==out/"pairs.json"
    sample = Sample(source)
    batch = selected(sample,pairs)
    qids = {z["view_id"]+"::binary" for p in batch for _,z in sample.sides(p)}
    assert len(qids)==2*len(batch)
    coords = parent.parents(sample,support,"qwen",qids)
    ad = model=="ad"
    prior = parent.parents(sample,support,model,qids) if ad else coords
    header = out/"provenance/mlp.json"
    write_json(header,provenance(sample,pairs,model,support))
    fp = digest(header)
    store = Store(out/"answers/mlp.jsonl")
    tape = out/"provenance/distance.bin"
    assert not store.keys and not tape.exists()
    (tape.parent/"baseline").mkdir()
    ledger = Ledger("inc-mlp",run=out,extra=dict(fingerprint=fp))
    with stage(ledger,pairs=len(batch)):
        host = ADHost() if ad else QwenHost()
        assert host.lm.text.config._attn_implementation == "sdpa"
        cache = {}
        with tape.open("xb") as buffer:
            for i,p in enumerate(batch):
                rid = p["support"][support]
                if rid not in cache:
                    px = load(sample.support_image(rid),host.device)
                    ref = None if ad else host.features(*px,taps=TAPS)
                    cache[rid] = px,ref
                    ledger.add(ref_tower=int(not ad))
                px,ref = cache[rid]
                for _,item in sample.sides(p):
                    key = item["view_id"]+"::binary"
                    q = sample.by_question[key]
                    query = load(sample.data/item["image"],host.device)
                    old = prior["ad" if ad else "all28",key][0]
                    cells = coords["all28",key][0]["selection"]["query_cells"]
                    item_run(host,ad,px,query,ref,old,cells,q,support,rid,i==0,fp,ledger,buffer,store)
                progress(f"{model} {support} {i+1}/{len(batch)} {len(store.keys)}",run=out)
        assert len(store.keys)==len(batch)*2*len(hook.MODES)
        ledger.notes(answers=digest(store.path),distance=digest(tape),n=len(store.keys))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source",type=Path,required=True)
    p.add_argument("--pairs",type=Path,required=True)
    p.add_argument("--support",choices=("R1","R2"),required=True)
    p.add_argument("--model",choices=("qwen","ad"),required=True)
    run(**vars(p.parse_args()))
