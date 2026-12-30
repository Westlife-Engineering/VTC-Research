"""D6.5. Separate mass and conditional normal content at the Q reader.

Every path rebuilds a full fixed R1 prefix. Intervene only on the 24 Q
rows, within the 65-row suffix prefill. 000 and 010 replay the native
lower-right SDPA, all seven experimental arms use a common FP32 path.
"""
import argparse
from contextlib import contextmanager
import json
from pathlib import Path

import torch

from . import inc_decompose as de, inc_kv as kv, inc_readers as rd
from .cohort import Sample
from .config import EXP, digest, run_dir
from .images import load
from .main_table import answer_record, grid
from .records import Store
from .runlog import Ledger, progress, stage, tensor_digest, write_json


REPLAY = ("000","010")
EXTRA = ("mean_native_diff","peak_relative_native_diff","native_scale")
FILES = (*rd.FILES, "e002/inc_decompose.py", "e002/inc_mass.py")


@contextmanager
def intervene(lm,pack,cache,arm):
    if arm in REPLAY:
        with rd.readers(lm,pack,cache,arm) as trace:
            yield trace
        return
    assert arm in de.ARMS and not torch.backends.cuda.matmul.allow_tf32
    keep = rd.columns(pack.embeds.device)
    original = kv.suffix_sdpa
    logs, history = [], []

    def route(q,k,v,groups,scale):
        thin = original(q,k.index_select(2,keep),v.index_select(2,keep),groups,scale)
        rows, metrics = de.decompose(arm,q,k,v,groups,scale)
        assert rows.shape==thin[:,2:26].shape and rows.dtype==thin.dtype==torch.bfloat16
        if arm in ("SS","FF"):
            native = (thin if arm=="SS" else original(q,k,v,groups,scale))[:,2:26].float()
            delta = (native-rows.float()).abs()
            top = native.abs().amax()
            detail = torch.stack((delta.mean(),delta.amax()/top.clamp_min(1),top))
        else:
            detail = metrics.new_zeros(len(EXTRA))
        logs.append(torch.cat((metrics,detail)))
        history.append(torch.cat((thin[:,:2],rows),dim=1))
        return torch.cat((thin[:,:2],rows,thin[:,26:]),dim=1)

    with kv.suffix(lm,pack,cache["data"]) as trace:
        kv.suffix_sdpa = route
        try:
            yield trace
        finally:
            kv.suffix_sdpa = original
    notes, states = torch.stack(logs),torch.stack(history)
    assert notes.shape==(28,len(de.METRICS)+len(EXTRA))
    assert torch.isfinite(notes).all() and torch.isfinite(states).all()
    trace.update(full_hash=cache["full_hash"],prefix_sha256=list(cache["prefix"]),
                 thin_columns=tensor_digest(keep),A_sha256=tensor_digest(states[:,:,:2]),
                 Q_sha256=tensor_digest(states[:,:,2:]),layers=notes.tolist())


def metadata(src,split):
    return dict(rd.metadata(src,split),arms=list(de.ARMS),replay=list(REPLAY),tf32=False,
                precision="FP32 at Q -> BF16",metrics=list(de.METRICS)+list(EXTRA),
                files={s:digest(EXP/s) for s in FILES})


@torch.no_grad()
def run(source,pairs):
    from .qwen import QwenHost
    root, src = run_dir(),source.resolve(strict=True)
    assert root.parents[1].name=="work" and src==root.parents[3]/rd.PARENT
    assert pairs.resolve()==root/"pairs.json" and digest(src/"data/MANIFEST.sha256")==rd.MANIFEST
    ids = json.loads(pairs.read_text())
    sample = Sample(src)
    lookup = {p["pair_id"]:p for p in sample.pairs}
    assert ids and len(set(ids))==len(ids) and set(ids)<=set(lookup)
    expected = {(a,"base",q["question_id"]) for i,pid in enumerate(ids)
                for q in sample.by_pair[pid] if q["kind"]=="binary"
                for a in (*de.ARMS,*REPLAY) if not i or a not in REPLAY}
    assert len(expected)==14*len(ids)+4
    path = root/"provenance/mass.json"
    meta = metadata(src,pairs)
    if not path.exists():
        write_json(path,meta)
    assert json.loads(path.read_text())==meta
    fp = digest(path)
    store = Store(root/"answers/mass.jsonl")
    for row in store.all():
        assert row["status"]=="passed" and row["fingerprint"]==fp and tuple(row["key"]) in expected
    ledger = Ledger("inc-mass",run=root,extra=dict(fingerprint=fp))
    with stage(ledger,pairs=len(ids),previous=len(store.keys)):
        torch.backends.cuda.matmul.allow_tf32 = False
        host = QwenHost()
        lm = host.lm
        for i,pid in enumerate(ids):
            pair = lookup[pid]
            refid = pair["support"]["R1"]
            ref = host.features(*load(sample.support_image(refid),host.device))
            ledger.add(ref_vision=1)
            bank = None
            for _,item in sample.sides(pair):
                x,file = rd.native.load_query(host,sample,item,"R1",ref,refid,ledger,None)
                spec = rd.routes.route("late24.full",x,ref["z"],item["resized_sha256"])
                q, = [q for q in sample.questions_of(item["view_id"]) if q["kind"]=="binary"]
                full = lm.ids_for(lm.template(q["body"]),[576,576])
                pack = rd.native.assemble(host,q,full,lm.positions(full,grid(host.device)),spec)
                if bank is None:
                    bank = kv.construct(lm,pack)
                    ledger.add(prefix=1,prefix_tokens=591)
                assert kv.signature(pack)==bank["prefix"]
                sel = dict(spec[-1],row_hashes=rd.native.identity(spec),support="R1",support_view_id=refid,
                           source=str(file),source_hash=digest(file),template_sha256=tensor_digest(full),
                           pos_sha256=tensor_digest(pack.pos),layout=rd.layout(pack,spec[-1]["query_cells"]))
                for a in (*de.ARMS,*REPLAY):
                    k = a,"base",q["question_id"]
                    if k not in expected or store.has(*k):
                        continue
                    with intervene(lm,pack,bank,a) as trace:
                        rec = answer_record(lm,pack,q,sel,"base","R1")
                    assert trace["steps"]==rec["answer"]["steps"] and rec["answer"]["decode_ok"]
                    store.put(k,dict(rec,arm=a,test="inc-mass",fingerprint=fp,mass=trace))
                    ledger.add(generations=1,records=1,suffix_tokens=65,
                               suffix_sdpa=56 if a in (*REPLAY,"FF") else 28,
                               decompose_layers=0 if a in REPLAY else 28,generated_tokens=trace["steps"])
            progress(f"mass {i+1}/{len(ids)} {pid} {len(store.keys)}/{len(expected)}",run=root)
        assert store.keys==expected
        ledger.notes(expected=len(expected),answers_sha=digest(store.path))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for arg in ("source","pairs"):
        parser.add_argument("--"+arg,type=Path,required=True)
    run(**vars(parser.parse_args()))
