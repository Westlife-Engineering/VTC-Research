"""V6. Source-window influence in native, unmodified Qwen, with diagnostic controls.

Only native() supplies per-window scores. It has no access to the other query,
the support label, the product identity or the region assignment. The joint
intervention below is diagnostic only. No language model forward is run.
"""
import argparse
from collections import Counter
from pathlib import Path

import torch

from . import inc_influence_op as op, inc_influence_vision as vi, inc_subspace as b8
from . import inc_camera_inputs as views, inc_isolate_input as geometry, signals
from .cohort import Sample
from .config import EXP,digest,run_dir
from .images import load
from .inc_cascade import X_MANIFEST
from .inc_fuse import require
from .inc_isolate_vision import GLOBAL, _regions
from .inc_relay import selected
from .records import Store
from .runlog import Ledger,progress,stage,write_json

FAMILIES = ("k","v","kv","k_ind","v_ind","kv_ind","v_roll","kv_roll","mass_old","mass_new","k_l2","v_l2")
BASIC = ("h7","h16","g16","g24")
SUP = {"R1":("a","b"),"R2":("c","d")}
DONORS = ("match","wrong")
FILES = sorted(set(b8.FILES+["e002/"+k+".py" for k in (
    "inc_influence","inc_influence_op","inc_influence_vision","inc_camera_inputs","inc_source_swap",
    "inc_sender_vision","inc_isolate_vision","inc_regrid_vision","inc_isolate_input","inc_cross",
    "images","signals","vision")]))


def header(source,pairs,s,files=None):
    return dict(schema="V6-v1",manifest=X_MANIFEST,support=s,source=str(source),
                pairs=digest(pairs),donors=list(DONORS),controls=list(BASIC),signals=list(FAMILIES),
                taps=list(GLOBAL),inputs="native post-RoPE, BF16 q,k,v. Full FP32 diagnostics.",
                archive="raster H16 BF16. All primary supports. R1 queries. Names are sha256.",
                files={k:digest(EXP/k) if files is None else files[k] for k in FILES})


def order(sample):
    """Balance shards while keeping references of the same camera close together."""
    return [p["pair_id"] for p in sorted(sample.pairs,key=lambda x:(x["product"],x["camera"],x["pair_id"]))]


def parents(entries):
    refs = {}
    for (m,s,v),z in entries.items():
        if m=="qwen":
            fp = z["ref_pixels"],z["ref_z_sha"]
            require(refs.setdefault(z["ref"],fp)==fp,"inconsistent reference")
    require(len(refs)==180,"support inventory")
    return refs


def controls(query,ref):
    scores = {}
    for t in (7,16,24):
        q,r = query[f"h{t}"],ref[f"h{t}"]
        dev,_,_,sub = signals.local_deviation(q,r,(24,24))
        if t in (7,16):
            scores[f"h{t}"] = dev
        if t in (16,24):
            _,sim = signals.top5_neighbors(q,r,sub.argmax(-1))
            scores[f"g{t}"] = 1.-sim[:,0]
    return {k:z.tolist() for k,z in scores.items()}


def native(query,qkv,ref,ref_qkv):
    """A full 36-candidate vector for each head-integrated measurement."""
    basic = controls(query,ref)
    return dict(basic=basic,windows={str(t):op.window_influence(qkv[t],ref_qkv[t]) for t in GLOBAL})


def joint_windows(trial):
    if not trial["eligible"]:
        return {}
    areas,u = _regions(trial["truth"],trial["placebo"])
    require(trial["readable"]==u,"U changed")
    recv = sorted(set(range(36))-set(areas["t"]+areas["p"]))
    return {g:(areas[g],recv) for g in ("t","p")}


def diagnostic(qkv,ref,trial):
    return {g:{str(t):op.joint_influence(qkv[t],ref[t],src,recv) for t in GLOBAL}
            for g,(src,recv) in joint_windows(trial).items()}


def brute(query,ref,src,recv,heads=16,window=64):
    """Direct full attention on all requested receiver rows, independent of op."""
    n,d = query["q"].shape
    rows = torch.arange(n,device=query["q"].device).view(-1,window)
    source,receiver = rows[src].flatten(),rows[recv].flatten()
    def tensor(k,swap=False):
        z = query[k]
        if swap:
            z = z.clone()
            z[source] = ref[k][source]
        return z.view(n,heads,-1).transpose(0,1).float()
    q = tensor("q")[:,receiver]
    old_k,new_k = tensor("k"),tensor("k",True)
    old_v,new_v = tensor("v"),tensor("v",True)
    def weights(k):
        return ((q@k.transpose(1,2))*((d//heads)**-.5)).softmax(-1)
    a,b = weights(old_k),weights(new_k)
    base = a@old_v
    def change(x):
        return float((x-base).transpose(0,1).flatten(1).norm(dim=1).mean())
    return dict(k=change(b@old_v),v=change(a@new_v),kv=change(b@new_v),
                mass_old=float(a[:,:,source].sum(-1).mean()),mass_new=float(b[:,:,source].sum(-1).mean()))


def spot(t):
    src = (t//8*7)%36
    return [src],[i for i in range(36) if i!=src]


def probes(qkv,ref,trial,match):
    areas = joint_windows(trial) if match else {}
    result = {}
    for t in GLOBAL:
        regions = dict(single=spot(t),**areas)
        probe = {g:brute(qkv[t],ref[t],*rows) for g,rows in regions.items()}
        if match:
            control,_ = op.window_influence(qkv[t],qkv[t])
            probe["identity"] = {k:max(control[k]) for k in ("k","v","kv","k_ind","v_ind","kv_ind")}
        result[str(t)] = probe
    return result


def keep_h16(folder,features,trace):
    """V8: retain an exact native tap while it is resident. Reuse across supporters only after verification."""
    x = features["h16"]
    require(x.dtype==torch.bfloat16 and x.shape==(576,4,1280),"H16 format")
    data = x.detach().contiguous().view(torch.uint8).cpu().numpy().tobytes()
    key = trace["taps"]["h16"]
    import hashlib
    require(len(data)==576*4*1280*2 and hashlib.sha256(data).hexdigest()==key,"H16 bytes")
    path = folder/(key+".bf16")
    if path.exists():
        require(path.read_bytes()==data,"H16 content collision")
    else:
        with path.open("xb") as f:
            require(f.write(data)==len(data),"short H16 write")


@torch.inference_mode()
def run(source,pairs,support):
    from .qwen import QwenHost
    out = run_dir()
    root = out.parents[2]
    require(__debug__ and source==root/"dataset" and out.parent==root/"work/influence01"
            and pairs.resolve()==out/"pairs.json","private V6 shard")
    sample = Sample(source)
    require(sample.manifest_sha256==X_MANIFEST and len(sample.pairs)==360,"X only")
    batch = selected(sample,pairs)
    donors = views.allocation(sample)
    entries,_ = b8.index(root)
    ref_fp = parents(entries)
    geom = geometry.index(root)
    cfg = out/"provenance/influence.json"
    cert = Store(out/"provenance/items.jsonl")
    require(not (cfg.exists() or cert.path.exists()),"new shard")
    write_json(cfg,header(source,pairs,support))
    fp = digest(cfg)
    ledger = Ledger("inc-influence",run=out,extra=dict(fingerprint=fp))
    with stage(ledger,pairs=len(batch)):
        host = QwenHost()
        # Retain the frozen host so the shared dispatcher's live occupancy
        # check also covers the visual-only stage. No text block is invoked.
        loaded = torch.cuda.memory_allocated()
        init_peak = torch.cuda.max_memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        require(not torch.backends.cuda.matmul.allow_tf32,"FP32 diagnostics")
        keys = SUP[support]
        left = Counter(donors[p["pair_id"]][k] for p in batch for k in keys)
        cache = {}
        archive = out/"provenance/h16"
        archive.mkdir()
        written = set()
        for j,p in enumerate(batch):
            i = p["pair_id"]
            refs = [donors[i][k] for k in keys]
            for rid in refs:
                if rid not in cache:
                    path = sample.support_image(rid)
                    require(digest(path)==sample.support_rows[rid]["image_sha256"],"support image")
                    cache[rid] = vi.stock(host,load(path,host.device))
                    trace = cache[rid][2]
                    require((trace["pixels"],trace["z"])==ref_fp[rid],"support replay")
                    ledger.add(references=1)
            if refs[0] not in written:
                keep_h16(archive,cache[refs[0]][0],cache[refs[0]][2])
                written.add(refs[0])
            for role,item in sample.sides(p):
                v = item["view_id"]
                path = sample.data/item["image"]
                require(digest(path)==item["image_sha256"],"query image")
                feat,qkv,trace = vi.stock(host,load(path,host.device))
                old = entries["qwen",support,v]
                require(refs[0]==old["ref"] and trace["pixels"]==old["query_pixels"] and
                        trace["z"]==old["query_sha"],"stock query")
                if support=="R1":
                    keep_h16(archive,feat,trace)
                parts = {}
                first = j==0 and role=="visible"
                trial = geom[i,support]
                for name,rid in zip(DONORS,refs,strict=True):
                    ref,rkv,rtrace = cache[rid]
                    native_scores = native(feat,qkv,ref,rkv)
                    match = name=="match"
                    joint = diagnostic(qkv,rkv,trial) if match else {}
                    checks = probes(qkv,rkv,trial,match) if first else {}
                    parts[name] = dict(ref=rid,trace=rtrace,joint=joint,probes=checks,**native_scores)
                    ledger.add(windows=len(GLOBAL)*36,joint=len(GLOBAL)*len(joint),
                               brute=int(first)*len(GLOBAL)*(1+len(joint)),identity=int(first and match)*len(GLOBAL))
                cert.put((v,),dict(pair_id=i,role=role,image=item["image_sha256"],fingerprint=fp,support=support,
                                   trace=trace,parts=parts))
                ledger.add(queries=1)
                del feat,qkv,ref,rkv
            for rid in refs:
                left[rid]-=1
                if not left[rid]:
                    del cache[rid]
            progress(f"influence {support} {j+1}/{len(batch)} {len(cert.keys)}")
        require(not cache and len(cert.keys)==2*len(batch),"coverage")
        ledger.notes(certificates=digest(cert.path),n=len(cert.keys),loaded_bytes=loaded,
                     init_peak_bytes=init_peak,peak_bytes=torch.cuda.max_memory_allocated())


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source",type=Path,required=True)
    p.add_argument("--pairs",type=Path,required=True)
    p.add_argument("--support",choices=tuple(SUP),required=True)
    run(**vars(p.parse_args()))
