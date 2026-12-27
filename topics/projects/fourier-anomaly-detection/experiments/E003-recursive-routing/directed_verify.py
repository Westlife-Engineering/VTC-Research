"""R105. Independent host checks of timing-independent probe ranks, shapes and score lineage."""
from __future__ import annotations

import base64
from collections import Counter
from hashlib import sha256
import math
from pathlib import Path
import re

import numpy as np

from control import digest, get, sha
from runio import product, rows, sha_tensor


MODES = ("pos","neg","abs","mass","uniform","none","rewind_pos","rewind_mass","pre48","pre123","pre124","lattice","pre_lattice")
ARMS = ["m105_"+m for m in MODES]
LEVELS = {"smoke":["smoke"],"regression":["regression"],"complete":["A","calibration"]}
ERRORS = ("max_projection_error","max_alpha_error","max_mass_error","max_signed_error","max_context_error")


def spec():
    spec = {}
    for a,m in zip(ARMS,MODES,strict=True):
        k = {"pre123":123,"pre124":124,"none":0}.get(m,48)
        start = 0 if m.startswith("pre") else 4
        end = 24 if not m.startswith(("pre","rewind_")) else 28
        spec[a] = dict(mode=m,full_depth=start,thin_depth=end,k=k,
                       lm_layer_rows=start*613+end*(37+k),
                       lm_dense_pairs=start*613**2+end*(37+k)**2,
                       projected=37+k,visual_layer_rows=start*576+end*k)
    return spec


def validate(cfg):
    from launch import FROZEN
    level = cfg["level"]
    assert cfg["stage"]=="directed" and cfg["round"]=="R105" and cfg["arms"]==ARMS
    assert cfg["samples"]==LEVELS[level] and cfg["audit"]==(level!="complete")
    assert cfg["model"]=="cc594898137f460bfe9f0759e9844b3ce807cfb5"
    assert cfg["dtype"]=="BF16" and cfg["backend"]=="sdpa" and cfg["tf32"] is False
    assert cfg["readout"]=="all; FP32 log_softmax Yes 9454 - No 2753"
    assert cfg["schedule"]==spec() and cfg["size"]==672 and cfg["k"]==0
    assert cfg["reference_run"]==get(FROZEN/"R01.json")["run_id"]
    assert cfg["cache_run"]==(cfg["reference_run"] if level=="complete" else None)
    assert not any(cfg.get(k) for k in ("write_cache","reuse_index","extension"))
    assert cfg["max_workers"]<=(6 if level=="smoke" else 8)
    assert {"directed_evidence.py","directed_model.py","directed_verify.py","stage_directed.py",
            "frontend.py","test_directed_model.py","test_directed_evidence.py","study.py","worker.py"}<=set(cfg["code"])
    assert {"R00c","R01"}<=set(cfg["requires"])
    tag = cfg["repeat_parent"]
    if level=="smoke":
        assert tag is None
    else:
        parent = get(FROZEN/(tag+".json"))["config"]
        assert tag in cfg["requires"] and parent["stage"]=="directed" and parent["arms"]==ARMS
        assert parent["level"]==("smoke" if level=="regression" else "regression")


def grid(k):
    assert k in (48,123,124)
    # E001 ivt.route.uniform chooses the first exact rectangle or spreads quotas over rows.
    for n in range(1,25):
        if k%n==0 and k//n<=24:
            m = k//n
            return [24*((2*y+1)*12//n) + ((2*x+1)*12//m) for y in range(n) for x in range(m)]
    out = []
    for y in range(24):
        cols = ((y+1)*k+12)//24-(y*k+12)//24
        out.extend(24*y+(2*j+1)*12//cols for j in range(cols))
    return out


def decode(s):
    x = np.frombuffer(base64.b64decode(s,validate=True),dtype="<f4")
    assert x.shape==(576,) and np.isfinite(x).all() and x.max()>x.min()
    return x


def expected(probe):
    g,p = (decode(probe[k]) for k in ("signed","mass"))
    assert p.min()>=0 and 0<float(p.sum())<=28.001
    def top(x):
        return sorted(sorted(range(576),key=lambda i:-float(x[i]))[:48])
    choices = dict(pos=top(g),neg=top(-g),abs=top(np.abs(g)),mass=top(p),
                   uniform=grid(48),none=[],pre48=grid(48),pre123=grid(123),pre124=grid(124))
    lattice = [i for i in range(576) if (i%24-5*(i//24))%12==2]
    assert len(lattice)==48 and lattice==[575-i for i in reversed(lattice)]
    assert all(n==2 for n in np.bincount(np.array(lattice)//24,minlength=24))
    assert all(n==2 for n in np.bincount(np.array(lattice)%24,minlength=24))
    choices.update(rewind_pos=choices["pos"],rewind_mass=choices["mass"],
                   lattice=lattice,pre_lattice=lattice)
    return choices


def location(pos,qpos,ids):
    live = np.full(613,True)
    live[qpos] = False
    if ids:
        live[qpos[ids]] = True
    assert live.sum()==37+len(ids) and live[-1]
    return sha256(pos[:,:,live].tobytes(order="C")).hexdigest()


def original(sid,rec):
    from frontend import cache_path
    from safetensors import safe_open
    path = cache_path(sid)
    assert sha(path)==rec["file"]
    with safe_open(path,framework="pt",device="cpu") as sf:
        pos,qpos,ids = [sf.get_tensor(k) for k in ("pos","qpos","inputs")]
    assert sha_tensor(pos)==rec["signature"]["position_hash_full"]
    assert sha_tensor(ids)==rec["signature"]["ids_hash"]
    assert np.array_equal(np.flatnonzero(ids.numpy()[0]==151655),qpos.numpy())
    return pos.numpy(),qpos.numpy()


def check_score(a,s,arm,mode,ids,sig,pos_hash,pre_hash):
    assert (a["id"],a["role"],a["sha256"])==(s["id"],s["role"],s["sha256"])
    assert a["arm"]==arm==a["readout_arm"] and a["branch"]==mode
    assert a["selected"]==[] and a["hit"] is a["defect"] is a["coverage"] is None
    assert a["k"]==len(ids) and a["retained"]==ids and a["position_hash"]==pos_hash
    assert a["how"]==("input" if mode.startswith(("pre","rewind_")) else "layer4")
    assert all(a[k]==v for k,v in sig.items())
    assert a["text_rows"]==37 and a["n"]==576 and a["grid"]==[24,24]
    assert a["probe_hash"]==(None if mode.startswith("pre") else pre_hash)
    assert re.fullmatch("[a-f0-9]{64}",a["active_sha"])
    assert a["score"]==a["yes"]-a["no"] and math.isfinite(a["score"]) and max(a["yes"],a["no"])<=0
    if s["label"]:
        cells,weights = s["target"]
        take = [j for j,i in enumerate(cells) if i in ids]
        want = dict(contact=len(take),defect=len(cells),area=sum(weights[j] for j in take)/sum(weights))
    else:
        want = dict(contact=None,defect=None,area=None)
    assert a["geometry"]==want


def proof(record, audit):
    assert re.fullmatch("[a-f0-9]{64}",record["pre_hash"])
    assert re.fullmatch("[a-f0-9]{64}",record["ref_hash"])
    assert set(record["probe"])=={"signed","mass"}
    st=record["stats"]
    assert (st["layer"],st["heads"],st["kv_heads"],st["tokens"],st["visual"])==(4,28,4,613,576)
    assert st["captured"] and st["audited"]==audit
    if audit:
        assert st["masked_rows"]==576 and len(record["full"])==3
        assert all(math.isfinite(st[k]) and st[k]>=0 for k in ERRORS)
        assert st["max_mass_error"]<=1e-3 and st["max_alpha_error"]<=2e-4
    else:
        assert record["full"] is None and not set(ERRORS).intersection(st)
    return expected(record["probe"])


def repeat_signature(p):
    # The two complete FP32 arrays have canonical base64 encodings. Exclude
    # audit-only stats and Full replay, which are absent from the last stage.
    assert set(p["probe"])=={"signed","mass"}
    return (p["pre_hash"],p["ref_hash"],p["cache_sha"],p["probe"]["signed"],p["probe"]["mass"])


def prior_shard(root,path,logs,readlines):
    # study.info verifies audit_files.json and predictions. Bind the sibling
    # evidence to the very same signed shard receipt before decoding any of it.
    path = Path(path)
    done = path.with_name("done.json")
    evidence = path.with_name("evidence.jsonl")
    assert path.name=="predictions.jsonl" and sha(done)==logs[str(done.relative_to(root))]
    receipt = get(done)
    assert receipt["run_id"]==root.name and receipt["audit"] is True
    assert set(receipt["files"])=={str(path),str(evidence)}
    meta = receipt["files"][str(evidence)]
    assert sha(evidence)==meta["sha256"] and evidence.stat().st_size==meta["bytes"]
    signatures = {}
    for p in readlines(evidence):
        assert p["id"] not in signatures and p["ref_hash"]==receipt["refs"]
        signatures[p["id"]] = repeat_signature(p)
    assert len(signatures)==receipt["images"] and digest(list(signatures))==receipt["id_hash"]
    return signatures


def check(root,f):
    from study import info, select_paths
    from verify_run import readlines
    from worker import get_cache
    cfg = f["config"]
    validate(cfg)
    audit = cfg["audit"]
    files = sorted(root.glob("attempt-001/shard-*/predictions.jsonl"))
    assert len(files)==len(get(root/"state.json")["workers"])
    cache = get_cache(cfg["reference_run"])
    inputs = rows(cfg["samples"])
    parent,full,prior = {},{},{}
    if cfg["repeat_parent"]:
        previous,_,_,paths = info(cfg["repeat_parent"])
        logs = get(previous/"audit_files.json")
        for path in paths:
            signatures = prior_shard(previous,path,logs,readlines)
            assert prior.keys().isdisjoint(signatures)
            prior.update(signatures)
            for a in readlines(path):
                key = a["id"],a["arm"]
                assert key not in parent
                parent[key]=a
        assert set(parent)=={(sid,arm) for sid in prior for arm in ARMS}
    repeated_probes = len(prior)
    if audit:
        for path in select_paths(["R00c"]):
            for a in readlines(path):
                if a["arm"]=="Full":
                    assert a["id"] not in full
                    full[a["id"]]=[a[k] for k in ("score","yes","no")]
        assert len(full)==72
    checked = matched = total = 0
    seen,refs = set(),set()
    worst = Counter()
    differs = Counter()
    for j,file in enumerate(files):
        subset = sorted(inputs[j::len(files)],key=product)
        rec = get(file.parent/"done.json")
        assert rec["images"]==rec["prefix_runs"]==len(subset)
        assert rec["rows"]==rec["primary_forwards"]==len(subset)*len(ARMS)
        assert rec["arms"]==ARMS and rec["audit"]==audit
        assert rec["id_hash"]==digest([s["id"] for s in subset])
        proofs = file.parent/"evidence.jsonl"
        assert set(rec["files"])=={str(proofs),str(file)}
        refs.add(rec["refs"])
        inputs_raw,output = readlines(proofs),readlines(file)
        pos,qpos = original(subset[0]["id"],cache[subset[0]["id"]])
        identity = cache[subset[0]["id"]]["signature"]
        for s in subset:
            sid = s["id"]
            assert sid not in seen
            seen.add(sid)
            p = next(inputs_raw)
            assert p["id"]==sid and p["ref_hash"]==rec["refs"] and cache[sid]["image"]==s["sha256"]
            assert p["cache_sha"]==cache[sid]["file"]
            sig = cache[sid]["signature"]
            assert all(sig[k]==identity[k] for k in ("position_hash_full","ids_hash","mask_hash"))
            choices = proof(p,audit)
            if sid in prior:
                assert prior.pop(sid)==repeat_signature(p),("probe drift",sid)
            if audit:
                assert p["full"]==full[sid]
                checked+=1
                for k in ERRORS:
                    worst[k]=max(worst[k],p["stats"][k])
            batch,answers = {},{}
            for arm,mode in zip(ARMS,MODES,strict=True):
                ids=choices[mode]
                a = next(output)
                check_score(a,s,arm,mode,ids,sig,location(pos,qpos,ids),p["pre_hash"])
                key = (a["position_hash"],a["active_sha"],a["how"])
                assert answers.setdefault(key,(a["yes"],a["no"]))==(a["yes"],a["no"])
                if (sid,arm) in parent:
                    assert parent.pop((sid,arm))==a
                    matched+=1
                batch[mode]=a
                total+=1
            for x,y in (("pos","rewind_pos"),("mass","rewind_mass"),("uniform","pre48"),("lattice","pre_lattice")):
                assert batch[x]["position_hash"]==batch[y]["position_hash"]
                assert batch[x]["active_sha"]!=batch[y]["active_sha"]
            for m in ("neg","abs","mass","uniform","lattice"):
                differs[m] += int(choices[m]!=choices["pos"])
        assert next(output,None) is None and next(inputs_raw,None) is None
    assert len(seen)==len(inputs) and not parent and not prior and len(refs)==1
    assert matched=={"smoke":0,"regression":6,"complete":72}[cfg["level"]]*len(ARMS)
    assert matched==repeated_probes*len(ARMS)
    assert differs["neg"]==len(seen)
    return dict(images=len(seen),predictions=total,primary_forwards=total,repeated=matched,
                repeated_probes=repeated_probes,changed_vs_pos=dict(differs),refs=refs.pop(),full_replay=checked,
                literal_deletions=576*checked,errors=dict(worst),schedule=spec())
