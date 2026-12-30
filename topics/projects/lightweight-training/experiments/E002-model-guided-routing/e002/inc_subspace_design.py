"""B8 CPU preflight. Freeze five BF16 packets per accepted M7 identity.

Only keys, row locations and digests enter inputs.jsonl. The masks, strata and
paired V-N energy diagnostics stay separate from the intervention packets.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import hashlib
from io import BytesIO
import json
import math
from pathlib import Path
import shlex
import sys

import numpy as np
import torch

from . import inc_subspace_op as op, signals
from .cohort import view_key
from .config import digest
from .inc_account import table
from .inc_cascade import X_MANIFEST
from .inc_fuse import cohort, read, require, sha
from .inc_stats import bootstrap, weighted
from .runlog import tensor_digest, write_json

ARMS = ("a", "r", "p", "s", "f")
MODELS = ("qwen", "ad")
SUPPORTS = ("R1", "R2")
ROLES = ("normal", "visible")
POOL = [24*y+x for y in range(0,24,6) for x in range(0,24,6)]
WIDTH = 3584
LENGTH = len(ARMS)*12*WIDTH*2
DRAWS, SEED = 4000, 42
CONTRASTS = ("r_touch-f_touch", "r_touch-r_ring")


def bf16(raw, n, expected):
    require(len(raw)==n*WIDTH*2 and sha(raw)==expected, "BF16 hash or length")
    z = torch.frombuffer(bytearray(raw), dtype=torch.bfloat16).reshape(n,WIDTH)
    require(torch.isfinite(z).all(), "nonfinite BF16 cache")
    return z


def baseline(shard, checksum):
    require(Path(shard).name==shard and shard not in ("", ".", "..")
            and len(checksum)==64 and set(checksum)<=set("0123456789abcdef"), "baseline locator")
    return Path("work/mlp01")/shard/"provenance/baseline"/(checksum+".bf16")


def verify_packet(entry, rows):
    hashes = entry["row_hashes"]
    cells = entry["query_cells"]
    require(entry["ref_anchors"]==POOL and len(cells)==12 and sorted(set(cells))==cells
            and all(type(i) is int and 0<=i<576 for i in cells), "coordinates")
    require(len(hashes)==4 and hashes[1]==tensor_digest(torch.tensor(POOL))
            and hashes[3]==tensor_digest(torch.tensor(cells)) and hashes[2]==entry["arms"]["a"]
            and entry["arms"]=={a:tensor_digest(rows[a]) for a in ARMS}, "row identities")


def read_rows(root, stream, entry):
    """Open stream in rb mode once per worker. Returns ref16, {arm: query12} on CPU."""
    rel = baseline(entry["shard"],entry["row_hashes"][0])
    require(str(rel)==entry["ref_file"] and entry["length"]==LENGTH and
            entry["offset"]>=0 and entry["offset"]%LENGTH==0, "packet locator")
    ref = bf16((Path(root)/rel).read_bytes(),16,entry["row_hashes"][0])
    stream.seek(entry["offset"])
    block = bf16(stream.read(LENGTH),len(ARMS)*12,entry["sha"])
    rows = dict(zip(ARMS,block.split(12),strict=True))
    verify_packet(entry,rows)
    return ref,rows


def endpoint(z, case, pair):
    """Bind the original four hashes to the accepted M7 line and the X manifest."""
    m,s,view = (case[k] for k in ("model","support","view_id"))
    sel = z["selection"]
    rid = pair["support"][s]
    key = view+"::binary"
    require(m in MODELS and s in SUPPORTS and case["role"] in ROLES and case["ref"]==rid
            and pair[case["role"]]["view_id"]==view and z["key"]==["a",key]
            and z["question_id"]==z["asked_id"]==key and z["status"]=="passed"
            and z["test"]=="inc-mlp" and z["arm"]==z["variant"]=="a"
            and all(case[k]==z[k] for k in ("model","support","view_id","role","pair_id"))
            and all(case[k]==pair[k] for k in ("product","camera","batch","code","bin"))
            and sel["support"]==s and sel["support_view_id"]==rid
            and sel["comparison"]==("off" if m=="ad" else "absent"), "M7 identity")
    return dict(model=m,support=s,view_id=view,ref=rid,shard=case["shard"],line=int(case["line"]),
                row_sha=case["row_sha"],query_cells=sel["query_cells"],ref_anchors=sel["ref_anchors"],
                row_hashes=sel["row_hashes"],query_sha=sel["query_features"]["z"],
                ref_z_sha=sel["ref_features"]["z"],query_pixels=sel["query_pixels"],
                ref_pixels=sel["ref_pixels"],ref_file=str(baseline(case["shard"],sel["row_hashes"][0])))


def parents(root, pairs, proof):
    folder = root/"summary/mlp"
    meta = json.loads(read(folder/"audit.json",proof))
    require(meta["manifest"]==X_MANIFEST and meta["stage"]=="mlp01", "M7 acceptance")
    path = folder/"cases.csv"
    proof[str(path)] = digest(path)
    require(proof[str(path)]==meta["sha"][path.name], "M7 cases")
    shards = defaultdict(dict)
    with path.open(newline="") as f:
        for row in csv.DictReader(f):
            if row["mode"]!="a":
                continue
            lines = shards[row["shard"]]
            i = int(row["line"])
            require(i>0 and i not in lines, "duplicate M7 line")
            lines[i] = row
    records, refs, hashes, coordinates, queries = {}, {}, {}, {}, {}
    for shard,lines in sorted(shards.items()):
        path = root/"work/mlp01"/shard/"answers/mlp.jsonl"
        require(path.resolve()==path and path.parents[2]==root/"work/mlp01", "M7 shard")
        h = hashlib.sha256()
        expected = set()
        with path.open("rb") as f:
            for i,raw in enumerate(f,1):
                h.update(raw)
                if i not in lines:
                    continue
                case = lines.pop(i)
                require(sha(raw.rstrip(b"\r\n"))==case["row_sha"], "M7 row hash")
                p = pairs[case["pair_id"]]
                e = endpoint(json.loads(raw),case,p)
                m,s,v = e["model"],e["support"],e["view_id"]
                require((m,s,v) not in records, "duplicate identity")
                records[m,s,v] = e
                sig = e["query_sha"],e["query_pixels"]
                require(queries.setdefault((m,v),sig)==sig, "R1 and R2 query drift")
                require(coordinates.setdefault((s,v),e["query_cells"])==e["query_cells"], "model coordinates")
                k = m,s,p["product"],p["camera"]
                sig = e["ref"],e["ref_z_sha"],e["ref_pixels"],e["row_hashes"][0]
                require(hashes.setdefault(k,sig)==sig, "support drift across duplicate cases")
                file = root/e["ref_file"]
                if file not in expected:
                    # Check every physical copy, including the same support on different shards.
                    ref = bf16(read(file,proof),16,sig[-1])
                    refs.setdefault(k,ref)
                    expected.add(file)
                require(k in refs, "missing reference")
                if m=="ad" and s=="R1":
                    expected.add(root/baseline(shard,e["query_sha"]))
        proof[str(path)] = h.hexdigest()
        require(not lines and proof[str(path)]==meta["inputs"][str(path)], "M7 answers")
        require(expected==set((path.parents[1]/"provenance/baseline").iterdir()), "M7 cache inventory")
    require(len(records)==len(pairs)*8 and len(refs)==18*5*4, "M7 coverage")
    return records,refs,hashes


def query(root, entry, item, proof):
    require(entry["support"]=="R1", "raw query source")
    if entry["model"]=="ad":
        raw = read(root/baseline(entry["shard"],entry["query_sha"]),proof)
        return bf16(raw,576,entry["query_sha"])
    path = root/"cache/features/qwen"/(view_key(entry["view_id"])+".pt")
    x = torch.load(BytesIO(read(path,proof)),weights_only=True,map_location="cpu")
    z = x["z"]
    require(x["manifest"]==X_MANIFEST and x["view_id"]==entry["view_id"] and x["support"]=="R1"
            and x["support_view_id"]==entry["ref"] and x["ref_z"]==entry["ref_z_sha"]
            and x["pixels_sha256"]==entry["query_pixels"] and x["image"]==item["image_sha256"]
            and z.dtype==torch.bfloat16 and z.shape==(576,WIDTH) and torch.isfinite(z).all()
            and tensor_digest(z)==entry["query_sha"], "Qwen R1 cache")
    return z


def packet(stream, entry, z, ref, own, foreign, donor):
    x = z[entry["query_cells"]]
    outputs,diagnostics = op.project(x,ref,own,foreign)
    alone,_ = op.project(x,ref)
    require(tensor_digest(outputs["r"])==tensor_digest(alone["r"]), "r depends on controls")
    block = torch.stack([outputs[a] for a in ARMS]).view(torch.uint8).numpy().tobytes()
    require(len(block)==LENGTH and tensor_digest(ref)==entry["row_hashes"][0], "packet support")
    e = dict(entry,offset=stream.tell(),length=LENGTH,sha=sha(block),
             arms={a:tensor_digest(outputs[a]) for a in ARMS},self_sha=tensor_digest(own),
             foreign_ref=donor,foreign_sha=tensor_digest(foreign))
    verify_packet(e,outputs)
    require(stream.write(block)==LENGTH, "short packet write")
    return e,diagnostics


def regions(touch):
    """Unique untreated Moore neighbors with no circular wrap or border duplication."""
    grid = np.asarray(touch,dtype=bool).reshape(24,24)
    padded = np.pad(grid,1)
    adjacent = np.logical_or.reduce([padded[i:i+24,j:j+24] for i in range(3) for j in range(3)])
    return dict(touch=grid.ravel(),ring=(adjacent&~grid).ravel(),all=np.ones(576,dtype=bool))


def energy(delta, masks, ref, foreign):
    """Average dimensionless energy ratios across cells, then across pairs downstream."""
    require(delta.dtype==torch.float64 and delta.shape[0]==576, "difference tensor")
    den = delta.square().sum(1)
    ok = (den>0).numpy()
    out = {}
    for region,mask in masks.items():
        out["cells_"+region] = int(mask.sum())
        out["used_"+region] = int((ok&mask).sum())
    for name,rows in (("r",ref),("f",foreign)):
        q = op.basis(rows)[1]
        ratio = (delta@q).square().sum(1)/torch.where(den>0,den,1.)
        require(torch.isfinite(ratio).all() and ratio.max()<=1+1.e-10, "energy bound")
        vals = ratio.clamp(0,1).numpy()
        for region,mask in masks.items():
            take = mask&ok
            out[name+"_"+region] = float(vals[take].mean()) if take.any() else None
    return out


def summarize_energy(cases, products, w):
    groups = np.asarray([products.index(z["product"]) for z in cases])
    metrics = {k:np.asarray([z[k] for z in cases],dtype=float)
               for k in ("r_touch","r_ring","r_all","f_touch","f_ring","f_all")}
    for key in (*CONTRASTS,"f_touch-f_ring","r_ring-f_ring","r_all-f_all"):
        a,b = key.split("-")
        metrics[key] = metrics[a]-metrics[b]
    metrics["interaction"] = metrics["r_touch-r_ring"]-metrics["f_touch-f_ring"]
    qs = np.array([z["code"]=="QS" for z in cases])
    tiny = np.array([z["bin"]=="tiny" for z in cases])
    for subset,take in (("all",np.ones(len(cases),bool)),("QS",qs),("non_QS",~qs),
                        ("tiny",tiny),("non_tiny",~tiny)):
        for name,values in metrics.items():
            valid = take&np.isfinite(values)
            estimate = weighted(values[take],groups[take],w)
            samples = estimate[1:][np.isfinite(estimate[1:])]
            lo,hi = np.quantile(samples,[.025,.975]).tolist() if len(samples) else (None,None)
            yield dict(subset=subset,metric=name,total=int(take.sum()),n=int(valid.sum()),
                       products=len(set(groups[valid])),draws=len(samples),
                       value=float(estimate[0]) if valid.any() else None,lo=lo,hi=hi)


def dose(rows):
    """Tolerance and nondegeneracy are separate tests. Joint flags intersect by cell."""
    theta = np.array([z["theta"] for z in rows])
    changed,matched = [],[]
    for a in ARMS[1:]:
        def column(key):
            return np.array([z[key][a] for z in rows])
        angle = column("angle")
        error = np.abs(angle-theta)
        norm = column("norm_error")
        valid = column("valid")
        moved = column("changed")
        changed.append(valid&moved&(angle>0)&(angle<math.pi))
        matched.append(valid&(error<=.005)&(norm<=.005))
        yield dict(arm=a,n=len(rows),nondegenerate=int(changed[-1].sum()),matched=int(matched[-1].sum()),
                   valid=int(valid.sum()),changed=int(moved.sum()),theta_mean=theta.mean(),angle_mean=angle.mean(),
                   angle_error_mean=error.mean(),angle_error_max=error.max(),
                   norm_error_mean=norm.mean(),norm_error_max=norm.max())
    yield dict(arm="joint",n=len(rows),nondegenerate=int(np.logical_and.reduce(changed).sum()),
               matched=int(np.logical_and.reduce(matched).sum()))


def decision(main, doses, n):
    require({z["metric"] for z in main}==set(CONTRASTS) and len(main)==2 and
            all(z["n"]==n and z["draws"]==DRAWS for z in main), "incomplete primary energy")
    joint, = [z for z in doses if z["arm"]=="joint"]
    require(joint["n"]==n*2*12, "incomplete dose")
    return dict(risk=all(z["value"]>=.10 and z["lo"]>0 for z in main),
                changed=100*joint["nondegenerate"]>=95*joint["n"],
                matched=100*joint["matched"]>=99*joint["n"])


def gate(checks):
    require(set(checks)==set(SUPPORTS), "both supports required")
    return (all(z["changed"] and z["matched"] for z in checks.values())
            and not all(z["risk"] for z in checks.values()))


def diagnostics(items):
    for key in ("r","s","f"):
        bases = [t["basis"][key] for t in items]
        yield dict(key=key,metric="rank",n=len(items),value=min(t["rank"] for t in bases))
        for name in ("condition","orth_error","span_error"):
            yield dict(key=key,metric=name+"_max",n=len(items),value=max(t[name] for t in bases))
    rows = [z for t in items for z in t["rows"]]
    for name in ("overlap","share","cos","actual_cos"):
        values = items if name=="overlap" else rows
        for key in values[0][name]:
            defined = [t[name][key] for t in values if t[name][key] is not None]
            yield dict(key=key,metric=name,n=len(defined),value=np.mean(defined) if defined else None)


def jsonline(stream, obj):
    stream.write(json.dumps(obj,separators=(",",":"),allow_nan=False)+"\n")


def design(root, out, pairs, products, items, masks, proof):
    records,refs,ref_info = parents(root,pairs,proof)
    successor = dict(zip(products,products[1:]+products[:1],strict=True))
    energies,traces = defaultdict(list),defaultdict(list)
    with ((out/"rows.bin").open("xb") as stream, (out/"inputs.jsonl").open("x") as index,
          (out/"geometry.jsonl").open("x") as detail):
        for model in MODELS:
            for pid,p in sorted(pairs.items()):
                product,camera = p["product"],p["camera"]
                queries = {}
                for role in ROLES:
                    view = p[role]["view_id"]
                    z = query(root, records[model,"R1",view], items[view], proof)
                    queries[role] = z
                    own,anchors = signals.pool_reference(z,(24,24),4,4)
                    require(anchors.tolist()==POOL, "self pool")
                    for s in SUPPORTS:
                        k = model,s,product,camera
                        other = model,s,successor[product],camera
                        entry = records[model,s,view]
                        e,d = packet(stream,entry,z,refs[k],own,refs[other],ref_info[other][0])
                        traces[model,s].append(d)
                        jsonline(index,e)
                        jsonline(detail,dict(offset=e["offset"],**d))
                delta = queries["visible"].double()-queries["normal"].double()
                for s in SUPPORTS:
                    observed = energy(delta,masks[pid],refs[model,s,product,camera],
                                      refs[model,s,successor[product],camera])
                    energies[model,s].append(dict(pair_id=pid,product=product,camera=camera,
                        batch=p["batch"],code=p["code"],bin=p["bin"],**observed))
        require(stream.tell()==len(records)*LENGTH, "packet count")
    return energies,traces


def summarize(energies,traces,products,n):
    w = bootstrap(len(products),DRAWS,SEED)
    tables,checks = defaultdict(list),defaultdict(dict)
    for model in MODELS:
        for s in SUPPORTS:
            cases,logs = energies[model,s],traces[model,s]
            require(len(cases)==n and len(logs)==2*n, "coverage")
            main = list(summarize_energy(cases,products,w))
            doses = list(dose([z for t in logs for z in t["rows"]]))
            primary = [z for z in main if z["subset"]=="all" and z["metric"] in CONTRASTS]
            check = decision(primary,doses,n)
            checks[model][s] = check
            for name,values in (("cases",cases),("dose",doses),("main",main),
                                ("diagnostics",diagnostics(logs)),("decision",[check])):
                tables[name].extend(dict(model=model,support=s,**t) for t in values)
    return tables,{m:gate(checks[m]) for m in MODELS}


@torch.no_grad()
def run(root,out):
    from types import SimpleNamespace
    from . import inc_mlp_check, inc_subcell
    require(out==root/"summary/subspace-design" and not out.exists(), "new output required")
    torch.set_num_threads(1)
    proof = {}
    data = root/"dataset/data"
    pairs,groups,manifest = cohort(data,proof)
    products = sorted({p["product"] for p in pairs.values()})
    require(manifest==X_MANIFEST and len(pairs)==360 and len(groups)==720
            and set(Counter(p["product"] for p in pairs.values()).values())=={20}, "X pool")
    items = {r["view_id"]:r for r in map(json.loads,read(data/"items.jsonl",proof).splitlines())}
    sample = SimpleNamespace(data=data,items=items)
    masks = {pid:regions(inc_mlp_check.target(sample,p,proof).any(1)) for pid,p in pairs.items()}
    out.mkdir()
    energies,traces = design(root,out,pairs,products,items,masks,proof)
    tables,passed = summarize(energies,traces,products,len(pairs))
    for name,rows in tables.items():
        table(out/(name+".csv"),rows)
    modules = (op,signals,inc_mlp_check,inc_subcell,sys.modules[bootstrap.__module__],
               sys.modules[cohort.__module__],sys.modules[tensor_digest.__module__])
    write_json(out/"audit.json",dict(command=shlex.join(sys.orig_argv),manifest=manifest,
        stage="subspace-design",inputs=proof,module=digest(__file__),
        dependencies={m.__name__:digest(m.__file__) for m in modules},
        sha={p.name:digest(p) for p in sorted(out.iterdir())},seed=SEED,draws=DRAWS,
        source="summary/mlp/audit.json",models=MODELS,supports=SUPPORTS,products=products,
        packets=len(pairs)*8,arms=ARMS,length=LENGTH,gate=passed,decision=tables["decision"],
        scope="Energy per cell = squared projected V-N / squared V-N. Zero denominators excluded and counted. "
              "Average cells per pair then pairs. Percentile 95% intervals resample whole products. "
              "Ring is the union of untouched eight-neighbors. Risk blocks removal if both supports have "
              "r_touch-f_touch and r_touch-r_ring >= .10 with lower bounds > 0. "
              "Each support needs >=95% valid changed cells with nonaxial measured angles, "
              ">=99% valid cells within .005 rad angle and .005 relative norm, jointly over r,p,s,f. "
              "Each r was byte-checked against execution without s/f. rows.bin stores BF16 [5,12,3584]."))
    print(out,passed,tables["decision"])


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    args = parser.parse_args()
    run(args.root.resolve(),args.out.resolve())
