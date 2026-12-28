"""V7c. CPU-only descriptive analysis of v_peak residuals on the V7 dev layouts."""
import argparse
from collections import Counter
from copy import deepcopy
import csv
import gzip
import json
import math
import os
from pathlib import Path
import socket
import sys

import numpy as np
import torch
import torch.nn.functional as F

from . import exchange_validity as validity, tune_exchange as tx
from .host import slot_info, tensor_hash
from .locks import ROOT, digest, disk, REAL, REVISION
from .map_factor_audit import profile
from .records import new, read, EXP
from .routes import Routes
from .routes_map_extract import load
from .score_io import check, FIELDS, load_manifest, load_predictions
from .tune_path_eval import DEV, expect, receipt

HISTORY = ROOT/"scores/v7b-20261228T094648Z-2f1a3bf8-fd19-44e3-90e1-b029173e6a51/summary.json"
HISTORY_SHA = "b78bbb62baa8d246c25e8c19b3af9bd10402de20de999f9e055ba7de55475d65"
AUX = {
    "Z3-e1_map-0": ("20261228T023021Z-gpu41-306f80b2da3a4926a1d720493004d404",
                    "2829dff6077bebd85f84c74f2380f838ee0015a9ac5412e3f9f7d3697a959c7e"),
    "V1-dev-map": ("20261227T233615Z-gpu41-c5ab87bf1ff343a493f2759c060fe74b",
                   "75c50c60e0b0a209b0c92cc064b7706fc432bed5bd4278ef3edba707c2d92285"),
}
ARMS = ("EE", "LE", "EL", "LL", "144")


def inputs():
    """Restrict every read to specified manifests, eval receipts and adapter snapshots."""
    check(digest(HISTORY) == HISTORY_SHA and digest(validity.SOURCE) == validity.LOCK, "audit lock")
    hist, v7 = read(HISTORY), read(validity.SOURCE)
    expect(hist, code=digest(validity.__file__), v7=validity.LOCK)
    expect(v7, exchange=digest(tx.__file__))
    panels, sources, models, layouts, invalid = {}, {}, {}, {}, {}
    check(tuple(DEV) == ("dev1","dev2"), "only original design panels")
    for dev in DEV:
        files = []
        rows, qs, meta = load_manifest(ROOT/"manifests"/(dev+".jsonl"), FIELDS, files)
        expect(meta, groups=192, views=192, role="design", questions=768)
        check(files[0]["sha256"] == hist["manifest"][dev], "dev lock")
        panels[dev] = rows, qs
    rows = [r for p,_ in panels.values() for r in p]
    check(len({r["group_id"] for r in rows}) == 384 and
          all(r["support_role"] == "bank" for r in rows), "dev groups or references")

    def layout(name, label, run, sha, feature):
        d = ROOT/"runs"/run
        files, h = receipt(d,"eval",label)
        check(h == sha, "receipt lock")
        c = read(d/"config.json")
        expect(c, **tx.DEFAULTS, panels=list(DEV), k=64, feature=feature,
               require_cache=True, deterministic=True, action="eval", arch="m512")
        path = d/"layouts.jsonl.gz"
        expect(files[path.name], sha256=digest(path))
        route = "tile_000" if name == "Z3-e1_map-0" else "quad"
        with gzip.open(path, "rt") as f:
            records = [x for x in map(json.loads,f) if x["route"] == route]
        for i,(x,row) in enumerate(zip(records,rows,strict=True)):
            expect(x, view_id=row["view_id"], id=i*(2 if route=="tile_000" else 1))
        layouts[name] = records
        sources[name] = dict(run=run, evidence=h, layout=digest(path), config=digest(d/"config.json"))
        return d,c,files

    for name,(run,h) in AUX.items():
        layout(name,name,run,h,"map")
    early, = [r for r in hist["history"] if r["adapter"]=="v3_mixed_v_peak_144"]
    runs = {r["weights"]["cell"]:(label,r) for label,r in v7["results"]["v_peak_KD"]["runs"].items()}
    runs["144"] = (early["label"],dict(early,run=early["run_id"]))
    states = {}
    for name in ARMS:
        label,r = runs[name]
        d,c,files = layout(name,label,r["run"],r["evidence"],"v_peak")
        expect(c, micro_eval=4, routes=["quad"])
        expect(r, config=sources[name]["config"], adapter=c["adapter"])
        if name in ("EE","LL","144"):
            step = 144 if name=="144" else 192
            path = Path(c["init"])
            check(path.resolve()==path and path.parent.parent==ROOT/"runs" and
                  path.name==f"step-{step:05d}.pt" and c["init_sha256"]==digest(path), "snapshot")
            state = torch.load(path, map_location="cpu", weights_only=False)
            expect(state, step=step, arch="m512+v_peak")
            states[name[0]] = state["weights"]
            sources[name].update(snapshot=str(path), sha256=c["init_sha256"])
        invalid[name] = []
        for dev,(items,qs) in panels.items():
            path = d/f"panel-{dev}.jsonl"
            expect(files[path.name],sha256=digest(path))
            data = load_predictions([path],qs,[])
            key = (c["adapter"],"quad")
            check(set(data)=={key} and list(data[key])==list(qs), "arm or QID order")
            for i,(qid,(_,_,q)) in enumerate(qs.items()):
                expect(data[key][qid], run_id=d.name, layout_id=192*DEV.index(dev)+i//4,
                       kq=64, kr=[16], kextra=0, option_order=[q["option_ids"][k] for k in q["letters"]])
            invalid[name].extend(int(not validity.measure(row,data[key],Counter())["valid"])
                                 for row in items)
    for name in ARMS:
        model,info = tx.build({"E":states["1"]} if name=="144" else states,
                              "v_peak","EE" if name=="144" else name)
        if name=="144":
            expect(early,weights=info["weights"])
        else:
            expect(runs[name][1],weights=info)
        check(info["base"]==runs["EE"][1]["weights"]["base"],"base drift")
        models[name] = model
    return rows,layouts,models,invalid,sources


def normalize_peak(x, lanes):
    """Match FP32 NormTwoOps for aligned rows of width 1280, on CPU.

    torch 2.4.1 ATen/native/cuda/Reduce.cuh uses 32 lanes for 16 rows,
    128 for 4. Lane-local accumulation uses four FP32 fused square-adds.
    """
    check(x.shape==(4,1280) and lanes in (32,128) and x.dtype==torch.float32, "peak shape")
    y = x.double().square().view(4,320,4)
    sums = torch.zeros(4,lanes,4)
    for part in y.split(lanes,dim=1):
        target = sums[:,:part.size(1)]
        target.copy_((target.double()+part).float())
    a,b,c,d = sums.unbind(2)
    s = a+b+c+d
    while s.size(1)>32:
        hi,lo = s.chunk(2,1)
        s = hi+lo
    while s.size(1)>1:
        s = s[:,::2]+s[:,1::2]
    return x / s.double().sqrt().float().clamp_min(1e-12)


def reconstruct(row, logs):
    ref,slot = logs["EE"]["slots"]
    meta = slot["meta"]
    expect(meta, evidence="v_peak", name="quad", control="aligned")
    target = {k:v for k,v in slot.items() if k!="adapted_sha256"}
    for name in ARMS:
        a,b = logs[name]["slots"]
        check(a==ref and logs[name]["positions"]==logs["EE"]["positions"] and
              target=={k:v for k,v in b.items() if k!="adapted_sha256"}, "V7 layout drift")
    q,qid,qsha = load(row["view_id"],row["image_sha256"])
    r,rid,rsha = load(row["support_view_ids"][0],row["support_sha256s"][0])
    pair = Routes(q,[r])
    slots = tx.learn.inputs(pair,"quad",64,dict(action="eval",ref_k=[16],feature="v_peak"))
    a,b = json.loads(json.dumps(slot_info(slots)))
    check(a==ref and all(slot[k]==b[k] for k in ("idx","sources","feature_sha256")) and
          all(meta[k]==b["meta"][k] for k in ("peaks","children","matched_children")), "CPU layout")
    idx = slots[1]["idx"]
    field = torch.tensor(logs["Z3-e1_map-0"]["slots"][1]["meta"]["tile_factor"]["map_field"])
    check(field.shape==(256,) and field[idx].tolist()==meta["selected_wide"], "original GPU field")
    err = (torch.tensor(pair.wide)-field).abs().max().item()
    check(err<1e-5, "CPU wide values")
    old = logs["V1-dev-map"]["slots"][1]
    m = profile(field,idx)
    expect(old, idx=slot["idx"], feature_sha256=slot["feature_sha256"], extra_sha256=tensor_hash(m))
    peaks = torch.tensor(meta["peaks"])
    pos = torch.searchsorted(idx,peaks)
    h = q["h16"][peaks,meta["children"]].float()
    extra = torch.zeros(64,1289)
    extra[:,:8] = m
    extra[pos,8] = 1
    extra[pos,9:] = normalize_peak(normalize_peak(h,32),128)*math.sqrt(1280)
    check(tensor_hash(extra)==slot["extra_sha256"], "unverified v_peak input")
    audit = dict(query=qid, qsha=qsha, support=rid, rsha=rsha, extra=slot["extra_sha256"],
                 native_extra=int(b["extra_sha256"]==slot["extra_sha256"]), wide_error=err)
    return slots[1]["z"], extra, audit


def project(model,z,extra):
    m = model.up(F.gelu(model.down(extra[:,:8])))
    c = extra[:,8:9]*model.content_up(F.gelu(model.content_down(extra[:,9:])))
    base = model.base(z).float()
    output = (base+(m+c)).to(z.dtype)
    check(torch.equal(output,model(z,extra)) and torch.isfinite(output).all(), "CPU decomposition")
    return base,m,c,output


def cosine(a,b):
    if torch.equal(a,b):
        return 1.
    return F.cosine_similarity(a.flatten(),b.flatten(),dim=0).item()


def measures(base,m,c,ee_m,ee_c):
    """Frobenius distance, RMS token norm, and orientation before final BF16 cast."""
    update = m+c
    origin = ee_m+ee_c
    delta = update-origin
    nonzero = delta.norm().item()>0
    # Project the change onto the ray of the old update. The rest changes direction.
    axis = cosine(origin,delta) if nonzero else 0
    return dict(base_rms=base.norm().item()/8, m_rms=m.norm().item()/8,
                m_max=m.norm(dim=1).max().item(), c_rms_active=c.norm().item()/2,
                m_coherence=m.mean(0).norm().item()/(m.norm().item()/8),
                m_base_cos=cosine(m,base), mc_cos=cosine(m,c),
                update_base=update.norm().item()/base.norm().item(),
                max_token_ratio=(update.norm(dim=1)/base.norm(dim=1)).max().item(),
                change_base=delta.norm().item()/base.norm().item(),
                change_coherence=delta.mean(0).norm().item()/(delta.norm().item()/8) if nonzero else 0,
                change_parallel=axis*delta.norm().item()/origin.norm().item(),
                change_orthogonal=math.sqrt(max(0,1-axis**2))*delta.norm().item()/origin.norm().item(),
                update_ee_cos=cosine(origin,update), m_ee_cos=cosine(m,ee_m), c_ee_cos=cosine(c,ee_c))


def numerical_control(double, z, x, base, m, c, y):
    """Independent CPU sensitivity check. Keep both BF16 boundaries of the base path."""
    raw = z.double()
    b64 = (raw+double.base.up(F.gelu(double.base.down(raw)))).to(z.dtype).double()
    m64 = double.up(F.gelu(double.down(x[:,:8].double())))
    c64 = x[:,8:9]*double.content_up(F.gelu(double.content_down(x[:,9:].double())))
    y64 = (b64+(m64+c64)).to(z.dtype)
    def relative(a,b):
        return ((a.double()-b.double()).norm()/b.double().norm()).item()
    return dict(base_rel=relative(base,b64), m_rel=relative(m,m64), c_rel=relative(c,c64),
                y_rel=relative(y,y64))


def shared_energy(vectors):
    """Share of shift energy captured by the same vector at all 64 locations in all images."""
    means = torch.stack([mean for mean,_ in vectors]).double()
    energy = sum(value for _,value in vectors)/len(vectors)
    return dict(shared=means.mean(0).square().sum().item()/energy,
                per_image=means.square().sum(1).mean().item()/energy)


def estimate(rows,layouts,models,invalid):
    items,shifts = [],{}
    doubles = {k:deepcopy(v).double() for k,v in models.items() if k in ("144","EE","LL")}
    for i,row in enumerate(rows):
        logs = {k:v[i] for k,v in layouts.items()}
        z,extra,audit = reconstruct(row,logs)
        if i%64==0:
            print("verified inputs",i+1,flush=True)
        rec = dict(dev=DEV[i//192], group=row["group_id"], category=row["category"],
                   camera=row["camera"], state=row["visibility"], **audit)
        values = {k:project(m,z,extra) for k,m in models.items()}
        base,ee_m,ee_c,_ = values["EE"]
        for name,(b,m,c,y) in values.items():
            check(torch.equal(b,base),"base shift")
            if name!="144":
                check(torch.equal(m,values[name[0]*2][1]) and torch.equal(c,values[name[1]*2][2]),
                      "branch changed")
            match = tensor_hash(y)==logs[name]["slots"][1]["adapted_sha256"]
            sensitivity = (numerical_control(doubles[name],z,extra,b,m,c,y) if name in doubles
                           else dict.fromkeys(("base_rel","m_rel","c_rel","y_rel"),""))
            if name!="EE":
                delta = (m+c).double()-(ee_m+ee_c).double()
                shifts.setdefault((rec["dev"],name),[]).append(
                    (delta.mean(0),delta.square().sum().item()/64))
            item = dict(**rec, **sensitivity, arm=name, m_grew=int(m.norm()>ee_m.norm()),
                        update_grew=int((m+c).norm()>(ee_m+ee_c).norm()),
                        ee_invalid=invalid["EE"][i], invalid=invalid[name][i],
                        adapted_match=int(match), wide_top2=extra[0,5].item(),
                        wide_med=extra[0,6].item(), wide_scale=extra[0,7].item(),
                        rel_mean=4*extra[:,1].mean().item(), **measures(base,m,c,ee_m,ee_c))
            items.append(item)
    energies = [dict(dev=dev,arm=name,n=len(v),**shared_energy(v)) for (dev,name),v in shifts.items()]
    return items,energies


def rank_pairs(block, fields):
    bad = [x for x in block if x["ee_invalid"]]
    good = [x for x in block if not x["ee_invalid"]]
    score = np.array([[x[k] for k in fields] for x in bad+good])
    check(np.isfinite(score).all() and bad and good,"rank panel")
    pairs = score[:len(bad),None,:]-score[None,len(bad):,:]
    wins = (pairs>0).astype(float)+.5*(pairs==0)
    keys = ("dev","state","category")
    match = np.array([[all(b[k]==g[k] for k in keys) for g in good] for b in bad])
    check(match.any(),"empty product-matched panel")
    return dict(n_invalid=len(bad),n_valid=len(good),matched_pairs=int(match.sum()),
                matched_invalid=int(match.any(1).sum()),matched_valid=int(match.any(0).sum())), \
        wins.mean(axis=(0,1)),wins[match].mean(axis=0)


def summarize(items):
    metrics = list(items[0])[list(items[0]).index("wide_top2"):]
    groups,ranks = [],[]
    for dev in ("both",*DEV):
        for state in ("all",*validity.BASE):
            for arm in ARMS:
                block = [x for x in items if x["arm"]==arm and dev in ("both",x["dev"])
                         and state in ("all",x["state"])]
                meta = dict(dev=dev,state=state,arm=arm)
                for bad in (0,1):
                    selected = [x for x in block if x["ee_invalid"]==bad]
                    means = {k:round(float(np.mean([x[k] for x in selected])),7) for k in metrics}
                    groups.append(dict(**meta,ee_invalid=bad,n=len(selected),
                                       invalid=sum(x["invalid"] for x in selected),
                                       m_grew=sum(x["m_grew"] for x in selected),
                                       update_grew=sum(x["update_grew"] for x in selected),**means))
                if state not in ("all","visible"):
                    continue
                for_rank = [k for k in metrics if arm!="EE" or not k.startswith("change_")
                            and not k.endswith("_ee_cos")]
                counts,raw,matched = rank_pairs(block,for_rank)
                for k,r,m in zip(for_rank,raw,matched,strict=True):
                    ranks.append(dict(**meta,metric=k,**counts,auc=round(r,6),within_product=round(m,6)))
    return groups,ranks


def write(path,records):
    with path.open("x") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)
    return digest(path)


@torch.inference_mode()
def audit(out):
    cpus = sorted(os.sched_getaffinity(0))
    check(__debug__ and os.environ["CUDA_VISIBLE_DEVICES"]=="" and len(cpus)<=2
          and os.environ["OMP_NUM_THREADS"]=="1" and torch.get_num_threads()==1,"CPU only")
    check(out.resolve()==out and out.parent==ROOT/"scores" and out.name.startswith("v7c-"),
          "dedicated directory")
    disk(32<<20)
    out.mkdir(exist_ok=True)
    check(not any(p.name not in ("tests.log","analysis.log") for p in out.iterdir()), "new run only")
    rows,layouts,models,invalid,sources = inputs()
    items,energies = estimate(rows,layouts,models,invalid)
    groups,ranks = summarize(items)
    outputs = {name:write(out/name,records) for name,records in (
        ("per_object.csv",items),("decay_amplitude_energy.csv",energies),
        ("decay_amplitude.csv",groups),("decay_amplitude_rank.csv",ranks))}
    audit = dict(exact_extra=len(rows), native_extra=sum(x["native_extra"] for x in items if x["arm"]=="EE"),
                 max_cpu_wide_error=max(x["wide_error"] for x in items),
                 adapted={a:sum(x["adapted_match"] for x in items if x["arm"]==a) for a in ARMS})
    audit["cpu_fp32_vs_fp64_max"] = {a:{k:max(x[k] for x in items if x["arm"]==a)
        for k in ("base_rel","m_rel","c_rel","y_rel")} for a in ("144","EE","LL")}
    code = {p.name:digest(p) for p in map(Path,[__file__,tx.__file__,validity.__file__,
            EXP/"tests/test_exchange_amplitude.py",*(EXP/"lt"/(f+".py") for f in (
                "evidence","host","learn","routes","routes_map","routes_map_extract","quadrants",
                "map_factor_audit","tune_path_eval","score_io"))])}
    new(out/"summary.json",dict(command=sys.argv,base_sha=read(ROOT/"runs"/sources["EE"]["run"]/"config.json")["commit"],
        host=socket.gethostname(),cpus=cpus,
        python=sys.version,torch=str(torch.__version__),numpy=np.__version__,gpu_hours=0,
        source=code,env=digest(EXP/"env.sh"),model=REVISION,dataset=REAL,
        panels=read(HISTORY)["manifest"],v7=validity.LOCK,v7b=HISTORY_SHA,
        runs=sources,outputs=outputs,audit=audit))
    print(audit,outputs,out,digest(out/"summary.json"))


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,required=True)
    audit(parser.parse_args().out)
