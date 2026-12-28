"""A10b. CPU replay at the frozen letter readout using accepted training traces only."""
import argparse
from collections import Counter
import gzip
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
from safetensors import safe_open
import torch

from . import null_gradient as ng
from .exposure_audit import expect, read
from .fit_choice import save
from .host import tensor_hash
from .locks import MODEL, RECEIPT, REVISION, ROOT, digest, disk
from .records import EXP, RUNS, new
from .score_io import check, unique_keys
from .supervision_ledger import training

ACCOUNT = ROOT/"scores/gradient-account-20261228T103453Z-0055a9ed-17e2-445c-95ca-e4e9e438c49c"
ACCOUNT_SHA = "e7134f1e78667325e58cabe617237d871356848e147ad5de1e8adcce77383916"
SLICE_SHA = "b93bf851235b565e13428c591f8e4c7d5e94758e30d96ca3c25464a2a5726b71"
PLAN_SHA = "0f309080290ef7831b3009334e44000f196d2af4564a7c20abbd357060a30968"
LETTERS = "ABCDEFGHI"
SIZES = {"type":9, "loc":5}
PRIMARY = "matched_negative"


def weights():
    check(digest(RECEIPT) == ng.fit.HOST and read(RECEIPT)["revision"] == REVISION, "host receipt")
    files = read(RECEIPT)["files"]
    index = MODEL/"model.safetensors.index.json"
    check(digest(index) == files[str(index)][0], "weight index")
    path = MODEL/read(index)["weight_map"]["lm_head.weight"]
    st = path.stat()
    sha, size, modified = files[str(path)]
    check(st.st_size == size and st.st_mtime_ns == modified, "shard metadata")
    with safe_open(str(path), framework="pt", device="cpu") as f:
        view = f.get_slice("lm_head.weight")
        check(view.get_shape() == [152064,3584] and view.get_dtype() == "BF16", "readout layout")
        rows = view[32:41]
    check(tensor_hash(rows) == SLICE_SHA, "letter weights")
    return rows.double().numpy(), dict(model=REVISION, receipt=ng.fit.HOST, index=digest(index),
        path=str(path), archived_shard_sha256=sha, bytes=size, modified=modified,
        tensor="lm_head.weight", first=32, last=40, bf16_sha256=SLICE_SHA,
        letters={letter:tensor_hash(row) for letter,row in zip(LETTERS, rows, strict=True)})


def accepted():
    check(digest(ACCOUNT/"summary.json") == ACCOUNT_SHA, "training receipt")
    summary = read(ACCOUNT/"summary.json")
    path = ACCOUNT/"branches.json"
    expect(summary, stage="training", manifest=digest(ng.PANEL))
    check(digest(path) == summary["outputs"][path.name], "training branches")
    branches = read(path)
    check(set(branches) == set(summary["runs"]) ==
          {f"A10-{m}-{a}" for m in ng.MODES for a in ng.BASE}, "arm coverage")
    for label,b in branches.items():
        _,mode,arch = label.split("-")
        expect(b, label=label, run=summary["runs"][label], mode=mode, arch=arch, steps=384)
    return branches, summary["manifest"]


def negatives(branch, rows):
    """Bind each negative to the same question, null position and A-I token IDs."""
    start = 0
    values = {k:[] for k in SIZES}
    for part in branch["runs"]:
        d = RUNS/part["run"]
        check(d.resolve() == d and d.parent == RUNS and digest(d/"config.json") == part["config"]
              and digest(d/ng.TRACE) == part["files"][ng.TRACE], "training trace hash")
        c = read(d/"config.json")
        expect(c, action="train", model_revision=REVISION, panels=[ng.PANEL.stem], label=branch["label"])
        src = Path(c["source_dir"])
        check(digest(src/"sha256.json") == part["source"] and read(src/"sha256.json")["lt/host.py"]
              == digest(src/"lt/host.py") == digest(EXP/"lt/host.py"), "frozen host code")
        end = part["step"]*8
        with gzip.open(d/ng.TRACE,"rt") as stream:
            for i,line in zip(range(start,end), stream, strict=True):
                row = rows[i]
                rec = json.loads(line, object_pairs_hook=unique_keys)
                expect(rec,qids=[row["questions"][k]["question_id"] for k in ng.worker.SINGLES])
                if row["visibility"] == "visible":
                    continue
                for j,(field,n) in enumerate(SIZES.items(),1):
                    q = row["questions"][field]
                    null = q["target"]
                    check(q["letters"] == list(LETTERS[:n]) and q["option_ids"][LETTERS[null]] == ng.NONE
                          and rec["tokens"][j] == list(range(32,32+n)), "letter identity")
                    values[field].append((i,row["visibility"],null,rec["logits"][j],rec["gradients"][j]))
        start = end
    check(start == len(rows) == 3072, "training length")
    for field,items in values.items():
        idx,state,null,x,g = map(np.asarray,zip(*items))
        check(len(set(idx)) == len(idx) == 1536 and Counter(state) == {"normal":768,"invisible":768}
              and x.shape == g.shape == (1536,SIZES[field]) and np.isfinite(g).all(), "negative coverage")
        yield field,idx,state,null,x,g


def gradients(x, null):
    """Negative CE. Compute the total concrete probability without subtracting from one."""
    check(x.ndim == 2 and x.shape[1] > 1 and np.isfinite(x).all() and null.shape == (len(x),)
          and np.issubdtype(null.dtype, np.integer)
          and np.all((null >= 0) & (null < x.shape[1])), "negative logits")
    x = x.astype(np.float64)
    concrete = np.arange(x.shape[1]) != null[:,None]
    prob = np.exp(x-x.max(axis=1,keepdims=True))
    prob /= prob.sum(axis=1,keepdims=True)
    p = (concrete*prob).sum(axis=1,keepdims=True)
    original = np.where(concrete,prob,-p)
    uniform = np.where(concrete,p/(x.shape[1]-1),-p)
    denom = np.linalg.norm(uniform,axis=1,keepdims=True)
    scale = np.divide(np.linalg.norm(original,axis=1,keepdims=True),denom,
                      out=np.ones_like(denom),where=denom>0)
    return original,uniform,uniform*scale


def pair(x,y):
    """One row per question. Mask both statistics if either vector vanishes."""
    a,b = (np.linalg.norm(t,axis=1) for t in (x,y))
    check(np.isfinite(a).all() and np.isfinite(b).all(), "invalid norm")
    ok = (a>0) & (b>0)
    out = np.full((len(x),2), np.nan)
    out[ok,0] = b[ok]/a[ok]
    out[ok,1] = np.einsum("ij,ij->i",x,y)[ok]/a[ok]/b[ok]
    check(np.isfinite(out[ok]).all() and np.all(abs(out[ok,1]) < 1+1e-10), "nonfinite pair")
    out[:,1] = np.clip(out[:,1],-1,1)
    return out


def replay(x,y,w):
    return np.column_stack([pair(x,y),pair(x@w,y@w)])


def bf16(x):
    return torch.from_numpy(x).bfloat16().double().numpy()


def rounded(x,y,w):
    """Round the reduced gradient and the projected vector, with FP64 matmul."""
    a,b = bf16(x/24),bf16(y/24)
    return np.column_stack([pair(a,b),pair(bf16(a@w),bf16(b@w))])


def spectrum(w):
    n = len(w)
    basis = np.linalg.qr(np.eye(n)[:,:-1]-np.eye(n)[:,[-1]])[0]
    values = np.linalg.svd(basis.T@w, compute_uv=False)
    check(values[-1] > np.finfo(float).eps*max(w.shape)*values[0], "singular restriction")
    u = np.eye(n)-1/n
    scales = np.linalg.norm(u@w,axis=1)/np.linalg.norm(u,axis=1)
    return dict(singular=values.tolist(), condition=float(values[0]/values[-1]),
                lower=(scales/values[0]).tolist(), upper=(scales/values[-1]).tolist())


def rotate(x, null, target):
    """Cycle all coordinates together so that the original null moves to target."""
    ix = (np.arange(x.shape[1])+null[:,None]-target) % x.shape[1]
    return np.take_along_axis(x,ix,axis=1)


def stats(rows):
    valid = rows[np.isfinite(rows).all(axis=1)]
    n = len(valid)
    out = dict(n=len(rows), valid=n, excluded=len(rows)-n)
    for k,(r,c) in zip(("candidate","hidden"),(valid.T[:2],valid.T[2:])):
        delta = abs(r-1)
        low,p05,median,p95,high = np.quantile(r,[0,.05,.5,.95,1]) if n else [None]*5
        vals = dict(ratio=r.mean() if n else None, mean_abs=delta.mean() if n else None,
                    min=low,p05=p05,median=median,p95=p95,max=high,
                    gt05=int(sum(delta>.05)),gt10=int(sum(delta>.10)),
                    cosine=c.mean() if n else None,lt90=int(sum(c<.90)))
        out.update({k+"_"+f:v for f,v in vals.items()})
    gap = valid[:,3]-valid[:,1]
    return dict(out, cos_shift=gap.mean() if n else None, cos_abs=abs(gap).mean() if n else None,
                cos_gt01=int(sum(abs(gap)>.01)))


def sensitivity(ideal, comparison):
    valid = np.isfinite(ideal).all(axis=1) & np.isfinite(comparison).all(axis=1)
    delta = abs(ideal[valid,2:]-comparison[valid,2:])
    out = dict(paired=int(valid.sum()))
    for j,key in enumerate(("ratio","cos")):
        out[key+"_abs_mean"] = delta[:,j].mean() if len(delta) else None
        out[key+"_abs_max"] = delta[:,j].max() if len(delta) else None
    return out


def letters(arch,field,null,original,matched,observed,w,bounds):
    for target,letter in enumerate(LETTERS[:len(w)]):
        rotated = replay(rotate(original,null,target),rotate(matched,null,target),w)
        selected = null == target
        check(np.allclose(rotated[selected],observed[selected],equal_nan=True), "rotation identity")
        lower,upper = bounds["lower"][target],bounds["upper"][target]
        r = rotated[:,2]
        check(np.all(np.isnan(r) | ((r >= lower-1e-10) & (r <= upper+1e-10))), "norm bound")
        for key,values in (("observed",observed[selected]),("cyclic",rotated)):
            yield dict(arch=arch,field=field,letter=letter,layout=key,
                       lower=lower,upper=upper,**stats(values))


def collect(branches, rows, matrix, spectra):
    results, by_letter, checks, raw, errors = [], [], [], {}, {}
    for label,b in sorted(branches.items()):
        arch,mode = b["arch"],b["mode"]
        primary = mode == PRIMARY
        header = dict(label=label,arch=arch,trajectory=mode)
        merged = {"uniform":[], "matched":[]}
        extra = {"trace":[], "bf16":[], "trace_bf16":[]}
        for field,idx,state,null,x,g in negatives(b,rows):
            key = label+"_"+field+"_"
            raw[key+"index"],raw[key+"null"],raw[key+"state"] = idx,null,state
            original,uniform,matched = gradients(x,null)
            expected = matched if primary else original if mode=="positive" else uniform
            err = float(abs(24*g-expected).max())
            check(err < 1e-6, "trace mismatch "+label)
            errors[label+"_"+field] = err
            w = matrix[:SIZES[field]]
            for kind,y in (("uniform",uniform),("matched",matched)):
                data = replay(original,y,w)
                merged[kind].append(data)
                raw[key+kind] = data
                results.append(dict(header,field=field,state="all",proxy=kind,**stats(data)))
            ideal = merged["matched"][-1]
            check(np.all(np.isnan(ideal[:,0]) | (abs(ideal[:,0]-1)<1e-12)), "candidate match")
            check(np.allclose(ideal[:,[1,3]],merged["uniform"][-1][:,[1,3]],atol=1e-12,rtol=0,
                              equal_nan=True), "rescaling changed direction")
            if primary:
                for level in ("normal","invisible"):
                    results.append(dict(header,field=field,state=level,proxy="matched",
                                        **stats(ideal[state==level])))
                by_letter.extend(letters(arch,field,null,original,matched,ideal,w,spectra[field]))
                for method,m in (("trace",replay(original,24*g,w)),
                                 ("bf16",rounded(original,matched,w)),
                                 ("trace_bf16",rounded(original,24*g,w))):
                    extra[method].append(m)
                    raw[key+method] = m
                    checks.append(dict(arch=arch,field=field,method=method,**stats(m),**sensitivity(ideal,m)))
        for kind,parts in merged.items():
            results.append(dict(header,field="all",state="all",proxy=kind,**stats(np.vstack(parts))))
        if primary:
            for method,parts in extra.items():
                m = np.vstack(parts)
                checks.append(dict(arch=arch,field="all",method=method,**stats(m),
                                   **sensitivity(np.vstack(merged["matched"]),m)))
        print(label, "checked", flush=True)
    return results,by_letter,checks,raw,errors


def main():
    from hashlib import sha256
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out",type=Path,required=True)
    d = ap.parse_args().out
    start = time.monotonic()
    check(__debug__ and os.environ.get("CUDA_VISIBLE_DEVICES") == "", "CPU only")
    check(d.parent == ROOT/"scores" and d.resolve() == d and not d.exists(), "fresh output")
    disk(1 << 26)
    plan = (EXP/"records/GRADIENT-READOUT.md").read_bytes()
    check(sha256(plan[:2282]).hexdigest() == PLAN_SHA, "comparison lock")
    branches,manifest = accepted()
    w,model = weights()
    spectra = {field:spectrum(w[:n]) for field,n in SIZES.items()}
    tables,layouts,sens,raw,errors = collect(branches,training(ng.PANEL.stem),w,spectra)
    d.mkdir()
    save(d,"gradient_readout",tables)
    save(d,"gradient_readout_letters",layouts)
    save(d,"gradient_readout_precision",sens)
    np.savez_compressed(d/"pairs.npz",**raw)
    new(d/"summary.json",dict(command=sys.orig_argv, cpu=sorted(os.sched_getaffinity(0)),
        host=os.uname().nodename, python=sys.version, torch=str(torch.__version__), numpy=np.__version__,
        plan=PLAN_SHA, model=model, spectra=spectra, manifest=manifest, account=str(ACCOUNT),
        account_sha256=ACCOUNT_SHA, branches_sha256=digest(ACCOUNT/"branches.json"),
        traces={label:[dict(run=r["run"],trace_sha256=r["files"][ng.TRACE]) for r in b["runs"]]
                for label,b in branches.items()}, max_abs_gradient_errors=errors,
        modules={name:digest(EXP/name) for name in ("lt/gradient_readout.py","lt/host.py","lt/locks.py",
                 "lt/supervision_ledger.py","lt/score_io.py","lt/null_gradient.py","lt/fit_choice.py",
                 "tests/test_gradient_readout.py")}, elapsed=time.monotonic()-start,
        outputs={f.name:digest(f) for f in sorted(d.iterdir())}))
    print(d,digest(d/"summary.json"))


if __name__ == "__main__":
    main()
