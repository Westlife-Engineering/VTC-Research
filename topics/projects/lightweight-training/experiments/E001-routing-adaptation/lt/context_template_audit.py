"""Z7 registered replay. Verify training-only exclusion, template doses, TW and Z3 endpoints."""
import argparse
from collections import defaultdict
import gzip
import os
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import torch
from tokenizers import Tokenizer

from . import context_audit as z6, context_field as field, context_field_probe as probe
from . import context_template as op
from .control_score import digest, read, stable
from .data import load_rows
from .locks import ROOT
from .score_io import check
from .swap_brief import EXP, receipt

SPEC = EXP/"configs/z7.json"
PLAN = "77ef72e808c3f9c802e7ce74bfe7b8a2ce7c91ac81aa21b300f5051a74851d5b"
OPERATOR = "711181de9b33c87425155707fb0c7c5f5eebe42666cc2418d9a3b7678b09e754"
PROBE = ROOT/"scores/context-field-5cb662e6-ca3c-43bb-96cd-7b0c3f7272bf"
PROBE_SHA = "d2f48ff57a1090f014237802a64b26a8bec8564e886a3b29b91d2026e55c04f0"


def training(c):
    """Read only training support inputs before comparison to development endpoints."""
    path = Path(c["template_file"])
    check(digest(path.parent/"summary.json")==c["template_summary_sha256"],"training summary")
    templates,s = probe.sealed(path,c["template_sha256"])
    file = ROOT/"manifests"/(field.PANEL+".jsonl")
    check(digest(file)==s["manifest"] and s["source"]==digest(Path(field.__file__)),"training sources")
    rows = field.support_rows(load_rows(file))
    check(field.wire_hash(rows)==s["selected"],"support lock")
    records,run = field.prepare_evidence(ROOT/"runs"/s["run"]["run"],ROOT,rows)
    sums,trace = field.inputs(ROOT,rows,records)
    check(run==s["run"] and trace==s["inputs"] and len(sums)==24,"training input replay")
    # Independent summation over every non-target product, without the alternating halves.
    report = []
    for p in sorted(templates):
        products = sorted(set(sums)-{p})
        even,odd = s["halves"][p]
        check(products[::2]==even and products[1::2]==odd and len(products)==23,"exclusion")
        x = torch.zeros_like(sums[products[0]])
        for other in products:
            x.add_(sums[other])
        x /= 115
        error = (x-templates[p].double()).abs()
        check(torch.allclose(x,templates[p].double(),rtol=6.1e-8,atol=1e-15),"unmatched field")
        report.append(dict(product=p,sources=len(products)*5,max_error=error.max().item(),
                           sha256=s["tensors"][p]))
    exact,stability = field.aggregate(sums)
    check(all(torch.equal(exact[p],templates[p]) for p in exact) and
          all(a["comparison"]==b["comparison"] and a["product"]==b["product"] and
              a["passes"]==b["passes"] and a["centered"]==b["centered"] and
              max(abs(a[k]-b[k]) for k in ("same","quadrant","within"))<1e-10
              for a,b in zip(stability,s["stability"],strict=True)),"training reproduction")
    return templates,s,report


def collect(paths,rows,pred,data,meta,s,spec):
    jobs = {j["label"]:dict(spec["common"],**j) for j in spec["jobs"]}
    fake = SimpleNamespace(side=448,n=256,taps=(16,))
    base = z6.z2.tv.TileHost(fake,"TW")
    traces = []
    for r in rows:
        p = r["category"]
        check(r["support_view_ids"][0].split("/")[0]==p,"product source")
        traces.append(dict(version=op.VERSION,excluded=p,digest=s["tensors"][p],base=base.trace(r)))
    tok = Tokenizer.from_file(str(z6.fo.TOKENIZER))
    panels = dict(dev1=rows[:192],dev2=rows[192:])
    for d in paths:
        check(d.resolve()==ROOT/"runs"/d.name,"run path")
        card = read(EXP/"results/runs"/(d.name+".json"))
        check(card["status"]=="passed" and card["label"] in jobs,"unregistered Z7")
        c,ledger,info = receipt(d,"eval")
        j = jobs.pop(card["label"])
        op.validate(c)
        ad = c["adapter"][3:]
        src = Path(c["source_dir"])
        result = read(d/"result.json")
        check(all(c[k]==v for k,v in j.items() if k!="parents") and
              set(j["parents"])<=set(c["parents"]) and s["run"]["run"] in c["parents"] and
              c["manifests"]=={str(ROOT/"manifests"/(p+".jsonl")):z6.z3.rs.LOCKS[p] for p in panels}
              and result["cache_hits"]==768 and result["tile_calls"]==result["cache_writes"]==0
              and digest(d/"preprocess.json")==ledger["preprocess.json"]["sha256"]
              and read(d/"preprocess.json")==traces,"Z7 protocol or trace")
        check(digest(src/"configs/z7.json")==PLAN and digest(src/"lt/context_template.py")==OPERATOR
              and digest(src/"lt/context_field.py")==s["source"]
              and digest(src/"lt/context_transfer.py")==z6.OPERATOR
              and digest(src/"lt/tile_views.py")==z6.z2.OPERATOR,"Z7 source")
        snapshot = read(src/"sha256.json")
        for name in ("worker","learn","host","routes","routes_map","evidence"):
            file = "lt/"+name+".py"
            check(digest(src/file)==snapshot[file],"source drift")
        block = defaultdict(dict)
        run = z6.fo.collect(d,panels,1,tok,defaultdict(dict),block,meta["files"])
        stable(data["protocol"],ad,run["protocol"],"weights or inference")
        info.update(protocol=run["protocol"],hashes=run["hashes"],source=c["source_hash"])
        meta["runs"].append(info)
        with gzip.open(d/"layouts.jsonl.gz") as stream:
            for row in rows:
                for name in c["routes"]:
                    mode = name.removeprefix("template_")
                    t = z6.z3.rs.parse(next(stream))
                    check((t["view_id"],t["route"])==(row["view_id"],name),"order")
                    q = t["slots"][-1]["meta"]
                    edit = q.pop("context_template")
                    check(edit.pop("template_sha256")==s["tensors"][row["category"]]
                          and "context_transfer" not in q,"wrong product template")
                    # Only rename the trace key to reuse Z6's frozen-layout checker.
                    q["context_transfer"] = edit
                    z6.layouts(data,row,ad,mode,t)
            check(not stream.read(),"layout tail")
        for name in c["routes"]:
            mode = name.removeprefix("template_")
            check(mode not in pred[ad],"duplicate mode")
            pred[ad][mode] = block[c["adapter"]+"/"+name]
    check(not jobs,"missing Z7 run")
    for ad in z6.END:
        check(set(pred[ad])=={*z6.ARMS,"TW"},"arm grid")
        before,after = pred[ad]["TW"],pred[ad]["identity"]
        check(before.keys()==after.keys() and len(before)==1536 and
              all(before[q][k]==after[q][k] for q in before for k in ("first_id","pred","logits","option_order")),
              "identity answer mismatch")
        meta["exact_questions"][ad] = len(before)


def reconstruct(tile,template,idx):
    """Use only selected recipients. Construct donors by grid rolls, without XOR indexing."""
    u = z6.unit(tile[idx].double())
    n = z6.length(tile[idx].double())
    d = template.double()
    mean = d.mean(0,keepdim=True)
    grid = d.view(2,8,2,8,-1)
    sources = dict(reverse=-d[idx],quadrant=grid.roll((1,1),(0,2)).reshape_as(d)[idx],
                   within=grid.roll((4,4),(1,3)).reshape_as(d)[idx],mean=mean,
                   spatial=d[idx]-mean,random=z6.noise(d.shape[1])[idx])
    desired = z6.unit(u+d[idx])
    c = (u*desired).sum(1,keepdim=True)
    s = z6.length(desired-c*u)
    for mode in z6.MODES:
        if mode=="identity":
            z = tile[idx]
        elif mode=="aligned":
            z = (n*desired).float().bfloat16()
        else:
            v = sources[mode]
            t = v-(v*u).sum(1,keepdim=True)*u
            z = (n*(c*u+s*z6.unit(t))).float().bfloat16()
        raw = z.double()
        obs = torch.cat(((z6.unit(raw)*u).sum(1,keepdim=True),z6.length(raw)/n),1)
        yield mode,z,obs.T.numpy(),c.flatten().numpy()


def doses(rows,data,templates,s,preflight):
    x = read(PROBE/"summary.json")
    check(x["operator"]==OPERATOR and x["template"]==s["outputs"]["x.pt"] and
          x["training_summary"]==read(SPEC)["common"]["template_summary_sha256"] and
          x["field_source"]==s["source"] and x["code"]==digest(Path(probe.__file__)),"probe source")
    views = z6.certified_csv(PROBE,PROBE_SHA,"by_view.csv")
    by = {(v["view"],v["mode"]):v for v in views if v["scope"]=="TW64"}
    check(len(by)==384*9,"offline coverage")
    cache = {(v["role"],v["view_id"]):v for v in z6.certified_csv(z6.cache.AUDIT,z6.cache.SUMMARY,"cache.csv")}
    blocked = {v["sha256"] for v in s["inputs"]}
    groups = {v["group"] for v in s["inputs"]}
    for r in rows:
        vid,product = r["view_id"],r["category"]
        check(groups.isdisjoint([r["group_id"],r["support_group_ids"][0]]) and
              blocked.isdisjoint([r["image_sha256"],r["support_sha256s"][0]]),"dev overlap")
        q = z6.cache.features(r,"tile",cache["query",vid])["z"]
        idx = torch.tensor(data["layout"][vid,False][0])
        check(by[vid,"whole"]["signature"]==data["raw"][vid,"whole_content"] and
              by[vid,"identity"]["signature"]==data["raw"][vid,"TW"],"TW or Z3 endpoint")
        for mode,z,obs,goal in reconstruct(q,templates[product],idx):
            v = by[vid,mode]
            sha = z6.z3.rs.signature(z)
            degrees = np.rad2deg(np.arccos(obs[0].clip(-1.,1.))).mean()
            check(v["product"]==product and v["group"]==r["group_id"] and
                  v["reference"]==r["support_view_ids"][0] and v["signature"]==sha and
                  abs(float(v["edit_degrees"])-degrees)<5e-6 and
                  abs(float(v["max_norm_error"])-np.abs(obs[1]-1).max())<1e-9,"offline dose")
            error = None if preflight else max(
                z6.verify(mode,z,obs,data["raw"][vid,mode],data["obs"][vid,mode,ad]) for ad in z6.END)
            target = np.ones_like(goal) if mode=="identity" else goal
            if mode=="aligned":
                actual = obs[0]
            yield dict(view=vid,product=product,mode=mode,sha=sha,cosine=obs[0].mean(),degrees=degrees,
                       intended=target.mean(),max_rounding=np.max(np.abs(target-obs[0])),
                       max_norm_error=np.max(np.abs(obs[1]-1)),max_log_error=error,
                       max_vs_aligned=None if mode=="identity" else np.abs(obs[0]-actual).max())


def paired_z6(rows,old,by,local,draws,seed):
    """Paired aligned Z7 minus aligned Z6. The two angles differ by construction."""
    for ad in z6.END:
        a = z6.responses(rows,old[ad],local)
        b = z6.responses(rows,by[ad],local)
        for subset,items in a.items():
            products,ids,keys,x = zip(*items)
            others,ids2,keys2,y = zip(*b[subset])
            check((products,ids,keys)==(others,ids2,keys2),"cross-arm identity")
            i = z6.ARMS.index("aligned")
            left,right = np.array(x)[:,:,i],np.array(y)[:,:,i]
            delta = right-left
            boot = z6.bootstrap(delta,products,draws,seed)
            for j,key in enumerate(keys[0]):
                lo,hi = (None,None) if boot is None else np.percentile(boot[:,j],[2.5,97.5])
                yield dict(adapter=ad,group=subset,n=len(items),products=len(set(products)),metric=key,
                           z6=left[:,j].mean(),z7=right[:,j].mean(),delta=delta[:,j].mean(),
                           up=int((delta[:,j]>0).sum()),down=int((delta[:,j]<0).sum()),lo=lo,hi=hi)


@torch.no_grad()
def run(paths,out,draws,seed,prior=None):
    check(os.environ.get("CUDA_VISIBLE_DEVICES")=="" and out.resolve().parent==ROOT/"scores" and
          out.name.startswith("context-template-audit-") and not out.exists() and draws>0,"CPU or output")
    check(digest(SPEC)==PLAN and digest(Path(op.__file__))==OPERATOR and tuple(op.MODES)==z6.MODES,
          "Z7 lock")
    spec = read(SPEC)
    templates,s,report = training(spec["common"])
    print("training replay",len(report),flush=True)
    rows,pred,data,history = z6.collect([],history_only=True)
    local = z6.geometry(rows)
    meta = dict(training=s["run"],template=s["outputs"]["x.pt"],
                template_summary=spec["common"]["template_summary_sha256"],probe=PROBE_SHA,
                operator=OPERATOR,plan=PLAN,history=history,runs=[],files=history["files"].copy(),
                exact_questions={},panel=dict(groups=384,k=64,ref_k=16,shot=1),draws=draws,seed=seed,
                script=digest(Path(__file__)),z6_code=digest(Path(z6.__file__)),command=sys.argv,
                preflight=not paths)
    if paths:
        collect(paths,rows,pred,data,meta,s,spec)
    dose = list(doses(rows,data,templates,s,not paths))
    check(len(dose)==3072,"dose coverage")
    tables = dict(templates=report,dose=dose)
    if paths:
        tables.update(z6.summarize(rows,pred,local,draws,seed))
        meta["max_logged_error"] = max(r["max_log_error"] for r in dose)
        if prior:
            oldrows,old,_,previous = z6.collect(prior)
            check(oldrows==rows,"Z6 panel identity")
            tables["versus_z6"] = list(paired_z6(rows,old,pred,local,draws,seed))
            meta["z6"] = previous
    else:
        check(not prior,"preflight uses only historical endpoints")
        # Exercise the endpoint scorer on identical responses without fabricating Z7 estimates.
        mock = {ad:{m:pred[ad]["TW"] for m in z6.ARMS} for ad in z6.END}
        result = z6.summarize(rows,mock,local,64,seed)
        check(all(r["estimate"]==0 for r in result["effects"] if r["term"].startswith("aligned_minus_"))
              and all(v["delta"]==0 for v in paired_z6(rows,mock,mock,local,64,seed)),"identity control")
    z6.save(out,tables,meta)
    print("passed",out,digest(out/"summary.json"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--preflight",action="store_true")
    group.add_argument("--runs",nargs=8,type=Path)
    parser.add_argument("--z6-runs",nargs=8,type=Path)
    parser.add_argument("--out",required=True,type=Path)
    parser.add_argument("--bootstrap",type=int,default=2000)
    parser.add_argument("--seed",type=int,default=20261228)
    a = parser.parse_args()
    run(a.runs,a.out,a.bootstrap,a.seed,a.z6_runs)


if __name__=="__main__":
    main()
