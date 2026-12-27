"""B02, B1a and B2a. Fit-only normal thresholds and dev operating points."""
import argparse
from dataclasses import asdict
import hashlib
import json
import os
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn.functional import normalize

from reference.regions import GLOBAL, descriptors, retrieve, rows, windows
from reference.scores import summarize
from reference.pilot import inputs, fields, means, peak, heatmap, coverage, sync_time

SHIFTS = (1, 2, 4, 7, 8, 10, 11, 13)


def aligned(q,ref):
    """Match inside the 4x6 reference center, with displacement at most one cell."""
    ids = torch.arange(24,device=q.device)
    pos = torch.stack((ids//6,ids%6),-1)
    near = (pos[:,None]-pos).abs().amax(-1) <= 1
    sim = normalize(q.float())@normalize(ref.float()).T
    exact = 1-sim.diagonal()
    best, ix = sim.masked_fill(~near,-torch.inf).max(-1)
    return peak(exact), peak(1-best), ix


def verify(engine, group, bank):
    # Circular permutations are calculated separately within fit and dev.
    for i, data in enumerate(group):
        if time.monotonic() > float(os.environ["IED_STOP_AT"]):
            raise SystemExit(75)
        p, rec = data["p"], data["record"]
        a = rows(rec["windows"][0])
        z = p["visual"]
        feat = torch.cat([means(z).to(z.dtype),z[a]])
        pos = np.r_[GLOBAL,a]
        rec["scores"] = {"b_stop":peak(data["heat"]["b"][a]),
                         "lm_stop":engine.read(p,feat,pos)["score"]}
        rec["read"] = {}
        for rid in range(len(bank["m"])):
            name = "same"+str(rid)
            exact, local, _ = aligned(data["b"][a],bank["b"][rid,a])
            rec["scores"]["b_"+name] = exact
            rec["scores"]["b_"+name+"local"] = local
            normal = bank["m"][rid,a]
            rec["scores"]["lm_"+name] = engine.read(p,torch.cat([feat,normal]),np.r_[pos,a])["score"]
        for shift in (0,*SHIFTS):
            donor = group[(i-shift)%len(group)]
            pair = donor["matched"]
            suffix = "ring" if shift==0 else "swap"+str(shift)
            ref = pair.indices
            exact, local, ix = aligned(data["b"][a],bank["b"][pair.rid,ref])
            rec["scores"]["b_"+suffix] = exact
            rec["scores"]["b_"+suffix+"local"] = local
            rec["read"][suffix] = dict(id=donor["record"]["id"],idx=ix.tolist())
            normal = bank["m"][pair.rid,ref]
            for key, extra in [(suffix,normal),(suffix+"local",normal[ix])]:
                result = engine.read(p,torch.cat([feat,extra]),np.r_[pos,a])
                assert result["k"]==192
                rec["scores"]["lm_"+key] = result["score"]


def search(group, fit, is_fit):
    for i, data in enumerate(group):
        d = data["heat"]
        m,b = [d[k].cpu().numpy() for k in ["m","b"]]
        controls = fit if not is_fit else np.delete(fit,i,axis=0)
        center = controls.mean(0)
        spread = controls.std(0)
        z = (b-center)/(0.5*spread+0.5*np.median(spread)+1.e-6)
        data["maps"] = dict(m=m,b=b,z=z)
    for i, data in enumerate(group):
        rec = data["record"]
        rec["scores"], rec["regions"] = {}, {}
        b = data["heat"]["b"]
        z = torch.from_numpy(data["maps"]["z"])
        rec["scores"].update(b_stop=peak(b),z_stop=peak(z))
        for f, one in data["maps"].items():
            for s, two in {**data["maps"],"swap":group[i-1]["maps"]["b"]}.items():
                w1,w2 = windows(one,two)
                name = f+s
                rec["regions"][name] = [w1,w2]
                for key, heat in [("b",b),("z",z)]:
                    rec["scores"][key+"_"+f] = peak(heat[rows(w1)])
                    rec["scores"][key+"_"+name] = peak(heat[np.r_[rows(w1),rows(w2)]])


@torch.inference_mode()
def main():
    from engine import Engine
    from roles.data import load_rgb
    parser = argparse.ArgumentParser()
    parser.add_argument("product")
    parser.add_argument("test",choices=["search","verify"])
    args = parser.parse_args()
    root,out = Path(os.environ["IED_ROOT"]),Path(os.environ["IED_OUT"])
    path = root/"roles"/"manifest.jsonl"
    refs,dev = inputs(path,args.product,0)
    fit = [r for r in map(json.loads,path.read_text().splitlines())
           if r["role"]=="fit" and r["product"]==args.product]
    fit.sort(key=lambda r:hashlib.sha256(("B01|"+r["id"]).encode()).hexdigest())
    assert all(not r["label"] for r in fit)
    for k in ["id","rgb_sha256","group"]:
        assert len({r[k] for r in fit+dev+refs})==len(fit+dev+refs)
    assert len(fit)==16 and len(dev)>max(SHIFTS)
    t0 = time.monotonic()
    engine = Engine()
    images = [load_rgb(r) for r in refs]
    rgb_bank = np.stack([descriptors(np.asarray(x)) for x in images])
    support = [fields(engine.prepare(x,672,(16,))) for x in images]
    bank = {k:torch.stack([s[k] for s in support]) for k in ("m","b")}
    times = {"setup":sync_time()-t0}
    batches = {}
    with (out/"predictions.jsonl").open("x") as dest:
        for name,group in [("fit",fit),("dev",dev)]:
            t1 = sync_time()
            data = []
            for row in group:
                image = load_rgb(row)
                p = engine.prepare(image,672,(16,))
                q = fields(p)
                heat = {k:heatmap(q[k],bank[k]) for k in q}
                rec = {key:row[key] for key in ["id","label","tiny","role"]}
                item = dict(heat=heat,record=rec)
                if args.test=="verify":
                    # Save only language input state plus averaged features.
                    p.pop("blocks")
                    p.pop("pixels")
                    rec["windows"] = windows(heat["b"].cpu().numpy())
                    match = retrieve(descriptors(np.asarray(image)),rgb_bank,rec["windows"][0])[0]
                    rec["match"] = asdict(match)
                    item.update(b=q["b"],p=p,matched=match)
                data.append(item)
            times[name+"_encode"] = sync_time()-t1
            print(name, len(data), times,flush=True)
            t2 = sync_time()
            if args.test=="verify":
                verify(engine,data,bank)
            else:
                if name=="fit":
                    fit_heat = np.stack([s["heat"]["b"].cpu().numpy() for s in data])
                search(data,fit_heat,name=="fit")
            times[name+"_read"] = sync_time()-t2
            batches[name] = [r["record"] for r in data]
            for rec in batches[name]:
                dest.write(json.dumps(rec,allow_nan=False)+"\n")
            dest.flush()
            del data
    records = batches["dev"]
    summary = summarize(records,dev,batches["fit"])
    summary.update(config=vars(args), references=[r["id"] for r in refs], n_fit=len(fit),
                   dev_only=summarize(records,dev)["arms"], seconds=times,
                   allocated_bytes=torch.cuda.max_memory_allocated())
    if args.test=="search":
        hit = {k:coverage([dict(r,windows=r["regions"][k]) for r in records],dev)
               for k in records[0]["regions"]}
        (out/"coverage.json").write_text(json.dumps(hit))
        summary["coverage"] = {k:dict(first=sum(h["first"]>0 for h in v if h["tiny"]),
                                      extra=sum(h["first"]==0 and h["second"]>0 for h in v if h["tiny"]))
                              for k,v in hit.items()}
    (out/"summary.json").write_text(json.dumps(summary,allow_nan=False,indent=2))
    print(args, times)


if __name__=="__main__":
    main()
