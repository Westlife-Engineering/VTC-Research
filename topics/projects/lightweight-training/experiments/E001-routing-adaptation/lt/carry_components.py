"""DScale6c. Post-hoc, within-checkpoint loss components on paired design objects."""
import argparse
import csv
import hashlib
import io
import os
from pathlib import Path
import sys

import numpy as np

from . import budget_carry as bc
from .dispatch import new, read
from .fit_choice import DRAWS, SEED, ci, save
from .locks import ROOT, digest
from .score import bootstrap
from .score_io import check

D6 = ROOT/"scores/dscale6-20261228T124740Z-586f94a2-9b7c-490f-947d-72ed43ed1cb3"
D6B = ROOT/"scores/dscale6b-20261228T125118Z-370851af-bd55-4e2f-8ca7-3d0a8860545b"
SHA6 = "c16e3de50bc3efe29cd4ddac4dc976f3437e76acd392f5df7fda650e41eea177"
SHA6B = "f7034ea5c9edda2633f8cd0f299262fa4f0db97e23226f289a1f892dd2b25201"
ROUTES = ("wide", "div")
PANELS = ("pooled", "dev1", "dev2")


def inputs():
    check(digest(D6/"summary.json")==SHA6 and digest(D6B/"summary.json")==SHA6B, "parent receipt")
    s, b = read(D6/"summary.json"), read(D6B/"summary.json")
    check(b["d6"]==str(D6) and b["d6_sha256"]==SHA6 and b["part"] is s["part"] is None
          and (s["bootstrap"],s["seed"])==(b["bootstrap"],b["seed"])==(DRAWS,SEED),
          "parent pairing")
    check(len(s["arms"])==88 and all(a["kr"]==[16] and a["k"]==a["kq"]
          and a["invalid"]==a["greedy_conflicts"]==0 for a in s["arms"]), "budget or response")
    modules = {name:digest(Path(__file__).with_name(name+".py")) for name in
               ("carry_components","budget_carry","fit_choice","score","score_io","network_rank",
                "fit_deployment","scale_deployment","dispatch","locks")}
    for name,sha in modules.items():
        if name!="carry_components":
            check(sha=={**s["source"],**b["source"]}[name], "parent module "+name)
    check(digest(D6/"cases.csv")==s["outputs"]["cases.csv"], "cases hash")
    modes = bc.sd.policies()
    with (D6/"cases.csv").open() as stream:
        identity,cells = bc.unpack(csv.DictReader(stream),modes)
    for book in cells.values():
        for gid,r in book.items():
            check(gid.split("/")[0]==r["product"] and all(
                r[a+"_singles"]=="0" or (r[a+"_vis_alarm"]=="1")==(r["visibility"]=="visible")
                for a in ROUTES), "product or alarm inconsistent with hit")
    return identity,cells,modes,modules,s["outputs"]["cases.csv"],b["outputs"]["partitions.csv"]


def components(hit, alarm, strict):
    """All arrays are [object, route], including correct actual answers with non-strict ties."""
    check(hit.ndim==2 and hit.shape[1]==2 and all(
        x.shape==hit.shape and np.isin(x,(0,1)).all() for x in (hit,alarm,strict)), "binary pairs")
    hit,alarm,strict = (x.astype(bool) for x in (hit,alarm,strict))
    check(not (hit & ~alarm).any(), "visible hit without alarm")
    miss = ~alarm
    fail = ~hit & alarm & ~strict
    residual = ~hit & alarm & strict
    miss_strict,hit_nonstrict = miss & strict,hit & ~strict
    check(np.all(hit.astype(int)+miss+fail+residual==1), "loss partition")
    check(np.array_equal(strict, hit.astype(int)-hit_nonstrict+miss_strict+residual), "strict reconstruction")
    return dict(retained=hit,no_alarm=miss,alarm_nonstrict_loss=fail,alarm_strict_loss=residual,
                no_alarm_strict=miss_strict,retained_nonstrict=hit_nonstrict,strict16=strict)


def paired(meta, cohort, products, values):
    """Each column is a wide-minus-DIV difference for the same eligible products."""
    z = np.stack(list(values.values()),axis=2).astype(int)
    diff = z[:,0]-z[:,1]
    samples = bootstrap(diff,products,DRAWS,SEED)
    check(samples is not None and len(products)==len(z), "insufficient paired products")
    for j,metric in enumerate(values):
        lo,hi = ci(samples[:,j])
        yield dict(**meta,cohort=cohort,n=len(products),products=len(set(products)),metric=metric,
                   wide=int(z[:,0,j].sum()),div=int(z[:,1,j].sum()),
                   wide_only=int((diff[:,j]>0).sum()),div_only=int((diff[:,j]<0).sum()),
                   net=int(diff[:,j].sum()),delta=float(diff[:,j].mean()),lo=lo,hi=hi)


def analyze(identity,cells,modes):
    rows,partitions,details = [],[],[]
    for panel in PANELS:
        for metric,subset in bc.FIELDS:
            ids = sorted(g for g,(p,_,s) in identity.items() if s==subset and (panel=="pooled" or p==panel))
            products = np.array([identity[g][1] for g in ids])
            for arch in bc.sd.NETS:
                for mode in modes:
                    step = bc.sd.step(mode)
                    meta = dict(panel=panel,arch=arch,mode=mode,step=step)
                    def pair(k,field):
                        book = cells[arch,mode,k]
                        return np.array([[int(book[g][r+"_"+field]) for r in ROUTES] for g in ids])
                    high,low = pair(64,metric),pair(16,metric)
                    groups,_,_ = bc.split(*high.T,*low.T)
                    header = dict(panel=panel,arch=arch,metric=metric,subset=subset,n=len(ids),
                                  products=len(set(products)),draws=DRAWS,mode=mode,step=step)
                    partitions.extend(dict(**header,**group) for group in groups)
                    if subset!="visible":
                        rows.extend(paired(meta,subset,products,dict(fp64=high,fp16=low)))
                    elif metric=="singles":
                        keep = high.all(axis=1)
                        idx = np.flatnonzero(keep)
                        strict = pair(64,"joint_strict")[keep]
                        items = components(low[keep],pair(16,"vis_alarm")[keep],pair(16,"joint_strict")[keep])
                        group = groups[-1]
                        check(group["state64"]=="both" and group["n64"]==len(idx)
                              and list(items["retained"].sum(0))==[group["wide16"],group["div16"]],
                              "both-64 reconstruction")
                        rows.extend(paired(meta,"S",products[keep],dict(**items,strict64=strict)))
                        t = strict.all(axis=1)
                        rows.extend(paired(meta,"T",products[keep][t],dict(strict_retained=items["strict16"][t])))
                        if panel=="pooled":
                            for i,j in enumerate(idx):
                                gid = ids[j]
                                details.append(dict(**{**meta,"panel":identity[gid][0]},group_id=gid,
                                    product=products[j],in_T=int(t[i]),**{r+"_"+name:int(x[i,h])
                                    for name,x in dict(**items,strict64=strict).items() for h,r in enumerate(ROUTES)}))
    # Match the frozen DScale6b table byte for byte without opening its CSV.
    buf = io.StringIO()
    writer = csv.DictWriter(buf,fieldnames=list(partitions[0]),lineterminator="\n")
    writer.writeheader()
    writer.writerows(partitions)
    return rows,details,hashlib.sha256(buf.getvalue().encode()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,required=True)
    d = parser.parse_args().out
    check(os.environ.get("CUDA_VISIBLE_DEVICES")=="" and os.sched_getaffinity(0)<={48,49}, "CPU only")
    check(d.parent.parent==ROOT/"scores" and d.resolve()==d and d.name=="result" and
          not d.exists() and not d.is_symlink(), "fresh score output")
    identity,cells,modes,source,cases,parent = inputs()
    rows,details,replayed = analyze(identity,cells,modes)
    check(parent==replayed, "DScale6b partition mismatch")
    check(len(rows)==22*3*13 and len(details)==len({(r["arch"],r["mode"],r["group_id"]) for r in details}),
          "coverage")
    d.mkdir()
    save(d,"components",rows)
    save(d,"carry_components",[r for r in rows if r["panel"]=="pooled"])
    save(d,"objects",details)
    new(d/"summary.json",dict(d6=str(D6),d6_sha256=SHA6,d6b=str(D6B),d6b_sha256=SHA6B,
        cases_sha256=cases,partitions_replayed=replayed,source=source,bootstrap=DRAWS,seed=SEED,
        python=sys.version,numpy=np.__version__,cpu=sorted(os.sched_getaffinity(0)),groups=len(identity),
        command=[sys.executable,"-B","-m","lt.carry_components",*sys.argv[1:]],
        outputs={p.name:digest(p) for p in d.iterdir()}))
    print(d,len(rows),len(details),digest(d/"summary.json"))


if __name__=="__main__":
    main()
