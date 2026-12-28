"""DScale6b. Partition paired budget changes by the 64-token outcomes of both routes."""
import argparse
from collections import Counter, defaultdict
from pathlib import Path
import sys

import numpy as np

from . import scale_deployment as sd
from .dispatch import new, read
from .fit_choice import DRAWS, SEED, ci, save
from .fit_plot import table
from .locks import ROOT, digest
from .score import bootstrap
from .score_io import check

PLAN = "6bfa34b60b6fe48a17a30ad651e46767acdb10cffd506a040f48ca0aaf030984"
FIELDS = (("singles","visible"),("joint_strict","visible"),("vis_alarm","visible"),
          ("vis_alarm","normal"),("vis_alarm","invisible"))
STATES = ("neither","div","wide","both")


def unpack(rows,modes):
    cells = defaultdict(dict)
    identity = {}
    for r in rows:
        gid = r["group_id"]
        label = r["panel"],r["product"],r["visibility"]
        check(gid and label[0] in ("dev1","dev2") and identity.setdefault(gid,label)==label,
              "cross-endpoint object identity")
        a,m,t,k = r["arch"],r["mode"],int(r["step"]),int(r["k"])
        check(a in sd.NETS and m in modes and sd.step(m)==t and k in (16,64),"endpoint")
        by = cells[a,m,k]
        check(gid not in by,"duplicate object")
        for route in ("wide","div"):
            for metric in ("singles","vis_alarm","joint_strict"):
                allowed = ("",) if metric=="joint_strict" and label[2]!="visible" else ("0","1")
                check(r[route+"_"+metric] in allowed,"case field")
        by[gid] = r
    check(set(cells)=={(a,m,k) for a in sd.NETS for m in modes for k in (16,64)}
          and all(set(book)==set(identity) for book in cells.values()),"incomplete matching")
    expected = {(p,s):n for p in ("dev1","dev2") for s,n in (("visible",96),("normal",48),("invisible",48))}
    check(Counter((p,s) for p,_,s in identity.values())==expected,"panel size")
    return identity,cells


def split(w,d,u,v):
    """64 wide, 64 DIV, 16 wide, 16 DIV, all aligned by object."""
    check(w.ndim==1 and len(w)>0 and all(x.shape==w.shape and np.isin(x,[0,1]).all()
          for x in (w,d,u,v)),"binary budget pairs")
    w,d,u,v = (x.astype(np.int8) for x in (w,d,u,v))
    ix = 2*w+d
    groups = []
    contrib = {}
    for j,name in enumerate(STATES):
        flag = ix==j
        up = int(np.sum((u>v)&flag))
        down = int(np.sum((u<v)&flag))
        groups.append(dict(state64=name,n64=int(flag.sum()),wide16=int(u[flag].sum()),
                           div16=int(v[flag].sum()),wide_only16=up,div_only16=down,net=up-down))
        contrib["from_"+name] = (u-v)*flag
    check(sum(r["n64"] for r in groups)==len(w) and np.array_equal(sum(contrib.values()),u-v),"partition")
    pair = {}
    for route,high,low in (("wide",w,u),("div",d,v)):
        inc,dec = int(np.sum(low>high)),int(np.sum(low<high))
        check(inc-dec==int(low.sum()-high.sum()),"transition")
        pair.update({route+"_64":int(high.sum()),route+"_16":int(low.sum()),
                     route+"_up":inc,route+"_down":dec})
    gap = (u-v)-(w-d)
    check(int(gap.sum())==pair["wide_up"]-pair["wide_down"]-pair["div_up"]+pair["div_down"],
          "budget contrast")
    return groups,pair,dict(gap64=w-d,gap16=u-v,shift=gap,wide=u-w,div=v-d,**contrib)


def analyze(identity,cells,modes,effects):
    old = {}
    for r in effects:
        if not r["reference"] and r["effect"] in ("gap","change") and (r["metric"],r["subset"]) in FIELDS:
            key = (r["panel"],r["arch"],r["metric"],r["subset"],r["policy"],r["control"],int(r["k"]))
            check(key not in old,"duplicate parent")
            old[key]=r
    partitions,pairs,comparisons = [],[],[]
    used = set()
    for panel in ("pooled","dev1","dev2"):
        for metric,subset in FIELDS:
            ids = sorted(g for g,(p,c,s) in identity.items() if s==subset and (panel=="pooled" or panel==p))
            cats = np.array([identity[g][1] for g in ids])
            for arch in sd.NETS:
                meta = dict(panel=panel,arch=arch,metric=metric,subset=subset,n=len(ids),
                            products=len(set(cats)),draws=DRAWS)
                all_values = {}
                for m in modes:
                    def x(k,r):
                        book = cells[arch,m,k]
                        return np.array([int(book[g][r+"_"+metric]) for g in ids])
                    blocks,pair,vals = split(x(64,"wide"),x(64,"div"),x(16,"wide"),x(16,"div"))
                    all_values[m]=vals
                    partitions.extend(dict(**meta,mode=m,step=sd.step(m),**block) for block in blocks)
                    pairs.append(dict(**meta,mode=m,step=sd.step(m),**pair))
                items = []
                for m,v in all_values.items():
                    for ctrl in ("",*sd.controls(m)):
                        for name,z in v.items():
                            diff = z-(all_values[ctrl][name] if ctrl else 0)
                            items.append((m,ctrl,name,diff))
                samples = bootstrap(np.column_stack([it[-1] for it in items]),cats,DRAWS,SEED)
                for (m,ctrl,name,z),s in zip(items,samples.T,strict=True):
                    point = float(z.mean())
                    lo,hi = ci(s)
                    if name in ("gap64","gap16"):
                        key = (panel,arch,metric,subset,m,ctrl,int(name[-2:]))
                        r = old[key]
                        check(all(abs(float(r[k])-q)<1e-10 for k,q in (("delta",point),("lo",lo),("hi",hi)))
                              and int(r["n"])==len(ids) and int(r["products"])==len(set(cats))
                              and int(r["draws"])==DRAWS,"parent replay")
                        used.add(key)
                    comparisons.append(dict(**meta,mode=m,step=sd.step(m),control=ctrl,effect=name,
                                            net=int(z.sum()),delta=point,lo=lo,hi=hi))
    check(used==old.keys(),"extra parent comparison")
    return dict(partitions=partitions,transitions=pairs,effects=comparisons),len(used)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--d6",type=Path,required=True)
    p.add_argument("--sha256",required=True)
    p.add_argument("--out",type=Path,required=True)
    args=p.parse_args()
    d=args.out
    check(d.parent==ROOT/"scores" and d.resolve()==d and not d.exists() and not d.is_symlink(),"fresh output")
    check(digest(ROOT/"scores/dscale6b-prereg/BUDGET-CARRY.md")==PLAN,"preregistration")
    src=args.d6/"summary.json"
    check(digest(src)==args.sha256,"DScale6 receipt")
    log=read(src)
    check(log["preregistration"]==sd.PLAN and log["a6c_sha256"]==sd.RECEIPT and log["groups"]==384
          and log["bootstrap"]==DRAWS and log["seed"]==SEED,"source protocol")
    modes=sd.policies(log["part"],score=True)
    identity,cells=unpack(table(args.d6,"cases"),modes)
    data,replayed=analyze(identity,cells,modes,table(args.d6,"effects"))
    d.mkdir()
    for name,values in data.items():
        save(d,name,values)
    modules = {name:digest(Path(__file__).with_name(name+".py")) for name in (
        "budget_carry","scale_deployment","fit_plot","score","score_io","fit_choice","dispatch","locks")}
    new(d/"summary.json",dict(d6=str(args.d6),d6_sha256=args.sha256,part=log["part"],source=modules,
        parent_replay=replayed,preregistration=PLAN,command=[sys.executable,"-B","-m","lt.budget_carry",*sys.argv[1:]],
        bootstrap=DRAWS,seed=SEED,numpy=np.__version__,python=sys.version,
        outputs={f.name:digest(f) for f in d.iterdir()}))
    print(d,replayed,digest(d/"summary.json"))


if __name__=="__main__":
    main()
