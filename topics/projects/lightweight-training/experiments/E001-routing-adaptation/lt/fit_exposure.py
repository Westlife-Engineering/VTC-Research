"""A6f. Pair the larger exposure pool against repeating warm on the locked recheck."""
import argparse
from pathlib import Path
import sys
import time

import numpy as np

from . import fit_choice as fc, fit_recall as fr
from .locks import ROOT, digest
from .records import new
from .score_io import check

OUTCOMES = ("missed", "attribute_null_or_invalid", "concrete_wrong", "correct")


def errors(data, pos):
    """First failed condition in a descriptive partition, ignoring unobserved answers."""
    alarm, kind, loc, won = (np.asarray(data[k][pos], bool)
                             for k in ("vis_alarm", "type_alarm", "loc_alarm", "singles"))
    check(not (won & ~(alarm & kind & loc)).any(), "impossible visible win")
    return np.select([~alarm, ~(kind & loc), ~won], [0, 1, 2], default=3)


def transitions(before, after):
    check(before.shape == after.shape and before.ndim == 1 and
          all(np.isin(x, range(len(OUTCOMES))).all() for x in (before,after)),
          "invalid transition")
    counts = np.zeros((4,4), dtype=int)
    np.add.at(counts, (before,after), 1)
    check(counts.sum() == len(before) and counts[:3,3].sum()-counts[3,:3].sum()
          == int((after==3).sum())-int((before==3).sum()), "unbalanced gain")
    for i, name in enumerate(OUTCOMES):
        for j, target in enumerate(OUTCOMES):
            yield dict(before_error=name, after_error=target, count=counts[i,j])


def statistics(y, data, w):
    result = {}
    for subset in ("all", "visible", "normal", "invisible"):
        idx = np.ones(len(y), dtype=bool) if subset == "all" else y==subset
        weights = w[:,idx]
        fields = ["ce","vis_ce","type_ce","loc_ce","brier","hit","singles"]
        if subset == "visible":
            fields += ["type_hit","loc_hit","type_strict","loc_strict","joint_strict"]
        for name in fields:
            vals = data[name][idx].astype(float)
            check(len(vals)>0 and np.isfinite(vals).all(), "nonfinite input")
            reps = fr.ratio(weights@vals, weights.sum(1))
            binary = name.endswith(("_hit", "_strict")) or name=="singles"
            result[subset,"raw",None,name] = (reps,vals if binary else None)
    _, operating = fr.estimate(y,data,w)
    for (mode,pct,name), pair in operating.items():
        if pct not in (None,10) or mode=="margin0":
            continue
        subset = {"normal_fpr":"normal", "invisible_fpr":"invisible",
                  "recall":"visible", "triplet":"visible"}.get(name,"all")
        result[subset,mode,pct,name] = pair
    return result


def effects(keys, stats):
    """First give within-architecture changes, then their differences from MLP-512."""
    changes = {}
    for a, (b,t) in keys.items():
        check(stats[b].keys()==stats[t].keys(), "asymmetric metrics")
        changes[a] = {k:(pair[0]-stats[b][k][0],None) for k,pair in stats[t].items()}
    for a, (b,t) in keys.items():
        for interaction in (False,True):
            if interaction and a=="m512":
                continue
            left,right = (changes["m512"],changes[a]) if interaction else (stats[b],stats[t])
            for k in left:
                before,x = left[k]
                after,z = right[k]
                diff = after-before
                lo,hi,n = fr.interval(diff)
                up=down=None
                if x is not None:
                    check(z is not None and x.shape==z.shape, "transition mismatch")
                    up,down = int((z>x).sum()),int((z<x).sum())
                    check(np.isclose(diff[0],(up-down)/len(x)), "transition balance")
                yield dict(arch=a, contrast="relative_to_m512" if interaction else "original_minus_repeat",
                           repeat_step=b[2], original_step=t[2],
                           ref_repeat_step=keys["m512"][0][2] if interaction else None,
                           ref_original_step=keys["m512"][1][2] if interaction else None,
                           subset=k[0], mode=k[1], target_pct=k[2], metric=k[3], before=before[0],
                           after=after[0], delta=diff[0],lo=lo,hi=hi,draws=n,up=up,down=down)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    for flag in ("--choice","--recheck","--out"):
        ap.add_argument(flag,type=Path,required=True)
    args=ap.parse_args()
    started=time.monotonic()
    chosen,keys,sources=fr.frozen(args.choice,args.recheck)
    d=args.out
    check(d.parent==ROOT/"scores" and not d.exists(),"fresh output directory")
    rows,h=fc.manifest(fr.PANEL)
    check(h==fr.LOCK[fr.PANEL],"wrong sample")
    y=np.array([r["visibility"] for r in rows])
    w=fr.product_counts([r["category"] for r in rows])
    policies={p:{a:tuple(fc.key(a,m,384 if p=="384" else chosen[a,m])
                           for m in ("repeat","original")) for a in fc.ARCHES}
              for p in ("384","selected")}
    needed={k for cells in policies.values() for b,t in cells.values() for k in (b,t)}
    check(needed <= set(keys),"unavailable endpoints")
    by_error,stats,locks,trace={},{},{},[]
    for k,src in zip(keys,sources,strict=True):
        if k not in needed:
            continue
        data,meta=fc.parse(ROOT/"runs"/src["run"],"recheck",*k,locks,args.choice)
        check({q:str(v) for q,v in meta.items()}==src,"source changed")
        stats[k]=statistics(y,data[fr.PANEL],w)
        by_error[k]=errors(data[fr.PANEL],y=="visible")
        trace.append(src)
    answers,exchanges=[],[]
    for policy,pairs in policies.items():
        answers.extend(dict(policy=policy,**r) for r in effects(pairs,stats))
        for a,(b,t) in pairs.items():
            exchanges.extend(dict(policy=policy,arch=a,repeat_step=b[2],original_step=t[2],**r)
                             for r in transitions(by_error[b],by_error[t]))
    d.mkdir()
    for name, table in (("effects",answers), ("transitions",exchanges), ("sources",trace)):
        fc.save(d,name,table)
    new(d/"summary.json",dict(stage="A6f",version=fc.VERSION,command=sys.orig_argv,
        choice=digest(args.choice),recheck=digest(args.recheck),panel=h,seed=fc.SEED,draws=fc.DRAWS,
        elapsed=time.monotonic()-started,python=sys.version,numpy=np.__version__,
        modules={n:digest(Path(__file__).with_name(n+".py"))
                 for n in ("fit_exposure","fit_recall","fit_probe","fit_read","fit_choice")},
        outputs={p.name:digest(p) for p in sorted(d.glob("*.csv"))}))
    print(d,digest(d/"summary.json"))


if __name__=="__main__":
    main()
