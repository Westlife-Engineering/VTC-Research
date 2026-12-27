"""D102o. Finite-sample oracle for per-product strict AND rules, A only."""
from __future__ import annotations

from collections import defaultdict
import csv
import os
from pathlib import Path
import sys

import numpy as np

from oracle_core import _frontier, combine
from paired import check, write


P = "P61-160510"
SECOND = ("AP192", "uniform", "ag", "Full", P, "merger-only")
PAIRS = [(x,y) for x in ("d16","d8d16") for y in SECOND] + [("d8","d16")]
MODES = ("strict","cap")
FILES = ["summary.json","compact.csv","fronts.csv","witnesses.csv"]


def config(name="D102o"):
    return dict(name=name, kind="analysis", program="rectangle_bound.py",
                decision="records/R102o.md", parents=["D95","D96"], pred=[],
                samples=["A","calibration"], pairs=[list(z) for z in PAIRS], modes=list(MODES),
                code=["action_matrix.py","paired.py","oracle_core.py","test_rectangle_bound.py"],
                outputs=FILES, reserve_bytes=100_000_000)


def _suffix(x, y, nx, ny):
    """Ranks start at 1. Cell i,j counts x > i and y > j, including 0 sentinels."""
    out = np.zeros((nx+1,ny+1), dtype=np.int32)
    np.add.at(out,(x-1,y-1),1)
    rev = out[::-1,::-1]
    for axis in (1,0):
        np.cumsum(rev,axis=axis,dtype=np.int32,out=rev)
    return out


def strict_path(suffix, k):
    """All grid cells where > counts fit the cap and >= counts exceed it."""
    lo = np.count_nonzero(suffix > k,axis=1)
    hi = np.r_[lo[0],lo[:-1]]
    length = np.where(hi>0,hi-lo+1,0)
    i = np.repeat(np.arange(len(lo)),length)
    j = lo[i] + np.arange(len(i)) - (np.cumsum(length)-length)[i]
    check(0<len(i)<=sum(suffix.shape)-1 and (suffix[i,j]<=k).all()
          and (suffix[np.maximum(0,i-1),np.maximum(0,j-1)]>k).all(), "rank boundary")
    return i,j


def _axis(values, i):
    # 'below' is the symbolic real minimum minus one. No float subtraction.
    return float(values[i-1]).hex() if i else "below:"+float(values[0]).hex()


def _compare(data, value):
    if value.startswith("below:"):
        check(float.fromhex(value[6:]) == data.min(), "below sentinel")
        return np.ones(len(data),bool), np.ones(len(data),bool)
    t = float.fromhex(value)
    check((data==t).any(), "not an observed threshold")
    return data>t, data>=t


def rectangles(cal, query, labels, tiny):
    """Return exact local Pareto vectors and threshold witnesses in both modes."""
    for a in (cal,query):
        check(a.ndim==2 and a.shape[1]==2 and np.isfinite(a).all() and a.dtype==np.float64,
              "expected finite float64 score pairs")
    n = len(cal)
    check(n>0 and n+len(query)<2**31 and labels.dtype==tiny.dtype==np.bool_
          and labels.shape==tiny.shape==(len(query),) and not (tiny & ~labels).any(),
          "calibration size or labels")
    all_xy = np.concatenate([cal,query])
    xv,x = np.unique(all_xy[:,0],return_inverse=True)
    yv,y = np.unique(all_xy[:,1],return_inverse=True)
    x,y = x+1,y+1
    k = n//20
    suffix = _suffix(x[:n],y[:n],len(xv),len(yv))
    i,j = strict_path(suffix,k)

    # Within each query-equivalent interval, its right endpoint minimizes
    # the number of strict calibration alarms. Sufficient for 'cap' only.
    qx,rx = np.unique(x[n:],return_inverse=True)
    qy,ry = np.unique(y[n:],return_inverse=True)
    last_x = np.r_[qx-1,len(xv)]
    last_y = np.r_[qy-1,len(yv)]
    a,b = np.nonzero(suffix[np.ix_(last_x,last_y)] <= k)
    del suffix
    rx,ry = rx+1,ry+1
    stats = [_suffix(rx[mask],ry[mask],len(qx),len(qy)) for mask in (~labels,labels,tiny)]

    def candidates(ix,iy,ixq,iyq):
        counts = np.column_stack([s[ixq,iyq] for s in stats])
        # Keep a deterministic first threshold witness for each count triple.
        _,ids = np.unique(counts,axis=0,return_index=True)
        return _frontier((int(counts[h,0]),int(counts[h,1]),int(counts[h,2]),
                          _axis(xv,ix[h])+"|"+_axis(yv,iy[h])) for h in ids)

    strict = candidates(i,j,np.searchsorted(qx,i,side="right"),np.searchsorted(qy,j,side="right"))
    cap = candidates(last_x[a],last_y[b],a,b)
    check(cap[0][0]==0 and all(any(f<=u and p>=v and t>=w for f,p,t,_ in cap)
          for u,v,w,_ in strict), "cap must dominate strict")
    return {"strict":strict, "cap":cap}


def certify(cal, query, labels, tiny, point, mode):
    """Re-evaluate the chosen thresholds directly, outside the suffix algorithm."""
    f,p,t,w = point
    tx,ty = w.split("|")
    xy = np.concatenate([cal,query])
    x,gx = _compare(xy[:,0],tx)
    y,gy = _compare(xy[:,1],ty)
    alarm = x & y
    n = len(cal)
    strict, inclusive = int(alarm[:n].sum()), int((gx[:n]&gy[:n]).sum())
    check(mode in MODES and strict<=n//20 and (mode=="cap" or inclusive>n//20),
          "calibration witness")
    check((f,p,t)==tuple(int(alarm[n:][mask].sum()) for mask in (~labels,labels,tiny)),
          "query witness")
    stop = ~x[n:]
    return dict(x_threshold=tx,y_threshold=ty,cal_n=n,cal_cap=n//20,
                cal_strict=strict,cal_inclusive=inclusive,cal_x_stop=int((~x[:n]).sum()),
                n=len(query),normal=int((~labels).sum()),positive=int(labels.sum()),tiny=int(tiny.sum()),
                fp=f,tp=p,tiny_tp=t,x_stop=int(stop.sum()),stop_positive=int((stop&labels).sum()),
                stop_tiny=int((stop&tiny).sum()))


def joint(products, limits):
    """All FP-admissible non-dominated vectors. Fall back to min-FP if none fit."""
    fmax,pmin,tmin = limits
    check(products and all(products.values()), "missing product")
    minimum = sum(min(v[0] for v in points) for points in products.values())
    if minimum>fmax:
        # With this cap the only possible totals attain the minimum FP.
        products = {k:[r for r in v if r[0]==min(q[0] for q in v)] for k,v in products.items()}
    front = combine(products,max(fmax,minimum))
    eligible = [r for r in front if r[0]<=fmax and r[1]>=pmin]
    if eligible:
        best = max(eligible,key=lambda r:(r[2],r[1],-r[0]))
        reason = "pass" if best[2]>=tmin else "tiny_shortfall"
    else:
        best = max(front,key=lambda r:(r[1],r[2],-r[0]))
        reason = "fp_floor" if minimum>fmax else "tp_shortfall"
    return best,front,dict(feasible=int(reason=="pass"),status=reason,min_fp=minimum,
                           max_tp_at_cap=max((r[1] for r in front if r[0]<=fmax),default=None))


def report(first, second, db, local, samples, limits, tables):
    for mode in MODES:
        meta = dict(dataset=db,first=first,second=second,mode=mode)
        opts = {b:arms[mode] for b,arms in local.items()}
        best,front,info = joint(opts,limits)
        certificate = []
        for b,w in best[3].items():
            pt, = [r for r in opts[b] if r[3]==w]
            item = certify(*samples[b],pt,mode)
            certificate.append(item)
            tables["witnesses"].append(dict(**meta,product=b,**item))
        totals = {k:sum(r[k] for r in certificate) for k in
                  ("normal","positive","tiny","fp","tp","tiny_tp","n","x_stop","stop_positive",
                   "stop_tiny","cal_n","cal_x_stop","cal_strict")}
        check(tuple(totals[k] for k in ("fp","tp","tiny_tp"))==best[:3],"joint witness totals")
        tables["compact"].append(dict(**meta,max_fp=limits[0],min_tp=limits[1],min_tiny=limits[2],
            **info,**totals,x_stop_fraction=totals["x_stop"]/totals["n"],
            y_needed=totals["n"]-totals["x_stop"],front_size=len(front)))
        for f,p,t,_ in front:
            tables["fronts"].append(dict(**meta,fp=f,tp=p,tiny_tp=t,chosen=int((f,p,t)==best[:3]),
                                         within_cap=int(f<=limits[0])))


def load(st, am, state):
    check(__debug__ and state["config"]==config(state["name"])
          and os.environ.get("CUDA_VISIBLE_DEVICES")=="", "CPU study contract")
    check(state["samples"]=={k:st.sha(st.manifest(k)) for k in ("A","calibration")}, "manifest drift")
    for i,tag in enumerate(("D95","D96")):
        root,prev,status,_ = st.info(tag)
        check(root.name==state["parents"][i] and status["receipt"]==state["receipts"][tag]
              and all(prev["samples"][k]==v for k,v in state["samples"].items())
              and all(prev["code"][k]==state["code"][k] for k in ("paired.py","action_matrix.py")),
              "parent drift")
        if tag=="D95":
            check(prev["code"]["oracle_core.py"]==state["code"]["oracle_core.py"], "oracle version")
        else:
            check(prev["receipts"]["D95"]==state["receipts"]["D95"], "D96 D95 lineage")
    paths = dict(matrix=st.path_for("D95","out/matrix.npz"),scores=st.path_for("D96","out/scores.npz"))
    rows,data=am.reload()
    with np.load(paths["scores"],allow_pickle=False) as z:
        cols = list(z["scorers"])
        matrix = z["readings"]
        check(np.array_equal(z["ids"],data["ids"]) and len(cols)==len(set(cols))
              and matrix.shape==(len(rows),len(cols)) and np.isfinite(matrix).all(), "D96 scores")
    d96 = {k:matrix[:,j] for j,k in enumerate(cols)}
    values = {k:data["scores"][:,am.INDEX[k]] for k in SECOND}
    for name in ("uniform","Full",P):
        check(np.array_equal(values[name],d96[name]), "D96 shared arm")
    for j,name in enumerate(("PKB_p","PKB_m")):
        check(am.CUES[j]==name and np.array_equal(data["cues"][:,j],d96[name]), "D96 shared cue")
    values.update({a:d96[a] for a in ("d8","d16","d8d16")})
    return rows,values,{k:st.sha(v) for k,v in paths.items()}


def main(path):
    import action_matrix as am
    import study as st
    state = st.get(path)
    rows,values,inputs = load(st,am,state)
    groups = list(am.grouped(rows))
    tables = defaultdict(list)
    for first,second in PAIRS:
        for d in am.DS:
            p61 = [0,0,0]
            den = [0,0,0]
            local,samples = {},{}
            for ds,b,ai,ci in groups:
                if d!=ds:
                    continue
                st.check_stop()
                y = np.array([rows[i]["label"] for i in ai],bool)
                tiny = np.array([rows[i]["tiny"] for i in ai],bool)
                def scores(ix):
                    return np.column_stack((values[first][ix],values[second][ix]))
                sample = scores(ci),scores(ai),y,tiny
                local[b] = rectangles(*sample)
                samples[b] = sample
                actual = am.count(values[P][ai]>am.cut(values[P][ci]),y,tiny)
                for j,n in enumerate(am.count(np.ones(len(ai),bool),y,tiny)):
                    den[j] += n
                    p61[j] += actual[j]
            check(tuple(den)==am.COUNTS[d], "denominators")
            limits = (p61[0]+den[0]//100,p61[1]-den[1]//50,p61[2]-den[2]//50)
            report(first,second,d,local,samples,limits,tables)
    both = {}
    for mode in MODES:
        both[mode] = []
        for a,b in PAIRS:
            pair = [r for r in tables["compact"] if (r["mode"],r["first"],r["second"])==(mode,a,b)]
            check(len(pair)==len(am.DS), "incomplete comparison")
            if all(r["feasible"] for r in pair):
                both[mode].append([a,b])
    out = path.parent/"out"
    out.mkdir()
    for name,records in tables.items():
        with (out/(name+".csv")).open("x", newline="") as f:
            wr=csv.DictWriter(f,list(records[0]),lineterminator="\n")
            wr.writeheader()
            wr.writerows(records)
    write(out/"summary.json",dict(split="A",diagnostic_only=True,both_pass=both,
          parents=state["parents"],receipts=state["receipts"],samples=state["samples"],inputs=inputs,
          tables={k:len(v) for k,v in tables.items()},outputs={f.name:st.sha(f) for f in sorted(out.iterdir())}))
    check({f.name for f in out.iterdir()}==set(FILES), "output contract")
    print("both",both,"rows",{k:len(v) for k,v in tables.items()})


if __name__=="__main__":
    main(Path(sys.argv[1]))
