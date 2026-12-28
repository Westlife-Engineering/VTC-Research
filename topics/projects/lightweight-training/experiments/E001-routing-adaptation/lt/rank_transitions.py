"""Post hoc diagnostics of wide 64→16, with actual first tokens separated from logits."""
import argparse
from collections import Counter, defaultdict
import csv
import os
from pathlib import Path
import sys

import numpy as np

from . import rank_calibration as rc
from .score_io import check
from .control_score import read, digest

PRIOR = {
    "Q1": ("rank-calibration-Q1-20261228T041130Z-gpu41-7b7297c0-bae9-40ef-ab59-2bb7113ae2c9",
           "e78ae96c2b92637a16086f33cda1cc9b1ce7e1eb9aebd6a8e49486651821b63e", ("map","c1w")),
    "Q3b": ("rank-calibration-Q3b-20261228T042102Z-gpu41-3b762470-43d0-409f-ae02-a29f0302f6c1",
            "89490bf61261ea95044f0fa32b05556b0dbeb1dfc0770abe960bc71de3bc696c", ("wide","div","wide16","full")),
}


def source(root, phase):
    name, sha, models = PRIOR[phase]
    d = root/"scores"/name
    check(digest(d/"summary.json")==sha, "rank summary")
    frozen = read(d/"summary.json")
    check(frozen["phase"]==phase and digest(Path(rc.__file__))==frozen["code"]
          and all(digest(rc.EXP/"lt"/(k+".py"))==v for k,v in frozen["dependencies"].items())
          and all(digest(d/k)==v for k,v in frozen["outputs"].items()),"analysis drift")
    panels, labels, pred, meta = rc.collect(root, phase)
    check(all(frozen[k]==v for k,v in meta.items()),"prediction drift")
    rows,z,y = rc.align(panels,pred)
    with (d/"levels.csv").open() as stream:
        four = {r["name"]:float(r["value"]) for r in csv.DictReader(stream)
                if (r["metric"],r["mode"],r["subset"],r["panel"])==("four_ok","mean","both","pooled")}
    for model in models:
        keys = [f"{model}.{k}.wide" for k in (64,16)]
        idx = [labels.index(k) for k in keys]
        yield rows, model, z[:,idx,3:], y[:,idx,3:], [four[k] for k in keys]


def unique(m, b, positive):
    """Both prompts strictly correct; a tie at either prompt fails."""
    return np.where(positive,m,-m)>np.abs(b)


def features(z, y, positive):
    check(z.shape==y.shape==(len(positive),2,2) and np.isfinite(z).all()
          and np.isin(y,["Yes","No","invalid"]).all(),"two budgets and menus")
    expected = np.where(positive,"Yes","No")[:,None,None]
    actual = (y==expected).all(2)
    tie = z==0
    invalid = y=="invalid"
    agree = ((y=="Yes")==(z>0))|tie|invalid
    check(agree.all(),"non-tied valid first token contradicts logits")
    m = z.mean(2)
    b = (z[:,:,0]-z[:,:,1])/2
    strict = unique(m,b,positive[:,None])
    check(np.array_equal(strict,((z*np.where(positive,1,-1)[:,None,None])>0).all(2)),
          "score decomposition")
    return actual,strict,m,b,tie,invalid


def decompose(grid):
    """Grid ordered (old, m only, b only, new). Symmetric replacement on the requested unit."""
    a,u,v,d = grid.astype(float).T
    dm,db = (u-a+d-v)/2,(v-a+d-u)/2
    check(np.array_equal(dm+db,d-a),"incomplete decomposition")
    return dm,db


def oracle(z64, pp, old, new):
    """Exhaustive open intervals. Endpoints cannot improve *unique* four-answer correctness."""
    a,b = pp.T
    lo,hi = -z64[a].min(1),-z64[b].max(1)
    bounds = np.unique(np.r_[lo,hi])
    candidates = np.unique(np.r_[0.,bounds[0]-1,(bounds[1:]+bounds[:-1])/2,bounds[-1]+1])
    good = (lo[:,None]<candidates)&(candidates<hi[:,None])
    gains = new&~old
    overlap = good[gains].sum(0)
    return dict(n=len(pp),reachable=int(sum(lo<hi)),max_four=int(good.sum(0).max()),
                gains=int(gains.sum()),gains_possible=int(sum((lo<hi)&gains)),
                gains_together=int(overlap.max()),covered_new=int(good[new].sum(0).max()),
                new_total=int(new.sum()),old_total=int(old.sum()),
                max_gain_preserving_old=int(overlap[good[old].all(0)].max()) if good[old].all(0).any() else None)


def ci(data, weights, mask):
    """One product multiplicity per observation, never the square for a matched pair."""
    w = weights[:,mask]
    denom = w.sum(1)
    keep = denom>0
    check(keep[0] and keep.sum()>1,"empty subset")
    outputs = {}
    for name,x in data.items():
        if x.ndim==1:
            v = w@x[mask].astype(float)
        else:
            check(x.shape==weights.shape,"refit draws")
            v = np.einsum("ij,ij->i",w,x[:,mask],dtype=float)
        v = v[keep]/denom[keep]
        lo,hi = np.percentile(v[1:],[2.5,97.5])
        outputs[name] = dict(value=v[0],lo=lo,hi=hi,reps=len(v)-1)
    return outputs


def rate_table(tab, head, kind, state, ix, w, actual, grid, shifted, metrics):
    old,new = actual.T
    us,ue = grid[:,0],grid[:,-1]
    dm,db = decompose(grid)
    gain,loss = ~old&new,old&~new
    metrics = dict(actual64=old,actual16=new,gain=gain,loss=loss,delta=new*1.-old,
                   strict64=us,strict16=ue,strict_delta=ue*1.-us,mean_part=dm,order_part=db,
                   add_cal_shift=shifted*1.-us,remove_cal_shift=metrics.pop("removed")*1.-us,
                   cal_hits_gains=shifted&gain,cal_loses_old=~shifted&old,**metrics)
    for subset in (("visible","normal","invisible") if kind=="piece" else ("both","normal","invisible")):
        mask = np.ones(len(ix),bool) if subset=="both" else state==subset
        count = Counter(ix[mask].ravel())
        for k,r in ci(metrics,w,mask).items():
            tab["rates"].append(dict(**head,unit=kind,subset=subset,n=int(mask.sum()),groups=len(count),
                                     max_reuse=max(count.values()),metric=k,**r))


def audit(rows, z, y, prior, w, head, tab):
    dev = rows[:384]
    state = np.array([r["visibility"] for r in dev])
    positive = state=="visible"
    pp = rc.pairs(dev)
    check(len(pp)==296,"matched pairs")
    a,b = pp.T
    reuse = np.bincount(pp.ravel(),minlength=384)
    check(np.array_equal(w[:,a],w[:,b]),"product resampling")
    # The 480 independent calibration pieces contribute only score shifts.
    reference = z[384:,1].mean(1)-z[384:,0].mean(1)
    shifts = (w[:,384:]@reference)/480
    low,high = np.percentile(shifts[1:],[2.5,97.5])
    tab["cal"].append(dict(**head,n=len(reference),shift=shifts[0],lo=low,hi=high,
                           median=float(np.median(reference))))
    z,y = z[:384],y[:384]
    actual,strict,m,h,tie,invalid = features(z,y,positive)
    grid = np.column_stack((strict[:,0],unique(m[:,1],h[:,0],positive),
                            unique(m[:,0],h[:,1],positive),strict[:,1]))
    shifted = unique(m[:,0]+shifts[:,None],h[:,0],positive)
    removed = unique(m[:,1]-shifts[:,None],h[:,1],positive)
    dy = m[:,1]-m[:,0]
    db = h[:,1]-h[:,0]
    metrics = dict(removed=removed,delta_m=dy,delta_b=db,delta_abs_b=abs(h[:,1])-abs(h[:,0]),
                   residual=dy-shifts[:,None],above_cal=dy>shifts[:,None],up_m=dy>0,down_m=dy<0)
    for j,k in enumerate((64,16)):
        metrics.update({f"tie{k}":tie[:,j].any(1),f"invalid{k}":invalid[:,j].any(1),
                        f"yes_both{k}":(y[:,j]=="Yes").all(1),
                        f"no_both{k}":(y[:,j]=="No").all(1),
                        f"split{k}":(y[:,j,0]!=y[:,j,1])&~invalid[:,j].any(1)})
    for j,letter in enumerate("AB"):
        left,right = y[:,:,j].T
        metrics[f"No_to_Yes_{letter}"] = (left=="No")&(right=="Yes")
        metrics[f"Yes_to_No_{letter}"] = (left=="Yes")&(right=="No")
    rate_table(tab,head,"piece",state,np.arange(384),w[:,:384],actual,grid,shifted,metrics)
    symbols = {"Yes":"Y","No":"N","invalid":"?"}
    for i,row in enumerate(dev):
        item = dict(**head,panel=row["panel"],group=row["group_id"],view=row["view_id"],
                    product=row["category"],camera=row["camera"],reference=row["support_view_ids"][0],
                    state=state[i],reuse=reuse[i],delta_m=dy[i],delta_b=db[i],pred_shift64=shifted[0,i],
                    pred_unshift16=removed[0,i])
        for j,k in enumerate((64,16)):
            item.update({f"actual{k}":"".join(symbols[t] for t in y[i,j]),f"margin_A{k}":z[i,j,0],
                         f"margin_B{k}":z[i,j,1],f"m{k}":m[i,j],f"b{k}":h[i,j],
                         f"ok{k}":actual[i,j],f"tie{k}":tie[i,j].any(),f"invalid{k}":invalid[i,j].any()})
        tab["pieces"].append(item)

    four = actual[a]&actual[b]
    check(np.allclose(four.mean(0),prior,atol=1e-14,rtol=0),"prior four-answer mismatch")
    joint = grid[a]&grid[b]
    before,after = four.T
    feasible = (m[a]-m[b])>(abs(h[a])+abs(h[b]))
    score = (m[a]>m[b])+.5*(m[a]==m[b])
    clean = ~(tie|invalid).any((1,2))
    both_clean = clean[a]&clean[b]
    metrics = dict(removed=removed[:,a]&removed[:,b],delta_pair_auc=score[:,1]-score[:,0],
                   gained_feasible=~feasible[:,0]&feasible[:,1],lost_feasible=feasible[:,0]&~feasible[:,1],
                   unambiguous=both_clean,clean_gain=~before&after&both_clean,clean_loss=before&~after&both_clean)
    for direction,ok,j in (("gain",~before&after,0),("loss",before&~after,1)):
        metrics[direction+"_pos"] = ok&actual[b,j]
        metrics[direction+"_neg"] = ok&actual[a,j]
        metrics[direction+"_both"] = ok&~actual[a,j]&~actual[b,j]
    rate_table(tab,head,"pair",state[b],pp,w[:,a],four,joint,shifted[:,a]&shifted[:,b],metrics)
    for j,(i,k) in enumerate(pp):
        tab["pairs"].append(dict(**head,pos=dev[i]["group_id"],neg=dev[k]["group_id"],state=state[k],
                           old=before[j],new=after[j],clean=both_clean[j],old_possible=feasible[j,0],
                           new_possible=feasible[j,1],shift=shifted[0,i]&shifted[0,k],
                           unshift=removed[0,i]&removed[0,k],rank64=score[j,0],rank16=score[j,1]))
    tab["oracle"].append(dict(**head,**oracle(z[:,0],pp,before,after)))


def main():
    from .pixel_audit import save
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--bootstrap",type=int,default=2000)
    parser.add_argument("--seed",type=int,default=20261228)
    args = parser.parse_args()
    root = Path(os.environ["LT_ROOT"])
    check(os.environ.get("CUDA_VISIBLE_DEVICES")=="" and len(os.sched_getaffinity(0))<=4
          and not args.out.exists() and args.out.resolve().parent==root/"scores"
          and args.seed>=0 and args.bootstrap>0,"CPU and new output required")
    tab = defaultdict(list)
    for phase in PRIOR:
        for rows,model,z,y,prior in source(root,phase):
            audit(rows,z,y,prior,rc.sample(rows,args.bootstrap,args.seed),dict(phase=phase,train=model),tab)
    save(args.out,tab,dict(posthoc=True,prior=PRIOR,code=digest(Path(__file__)),args=sys.argv,
                           seed=args.seed,bootstrap=args.bootstrap))
    print(args.out,digest(args.out/"summary.json"))


if __name__=="__main__":
    main()
