"""DINO24c. Fix candidate count before reading late scores or annotations."""
from collections import defaultdict
import numpy as np
from common import OUT,expired,save
from contrast.score import P
from evidence.verify import groups,mask_cells
from propagation.swap import EARLY,G,N,COORDS,SIDE,TAPS,original
from scale.audit import record,effect,macro,pooled
from scale.score import alerts
from scorecard import parents,read,table
from vision.analyze import reduce

BUDGETS = (18,36)
ARMS = ("rank","ring","mirror","mix","ring_band","mix_band")
CLOSE = np.max(abs(COORDS[:,None]-COORDS),axis=-1)<=1


def select(x,budget):
    n = len(x)
    order = np.argsort(-x,kind="stable",axis=1)
    ri = np.arange(n)[:,None]
    rank = np.empty_like(order)
    rank[ri,order] = np.arange(N)
    result = {"rank":rank<budget}
    for mode in ("ring","mirror","mix"):
        h = budget//2 if mode=="mix" else budget//9
        anchors = order[:,:h]
        around = CLOSE[(N-1-anchors) if mode=="mirror" else anchors].any(axis=1)
        priority = rank+N*(~around)-2*N*(rank<h)
        selected = priority<np.partition(priority,budget,axis=1)[:,budget:budget+1]
        assert np.all(selected.sum(1)==budget)
        result[mode] = selected
        if mode!="mirror":
            a = selected[ri,order].copy()
            for start in range(h,N,4):
                block = a[:,start:start+4]
                block[:] = np.roll(block,block.shape[1]//2,axis=1)
            result[mode+"_band"] = a[ri,rank]
    assert all(np.array_equal(reduce(x,2),reduce(np.where(mask,x,-1.),2)) and
               np.all(mask.sum(1)==budget) for mask in result.values())
    return result


def assess(p,curve,candidate,old,rows,h,g):
    v = old[:,TAPS.index(12)].max(2)
    keep = np.argsort(-v,kind="stable",axis=1)[:,:2]
    truth = mask_cells([rows[i] for i in g["pos"]],G)
    small = g["tiny"][g["pos"]]
    gt = truth[small]>0
    ix = g["pos"][small]
    neg = g["neg"]
    m = len(rows)
    orig,base = record(p,SIDE,rows,g,truth,v,"dense",2)
    assert np.array_equal(reduce(v,2),read(curve,p+".json")["scores"]["672.half.b12.global.cell2"])
    allz = reduce(v,2)
    common = orig["cut"]
    area = np.arange(16,m)
    samples = {}
    reports = []
    masks = {}
    for (k,b,arm),used in candidate.items():
        mat = np.where(used,v,-1.)
        early = old[:,TAPS.index(k)].max(2)
        z = reduce(mat,2)
        within = np.take_along_axis(used,keep,axis=1).sum(1)
        assert np.all(z<=allz) and np.all(z[within==2]==allz[within==2])
        d,s = record(p,SIDE,rows,g,truth,mat,arm,2,depth=k,budget=b)
        assert d["cut"]<=common
        flags = z>common
        coverage = used[ix]&gt
        d.update(both_dev=int((within[area]==2).sum()),any_dev=int((within[area]>0).sum()),
            both_tiny=int((within[ix]==2).sum()),both_hidden=int((within[m:]==2).sum()),
            any_gt=int(coverage.any(1).sum()),exact_dev=int((z[area]==allz[area]).sum()),
            micro_fixed=int(flags[ix].sum()),fp_fixed=int(flags[neg].sum()),
            hit_fixed=int((flags[ix]&s["hit"]).sum()),fixed_cut=common,
            hidden_fixed=int(flags[m:].sum()),fixed_tp=int(flags[g["pos"]].sum()),
            keep_mean=float(early[area][used[area]].mean()),mean_gap=float((allz[area]-z[area]).mean()))
        d["joint_all"] = int((flags[ix]&s["hit"]).sum())
        samples[k,b,arm] = ((d,s),coverage,z)
        reports.append(d)
        masks[f"{k}_{b}_{arm}"] = np.packbits(used,axis=1)
    np.savez_compressed(OUT/(p+".npz"),**masks)
    details = []
    fixed = []
    for k in EARLY:
        for b in BUDGETS:
            regular = samples[k,b,"rank"][2][neg]
            for src,dst in (("rank","ring"),("rank","mix"),("mirror","ring"),
                            ("ring_band","ring"),("mix_band","mix")):
                a,cov1,z1 = samples[k,b,src]
                c,cov2,z2 = samples[k,b,dst]
                fields = dict(product=p,depth=k,budget=b,first=src,arm=dst)
                details.append(dict(**fields,**effect(a,c)))
                same = (cov1==cov2).all(1)
                h1,h2 = a[1]["hit"],c[1]["hit"]
                w1,w2 = [alerts(z[ix,None]>regular,14) for z in (z1,z2)]
                for family,test in (("all",np.ones(len(ix),bool)),("same",same),
                        ("both_cover",same&cov1.any(1)),("different",~same)):
                    delta = w2[test]-w1[test]
                    pair = w2[test]*h2[test]-w1[test]*h1[test]
                    fixed.append(dict(**fields,stratum=family,n=int(test.sum()),
                        hit_up=int((h2&~h1&test).sum()),hit_down=int((h1&~h2&test).sum()),
                        p14_gain=delta.sum(),joint_gain=pair.sum(),
                        gained_coverage=int((test&cov2.any(1)&~cov1.any(1)).sum()),
                        lost_coverage=int((test&cov1.any(1)&~cov2.any(1)).sum()),
                        w14=delta.mean() if len(delta) else None,j14=pair.mean() if len(pair) else None))
    return reports,details,fixed,orig


def blocks(rows,keys):
    by = defaultdict(list)
    for r in rows:
        by[tuple(r[k] for k in keys)].append(r)
    for z in by.values():
        assert len(z)==6
        yield z


def main():
    curve = parents()[0]
    parts = []
    paired = []
    fixed = []
    full = []
    for p in P:
        expired()
        rows,h,g,ref = groups(p)
        source = read(curve)["index"][p][str(SIDE)]
        old = original(source,rows+h,ref)
        masks = {}
        for k in EARLY:
            early = old[:,TAPS.index(k)].max(-1)
            for b in BUDGETS:
                for arm,v in select(early,b).items():
                    masks[k,b,arm] = v
        a,d,t,r = assess(p,curve,masks,old,rows,h,g)
        parts.extend(a)
        paired.extend(d)
        fixed.extend(t)
        full.append(r)
    keys = ["depth","budget","arm"]
    rows = []
    for z in blocks(parts,keys):
        d = macro(z,keys)
        for k in ("both_dev","any_dev","both_tiny","both_hidden","any_gt","exact_dev","micro_fixed",
                  "fp_fixed","hit_fixed","hidden_fixed","fixed_tp"):
            d[k] = sum(r[k] for r in z)
        for k in ("keep_mean","mean_gap"):
            d[k] = np.mean([r[k] for r in z])
        rows.append(d)
    table("budget.csv",rows)
    table("per_product.csv",parts)
    keys.append("first")
    table("comparisons.csv",[pooled(z,keys) for z in blocks(paired,keys)])
    table("paired.csv",paired)
    keys.append("stratum")
    audit = []
    for z in blocks(fixed,keys):
        d = {k:z[0][k] for k in keys}
        for key in ("n","hit_up","hit_down","p14_gain","joint_gain","gained_coverage","lost_coverage"):
            d[key] = sum(r[key] for r in z)
        for key in ("w14","j14"):
            vals = [r[key] for r in z if r[key] is not None]
            d[key] = np.mean(vals) if vals else None
        audit.append(d)
    table("coverage.csv",audit)
    table("by_coverage.csv",fixed)
    dense = macro(full,["arm"])
    table("dense.csv",[dense])
    save("summary.json",dict(source=curve,arms=ARMS,n=678,fit=96,
         budget=BUDGETS,scope="Candidate mask only after dense full encoding. No actual speed measurement."))


if __name__=="__main__":
    main()
