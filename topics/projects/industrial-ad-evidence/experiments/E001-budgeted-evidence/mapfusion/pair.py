"""DINO18. Does alignment of the two anomaly maps matter for the alarm?

Interpolate the low patch-center lattice to the high grid, before selecting
two peaks. A rolling displacement leaves the marginal array unchanged.
Score both full fusion and a bounded correction with exact binary stopping.
"""
import argparse
import numpy as np
from scipy.ndimage import maximum_filter
from common import OUT, expired, save
from contrast.score import P
from evidence.policy import standard
from evidence.verify import groups, mask_cells
from peakspace.peaks import select, get
from phasegrid.score import split
from scale.score import alerts
from scorecard import read, parents, metric, dump_metrics, table
from smalltower.pairs import summarize, gate, cutoff_law
from smalltower.score import load, TAPS
from smalltower.view_quality import BASE

RATES = "m14 roc05 roc05_all auc_all m14_hit delta m14_align".split()


def resize(low, n, method):
    """A separable interpolation centered within each patch (clamp at edges)."""
    m = low.shape[-1]
    assert low.shape[-2:] == (m, m)
    u = (np.arange(n) + .5) * m/n - .5
    if method == "near":
        ix = np.floor(u+.5).astype(int)
        return low[:, ix[:,None], ix[None,:]]
    assert method == "linear"
    lo = np.floor(u).astype(int)
    w = u - lo
    a, b = np.clip(lo,0,m-1), np.clip(lo+1,0,m-1)
    z = (1-w) * low[:,:,a] + w * low[:,:,b]
    return (1-w[:,None]) * z[:,a,:] + w[:,None] * z[:,b,:]


def source(curve, p, side, ids, refs, readout):
    job = curve["index"][p][str(side)]
    cfg = read(job,"design.json")
    assert cfg["ids"] == ids and cfg["refs"] == [r["id"] for r in refs]
    d = load(job,"half",side)[:,TAPS.index(12),cfg["support"].index("global")]
    r = split(d,side)
    sel = select(r, side//14, readout)
    z = (r.astype(float)-sel.score[:16].mean())/sel.score[:16].std()
    np.testing.assert_allclose(select(z,side//14,readout).score, standard(sel.score), atol=1.e-12,rtol=0)
    return z.reshape(len(z),side//14,side//14), standard(sel.score), sel.positions


def candidates(a, b, x, y, where):
    """All controls share identical feature tensors and normal support."""
    n = b.shape[1]
    yield "late", (x+y)/2, where
    yield "onlyHigh", y, where
    for mode in ("near", "linear", "max3"):
        z = resize(maximum_filter(a,size=(1,3,3),mode="nearest") if mode == "max3" else a,
                   n, "linear" if mode == "linear" else "near")
        for case, d in (("same",(0,0)),("shiftX",(0,n//2)),
                        ("shiftY",(n//2,0)),("opposite",(n//2,n//2))):
            q = np.roll(z,d,axis=(1,2)) if case!="same" else z
            for mix in ((.5,.25) if mode!="linear" else (.5,)):
                fused = q*mix + b*(1-mix)
                c = select(fused.reshape(len(b),-1), n,"far32")
                yield mode+"."+str(int(mix*100))+"."+case, c.score, c.positions
            if mode == "near":
                # A bounded agreement bonus. Unchanged winner count and
                # equal maximum contribution at any displacement.
                bonus = np.clip(q - x[:,None,None], -1.5, 1.5)
                adjusted = (x[:,None,None] + b + bonus)/2
                c = select(adjusted.reshape(len(b),-1), n,"far32")
                yield "nearlimit.50."+case, c.score,c.positions


def study(curve, old, p, low, high):
    rows,h,g,refs = groups(p)
    ids = [r["id"] for r in rows+h]
    a,x,first = source(curve,p,low,ids,refs,"g2")
    b,y,where = source(curve,p,high,ids,refs,"far32")
    pos,neg = g["pos"],g["neg"]
    tiny = pos[g["tiny"][pos]]
    dev = slice(16,len(rows))
    hit = lambda sel,mask: get(mask,sel[tiny]).sum(1)>0
    lowmask,highmask = (mask_cells([rows[j] for j in tiny],s//14) for s in (low,high))
    head,tail = hit(first,lowmask),hit(where,highmask)
    original = np.clip((x+y)/2,x-1.5,x+1.5)
    base, prev, be, pr = summarize(original,g,rows)
    baseline = gate(x,base["cut"],"r15")
    if (low,high)==(280,784):
        q = read(old,p+".json")
        assert q["ids"]==ids
        np.testing.assert_array_equal(original,q["records"][BASE]["scores"])
        assert np.flatnonzero(baseline).tolist()==q["records"][BASE]["call"]
    raw = {"head":x,"tail":y,"first":first,"last":where}
    output = []
    for key,z,sel in candidates(a,b,x,y,where):
        expired()
        raw[key+".peaks"] = sel
        raw[key+".full"] = z
        end = hit(sel,highmask)
        # Score relative to the trainfit distribution of this very
        # fusion, plus the untouched scale, before the final bound.
        for rule in ("full","raw","std"):
            arm = key+"."+rule
            value = standard(z) if rule=="std" else z
            s = np.clip(value,x-1.5,x+1.5) if rule!="full" else value
            d,alarm,beats,pm = summarize(s,g,rows)
            t = d["cut"]
            v,w = cutoff_law(s[neg])
            if rule=="full":
                call = np.ones_like(x,bool)
                use = np.ones((len(v),len(tiny)),bool)
            else:
                call = gate(x,t,"r15")
                use = gate(x[tiny],v[:,None],"r15")
                assert np.array_equal(np.where(call,s,x)>t, alarm)
                assert np.array_equal(np.where(use,s[tiny],x[tiny])>v[:,None],s[tiny]>v[:,None])
            common = alerts(beats & be,14)
            at_stop = np.where(call[tiny],end,head)
            hits = np.where(use,end,head)
            joint = w @ (hits & (s[tiny]>v[:,None]))
            d.update(calls=call[dev].sum(),normal_calls=call[neg].sum(),tiny_calls=call[tiny].sum(),
                hit=at_stop.sum(),alert_hit=(at_stop & alarm[tiny]).sum(),m14_hit=joint.mean(),
                m14_align=(pm*end).mean(), end_hit=end.sum(),
                overlap_last=(tail&end).sum(), extra_last=(end & ~tail).sum(), lost_last=(~end & tail).sum(),
                delta=pm.mean()-pr.mean(),rank_up=(pm-common).sum(),rank_down=(pr-common).sum(),
                micro_up=(alarm[tiny]&~prev[tiny]).sum(), micro_down=(prev[tiny]&~alarm[tiny]).sum(),
                fp_up=(alarm[neg]&~prev[neg]).sum(), fp_down=(prev[neg]&~alarm[neg]).sum(),
                touched=((value!=s)[dev]).sum(),stable_call=(call[dev]==baseline[dev]).sum())
            raw[arm+".score"] = s
            raw[arm+".call"] = call
            output.append(dict(arm=arm,product=p,**d))
    np.savez_compressed(OUT/(p+".npz"),**raw)
    save(p+".json",dict(ids=ids,tiny=tiny.tolist(),head_hit=np.flatnonzero(head).tolist(),
                       tail_hit=np.flatnonzero(tail).tolist()))
    return output


def aggregate(data):
    out = []
    for arm in dict.fromkeys(r["arm"] for r in data):
        a = [r for r in data if r["arm"]==arm]
        assert [r["product"] for r in a]==list(P)
        d = dict(arm=arm)
        for k in a[0]:
            if k in ("arm","product","cut"):
                continue
            v = np.array([r[k] for r in a])
            d[k] = v.mean() if k in RATES else v.sum()
            if k=="delta":
                loo = (v.sum()-v)/5
                d["loo_min"] = loo.min()
                d["loo_max"] = loo.max()
                d["better"] = (v>1.e-12).sum()
        out.append(d)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("low",type=int)
    ap.add_argument("high",type=int)
    a = ap.parse_args()
    curve, old = parents()[:2]
    info = read(curve)
    by = [r for p in P for r in study(info,old,p,a.low,a.high)]
    macro = aggregate(by)
    table("macro.csv",macro)
    table("by.csv",by)
    dump_metrics([metric("DINO18","six-dev",r["arm"],"m14",r["m14"],"ratio","macro.csv") for r in macro])
    save("summary.json",dict(low=a.low,high=a.high,curve=curve,base=old,arms=len(macro),
        reference="Same-side late.raw, 280 with 784 is DINO12b (far32).",
        score="max16 trainfit. raw and std have a hard radius of 1.5 in low-score units.",
        displacement="Roll projected low-resolution map by half the width or height. High unchanged.",
        location="Last active view, evaluated anew for each possible m14 threshold. Raw 14px patches.",
        limits="Development only. Uses full maps at each requested resolution, no timing estimate."))


if __name__=="__main__":
    main()
