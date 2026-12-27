"""D42. Keep the detection threshold, choice of peak and area outcomes separately observable."""
import numpy as np
import pandas as pd
from common import OUT, expired, save, parent_file
from contrast.score import P
from evidence.verify import groups, mask_pixels
from reexpand.stage import Route
from reexpand.dense import head, centers
from subpatch.online import neighborhoods
from peakspace.peaks import select
from smalltower.pairs import summarize
from reviewpath.live import style
from reviewpath.cpu import Review
from scorecard import parents, read

TAB = neighborhoods(56)
KEY = ["k","stop","mode","peak"]


def inside(mask):
    y,x = np.divmod(mask,1024)
    return ((2*y+1)*56//2048)*56 + (2*x+1)*56//2048


def annotation(p,ref):
    rows,h,g,refs = groups(p)
    ids = [r["id"] for r in rows+h]
    assert ref["ids"]==ids and ref["refs"]==[r["id"] for r in refs]
    tr = {}
    for i in g["pos"]:
        row = rows[i]
        y,x = mask_pixels(row["mask_path"],row["mask_sha256"])
        tr[i] = y*1024+x
    return rows,g,tr


def support(keep,truth):
    prop = np.zeros(len(keep))
    cells = np.zeros(keep.shape,bool)
    local = {}
    for j,mask in truth.items():
        ij = inside(mask)
        cells[j,ij] = True
        flags = keep[j,ij]
        prop[j] = flags.mean()
        local[j] = flags
    return prop,cells,local


def quality(points,engine,truth,parts,cache):
    y = np.zeros((len(points),3))
    for j,mask in truth.items():
        a = points[j]
        key = (j,int(a[0]),int(a[1]))
        if key not in cache:
            ids = engine(a,840,style(a,840,"inverse"),2048)
            hit = np.isin(mask,ids,assume_unique=True)
            cache[key] = (hit.mean(),(hit & parts[j]).sum(),(hit & ~parts[j]).sum())
        y[j] = cache[key]
    return y.T


def arm_id(p,info):
    bit = info.get("parity")
    key = str(info["k"]) if bit is None else f"{info['k']}-parity{bit}"
    return f"{p}-{key}.npz"


def score(p,job,engine):
    info = read(job)
    k = info["k"]
    stress = info.get("parity") is not None
    rows,g,truth = annotation(p,read(job,p+".json"))
    n = len(rows)
    ix,pn = g["ix"],g["neg"]
    tiny = g["pos"][g["tiny"][g["pos"]]]
    dev = np.arange(16,n)
    model = head(info["fit"],p)
    cache = {}
    outputs,blocks,curves = [],[],[]
    modes = list(info["modes"])
    if "R" in info["types"]:
        modes.extend(("uO","uR"))
    with np.load(parent_file(job,p+".npz")) as f, np.load(parent_file(info["review"],p+".npz")) as old:
        fine = f["fine"].astype(int)
        l = len(fine)
        j = np.arange(l)
        assert fine.shape==(n+len(ix),k*4)
        kept = np.zeros((l,3136),bool)
        kept[j[:,None],fine] = True
        group = kept.reshape(l,28,2,28,2).sum((2,4))
        assert np.all((group==0)|(group==4))
        prop,cells,parts = support(kept,truth)
        target = np.zeros_like(kept,int)
        for i,mask in truth.items():
            target[i] = np.bincount(inside(mask),minlength=3136)
        mass = target.sum(1)
        marked = (target * kept).sum(1)
        metrics = f["checks"]
        for depth in (11,12):
            route = Route(784,depth,3,11,k,info["rep"])
            base = str(depth)+"OO"
            orig = f[base+".field"]
            source = f[base+".ix"].astype(int)
            ref = select(orig,56,"far32")
            score0 = ref.score
            sig = score0[:16].std()
            t = max(score0[:16])
            prior = score0>t
            vis = score0[ix]>score0[n:]
            retained = kept[j[:,None],source]
            lookup = route.name+"."
            if stress:
                np.testing.assert_array_equal(ref.positions,source)
                heat0 = orig[j[:,None,None],TAB[source]].astype(float)
                point0 = centers((heat0-score0[:16].mean())/sig,source,f[base+".third"],56,model)
            else:
                np.testing.assert_array_equal(score0,old[lookup+"s"])
                np.testing.assert_array_equal(source,old[lookup+"ix"])
                point0 = old[lookup+"point"]
                quality0 = old[lookup+"quality"]
            baseline,_,_ = quality(point0,engine,truth,parts,cache)
            if not stress:
                np.testing.assert_array_equal(baseline[tiny],quality0[tiny-16,1,1,2])
            yes0 = (baseline>=.5)&prior
            for mode in modes:
                expired()
                name = str(depth)+mode
                field = f[name+".field"]
                sel = f[name+".ix"].astype(int)
                shift = np.abs(field.astype(float)-orig)
                assert np.isfinite(field).all()
                assert np.array_equal(sel,select(field,56,"far32").positions)
                error = dict(kept_max=shift[kept].max(),kept_mae=shift[kept].mean(),kept_changed=(shift[kept]>0).sum(),
                             outer_max=shift[~kept].max(),outer_mae=shift[~kept].mean(),outer_changed=(shift[~kept]>0).sum())
                for policy in ("new","fixed"):
                    pair = sel if policy=="new" else source
                    third = f[(name if policy=="new" else base)+".third"]
                    raw = field[j[:,None],pair].astype(float).mean(1)
                    stats,alarm,_,m14 = summarize(raw,g,rows)
                    z = (field[j[:,None,None],TAB[pair]].astype(float)-raw[:16].mean())/raw[:16].std()
                    pts = centers(z,pair,third,56,model)
                    if mode=="OO":
                        np.testing.assert_array_equal(pts,point0)
                    area,a,b = quality(pts,engine,truth,parts,cache)
                    yes = alarm & (area>=.5)
                    win = raw[ix]>raw[n:]
                    delta = (raw-score0)/sig
                    key = dict(k=k,stop=depth,mode=mode,peak=policy,product=p)
                    hit = cells[j[:,None],pair].any(1)
                    summary = dict(**key,**stats,**error,all_rows=l,
                        wm=(win&g["close"]).sum(),close=g["close"].sum(),
                        win_up=(win&~vis).sum(),win_down=(vis&~win).sum(),
                        peak_change=(pair[dev]!=source[dev]).any(1).sum(),
                        point_change=(pts[dev]!=point0[dev]).any(1).sum(),
                        tiny_peak=(pair[tiny]!=source[tiny]).any(1).sum(),tiny_point=(pts[tiny]!=point0[tiny]).any(1).sum(),
                        value_diff=(raw!=score0).sum(),value_max=np.max(abs(raw-score0)),
                        drift=(stats["cut"]-t)/sig,base_fp=(raw[pn]>t).sum(),base_micro=(raw[tiny]>t).sum(),
                        alert_change=(alarm[dev]!=prior[dev]).sum(),changed_fp=(alarm[pn]!=prior[pn]).sum(),
                        joint_hit=(alarm[tiny]&(area[tiny]>0)).sum(),half=yes[tiny].sum(),all_half=yes[g["pos"]].sum(),
                        up=(yes[tiny]&~yes0[tiny]).sum(),down=(~yes[tiny]&yes0[tiny]).sum(),
                        det_only=(alarm[tiny]&(baseline[tiny]>=.5)).sum(),loc_only=(prior[tiny]&(area[tiny]>=.5)).sum(),
                        half_basecut=((raw[tiny]>t)&(area[tiny]>=.5)).sum(),pure=(area[tiny]>=.5).sum(),
                        m14_half=np.mean(m14*(area[tiny]>=.5)),m14_cover=np.mean(m14*area[tiny]),
                        cover=(area[tiny]*alarm[tiny]).sum(),pure_cover=area[tiny].sum(),patch_hits=hit[tiny].sum(),
                        fine_pixels=marked[tiny].sum(),other_pixels=(mass-marked)[tiny].sum(),
                        fine_reached=a[tiny].sum(),other_reached=b[tiny].sum(),
                        kept_peaks=retained[tiny].all(1).sum(),kept_gt=(prop[tiny]>=.5).sum())
                    outputs.append(summary)
                    for label,subset in {
                        "tiny":tiny, "normal":pn, "fit":np.arange(16), "hidden":np.arange(n,l),
                        "visible":ix, "bothKept":tiny[retained[tiny].all(1)], "hasOuter":tiny[~retained[tiny].all(1)],
                        "gtInside":tiny[prop[tiny]>=.5],"gtOutside":tiny[prop[tiny]<.5],
                        "gtFull":tiny[prop[tiny]==1],"gtMixed":tiny[(prop[tiny]>0)&(prop[tiny]<1)],
                        "gtNone":tiny[prop[tiny]==0],
                    }.items():
                        use = subset
                        blocks.append(dict(**key,group=label,count=len(use),delta=delta[use].sum(),
                            absolute=np.abs(delta[use]).sum(),different=(delta[use]!=0).sum(),
                            alert=alarm[use].sum(),old_alarm=prior[use].sum(),
                            moved=(pair[use]!=source[use]).any(1).sum(),point=(pts[use]!=point0[use]).any(1).sum(),
                            hit=hit[use].sum(),pure=(area[use]>=.5).sum(),half=yes[use].sum(),
                            up=(yes[use]&~yes0[use]).sum(),down=(~yes[use]&yes0[use]).sum(),
                            change_cover=(area[use]-baseline[use]).sum(),reached=a[use].sum()+b[use].sum(),
                            fine=marked[use].sum(),outer=(mass-marked)[use].sum()))
                    curves.append((name+"."+policy,raw,pts,area,alarm))
        save_keys = {name+"."+k:v for name,*seq in curves for k,v in zip(("s","point","area","alarm"),seq,strict=True)}
        np.savez_compressed(OUT/arm_id(p,info),**save_keys,prop=prop)
    print(p,k,len(cache),flush=True)
    return outputs,blocks,metrics


def main():
    eng = Review()
    out,parts,diag = [],[],[]
    keys=KEY
    for job in parents()[:2]:
        cfg = read(job)
        assert not cfg["probe"] and cfg["checks"]==774
        for p in P:
            output,blocks,metrics = score(p,job,eng)
            if cfg.get("parity") is not None:
                keys=KEY+["parity"]
                for row in output+blocks:
                    row["parity"]=cfg["parity"]
            out.extend(output)
            parts.extend(blocks)
            diag.append(dict(k=cfg["k"],product=p,parity=cfg.get("parity"),rows=len(metrics),**{"m"+str(i):v.mean() for i,v in enumerate(metrics.T)}))
    pd.DataFrame(diag).to_csv(OUT/"checks.csv",index=False)
    z = pd.DataFrame(out)
    z.to_csv(OUT/"by.csv",index=False)
    agg = {}
    for key in z:
        if key in keys or key=="product":
            continue
        agg[key] = ("mean" if key.startswith(("auc","roc","m14")) or key.endswith("_mae") or key in ("drift","cut")
                    else "max" if key.endswith("_max") else "sum")
    s = z.groupby(keys).agg(agg)
    s["fine_ratio"] = s.fine_reached/s.fine_pixels
    s["outer_ratio"] = s.other_reached/s.other_pixels
    s.to_csv(OUT/"results.csv")
    b = pd.DataFrame(parts)
    b.to_csv(OUT/"strata_by.csv",index=False)
    q = b.drop(columns="product").groupby(keys+["group"]).sum()
    q["mae"] = q.absolute / q["count"]
    q["signed"] = q.delta / q["count"]
    q.to_csv(OUT/"strata.csv")
    save("summary.json",dict(inputs=parents(),rows=len(s),items=774,engine=eng.meta,
                             invariant="paired stress runs" if "parity" in keys else "same fine indices, baseline heat, peak and coverage vs D37ef"))


if __name__=="__main__":
    main()
