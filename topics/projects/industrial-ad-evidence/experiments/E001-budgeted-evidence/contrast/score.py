"""M02. Repeat the fixed support, fit and visibility comparisons by tower."""
import numpy as np
from common import PRODUCTS, EXPAND, expired, parent_file, paired, read_jsonl, save, sha
from evidence.verify import groups, mask_cells
from evidence.outlier_score import changes
from scorecard import dump_metrics, metric, parents, read, roc_weights, table
from support.area import score
from vision.analyze import reduce

P = PRODUCTS + EXPAND
DEPTHS = (8,12,16,17,18,20,23,24,28,32)
NAMES = [f"b{k}" for k in DEPTHS] + ["merger"]


def load(run):
    cfg = read(run, "design.json")
    p, side, size = cfg["product"], cfg["side"], cfg["size"]
    rows,h,g,ref = groups(p)
    order = rows+h
    assert cfg["references"] == [r["id"] for r in ref]
    assert cfg["keys"] == NAMES and cfg["depths"] == list(DEPTHS)
    s = read(run)
    assert s["n"] == len(order)
    if size == "3B":
        assert s["peak_error"] == 0.
    pred = read_jsonl(parent_file(run,"predictions.jsonl"))
    paired(pred, order)
    with np.load(parent_file(run,"arrays.npz"), allow_pickle=False) as src:
        maps = src["maps"]
        norms = src["norms"]
    assert np.isfinite(maps).all() and np.isfinite(norms).all()
    assert maps.shape == (len(order),len(NAMES),(side//28)**2)
    assert norms.shape == (len(order),len(DEPTHS),4*(side//28)**2)
    assert all(q["sample_hash"] == sha(t.tobytes()) for q,t in zip(pred,maps,strict=True))
    return p,side,size,rows,h,g,maps,norms


def outliers(x):
    # Match torch.median used in H04 also for an even patch count.
    x = x.astype(float)
    m = (x.shape[-1]-1)//2
    baseline = np.partition(x,m,axis=-1)[...,m]
    assert (baseline>0).all()
    return x>10*baseline[...,None], x.max(-1)/np.median(x,axis=-1)


def main():
    src = {}
    for run in parents()[:24]:
        cfg = read(run,"design.json")
        p,side,size = cfg["product"],cfg["side"],cfg["size"]
        src.setdefault(p,{}).setdefault(str(side),{})[size]=run
    assert set(src)==set(P)
    report=[]; product=[]; diffs=[]; peaks=[]
    for p in P:
        for side in (392,672):
            expired()
            assert set(src[p][str(side)])=={"3B","7B"}
            images={}; ids=None
            for size in ["3B","7B"]:
                data = load(src[p][str(side)][size])
                assert data[:3]==(p,side,size)
                _,_,_,rows,h,g,maps,norms = data
                if ids is None:
                    ids = [r["id"] for r in rows+h]
                assert [r["id"] for r in rows+h]==ids
                dev = np.r_[g["pos"],g["neg"]]
                high,ratio = outliers(norms[dev])
                for j,d in enumerate(DEPTHS):
                    peaks.append(dict(size=size,side=side,product=p,depth=d,
                                      ratio=np.median(ratio[:,j]),rate=high[:,j].mean(),
                                      any=int(high[:,j].any(-1).sum()),n=len(dev)))
                images[size] = maps
                del data,norms
            grid = side//28
            counts = mask_cells([rows[i] for i in g["pos"]],grid)
            tiny = g["pos"][g["tiny"][g["pos"]]]
            for ix,key in enumerate(NAMES):
                for k in sorted(set([2,round(grid*grid/100)])):
                    pred={}; masks={}
                    for size in ["3B","7B"]:
                        arm=f"{side}.{size}.{key}.{k}"
                        x=images[size][:,ix]
                        r,ev=score(p,side,rows,g,counts,x,arm,k)
                        z=reduce(x,k)
                        zfit=z[:16]
                        pred[size]=(z-zfit.mean())/zfit.std()
                        masks[size]=ev["hit"]
                        product.append(dict(size=size,depth=key,**r))
                    a,b = pred["3B"],pred["7B"]
                    w1,w2=(roc_weights(z,g["neg"])[tiny] for z in (a,b))
                    u,v=masks.values()
                    diffs.append(dict(product=p,side=side,depth=key,k=k,
                                      correlation=np.corrcoef(a[dev],b[dev])[0,1],
                                      loc_up=int((~u&v).sum()),loc_down=int((u&~v).sum()),
                                      roc_delta=(w2-w1).mean(),**changes(a,b,g)))
    macro=[]
    for arm in dict.fromkeys(r["arm"] for r in product):
        q=[s for s in product if s["arm"]==arm]
        assert len(q)==6
        d={k:q[0][k] for k in ["arm","side","size","depth","k"]}
        for k in "n_pos n_neg n_tiny tp fp micro n win tie near_win near_tie tiny_hit tiny_hit_alert null".split():
            d[k]=sum(s[k] for s in q)
        for k in "auc_all tiny_roc05 tiny_pixel v_norm h_norm".split():
            d[k]=np.mean([s[k] for s in q])
        assert (d["n_pos"],d["n_neg"],d["n_tiny"],d["n"])==(275,231,213,172)
        macro.append(d)
        if d["k"]==round((d["side"]//28)**2/100):
            report.append(metric("M02","six-dev",arm,"roc05_tiny",d["tiny_roc05"],"fraction","macro.csv"))
            print(arm,*(round(d[key],4) for key in "auc_all tiny_roc05 micro fp win tiny_hit".split()))
    contrasts=[]
    for side,key,k in dict.fromkeys((r["side"],r["depth"],r["k"]) for r in diffs):
        q=[r for r in diffs if (r["side"],r["depth"],r["k"])==(side,key,k)]
        assert len(q)==6
        contrasts.append(dict(side=side,depth=key,k=k,
                              **{a:sum(r[a] for r in q) for a in "loc_up loc_down tiny_up tiny_down pos_up pos_down neg_up neg_down".split()},
                              **{a:np.mean([r[a] for r in q]) for a in ["correlation","roc_delta","mae"]},
                              roc_positive=sum(r["roc_delta"]>0 for r in q)))
    norms=[]
    for size,side,i in dict.fromkeys((r["size"],r["side"],r["depth"]) for r in peaks):
        q=[r for r in peaks if (r["size"],r["side"],r["depth"])==(size,side,i)]
        assert len(q)==6
        norms.append(dict(size=size,side=side,depth=i,
                          ratio=np.mean([r["ratio"] for r in q]),rate=np.mean([r["rate"] for r in q]),
                          any=sum(r["any"] for r in q),n=sum(r["n"] for r in q)))
    for filename,values in [("product",product),("macro",macro),("norms",norms),
                            ("all-norms",peaks),("diff",diffs),("paired",contrasts)]:
        table(filename+".csv",values)
    dump_metrics(report)
    save("summary.json",dict(index=src,n=506,pairs=172,products=P,scales=[392,672],models=["3B","7B"],
                             depths=NAMES,primary_k=[2,6],regression="3B d16/20/24 exact vs H01",
                             units="Scores use raw distances. MAE and correlation compare per-tower trainfit z.",
                             paired="positive means 7B higher. Columns *_up and *_down are paired increases and decreases."))


if __name__=="__main__":
    main()
