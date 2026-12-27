"""S03. Paired spectral and resampling challenges with own and unaltered banks."""
from itertools import product
import numpy as np
from common import expired,paired,parent_file,read_jsonl,save,sha
from contrast.score import P
from evidence.verify import groups,mask_cells
from scale.score import load
from scale.audit import record,effect,macro,pooled
from scorecard import dump_metrics,metric,parents,read,table

VERSIONS=("native","bicubic","cycle","phase","low","invert","shift")
DEPTH=(20,23)
BANK=("own","native")


def contrasts():
    for bank in BANK:
        def r(f):
            return f+"."+("own" if f=="native" else bank)
        for name in VERSIONS[1:]:
            yield "restore_"+name+"."+bank,r(name),r("native")
        for a,b in [("bicubic","cycle"),("cycle","phase"),("cycle","low"),
                    ("low","invert"),("low","shift"),("shift","invert")]:
            yield a+"_to_"+b+"."+bank,r(a),r(b)
    for name in VERSIONS[1:]:
        yield "bank_"+name,name+".own",name+".native"


def main():
    index={}
    data=[];effects=[];details=[];hashes={}
    for run in parents()[:12]:
        expired()
        cfg=read(run,"design.json")
        m,side,p,rows,h,g,x=load(cfg["source"])
        assert (m,side,p)==(cfg["model"],672,cfg["product"])
        assert cfg["references"]==[t["id"] for t in groups(p)[3]]
        assert (cfg["names"],cfg["bank"],cfg["taps"])==(list(VERSIONS),list(BANK),list(DEPTH))
        a=np.load(parent_file(run,"maps.npy"),allow_pickle=False)
        logs=read_jsonl(parent_file(run,"predictions.jsonl"))
        paired(logs,rows+h)
        assert a.shape==(len(rows+h),7,2,2,576) and np.isfinite(a).all()
        assert all(sha(v.tobytes())==r["sha"] for v,r in zip(a,logs,strict=True))
        for j,k in product(range(2),repeat=2):
            assert np.array_equal(a[:,j,k],x[:,1-j,1 if k else 1-j,1:,1])
        assert m not in index.setdefault(p,{})
        index[p][m]=run
        for r in logs:
            assert set(r["images"])==set(VERSIONS)
            hashes.setdefault(r["id"],[]).append(r["images"])
        sat=np.asarray([r["saturation"] for r in logs])
        rms=np.asarray([r["rms"] for r in logs])
        details.append(dict(product=p,model=m,n=len(logs),rms=rms.mean(),min_rms=rms.min(),max_rms=rms.max(),
            max_dc=max(abs(r["dc"]) for r in logs),cos=np.mean([r["residual_shift_cos"] for r in logs]),
            clip_low=sat[:,0].mean(),clip_invert=sat[:,1].mean(),clip_shift=sat[:,2].mean()))
        counts=mask_cells([rows[i] for i in g["pos"]],24)
        for d,depth in enumerate(DEPTH):
            arms={}
            for i,name in enumerate(VERSIONS):
                for j,bank in enumerate(BANK):
                    if not i and j:
                        continue
                    ident=name+"."+bank
                    key=f"{m}.b{depth}."+ident
                    obs=record(p,672,rows,g,counts,a[:,i,j,d],key,6,model=m,depth=depth,signal=name,bank=bank)
                    data.append(obs[0])
                    arms[ident]=obs
            for label,u,v in contrasts():
                effects.append(dict(product=p,model=m,depth=depth,contrast=label,left=u,right=v,
                                    **effect(arms[u],arms[v])))
    assert len(hashes)==774 and all(len(x)==2 for x in hashes.values())
    differences={k:sum(t[0][k]!=t[1][k] for t in hashes.values()) for k in VERSIONS}
    quality=[macro([r for r in data if r["arm"]==a],"arm model depth signal bank".split())
             for a in sorted({r["arm"] for r in data})]
    pairs=[];metrics=[]
    for m,d in product(("3B","7B"),DEPTH):
        for label,_,_ in contrasts():
            parts=[r for r in effects if (r["model"],r["depth"],r["contrast"])==(m,d,label)]
            row=pooled(parts,"model depth contrast left right".split())
            pairs.append(row)
            if d==20 and label.endswith(".own"):
                print(m,label,*(round(row[k],4) for k in "m14_diff no_usb_m14 delta_m14_hit delta_auc_all delta_win".split()))
                metrics.append(metric("S03","six-dev",m+".b20."+label,"delta_m14",row["m14_diff"],"fraction","effects.csv"))
    table("product.csv",data)
    table("paired.csv",effects)
    table("diagnostics.csv",details)
    table("effects.csv",pairs)
    table("macro.csv",quality)
    dump_metrics(metrics)
    save("summary.json",dict(index=index,products=P,dev=506,n_pairs=172,arms=len(quality),contrasts=len(pairs),
        native_and_bicubic_exact=True,changed_images_across_towers=differences,
        warning="Manipulations on quantized RGB. Resampling and low-pass can change nuisance and signal.",
        joint="Alert and hit strict changes under the same draw of 14 dev normals.",
        interpretation="Dev only. Hidden has no C1 annotation, not a negative ground truth."))


if __name__=="__main__":
    main()
