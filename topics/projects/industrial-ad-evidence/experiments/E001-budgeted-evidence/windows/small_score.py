"""Score L05 cross-resolution comparisons with the selected resolution fixed by elapsed time."""
import numpy as np
from common import PRODUCTS,EXPAND,save,paired,parent_file,sha
from scorecard import parents,read,table
from evidence.verify import groups,mask_cells
from support.area import score
from support.score import bootstrap,changes,compare


def main():
    import sys
    timing,actual,*runs=parents()
    arms=read(timing)["arms"]
    target=arms["heat.9.23.mix@672"]["mean_ms"]
    errors={s:abs(arms[f"fixed.23@{s}"]["mean_ms"]-target) for s in (560,616,644)}
    sizes={s for s,v in errors.items() if v-min(errors.values())<1}
    if "--include588" in sys.argv:
        sizes.add(588)
    index={}
    products=[]
    samples={}
    for run in runs:
        cfg=read(run)
        p=cfg["product"]
        assert not cfg["precheck"]
        side=cfg["protocols"][0]["side"]
        assert side in sizes and side not in index.setdefault(p,{})
        index[p][side]=run
    assert set(index)==set(PRODUCTS+EXPAND)
    sources=read(actual)["index"]
    for p in PRODUCTS+EXPAND:
        assert set(index[p])==sizes
        rows,h,g,refs=groups(p)
        allrows=rows+h
        refids=[r["id"] for r in refs]
        samples[p]={}
        def add(side,k,key,vec):
            counts=mask_cells([rows[i] for i in g["pos"]],side//28)
            d,v=score(p,side,rows,g,counts,vec,key,k)
            samples[p][key]=v
            products.append(d)
        for side,run in index[p].items():
            meta=read(run)
            proto=meta["protocols"][0]
            pred=read(run,f"predictions-{side}.json")
            paired(pred,allrows)
            assert meta["references"]==refids and proto["k"]==round((side//28)**2/100)
            maps=np.load(parent_file(run,f"maps-{side}.npy"),allow_pickle=False)
            assert maps.shape==(len(allrows),(side//28)**2)
            assert all(sha(x.tobytes())==r["sha"] for x,r in zip(maps,pred,strict=True))
            for k in sorted({proto["k"],6}):
                add(side,k,f"fixed.23@{side}.k{k}",maps)
        source=sources[p]
        c=read(source,"protocol.json")
        assert c["references"]==refids and c["ids"]==[r["id"] for r in allrows]
        maps=np.load(parent_file(source,"maps.npy"),allow_pickle=False)
        for key in ("heat.4.23.mix","heat.9.23.mix","fixed.23","fixed.20"):
            add(672,6,key+"@672.k6",maps[:,c["channels"].index(key)])
    table("products.csv",products)
    all_rows=[]; paired_rows=[]
    arms=list(samples[PRODUCTS[0]])
    for key in arms:
        part=[r for r in products if r["arm"]==key]
        assert len(part)==6
        d=dict(arm=key)
        for k in "n_tiny n_pos n_neg n near_n micro tp fp win tie near_win near_tie tiny_hit tiny_hit_alert null".split():
            d[k]=sum(x[k] for x in part)
        for k in "auc_all tiny_roc05 tiny_pixel".split():
            d[k]=float(np.mean([x[k] for x in part]))
        print(d)
        all_rows.append(d)
    for arm in ["heat.4.23.mix@672.k6","heat.9.23.mix@672.k6"]:
        effects={p:{k:compare(x[arm],x[k]) for k in arms} for p,x in samples.items()}
        ci=bootstrap(effects,arms)
        for key in arms:
            diff={k:np.concatenate([z[key][k] for z in effects.values()]) for k in samples[PRODUCTS[0]][key]}
            paired_rows.append(dict(arm=arm,vs=key,**changes(diff),**ci[key]))
    table("paired.csv",paired_rows)
    table("all.csv",all_rows)
    save("summary.json",dict(index=index,sizes=sorted(sizes),errors=errors,timing=timing,actual=actual))


if __name__=="__main__":
    main()
