"""M03. Factor the readout by the full model used and the proposal source."""
import numpy as np
from bias.exchange import propose
from bias.pair_score import summary
from common import expired,paired,save,read_jsonl,parent_file
from contrast.score import P,NAMES,load
from evidence.outlier_score import changes
from evidence.policy import standard
from evidence.verify import mask_cells
from layout.single import spread_order
from scorecard import dump_metrics,metric,parents,read,roc_weights,table
from vision.analyze import reduce


def analyze(z,g,n):
    val=summary(z[:n],z[n:],**g)
    w=roc_weights(z,g["neg"])
    pos=g["pos"]
    val.update(tiny_roc05=w[pos[g["tiny"][pos]]].mean(),all_roc05=w[pos].mean(),
               visible_minus_hidden=w[g["ix"]].mean()-w[n:].mean())
    return val


def main():
    root,*jobs=parents()
    index=read(root)["index"]
    data=[];effects=[];windows=[];source={}
    for run in jobs[:6]:
        expired()
        cfg=read(run,"design.json")
        p=cfg["product"]
        assert p not in source
        source[p]=run
        pred={}
        x={}
        z={}
        for model,prev in [("3B",cfg["g08"]),("7B",run)]:
            product,side,m,rows,h,g,maps,_=load(index[p]["392"][model])
            assert (product,side,m)==(p,392,model)
            pred[model]=read_jsonl(parent_file(prev,"predictions.jsonl"))
            paired(pred[model],rows+h)
            heat=maps[:,NAMES.index("b16")]
            for j,r in enumerate(pred[model]):
                win=propose(heat[j],heat[j])[0]
                assert win==r["windows"]
                if model=="3B":
                    assert spread_order(win)==r["spread"]
            x[model]=heat
            for key in ("b16","b20"):
                z[f"{model}.{key}"]=reduce(maps[:,NAMES.index(key)],2)
        n=len(rows)
        pos,neg=g["pos"],g["neg"]
        tiny=g["tiny"][pos]
        counts=mask_cells([rows[i] for i in pos],14)
        same=np.array([a["windows"]==b["windows"] for a,b in zip(pred["3B"],pred["7B"],strict=True)])
        assert int(same.sum())==read(run)["same"]
        hit={}
        for size in ("3B","7B"):
            loc={}
            for where in ("hot","mirror"):
                ix=np.array([pred[size][i]["windows"][where] for i in pos])
                loc[where]=np.take_along_axis(counts,ix,axis=1).sum(-1)>0
            hit[size]=loc
        u,v=(hit[m]["hot"] for m in ("3B","7B"))
        windows.append(dict(product=p,dev=n-16,same=int(same[16:n].sum()),n_tiny=int(tiny.sum()),
                            hit3=int(u[tiny].sum()),hit7=int(v[tiny].sum()),
                            loc_up=int((~u&v&tiny).sum()),loc_down=int((u&~v&tiny).sum()),
                            mirror3=int(hit["3B"]["mirror"][tiny].sum()),mirror7=int(hit["7B"]["mirror"][tiny].sum())))
        for model in ("3B","7B"):
            src=pred[model]
            for key in ("full","uniform"):
                z[f"{model}.{key}"]=np.array([r["scores"][key] for r in src])
            for selector in (["3B"] if model=="3B" else ["3B","7B"]):
                prefix=f"{model}.{selector}."
                for key in ("hot@16","hot@49","mirror@16","mirror@49","replace"):
                    field=key if model=="3B" else selector+"."+key
                    z[prefix+key]=np.array([r["scores"][field] for r in src])
                z[prefix+"residual"]=z[prefix+"hot@49"]-z[prefix+"replace"]
                z[prefix+"difference"]=z[prefix+"hot@49"]-z[prefix+"mirror@49"]
                z[prefix+"sum16"]=standard(z[prefix+"residual"])+standard(z[model+".b16"])
                z[prefix+"sum20"]=standard(z[prefix+"residual"])+standard(z[model+".b20"])
            z[f"{model}.direct_pair"]=standard(z[f"{model}.b16"])+standard(z[f"{model}.b20"])
        for key in ("hot@16","hot@49","mirror@16","mirror@49","replace","residual"):
            assert np.array_equal(z["7B.3B."+key][same],z["7B.7B."+key][same])
        for key,v in z.items():
            data.append(dict(product=p,arm=key,**analyze(v,g,n)))
        plans=[("3B.full","7B.full"),("3B.uniform","7B.uniform")]
        for op in ("hot@16","hot@49","mirror@16","mirror@49","residual"):
            plans.extend([("3B.3B."+op,"7B.3B."+op),("7B.3B."+op,"7B.7B."+op)])
        for a,b in [("3B","3B"),("7B","3B"),("7B","7B")]:
            suffix=f"{a}.{b}."
            for k in (16,49):
                plans.append((a+".full",suffix+f"hot@{k}"))
                plans.append((suffix+f"mirror@{k}",suffix+f"hot@{k}"))
            plans.append((suffix+"hot@49",suffix+"residual"))
            plans.append((a+".b16",suffix+"sum16"))
            plans.append((a+".direct_pair",suffix+"sum16"))
        for a,b in plans:
            effects.append(dict(product=p,left=a,right=b,**changes(z[a],z[b],g)))
        save(p+".json",dict(ids=[r["id"] for r in rows+h],scores={k:v.tolist() for k,v in z.items()}))
    assert set(source)==set(P)
    total=[];pairs=[];metrics=[]
    for key in z:
        q=[r for r in data if r["arm"]==key]
        d=dict(arm=key)
        for k in "n_pos n_neg n_tiny tp fp micro n win tie near_win near_tie".split():
            d[k]=sum(s[k] for s in q)
        for k in "auc_all tiny_roc05 all_roc05 visible_minus_hidden v_norm h_norm".split():
            d[k]=np.mean([s[k] for s in q])
        total.append(d)
        print(key,*(round(d[k],3) for k in "auc_all tiny_roc05 micro fp win tie".split()))
        metrics.append(metric("M03","six-dev",key,"macro_auc",d["auc_all"],"fraction","macro.csv"))
    for a,b in plans:
        q=[r for r in effects if (r["left"],r["right"])==(a,b)]
        assert len(q)==6
        row=dict(left=a,right=b,mae=np.mean([r["mae"] for r in q]))
        for k in "changed tiny_up tiny_down pos_up pos_down neg_up neg_down".split():
            row[k]=sum(r[k] for r in q)
        pairs.append(row)
    table("products.csv",data)
    table("macro.csv",total)
    table("paired.csv",pairs)
    table("effects.csv",effects)
    table("windows.csv",windows)
    dump_metrics(metrics)
    save("summary.json",dict(source=source,n=506,labels="model.proposal.arm, resolution 392",
                             exposure="3B proposals on 7B require prior 3B execution; 7B on itself uses one tower",
                             transfer="model includes both language and vision, no isolated LM attribution",
                             timing="sharding for quality only"))


if __name__=="__main__":
    main()
