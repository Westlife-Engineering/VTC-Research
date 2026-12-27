"""L02. Match H01 and score counterfactual routes; masks are strictly post-prediction."""
import numpy as np
from common import PRODUCTS,EXPAND,expired,save,sha,parent_file,paired,read_jsonl
from evidence.verify import groups,mask_cells,load_map
from scorecard import parents,read,table
from support.area import score
from vision.analyze import reduce
from windows.policies import policies,scaling


def load(run):
    h=read(run,"protocol.json")
    assert not h["pilot"] and h["side"]==672
    p=h["product"]
    rows,hid,g,refs=groups(p)
    order=rows+hid
    assert h["ids"]==[r["id"] for r in order] and h["references"]==[r["id"] for r in refs]
    pred=read_jsonl(parent_file(run,"predictions.jsonl"))
    paired(pred,order)
    vec=np.load(parent_file(run,"maps.npy"),allow_pickle=False)
    assert vec.shape==(len(order),4,576) and np.isfinite(vec).all()
    assert all(sha(x.tobytes())==v["sha"] and v["baseline"]==0 for x,v in zip(vec,pred,strict=True))
    cells=np.array(h["image_cells"])
    ranks=np.array([r["order"] for r in pred])
    assert np.all(np.sort(ranks)==np.arange(36))
    measure=np.sort(vec[:,0,cells],axis=-1)[:,:,-2:].mean(-1)
    assert np.array_equal(np.argsort(-measure,kind="stable"),ranks)
    return p,rows,hid,g,ranks,cells,dict(zip(h["blocks"],vec.transpose(1,0,2)))


def main():
    h01,*runs=parents()
    controls=read(h01)["index"]
    breakdown=[]; matches=[]; index={}; fit={}
    for run in runs:
        expired()
        p,rows,h,g,order,cells,full=load(run)
        assert p not in index
        index[p]=run
        s=read(run)
        for key,v in s["stats"].items():
            matches.append(dict(product=p,condition=key,n=s["n"],**v))
        fit[p]={k:scaling(x) for k,x in full.items()}
        q,side,rs,hs,_,names,base=load_map(controls[p]["392"])
        ids=[r["id"] for r in rows+h]
        assert p==q and ids==[r["id"] for r in rs+hs]
        tiny={k:mask_cells([rows[i] for i in g["pos"]],k//28) for k in (392,672)}
        raw={}
        def add(name,x,side,k):
            key=f"{name}@{side}.k{k}"
            scores=reduce(x,k)
            assert np.isfinite(scores).all() and key not in raw
            raw[key]=scores.tolist()
            d,_=score(p,side,rows,g,tiny[side],x,key,k)
            breakdown.append(d)
        for k in (16,20,24):
            add(f"fixed.{k}",base[:,names.index(f"{k}.raw.eight")],392,2)
        for name,x in policies(rows+h,order,cells,full):
            for k in [2,6]:
                add(name,x,672,k)
        save(p+".json",dict(ids=ids,values=raw))
    assert set(index)==set(PRODUCTS+EXPAND)
    table("checks.csv",matches)
    table("products.csv",breakdown)
    total=[]
    for key in raw:
        rows=[d for d in breakdown if d["arm"]==key]
        assert len(rows)==6
        merged=dict(arm=key)
        for k in "n_tiny n_pos n_neg n near_n micro tp fp win tie near_win near_tie tiny_hit tiny_hit_alert null".split():
            merged[k]=sum(r[k] for r in rows)
        for k in "auc_all tiny_roc05 tiny_pixel".split():
            merged[k]=float(np.mean([r[k] for r in rows]))
        total.append(merged)
        if key.startswith(("fixed.","heat.9.")):
            print(key,*[round(merged[t],4) for t in ("auc_all","micro","fp","tiny_roc05","win","near_win","tiny_hit")])
    table("all.csv",total)
    save("summary.json",dict(index=index,scales=fit,methods=len(total),n=sum(read(r)["n"] for r in runs)))


if __name__=="__main__":
    main()
