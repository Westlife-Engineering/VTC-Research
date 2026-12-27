"""G01 score-only. Evaluate interventions and conditional donor-label contrasts."""
from collections import defaultdict
import json
import numpy as np
from common import OUT, PRODUCTS, EXPAND, parent_file, read_jsonl, paired, product_rows, metrics, save
from vision.analyze import reduce
from bias.pair_score import write_table


def analyze(run):
    plan=json.loads(parent_file(run,"design.json").read_text())
    product=plan["config"]["product"]
    groups=product_rows(product,"manifest" if product in PRODUCTS else "extension")
    f=len(groups["fit"])
    queries=groups["fit"]+groups["dev"]
    raw=read_jsonl(parent_file(run,"predictions.jsonl"))
    paired(raw,queries)
    lm=np.array([[r["lm"][k] for k in plan["variants"]] for r in raw])
    maps=np.load(parent_file(run,"maps.npy"),allow_pickle=False)
    assert np.isfinite(maps).all()
    assert maps.shape==(len(raw),len(plan["variants"]),len(plan["names"]),576)
    scores=np.concatenate([lm[...,None], reduce(maps,2)],axis=-1)
    lookup={r["id"]:j for j,r in enumerate(queries)}
    matches=np.array([[lookup[idx] for idx in r["donors"]] for r in raw])
    assert np.all(np.sort(matches,axis=0)==np.arange(len(raw))[:,None])
    assert (matches[:f]<f).all() and (matches[f:]>=f).all()
    assert (matches!=np.arange(len(raw))[:,None]).all()
    y=np.array([r["label"] for r in queries[f:]],bool)
    tiny=np.array([r["tiny"] for r in queries[f:]],bool)
    label=y[matches[f:]-f]
    both=label.any(1) & (~label).any(1)
    table=[]
    donor=[]
    for i,name in enumerate(["lm"]+plan["names"]):
        pred=scores[:,:,i]
        ctrl=pred[f:,0]
        base,alarm=metrics(ctrl,y,tiny,pred[:f,0])
        for j,k in enumerate(plan["variants"]):
            q=pred[f:,j]
            result,aa=metrics(q,y,tiny,pred[:f,j],alarm)
            fixed=q>base["cut"]
            result.update(fixed_micro=int((tiny&fixed).sum()), fixed_tp=int((y&fixed).sum()),
                          fixed_fp=int((~y&fixed).sum()),fixed_up=int((~alarm&fixed).sum()),
                          fixed_down=int((alarm&~fixed).sum()),std=float(q.std()),mad=float(abs(q-ctrl).mean()))
            table.append(dict(product=product,arm=name,variant=k,**result))
        # Within-query positive vs negative donors. No independence claimed across donors.
        swap=pred[f:,3:]
        pos=(swap[both]*label[both]).sum(1)/label[both].sum(1)
        neg=(swap[both]*~label[both]).sum(1)/(~label[both]).sum(1)
        d=pos-neg
        donor.append(dict(product=product,arm=name,n=len(d),original_gap=float(ctrl[y].mean()-ctrl[~y].mean()),
                          d_mean=float(d.mean()),d_median=float(np.median(d)),larger=int((d>0).sum()),
                          smaller=int((d<0).sum()),ties=int((d==0).sum()),
                          norm_shift=float(d.mean()/max(ctrl.std(),1e-8)),
                          mean_abs_shift=float(abs(swap-ctrl[:,None]).mean()),
                          score_sd=float(ctrl.std())))
        if name in ("b24p","lm"):
            print(product,name,*(round(v["auc"],3) for v in table[-len(plan["variants"]):]),
                  "donors",len(d), round(donor[-1]["norm_shift"],3))
    return product,table,donor


def main():
    runs=json.loads((OUT/"config.json").read_text())["parent_run_ids"]
    tables,donors,index=[],[],{}
    for run in runs:
        p,t,d=analyze(run)
        assert p not in index
        index[p]=run
        tables.extend(t)
        donors.extend(d)
    assert set(index)==set(PRODUCTS+EXPAND)
    write_table("effects.csv",tables)
    write_table("donors.csv",donors)
    save("summary.json",dict(inputs=index,queries=sum(r["n_pos"]+r["n_neg"] for r in tables
            if r["variant"]=="original" and r["arm"]=="lm"), rows=len(tables), contrasts=len(donors)))


if __name__=="__main__":
    main()
