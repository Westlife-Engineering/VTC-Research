"""Reuse D50 assignments/evaluator and revalidate against the fixed routes."""
import numpy as np
import pandas as pd
from common import OUT,expired,parent_file,save
from contrast.score import P
from learnallocation.score import batch,files,macro,ASSIGN,KEYS
from scorecard import parents,read


def main():
    model,source,prev,schedule,spatial=parents()[:5]
    info=read(model)
    assert info["source"]==source and read(spatial)["inputs"][0]==model
    allrows=[]
    for f in range(8):
        for p in P:
            expired()
            data=files(source,p,f)
            for rep in ("mean","phase"):
                rows,_=batch(source,model,p,f,rep,data,info["names"])
                allrows.extend(rows)
        print(f,len(allrows),flush=True)
    half=pd.DataFrame(allrows)
    half.to_csv(OUT/"half.csv",index=False)
    by=half.drop(columns=["side"]).groupby(ASSIGN,as_index=False).sum()
    by.to_csv(OUT/"by.csv",index=False)
    out=macro(by)
    out.to_csv(OUT/"macro.csv",index=False)
    regression=pd.read_csv(parent_file(prev,"macro.csv")).set_index(KEYS)
    origin=out[out.plan.str.startswith("fixed.")|out.plan.str.endswith("maximum")|(out.plan=="online.high4")].set_index(KEYS)
    assert len(origin)==224
    for key in ("k","R_half","T_half","R_micro","Rc_half","R_fp","random_gain","strat_gain","pure","positions","attention"):
        np.testing.assert_allclose(origin[key],regression.loc[origin.index,key],rtol=0,atol=1.e-7)
    metrics=out.drop(columns="fold").groupby(KEYS[1:]).mean()
    for col in ("R_half","random_gain","strat_gain","R_fp"):
        group=out.groupby(KEYS[1:])[col]
        metrics[col+"_min"]=group.min()
        metrics[col+"_max"]=group.max()
    metrics.reset_index().to_csv(OUT/"summary.csv",index=False)
    cols="rep loc plan k small_sel neg_sel R_micro R_fp R_half T_half Rc_half pure random_gain strat_gain positions attention macro_R_half".split()
    metrics.reset_index()[cols].to_csv(OUT/"allocation.csv",index=False)
    table=pd.read_csv(parent_file(schedule,"folds.csv"))
    stage=table[table.arm.isin(["carry.294x4.98x4","carry.196x8","carry.392x8","carry.392x1.98x7"])]
    assert len(stage)==32
    stage.groupby("arm").mean(numeric_only=True).drop(columns="fold").reset_index().to_csv(OUT/"fixed.csv",index=False)
    save("summary.json",dict(inputs=parents(),checks=len(origin),plans=len(metrics),folds=8))


if __name__=="__main__":
    main()
