"""Paired changes of route effects when relocating edits on the same crop."""
from collections import defaultdict
import pandas as pd
import numpy as np
from scorecard import parents,read,table
from common import OUT,save,parent_file,read_jsonl
from sharedpair.boundscore import score,SPEC,draws


def contrast(past,now):
    keys=["id","header","question","conflict","s","k","j","product"]
    def arms(df):
        u={m:g.set_index(keys)[["joint","shape","colour"]].sort_index() for m,g in df.groupby("arm")}
        u["background_mean"]=(u["drop_edge"]+u["drop_corner"])/2
        u["copy"]=(u["first"]+u["second"])/2
        return u
    aa,bb=arms(past),arms(now)
    people=now[["product","id"]].drop_duplicates().sort_values(["product","id"]).reset_index(drop=True)
    birth=draws(people)
    idx=aa["both"].index
    assert all(b.index.equals(idx) for b in list(aa.values())+list(bb.values()))
    out=[];panel=[]
    for c in (0,1):
        used=idx.get_level_values("conflict")==c
        for a,b in SPEC:
            if not all(x in aa and x in bb for x in (a,b)):
                continue
            x=(aa[a]-aa[b]).iloc[used]
            y=(bb[a]-bb[b]).iloc[used]
            for key in ("joint","shape","colour"):
                u=x[key].groupby("id").mean().reindex(people.id)
                v=y[key].groupby("id").mean().reindex(people.id)
                lo,hi=np.quantile(birth@(v-u).values,[.025,.975])
                wins=(u>0)&(v>0)
                out.append(dict(arm=a,base=b,conflict=c,endpoint=key,original=u.mean(),shifted=v.mean(),
                      delta=(v-u).mean(),lo=lo,hi=hi,originally_up=sum(u>0),shifted_up=sum(v>0),
                      reproduced=wins.sum(),lost=((u>0)&(v<0)).sum(),down=((u<0)&(v<0)).sum()))
                for phase,z in (("original",x),("moved",y)):
                    # The line or dot is above the colour for even j before applying the vertical reflection.
                    top=(z.index.get_level_values("j")%2==0) == (phase=="original")
                    for val in (True,False):
                        panel.append(dict(arm=a,base=b,conflict=c,endpoint=key,phase=phase,shape_above=val,
                                      delta=z[key].iloc[top==val].mean()))
    table("location.csv",out)
    table("above.csv",panel)


def main():
    left,right,old0,old1,baseline=parents()[:5]
    data={}
    labels=read(left)["labels"]
    for job,prev in ((left,old0),(right,old1)):
        assert read(job)["inputs"][1:3]==[prev,baseline]
        assert read(job)["labels"]==labels
        old={(r["id"],r["s"],r["k"]):r for r in read_jsonl(parent_file(prev,"events.jsonl"))}
        for row in read_jsonl(parent_file(job,"events.jsonl")):
            key=(row["id"],row["s"],row["k"])
            assert key not in data
            ref=old.pop(key)
            assert row["source"]==ref["rgb"] and row["base"]==ref["base"]
            assert [[z for z in sorted(56^i for i in g)] for g in ref["sites"]]==row["sites"]
            assert row["sites"]==[sorted(g) for g in row["picked"]]
            data[key]=row
        assert not old
    summary=score(data,labels,"moved",SPEC)
    contrast(pd.read_csv(parent_file(baseline,"bound-cases.csv")),pd.read_csv(OUT/"moved-cases.csv"))
    save("summary.json",dict(inputs=parents(),moved=True,**summary))


if __name__=="__main__":
    main()
