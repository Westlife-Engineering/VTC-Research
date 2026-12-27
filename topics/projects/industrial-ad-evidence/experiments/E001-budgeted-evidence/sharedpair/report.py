"""MD02 paired comparisons. All metrics condition on the same crop, answer and prompt."""
import numpy as np
import pandas as pd
from common import OUT,parent_file,read_jsonl,save
from scorecard import parents,read,table
from sharedpair.vocab import test
from sharedpair.metrics import decode,tables,METRICS
from sharedpair.design import CODES,WORDS

PAIRS=(("task","half"),("task","both"),("task","anti"),("task","uniform"),("task","rgb"),
       ("half","shape"),("half","colour"),("both","half"),("rgb","both"),("split","wrong"),
       ("split","normal"),("both","background"),("shape","colour"),("both","full"),("half","full"),
       ("task","full"),("uniform","full"),("rgb","full"),("background","full"))


def events(pilot,shards):
    full={(r["id"],r["s"],r["k"]):r for r in read_jsonl(parent_file(pilot,"events.jsonl"))}
    assert len(full)==96
    data={}
    for i,r in enumerate(shards):
        cfg=read(r)
        assert cfg["shard"]==i and cfg["inputs"][1]==pilot
        assert cfg["labels"]==read(pilot)["labels"] and cfg["full"]==384
        for e in read_jsonl(parent_file(r,"events.jsonl")):
            key=e["id"],e["s"],e["k"]
            assert key not in data
            old=full[key]
            assert all(e[k]==old[k] for k in ("id","s","k","product","j","base","window","sites","rgb"))
            obs=e["arms"]
            obs["full"]=old["obs"]
            for tag,shape,colour in (("task","shape","colour"),("anti","colour","shape")):
                obs[tag]={k:v for arm,targets in ((shape,("line","dot")),(colour,("red","blue")))
                                 for k,v in obs[arm].items() if k.split(".")[0] in targets}
            data[key]=e
    assert set(data)==set(full)
    return data


def bootstrap(people):
    rng=np.random.default_rng(7811)
    weights=np.zeros((8192,len(people)))
    for p,g in people.groupby("product"):
        ids=g.index.to_numpy()
        assert len(ids)==4
        weights[:,ids]=rng.multinomial(4,[.25]*4,size=len(weights))
    return weights/len(people)


def main():
    pilot,shard0,shard1,gate,vocab=parents()[:5]
    assert read(gate)["proceed"] and read(vocab)["inputs"][0]==pilot
    labels=read(pilot)["labels"]
    data=events(pilot,(shard0,shard1))
    rows=[];tokens=[]
    for method in next(iter(data.values()))["arms"]:
        measures=[(r,r["arms"][method]) for r in data.values()]
        for meta,obs in measures:
            rows.extend(decode(meta,labels,method,obs))
        for item in test(measures,labels):
            tokens.append(dict(arm=method,**item))
    table("tokens.csv",tokens)
    allrows=pd.DataFrame(rows)
    assert allrows.id.nunique()==24 and allrows.groupby(["arm","id"]).size().eq(32).all()
    assert not allrows.duplicated(["arm","id","s","k","header","question"]).any()
    tables(allrows,"layout")
    people=allrows[["product","id"]].drop_duplicates().sort_values(["product","id"]).reset_index(drop=True)
    wb=bootstrap(people)
    keys=["product","id","s","k","header","question","conflict"]
    arms={tag:group.set_index(keys)[list(METRICS)].sort_index()
          for tag,group in allrows.groupby("arm")}
    assert all(v.index.equals(arms["full"].index) for v in arms.values())
    # Each of two pre-fixed diagonal allocations is a separate joint evaluation.
    arms["half"]=(arms["split"]+arms["complement"])/2
    idx=arms["full"].index
    results=[];breakdown=[];retain=[]
    for cond in (0,1):
        used=(idx.get_level_values("conflict")==cond)
        quality={k:v.iloc[used] for k,v in arms.items()}
        for tag,v in quality.items():
            f=quality["full"].joint
            m=v.joint
            retained=f*m
            retain.append(dict(conflict=cond,arm=tag,n=len(m),people=len(people),
                         correct=m.sum(),both_full=retained.sum(),saved=((1-f)*m).sum(),
                         lost=(f*(1-m)).sum(),failed=((1-f)*(1-m)).sum(),
                         only_shape=(v["shape"]-m).sum(),only_colour=(v.colour-m).sum(),
                         **{k0:x for k0,x in v.mean().items()}))
        for a,b in PAIRS:
            va,vb=quality[a],quality[b]
            d=va-vb
            by=d.groupby("id").mean().reindex(people.id)
            assert not by.isna().any().any()
            draws=wb@by.joint.values
            main=dict(conflict=cond,arm=a,base=b)
            cond_full=quality["full"].joint
            # One side is deterministic on each event for every comparison.
            assert "half" not in (a,b) or (a=="half")!=(b=="half")
            g=va.joint*(1-vb.joint)
            l=vb.joint*(1-va.joint)
            assert np.isclose(g.sum()-l.sum(),d.joint.sum())
            lo,hi=np.quantile(draws,[.025,.975])
            results.append(dict(**main,gain=g.sum(),loss=l.sum(),n=len(g),
                    gain_full=(cond_full*g).sum(),loss_full=(cond_full*l).sum(),
                    up=sum(by.joint>0),down=sum(by.joint<0),lo=lo,hi=hi,
                    **{k:v for k,v in d.mean().items()}))
            for p,grp in d.groupby("product"):
                breakdown.append(dict(**main,product=p,**{k:v for k,v in grp.mean().items()}))
    table("retention.csv",retain)
    table("compare.csv",results)
    table("product-effects.csv",breakdown)
    save("summary.json",dict(inputs=parents(),labels=labels,seed=7811,draws=len(wb),people=len(people),
                             pairs_per_arm=len(idx),gpu_calls=2*3840,arms=list(arms)))


if __name__=="__main__":
    main()
