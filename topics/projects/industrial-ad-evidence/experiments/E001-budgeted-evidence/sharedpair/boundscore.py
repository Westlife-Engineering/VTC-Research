"""MD03 and moved-site replication. Paired choices, same length, same content and swap."""
import numpy as np
import pandas as pd
from common import parent_file,read_jsonl,save,OUT
from scorecard import parents,read,table
from sharedpair.design import WORDS,CODES
from sharedpair.metrics import decode,METRICS,tables
from sharedpair.vocab import test

SPEC=[("drop_other","background_mean"),("drop_other","both"),("drop_other","drop_target"),
      ("drop_other","task"),("drop_other","full"),("normal_other","both"),("copy","both"),
      ("swap","both"),("average","both"),("drop_other","normal_other"),("copy","drop_other"),
      ("drop_edge","both"),("drop_corner","both"),("background_mean","both"),("both","full")]


def draws(people):
    rng=np.random.default_rng(7812)
    n=len(people)
    b=np.zeros((8192,n))
    for _,group in people.groupby("product"):
        ids=group.index.to_numpy()
        b[:,ids]=rng.multinomial(len(ids),[1/len(ids)]*len(ids),size=len(b))
    return b/n


def swaps(data):
    # Freeze the target-bearing attribute and reverse only the competing assignment.
    probe=[]
    for (i,s,k),r in data.items():
        for a,o in r["arms"].items():
            for h in CODES:
                for w in WORDS:
                    shape=w in ("line","dot")
                    target,cue=(s,k) if shape else (k,s)
                    if cue<0:
                        continue
                    def gap(p,q):
                        return data[i,p,q]["arms"][a][w+"."+h]["gap"]*(1 if h=="p" else -1)
                    y=gap(s,k)
                    change=gap(s,-k) if shape else gap(-s,k)
                    opp=gap(-s,k) if shape else gap(s,-k)
                    opp_change=gap(-s,-k)
                    polarity=1 if w in ("line","red") else -1
                    probe.append(dict(id=i,arm=a,question=w,header=h,task="shape" if shape else "colour",
                      distractor=(y-change)/2,size=abs(y-change)/2,target=polarity*target*(y+change-opp-opp_change)/4,
                      flip=int(y*change<0),tie=int(y*change==0),strict=int(min(y*target*polarity,change*target*polarity)>0)))
    return pd.DataFrame(probe)


def score(data,labels,prefix,comparisons):
    tokens=[];allitems=[]
    assert len(data)==4*len(set(k[0] for k in data))
    for method in next(iter(data.values()))["arms"]:
        measures=[(r,r["arms"][method]) for r in data.values()]
        for meta,obs in measures:
            allitems.extend(decode(meta,labels,method,obs))
        for item in test(measures,labels):
            tokens.append(dict(arm=method,**item))
    table(prefix+"-tokens.csv",tokens)
    frame=pd.DataFrame(allitems)
    tables(frame,prefix)
    swap=swaps(data)
    stat=["distractor","size","target","flip","tie","strict"]
    for col in ["task","question"]:
        swap.groupby(["arm",col])[stat].mean().reset_index().to_csv(OUT/(prefix+"-reverse-"+col+".csv"),index=False)
    people=frame[["product","id"]].drop_duplicates().sort_values(["product","id"]).reset_index(drop=True)
    wb=draws(people)
    fields=["product","id","s","k","header","question","conflict"]
    arms={tag:group.set_index(fields)[list(METRICS)].sort_index() for tag,group in frame.groupby("arm")}
    idx=arms["both"].index
    assert len(idx)==len(people)*32 and idx.is_unique and all(v.index.equals(idx) for v in arms.values())
    for tag,a,b in (("copy","first","second"),("background_mean","drop_corner","drop_edge")):
        if a in arms and b in arms:
            arms[tag]=(arms[a]+arms[b])/2
    rows=[];detail=[];level=[]
    for c in (0,1):
        sub={a:u.iloc[idx.get_level_values("conflict")==c] for a,u in arms.items()}
        for arm,x in sub.items():
            level.append(dict(arm=arm,conflict=c,n=len(x),pairs=x.joint.sum(),
                              **{k:v for k,v in x.mean().items()}))
        for a,b in comparisons:
            if a not in sub or b not in sub:
                continue
            va,vb=sub[a],sub[b]
            d=va-vb
            people_delta=d.groupby("id").mean().reindex(people.id)
            assert not people_delta.isna().any().any()
            s=people_delta.joint.values
            lo,hi=np.quantile(wb@s,[.025,.975])
            wins=va.joint*(1-vb.joint)
            losses=vb.joint*(1-va.joint)
            assert np.isclose(wins.sum()-losses.sum(),d.joint.sum())
            label=dict(conflict=c,arm=a,base=b)
            raw={k:v for k,v in d.mean().items()}
            rows.append(dict(**label,n=len(wins),gain=wins.sum(),loss=losses.sum(),
                         conserved=(va.joint*vb.joint).sum(),up=(s>0).sum(),down=(s<0).sum(),
                         lo=lo,hi=hi,**raw))
            for group in ("product","header","question"):
                for which,df in d.groupby(group):
                    detail.append(dict(**label,group=group,which=which,n=len(df),**{k:v for k,v in df.mean().items()}))
    table(prefix+"-contrast.csv",rows)
    table(prefix+"-groups.csv",detail)
    table(prefix+"-quality.csv",level)
    return dict(n=len(people),m=len(idx),methods=list(arms),seed=7812,draws=len(wb))


def main():
    left,right,pilot,prior0,prior1=parents()[:5]
    data={}
    labels=read(pilot)["labels"]
    baseline={(r["id"],r["s"],r["k"]):r for r in read_jsonl(parent_file(pilot,"events.jsonl"))}
    for cur,prior in ((left,prior0),(right,prior1)):
        assert read(cur)["inputs"][1]==prior and read(cur)["labels"]==labels
        reference={(r["id"],r["s"],r["k"]):r for r in read_jsonl(parent_file(prior,"events.jsonl"))}
        for row in read_jsonl(parent_file(cur,"events.jsonl")):
            key=(row["id"],row["s"],row["k"])
            assert key not in data
            old=reference.pop(key)
            b=baseline.pop(key)
            assert old["rgb"]==row["rgb"]==b["rgb"] and old["arms"]["both"]==row["arms"]["both"]
            assert [sorted(z) for z in row["picked"]]==row["sites"]
            row["arms"]["task"]={w+"."+h:old["arms"]["shape" if w in ("line","dot") else "colour"][w+"."+h]
                                  for h in CODES for w in WORDS}
            row["arms"]["full"]=b["obs"]
            data[key]=row
        assert not reference
    assert not baseline
    summary=score(data,labels,"bound",SPEC)
    save("summary.json",dict(inputs=parents(),**summary))


if __name__=="__main__":
    main()
