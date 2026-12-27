"""RI01. Paired fidelity to the donor, the receiver and the task are three different questions."""
from collections import defaultdict
import numpy as np

from claimkey.score import MODELS,get,letters
from common import expired,save
from identical.freeze import restore
from scorecard import parents,read,table


def template(d):
    t=d["views"][0]
    end="".join(f"{k}. {a}\n" for k,a in zip("ABCD",t["options"],strict=True))
    assert t["prompt"].endswith(end)
    return t["prompt"][:-len(end)],tuple(sorted(t["options"]))


def groups(row,pilots,categories):
    stem,key=template(row)
    out=["all",row["source"],"known_prompt" if (stem,key) in pilots else "new_prompt",
         "known_product" if (row["source"],row["category"]) in categories else "new_product"]
    task=row["task"]
    if task in ("analysis","object"):
        out.append("normal")
        if task=="analysis":
            out.append("color" if "color" in stem.lower() else
                       "material" if "material" in stem.lower() else "other_attribute")
        else:
            out.append("object")
    else:
        out.extend(("abnormal",task))
    return out


def top(records,arm,vocab,panel):
    out=[]
    for (d,r),x in zip(panel,records,strict=True):
        assert d["uid"]==x["uid"] and d["digests"]==[z["image"] for z in x["cases"]]
        out.append([[vocab.index(t) if t in vocab[:4] else -1
                     for t in u["arms"][arm]["top"]] for u in x["cases"]])
    ans=np.asarray(out)
    assert ans.shape==(105,2,2) and ans.min()>=0
    return ans


def compare(z,t,y,q):
    same=t==y
    hits=z==q
    conflict=~same
    both=hits.all((1,2))
    return dict(n=q.size,pairs=len(z),hits=hits.sum(),four=both.sum(),
        donor_hits=(t==q).sum(),donor_four=(t==q).all((1,2)).sum(),receiver_hits=(y==q).sum(),
        receiver_four=(y==q).all((1,2)).sum(),same_donor=(z==t).sum(),same_rec=(z==y).sum(),
        conflict=conflict.sum(),take_donor=((z==t)&conflict).sum(),stay=((z==y)&conflict).sum(),
        new_correct=(hits&(y!=q)&(t!=q)).sum(),break_both=((~hits)&(y==q)&(t==q)).sum(),
        four_no_donor=(both&~(t==q).all((1,2))).sum(),four_no_rec=(both&~(y==q).all((1,2))).sum())


def main():
    ids=parents()
    frozen=ids[0]
    assert read(ids[5])["inputs"]==ids[:5]
    data=restore(frozen)
    pilot=[x for x,_ in data if x["pilot"]]
    panel=[(x,r) for x,r in data if not x["pilot"]]
    assert len(pilot)==24 and len(panel)==105
    tags={template(x) for x in pilot}
    cat={(x["source"],x["category"]) for x in pilot}
    subsets=defaultdict(list)
    for j,(x,_) in enumerate(panel):
        for g in groups(x,tags,cat):
            subsets[g].append(j)
    scope=[dict(group=g,pairs=len(ix),templates=len({template(panel[q][0]) for q in ix}),
                products=len({(panel[q][0]["source"],panel[q][0]["category"]) for q in ix}),
                seen_template=sum(template(panel[q][0]) in tags for q in ix),
                seen_product=sum((panel[q][0]["source"],panel[q][0]["category"]) in cat for q in ix))
              for g,ix in subsets.items()]
    truth=letters(panel)
    full={}
    tests={}
    for m,sid,did in zip(MODELS,ids[1:3],ids[3:5],strict=True):
        expired()
        h=read(sid)
        assert h["model"]==m==read(did)["model"] and read(did)["tokens"]==h["tokens"]
        assert h["inputs"][0]==frozen and read(did)["inputs"][7]==sid
        vocab=h["tokens"]
        raw=get(sid,"keys.jsonl")
        reports=get(did,"claims.jsonl")
        full[m]=top(raw,"full",vocab,panel)
        for a in ("local.full.cue","other.full.cue","other.mean.cue","other.full.logit","other.full.pc","none"):
            tests[m,a]=top(reports,a,vocab,panel)
    out=[]
    for (m,a),z in tests.items():
        donor=MODELS[1-MODELS.index(m)]
        for g,ix in subsets.items():
            out.append(dict(group=g,receiver=m,counterpart=donor,arm=a,
                       **compare(z[ix],full[donor][ix],full[m][ix],truth[ix])))
    table("scope.csv",scope)
    table("transfer.csv",out)
    save("summary.json",dict(inputs=ids,n=len(panel),distinct_images=len({a for d,_ in data for a in d["digests"]}),
         templates=len(tags),arms=len(tests),groups=len(subsets)))


if __name__=="__main__":
    main()
