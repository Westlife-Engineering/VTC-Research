"""NU03. Split centered-score deviations into common and image-dependent changes."""
import numpy as np

from common import expired,parent_file,read_jsonl,save
from identical.freeze import LIMIT,restore
from identical.grade import aggregate,contrast
from learnmerge.evaluate import MODES,fitcheck
from learnmerge.score import PAIRS,METHODS
from multitask.grade import bootstrap
from scorecard import parents,read,table,dump_metrics,metric


def components(p,q):
    """Two images, two orders, K option logits per observation."""
    assert p.shape==q.shape and p.ndim==3 and p.shape[:2]==(2,2)
    p,q = (x-x.mean(-1,keepdims=True) for x in (p,q))
    diff = (p[0]-p[1])/2
    pred = (q[0]-q[1])/2
    residual = q-p
    mean2 = lambda x:np.mean(np.square(x))
    state = mean2(residual)
    common = mean2(residual.mean(0))
    change = mean2(pred-diff)
    assert abs(state-common-change)<1e-9
    return dict(state=state,common=common,change=change,var=mean2(diff),power=mean2(pred),
                cov=np.mean(diff*pred),l1=np.abs(pred-diff).mean())


def decompose(case,d):
    views = {len(v["options"]) for v in d["views"]}
    k, = views
    scores = {arm:np.array([[u["scores"][:k] for u in image["arms"][arm]["answers"]]
                             for image in case["cases"]],dtype=float) for arm in METHODS}
    return {arm:components(scores["full"],z) for arm,z in scores.items()}


def assemble(new,old,frozen):
    h = read(new)
    r = read(old)
    assert h["model"]==r["model"] and h["part"]==r["part"] and h["frozen"]==r["frozen"]==frozen
    assert h["base"]==old and h["tokens"]==r["tokens"] and h["calls"]==10*h["n"]+2
    assert not h["overlap"]
    reference = read_jsonl(parent_file(old,"cases.jsonl"))
    result = read_jsonl(parent_file(new,"cases.jsonl"))
    assert len(result)==h["n"]==r["n"]
    data = []
    for (d,rows),a,b in zip(restore(frozen,h["part"]),reference,result,strict=True):
        expired()
        assert d["uid"]==a["uid"]==b["uid"] and [r["sha256"] for r in rows]==d["digests"]
        for y,x,source in zip(b["cases"],a["cases"],d["digests"],strict=True):
            assert all(x[k]==y[k] for k in ("image","visual","repair","template","positions","ids"))
            assert x["image"]==source and y["arms"]["both"]["content"]==x["arms"]["mean"]["content"]
            for arm in ("both",*MODES):
                c = y["arms"][arm]
                assert c["selected"]==x["arms"]["mean"]["selected"]
                assert all(0<len(u["tokens"])<=8 and len(u["scores"])==len(h["tokens"]) and
                           np.isfinite(u["scores"]).all() for u in c["answers"])
            for arm in ("mean","full"):
                y["arms"][arm] = x["arms"][arm]
        assert b["cases"][0]["ids"]==b["cases"][1]["ids"]
        data.append((d,{k:contrast(d,b,k,h["tokens"]) for k in METHODS},decompose(b,d)))
    return h,data


def summary(g,k):
    vals = [q[k] for d,x,q in g]
    state,common,change,var,power,cov,l1 = [np.mean([v[z] for v in vals]) for z in
                                            ("state","common","change","var","power","cov","l1")]
    assert np.isclose(state,common+change)
    return dict(state_rms=np.sqrt(state),common_rms=np.sqrt(common),change_rms=np.sqrt(change),
                target_rms=np.sqrt(var),pred_rms=np.sqrt(power),
                slope=cov/var if var>0 else "",cos=cov/np.sqrt(var*power) if var*power>0 else "",
                l1=l1)


def evaluate(data,model):
    overview,errors,paired = [],[],[]
    for task in ("all",*LIMIT):
        g = [v for v in data if task in ("all",v[0]["task"])]
        if not g:
            continue
        meta = dict(model=model,task=task,n=len(g))
        idx = bootstrap([d["task"]+"/"+d["source"] for d,o,z in g])
        for k in METHODS:
            overview.append(dict(**meta,arm=k,**aggregate(g,k)))
            errors.append(dict(**meta,arm=k,**summary(g,k)))
        for left,right in PAIRS:
            for kind in ("hits","four","sepboth","evidence","state","common","change"):
                flag = kind in ("state","common","change")
                total = kind in ("hits","four","sepboth")
                op = np.sum if total else np.mean
                dif = np.array([a[right][kind]-a[left][kind] for d,x,y in g for a in (y if flag else x,)])
                low,high = np.percentile(op(dif[idx],axis=1),[2.5,97.5])
                paired.append(dict(**meta,base=left,arm=right,measure=kind,delta=op(dif),
                                   up=int((dif>0).sum()),down=int((dif<0).sum()),low=low,high=high))
    return overview,errors,paired


def main():
    ids = parents()
    h,data = assemble(*ids[:3])
    assert h["training"]==ids[3:7]
    fitcheck(h["training"])
    rows,errs,paired = evaluate(data,h["model"])
    table("reading.csv",rows)
    table("errors.csv",errs)
    table("paired.csv",paired)
    dump_metrics([metric("equaltext transfer "+h["model"],"mmad",r["arm"],"all four",r["four"],
                         "correct","reading.csv") for r in rows if r["task"]=="all"])
    save("summary.json",dict(inputs=ids,model=h["model"],n=len(data),part=h["part"],methods=METHODS,
                             bootstrap=4096,seed=2481))


if __name__=="__main__":
    main()
