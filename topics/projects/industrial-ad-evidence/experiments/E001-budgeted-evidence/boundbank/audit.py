"""DINO15b. Score both cheap-only and refined paths against the archived DINO2 tensors."""
from collections import Counter
import numpy as np
from common import expired,parent_file,read_jsonl,save
from contrast.score import P
from evidence.verify import groups
from scorecard import read,parents,table,roc_weights,dump_metrics,metric
from accelerated.verify import exclusive
from accelerated.tail import bootstrap
from scale.score import alerts
from smalltower.score import load
from timing import stat
from boundbank.bank import scatter,KEYS,LIMITS,METHODS,SEED

ARMS=(*METHODS,*(k+".cheap" for k in METHODS[1:]))


def analysis(run):
    cfg=read(run)
    side=cfg["side"];n=side//28;count=(n*2)**2
    assert tuple(cfg["arms"])==ARMS and cfg["products"]==list(P)
    assert cfg["seed"]==SEED and tuple(cfg["limits"])==LIMITS and cfg["keys"]==KEYS
    assert cfg["margin"]==.0002 and cfg["gap"]<cfg["margin"] and cfg["max_error"]<2e-6
    uuid,samples=exclusive(run)
    raw=read_jsonl(parent_file(run,"timing.jsonl"))
    i=0
    aligned={k:[] for k in ARMS}
    rows=[];details=[];setup=[]
    for p in P:
        expired()
        row,h,g,refs=groups(p)
        rows.extend(row[16:])
        a=read(run,p+".json")
        assert a["ids"]==[r["id"] for r in row] and a["reference"]==[r["id"] for r in refs]
        assert a["indices"]["scatter"]==scatter(n).tolist()
        for ids in a["indices"].values():
            assert len(ids)==len(set(ids))==KEYS and 0<=min(ids)<=max(ids)<count*8
        source=a["source"]
        old=read(source,"design.json")
        assert old["ids"]==a["ids"]+[r["id"] for r in h] and old["refs"]==a["reference"]
        dense=load(source,"half",side)[:len(row),-1,2].max(-1)
        loc=np.argsort(-dense,kind="stable")[:,:2]
        gold=np.take_along_axis(dense,loc,axis=1).astype(float)
        target=gold.mean(1)
        base=target>target[:16].max()
        setup.extend(a["setup"])
        logs={k:[] for k in ARMS}
        for j,r in enumerate(row):
            offset=j%len(ARMS)
            order=ARMS[offset:]+ARMS[:offset]
            first={}
            for phase in (("fit",) if j<16 else ("forward","reverse")):
                for k in order:
                    e=raw[i];i+=1
                    assert (e["phase"],e["index"],e["id"],e["product"],e["arm"])==(phase,j,r["id"],p,k)
                    assert np.mean(e["values"])==a["scores"][k][j]==e["raw"] and e["ms"]>0
                    assert len(set(e["loc"]))==2 and 0<=min(e["loc"])<=max(e["loc"])<n*n
                    if k.endswith(".cheap"):
                        assert (e["rounds"],e["work"],e["last"])==(0,0,0)
                        assert e["raw"]+.0002>=target[j]
                    elif k=="all":
                        assert (e["rounds"],e["work"],e["last"])==(1,count,count)
                    else:
                        seq=[64,256,count][:e["rounds"]]
                        assert 0<e["rounds"]<=3 and sum(seq)==e["work"] and seq[-1]==e["last"]
                    if phase=="reverse":
                        assert all(e[t]==first[k][t] for t in ("loc","values","last","work","raw"))
                        aligned[k].append((first[k],e))
                    else:
                        logs[k].append(e)
                        first[k]=e
                order=order[::-1]
        pos,neg=g["pos"],g["neg"]
        tiny=pos[g["tiny"][pos]]
        for k in ARMS:
            scores=np.asarray(a["scores"][k])
            cut=scores[:16].max()
            flag=scores>cut
            changed=flag!=base
            where=np.asarray([e["loc"] for e in logs[k]])
            vals=np.asarray([e["values"] for e in logs[k]])
            errors=abs(scores-target)
            loc_diff=(where!=loc).any(axis=1)
            if k in METHODS:
                assert errors.max()<2e-6 and abs(vals-gold).max()<2e-6
            details.append(dict(side=side,product=p,arm=k,cut=cut,full_cut=target[:16].max(),
                n=len(row)-16,n_tiny=len(tiny),n_pos=len(pos),n_neg=len(neg),
                alert_diff=changed[16:].sum(),max_error=errors.max(),mean_error=errors[16:].mean(),
                max_peak_error=abs(vals-gold).max(),score_diff=(errors>0).sum(),
                loc_diff=loc_diff.sum(),loc_dev=loc_diff[16:].sum(),first_dev=(where[16:,0]!=loc[16:,0]).sum(),
                micro=flag[tiny].sum(),tp=flag[pos].sum(),fp=flag[neg].sum(),
                m14=alerts(scores[tiny,None]>scores[neg],14).mean(),roc05=roc_weights(scores,neg)[tiny].mean(),
                mean_ms=np.mean([e["ms"] for pair in aligned[k][-len(row)+16:] for e in pair]),
                work=np.mean([e["work"] for e in logs[k][16:]])))
    assert i==len(raw)==cfg["requests"]+len(P)*16*len(ARMS)
    assert len(rows)==506 and all(len(v)==len(rows) for v in aligned.values())
    w=bootstrap(rows)/len(rows)
    summary=[];pairs=[];ms={}
    for k in ARMS:
        d=[r for r in details if r["arm"]==k]
        b=[r for r in setup if r["arm"]==k.split(".")[0]]
        parts=[x for pair in aligned[k] for x in pair]
        ms[k]=np.array([e["ms"] for e in parts]).reshape(-1,2)
        turns=Counter(pair[0]["last"] for pair in aligned[k])
        summary.append(dict(side=side,arm=k,**stat(ms[k].flatten()),forward=ms[k][:,0].mean(),
            reverse=ms[k][:,1].mean(),n64=turns[64],n256=turns[256],full=turns[count],
            work=np.mean([e["work"] for e in parts]),peak=max(e["extra_peak"] for e in parts)/2**20,
            build_ms=np.mean([r["setup_ms"] for r in b]),keys_mib=np.mean([r["full"] for r in b])/2**20,
            extra_mib=np.mean([r["extra"] for r in b])/2**20,
            **{z:sum(r[z] for r in d) for z in ("score_diff","loc_diff","loc_dev","first_dev","alert_diff","tp","micro","fp")},
            **{z:np.mean([r[z] for r in d]) for z in ("m14","roc05")},
            **{z:max(r[z] for r in d) for z in ("max_error","max_peak_error")}))
        print(k,*(round(summary[-1][z],5) for z in "mean_ms p95_ms work n64 n256 full score_diff loc_diff alert_diff micro fp m14".split()))
    for k,other in (("t4","all"),("t4","scatter"),("t4","farthest"),("scatter","farthest"),
                    ("scatter","all"),("farthest","all")):
        diff=ms[k]-ms[other]
        lo,hi=np.percentile(w@diff.mean(1),[2.5,97.5])
        pairs.append(dict(side=side,arm=k,base=other,delta=diff.mean(),lo=lo,hi=hi,
            forward=diff[:,0].mean(),reverse=diff[:,1].mean(),wins=int((diff.mean(1)<0).sum())))
    return dict(run=run,side=side,uuid=uuid,samples=samples,total=i),summary,details,pairs,setup


def main():
    meta=[];summary=[];details=[];pairs=[];setup=[]
    for run in parents():
        x,y,z,m,s=analysis(run)
        meta.append(x);summary+=y;details+=z;pairs+=m
        setup.extend(dict(side=x["side"],**r) for r in s)
    table("all.csv",summary)
    table("products.csv",details)
    table("paired.csv",pairs)
    table("setup.csv",setup)
    dump_metrics([metric("DINO15","dev",str(r["side"])+"."+r["arm"],"feature_to_host",r["mean_ms"],"ms","all.csv") for r in summary])
    save("summary.json",dict(audited=meta,items=506,fit=96,arms=ARMS,paired_bootstrap=4096))


if __name__=="__main__":
    main()
