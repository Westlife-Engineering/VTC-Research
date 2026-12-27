"""D71c. For each fixed reference composition, keep the unshifted T16 ruler across shifts."""
from collections import defaultdict
import numpy as np
from common import OUT,expired,parent_file,save
from reexpand.dense import head,centers
from reexpand.split_cross import BOOT,draw
from scale.score import alerts
from scorecard import parents,read,table
from shiftphase.design import SHIFTS,sources
from shiftphase.geometry import Ordered
from shiftphase.mixed import MENU,QUERIES
from shiftphase.mix_tables import brief
from shiftphase.score import labels

SEED=7104
VIEWS={"zero":(0,),"x7":(1,2),"x1":(5,6)}
METHODS=["base","split7","split14","all7","all14","min7","min14","avg7","avg14"]
TARGETS=("half","micro","fp","pure","cover","rank_half","flip","both_good","both_bad","both_clear",
         "both_fp","both_miss","pure_flip","rank_flip","region")


def family(name,k):
    if not k:
        return "base"
    tag="split" if name in ("ab","ba") else name
    return tag+str(abs(SHIFTS[k][-1]))


def measure(score,tr,area,cov,tiny,neg):
    flag=score>tr.max()
    hit=tiny&(cov>=.5)
    beats=score[:,None]>score[neg]
    return dict(score=score,threshold=tr.max(),flag=flag,hit=hit,half=hit&flag,beats=beats,
                rank=alerts(beats,14),sd=tr.std(),area=area,cov=cov)


def compare(v,ref,base,tiny,neg):
    # v against its own unshifted-query control ref, and v against the original bank at the same shift base.
    j=v["half"];k=ref["half"];m=base["half"]
    a,b,c=v["flag"],ref["flag"],base["flag"]
    h,g,l=v["hit"],ref["hit"],base["hit"]
    stage1=(v["score"]>base["threshold"])&l
    stage2=a&l
    net=lambda x,y:x.astype(float)-y
    p,q=v["rank"],ref["rank"]
    joint=alerts(v["beats"]&ref["beats"],14)
    region=np.zeros(len(tiny))
    region[tiny]=[np.intersect1d(u,w,assume_unique=True).size/2048 for u,w in zip(v["area"],ref["area"],strict=True)]
    normal_score=net(v["score"],base["score"])/base["sd"]
    out=dict(half=j,micro=tiny&a,fp=neg&a,pure=h,cover=v["cov"]*a,rank_half=p*h,rank_alert=p*tiny,
        flip=j!=k,both_good=j&k,both_bad=tiny&~(j|k),both_clear=tiny&~(a|b),both_miss=tiny&~(h|g),
        both_fp=neg&a&b,fp_flip=neg&(a!=b),alarm_flip=tiny&(a!=b),pure_flip=h!=g,region=region,
        rank_flip=p*h+q*g-2*joint*(h&g),gain=j&~m,loss=m&~j,shared_gain=a&c&h&~l,shared_loss=a&c&~h&l,
        signed_tiny=normal_score*tiny,signed_negative=normal_score*neg,
        cut_sd=np.full(tiny.shape,(v["threshold"]-base["threshold"])/base["sd"]/len(tiny)),
        score_net=net(stage1,m),cut_net=net(stage2,stage1),geometry_net=net(j,stage2),
        missed_at_both=tiny&~a&~b&l,shared_fp=neg&a&c,shared_negative=neg&~a&~c)
    np.testing.assert_array_equal(out["score_net"]+out["cut_net"]+out["geometry_net"],net(j,m))
    np.testing.assert_array_equal((j!=k).astype(int)+out["both_good"]+out["both_bad"],tiny.astype(int))
    return {k:v.astype(float) for k,v in out.items()}


def summary(data,tiny,neg):
    x={k:v.sum() for k,v in data.items()}
    x.update(tiny=tiny.sum(),normal=neg.sum(),m14=x["rank_alert"]/tiny.sum(),m14_half=x["rank_half"]/tiny.sum())
    return x


def methods(rows,group):
    a=defaultdict(list)
    for row in rows:
        a[tuple(row[k] for k in group)].append(row)
    out=[]
    for key,members in a.items():
        assert len(members)==6
        r=dict(zip(group,key,strict=True))
        for k in members[0]:
            if k in group or k=="product":
                continue
            r[k]=(np.mean if k in ("m14","m14_half","cut_sd") else np.sum)([x[k] for x in members])
        r.update(suppression_tiny=-r["signed_tiny"]/r["tiny"],suppression_negative=-r["signed_negative"]/r["normal"],
                 overlap=r["region"]/r["tiny"])
        assert r["tiny"]==213 and r["normal"]==231
        out.append(r)
    return out


def process(mode,p,job,prior,engine,dev,model):
    tiny,pos,truth=labels(dev)
    neg=~pos
    gt=[truth[i][2] for i in np.flatnonzero(tiny)]
    assert [r["id"] for r in dev]==read(job,p+".json")["ids"][16:]==read(prior,p+".json")["ids"]
    bins=defaultdict(list)
    detail=[]
    with np.load(parent_file(job,p+".npz")) as f,np.load(parent_file(prior,p+".npz")) as check:
        d={j:{k:f[str(j)+"."+k] for k in ("s","near","ix","third")} for j in QUERIES}
        base={}
        for u,(arm,k) in enumerate(MENU):
            expired()
            tr=d[0]["s"][:16,u]
            assert tr.std()>1e-8
            own={}
            for j in QUERIES:
                kind,y,x=SHIFTS[j]
                near=d[j]["near"][:,u]
                s=d[j]["s"][:,u]
                np.testing.assert_array_equal(near[:,:,4].astype(float).mean(1),s)
                points=centers((near.astype(float)-tr.mean())/tr.std(),d[j]["ix"][:,u],d[j]["third"][:,u],56,model)
                np.testing.assert_array_equal(points,f[f"{j}.{u}.point"])
                area=np.stack([engine(q,784,kind,y,x) for q in points[16:][tiny]])
                cov=np.zeros(len(dev))
                cov[tiny]=[np.isin(a,m,assume_unique=True).sum()/len(m) for a,m in zip(area,gt,strict=True)]
                now=measure(s[16:],tr,area,cov,tiny,neg)
                if not u:
                    b=f"{j}."+("Q" if j else "base")+".lock."
                    for key,val in (("score",s[16:]),("point",points[16:]),("cover",cov),
                                    ("half",now["half"]),("micro",now["flag"]&tiny),("fp",now["flag"]&neg)):
                        np.testing.assert_array_equal(val,check[b+key])
                    base[j]=now
                own[j]=now
                metric=compare(now,own[0],base[j],tiny,neg)
                detail.append(dict(mode=mode,product=p,arm=arm,ref=SHIFTS[k][2],query=x,**summary(metric,tiny,neg)))
                view=next(v for v,js in VIEWS.items() if j in js)
                bins[(mode,family(arm,k),view)].append(metric)
    stats=[];raw={}
    for (name,method,view),values in bins.items():
        assert len(values)==len(VIEWS[view])*(1 if method=="base" else 4 if method.startswith("split") else 2)
        z={k:np.mean([r[k] for r in values],axis=0) for k in values[0]}
        raw[name,method,view]=np.stack([z[k] for k in TARGETS],axis=1)
        stats.append(dict(mode=name,product=p,method=method,view=view,**summary(z,tiny,neg)))
    return stats,detail,raw


def compare_all(data,W):
    keys=[];values=[]
    for mode in ("mean","784"):
        for view in VIEWS:
            for a,b in [(j,"base") for j in METHODS[1:]]+[(j+"7",j+"14") for j in ("all","split","min","avg")]:
                keys.append(dict(mode=mode,view=view,method=a,ref=b))
                values.append(data[mode,a,view]-data[mode,b,view])
    mat=np.stack(values,axis=1)
    draws=(W@mat.reshape(506,-1)).reshape(BOOT,len(keys),len(TARGETS))
    lo,hi=np.percentile(draws,[2.5,97.5],axis=0)
    delta=mat.sum(0)
    for i,r in enumerate(keys):
        for j,k in enumerate(TARGETS):
            r.update({k:delta[i,j],k+"_lo":lo[i,j],k+"_hi":hi[i,j]})
        assert np.isclose(r["both_good"]+r["both_bad"],-r["flip"])
    return keys


def main():
    first=parents()[0]
    jobs=parents()[3:5]
    old=parents()[5:7]
    assert [read(j)["mode"] for j in jobs]==[read(j)["mode"] for j in old]==["mean","784"]
    controls=Ordered()
    rng=np.random.default_rng(SEED)
    stats=[];detail=[];weights=[];layers=[]
    for p,(rows,refs) in sources(first).items():
        dev=rows[16:]
        weights.append(draw(rng,dev))
        m={}
        for job,prior in zip(jobs,old,strict=True):
            cfg=read(job)
            assert cfg["first"]==first and read(prior)["source"]==cfg["source"]
            assert cfg["menu"]==list(map(list,MENU)) and cfg["queries"]==list(QUERIES)
            assert read(prior)["engine"]["source"]==controls.meta["source"]
            a,b,z=process(cfg["mode"],p,job,prior,controls,dev,head(cfg["fit"],p))
            stats.extend(a)
            detail.extend(b)
            m.update(z)
        layers.append(m)
        print(p,len(stats),flush=True)
    complete={k:np.concatenate([z[k] for z in layers]) for k in layers[0]}
    paired=compare_all(complete,np.concatenate(weights,axis=1).astype(float))
    table("by.csv",stats)
    table("arms.csv",detail)
    table("signed.csv",methods(detail,("mode","arm","ref","query")))
    aggregated=methods(stats,("mode","method","view"))
    table("all.csv",aggregated)
    brief(stats,aggregated,paired)
    table("paired.csv",paired)
    save("summary.json",dict(jobs=jobs,old=old,seed=SEED,draws=BOOT,queries=VIEWS,engine=controls.meta,
         scope="Unshifted T16 ruler per bank. Each condition averaged over signs and complementary assignments by item.",
         order="Score effect at original threshold and geometry, then changed threshold, then geometry at new decisions."))
if __name__=="__main__":
    main()
