"""DINO54e. Open development labels only after matching accepted anonymous predictions."""
from collections import defaultdict
import hmac
import numpy as np
from blind.guard import PRODUCTS,fetch,digest,require
from common import expired,save
from evidence.verify import mask_pixels
from reexpand.split_cross import BOOT,draw
from reexpand.stage import Route
from reexpand.timing_split import expected
from scorecard import parents,read,table,metric,dump_metrics
from sealstage.accept import pixels
from sealstage.rules import ARMS,ASSET,GROUPS,binary,panel_for,trusted
from timing import stat

ROUTES=dict(zip(ARMS,(Route(784,11),Route(784,11,3,11,392,"mean")),strict=True))
PHASES=("forward","reverse")
ENDPOINTS=("micro","half","hit","fp","tp","all_half","pure","pure_all")


def release(gate,source,head,live,dense):
    require(gate["accepted"] is True and gate["labels_read"] is False,"approval")
    require((source,head,live,dense,ASSET)==tuple(gate[k] for k in ("source","head","live","dense","asset")),"run binding")
    require(sum(b["agreements"] for b in gate["checks"])==1012 and len(gate["checks"])==6,"coverage")


def inputs():
    audit,source,head,live,dense,old=parents()[:6]
    receipt=trusted(audit,"DINO54d-accept")
    gate=fetch(receipt,"accept.json")
    release(gate,source,head,live,dense)
    require(read(audit)["receipt"]==receipt[1]["accept.json"]["sha256"],"receipt")
    manifest,panel=panel_for(source)
    require(gate["panel"]==manifest[1]["panel.json"]["sha256"],"panel")
    require(gate["model"]==trusted(head,"DINO54a-head")[1]["head.npz"]["sha256"],"head")
    require(read(head)["source"]==old,"dense anchor")
    sets=[]
    for mode,job in (("live",live),("dense",dense)):
        chain=trusted(job,"DINO54c-"+mode)
        pred=fetch(chain,"seal.json")
        require(gate[mode+"_seal"]==chain[1]["seal.json"]["sha256"] and pred["model"]==gate["model"]
            and all(pred[k]==gate[k] for k in ("asset","actor","wrapper","panel")),"seal changed")
        sets.append(pred)
    x=pixels(chain,pred)
    # Everything above is invariant to the hidden data.
    labels=fetch(manifest,"private/labels.json")
    key=bytes.fromhex(fetch(manifest,"private/shuffle.json")["key"])
    require(digest(key)==read(source)["key_commit"],"shuffle commitment")
    def token(scope,value):
        return hmac.digest(key,(scope+"|"+value).encode(),"sha256").hex()[:32]
    require(set(labels)=={v for b in panel for k in GROUPS for v in b[k]} and len(labels)==827,"ticket union")
    for k in ("original","group"):
        require(len(set(v[k] for v in labels.values()))==827,"unit")
    require([b["batch"] for b in panel]==sorted((b["batch"] for b in panel),key=lambda v:token("batch-order",v)),"batches")
    for b in panel:
        require(b["dev"]==sorted(b["dev"],key=lambda u:token("query-order",u)),"query order")
        for slot in GROUPS:
            for uid in b[slot]:
                z=labels[uid]
                require(z["batch"]==b["batch"]==token("batch",z["product"]) and z["slot"]==slot,"role binding")
                require(token("request",z["original"])==uid,"ticket binding")
                require(slot=="dev" or z["area"]==z["label"]==z["tiny"]==0,"normal samples")
    return gate,panel,labels,*sets,x,old


def history(b,labels,p,g,h,head,old):
    meta=read(old,p+".json")
    def ids(k):
        return [labels[u]["original"] for u in b[k]]
    n=len(b["dev"])
    for tag,seq in (("train",meta["ids"][:16]),("ref",meta["refs"]),("donors",meta["rest"][:len(b["donors"])])):
        require(ids(tag)==seq,"reference or setup order")
    require(sorted(ids("dev"))==sorted(meta["ids"][16:16+n]),"query set")
    oldids=meta["ids"]+meta["rest"]
    lookup={i:j for j,i in enumerate(oldids)}
    require(len(lookup)==len(oldids),"unique history")
    rows=[]
    with np.load(binary(trusted(old,"DINO43a-0"),p+".npz"),allow_pickle=False) as z, \
            np.load(binary(trusted(head,"DINO54a-head"),p+".npz"),allow_pickle=False) as t:
        ranks=np.argsort(-z["aligned"],axis=1,kind="stable")
        for arm,route in ROUTES.items():
            require(t[arm+".id"].tolist()==oldids,"head scope")
            s,ix,near,tap,ref=[z[route.name+"."+name] for name in ("s","ix","near","third","support")]
            point=t[arm+".six"]
            rules=g["init"]["rules"][arm]
            require(rules["train"]==s[:16].tolist(),"training normals")
            require(rules["donors"]==s[[lookup[v] for v in ids("donors")]].tolist(),"surrogate thresholds")
            require(rules["chosen"]==digest(ref.astype("<u2").tobytes()),"reference layout")
            count=0
            for e in h["events"]:
                if e["arm"]!=arm:
                    continue
                i=lookup[labels[e["ticket"]]["original"]]
                mask=expected(ranks[i],392).astype("<u2").tobytes() if route.begin else b""
                require(e["selection"]==digest(mask),"selection")
                require(e["score"]==s[i] and e["ix"]==ix[i].tolist(),"dense regression")
                require(e["neighborhood"]==digest(near[i].tobytes()) and e["tap"]==digest(tap[i].tobytes()),"features")
                require(e["center"]==point[i].tolist(),"six-head regression")
                count+=1
            require(count==n,"dense query count")
            rows.append(dict(product=p,arm=arm,observed=count,cal=len(b["donors"]),training=16,reference=8,
                        cut=rules["cut"],strict=rules["strict"],sd=rules["sd"],mean=rules["mean"]))
    return rows


def marks(r,rec,ids,flag):
    truth=bool(r["label"])
    tiny=r["tiny"]
    coverage=0.
    if truth:
        coverage=np.isin(ids,rec,assume_unique=True).sum()/len(rec)
    pure=coverage>=.5
    return np.array([flag and tiny,flag and pure and tiny,flag and coverage>0 and tiny,
                     flag and not truth,flag and truth,flag and pure,tiny and pure,pure],bool)


def extract(gate,panel,labels,a,z,y,old):
    seen=[]
    setup=[];logs=[];values={}
    for b,g,h in zip(panel,a["batches"],z["batches"],strict=True):
        expired()
        p=labels[b["dev"][0]]["product"]
        seen.append(p)
        require(b["batch"]==g["batch"]==h["batch"],"sequence")
        setup+=history(b,labels,p,g,h,gate["head"],old)
        rows=[labels[u] for u in b["dev"]]
        valid={}
        for uid,r in zip(b["dev"],rows,strict=True):
            require(r["product"]==p and (r["label"]==1)==(r["area"]>0),"labels")
            require(r["tiny"]==(0<r["area"]*400<1024**2),"tiny")
            if r["label"]:
                yy,xx=mask_pixels(r["mask_path"],r["mask_sha256"])
                valid[uid]=yy*1024+xx
                require(len(yy)==r["area"],"area")
        dense={(v["arm"],v["ticket"]):v for v in h["events"]}
        for arm in ARMS:
            events=[e for e in g["events"] if e["arm"]==arm and e["phase"] in PHASES]
            fwd={e["ticket"]:e for e in events if e["phase"]=="forward"}
            rev={e["ticket"]:e for e in events if e["phase"]=="reverse"}
            for uid in b["dev"]:
                for v in (fwd[uid],rev[uid]):
                    logs.append(dict(product=p,arm=arm,phase=v["phase"],rounds=v["rounds"],work=v["work"],
                                     alert=v["alert"],**v["latency"]))
            for rule in ("alert","strict"):
                flags=np.array([fwd[u][rule] for u in b["dev"]])
                stats=np.stack([marks(labels[u],valid.get(u),y[dense[arm,u]["pixels"]],flag)
                              for u,flag in zip(b["dev"],flags,strict=True)])
                latency=np.array([[q[u]["latency"]["ms"] for q in (fwd,rev)] for u in b["dev"]])
                values[p,arm,rule]=rows,stats,latency,flags
    require(sorted(seen)==sorted(PRODUCTS),"six products")
    return setup,logs,values


def score(values):
    by=[];macro=[];pairs=[]
    rng=np.random.default_rng(5405)
    for rule in ("alert","strict"):
        active={}
        sims=[]
        for p in PRODUCTS:
            for arm in ARMS:
                rows,m,c,flags=values[p,arm,rule]
                row=dict(arm=arm,rule=rule,product=p,n=len(rows),tiny=sum(v["tiny"] for v in rows),
                    pos=sum(v["label"] for v in rows),alerts=flags.sum(),**dict(zip(ENDPOINTS,m.sum(0),strict=True)))
                require(row["alerts"]==row["tp"]+row["fp"],"alarms")
                by.append(row)
                active[p,arm]=m,c,flags
            sims.append(draw(rng,rows))
        draws=np.concatenate(sims,1)
        def joined(arm):
            return tuple(np.concatenate(v) for v in zip(*(active[p,arm] for p in PRODUCTS),strict=True))
        for arm in ARMS:
            data=[r for r in by if (r["arm"],r["rule"])==(arm,rule)]
            d={k:sum(r[k] for r in data) for k in data[0] if k not in ("arm","rule","product")}
            require((d["n"],d["tiny"],d["pos"])==(506,213,275),"dev counts")
            macro.append(dict(arm=arm,rule=rule,**d))
        a,c,f=joined("compressed")
        b,d,g=joined("native")
        for j,name in enumerate((*ENDPOINTS,"ms")):
            if name=="ms":
                if rule=="strict":
                    continue
                diff=(c-d).mean(1)/len(c)
                up=down=common=single=None
            else:
                diff=a[:,j].astype(int)-b[:,j].astype(int)
                up=int((diff>0).sum());down=int((diff<0).sum())
                common=diff[f&g].sum() if not name.startswith("pure") else None
                single=diff.sum()-common if common is not None else None
            lo,hi=np.quantile(draws@diff,[.025,.975])
            pairs.append(dict(rule=rule,endpoint=name,delta=diff.sum(),low=lo,high=hi,up=up,down=down,
                        common=common,single=single))
    return by,macro,pairs


def speed(logs):
    out=[]
    for arm in ARMS:
        for p in ("all",*PRODUCTS):
            for phase in ("both",*PHASES):
                q=[v for v in logs if arm==v["arm"] and (p=="all" or p==v["product"]) and (phase=="both" or phase==v["phase"])]
                out.append(dict(arm=arm,phase=phase,product=p,**stat([v["ms"] for v in q]),
                              p99_ms=np.percentile([v["ms"] for v in q],99),work=np.mean([v["work"] for v in q]),
                              alerts=sum(v["alert"] for v in q),fallback=sum(v["rounds"]==3 for v in q),
                              peak=max(v["peak_mib"] for v in q)))
    return out


def main():
    gate,panel,labels,a,z,y,old=inputs()
    setup,logs,values=extract(gate,panel,labels,a,z,y,old)
    by,macro,paired=score(values)
    table("setup.csv",setup)
    table("macro.csv",macro)
    table("by.csv",by)
    table("paired.csv",paired)
    table("speed.csv",speed(logs))
    save("summary.json",dict(accept=parents()[0],bindings=gate,history=old,bootstrap=BOOT,seed=5405,dense_match=1012,
          boundary="Live timing includes the second-largest rule only. Strict is replay. Excludes file handling, IPC, hashes, startup.",
          assumptions="Stratified product x tiny/non-tiny/negative resampling conditional on setup. Development only."))
    dump_metrics([metric("DINO54e","six-dev",v["arm"]+"."+v["rule"],"half",v["half"],"items","macro.csv") for v in macro])


if __name__=="__main__":
    main()
