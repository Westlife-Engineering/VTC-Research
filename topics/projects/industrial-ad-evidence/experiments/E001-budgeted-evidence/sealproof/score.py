"""D65d. Connect development labels only after approval of both isolated streams."""
import hmac
import json
import numpy as np
from blind.guard import PRODUCTS,digest,fetch,require,stable
from common import expired,save
from evidence.verify import mask_pixels
from reexpand.timing_split import expected
from scorecard import parents,read,table,metric,dump_metrics
from sealproof.attest_event import ARMS,decode
from sealproof.custody import verified,SLOTS
from sealstage.rules import binary,trusted
from timing import stat

NAMES={"s672":"f0.s672.b11","s784":"s784.b11","m392":"s784.b11.l3-11.n392.mean.none.aligned"}
POINTS={"s784":"native.six","m392":"compressed.six"}
FIELDS=("micro","tp","fp","half","hit","all_half","pure","cover","pure_cover")
SEED=42
BOOT=10000


def release(inputs):
    audit,export,check,build,pilot,live,dense,source,medium,head=inputs
    decision=trusted(audit,"DINO65c-accept")
    accept=fetch(decision,"accepted.json")
    require(accept["complete"] is True and read(audit)["accepted"]==decision[1]["accepted.json"]["sha256"],"approval")
    require((accept["build"],accept["export"],accept["check"])==(build,export,check),"approved setup")
    require(accept["source"]==dict(probe=pilot,live=live,dense=dense),"approved sessions")
    require(read(build)["contract"]==accept["contract"] and read(build)["head"]==head,"model lock")
    require(read(head)["source"]==source and read(medium)["sources"][0]==source,"history")
    chain,panel,rgb=verified(export,check)
    require(accept["panel"]==chain[1]["panel.json"]["sha256"] and
            accept["rgb"]==chain[1]["private/rgb.json"]["sha256"],"material lock")
    for name in ("labels","shuffle"):
        require(accept["locks"][name]==chain[1]["private/"+name+".json"]["sha256"],"label receipt")
    logs={}
    for i,(mode,job,tag,n) in enumerate((("probe",pilot,"DINO65b2-",146),("live",live,"DINO65b3-",3552),
                                           ("dense",dense,"DINO65b3-",1854))):
        record=accept["checks"][i]
        require((record["run"],record["mode"],record["count"])==(job,mode,n),"run lock")
        session=trusted(job,tag+mode)
        require(session[1]["journal.jsonl"]["sha256"]==record["journal"],"journal lock")
        logs[mode]=[json.loads(raw) for raw in binary(session,"journal.jsonl").read_bytes().splitlines()]
        require(len(logs[mode])==n,"coverage")
    # Every approval and byte binding above is independent of the private product mapping.
    labels=fetch(chain,"private/labels.json")
    secret=bytes.fromhex(fetch(chain,"private/shuffle.json")["key"])
    require(digest(secret)==read(export)["key_commit"],"shuffle commitment")
    def token(scope,value):
        return hmac.digest(secret,(scope+"|"+value).encode(),"sha256").hex()[:32]
    require(len(labels)==829 and set(rgb)==set(labels),"ticket space")
    for field in ("group","original"):
        require(len({r[field] for r in labels.values()})==829,"unique physical inputs")
    for b in panel:
        for slot in SLOTS:
            for q in b[slot]:
                v=labels[q]
                require(v["slot"]==slot and q==token("request",v["original"]) and
                        b["batch"]==v["batch"]==token("batch",v["product"]),"identity")
                require(slot=="dev" or v["label"]==v["area"]==v["tiny"]==0,"normal identity")
    return panel,labels,logs,fetch(trusted(live,"DINO65b3-live"),"settings.json")


def datasets(log):
    samples={}
    banks={}
    events={}
    for row in log:
        req=row["input"];v=row["response"]["result"]
        phase=req["phase"]
        if phase=="sample":
            samples[req["ticket"]]=v["scores"]
        elif phase=="support":
            if v is not None:
                banks[req["batch"]]=v
        else:
            events[req["ticket"],req["arm"],phase]=(v,row["roundtrip_ms"])
    return samples,banks,events


def history(p,b,labels,dense,old,middle,head):
    samples,banks,data=dense
    meta=read(old,p+".json")
    other=read(middle,p+".json")
    require(meta["ids"]==other["ids"] and meta["refs"]+meta["rest"]==other["members"],"gallery order")
    def original(s):
        return [labels[t]["original"] for t in b[s]]
    require(original("ref")==meta["refs"] and original("train")==meta["ids"][:16],"support")
    require(original("donors")==meta["rest"][:len(b["donors"])],"threshold donors")
    require(set(original("dev"))==set(meta["ids"][16:16+len(b["dev"])]),"query set")
    index={q:j for j,q in enumerate(meta["ids"]+meta["rest"])}
    lookup={q:index[labels[q]["original"]] for slot in ("train","dev","donors") for q in b[slot]}
    with np.load(binary(trusted(old,"DINO43a-0"),p+".npz")) as f,\
         np.load(binary(trusted(middle,"DINO64a1-672"),p+".npz")) as g,\
         np.load(binary(trusted(head,"DINO54a-head"),p+".npz")) as h:
        ranks=np.argsort(-f["aligned"],axis=1,kind="stable")
        for k in ARMS:
            prior=f if k!="s672" else g
            s,ix,near,tap=[prior[NAMES[k]+"."+a] for a in ("s","ix","near","third")]
            ref=f[NAMES[k]+".support"].astype("<u2").tobytes() if k=="m392" else b""
            require(banks[b["batch"]]["selection"][k]==digest(ref),"reference selection replay")
            for q in b["train"]+b["donors"]:
                require(s[lookup[q]]==samples[q][k],"scale and threshold score replay")
            for q in b["dev"]:
                j=lookup[q]
                v=data[q,k,"dense"][0]
                require(s[j]==v["score"] and ix[j].tolist()==v["ix"],"score or peak replay")
                require(decode(v["near"],"<f4",(2,9)).tobytes()==near[j].tobytes(),"neighborhood replay")
                require(decode(v["tap"],"<f2",(2,384)).tobytes()==tap[j].tobytes(),"tap replay")
                if k!="s672":
                    require(v["center"]==h[POINTS[k]][j].tolist(),"ensemble replay")
                keep=expected(ranks[j],392).astype("<u2").tobytes() if k=="m392" else b""
                require(v["selection"]==digest(keep),"query selection replay")


def scores(row,pixels,flag,mask):
    tiny=bool(row["tiny"])
    pos=bool(row["label"])
    c=float(np.isin(pixels,mask,assume_unique=True).sum()/len(mask)) if pos else 0.
    return [tiny and flag,pos and flag,not pos and flag,tiny and flag and c>=.5,
          tiny and flag and c>0,pos and flag and c>=.5,tiny and c>=.5,
          c*tiny*flag,c*tiny]


def extract(panel,labels,logs,settings,old,middle,head):
    live=datasets(logs["live"])
    dense=datasets(logs["dense"])
    stats=[];speed=[];setup=[];details={};targets={}
    for b in panel:
        expired()
        p=labels[b["dev"][0]]["product"]
        history(p,b,labels,dense,old,middle,head)
        ids=b["dev"]
        rows=[labels[q] for q in ids]
        require(p not in targets and p in PRODUCTS,"unique product")
        targets[p]=rows
        masks={}
        for q,r in zip(ids,rows,strict=True):
            require(p==r["product"] and bool(r["label"])==(r["area"]>0),"query label")
            require(bool(r["tiny"])==(0<r["area"]*400<1024**2),"tiny definition")
            if r["area"]:
                y,x=mask_pixels(r["mask_path"],r["mask_sha256"])
                masks[q]=y*1024+x
                require(len(x)==r["area"],"area")
        for k in ARMS:
            params=settings[b["batch"]][k]
            setup.append(dict(product=p,arm=k,n=len(ids),scale=16,references=8,donors=len(b["donors"]),**params))
            times=[];outputs=[]
            for q,r in zip(ids,rows,strict=True):
                vals=[]
                for phase in ("forward","reverse"):
                    v,elapsed=live[2][q,k,phase]
                    vals.append(v["latency"]["ms"])
                    speed.append(dict(arm=k,product=p,phase=phase,positive=int(r["label"]),tiny=int(r["tiny"]),
                           roundtrip=elapsed,alert=int(v["alert"]),work=v["work"],rounds=v["rounds"],**v["latency"]))
                times.append(vals)
                v=dense[2][q,k,"dense"][0]
                ids_out=decode(v["ordered"],"<i4",(2048,))
                outputs.append([scores(r,ids_out,v[rule],masks.get(q)) for rule in ("alert","strict")])
            for j,rule in enumerate(("alert","strict")):
                m=np.asarray(outputs,float)[:,j]
                flags=np.array([live[2][q,k,"forward"][0][rule] for q in ids])
                details[p,k,rule]=(m,np.array(times),flags)
                rec=dict(arm=k,rule=rule,product=p,n=len(ids),tiny=sum(x["tiny"] for x in rows),
                         positive=sum(x["label"] for x in rows),**dict(zip(FIELDS,m.sum(0),strict=True)))
                require(flags.sum()==rec["tp"]+rec["fp"],"total positives")
                stats.append(rec)
    require(set(targets)==set(PRODUCTS),"missing product")
    return targets,setup,speed,stats,details


def contrasts(labels,details):
    rng=np.random.default_rng(SEED)
    weights=[]
    for p in PRODUCTS:
        records=labels[p]
        w=np.zeros((BOOT,len(records)),dtype=np.int16)
        tiny=np.array([r["tiny"] for r in records],bool)
        pos=np.array([r["label"] for r in records],bool)
        for idx in (tiny,pos&~tiny,~pos):
            count=int(idx.sum())
            if count:
                w[:,idx]=rng.multinomial(count,np.ones(count)/count,size=BOOT)
        weights.append(w)
    draw=np.concatenate(weights,axis=1)
    assert draw.shape==(BOOT,506)
    out=[]
    for rule in ("alert","strict"):
        def combine(k):
            return tuple(np.concatenate(vec) for vec in zip(*(details[p,k,rule] for p in PRODUCTS),strict=True))
        counts=np.array([sum(r["tiny"] for r in labels[p]) for p in PRODUCTS],float)
        for ref in ("s672","s784"):
            a,c,f=combine("m392")
            b,d,g=combine(ref)
            for i,field in enumerate((*FIELDS,"ms")):
                if field=="ms":
                    if rule=="strict":
                        continue
                    diff=(c-d).mean(axis=1)/len(c)
                else:
                    diff=a[:,i]-b[:,i]
                per=np.array([z.sum() for z in np.split(diff,np.cumsum([len(labels[p]) for p in PRODUCTS])[:-1])])
                lo,hi=np.quantile(draw@diff,[.025,.975])
                discrete=field not in ("cover","pure_cover","ms")
                split=field not in ("pure","pure_cover","ms")
                up=int((diff>0).sum()) if discrete else None
                down=int((diff<0).sum()) if discrete else None
                common=diff[f&g].sum() if split else None
                out.append(dict(arm="m392",ref=ref,rule=rule,outcome=field,delta=diff.sum(),lo=lo,hi=hi,
                      up=up,down=down,common=common,single=diff.sum()-common if split else None,
                      positive=int((per>0).sum()),min_loo=diff.sum()-per.max() if field!="ms" else None))
                if field in ("half","micro","hit","pure","cover","pure_cover"):
                    sizes=np.repeat(counts,[len(labels[p]) for p in PRODUCTS])
                    x=100*diff/len(PRODUCTS)/sizes
                    lo,hi=np.quantile(draw@x,[.025,.975])
                    out.append(dict(arm="m392",ref=ref,rule=rule,outcome=field+"_pp",
                          delta=x.sum(),lo=lo,hi=hi,up=None,down=None,common=None,single=None,
                          positive=int((per>0).sum()),min_loo=100*np.min((np.sum(per/counts)-per/counts)/5)))
    return out


def run():
    inputs=parents()[:10]
    panel,labels,logs,settings=release(inputs)
    targets,setup,speed,by,detail=extract(panel,labels,logs,settings,*inputs[7:])
    pairs=contrasts(targets,detail)
    macro=[];timing=[];scenarios=[]
    for k in ARMS:
        for rule in ("alert","strict"):
            rows=[v for v in by if (v["arm"],v["rule"])==(k,rule)]
            m={f:sum(r[f] for r in rows) for f in ("n","positive","tiny",*FIELDS)}
            assert (m["n"],m["positive"],m["tiny"])==(506,275,213)
            for field in ("half","micro","hit","pure","cover","pure_cover"):
                m[field+"_pp"]=100*np.mean([r[field]/r["tiny"] for r in rows])
            macro.append(dict(arm=k,rule=rule,**m))
        for p in ("all",*PRODUCTS):
            for phase in ("both","forward","reverse"):
                items=[v for v in speed if v["arm"]==k and (p=="all" or v["product"]==p)
                       and (phase=="both" or v["phase"]==phase)]
                ms=[v["ms"] for v in items]
                timing.append(dict(arm=k,product=p,phase=phase,**stat(ms),p99_ms=np.percentile(ms,99),
                          peak=max(v["peak_mib"] for v in items),fallback=sum(v["rounds"]==3 for v in items),
                          mean_work=np.mean([v["work"] for v in items]),roundtrip_ms=np.mean([v["roundtrip"] for v in items])))
        for g in ("normal","anomaly","tiny"):
            x=[v for v in speed if v["arm"]==k and
               (not v["positive"] if g=="normal" else v["positive"] if g=="anomaly" else v["tiny"])]
            scenarios.append(dict(arm=k,group=g,**stat([v["ms"] for v in x]),
                                  rate=np.mean([v["alert"] for v in x])))
    for name,block in (("macro",macro),("by",by),("paired",pairs),("timing",timing),("strata",scenarios),("setup",setup)):
        table(name+".csv",block)
    dump_metrics([metric("DINO65d","six-dev",r["arm"],"half",int(r["half"]),"items","macro.csv")
                  for r in macro if r["rule"]=="alert"])
    save("summary.json",dict(accepted=inputs[0],input_sources=inputs[1:],observations=1518,seed=SEED,bootstrap=BOOT,
             support_anchors=18,fit_anchors=825,head_anchors=1012,
             design="Per-item pairs, resample within product and label class after fixing all normal roles. "
                    "Mean timing across two visits. Only nominal rule executed live. Strict policy evaluated via dense.",
             limit="Development only. Reused products, head blends six leave-one-out predictors, donors from training."))


if __name__=="__main__":
    run()
