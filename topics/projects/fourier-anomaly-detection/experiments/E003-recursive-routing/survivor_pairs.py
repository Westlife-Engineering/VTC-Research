"""D93. Frozen within-product shuffled image weights for negative controls only."""
from collections import Counter, defaultdict
import json
import os
from pathlib import Path
import sys
import numpy as np

from control import E,R,sha,get,digest,put
from map_store import Evidence, expand
from paired import check
from runio import product,rows,grouped
import study as st
from tables import output


FILES=["assignment.json","links.jsonl","summary.json","groups.csv"]


def config():
    return dict(name="D93",program="survivor_pairs.py",kind="analysis",parents=["R00a1","Q09","D09"],
                pred=[],code=["paired.py","map_store.py","tables.py","test_survivor_pairs.py"],
                samples=["support","A","calibration"],outputs=FILES,seed=42,decision="records/R93.md",
                reserve_bytes=100_000_000)


def score(d):
    check(d.shape[-2:]==(4,576) and d.dtype==np.float32 and 0<=d.min()<=d.max()<=2,"physical fields")
    merger=d[...,0,:].astype(np.float64)
    b=(merger+d[...,1,:])+d[...,3,:]
    first=np.argmax(b,axis=-1)
    v=b.max(axis=-1)
    np.put_along_axis(b,np.expand_dims(first,-1),-np.inf,axis=-1)
    return np.stack([v,v+b.max(axis=-1),merger.max(axis=-1)],axis=-1)


def numerators(normal,query):
    check(normal.ndim==2 and normal.shape[1]==3 and query.shape==(3,),"order statistics")
    return [int(x) for x in 1+np.count_nonzero(normal>=query,axis=0)]


def assign(samples,observed):
    groups=defaultdict(list)
    for s in samples:
        groups[product(s),s["role"]].append(s["id"])
    check(len(samples)==len({s["id"] for s in samples})==len(observed),"identities")
    rng=np.random.Generator(np.random.PCG64(42))
    by_product=defaultdict(dict)
    links=[]
    stats=[]
    for (key,role),group in sorted(groups.items()):
        check(role in ("A","calibration"),"control scope")
        ids=sorted(group)
        order=rng.permutation(len(ids)).tolist()
        check(sorted(order)==list(range(len(ids))),"permutation")
        before,after=Counter(),Counter()
        change=[0,0,0]
        fixed=0
        for j,i in enumerate(order):
            sid,did=ids[j],ids[i]
            visual,values=observed[sid]
            source,targets=observed[did]
            check(visual not in by_product[key],"ambiguous visual key")
            by_product[key][visual]=targets
            fixed+=int(sid==did)
            before[tuple(values)]+=1
            after[tuple(targets)]+=1
            for k in range(3):
                change[k]+=int(values[k]!=targets[k])
            links.append(dict(product=key,role=role,id=sid,visual=visual,donor=did,donor_visual=source,
                              numerators=values,assigned=targets))
        check(before==after,"joint histogram")
        stats.append(dict(product=key,role=role,n=len(ids),fixed=fixed,unique=len(before),
                          b1_changed=change[0],b2_changed=change[1],a1_changed=change[2]))
    return dict(by_product),links,stats


def main(path):
    state=get(path)
    check(os.environ.get("CUDA_VISIBLE_DEVICES")=="" and state["config"]==config(),"diagnostic config")
    support=grouped(rows(["support"]))
    samples=rows(["A","calibration"])
    certificate=R/"bank/certified.json"
    cert=get(certificate)["products"]
    old=get(st.path_for("D09","out/summary.json"))
    check(old["certificate"]==sha(certificate) and old["products"].keys()==cert.keys()==support.keys(),
          "certified banks")
    normal={}
    for key,images in support.items():
        folder=R/"bank"/key
        check(sha(folder/"normal.npy")==cert[key]==old["products"][key]["normal"] and
              sha(folder/"verified.json")==old["products"][key]["source"],"historical support")
        refs=get(folder/"verified.json")["refs"]
        check([x["id"] for x in refs]==[s["id"] for s in images] and len(images) in (12,32),"support order")
        normal[key]=score(np.load(folder/"normal.npy",allow_pickle=False))
        check(normal[key].shape==(len(images),3),"LOO")
    observed={}
    with Evidence("Q09") as evidence:
        check(st.info("Q09")[2]["receipt"]==state["receipts"]["Q09"],"query source")
        for i,item in enumerate(samples):
            if i%500==0:
                st.check_stop()
            key,sid=product(item),item["id"]
            record=evidence.index[sid]
            check(record["n"]==len(normal[key]) and record["role"]==item["role"] and
                  record["key"]==key and len(record["visual"])==64,"query identity")
            fields=expand(evidence.read(item,full=True)["maxima"])
            observed[sid]=(record["visual"],numerators(normal[key],score(fields)))
    assignment,links,stats=assign(samples,observed)
    check(len(assignment)==27 and len(links)==12221 and len(stats)==54,"scope")
    out=path.parent/"out"
    out.mkdir()
    put(out/"assignment.json",assignment,new=True)
    with (out/"links.jsonl").open("x") as f:
        for z in links:
            f.write(json.dumps(z,ensure_ascii=False,sort_keys=True,separators=(",",":"))+"\n")
    output(out,"groups",stats)
    put(out/"summary.json",dict(seed=42,roles=Counter(s["role"] for s in samples),groups=len(stats),
        images=len(links),fixed=sum(x["fixed"] for x in stats),bank=sha(certificate),
        samples=state["samples"],inputs=state["receipts"],normal=digest({k:v.tolist() for k,v in normal.items()}),
        outputs={k:sha(out/k) for k in FILES if k!="summary.json"}),new=True)
    print("assigned",len(links),"rows",flush=True)


if __name__=="__main__":
    main(Path(sys.argv[1]))
