"""OU02. Interleave image demonstrations and their codes. A second batch differs in only its pivot."""
from collections import OrderedDict
from itertools import product
import json

from batchrule.design import COLORS,FACTORS,dialog,evidence
from batchrule.freeze import retrieve
from common import sha

JOBS = {
    "rules": ("triad.full","triad.mean","triad.pivot","triad.both","triad.empty"),
    "codes": ("triad.full","triad.mean","triad.pivot","triad.both","triad.empty","triad.query"),
    "early": ("triad.full","triad.mean","triad.pivot","triad.both","triad.query"),
    "ctrl": ("pivot.full","pivot.mean","known.full","known.mean","transcript.full","transcript.mean"),
}


def units(uid,mode,phase):
    q,labels,demos = retrieve(uid)
    y = {v["ticket"]:v["state"] for v in labels}
    if mode=="rules":
        assert phase=="pilot"
        items = [dict(key=c+str(j),demo=c,query=None,flip=j) for c in COLORS for j in range(2)]
        truth = {z["key"]:"rule"+str(z["flip"]) for z in items}
    else:
        assert mode in JOBS and phase in ("pilot","rest")
        items = [dict(key=v["ticket"],demo=v["demo"],query=v,flip=0) for v in q if v["split"]==phase]
        truth = {z["key"]:y[z["key"]] for z in items}
    return items,truth,demos


def episode(x,demos,mode,arm,f):
    m,width = arm.split(".")
    text = m=="transcript"
    kind = "triad" if text else m
    script = dialog(*f,kind,mode="rule" if mode=="rules" else "code",flip=x["flip"],demos_text=text,
                    query_first=mode=="early")
    cast = {a:demos[x["demo"]][w] for a,w,_ in evidence(*f,kind)}
    cast["query"] = x["query"]
    # Names are only symbolic references, not exposed to the processor.
    refs = [(a,cast[a],196 if width in ("full",a) else 49) for t,a in script if t=="image"]
    keys = [v["ticket"] for a,v,n in refs]
    assert len(set(keys))==len(keys) and all(keys)
    total = sum(n for _,_,n in refs)
    assert total==len(refs)*(196 if width=="full" else 49)+(147 if width not in ("full","mean") else 0)
    stamp = dict(script=script,images=[(k,n) for k,(_,_,n) in zip(keys,refs,strict=True)])
    digest = sha(json.dumps(stamp,separators=(",",":"),sort_keys=True).encode())
    return digest,script,refs


def jobs(x,demos,mode):
    plan = OrderedDict()
    keys = {}
    for a in JOBS[mode]:
        u = {}
        for f in FACTORS:
            key,script,refs = episode(x,demos,mode,a,f)
            plan.setdefault(key,(a,script,refs))
            u[f] = key
        keys[a] = u
    return plan,keys
