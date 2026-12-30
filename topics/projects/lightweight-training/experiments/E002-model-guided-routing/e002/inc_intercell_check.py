"""O3 / K10. CPU acceptance of X inter-cell interventions.

Recover J8 SS coordinates, K7 endpoints, menus and scores from their pinned
records. Tensor digests, row counters and numerical diagnostics are device
attestations. No weights or image towers are needed by this checker.
"""
import base64
from collections import Counter, defaultdict
import json
import math

import numpy as np

from . import inc_text_source as k7, inc_text_source_check as old
from .cohort import Sample
from .config import EXP, digest
from .inc_counterpart_check import answer, tokenizer
from .inc_label_inputs import MENUS, PARENTS, inputs, read, require
from .inc_parent import emit
from .inc_relay import selected
from .inc_wordswap import anchors, PARENT
from .questions import NONE
from .runlog import write_json

ARMS = ("11","00","10","01","mask","value")
END = {"11":"111","00":"000"}
# The first bit sets the live image. The second sets its strictly earlier
# query-image operand only. The two controls have live recipient queries.
BASE = {"11":"11","00":"00","10":"11","01":"00","mask":"11","value":"11"}
PRIOR = {"11":"11","00":"00","10":"00","01":"11","mask":None,"value":"00"}
LAYERS,HEADS,SLOTS = 28,28,24
EPS = 2e-6


def shard(sample,folder,proof):
    from . import inc_intercell as worker
    root,wave = sample.run.parent,folder.parent.name
    require(folder.parents[1]==root/"work" and tuple(worker.ARMS)==ARMS and worker.PARENT==PARENT,
            "foreign run or intervention protocol")
    split = folder/"pairs.json"
    batch = selected(sample,split)
    meta = folder/"provenance/intercell.json"
    m,fp = read(meta),digest(meta)
    model = m["model"]
    cfg = root/f"config/{wave}.queue.json"
    snap = root/f"provenance/{wave}/source.json"
    files,queue = read(snap)["files"],read(cfg)
    job, = [j for j in queue["jobs"] if j["run"]==str(folder)]
    cmd = ["e002.inc_intercell","--source",str(sample.run),"--pairs",str(split),"--model",model]
    latest = read(folder/"logs/latest.json")
    end = json.loads((folder/"logs/timing.jsonl").read_text().splitlines()[-1])
    path = folder/"answers/intercell.jsonl"
    sha,n = digest(path),len(ARMS)*4*len(batch)
    require(queue["stage"]==wave and queue["run"]==str(root) and queue["source_hash"]==digest(snap)
            and job["cmd"]==cmd==latest["argv"][-len(cmd):] and job["name"]==folder.name==latest["name"]
            and latest["passed"] and latest["code"]==0 and latest["stage"]==wave
            and job["n"]==len(batch)>0 and job["pairs_sha256"]==m["pairs_sha"]==digest(split)
            and job["data_sha256"]==sample.manifest_sha256 and model in PARENTS
            and m==worker.metadata(sample,split,model,proof) and all(files[k]==v for k,v in m["files"].items())
            and end["event"]=="end" and end["status"]=="passed" and end["fingerprint"]==fp
            and end["notes"]==dict(expected=n,answers_sha=sha,parent=PARENT),
            "shard provenance or completion")
    return model,batch,path,dict(source=digest(snap),queue=digest(cfg),meta=fp,pairs_sha=digest(split),
                                model=model,rows=n,sha256=sha)


def dose(arm,encoded):
    raw = base64.b64decode(encoded,validate=True)
    require(len(raw)==LAYERS*HEADS*4*4,"wrong dose size")
    d = np.frombuffer(raw,dtype="<f4").reshape(LAYERS,HEADS,4).astype(float)
    before,after,tv,l2 = np.moveaxis(d,-1,0)
    # A subset probability cannot move by more than total variation.
    require(np.isfinite(d).all() and d.min()>=0 and d[:,:,:3].max()<=1+EPS
            and (abs(before-after)<=tv+EPS).all(),"invalid probability or TV")
    if arm in END or arm=="value":
        require(np.array_equal(before,after) and not tv.any(),"unexpected key effect")
    if arm in END:
        require(not l2.any(),"nonzero replay dose")
    if arm=="mask":
        require(not after.any() and (abs(tv-before)<=EPS).all(),"mask leakage or wrong TV")
    return d


def trace_evidence(r,images):
    arm,t = r["arm"],r["trace"]
    require(t["cache_checked"] is True and t["checked"] is True and t["unchanged"] is True
            and t["steps"]==r["answer"]["steps"]>0 and t["edges"]==list(range(SLOTS)),
            "decode cache, live rows or strict predecessor mask")
    for key in ("live","initial","first"):
        pair = t[key]
        require(isinstance(pair,list) and len(pair)==2 and all(old.sha(h) for h in pair)
                and pair[0]!=pair[1],"invalid image trajectory digest")
    require(t["prior"]==(images[PRIOR[arm]] if PRIOR[arm] else None),"wrong prior trajectory")
    if arm in END:
        require(t["live"]==images[arm],"wrong endpoint trajectory")
    kv,changed = map(np.asarray,(t["kv_diff"],t["changed"]))
    require(kv.shape==(LAYERS,2) and changed.shape==(LAYERS,) and kv.dtype.kind==changed.dtype.kind=="i"
            and 0<=kv.min()<=kv.max()<SLOTS and 0<=changed.min()<=changed.max()<SLOTS,
            "ineligible cell count")
    if arm in END or arm=="mask":
        require(not kv.any(),"unexpected substitution")
    elif arm=="value":
        require(not kv[:,0].any() and (kv[:,1]>0).all(),"incorrect value-only operand")
    else:
        require((kv>0).all(),"incomplete K/V substitution")
    err,scale = map(np.asarray,(t["errors"],t["scales"]))
    require(err.shape==(LAYERS,3) and scale.shape==(LAYERS,2)
            and np.isfinite(err).all() and np.isfinite(scale).all() and err.min()>=0 and scale.min()>0
            and err[:,0].max()<=EPS and (err[:,1]<=.02*scale[:,0]+1e-5).all()
            and (err[:,2]<=1.005*err[:,1]+.005*scale[:,1]+1e-5).all(),"numerical error")
    if arm in END:
        require(not changed.any() and np.array_equal(scale[:,0],scale[:,1])
                and np.array_equal(err[:,1],err[:,2]),"nonidentity replay")
    return dose(arm,t["dose"]),kv,changed,err,scale


def crosscheck(rows,measured,previous):
    """A future token cannot affect an earlier image row, including across menus."""
    require(tuple(rows)==ARMS,"missing interventions")
    common = {}
    for arm,r in rows.items():
        t = r["trace"]
        base = BASE[arm]
        anchor = rows[base]["trace"]
        require(t["initial"]==anchor["initial"] and t["first"]==anchor["first"]
                and np.array_equal(measured[arm][0][0,:,0],measured[base][0][0,:,0]),
                "different first layer or first query cell")
        common[arm] = {k:v for k,v in t.items() if k!="steps"}
    require(np.array_equal(measured["10"][1][0],measured["01"][1][0])
            and measured["10"][1][0,1]==measured["value"][1][0,1],"inconsistent initial K/V counts")
    require(all(rows["11"]["trace"][k]!=rows["00"]["trace"][k] for k in ("initial","first"))
            and len({h for t in common.values() for h in t["live"]})==2*len(ARMS),
            "collapsed image trajectories")
    require(previous is None or previous==common,"visual trajectory changed with menu")
    return common


def verify(r,key,fp,prev,link,b,lm,base,ends):
    arm,m,qid = key
    parent = ends["111",m,qid][0]
    alt = ends["000",m,qid][0]
    refs = {a:ends[a,m,qid][1] for a in END.values()}
    expected = prev["selection"] if BASE[arm]=="11" else parent["source"]["selection"]
    require(r["key"]==list(key) and r["arm"]==arm and r["variant"]==m and r["question_id"]==qid
            and r["status"]=="passed" and r["test"]=="inc-intercell" and r["fingerprint"]==fp
            and r["bounds"]==b==parent["bounds"]==alt["bounds"] and r["replay"] is (arm in END)
            and r["parent"]==link==parent["parent"]==alt["parent"] and r["anchors"]==refs
            and r["source"]==parent["source"]==alt["source"] and r["selection"]==expected
            and prev["selection"]==parent["selection"]==alt["selection"]
            and math.isfinite(r["seconds"]) and r["seconds"]>=0
            and not {"ordinary","ordinary_seconds","reused_from","readers"}.intersection(r)
            and all(r[k]==prev[k]==parent[k]==alt[k] for k in
                    (*k7.IDENTITY,"body_sha256","asked_id","input","model","support")),
            "answer provenance or input")
    if arm in END:
        require(k7.response(r)==k7.response(ends[END[arm],m,qid][0])==
                (k7.response(prev) if arm=="11" else alt["ordinary"]),"K7/J8 endpoint mismatch")
    images = {"11":parent["trace"]["live"],"00":parent["source"]["kv"]}
    measured = trace_evidence(r,images)
    if arm in ("10","01","value"):
        # Until layer 1's attention is applied these are exactly the two K7
        # operands. K7 counts all 24 slots. The last slot has no successors.
        delta = np.asarray(parent["trace"]["kv_diff"][0])-measured[1][0]
        require(np.isin(delta[1:] if arm=="value" else delta,(0,1)).all(),"wrong initial K7 operand")
    return answer(r,lm,base),measured


class Layers:
    """Each dose is averaged over 23 readers before head and answer aggregation."""
    def __init__(self):
        self.n = 0
        self.sums = np.zeros((LAYERS,4))
        self.counts = np.zeros((LAYERS,4),dtype=np.int64)
        self.maxima = np.zeros((LAYERS,5))

    def add(self,measured):
        dose_,kv,changed,err,scale = measured
        self.n += 1
        self.sums += dose_.mean(axis=1)
        self.counts += np.column_stack((kv,changed,changed>0))
        self.maxima = np.maximum(self.maxima,np.column_stack((err,scale)))

    def summary(self,model,arm):
        require(self.n==1440 and (self.sums[:,0]>0).all(),"missing answers or empty attention")
        if arm not in END:
            require((self.counts[:,2]>0).all() and (self.sums[:,3]>0).all(),"inert intervention layer")
        if arm in ("10","01","mask"):
            require((self.sums[:,2]>0).all(),"unchanged attention at a layer")
        for i,(d,c,e) in enumerate(zip(self.sums/self.n,self.counts,self.maxima,strict=True),1):
            yield dict(model=model,arm=arm,layer=i,answers=self.n,eligible_rows=23*self.n,
                       strict_edges=276*self.n,changed_keys=c[0],changed_values=c[1],
                       changed_rows=c[2],changed_answers=c[3],mass_before=d[0],mass_after=d[1],
                       tv=d[2],output_l2=d[3],max_sum_error=e[0],max_stock_error=e[1],
                       max_routed_error=e[2],max_stock_scale=e[3],max_routed_scale=e[4])


def inspect_pair(sample,p,model,lm,menus,qs,coords,originals,ends,fp,path,stream,line,layers,cases):
    pid = p["pair_id"]
    d = old.successor(sample,p)
    donor = old.raster(originals,d["normal"]["view_id"])
    v = sample.items[p["visible"]["view_id"]]
    cov = np.asarray(v["coverage"],float).ravel()
    require(cov.shape==(576,) and np.isfinite(cov).all() and cov.min()>=0 and cov.sum()>0,"coverage")
    src, = [t for t in sample.by_pair[menus[pid]] if t["kind"]=="type" and t["role"]=="normal"]
    order = list(src["menu"].values())
    for side,item in sample.sides(p):
        view = item["view_id"]
        qid = view+"::type"
        data = coords[view+"::binary"]
        live = old.raster(originals,view)
        previous = None
        for m in MENUS:
            q = qs[qid][m]
            require(list(q["menu"].values())==(order if m=="base" else order[1:]+order[:1])
                    and q["menu"][q["truth_letter"]]==q["truth_semantic"]==
                    (v["defect_code"] if side=="visible" else NONE),"common menu or truth")
            prev,link = originals["SS",m,qid]
            b = old.layout(lm,model,q,p,menus[pid],data,prev)
            cells = prev["selection"]["query_cells"]
            require(len(set(cells))==SLOTS and b[0]==105,"wrong query slot count")
            coverage = float(cov[cells].sum()/cov.sum()) if side=="visible" else None
            old.verify_donor(ends["111",m,qid][0]["source"],live,donor,d["pair_id"],prev["selection"])
            rows,measured = {},{}
            for arm in ARMS:
                line += 1
                r = rows[arm] = json.loads(next(stream))
                z,measured[arm] = verify(r,(arm,m,qid),fp,prev,link,b,lm,qs[qid]["base"],ends)
                layers[model,arm].add(measured[arm])
                cases.append(old.case(r,z,p,v,path,line,coverage))
            previous = crosscheck(rows,measured,previous)
    return line


def run(source,runs,out):
    sample = Sample(source.resolve(strict=True))
    out = out.resolve()
    require(not out.exists() and out.parent==sample.run.parent/"summary","unsafe output")
    menus,qs,coords,proof = inputs(sample)
    originals = {m:k7.originals(sample,m,qs,proof) for m in PARENTS}
    ends = {m:anchors(sample,m,sample.pairs,proof) for m in PARENTS}
    lms = {m:tokenizer(m) for m in PARENTS}
    missing = {m:set(menus) for m in PARENTS}
    layers = defaultdict(Layers)
    shards,cases = {},[]
    for folder in runs:
        model,batch,path,evidence = shard(sample,folder.resolve(strict=True),proof)
        shards[str(path)] = evidence
        with path.open() as stream:
            line = 0
            for p in batch:
                pid = p["pair_id"]
                require(pid in missing[model],"duplicate pair")
                missing[model].remove(pid)
                line = inspect_pair(sample,p,model,lms[model],menus,qs,coords,originals[model],ends[model],
                                    evidence["meta"],path,stream,line,layers,cases)
            require(line==evidence["rows"] and not stream.read().strip(),"extra or missing record")
    require(not any(missing.values()) and len(cases)==17280,"incomplete X sample")
    counts = {m:Counter("replays" if r["replay"] else "new" for r in cases if r["model"]==m)
              for m in PARENTS}
    require(all(c==dict(new=5760,replays=2880) for c in counts.values()),"incomplete replays")
    traces = [row for m in PARENTS for a in ARMS for row in layers[m,a].summary(m,a)]
    out.mkdir(exist_ok=False)
    hashes = {}
    for name,rows in (("cases.csv",cases),("trace.csv",traces)):
        emit(out/name,rows)
        hashes[name] = digest(out/name)
    dependencies = ("inc_text_source_check","inc_label_grid_check","inc_counterpart_check",
                    "inc_order_check","inc_parent","inc_score","scoring","inc_wordswap")
    write_json(out/"audit.json",dict(schema="e002/intercell-checked-v1",source=str(sample.run),
        manifest=sample.manifest_sha256,selection=proof,parent=k7.AUDIT,k7=PARENT,shards=shards,
        arms=list(ARMS),menus=list(MENUS),rows=len(cases),counts=counts,checker=digest(__file__),
        dependencies={k:digest(EXP/"e002"/(k+".py")) for k in dependencies},sha=hashes,
        note="Responses scored against the original item. Donor and mixed inputs have no assigned label.",
        trace="One row per model, arm and layer. Mass, TV and L2 average over 23 readers, 28 heads and "
              "1440 answers. Row counts sum across answers. Strict edges exclude self. Errors and scales "
              "are maxima. Tensor hashes and numerical evidence are device attestations.",
        endpoints=END,live=BASE,prior=PRIOR,controls="value reads only V from prior. mask deletes prior edges."))
    print(out,len(cases),counts)


if __name__=="__main__":
    run(**k7.j8.arguments(check=True))
