"""Audit the original gzip artifacts without importing the dispatch, measurement or analysis code."""
from collections import Counter, defaultdict
from pathlib import Path
from math import fsum, ceil, isfinite
import argparse
import csv
import gzip
import hashlib
import json
import os
import struct
import sys

import numpy as np

assert __debug__ and not os.environ["CUDA_VISIBLE_DEVICES"]
U = Path(os.environ["U"])
SRC = Path(os.environ["E005_HISTORY"])/"inputs/timing.json"
E6 = Path(os.environ["E6"])
ARM = ("D","P24b","P53-72463","P61-36231","P61-160510")
EXPECTED = {(m,t,n) for m in ARM[1:] for t in ("main","segments")
            for n in ([0,1,16,64] if t=="main" else [0])}
SETS = ("VisA","MVTec","KSDD2")


def read(p):
    return json.loads(Path(p).read_bytes())


def sha(p):
    h=hashlib.sha256()
    with Path(p).open("rb") as f:
        for b in iter(lambda:f.read(8<<20),b""):
            h.update(b)
    return h.hexdigest()


def resolve(rec):
    p=Path(rec["path"])
    assert p.stat().st_size==rec["bytes"] and sha(p)==rec["sha256"],p
    return p


def table(path):
    with Path(path).open() as file:
        return list(csv.DictReader(file))


def data(path):
    with gzip.open(path,"rb") as f:
        yield from map(json.loads,f)


def bit(x):
    assert isfinite(x)
    return struct.pack("!d",x)


def pack(obj):
    return hashlib.sha256(json.dumps(obj,sort_keys=True,allow_nan=False,separators=(",",":")).encode()).hexdigest()


class Audit:
    def __init__(self,folder):
        self.folder=folder
        self.maximum=Counter()
        self.totals=Counter()
        self.info={}
        assert sha(SRC)=="85da7cd86aa84018bddedf1f34cadcd057c244defe4e66743db69c1101519dd5"
        self.samples=read(SRC)["real"]["defect"]
        self.locations={x["id"]:i for i,x in enumerate(self.samples["timed"])}
        self.files={k:resolve(v) for k,v in read(U/"replay.json")["files"].items()}
        self.banks=read(U/"assets.json")["banks"]
        self.products=read(self.files["products.json"])
        with gzip.open(self.files["oracle.json.gz"],"rb") as f:
            self.answers=json.load(f)
        self.gates=read(U/"accepted.json")
        assert self.gates["n"]==565 and self.gates["status"]=="accepted"
        assert sum(len(d) for q in self.gates["proofs"].values() for d in q.values())==565
        self.expected={}
        for record in self.gates["sources"]:
            for r in data(resolve(record["raw"])):
                i,a,n=r["id"],r["method"],r["fixed"]
                assert r["forward_counts"]==[1]*29
                assert (i,a,n) not in self.expected and r["path"]=="trace"
                ref=self.answers[i]["methods"][a]["endpoint"]
                if a!="D":
                    assert r["order"]==ref["selection_order"]
                    assert r["trace"]["selected"]==sorted(r["order"])==ref["selected"]
                    assert r["trace"]["position_hash"]==ref["position_hash"]!=r["swapped_position_hash"]
                assert r["mapping"]==self.answers[i]["mapping"]
                for k in ("yes","no","s"):
                    assert bit(r[k])==bit(ref[k])
                assert r["trace"]["layer_lengths"]==[613 if a=="D" else 229]*28
                self.expected[i,a,n]=r
        assert len(self.expected)==565
        self.pairs={}

    def equal(self,key,actual,ref,tol=1.e-8):
        diff=abs(float(actual)-float(ref))
        assert diff<=tol,(key,diff,actual,ref,tol)
        self.maximum[key]=max(diff,self.maximum[key])
        self.totals[key]+=1

    def quality(self):
        # Re-evaluate alarm counts and rankings with an external implementation.
        sys.path.append(str(Path(os.environ["R"])/"expert/isolated"))
        from sklearn.metrics import average_precision_score, roc_auc_score
        import sklearn
        self.info["sklearn"]=sklearn.__version__
        source=list(data(self.files["observations.jsonl.gz"]))
        assert len({r["id"] for r in source})==len(source)==17030
        assert Counter(r["split"] for r in source)==dict(test=4891,cal=11508,dev=631)
        grouped=defaultdict(list)
        owner={}
        for r in source:
            assert owner.setdefault(r["group"],r["split"])==r["split"]
            grouped[r["product"],r["split"]].append(r)
        tests=[r for r in source if r["split"]=="test"]
        self.byid={r["id"]:r for r in tests}
        for name in ("quality","calibration"):
            assert sha(self.folder/(name+".csv"))==sha(self.files[name+".csv"])
        product_rows=table(self.folder/"calibration.csv")
        summaries=table(self.folder/"quality.csv")
        assert len(product_rows)==140 and len(summaries)==15
        result={}
        for item in product_rows:
            product,arm=item["product"],item["method"]
            c=grouped[product,"cal"]
            q=grouped[product,"test"]
            assert all(r["gold"]==0 for r in c)
            cut=sorted(r["arms"][arm]["s"] for r in c)[ceil(.95*len(c))-1]
            assert bit(cut)==bit(float(item["threshold"]))==bit(self.products[product]["cuts"][arm])
            for r in c+q:
                v=r["arms"][arm]
                assert (v["s"]>cut)==v["alarm"]
            y=[i["gold"] for i in q]
            score=[i["arms"][arm]["s"] for i in q]
            result[product,arm]=(roc_auc_score(y,score),average_precision_score(y,score))
            for j,k in enumerate(("AUROC","AP")):
                self.equal("quality",item[k],result[product,arm][j],1.e-12)
        for item in summaries+product_rows:
            d,arm=item["dataset"],item["method"]
            products=([item["product"]] if "product" in item else
                      [p for p in self.products if p.startswith(d+"/")])
            q=[r for p in products for r in grouped[p,"test"]]
            pred=[r for r in q if r["arms"][arm]["alarm"]]
            v=dict(n=len(q),normal=sum(r["gold"]==0 for r in q),positive=sum(r["gold"] for r in q),
              micro_n=sum(r["micro"] for r in q),micro=sum(r["micro"] for r in pred),
              fp=sum(r["gold"]==0 for r in pred),tp=sum(r["gold"] for r in pred),
              cal=sum(len(grouped[p,"cal"]) for p in products))
            for k,value in v.items():
                self.equal("counts",item[k],value,0.)
            for j,k in enumerate(("AUROC","AP")):
                self.equal("quality",item[k],fsum(result[p,arm][j] for p in products)/len(products),1.e-12)
        for row in table(self.folder/"transitions.csv"):
            base,m,b,d=row["reference"],row["method"],row["branch"],row["dataset"]
            q=[r for r in tests if (d=="pool" or r["product"].startswith(d+"/"))
               and (b=="all" or r["arms"][m]["branch"]==b)]
            assert len(q)==int(row["n"])
            for label,subset in (("micro",[r for r in q if r["micro"]]),("normal",[r for r in q if not r["gold"]]),
                                 ("anomaly",[r for r in q if r["gold"]])):
                correct=lambda a:{r["id"] for r in subset if r["arms"][a]["alarm"]==r["gold"]}
                a0,a1=correct(base),correct(m)
                for k,n in (("gain",len(a1-a0)),("loss",len(a0-a1)),("both_correct",len(a0&a1)),
                            ("both_wrong",len(subset)-len(a0|a1)),("n",len(subset))):
                    self.equal("transitions",row[label+"_"+k],n,0.)
        for row in table(self.folder/"frequency.csv"):
            m,d,b,a=[row[k] for k in ("method","dataset","branch","action")]
            q=[r for r in tests if d=="pool" or r["product"].startswith(d+"/")]
            for label,subset in (("test",q),("timed",[r for r in q if r["id"] in self.locations])):
                count=sum((b=="all" or r["arms"][m]["branch"]==b) and
                          (a=="all" or r["arms"][m]["action"]==a) for r in subset)
                self.equal("counts",row[label+"_n"],count,0.)
                self.equal("counts",row[label+"_total"],len(subset),0.)
                self.equal("fraction",row[label+"_fraction"],count/len(subset))
        print("historical test and calibration OK",len(tests),len(product_rows),flush=True)


    def output(self,r,s):
        sid,a,n=r["id"],r["arm"],r["fixed"]
        g=self.answers[sid]["methods"][a]
        trace=self.expected[sid,a,n]
        info,original=g["route"],g["endpoint"]
        route=r["route"]
        for k in ("action","steps","branch","x"):
            assert route[k]==info[k]
        for key in ("signals","tracks","bank_bytes"):
            assert route[key]==trace["route"][key]
        for k in ("yes","no","s"):
            assert bit(r[k])==bit(original[k])
        assert bit(r["yes"]-r["no"])==bit(r["s"])
        for key in ("raw","generated_ids","stop","nt","first_id","prompt_kv","final_kv"):
            assert r[key]==trace[key],(sid,a,n,key)
        assert r["nt"]==len(r["generated_ids"])==(n or original["nt"])
        assert r["first_id"]==original["first_id"]==r["generated_ids"][0]
        tail={151643,151645}
        assert (r["generated_ids"][-1] in tail)==r["eos"]
        assert r["truncated"]==(not n and not r["eos"] and r["nt"]==32)
        assert r["empty"]==(not r["raw"].strip())
        if not n:
            assert not set(r["generated_ids"][:-1]) & tail and r["generated_ids"]==original["generated_ids"]
        product=s["source"]+"/"+s["category"]
        cut=self.products[product]["cuts"][a]
        assert (r["s"]>cut)==r["alarm"]==info["alarm"]
        payload={k:route[k] for k in ("branch","action","steps","tracks","x","signals")}
        if a!="D":
            payload["order"]=original["selection_order"]
            assert len(set(payload["order"]))==192
        outputs={k:r[k] for k in ("generated_ids","nt","first_id","stop","raw","yes","no","s","prompt_kv","final_kv")}
        signature=pack(dict(id=sid,method=a,fixed=n,sha=s["sha"],alarm=r["alarm"],cut=cut,route=payload,output=outputs))
        assert signature==r["proof"]==self.gates["proofs"][a][sid][str(n)]
        fields=self.banks[product]["fields"]
        keys=["layer8","layer16","layer24","merger"]+(["window3"] if route["action"]=="A5_side_3" else [])
        assert route["bank_bytes"]==(0 if a=="D" else sum(fields[k]["bytes"] for k in keys))
        length=37+(576 if a=="D" else 192)
        for k,seq in [("prompt_kv",length),("final_kv",length+r["nt"]-1)]:
            assert r[k]==dict(shape=[1,4,seq,128],layers=28,dtype="bfloat16",device="cuda:0",bytes=28*2*4*seq*128*2)
        w=r["ns"]
        assert w["start"]<w["first"]<w["candidates"]<=w["last"]<=w["end"]
        for k,end in (("decision","candidates"),("ttft","first"),("e2e","end")):
            expected=(w[end]-w["start"])/1e6
            self.equal("clocks_ms",r[k],expected,1.e-9)
            r[k]=expected
        if r["nt"]>1:
            expected=(w["last"]-w["first"])/(1e6*(r["nt"]-1))
            self.equal("clocks_ms",r["tpot"],expected,1.e-9)
            r["tpot"]=expected
        else:
            assert r["tpot"] is None

    def check_pair(self,path,verdict,req):
        card=req["index"]
        pid=verdict["pid"]
        method,stage,n=verdict["method"],verdict["stage"],verdict["fixed"]
        raw=resolve(verdict["raw"])
        assert raw==path/"raw.jsonl.gz"
        end=read(path/"exit.json")
        done=read(path/"done.json")
        ready=read(path/"ready.json")
        assert end["pid"]==pid==done["pid"]==ready["pid"]
        assert not done["profiler"] and req["stage"]==stage
        assert end["exit_code"]==0 and done["request"]==sha(path/"request.json")
        assert card in (2,3,7) and req["devices"][str(card)]==done["uuid"]==verdict["uuid"]==ready["uuid"]
        assert ready["affinity"]=={2:list(range(32,40)),3:list(range(48,56)),7:list(range(112,120))}[card]
        for k,old in done["counters_before"].items():
            assert old==done["counters_after"][k] or k=="sw_power_cap"
        lines=[r for r in data(raw) if r["fixed"]==n]
        assert len(lines)==int(verdict["rows"])
        idx=0
        formed={}
        for phase in range(2 if stage=="main" else 1):
            for warm in (True,False):
                stream=(self.samples["fixed"]*(20 if warm else 100) if n else
                        self.samples["warm" if warm else "timed"])
                for step in range(len(stream)):
                    k=len(stream)-1-step if phase and n==0 else step
                    s=stream[k]
                    for order in (0,1):
                        r=lines[idx]
                        idx+=1
                        arm=method if bool(k%2) ^ bool(order) ^ bool(phase) else "D"
                        assert (r["arm"],r["phase"],r["warm"],r["iteration"],r["order"])==(arm,phase,warm,step,order)
                        assert (r["source"],r["id"],r["sha"],r["category"],r["group"])==tuple(
                            s[k] for k in ("source","id","sha","category","group"))
                        assert r["gpu"]==done["uuid"] and r["pid"]==pid
                        assert r["peers_start"][str(card)]==r["peers_end"][str(card)]==[pid]
                        assert set(r["peers_start"])==set(r["peers_end"])=={"2","3","7"}
                        for edge in ("before","after"):
                            t=r[edge]
                            assert (t["reasons"]&232)==0 and t["pids"]==t["initial_pids"]==[pid]
                        self.output(r,s)
                        if stage=="main":
                            assert len(r["ns"])==5 and "wall_parts" not in r and "event_parts" not in r
                        else:
                            self.segments(r)
                        if not warm:
                            assert (k,phase,arm) not in formed
                            formed[k,phase,arm]=r
        assert idx==len(lines) and sum(r["warm"] for r in lines)==verdict["warm"]
        poll=[v for v in map(json.loads,resolve(end["poll"]).read_bytes().splitlines())
              if lines[0]["before"]["utc"]<=v["utc"]<=lines[-1]["after"]["utc"]]
        assert len(poll)==verdict["polls"]>0
        assert all(not(v["reasons"]&232) and v["pids"]==[pid] and v["uuid"]==done["uuid"] for v in poll)
        marks=[lines[0]["before"]["utc"]]+[v["utc"] for v in poll]+[lines[-1]["after"]["utc"]]
        assert max(np.diff(marks))<=6.05
        self.pairs[method,stage,n]=formed
        self.totals["warm"]+=idx-len(formed)
        self.totals["requests"]+=len(formed)
        self.totals["polls"]+=len(poll)

    def segments(self,r):
        # Derive wall components from the original nanosecond timestamps. Events are saved in ms.
        ns=r["ns"]
        span=lambda l,h:(ns[h]-ns[l])/1.e6
        single=lambda k:span(k+"_a",k+"_b") if k+"_a" in ns else 0.
        hook=single("tap_on")+single("tap_off")
        summands="merger_search patch_search neighbors residual window risk select_setup single dual_fr dual_fo dual_gate continuation".split()
        parts={k:single(k) for k in summands}
        parts["bank_transfer"]=single("bank_transfer")+single("window_transfer")
        parts["features"]=single("features")+hook
        parts["dispatch"]=single("online")+hook-fsum(parts.values())
        parts["gather"]=single("routing")
        route=fsum(parts.values())
        parts["vision"]=single("vision")
        parts["process"]=single("prepare")-single("vision")-hook
        parts["lm"]=single("prefill")-single("routing")
        parts["projection"]=single("projection")
        parts["first_sync"]=span("projection_b","first")
        parts["score"]=span("first","candidates")
        parts["unassigned"]=r["decision"]-fsum(parts.values())
        parts["decode"]=span("candidates","end")
        parts.update(routing=route,step1_to_end=span("first","end"),
                     postprocess_logits=span("vision_a","projection_b"),
                     e2e=r["e2e"],decision=r["decision"],ttft=r["ttft"])
        assert set(parts)==set(r["wall_parts"])==set(r["event_parts"])
        for k,v in parts.items():
            self.equal("parts_ms",r["wall_parts"][k],v,1.e-8)
        for flavor in ("wall_parts","event_parts"):
            v=r[flavor]
            children=fsum(v[k] for k in summands+["dispatch","gather","features","bank_transfer"])
            self.equal("routing_ms",v["routing"],children)
            w=fsum(v[k] for k in ["routing","process","vision","lm","projection","first_sync","score","unassigned"])
            self.equal("segment_identity_ms",w,v["decision"],.005)
            self.equal("segment_identity_ms",v["e2e"],v["decision"]+v["decode"],.005)
            self.equal("segment_identity_ms",v["step1_to_end"],v["score"]+v["decode"],.005)

    def collect(self,full=True):
        accepted=set()
        attempts=Counter()
        seen={}
        timeline=[]
        for p in (U/"attempts").iterdir():
            if not (p/"request.json").exists():
                continue
            req=read(p/"request.json")
            if req["stage"] in ("main","segments") and ((p/"health.json").is_file() or full):
                timeline.append((req["submitted"],p,req))
        for _,p,req in sorted(timeline):
            for rec in read(p/"health.json")["decisions"]:
                key=(rec["method"],rec["stage"],rec["fixed"])
                attempts[key]+=1
                assert key not in accepted and attempts[key]==rec["attempt"]<=3
                assert req["retry_of"].get(str(key[2]))==seen.get(key)
                seen[key]=p.name
                if rec["status"]=="accepted":
                    accepted.add(key)
                    self.check_pair(p,rec,req)
                elif rec["status"]=="rejected":
                    self.totals["rejected"]+=1
                    if "instant" in rec["reason"]:
                        target=[r for r in data(resolve(rec["raw"])) if r["fixed"]==key[2]]
                        checks=[r[k] for r in target for k in ("before","after")]
                        checks+=[r for r in map(json.loads,(p/"poll.jsonl").read_bytes().splitlines())
                                 if rec["start"]<=r["utc"]<=rec["end"]]
                        assert sum(bool(t["reasons"]&232) for t in checks)==rec["flags"]>0
                else:
                    assert rec["status"]=="failed" and read(p/"exit.json")["exit_code"]!=0
                    self.totals["failed"]+=1
        if full:
            assert set(attempts)==EXPECTED and accepted==set(self.pairs)
            missing=EXPECTED-accepted
            assert all(attempts[k]==3 for k in missing)
            coverage=table(self.folder/"coverage.csv")
            assert len(coverage)==20 and {(r["method"],r["stage"],int(r["fixed"])) for r in coverage}==EXPECTED
            for row in coverage:
                m,s,n=key=row["method"],row["stage"],int(row["fixed"])
                assert int(row["attempts"])==attempts[key] and seen[key]==row["last_run"]
                assert row["status"]==("accepted" if key in accepted else "exhausted")
                assert row["accepted_run"]==(seen[key] if key in accepted else "")
                times=2 if s=="main" else 1
                for suffix,quantity in [("",100),("_warm",20 if n else 10)]:
                    expected=2*times*quantity
                    assert int(row["expected"+suffix])==expected
                    assert int(row["eligible"+suffix])==expected*(key in accepted)
            assert self.totals["requests"]==7200-sum(400 if k[1]=="main" else 200 for k in missing)
            assert self.totals["warm"]==1200-sum(20 if s=="segments" else (80 if n else 40) for _,s,n in missing)
            self.totals.update(accepted=len(accepted),missing=len(missing))
        print("audited",len(accepted),"accepted pairs",dict(self.totals),flush=True)


    def resamples(self):
        # Independent indexing via rng.integers, then translate each 6-stratum draw to positions.
        rng=np.random.Generator(np.random.PCG64(42))
        plan=np.empty((2000,100),dtype=int)
        j=0
        for s in SETS:
            for g in range(2):
                ids=[i for i,x in enumerate(self.samples["timed"]) if x["source"]==s and x["truth"]==g]
                n=len(ids)
                plan[:,j:j+n]=np.array(ids)[rng.integers(n,size=(2000,n))]
                j+=n
        assert j==100 and np.array_equal(plan,np.load(resolve(read(U/"bootstrap.json")["data"])))
        return plan

    def select(self,r):
        m,n,d,b=r["method"],int(r["fixed"]),r["dataset"],r["branch"]
        obj=self.pairs[m,r["stage"],n]
        idx=[i for i in range(100) if (d in ("pool","fixed") or obj[i,0,m]["source"]==d)
             and (b=="all" or b==obj[i,0,m]["route"]["branch"])]
        return m,n,obj,idx

    def summary(self):
        import statistics
        def percentile(x,p):
            ordered=sorted(x)
            return statistics.quantiles(ordered,n=100,method="inclusive")[p-1] if len(x)>1 else ordered[0]
        plan=self.resamples()
        saved=table(self.folder/"natural.csv")+table(self.folder/"fixed.csv")
        pool={}
        final={}
        keys=set()
        for row in saved:
            m,n,obj,idx=self.select(row)
            metric=row["metric"]
            key=m,n,row["dataset"],row["branch"],metric
            assert key not in keys and idx
            keys.add(key)
            assert int(row["n_each"])==len(idx)*2 and int(row["images"])==(1 if n else len(idx))
            for phase,sub in (("both",[0,1]),("forward",[0]),("reverse",[1])):
                d,c=[[obj[i,j,a][metric] for i in idx for j in sub] for a in ("D",m)]
                for k,op in [("mean",statistics.fmean),("p50",statistics.median),("p95",lambda z:percentile(z,95))]:
                    x,y=op(d),op(c)
                    self.equal("latency_ms",row[phase+"_D_"+k],x)
                    self.equal("latency_ms",row[phase+"_candidate_"+k],y)
                    self.equal("speed_ratio",row[f"{phase}_{k}_ratio"],x/y,1.e-6)
                    self.equal("latency_ms",row[f"{phase}_{k}_ms_saved"],x-y)
                    self.equal("fraction",row[f"{phase}_{k}_reduction"],1-y/x)
                    if phase=="both" and k=="p50" and metric=="decision" and key[2:4]==("pool","all"):
                        final[m]=x/y
                if phase=="both":
                    assert int(row["faster_pairs"])==sum(a>b for a,b in zip(d,c))
                    assert int(row["slower_pairs"])==sum(a<b for a,b in zip(d,c))
            if n:
                assert int(row["draws"])==0 and row["p50_hi"]==row["p95_lo"]==""
                continue
            # Group draws by the realized number of hits. Use NumPy's direct percentile on each array.
            mask=np.isin(plan,np.array(idx))
            counts=mask.sum(axis=1)
            good=counts>0
            assert good.sum()==int(row["draws"])
            scores=np.empty((2000,2))
            inputs=np.array([[[obj[i,j,a][metric] for a in ("D",m)] for j in (0,1)] for i in range(100)])
            for count in np.unique(counts[good]):
                sub=counts==count
                positions=plan[sub][mask[sub]].reshape(sub.sum(),count)
                q=np.percentile(inputs[positions],(50,95),axis=(1,2))
                scores[sub]=(q[:,:,0]/q[:,:,1]).T
            for j,k in enumerate(("p50","p95")):
                lo,hi=np.percentile(scores[good,j],[2.5,97.5])
                self.equal("bootstrap",row[k+"_lo"],lo,1.e-6)
                self.equal("bootstrap",row[k+"_hi"],hi,1.e-6)
            if metric=="decision" and key[2:4]==("pool","all"):
                assert good.all()
                pool[m]=scores
        for m,t,n in self.pairs:
            if t!="main":
                continue
            if n:
                assert {k[4] for k in keys if k[:2]==(m,n)}==({"decision","ttft","e2e","tpot"} if n>1 else
                                                              {"decision","ttft","e2e"})
            else:
                for d in ("pool",*SETS):
                    for branch in ["all"]+sorted({r["route"]["branch"] for r in self.pairs[m,t,n].values()
                                                 if r["arm"]==m and (d=="pool" or r["source"]==d)}):
                        assert {k[4] for k in keys if k[:4]==(m,n,d,branch)}=={"decision","ttft","e2e"}
        for name in ("decision","normalized_comparison","quality_speed","throughput","memory","ledger"):
            p=self.folder/(name+".csv")
            if not p.exists():
                continue
            rows=table(p)
            if name=="decision":
                assert len(rows)==len(final) and {r["method"] for r in rows}==set(final)
            if name=="quality_speed":
                assert len(rows)==len(ARM) and {r["method"] for r in rows}==set(ARM)
                def coordinates(v):
                    # Reverse only the false positives, higher values win on all other axes.
                    return [float(v["speed"])]+[
                        float(v[d+"_"+k])*(-1 if k=="fp" else 1)
                        for d in SETS for k in ("micro","fp","AP" if d=="KSDD2" else "AUROC")]
                vectors={v["method"]:coordinates(v) for v in rows if v["speed"]}
                assert set(vectors)=={"D",*final}
                for item in rows:
                    method=item["method"]
                    if method not in vectors:
                        continue
                    point=vectors[method]
                    dominated={candidate for candidate,u in vectors.items()
                               if u!=point and all(x>=y for x,y in zip(u,point))}
                    assert set(item["dominated_by"].split())==dominated
                    assert int(item["frontier"])==int(not dominated)
            for r in rows:
                m=r["method"]
                if name=="decision":
                    src,=[x for x in saved if x['method']==m and x["dataset"]=="pool" and
                          x["metric"]=="decision" and x["branch"]=="all"]
                    assert all(src[k]==v for k,v in r.items())
                    self.equal("speed_ratio",r["both_p50_ratio"],final[m],1.e-6)
                    lower,upper=np.percentile(pool[m][:,0],[2.5,97.5])
                    rounds=[float(r[k+"_p50_ratio"]) for k in ("forward","reverse")]
                    if upper<1:
                        assert r["classification"]=="slower"
                    elif lower>1 and min(rounds)>1:
                        assert r["classification"]=="faster"
                    else:
                        assert r["classification"] in ("inconclusive","order_sensitive")
                elif name=="normalized_comparison":
                    j=("p50","p95").index(r["statistic"])
                    a,b=pool[m][:,j],pool["P61-160510"][:,j]
                    for tag,series in (("difference",a-b),("relative",a/b)):
                        low,high=np.percentile(series,[2.5,97.5])
                        self.equal("bootstrap",r[tag+"_lo"],low,1.e-6)
                        self.equal("bootstrap",r[tag+"_hi"],high,1.e-6)
                elif name=="quality_speed":
                    if m=="D" or m in final:
                        self.equal("speed_ratio",r["speed"],1 if m=="D" else final[m],1.e-6)
                    else:
                        assert r["speed"]==r["frontier"]==r["vs_D_speed"]==r["vs_primary_speed"]==""
                    source=table(self.folder/"quality.csv")
                    for item in source:
                        if item["method"]!=m:continue
                        d=item["dataset"]
                        for metric in ("fp","micro","AP" if d=="KSDD2" else "AUROC"):
                            self.equal("quality",r[d+"_"+metric],item[metric],1.e-12)
                elif name=="throughput":
                    m,n,obj,idx=self.select(r)
                    chosen={"both":(0,1),"forward":(0,),"reverse":(1,)}[r["phase"]]
                    q=[obj[i,j,r["arm"]] for i in idx for j in chosen]
                    total=sum(v["nt"] for v in q)
                    assert (int(r["ids"]),int(r["n"]))==(total,len(q))
                    for k in ("truncated","empty","eos"):
                        assert int(r["eos_last" if k=="eos" else k])==sum(x[k] for x in q)
                    for k,name2 in (("decision","decision_rps"),("e2e","generation_rps")):
                        self.equal("throughput",r[name2],1000*len(q)/fsum(x[k] for x in q))
                    self.equal("throughput",r["generated_ids_per_s"],1000*total/fsum(x["e2e"] for x in q))
                elif name=="memory":
                    entries=self.pairs[m,r["stage"],int(r["fixed"])]
                    q=[v for key,v in entries.items() if key[2]==r["arm"]]
                    for field in ("peak","reserved","start_alloc","nvml","temporary"):
                        assert int(r[field+"_max"])==max(v[field] for v in q)
                    assert int(r["transfer_total"])==sum(v["route"]["bank_bytes"] for v in q)
                    assert int(r["prefill_kv_bytes"])==q[0]["prompt_kv"]["bytes"]
                    assert int(r["final_kv_bytes_max"])==max(v["final_kv"]["bytes"] for v in q)
                elif name=="ledger":
                    m,n,obj,idx=self.select(r)
                    def mean(a,k):
                        return fsum(obj[i,0,a][r["clock"]+"_parts"][k] for i in idx)/len(idx)
                    gross=fsum(mean("D",k)-mean(m,k) for k in ("lm","projection"))
                    cost=mean(m,"routing")-mean("D","routing")
                    self.equal("parts_ms",r["language_saved"],gross)
                    self.equal("parts_ms",r["routing"],cost)
                    self.equal("parts_ms",r["decision_saved"],mean("D","decision")-mean(m,"decision"))
                    self.equal("fraction",r["routing_fraction"],cost/gross)
                    self.equal("parts_ms",r["dual_prefix"],fsum(mean(m,k) for k in ("dual_fr","dual_fo","dual_gate")))
                    assert int(r["images"])==len(idx)
        print("ratios, times, resources and bootstrap OK",len(keys),flush=True)


    def subsets(self):
        for r in table(self.folder/"bank_groups.csv"):
            m=r["method"]
            matched=[i for i,s in enumerate(self.samples["timed"]) if
                     self.banks[s["source"]+"/"+s["category"]]["n"]==int(r["n_ref"])]
            a=self.pairs[m,"main",0]
            b=self.pairs[m,"segments",0]
            wins=sum(a[i,z,m]["decision"]<a[i,z,"D"]["decision"] for i in matched for z in range(2))
            assert len(matched)==int(r["images"]) and wins==int(r["faster"])
            for k in ("routing","bank_transfer","patch_search","merger_search"):
                self.equal("parts_ms",r[k],fsum(b[i,0,m]["wall_parts"][k] for i in matched)/len(matched))
        u=[{i for (i,j,a),t in self.pairs[m,"segments",0].items() if a==m and t["route"]["branch"]=="U"}
           for m in ARM[2:]]
        assert u[0]==u[1]==u[2] and len(u[0])==33
        for r in table(self.folder/"common_u.csv"):
            m,field=r["method"],r["field"]
            sample=[self.pairs[m,"segments",0][i,0,m] for i in u[0]]
            sample=[v for v in sample if r["action"] in ("all",v["route"]["action"])]
            assert len(sample)==int(r["images"]) and all(q["route"]["steps"]==int(r["steps"]) for q in sample)
            keys={"dual_prefix":["dual_fr","dual_fo","dual_gate"],
                  "selection":["select_setup","single","dual_fr","dual_fo","dual_gate","continuation"]}.get(field,[field])
            values=[sum(v[r["clock"]+"_parts"][key] for key in keys) for v in sample]
            self.equal("parts_ms",r["mean"],fsum(values)/len(values))
            self.equal("parts_ms",r["p50"],np.median(values))
            self.equal("parts_ms",r["p95"],np.percentile(values,95))

    def operations(self):
        """Count arithmetic from dimensions independently of the task-specific dispatch accumulator."""
        root=read(U/"cost.json")
        rows=list(data(resolve(root["raw"])))
        assert len(rows)==500
        report=read(resolve(root["done"]))
        assert report["profiler"] and not report["latency_eligible"]
        assert set(report["traces"])=={"D","P61-160510"}
        captured=Counter()
        for arm,t in report["traces"].items():
            with gzip.open(resolve(t["path"]),"rt") as handle:
                events=json.load(handle)["traceEvents"]
            for event in events:
                name=event.get("name","")
                if "scaled_dot_product" in name:
                    captured[arm,"operators",name]+=1
                if event.get("cat")=="kernel" and any(
                        tag in name.lower() for tag in ("attention","fmha","flash","cutlassf")):
                    captured[arm,"kernels",name]+=1
            assert captured[arm,"operators","aten::_scaled_dot_product_attention_math"]==32
            assert captured[arm,"operators","aten::_scaled_dot_product_efficient_attention"]==28
            assert sum(c for (a,k,h),c in captured.items() if a==arm and k=="kernels")>0
        assert captured=={(row["method"],row["category"],row["event"]):int(row["count"])
                          for row in table(self.folder/"kernels.csv")}
        counts=Counter()
        ids=[v["id"] for v in self.samples["timed"]]
        assert [(v["id"],v["method"]) for v in rows]==[(i,a) for i in ids for a in ARM]
        parts=defaultdict(list)
        for r in rows:
            method=r["method"]
            action=self.answers[r["id"]]["methods"][method]["route"]["action"]
            assert r["action"]==action
            L=613 if method=="D" else 229
            assert L==r["rows"]
            n=self.banks[r["product"]]["n"] if L==229 else 0
            assert n==r["nref"]
            # Multiply-accumulate counts before doubling.
            vision_patch=2304*3*2*14*14*1280
            vision_linear=2304*32*(1280*3840+1280*1280+2*1280*3420+3420*1280)
            vision_attention=32*2*16*2304*2304*80
            vision_merge=576*(5120*5120+5120*3584)
            lm_attention=28*2*28*L*L*128
            lm_linear=28*L*3584*(3584+2*512+3584+18944*3)
            projection=3584*L*152064
            gram=0 if not n else (1+int(action!="A5_side_3"))*576*576*3584
            search=3*2304*1280*(2304*n)+576*3584*(576*n)+gram
            components=dict(vision=(vision_patch+vision_linear+vision_attention+vision_merge)*2,
                       lm=(lm_linear+lm_attention)*2,projection=projection*2,retrieval=search*2,
                       vision_attention=vision_attention*2,lm_attention=lm_attention*2,gram=2*gram,
                       patch=6*2304**2*1280*n,merger=2*576**2*3584*n)
            components["total"]=sum(components[k] for k in ("vision","lm","projection","retrieval"))
            assert components["total"]==sum(r["cost"].values()) and components["lm"]==r["cost"]["prefill"]+r["cost"]["prefill_attn"]
            assert components["vision"]==r["cost"]["prepare"]+r["cost"]["prepare_attn"]
            assert r["calls"]["prepare aten::scaled_dot_product_attention [16, 2304, 80] torch.bfloat16"]==32
            assert r["calls"][f"prefill aten::scaled_dot_product_attention [1, 28, {L}, 128] torch.bfloat16"]==28
            for stage,count in (("prepare",32),("prefill",28)):
                assert sum(c for name,c in r["calls"].items() if name.startswith(stage+" ")
                           and "scaled_dot_product" in name)==count
            for name,c in r["calls"].items():
                counts[method,name]+=c
            for d in ("pool",r["source"]):
                for b in ("all",r["branch"]):
                    for k,x in components.items():
                        parts[method,d,b,k].append(x)
        tab=table(self.folder/"flops.csv")
        assert len(tab)==len(parts)
        for r in tab:
            x=parts[r["method"],r["dataset"],r["branch"],r["field"]]
            assert int(r["n"])==len(x) and min(x)==int(r["min"]) and max(x)==int(r["max"])
            for k,u in (("p50",np.quantile(x,.50)),("p95",np.quantile(x,.95)),("mean",fsum(x)/len(x))):
                self.equal("flops",r[k],u,.01)
        shapes=table(self.folder/"shapes.csv")
        assert counts=={(r["method"],r["operation"]):int(r["count"]) for r in shapes}
        print("FLOPs/shape audit OK",len(rows),flush=True)

    def index(self):
        marked=table(self.folder/"evidence.csv")
        assert len({q["path"] for q in marked})==len(marked)
        for r in marked:
            p=U/r["path"]
            assert p.stat().st_size==int(r["bytes"]) and sha(p)==r["sha256"],p
        for r in table(self.folder/"runs.csv"):
            p=U/"attempts"/r["run"]
            entry=read(p/"request.json")
            assert resolve(entry["lock"]).is_file()
            assert sha(p/"request.json")==r["request_sha256"]
            assert sha(p/"process.log")==r["log_sha256"] and sha(p/"poll.jsonl")==r["poll_sha256"]
            assert r["parent"]==U.name and int(r["card"])==entry["index"]
            if r["exit"]=="0":
                assert read(p/"done.json")["raw"]["sha256"]==r["raw_sha256"]
            elif not r["exit"]:
                assert int(r["launcher_exit"])==143 and r["end_is_upper_bound"]=="True"
                assert sha(p/"raw.jsonl.gz")==r["raw_sha256"] and not (p/"done.json").exists()
        for row in table(self.folder/"non_timing_health.csv"):
            p=U/"attempts"/row["run"]
            assert read(p/"request.json")["stage"]==row["stage"] in ("smoke","accept","flops")
            if row["source"]=="poll":
                series=list(map(json.loads,(p/"poll.jsonl").read_bytes().splitlines()))
            else:
                assert row["source"]=="endpoint"
                series=[v[k] for v in data(resolve(read(p/"done.json")["raw"])) for k in ("before","after")]
            codes=Counter(str(s["reasons"]) for s in series if s["reasons"]&232)
            assert codes==json.loads(row["codes"]) and sum(codes.values())==int(row["flags"])
            assert len(series)==int(row["samples"]) and row["used_for_latency"]=="False"
        self.totals["artifacts"]=len(marked)
        firsts=table(self.folder/"health.csv")
        excluded=table(self.folder/"excluded.csv")
        assert excluded==[r for r in firsts if r["status"]!="accepted"]
        assert len(firsts)-len(excluded)==len(self.pairs)
        assert {(r["method"],r["stage"],int(r["fixed"])) for r in firsts
                if r["status"]=="accepted"}==set(self.pairs)
        assert sum(int(r["flags"]) for r in firsts if r["flags"])==len(table(self.folder/"alerts.csv"))
        print("evidence reread",len(marked),flush=True)

    def run(self):
        self.quality()
        self.collect()
        self.summary()
        self.subsets()
        self.operations()
        self.index()
        return dict(status="passed",independent_implementation=True,auditor=sha(__file__),
                    counts=dict(self.totals),max_abs_errors=dict(self.maximum),**self.info)


if __name__=="__main__":
    args=argparse.ArgumentParser()
    args.add_argument("folder",type=Path)
    args.add_argument("--quality-only",action="store_true")
    opt=args.parse_args()
    instance=Audit(opt.folder)
    if opt.quality_only:
        instance.quality()
    else:
        report=instance.run()
        print(json.dumps(report,sort_keys=True))
        if (opt.folder/"execution.json").exists():
            execution=read(opt.folder/"execution.json")
            assert execution["audit"]==report
            for name,h in execution["files"].items():
                assert sha(opt.folder/name)==h,name
            for entry in table(opt.folder/"source.csv"):
                assert sha(E6/"efficiency"/entry["file"])==entry["sha256"]
            print("registered report artifacts OK",execution["run_id"])
