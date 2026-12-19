"""Paired measurements, image-stratified bootstrap and disjoint diagnostic costs."""
from collections import Counter, defaultdict
import numpy as np
from common_eff import *
from review import review, records, decisions
from quality_eff import CANDIDATES, BRANCHES, POOLS, csv_out
from bootstrap_eff import read_draws, bootstrap, B
from matrix import FIXED, DECISION, ROUTE, PARTS

PHASES = ("both", "forward", "reverse")
NATURAL = ("decision","ttft","e2e")
DESCRIPTIVES = ("p50","p95","mean")
DUAL = ("dual_fr","dual_fo","dual_gate")
SELECTION = ("select_setup","single",*DUAL,"continuation")
SEARCH = ("merger_search","patch_search","neighbors","residual","window")
EXTRA = (*SELECTION,*SEARCH,"bank_transfer","risk","features","gather","dispatch")
assert set(EXTRA)==set(ROUTE) and len(set(EXTRA))==len(EXTRA)


def distribution(values):
    x=np.asarray(values,dtype=np.float64)
    assert len(x) and np.isfinite(x).all()
    return dict(zip(DESCRIPTIVES,(*np.quantile(x,[.5,.95]),np.mean(x))))


def accepted(require_complete=True):
    """Replay the health verdicts. Never fill a missing denominator from another job."""
    if require_complete:
        verdicts=decisions()
    else:
        verdicts=defaultdict(list)
        for p in sorted(U.glob("attempts/*/health.json")):
            for r in load(p)["decisions"]:
                verdicts[r["method"],r["stage"],r["fixed"]].append(r)
    result={}
    for key, xs in verdicts.items():
        assert len(xs)<=3
        chosen=next((t for t in xs if t["status"]=="accepted"),None)
        if not chosen:
            continue
        assert chosen==xs[-1]
        result[key]=chosen
    if require_complete:
        expected={(m,"main",n) for m in CANDIDATES for n in FIXED}
        expected.update((m,"segments",0) for m in CANDIDATES)
        assert expected==set(verdicts)
        # A retry-exhausted pair is a recorded absence, never a replacement denominator.
        assert all(len(verdicts[k])==3 for k in expected-result.keys())
        assert all((m,"segments",0) in result for m in CANDIDATES)
        assert (PRIMARY,"main",0) in result
    for rid in {x["run"] for x in result.values()}:
        folder=U/"attempts"/rid
        assert review(folder)==load(folder/"health.json")["decisions"]
    return result


class Pair:
    def __init__(self,record,items):
        self.r=record
        self.n=record["fixed"]
        self.method=record["method"]
        self.stage=record["stage"]
        self.labels=("D",self.method)
        self.phases=2 if self.stage=="main" else 1
        pair={}
        self.all=[]
        idx={v["id"]:j for j,v in enumerate(items)}
        assert self.stage!="segments" or not self.n
        for row in records(record["raw"]["path"]):
            if row["fixed"]!=self.n:
                continue
            self.all.append(row)
            if row["warm"]:
                continue
            i=row["iteration"] if self.n else idx[row["id"]]
            key=(i,row["phase"],row["arm"])
            assert key not in pair
            pair[key]=row
        assert len(pair)==200*self.phases
        self.grid=[[[pair[i,j,l] for l in self.labels] for j in range(self.phases)] for i in range(100)]
        self.items=items
        for p in self.grid:
            assert len({r["id"] for z in p for r in z})==1
            assert len({z[1]["route"]["branch"] for z in p})==1
        assert len({p[0][0]["id"] for p in self.grid})==(1 if self.n else 100)
        self.values=dict(method=self.method,stage=self.stage,fixed=self.n,card=self.r["card"],run=self.r["run"])

    def groups(self):
        if self.n:
            yield "fixed","all", list(range(100))
            return
        for dataset in POOLS:
            for b in ("all",*BRANCHES[self.method]):
                pos=[i for i,p in enumerate(self.grid) if (dataset=="pool" or p[0][1]["source"]==dataset)
                     and (b=="all" or p[0][1]["route"]["branch"]==b)]
                yield dataset,b,pos

    def subset(self,idx,arm):
        return [r[arm] for i in idx for r in self.grid[i]]


def timed_rows(pair,draws,ratios):
    assert pair.stage=="main"
    metrics=(*NATURAL,"tpot") if pair.n>1 else NATURAL
    x=np.array([[[[r[k] for k in metrics] for r in z] for z in p] for p in pair.grid])
    rows=[]
    for dataset,b,pos in pair.groups():
        if not pos:
            continue
        y=x[pos]
        meta=dict(**pair.values,dataset=dataset,branch=b,images=1 if pair.n else len(pos),n_each=2*len(pos))
        dist=None if pair.n else bootstrap(y,pos,draws)
        ci=None if dist is None else np.quantile(dist,[.025,.975],axis=0)
        if dataset=="pool" and b=="all":
            assert len(dist)==B
            ratios[pair.method]=dist
        for j,name in enumerate(metrics):
            cur=y[...,j]
            row=dict(**meta,metric=name)
            for label,val in zip(PHASES,(cur,cur[:,0],cur[:,1])):
                for l,arm in enumerate(("D","candidate")):
                    stats=distribution(val[...,l])
                    row.update({f"{label}_{arm}_{k}":v for k,v in stats.items()})
                for k in DESCRIPTIVES:
                    d,c=(row[f"{label}_{arm}_{k}"] for arm in ("D","candidate"))
                    row[f"{label}_{k}_ratio"]=d/c
                    row[f"{label}_{k}_ms_saved"]=d-c
                    row[f"{label}_{k}_reduction"]=1.-c/d
            for arm in ("D","candidate"):
                for k in DESCRIPTIVES:
                    key=f"{arm}_{k}"
                    row["reverse_minus_forward_"+key]=row["reverse_"+key]-row["forward_"+key]
            row["draws"]=len(dist) if dist is not None else 0
            for q,k in enumerate(("p50","p95")):
                for limit,tag in enumerate(("lo","hi")):
                    row[k+"_"+tag]=ci[limit,q,j] if ci is not None else None
            row["faster_pairs"]=int(np.sum(cur[...,0]>cur[...,1]))
            row["slower_pairs"]=int(np.sum(cur[...,0]<cur[...,1]))
            row["paired_median_ms"]=float(np.median(cur[...,0]-cur[...,1]))
            row["tail_slower"]=int(row["both_p95_ratio"]<1)
            if ci is not None:
                lo,hi=row["p50_lo"],row["p50_hi"]
                phases=[row[k+"_p50_ratio"] for k in PHASES[1:]]
                verdict=("faster" if lo>1 and min(phases)>1 else "slower" if hi<1 else
                         "order_sensitive" if min(phases)<=1<max(phases) else "inconclusive")
            else:
                verdict="descriptive"
            row["classification"]=verdict
            rows.append(row)
    return rows


def throughput(pair):
    """Only formal requests. No inter-request time, queuing, IO or model loading."""
    result=[]
    for dataset,b,pos in pair.groups():
        if not pos:
            continue
        for i,arm in enumerate(pair.labels):
            whole=pair.subset(pos,i)
            for phase in (PHASES if b=="all" else ("both",)):
                t=whole if phase=="both" else [p for p in whole if p["phase"]==PHASES.index(phase)-1]
                nt=sum(r["nt"] for r in t)
                elapsed=sum(r["e2e"] for r in t)
                bins=" ".join(f"{k}={v}" for k,v in sorted(Counter(r["nt"] for r in t).items()))
                eos=set(load(U/"attempts"/pair.r["run"]/"ready.json")["model"]["eos"])
                result.append(dict(**pair.values, dataset=dataset, branch=b, arm=arm,phase=phase,
                    n=len(t), ids=nt, ids_mean=nt/len(t), ids_hist=bins, eos_last=sum(r["eos"] for r in t),
                    eos_any=sum(bool(eos.intersection(r["generated_ids"])) for r in t),
                    truncated=sum(r["truncated"] for r in t), empty=sum(r["empty"] for r in t),
                    decision_rps=1000*len(t)/sum(r["decision"] for r in t),
                    generation_rps=1000*len(t)/elapsed, generated_ids_per_s=1000*nt/elapsed))
    return result


def diagnostics(pair):
    """Mutually exclusive bars only in the ledger. Aggregates are marked explicitly."""
    assert pair.stage=="segments"
    table,ledger=[],[]
    for clock in ("wall","event"):
        key=clock+"_parts"
        for dataset,b,pos in pair.groups():
            if not pos:
                continue
            meta=dict(**pair.values,clock=clock,dataset=dataset,branch=b,images=len(pos))
            samples=[pair.subset(pos,l) for l in (0,1)]
            data=[]
            for source in samples:
                values={k:np.array([r[key][k] for r in source]) for k in source[0][key]}
                values["dual_prefix"]=sum(values[k] for k in DUAL)
                values["selection"]=sum(values[k] for k in SELECTION)
                values["search"]=sum(values[k] for k in SEARCH)
                values["language"]=values["lm"]+values["projection"]
                # Group aliases never enter the sum of exclusive terms.
                assert np.allclose(values["routing"],sum(values[k] for k in EXTRA),rtol=0,atol=1.e-6)
                assert np.allclose(values["decision"],sum(values[k] for k in DECISION),rtol=0,atol=.005)
                data.append(values)
            total=sum(p[0][1][key]["routing"] for p in pair.grid if
                      dataset=="pool" or p[0][1]["source"]==dataset)
            denominator=sum(1 for p in pair.grid if dataset=="pool" or p[0][1]["source"]==dataset)
            if b=="all" or dataset=="pool":
                for field in data[0]:
                    v,w=data[0][field],data[1][field]
                    row=dict(**meta,part=field, additive=int(field in PARTS),
                        **{"D_"+k:u for k,u in distribution(v).items()},
                        **{"candidate_"+k:u for k,u in distribution(w).items()},
                        mean_D_minus_candidate=np.mean(v-w))
                    table.append(row)
            def delta(k):
                return float(np.mean(data[0][k]-data[1][k]))
            def cand(k):
                return float(np.mean(data[1][k]))
            gross=delta("language")
            route=-delta("routing")
            assert route>0 and gross>0
            net=delta("decision")
            other=delta("first_sync")+delta("score")+delta("unassigned")
            check=net-(gross-route+delta("vision")+delta("process")+other)
            assert abs(check)<.005
            hit=len(pos)/denominator
            actions=Counter(r["route"]["action"] for r in samples[1])
            steps=[r["route"]["steps"] for r in samples[1]]
            ledger.append(dict(**meta, hit=hit, acts=" ".join(f"{k}={actions[k]}" for k in sorted(actions)),
                steps_mean=np.mean(steps), transferred_mean=np.mean([r["route"]["bank_bytes"] for r in samples[1]]),
                D_decision=float(np.mean(data[0]["decision"])),candidate_decision=cand("decision"),
                D_language=float(np.mean(data[0]["language"])),candidate_language=cand("language"),
                lm_ratio=float(np.mean(data[0]["lm"]))/cand("lm"),
                language_ratio=float(np.mean(data[0]["language"]))/cand("language"),
                lm_saved=delta("lm"),projection_saved=delta("projection"),language_saved=gross,
                routing=route,routing_fraction=route/gross, remaining=gross-route,
                process_delta=delta("process"),vision_delta=delta("vision"),other_delta=other,
                score_delta=delta("score"),first_delta=delta("first_sync"),unassigned_delta=delta("unassigned"),
                decision_saved=net,ledger_error=check,route_contribution_ms=hit*route,
                route_share=len(pos)*route/total,decision_contribution_ms=hit*net,
                **{k:cand(k) for k in (*ROUTE,"search","selection","dual_prefix","postprocess_logits")}))
    for clock in ("wall","event"):
        for d in POOLS:
            all_rows=[r for r in ledger if r["dataset"]==d and r["clock"]==clock]
            base, *branches=all_rows
            assert base["branch"]=="all" and sum(t["images"] for t in branches)==base["images"]
            for src,target in (("route_contribution_ms","routing"),("decision_contribution_ms","decision_saved")):
                assert abs(sum(t[src] for t in branches)-base[target])<1.e-6
            assert abs(sum(t["route_share"] for t in branches)-1.)<1.e-6
    return ledger,table


def resources(pair):
    table=[]
    out=[]
    ready=load(U/"attempts"/pair.r["run"]/"ready.json")
    for j,label in enumerate(pair.labels):
        formal=pair.subset(range(100),j)
        all_rows=[r for r in pair.all if r["arm"]==label]
        residency=ready["host"]
        r=dict(**pair.values,arm=label,n=len(formal),n_with_warm=len(all_rows),
               entry_visual=576 if j==0 else 192, prompt_rows=formal[0]["rows"],
               layers=28,kv_dtype="bfloat16",kv_heads=4,kv_head_dim=128,
               prefill_kv_bytes=formal[0]["prompt_kv"]["bytes"],
               final_rows_min=min(i["final_kv"]["shape"][2] for i in formal),
               final_rows_max=max(i["final_kv"]["shape"][2] for i in formal),
               final_kv_bytes_min=min(i["final_kv"]["bytes"] for i in formal),
               final_kv_bytes_max=max(i["final_kv"]["bytes"] for i in formal),
               parameter_bytes=ready["model"]["parameter_bytes"],
               pid_pinned_bytes=residency["pinned_bytes"],pid_scalars_bytes=residency["scalar_bytes"],
               pid_gpu_index_bytes=ready["gpu_permutation_bytes"],pid_gpu_ready_bytes=ready["gpu_before"],
               pid_persistent_gpu_bank_bytes=0)
        for key in ("peak","temporary","reserved","nvml","start_alloc"):
            r[key+"_max"]=max(t[key] for t in formal)
            r[key+"_max_with_warm"]=max(t[key] for t in all_rows)
            r[key+"_p50"]=float(np.median([t[key] for t in formal]))
        sent=[t["route"]["bank_bytes"] for t in formal]
        r.update(transfer_min=min(sent),transfer_max=max(sent),transfer_mean=float(np.mean(sent)),
                 transfer_total=sum(sent))
        table.append(r)
        stats=[t[k] for t in formal for k in ("before","after")]
        # A peer can be the original hold, another timing job, a diagnostic job or absent.
        all_jobs={load(p/"spawn.json")["pid"]:load(p/"request.json")["stage"]
                  for p in (U/"attempts").iterdir() if (p/"spawn.json").exists()}
        holds={int(v["pid"]) for p in U.glob("groups/*/handoff.json") for v in load(p)["checks"].values()}
        def site(i,pid):
            return all_jobs.get(pid,"hold" if pid in holds else "other")
        signatures=Counter()
        for t in formal:
            for field in ("peers_start","peers_end"):
                sig=tuple((int(i),"+".join(site(i,p) for p in ids) or "idle")
                          for i,ids in sorted(t[field].items()) if i!=str(pair.r["card"]))
                signatures[sig]+=1
        row=dict(**pair.values,arm=label,samples=len(stats),
                 peers=" | ".join(" ".join(f"gpu{i}={kind}" for i,kind in sig)+f" n={n}"
                                  for sig,n in sorted(signatures.items())))
        for key in ("load1","temperature","sm","power_mw","utilization"):
            a=[e[key] for e in stats]
            row[key+"_min"]=min(a)
            row[key+"_max"]=max(a)
            row[key+"_mean"]=float(np.mean(a))
        row.update(power_limit_mw=stats[0]["limit_mw"],sw_cap=sum(bool(e["reasons"]&4) for e in stats))
        out.append(row)
    return table,out


def contrasts(folder,dist,main):
    aggregate={r["method"]:r for r in main if r["metric"]=="decision" and r["dataset"]=="pool"
               and r["branch"]=="all"}
    rows=[]
    for m in CANDIDATES[1:]:
        if PRIMARY not in dist or m not in dist:
            continue
        for j,k in enumerate(("p50","p95")):
            a=aggregate[m]["both_"+k+"_ratio"]
            b=aggregate[PRIMARY]["both_"+k+"_ratio"]
            dif=dist[m][:,j,0]-dist[PRIMARY][:,j,0]
            quotient=dist[m][:,j,0]/dist[PRIMARY][:,j,0]
            rows.append(dict(method=m,reference=PRIMARY, statistic=k,draws=len(dif),ratio=a,ref_ratio=b,
                             difference=a-b,difference_lo=np.quantile(dif,.025),difference_hi=np.quantile(dif,.975),
                             relative=a/b,relative_lo=np.quantile(quotient,.025),relative_hi=np.quantile(quotient,.975)))
    if rows:
        csv_out(folder,"normalized_comparison",rows)
    else:
        (folder/"normalized_comparison.csv").write_text(
            "method,reference,statistic,draws,ratio,ref_ratio,difference,difference_lo,"
            "difference_hi,relative,relative_lo,relative_hi\n")
    return rows


def bank_sizes(items, measured):
    """Describe the two pre-existing bank sizes. The small bank covers one product, not a sweep."""
    stock=load(U/"assets.json")["banks"]
    groups=defaultdict(list)
    for j,item in enumerate(items):
        product=item["source"]+"/"+item["category"]
        groups[stock[product]["n"]].append(j)
    assert {n:len(p) for n,p in groups.items()}=={12:2,32:98}
    result=[]
    for m in CANDIDATES:
        if (m,"main",0) not in measured or (m,"segments",0) not in measured:
            continue
        main=Pair(measured[m,"main",0],items)
        segmented=Pair(measured[m,"segments",0],items)
        for n,pos in sorted(groups.items()):
            labels={items[j]["source"]+"/"+items[j]["category"] for j in pos}
            d,c=[np.asarray([x["decision"] for x in main.subset(pos,l)]) for l in (0,1)]
            row=dict(method=m,n_ref=n,products=len(labels),images=len(pos),pairs=len(c),
                     group=next(iter(labels)) if len(labels)==1 else "multiple",
                     D_p50=np.median(d),candidate_p50=np.median(c),ratio=np.median(d)/np.median(c),
                     faster=int((c<d).sum()),slower=int((c>d).sum()),
                     D_minus_candidate_mean=np.mean(d-c),mean_bank_bytes=np.mean(
                        [x["route"]["bank_bytes"] for x in main.subset(pos,1)]))
            means=[{k:np.mean([x["wall_parts"][k] for x in segmented.subset(pos,l)])
                     for k in ("lm","projection","routing","bank_transfer","patch_search","merger_search","decision")}
                   for l in (0,1)]
            row.update(language_saved=sum(means[0][k]-means[1][k] for k in ("lm","projection")),
                       routing=means[1]["routing"],bank_transfer=means[1]["bank_transfer"],
                       merger_search=means[1]["merger_search"],patch_search=means[1]["patch_search"],
                       segment_net=means[0]["decision"]-means[1]["decision"])
            result.append(row)
    return result


def process(folder,incomplete=False):
    items,draws=read_draws()
    measured=accepted(require_complete=not incomplete)
    buckets=defaultdict(list)
    ratios={}
    for m in CANDIDATES:
        for k,n in [("main",i) for i in FIXED]+[("segments",0)]:
            if (m,k,n) not in measured:
                continue
            pair=Pair(measured[m,k,n],items)
            r,l=resources(pair)
            buckets["memory"].extend(r)
            buckets["load"].extend(l)
            if k=="main":
                rows=timed_rows(pair,draws,ratios)
                buckets["fixed" if n else "natural"].extend(rows)
                buckets["throughput"].extend(throughput(pair))
            else:
                cost,breakdown=diagnostics(pair)
                buckets["ledger"].extend(cost)
                buckets["parts"].extend(breakdown)
    assert set(ratios)=={m for m,stage,n in measured if stage=="main" and not n}
    by_size=bank_sizes(items,measured)
    if by_size:
        buckets['bank_groups']=by_size
    for k,v in buckets.items():
        csv_out(folder,k,v)
    main=buckets["natural"]
    contrasts(folder,ratios,main)
    primary=[r for r in main if (r["dataset"],r["branch"],r["metric"])==("pool","all","decision")]
    if primary:
        names=("method","card","n_each","both_D_p50","both_candidate_p50","both_p50_ratio","p50_lo","p50_hi",
               "both_p50_ms_saved","both_p50_reduction","forward_p50_ratio","reverse_p50_ratio",
               "both_D_p95","both_candidate_p95","both_p95_ratio","p95_lo","p95_hi",
               "both_D_mean","both_candidate_mean","classification","tail_slower")
        csv_out(folder,"decision",[{k:r[k] for k in names} for r in primary])
    return {r["method"]:r["both_p50_ratio"] for r in primary}



def common_u(folder,tests):
    """Compare measured stages on exactly the same U images. No cross-device latency ratios."""
    from signals import P53, SHORT, LONG, FR, FO
    from quality_eff import paired_changes
    intervals=decisions("segments")
    bars={}
    for method in (LONG,SHORT,P53):
        selected,=[r for r in intervals[method,"segments",0] if r["status"]=="accepted"]
        bars[method]={r["id"]:r for r in records(selected["raw"]["path"])
                      if not r["warm"] and r["arm"]==method and r["route"]["branch"]=="U"}
    assert bars[LONG].keys()==bars[SHORT].keys()==bars[P53].keys() and len(bars[LONG])==33
    summary=[]
    for m,group in bars.items():
        k={LONG:178,SHORT:41,P53:0}[m]
        for a in ("all",FR,FO):
            q=[r for r in group.values() if a=="all" or r["route"]["action"]==a]
            if not q:
                continue
            assert all(r["route"]["steps"]==k+192 for r in q)
            xs=[v["route"]["x"] for v in q if v["route"]["x"] is not None]
            for flavor in ("wall","event"):
                data=[r[flavor+"_parts"] for r in q]
                for keys,label in [((x,),x) for x in ("single",*DUAL,"continuation","routing")]+[
                    (DUAL,"dual_prefix"),(SELECTION,"selection")]:
                    t=[sum(row[v] for v in keys) for row in data]
                    summary.append(dict(method=m,action=a,images=len(q),prefix=k,steps=192+k,clock=flavor,
                           field=label, x_min=min(xs) if xs else None,x_max=max(xs) if xs else None,
                           x_mean=np.mean(xs) if xs else None,**distribution(t)))
    csv_out(folder,"common_u",summary)
    changes=[]
    for a,b in ((LONG,SHORT),(LONG,P53),(SHORT,P53)):
        for d in POOLS:
            q=[r for r in tests if r["arms"][a]["branch"]==r["arms"][b]["branch"]=="U"
               and (d=="pool" or r["product"].split("/")[0]==d)]
            for x,y in [("all","all"),(FR,FR),(FR,FO),(FO,FR),(FO,FO)]:
                sub=[r for r in q if x=="all" or (r["arms"][a]["action"],r["arms"][b]["action"])==(x,y)]
                hits=sum(r["id"] in bars[LONG] for r in sub)
                changes.append(dict(method=a,reference=b,dataset=d,action=x,ref_action=y,timing_n=hits,
                                    **paired_changes(sub,a,b)))
    return csv_out(folder,"common_u_changes",changes)


if __name__=="__main__":
    path=U/"draft"/run_id()
    path.mkdir(parents=True)
    print(path,flush=True)
    print(process(path,incomplete="--draft" in sys.argv))
