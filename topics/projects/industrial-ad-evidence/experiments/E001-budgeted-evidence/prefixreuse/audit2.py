"""MMAD pilot. Audit all forks once in the original question order."""
from collections import defaultdict
import numpy as np
from common import parent_file,read_jsonl,save
from multitask.panel import panel
from multitask.grade import TASK,item,bootstrap
from scorecard import parents,read,table,metric,dump_metrics


def verify_cache(k,rows):
    assert k["layers"]==36 and k["storage_tensors"]==72 and k["shape"]==[1,2,rows,128]
    assert k["logical"]==k["storage"]==rows*36864


def grade_event(row,q,info,tokens):
    y=info["answer"]
    task=TASK[q["task"]]
    if task=="ad":
        task+=".bad" if row["status"]=="abnormal" else ".good"
    assert 1<=len(y["tokens"])<=8
    return dict(task=task,**item(q,y,tokens),length=len(y["tokens"]),raw=tuple(y["tokens"]),
                first=y["tokens"][0],hash=info["digest"],score=np.asarray(y["scores"]),**info["clock"])


def counts(x,k):
    return sum(z[k] for z in x)


def collect(cfg,records,panel_rows,old):
    raw=[]
    charges=[]
    changes=[]
    for i,(row,record,prev) in enumerate(zip(panel_rows,records,old,strict=True)):
        assert record["id"]==row["id"]==prev["id"]
        questions=row["questions"]
        assert record["qids"]==prev["qids"]==[q["id"] for q in questions]
        for a in cfg["arms"]:
            details=prev["arm"][a]["info"]
            assert all(d["pre"]==76 and d["prefix"]==125 for d in details)
            n=len(questions)
            modes=("pre","post") if cfg["probe"] else ("pre","post","null","locked")
            for kind in "ABC":
                seen=[]
                blocks=[b for b in record["blocks"] if b["kind"]==kind]
                assert len(blocks)==(n if kind=="C" else 1)
                active=(*modes,"vision","text") if kind!="A" else modes
                times=defaultdict(list)
                for block in blocks:
                    b=block["arms"][a]
                    tail=block["after"]
                    verify_cache(block["full"],272+tail)
                    verify_cache(b["storage"],125+tail)
                    assert set(b["digests"])==set(active)
                    assert set(b["drift"])==({"before","visual","tail"} if tail else {"before","visual"})
                    for region,d in b["drift"].items():
                        assert d["rel1"]<.003 and 0<=d["equal"]<=d["n"]
                        changes.append(dict(i=i,arm=a,kind=kind,region=region,**d))
                    if kind=="A":
                        assert block["full_sha"]==prev["arm"]["full"]["reuse"]["kv"]["digest"]
                        assert b["digests"]["pre"]==prev["arm"][a]["reuse"]["kv"]["digest"]
                    for j in block["indices"]:
                        seen.append(j)
                        assert tail==dict(A=0,B=1,C=details[j]["tail"]-1)[kind]
                        info=dict(b["events"][str(j)],full=block["events"][str(j)])
                        assert set(info)=={"full",*active}
                        vals={m:grade_event(row,questions[j],r,cfg["tokens"]) for m,r in info.items()}
                        for m,t in vals.items():
                            if kind=="A" and m in ("full","pre"):
                                target=prev["arm"]["full" if m=="full" else a]["reuse"]["requests"][j]
                                assert target["answer"]==info[m]["answer"] and t["hash"]==target["digest"]
                            if m!="full":
                                for ref in ("full","pre","post"):
                                    diff=info[m][ref]
                                    assert diff["identical"]==(t["hash"]==vals[ref]["hash"])
                                    assert diff["top"]==(t["first"]==vals[ref]["first"])
                                    assert diff["letter"]==np.max(np.abs(t["score"]-vals[ref]["score"]))
                                t["max_z"]=info[m]["pre"]["peak"]
                                t["mae_z"]=info[m]["pre"]["mean"]
                            times[m].append(t)
                            raw.append(dict(i=i,j=j,arm=a,kind=kind,mode=m,source=row["source"],
                                        status=row["status"],after=tail,**t))
                assert seen==list(range(n))
                for mode in ("full","pre","post"):
                    y=times[mode]
                    cache="full" if mode=="full" else "short"
                    mem=[b["full"]["storage"] if cache=="full" else b["arms"][a]["storage"]["storage"] for b in blocks]
                    prepare=sum(b["clocks"]["full_ms"] if mode!="pre" else b["arms"][a]["pre_ms"] for b in blocks)
                    cut=sum(b["arms"][a]["cut_ms"] for b in blocks) if mode=="post" else 0.
                    ask=counts(y,"prefill")
                    gen=counts(y,"generate")
                    charges.append(dict(i=i,source=row["source"],arm=a,kind=kind,mode=mode,
                                   questions=n,builds=len(blocks),prepare=prepare,cut=cut,ask=ask,gen=gen,
                                   ttft=prepare+cut+ask,total=prepare+cut+ask+gen,
                                   tokens=counts(y,"length"),bytes_min=min(mem),bytes_max=max(mem)))
    return raw,charges,changes


def group(raw,*keys):
    rows=defaultdict(list)
    for z in raw:
        rows[tuple(z[k] for k in keys)].append(z)
    return rows


def draw(samples,attr,mean=False):
    # Each independent unit is one image, with all its questions in the slice.
    clusters=list(group(samples,"i").values())
    w=bootstrap([c[0]["source"] for c in clusters])
    vals=np.array([sum(attr(t) for t in c) for c in clusters])
    denom=np.array(list(map(len,clusters))) if mean else np.ones_like(vals)
    total=vals[w].sum(1)
    if mean:
        total=total/denom[w].sum(1)
    lo,hi=np.quantile(total,[.025,.975])
    return vals.sum()/denom.sum() if mean else vals.sum(),lo,hi


def agree(t,other):
    return int(t["resp"]==other["resp"])


def score(raw):
    idx={(z["i"],z["j"],z["arm"],z["kind"],z["mode"]):z for z in raw}
    assert len(idx)==len(raw)
    def get(t,m,k=None):
        return idx[(t["i"],t["j"],t["arm"],k or t["kind"],m)]
    stats=[]
    effects=[]
    present={r["mode"] for r in raw}
    for (a,k,m),rows in sorted(group(raw,"arm","kind","mode").items()):
        pre=lambda t:get(t,"pre")
        full=lambda t:get(t,"full")
        for scope in ("all","abnormal","normal",*sorted(set(z["task"] for z in rows)),
                      *sorted(set("source."+z["source"] for z in rows))):
            s=[r for r in rows if scope in ("all",r["task"],r["status"],"source."+r["source"])]
            if not s:
                continue
            pack=group(s,"i")
            details=dict(arm=a,kind=k,mode=m,scope=scope,items=len(pack),n=len(s))
            record=dict(**details,complete=sum(all(t["hit"] for t in x) for x in pack.values()),
                      **{field:counts(s,field) for field in ("hit","strict","tie","valid","limit","token")},
                      margin=counts(s,"margin")/len(s),
                      **{field:sum(t[field]!=pre(t)[field] for t in s) for field in ("raw","first","resp","hash")},
                      won=sum(t["hit"]>pre(t)["hit"] for t in s),
                      lost=sum(t["hit"]<pre(t)["hit"] for t in s),
                      full_missed=sum(full(t)["hit"] and not pre(t)["hit"] for t in s),
                      repair=sum(t["hit"] and full(t)["hit"] and not pre(t)["hit"] for t in s),
                      wrong_both=sum(t["hit"] and not full(t)["hit"] and not pre(t)["hit"] for t in s),
                      match_full=sum(agree(t,full(t)) for t in s),
                      toward=sum(agree(t,full(t)) and not agree(pre(t),full(t)) for t in s),
                      away=sum(not agree(t,full(t)) and agree(pre(t),full(t)) for t in s),
                      m_abs_full=np.mean([abs(t["margin"]-full(t)["margin"]) for t in s]),
                      max_letters=max(np.max(abs(t["score"]-pre(t)["score"])) for t in s))
            if m!="full":
                record.update(max_z=max(t["max_z"] for t in s),mae_z=counts(s,"mae_z")/len(s))
            if m in ("full","pre","post","locked","null"):
                baseline=lambda t:get(t,m,"A")
                record.update(vsA=sum(1-agree(t,baseline(t)) for t in s),
                              wonA=sum(t["hit"]>baseline(t)["hit"] for t in s),
                              lostA=sum(t["hit"]<baseline(t)["hit"] for t in s),
                              marginA=np.mean([t["margin"]-baseline(t)["margin"] for t in s]),
                              max_A=max(np.max(abs(t["score"]-baseline(t)["score"])) for t in s))
            if m=="locked":
                record.update(vs_post=sum(1-agree(t,get(t,"post")) for t in s))
            if scope=="all":
                d,lo,hi=draw(s,lambda t:t["hit"]-pre(t)["hit"])
                assert d==record["won"]-record["lost"]
                record.update(net=d,lo=lo,hi=hi)
            stats.append(record)
            if m!="post" or scope.startswith("source."):
                continue
            for field in ("hit","margin"):
                terms=dict(post_pre={"post":1,"pre":-1},post_full={"post":1,"full":-1})
                if k!="A":
                    terms["extra_vsA"]={"post":1,"pre":-1,"post.A":-1,"pre.A":1}
                if "locked" in present and k!="A":
                    terms.update(text_first={"text":1,"pre":-1},text_last={"locked":1,"vision":-1},
                          visual_first={"vision":1,"pre":-1},visual_last={"locked":1,"text":-1},
                          text={"text":.5,"pre":-.5,"locked":.5,"vision":-.5},
                          vision={"vision":.5,"pre":-.5,"locked":.5,"text":-.5},
                          interaction={"locked":1,"pre":1,"text":-1,"vision":-1})
                for term,weights in terms.items():
                    def contrast(t):
                        return sum(get(t,*key.split("."))[field]*weight for key,weight in weights.items())
                    value,lo,hi=draw(s,contrast,field=="margin")
                    effects.append(dict(**details,field=field,term=term,value=value,lo=lo,hi=hi))
    return stats,effects


def clocks(charges,changes):
    times=[]
    drift=[]
    for (arm,kind,mode),s in sorted(group(charges,"arm","kind","mode").items()):
        n=len(s)
        builds=counts(s,"builds")
        answers=counts(s,"questions")
        ref={r["i"]:r for r in charges if r["arm"]==arm and r["kind"]==kind and r["mode"]=="pre"}
        d,lo,hi=draw(s,lambda t:t["total"]-ref[t["i"]]["total"],True)
        times.append(dict(arm=arm,kind=kind,mode=mode,items=n,builds=builds,n=answers,
             ms_build=counts(s,"prepare")/builds,ms_crop=counts(s,"cut")/builds,
             ms_ask=counts(s,"ask")/answers,ms_generate=counts(s,"gen")/answers,ms_each=counts(s,"total")/answers,
             **{k:counts(s,k)/n for k in ("prepare","cut","ask","gen","ttft","total","tokens")},
             p95=np.quantile([t["total"] for t in s],.95),delta=d,lo=lo,hi=hi,
             bytes_min=min(t["bytes_min"] for t in s),bytes_max=max(t["bytes_max"] for t in s)))
    for (arm,kind,region),s in sorted(group(changes,"arm","kind","region").items()):
        drift.append(dict(arm=arm,kind=kind,region=region,blocks=len(s),equal=counts(s,"equal")/counts(s,"n"),
                     **{k:max(t[k] for t in s) for k in ("peak1","rel1","peak","rel")},
                     avg_rel=counts(s,"rel")/len(s)))
    return times,drift


def main():
    initial,readout,job,baseline=parents()[:4]
    cfg=read(job)
    assert cfg["inputs"][:3]==[initial,readout,baseline] and cfg["cap"]==8
    assert read(baseline)["tokens"]==cfg["tokens"]
    n=cfg["items"]
    panel_rows=panel(initial,"pilot")[:n]
    records=read_jsonl(parent_file(job,"events.jsonl"))
    old=read_jsonl(parent_file(baseline,"events.jsonl"))[:n]
    assert len(panel_rows)==len(records)==n and sum(len(r["questions"]) for r in panel_rows)==cfg["questions"]
    raw,charges,changes=collect(cfg,records,panel_rows,old)
    counts_by_arm=group(raw,"arm","kind","mode")
    assert all(len(s)==cfg["questions"] for s in counts_by_arm.values())
    stats,effects=score(raw)
    for r in stats:
        assert r["toward"]+r["away"]<=r["resp"]
        assert r["won"]==r["repair"]+r["wrong_both"]
        assert r["full_missed"]>=r["repair"]
        assert r["hit"]<=r["valid"]<=r["n"]
    if not cfg["probe"]:
        for key,rows in group(effects,"arm","kind","field","scope").items():
            q={r["term"]:r["value"] for r in rows}
            if key[1]=="A":
                continue
            assert np.isclose(q["vision"]+q["text"],q["visual_first"]+q["text_last"])
            assert np.isclose(q["interaction"],q["text_last"]-q["text_first"])
            assert np.isclose(q["interaction"],q["visual_last"]-q["visual_first"])
    times,drift=clocks(charges,changes)
    for name,data in dict(crop_score=stats,crop_effects=effects,crop_ms=times,drift=drift,
                        raw=raw,changes=changes,charges=charges).items():
        table(name+".csv",data)
    dump_metrics([metric("MI02","mmad",".".join((z["arm"],z["kind"],z["mode"])),
                  "hit",z["hit"],"answers","crop_score.csv") for z in stats if z["scope"]=="all"])
    save("summary.json",dict(job=job,probe=cfg["probe"],items=n,questions=cfg["questions"],
              draws=4096,seed=2481,rows=len(raw),full_twice=True))


if __name__=="__main__":
    main()
