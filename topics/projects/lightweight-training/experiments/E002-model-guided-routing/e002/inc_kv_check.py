"""Audit R9/R10: raw per-question traces, cold vs reused cost, numerical controls.

R9 compares R8 recomputations at fixed coordinates against the new split
forward. Unlike the trajectory interventions, every KV arm scores actual
post-prefix suffix queries including delimiters, text and incremental decode.
"""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import numpy as np
from .config import digest
from .inc_score import load
from .inc_parent import emit
from .inc_kv import check,SCHEDULES
from .runlog import write_json


def read_previous(folder):
    by={}
    for shard,proof in load(folder/"audit.json")["shards"].items():
        f=Path(shard)/"answers/prefix.jsonl"
        assert digest(f)==proof["answers"]
        with f.open() as data:
            for x in map(json.loads,data):
                if x["arm"] in ("F","Cache"):
                    key=(x["question_id"],x["arm"])
                    assert key not in by
                    by[key]=x
    assert len(by)==720
    return by


def difference(x,y):
    return dict(token_diff=int(x["answer"]["first_token"]!=y["answer"]["first_token"]),
                text_diff=int(x["answer"]["ids"]!=y["answer"]["ids"]),
                score_diff=int(x["scores"]!=y["scores"]),
                abs_gap=abs(x["margin"]-y["margin"]),signed=x["margin"]-y["margin"])


def run(folder,previous,out):
    audit=load(folder/"audit.json")
    assert not out.exists() and audit["sha"]["cases.csv"]==digest(folder/"cases.csv")
    prior=read_previous(previous) if previous else {}
    comparisons=[]
    costs={}
    signatures,identities={},{}
    expected,observed=set(),set()
    witnesses=[]
    sources={}
    work=Counter()
    for f,proof in audit["shards"].items():
        path=Path(f)
        spec=path.parents[1]/"provenance/native.json"
        if not spec.exists():
            continue
        meta=load(spec)
        if "schedules" not in meta:
            continue
        assert meta["schedules"]=={k:list(v) for k,v in SCHEDULES.items()}
        assert proof["sha256"]==digest(path)
        sources[f]=proof["sha256"]
        marker=path.parents[1]/"acceptance/kv.json"
        w=load(marker)
        assert w["passed"]
        witness=False
        with path.open() as data:
            rows=list(map(json.loads,data))
        assert len(rows)==proof["rows"]
        for row in rows:
            check(row)
            assert row["test"]=="inc-kv" and row["status"]=="passed"
            a=row["arm"]
            sel=row["selection"]
            q=row["question_id"]
            h=sel["kv"]
            arm=a+(".r2" if row["support"]=="R2" else "")
            query=sel["query_cells"]
            assert len(query)==24 and h["suffix"]==row["input"]["text_tokens"]+24-15
            token=(row["support"],q)
            key=token+(arm,)
            assert key not in observed
            observed.add(key)
            sig=(sel["row_hashes"],sel["pos_sha256"],sel["template_sha256"])
            assert identities.setdefault(token,sig)==sig
            support=sel["support_view_id"]
            ident=(h["full_hash"],h["prefix_sha256"])
            assert signatures.setdefault(support,ident)==ident
            if "square_absolute_relative" in h:
                e=h["square_absolute_relative"]
                assert 0<=e[1]<.01 and e[0]>=0
                witnesses.append(dict(shard=str(path.parents[1]),arm=arm,id=q,max_abs=e[0],max_rel=e[1]))
                if w["arm"]==a:
                    assert not witness and w["replay"]["question_id"]==q
                    assert difference(row,w["replay"])["text_diff"]==0 and row["scores"]==w["replay"]["scores"]
                    witness=True
                    if previous:
                        old=prior[q,"F"]
                        assert w["stock"]["scores"]==old["scores"] and w["stock"]["answer"]["ids"]==old["answer"]["ids"]
            if previous:
                old=prior[q,"F"]
                assert all(sel[k]==old["selection"][k] for k in ("row_hashes","source_hash","query_cells",
                               "pos_sha256","template_sha256","support_view_id"))
                if a in ("kv24.dense","kv24.thin"):
                    k="F" if a=="kv24.dense" else "Cache"
                    comparisons.append(dict(arm=a,reference=k,question_id=q,role=row["role"],product=row["product"],
                                            **difference(row,prior[q,k])))
            layers=SCHEDULES[a.split(".")[1]]
            budget=tuple(w-15 for w in h["widths"])
            assert budget==tuple(576 if i+1 in layers else 64 for i in range(28))
            info=dict(arm=arm,full_layers=len(layers),prefix_visual=576,suffix_visual=24,
                      per_layer_mean=sum(budget)/28,visual_kv_bytes=sum(budget)*2*4*128*2,
                      all_kv_bytes=sum(h["widths"])*2*4*128*2,
                      min_ref=min(budget),max_ref=max(budget))
            assert costs.setdefault(arm,info)==info
            work[arm]+=1
        assert witness
    assert costs and all(count>=2*audit["n"] for count in work.values())
    if prior:
        assert len(comparisons)==len(prior)
    out.mkdir(parents=True)
    summaries=[]
    if comparisons:
        emit(out/"numerics.csv",comparisons)
        for a in ("kv24.dense","kv24.thin"):
            stats=[z for z in comparisons if z["arm"]==a]
            gaps=np.array([z["abs_gap"] for z in stats])
            summaries.append(dict(arm=a,n=len(stats),tokens=sum(z["token_diff"] for z in stats),
                texts=sum(z["text_diff"] for z in stats),scores=sum(z["score_diff"] for z in stats),
                max_abs=float(gaps.max()),mean_abs=float(gaps.mean()),median_abs=float(np.median(gaps))))
        emit(out/"endpoints.csv",summaries)
    emit(out/"sdpa.csv",witnesses)
    emit(out/"cost.csv",[dict(x,records=work[x["arm"]]) for x in costs.values()])
    write_json(out/"audit.json",dict(file=digest(__file__),sources=sources,
        scorer=digest(folder/"audit.json"),previous=digest(previous/"audit.json") if previous else None,
        prefixes=len(signatures),witnesses=len(witnesses),records=len(observed),endpoints=summaries,
        max_square_relative=max(z["max_rel"] for z in witnesses),
        note="Stored budget is scheduled K+V BF16 for one support, four KV heads, head_dim 128. "
             "The quality worker keeps full and sparse buffers for controlled comparisons and builds "
             "the 591-token prefix once per pair, even for a reused support. No measured deployment time.",
        sha={p.name:digest(p) for p in out.glob("*.csv")}))
    print(len(signatures),len(observed),summaries,max(z["max_rel"] for z in witnesses))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--folder",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--previous",type=Path)
    run(**vars(p.parse_args()))
