"""R47. Independently reconstruct discrete choices from verified parents and raw Q09 distances."""
from collections import Counter,defaultdict
from hashlib import sha256
import numpy as np
from arm_checks import same,eq_or_fail,EVIDENCE,VISUAL
from control import put,sha
from runio import rows,product
from study import select_paths
from verify_run import readlines
from map_store import Evidence,expand
from online_equivalence import witnesses
from high_verify import layer_stats,rebuild
from route_arms import row_signature
from anchor_cross import (S,T,PARENT,CONTROLS,ARMS,ALL,CHECK_S,CHECK_T,LOCK_A,LOCK_Z,
                          LOCAL,REMOTE,BLIND,TRACE)


def signature(values):
    return sha256(np.asarray(values,dtype="<i8").tobytes()).hexdigest()


def locked(raw,peaks):
    result=list(raw)
    for i in peaks:
        if i not in raw:
            k=next(j for j in reversed(result) if j not in peaks)
            result.remove(k)
            result.append(i)
    assert len(set(result))==len(result)==192
    return result


def independent(a,z,visual_hash,s,t):
    rank,assigned,actual=rebuild(a,z,"z")
    assert sorted(range(576),key=lambda i:-float(a[i]))[:192]==s
    assert actual[:192].tolist()==t
    peaks=rank[:2].tolist()
    left,right=locked(s,peaks),locked(t,peaks)
    common=set(left)&set(right)
    def distance(i):
        return min((i//24-j//24)**2+(i%24-j%24)**2 for j in peaks)
    def own(arm):
        return sorted(set(arm)-common,key=lambda x:(distance(x),x))
    l,r=own(left),own(right)
    m=len(l)
    assert len(r)==m==192-len(common) and set(peaks)<=common
    seed=int(sha256(("42|R47|"+visual_hash).encode()).hexdigest(),16)
    pos=[i for i in range(m) if m%2==0 or i!=m//2]
    shuffled=np.random.default_rng(seed).permutation(pos)
    choices={LOCAL:set(range(m//2)), REMOTE:set(range(m-m//2,m)), BLIND:set(shuffled[:m//2].tolist())}
    orders={CHECK_S:s,CHECK_T:t,LOCK_A:left,LOCK_Z:right}
    for name,take in choices.items():
        assert len(take)==m//2
        core=common.union(r[i] if i in take else l[i] for i in range(m))
        assert len(core)==192
        orders[name]=peaks+sorted(core-set(peaks),key=lambda i:(-float(a[i]),i))
    meta=dict(anchors=peaks,added_a=len(set(peaks)-set(s)),added_z=len(set(peaks)-set(t)),
              shared=len(common),m=m,z_sha=row_signature(z),assigned_sha=row_signature(assigned),
              order_a_sha=signature(s),order_z_sha=signature(t),lock_a_sha=signature(left),
              lock_z_sha=signature(right),pairs_sha=signature(list(zip(l,r,strict=True))))
    result={}
    for name,order in orders.items():
        indices=set(order)
        take_l=[i for i,j in enumerate(l) if j in indices]
        take_r=[i for i,j in enumerate(r) if j in indices]
        if name in ARMS:
            assert len(take_l)+len(take_r)==m and indices>=common and set(take_l).isdisjoint(take_r)
        if name in choices:
            assert set(take_r)==choices[name]
        dl=sum(distance(l[i]) for i in take_l)
        dr=sum(distance(r[i]) for i in take_r)
        stats=dict(meta,take_a=len(take_l),take_z=len(take_r),
                   changed_vs_s=len(indices-set(s)),changed_vs_t=len(indices-set(t)),
                   changed_vs_lock_a=len(indices-set(left)),changed_vs_lock_z=len(indices-set(right)),
                   d2_sum_a=dl,d2_sum_z=dr,d2_mean_a=dl/len(take_l) if take_l else None,
                   d2_mean_z=dr/len(take_r) if take_r else None,
                   d2_delta=sum(map(distance,order))-sum(map(distance,left)),take_sha=signature(take_r))
        assert set(stats)==set(TRACE)
        result[name]=(order,stats)
    return result


def check(group,ref,item,source,totals):
    base,s,t=ref[PARENT],ref[S],ref[T]
    common=(*VISUAL,"signals","gate_arm","maps_sha","branch")
    for other in (s,t):
        same(other,base,common)
    same(t,base,("merger_sha","gram_sha"))
    h=base["branch"]=="H"
    if h:
        maps=expand(source.read(item,full=True)["maxima"])
        assert row_signature(maps)==base["maps_sha"] and row_signature(maps[0])==base["merger_sha"]
        mu,sigma=layer_stats(product(item))
        z=((maps.astype(np.float64)[None]-mu)/sigma).mean(axis=1)[0]
        assert row_signature(z)==t["z_sha"]
        expected=independent(maps[0],z,base["visual_hash"],s["order"],t["order"])
        assert expected[CHECK_T][1]["assigned_sha"]==t["assigned_sha"]
    else:
        assert base["branch"]=="L"
        for other in (s,t):
            same(other,base,EVIDENCE)
    for arm,x in group.items():
        for other in (*ref.values(),*group.values()):
            eq_or_fail(x,other)
        same(x,base,(*common,"merger_sha"))
        if not h:
            same(x,base,(*EVIDENCE,"action","steps","tracks","gram_sha","x"))
            assert set(TRACE).isdisjoint(x)
            continue
        assert "gram_sha" not in x and x["x"] is None and x["steps"]==0 and x["action"]==arm
        order,stats=expected[arm]
        assert order==x["order"] and stats=={k:x[k] for k in TRACE}
        assert x["anchors"]==t["z_peaks"]
        if arm in CONTROLS:
            same(x,s if arm==CHECK_S else t,EVIDENCE)
        c=totals[item["dataset"],item["product"],item["role"],arm]
        c.update(high=1,**{k:stats[k] for k in TRACE[1:13]})
        c.update(changed_a=int(bool(x["added_a"])),changed_z=int(bool(x["added_z"])),small=int(x["m"]<2),
                 odd=x["m"]%2,delta=x["d2_delta"])
    return h


def audit(root,f):
    cfg=f["config"]
    assert cfg["arms"]==(ALL if cfg["audit"] else ARMS)
    assert cfg["k"]==192 and cfg["audit"]==bool(not cfg.get("cache_run"))
    data={r["id"]:r for r in rows(cfg["samples"])}
    assert len(data)=={"smoke":6,"regression":72,"A":12221}[cfg["samples"][0]]
    parents=witnesses(f,data,{"G18":[S],"R26":[T],"R19":[PARENT]})
    previous={}
    if cfg["repeat_parent"]:
        for p in select_paths([cfg["repeat_parent"]]):
            for row in readlines(p):
                key=row["id"],row["arm"]
                if row["arm"] in cfg["arms"]:
                    assert key not in previous
                    previous[key]=row
    count=len(previous)
    assert count==len(cfg["arms"])*{6:0,72:6,12221:72}[len(data)]
    totals=defaultdict(Counter)
    n=0
    with Evidence("Q09") as source:
        assert source.root.name in f["parent_run_ids"]
        for p in sorted(root.glob("attempt-001/*/predictions.jsonl")):
            stream=iter(readlines(p))
            for first in stream:
                sid=first["id"]
                group={}
                for j,name in enumerate(cfg["arms"]):
                    r=next(stream) if j else first
                    assert (r["id"],r["arm"])==(sid,name)
                    if (sid,name) in previous:
                        old=previous.pop((sid,name))
                        assert all(old[k]==r[k] for k in r.keys()|old.keys() if k!="readout_arm")
                    group[name]=r
                n+=check(group,parents.pop(sid),data[sid],source,totals)
    assert not previous and not parents and sum(r["high"] for r in totals.values())==n*len(cfg["arms"])
    dst=root/"arm_checks.json"
    put(dst,dict(images=len(data),repeated=count,high=n,
        products=[dict(dataset=d,product=p,role=g,arm=a,**v) for (d,p,g,a),v in sorted(totals.items())]))
    return dict(arm_rows=len(data)*len(cfg["arms"]),repeated=count,arm_checks=sha(dst),independently_ranked=n)
