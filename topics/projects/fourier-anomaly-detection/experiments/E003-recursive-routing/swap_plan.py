"""D23. Blind matching of coordinates. No outcomes or mask fields in the permutation inputs."""
from __future__ import annotations
from collections import Counter,defaultdict
import hashlib
from pathlib import Path
import sys
from control import digest,get,put
from runio import rows,product
from study import check_stop,select_paths
from verify_run import readlines

PARENT="c18_p_j"
CONTROL="r23_original"
SWAP="r23_swap"
ROTATE="r23_rotate"
BIN="r23_bin"
RANDOM="r23_random"
ARMS=[SWAP,ROTATE,BIN,RANDOM]


def key(image,attempt):
    return hashlib.sha256(f"42/coords/{attempt}/{image}".encode()).digest()


def cycles(ordered):
    """Disjoint transpositions and at most one three-cycle."""
    n=len(ordered)
    pairs=n if n%2==0 else max(0,n-3)
    for i in range(0,pairs,2):
        yield ordered[i:i+2]
    if n>pairs:
        yield ordered[pairs:]


def exchange(groups):
    """Keys are visual hashes only. Group ids are used exclusively to reject collisions."""
    assert groups
    if len(set(groups.values()))==1:
        return {i:i for i in groups}
    for attempt in range(1024):
        order=sorted(groups,key=lambda image:key(image,attempt))
        perm={}
        for part in cycles(order):
            if len(set(groups[k] for k in part))<len(part):
                break
            perm.update(zip(part,part[1:]+part[:1]))
        if len(perm)==len(groups):
            assert set(perm)==set(perm.values())==set(groups)
            assert all(groups[i]!=groups[j] for i,j in perm.items())
            return perm
    # A minority of groups can have two samples. If all cannot move in
    # disjoint swaps (one dominant group), match every possible outside pair.
    dominant,how_many=Counter(groups.values()).most_common(1)[0]
    assert 2*how_many>len(groups),"no legal exchange order"
    major=[k for k in order if groups[k]==dominant]
    rest=[k for k in order if groups[k]!=dominant]
    perm={k:k for k in groups}
    for i,j in zip(major,rest):
        perm[i]=j;perm[j]=i
    return perm


def blind(metadata):
    by=defaultdict(dict)
    for image,(unit,role,branch,group) in metadata.items():
        assert role in ("A","calibration") and branch in ("H","L")
        by[unit,role,branch][image]=group
    donors={};summary=[]
    for (unit,role,branch),members in sorted(by.items()):
        plan=exchange(members)
        assert set(plan)==set(plan.values())==set(members)
        count=Counter()
        for i,j in plan.items():
            if i==j:
                count["self"]+=1
            else:
                assert members[i]!=members[j]
                width=2 if plan[j]==i else 3
                assert width==2 or plan[plan[j]]==i
                count["two" if width==2 else "three"]+=1
        assert count["two"]%2==count["three"]%3==0
        assert sum(count.values())==len(members)
        summary.append(dict(product=unit,role=role,branch=branch,images=len(plan),identity=count["self"],
                            pairs=count["two"]//2,triples=count["three"]//3))
        donors.update(plan)
    assert set(donors)==set(metadata)
    return donors,summary


def material(samples,paths):
    data={};meta={};seen=set()
    for path in paths:
        for r in readlines(path):
            if r["arm"]!=PARENT:continue
            sid=r["id"];s=samples[sid];visual=r["visual_hash"]
            assert sid not in seen and visual not in data
            assert s["role"]==r["role"] and r["sha256"]==s["sha256"]
            assert r["k"]==192==len(r["order"]) and r["selected"]==sorted(set(r["order"]))
            assert len(visual)==64 and int(visual,16)>=0 and r["branch"] in ("L","H")
            assert r["action"]==("j12_joint" if r["branch"]=="H" else "X_RO_2_FO")
            meta[visual]=(product(s),r["role"],r["branch"],s["group_id"])
            data[visual]=dict(order=r["order"],branch=r["branch"])
            seen.add(sid)
    assert seen==samples.keys() and len(data)==len(samples)
    pairs,desc=blind(meta)
    for i,j in pairs.items():
        assert meta[i][:3]==meta[j][:3]
        data[i]["donor"]=j
    return data,desc


def main(path):
    state=get(path);cfg=state["config"]
    assert cfg["pred"]==cfg["parents"]==["G18"] and cfg["samples"]==["A","calibration"]
    samples={s["id"]:s for s in rows(cfg["samples"])}
    check_stop()
    table,summary=material(samples,select_paths(["G18"]))
    out=path.parent/"out";out.mkdir()
    put(out/"assignment.json",table)
    counts=Counter()
    for r in summary:
        counts.update({k:r[k] for k in ("identity","pairs","triples","images")})
    assert counts["images"]==12221
    put(out/"summary.json",dict(groups=summary,assignment=digest(table),counts=counts))
    print(dict(counts))


if __name__=="__main__":
    main(Path(sys.argv[1]))
