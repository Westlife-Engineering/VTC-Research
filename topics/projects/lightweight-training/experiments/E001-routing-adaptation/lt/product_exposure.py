"""IP1. Restrict only the current training run's product coverage inside the A2 cohort."""
import argparse
from collections import Counter, defaultdict, deque
from hashlib import sha256
import json
from pathlib import Path
from random import Random

from .score_io import FIELDS, check, load_manifest

SOURCE="a2_stratified_3072"
LOCK="a1409ac7f8ff274676df7fdf3fd8017bf319c65a9e6288c78e57c17d1a54dee1"
LABELS=("normal","visible","invisible")
SIZES=dict(normal=360,visible=720,invisible=360)
ARMS=("a","b","m","n")


def split(products):
    order=sorted(products,key=lambda x:sha256(("E001/transfer/42/"+x).encode()).digest())
    check(len(set(order))==len(order)==24,"expected 24 products")
    return order[::2],order[1::2]


def sample(views, products, quota):
    """Preserve per-product relative order while round-robin sampling each status."""
    queues={p:deque() for p in products}
    for r in views:
        if r["category"] in queues:
            queues[r["category"]].append(r)
    out=[]
    while len(out)<quota:
        check(any(queues.values()), "not enough eligible train items")
        for p in products:
            if len(out)==quota:
                break
            if queues[p]:
                out.append(queues[p].popleft())
    return out


def concentrated(rows, products, seed):
    order=[r["visibility"] for r in rows[:1440]]
    check(Counter(order)==SIZES,"fixed A2 visibility schedule")
    buckets={}
    rng=Random(seed)
    for s,n in SIZES.items():
        part=sample([r for r in rows if r["visibility"]==s],products,n)
        rng.shuffle(part)
        buckets[s]=deque(part)
    return [buckets[s].popleft() for s in order]


def complement(a,b):
    rng=Random(42)
    m,n=[],[]
    for j in range(0,len(a),8):
        take=set()
        for s in LABELS:
            indices=[i for i in range(j,j+8) if a[i]["visibility"]==s]
            check(len(indices)==SIZES[s]//180,"step prevalence")
            take.update(rng.sample(indices,len(indices)//2))
        for i in range(j,j+8):
            check(a[i]["visibility"]==b[i]["visibility"],"class alignment")
            u,v=(a,b) if i in take else (b,a)
            m.append(u[i])
            n.append(v[i])
    return m,n


def validate(parts):
    ids=lambda a:{r["group_id"] for r in a}
    prod=lambda a:{r["category"] for r in a}
    a,b,m,n=(parts[k] for k in ARMS)
    check(not ids(a)&ids(b) and not ids(m)&ids(n) and ids(a)|ids(b)==ids(m)|ids(n),
          "complementary rotations by group")
    A,B=prod(a),prod(b)
    check(len(A)==len(B)==12 and not A&B and prod(m)==prod(n)==A|B, "product coverage")
    for side,rows in parts.items():
        check(len(rows)==len(ids(rows))==1440, "unique groups")
        for j in range(0,len(rows),8):
            batch=rows[j:j+8]
            check(Counter(r["visibility"] for r in batch)==Counter(normal=2,visible=4,invisible=2),
                  "step balance")
            if side in ("m","n"):
                check(Counter(r["visibility"] for r in batch if r["category"] in A)==
                      Counter(normal=1,visible=2,invisible=1),"mixed schedule")
    for block in zip(a,b,m,n,strict=True):
        u,v,y,z=block
        check(len({r["visibility"] for r in block})==1 and (y,z) in ((u,v),(v,u)),"position mismatch")


def build(rows):
    a,b=split({r["category"] for r in rows})
    aa=concentrated(rows,a,20261228)
    bb=concentrated(rows,b,20261228)
    m,n=complement(aa,bb)
    parts=dict(zip(ARMS,(aa,bb,m,n),strict=True))
    validate(parts)
    return parts


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--manifests",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    data=(args.manifests/(SOURCE+".jsonl")).read_bytes()
    check(sha256(data).hexdigest()==LOCK, "A2 parent lock")
    lines=data.splitlines(keepends=True)
    rows=list(map(json.loads,lines))
    raw={r["group_id"]:z for r,z in zip(rows,lines,strict=True)}
    check(len(rows)==len(raw)==3072 and all(r["role"]==r["support_role"]=="train" for r in rows),
          "source train")
    parts=build(rows)
    args.out.mkdir()
    summary={"parent":LOCK,"products":dict(zip(("a","b"),split({r["category"] for r in rows})))}
    for side,part in parts.items():
        p=args.out/("ip1_"+side+".jsonl")
        with p.open("xb") as stream:
            for r in part:
                stream.write(raw[r["group_id"]])
        files=[]
        validated,qs,panel=load_manifest(p,FIELDS,files,1)
        check(len(validated)==1440 and len(qs)==5760 and panel["role"]=="train","validated manifest")
        stats={key:dict(Counter(r[key] for r in part)) for key in
               ("category","visibility","camera","code","loc")}
        stats["letters"]={f:dict(Counter(r["questions"][f]["target"] for r in part))
                          for f in FIELDS[:3]}
        summary[side]=dict(manifest=files[0],stats=stats,panel=panel)
        print(p.name,files[0]["sha256"],stats["letters"])
    with (args.out/"summary.json").open("x") as out:
        json.dump(summary,out,indent=2)
        out.write("\n")


if __name__=="__main__":
    main()
