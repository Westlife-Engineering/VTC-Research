"""Build a training-only J4 draft. No images, scores, or evaluation panels."""
import argparse
from collections import Counter, defaultdict
from functools import lru_cache
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path

from . import matched_train as mt
from .score_io import check, validate_question

NAME = "j4_attribute_384.jsonl"
VERSION = "lt-j4-v1"
FIELDS = mt.FIELDS
LOCKS = {"tune_plus_1536":mt.SOURCE,
         "tune":"05c72685647a7a05b99b97b0e51de083bfb8ef204669fca346fa280e1f5b447d",
         "j2_matched_384":"bd095af6457b287b9d9c438800ef870d078ba6ff3ef3ec21cecd454fb444b8f8",
         "a2_original_3072":"7c2b8f19c8626349275c6ccc2756e0d34f2f80576ec721fb2b87fdd9934f024a"}
A2 = "20261227T234132Z-gpu41-16b6b35b0376488aa740355a90d62dd8"
STREAM = "21ee57f72c62049b219d95c040b653bf321e6c9d14c66a308134ebf578813db4"


def key(*values):
    return sha256(json.dumps([VERSION,42,*values],separators=(",",":")).encode()).hexdigest()


def shuffled(seq,*salt):
    return sorted(seq,key=lambda item:key(*salt,item))


def read_sources(root):
    data = {}
    for name,lock in LOCKS.items():
        raw = (root/"manifests"/(name+".jsonl")).read_bytes()
        check(sha256(raw).hexdigest()==lock,"wrong training source "+name)
        limit = 1536 if name.startswith("a2_") else None
        rows = [json.loads(line) for line in raw.splitlines()[:limit]]
        check(all(r["role"]==r["support_role"]=="train" for r in rows),"nontrain role")
        data[name] = rows
    source = data.pop("tune_plus_1536")
    check(len(source)==1536 and data["tune"]==source[:384] and
          all(len({r[k] for r in source})==1536 for k in ("group_id","view_id","image_sha256","rgb_sha256")),
          "source or tune prefix changed")
    mt.grouped_pairs(data["j2_matched_384"])
    for r in source:
        check(r["version"]=="lt-real-v1" and r["group_id"]==r["object_id"],"source schema")
        for f in FIELDS:
            validate_question(r,f,r["questions"][f])
    raw = (root/"runs"/A2/"stream.json").read_bytes()
    check(sha256(raw).hexdigest()==STREAM,"A2 stream changed")
    warm = data.pop("a2_original_3072")
    for i,(r,it) in enumerate(zip(warm,json.loads(raw)[:192*8],strict=True)):
        check(it["i"]==i and it["epoch"]==0 and it["view_id"]==r["view_id"] and
              it["supports"]==r["support_view_ids"][:1] and
              it["qids"]==[r["questions"][f]["question_id"] for f in FIELDS],"A2 exposure")
    data["a2_original_192"] = warm
    return source,data


def attribute(a,b):
    if a["visibility"]!=b["visibility"] or a["visibility"]!="visible":
        return None
    dt,dl = a["code"]!=b["code"],a["loc"]!=b["loc"]
    return ("T" if dt else "L") if dt!=dl else None


def cell(r):
    return r["category"],r["camera"],r["support_view_ids"][0]


def options(source,indices,fresh):
    """Exact counts per camera. A normal and an invisible control must fit every edge."""
    pools = {v:shuffled([i for i in indices if source[i]["visibility"]==v],"rank")
             for v in ("visible","normal","invisible")}
    controls = (pools["normal"],pools["invisible"])
    cap = min(map(len,controls))
    reserve = min(len(set(pool)&fresh) for pool in controls)

    @lru_cache(None)
    def solve(ids):
        if len(ids)<2 or cap==0:
            return {(0,0,0):()}
        i,*tail = ids
        out = solve(ids[1:]).copy()
        for j in tail:
            kind = attribute(source[i],source[j])
            if not kind:
                continue
            for (t,l,h),pairs in solve(tuple(x for x in tail if x!=j)).items():
                if t+l+h>=cap:
                    continue
                out.setdefault((t+(kind=="T"),l+(kind=="L"),h),((kind,i,j),)+pairs)
                if i in fresh and j in fresh and h<reserve:
                    out.setdefault((t,l,h+1),(("R",i,j),)+pairs)
        return out

    best = {}
    for (t,l,h),pairs in solve(tuple(pools["visible"])).items():
        if (t,l) in best and best[t,l][0]>=h:
            continue
        # Protect enough fresh controls for the disjoint diagnostic.
        free = []
        for pool in controls:
            keep = {i for i in pool if i in fresh}
            omit = set(shuffled(keep,"reserve")[:h])
            free.append([i for i in pool if i not in omit])
        training = [(k,i,j) for k,i,j in pairs if k!="R"]
        best[t,l]=(h,tuple((k,i,j,n,u) for (k,i,j),n,u in zip(training,free[0][:t+l],free[1][:t+l],strict=True)))
    solve.cache_clear()
    return best


def combine(groups,limit,final=False):
    # Maximize lexicographic objectives at fixed counts, retain one deterministic witness.
    states = {(0,0):((0,)*5,())}
    for group in groups:
        nxt = {}
        for (a,b),(value,prior) in states.items():
            for (t,l),(score,witness) in group.items():
                n = a+t,b+l
                if max(n)>limit or (not final and sum(n)>5):
                    continue
                total = tuple(x+y for x,y in zip(value,score,strict=True))
                if n not in nxt or total>nxt[n][0]:
                    nxt[n]=(total,prior+witness)
        states=nxt
    return states


def select(source,fresh):
    cells = defaultdict(list)
    for i,r in enumerate(source):
        cells[cell(r)].append(i)
    candidates = Counter()
    capacities = {}
    products = defaultdict(list)
    for c,ids in sorted(cells.items()):
        candidates.update(k for i,j in combinations(ids,2) if (k:=attribute(source[i],source[j])))
        cfg = options(source,ids,fresh)
        capacities[c] = max(t+l for t,l in cfg)
        products[c[0]].append({(t,l):((0,0,h,int(t+l>0),-(t+l)**2),pairs)
                               for (t,l),(h,pairs) in cfg.items()})
    plans = []
    for group in products.values():
        feasible = combine(group,3)
        plans.append({(t,l):((-(t+l-4)**2,-(t-l)**2,*v[2:]),pairs)
                      for (t,l),(v,pairs) in feasible.items() if min(t,l)>=1})
    score,picked = combine(plans,48,True)[48,48]
    used = {i for _,*ids in picked for i in ids}
    check(len(used)==384,"matching reuses an endpoint")
    # Independently recompute a maximum residual witness and balance directions among maxima.
    remaining = {(0,0):()}
    for c,ids in sorted(cells.items()):
        opts = options(source,[i for i in ids if i in fresh-used],set())
        count = max(t+l for t,l in opts)
        remaining = {(a+t,b+l):prev+w for (a,b),prev in remaining.items()
                     for (t,l),(_,w) in opts.items() if t+l==count}
    reserve = remaining[min(remaining,key=lambda n:(abs(n[0]-n[1]),n))]
    check(len(reserve)==score[2],"reserve mismatch")
    return picked,reserve,dict(candidates=candidates,capacity=sum(capacities.values()),
        product_capacity={p:sum(v for c,v in capacities.items() if c[0]==p) for p in products},
        camera_cells=sum(v>0 for v in capacities.values()),optimization=score)


def assign(source,picked):
    # Independent fixed shuffles. Require distinct products within a batch.
    panels = {k:[p for p in picked if p[0]==k] for k in "TL"}
    t = shuffled(panels["T"],"steps","T")
    for trial in range(1024):
        l = shuffled(panels["L"],"steps","L",trial)
        if all(source[a[1]]["category"]!=source[b[1]]["category"] for a,b in zip(t,l,strict=True)):
            break
    else:
        raise ValueError("no product-separated schedule")
    flips = {tag:set(shuffled(range(48),"flip",tag)[:24]) for tag in ("slot","T","L","TNI","LNI")}
    orders = {f:mt.menus(f) for f in FIELDS}
    result = []
    for batch,groups in enumerate(zip(t,l,strict=True)):
        for k,i,j,n,u in groups[::-1] if batch in flips["slot"] else groups:
            vv = sorted((i,j),key=lambda a:source[a]["image_sha256"],reverse=batch in flips[k])
            ni = (u,n) if batch in flips[k+"NI"] else (n,u)
            gid = key("quartet",k,*(source[x]["view_id"] for x in (*vv,*ni)))
            for kind,pair in ((k,vv),("NI",ni)):
                pid = key("pair",gid,kind)
                for side,idx in enumerate(pair):
                    row = source[idx]
                    questions = {}
                    for f in FIELDS:
                        q = mt.remenu(row["questions"][f],f,orders[f][batch],pid)
                        q["question_id"] = key(pid,f,q["parent_question_id"],q["prompt"])
                        questions[f]=q
                    result.append(dict(row,version=VERSION,questions=questions,quartet_kind=k,
                        quartet_id=gid,pair_kind=kind,pair_id=pid,pair_batch=batch,pair_side=side))
    return result


def grouped_quartets(rows):
    """Return 96 adjacent (V, V, N/I, I/N) tuples in actual request order."""
    check(len(rows)==384,"J4 length")
    for k in ("group_id","view_id","image_sha256","rgb_sha256"):
        check(len({r[k] for r in rows})==384,"duplicate "+k)
    check({r["group_id"] for r in rows}.isdisjoint(r["support_group_ids"][0] for r in rows),"support overlap")
    orders = {f:mt.menus(f) for f in FIELDS}
    groups = []
    seen = set()
    for batch in range(48):
        left,right = (tuple(rows[i:i+4]) for i in (8*batch,8*batch+4))
        check(left[0]["category"]!=right[0]["category"] and
              {g[0]["quartet_kind"] for g in (left,right)}=={"T","L"},"batch context")
        for g in (left,right):
            k = g[0]["quartet_kind"]
            check(attribute(*g[:2])==k and mt.kind_of(*g[2:])=="NI","quartet labels")
            check(len({cell(r) for r in g})==1 and all(len({r[x][0] for r in g})==1
                  for x in ("support_group_ids","support_sha256s","supports")),"quartet camera or reference")
            gid = key("quartet",k,*(r["view_id"] for r in g))
            for j,r in enumerate(g):
                kind = k if j<2 else "NI"
                pid = key("pair",gid,kind)
                check(r["role"]==r["support_role"]=="train" and r["version"]==VERSION
                      and r["group_id"]==r["object_id"] and tuple(r["questions"])==FIELDS
                      and r["pair_kind"]==kind and r["quartet_kind"]==k and r["quartet_id"]==gid
                      and r["pair_id"]==pid and r["pair_batch"]==batch and r["pair_side"]==j%2,
                      "quartet metadata")
                for f in FIELDS:
                    q = r["questions"][f]
                    validate_question(r,f,q)
                    if f!="vis":
                        check(q["semantic_answer"]==r["code" if f=="type" else "loc"],"truth mismatch")
                    parent = sha256(f"42/v1/{r['view_id']}/{f}".encode()).hexdigest()
                    expected = mt.remenu(dict(q,question_id=parent),f,orders[f][batch],pid)
                    expected["question_id"] = key(pid,f,parent,expected["prompt"])
                    check(q==expected and q["question_id"] not in seen,"question or order")
                    seen.add(q["question_id"])
            groups.append(g)
    coverage = Counter((g[0]["category"],g[0]["quartet_kind"]) for g in groups)
    check(len(coverage)==48 and max(coverage.values())<=3,"product imbalance")
    return groups


def overlap(rows,other):
    return dict(**{k:len({r[k] for r in rows}&{r[k] for r in other})
                   for k in ("group_id","view_id","image_sha256","rgb_sha256")},
                **{k:len({r[k][0] for r in rows}&{r[k][0] for r in other})
                   for k in ("support_view_ids","support_group_ids")})


def profile(rows):
    v = [r for r in rows if r["visibility"]=="visible"]
    return dict(count=len(rows),products=Counter(r["category"] for r in rows),
                cameras=Counter(r["camera"] for r in rows),cells=len({cell(r) for r in rows}),
                visibility=Counter(r["visibility"] for r in rows),
                tiny=sum(0<r["mask_pixels"]*400<1024**2 for r in v),
                types=Counter(r["code"] for r in v),loc=Counter(r["loc"] for r in v))


def build(root):
    source,prior = read_sources(root)
    excluded = {r["group_id"] for p in prior.values() for r in p}
    fresh = {i for i,r in enumerate(source) if r["group_id"] not in excluded}
    selected,reserve,summary = select(source,fresh)
    rows = assign(source,selected)
    groups = grouped_quartets(rows)
    original = {r["group_id"]:r for r in source}
    for r in rows:
        base = original[r["group_id"]]
        check(all(r[k]==v for k,v in base.items() if k not in ("questions","version")) and
              all(r["questions"][f]["semantic_answer"]==base["questions"][f]["semantic_answer"]
                  for f in FIELDS),"changed truth")
    diag = [source[i] for _,*indices in reserve for i in indices]
    check(len({r["group_id"] for r in diag})==len(diag) and
          all(attribute(source[i],source[j])==k and mt.kind_of(source[n],source[u])=="NI" and
              len({cell(source[x]) for x in (i,j,n,u)})==1 for k,i,j,n,u in reserve),"diagnostic pairing")
    stats = {}
    for k in ("T","L"):
        qs = [g for g in groups if g[0]["quartet_kind"]==k]
        members = [r for g in qs for r in g]
        slots = {}
        for f in FIELDS:
            for s in mt.NAMES[f]:
                count = Counter(l for g in qs for l,v in g[0]["questions"][f]["option_ids"].items() if v==s)
                freq = [count[l] for l in qs[0][0]["questions"][f]["letters"]]
                check(max(freq)-min(freq)<=1,"menu imbalance")
                slots[f+"/"+s]=freq
        stats[k]=dict(**profile(members),slots=slots,first=sum(g[0]["quartet_kind"]==k for g in groups[::2]),
            flipped=sum(g[0]["image_sha256"]>g[1]["image_sha256"] for g in qs),
            negative_flipped=sum(g[2]["visibility"]=="invisible" for g in qs),
            answers={f:Counter(r["questions"][f]["answer"] for r in members) for f in FIELDS})
    check(len({tuple(g[0]["questions"][f]["prompt"] for f in FIELDS) for g in groups})==48 and
          all(v[k]==24 for v in stats.values() for k in ("first","flipped","negative_flipped")),
          "menu reuse or side imbalance")
    prior_overlap = {k:overlap(rows,p) for k,p in prior.items()}
    diag_overlap = {k:overlap(diag,p) for k,p in dict(prior,j4=rows).items()}
    check(all(not v[k] for v in diag_overlap.values() for k in ("group_id","view_id","image_sha256","rgb_sha256")),
          "diagnostic query exposure")
    raw = mt.serialize(rows)
    diag_raw = mt.serialize([dict(kind=k,source_indices=idx) for k,*idx in reserve])
    summary.update(locks=LOCKS,a2_stream=STREAM,version=VERSION,manifest=sha256(raw).hexdigest(),
        diagnostic_indices=sha256(diag_raw).hexdigest(),training=profile(rows),by_kind=stats,
        answers={f:Counter(r["questions"][f]["answer"] for r in rows) for f in FIELDS},
        overlap=prior_overlap,unexposed_pool=len(fresh),diagnostic=profile(diag),
        diagnostic_overlap=diag_overlap,diagnostic_kinds=Counter(x[0] for x in reserve),
        source_code={n:sha256(Path(p).read_bytes()).hexdigest() for n,p in
                     (("attribute_pairs",__file__),("matched_train",mt.__file__))})
    return {NAME:raw,"diagnostic_indices.jsonl":diag_raw,"summary.json":
            (json.dumps(summary,sort_keys=True,indent=2)+"\n").encode()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",required=True,type=Path)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--out",type=Path)
    action.add_argument("--verify",type=Path)
    a = parser.parse_args()
    target = a.out or a.verify
    check(target.parent.resolve()==a.root.resolve()/"scores" and target.name.startswith("attribute-pairs-"),
          "external draft directory required")
    results = build(a.root)
    if a.out:
        target.mkdir()
    for name,raw in results.items():
        if a.out:
            with (target/name).open("xb") as fp:
                fp.write(raw)
        else:
            check((target/name).read_bytes()==raw,"replay mismatch "+name)
        print(name,sha256(raw).hexdigest())


if __name__=="__main__":
    main()

