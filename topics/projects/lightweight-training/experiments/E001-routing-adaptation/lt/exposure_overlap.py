"""A2 independent exposure review. No inference, no weight loading, no new panels."""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import gzip
from itertools import combinations
import json
import os
from pathlib import Path
from random import Random

from .score_io import check, validate_question, STEMS_V1
from .text_audit import Model, parse
from .exposure_review import receipt

LOCKS = {
    "warm": "4556302aed5a38f9cdbd1a5b3267716c6e4ef7b5e4e697242a3dbd722f3c6632",
    "route": "0d34b6ea2ae1b87f2a7548a88be6148354255776f19f73f456517dc433c0e43a",
    "tune": "05c72685647a7a05b99b97b0e51de083bfb8ef204669fca346fa280e1f5b447d",
    "a2_original_3072": "7c2b8f19c8626349275c6ccc2756e0d34f2f80576ec721fb2b87fdd9934f024a",
    "a2_random_3072": "5daf69c4983dc66df43c96bd9921282cffb026362a62e15cb981fec2d57f6387",
    "a2_stratified_3072": "a1409ac7f8ff274676df7fdf3fd8017bf319c65a9e6288c78e57c17d1a54dee1",
    "tune_plus_1536": "237ee73f324d345222e72e541992e0499e4cc98e6ad5c7c4d21d40b04875c281",
    "j2_matched_384": "bd095af6457b287b9d9c438800ef870d078ba6ff3ef3ec21cecd454fb444b8f8",
    "dev1": "688bb78b027d5c9e7b74ff832893d28f587949f1520cf456bf5bf69e3cac8fdc",
    "dev2": "b4ca7277a0595e98c3504deba7f00918db7f052e039119e5734786614c652eb6",
    "a2_stratified_768": "3d6a509baf9c2fcccd4c62599c6a3956fdb534e1ba999540456ad3e7cf5c74e0",
}
O, R, S = [f"a2_{k}_3072" for k in ("original","random","stratified")]
W, T, J = "warm", "tune_plus_1536", "j2_matched_384"
P = "a2_stratified_768"
DEV = ("dev1", "dev2")
FIELDS = ("vis","type","loc")
ROUTES = ("global","div","pool")
RUNS = {
    "original": (O,"20261227T234132Z-gpu41-16b6b35b0376488aa740355a90d62dd8"),
    "random": (R,"20261227T234133Z-gpu41-b1cb69a8b77040ce8e5f0ea092dbbd0d"),
    "repeat": (W,"20261228T001634Z-gpu41-1bd630f28fc744038e3d19ac9f4f5191"),
    "stratified": (S,"20261228T001635Z-gpu41-8d7f9646509c46539e464cab97d515a8"),
    "stratrepeat": (P,"20261228T001635Z-gpu41-c5d70f5d930e4ea2bb072752ec682e2c"),
}


def digest(raw):
    return sha256(raw).hexdigest()


def pc(r):
    return r["category"],r["camera"]


def sig(r):
    return tuple(r[k] for k in ("group_id","view_id","image_sha256","rgb_sha256"))


def inspect(data):
    banks, cameras, origins, assets, siblings, indices = {}, {}, {}, {}, {}, {}
    for name,rows in data.items():
        training = name not in DEV
        for r in rows:
            check(r["role"] == ("train" if training else "design") and
                  r["support_role"] == ("train" if training else "bank"),"bad split")
            group,view,file,rgb = sig(r)
            check(r["object_id"]==group and view.startswith(group+"/") and
                  r["image"].endswith("#"+file), "query metadata")
            check(origins.setdefault(group,sig(r))==sig(r),"another view of the same object")
            for token in (view,file,rgb):
                check(assets.setdefault(token,group)==group,"query identity conflict")
            if r["positive_sibling"]:
                sibling=r["positive_sibling"]
                check(sibling.startswith(group+"/") and sibling!=view and r["visibility"]=="invisible",
                      "bad sibling")
                siblings[sibling]=group
            role = r["support_role"]
            check(banks.setdefault((role,r["category"]),r["support_group_ids"])==r["support_group_ids"],
                  "support object drift")
            refs = tuple(zip(*(r[k] for k in ("support_group_ids","support_view_ids","support_sha256s","supports")),
                             strict=True))
            check(len(refs)==2 and cameras.setdefault((role,pc(r)),refs)==refs, "support drift")
            for g,v,h,u in refs:
                check(v.startswith(g+"/") and g.startswith(r["category"]+"/OK/")
                      and "_"+r["camera"]+"_" in v and u.endswith("#"+h), "bank linkage")
            for f,q in r["questions"].items():
                validate_question(r,f,q)
                check(q["prompt"].splitlines()[0] == STEMS_V1[r["role"]][f],"template mismatch")
        idx={k:{r[k] for r in rows} for k in ("group_id","view_id","image_sha256","rgb_sha256")}
        check(all(len(v)==len(rows) for v in idx.values()),"duplicate query")
        idx.update(context={pc(r) for r in rows}, ref0={r["support_view_ids"][0] for r in rows},
                   ref_group0={r["support_group_ids"][0] for r in rows},
                   ref_both={v for r in rows for v in r["support_view_ids"]},
                   qid={q["question_id"] for r in rows for q in r["questions"].values()},
                   prompt={q["prompt"] for r in rows for q in r["questions"].values()})
        indices[name]=idx
    all_ref={}
    for (role,_), refs in cameras.items():
        for g,v,h,_ in refs:
            check(g not in origins and v not in assets and h not in assets,"query in reference")
            for x in (g,v,h):
                check(all_ref.setdefault(x,role)==role,"shared support between roles")
    check(not set(siblings).intersection(assets),"sibling selected as query")
    overlap = {a+"~"+b:{k:len(x[k]&y[k]) for k in x}
               for (a,x),(b,y) in combinations(indices.items(),2)}
    return dict(queries=len(origins),siblings=len(siblings),overlap=overlap,
                unique={n:{k:len(v) for k,v in t.items()} for n,t in indices.items()})


def permutations(data):
    check(data[O][:768]==data[W] and data[S][:768]==data[P] and data[T][:384]==data["tune"],
          "prefix changed")
    for tag in (R,S):
        for j in range(0,3072,4):
            expected = {r["group_id"]:r for r in data[O][j:j+4]}
            check(expected=={r["group_id"]:r for r in data[tag][j:j+4]},"block mutation")
    parent={r["group_id"]:r for r in data[T]}
    for r in data[J]:
        p=parent[r["group_id"]]
        check(all(r[k]==v for k,v in p.items() if k not in ("questions","version")), "J2 drift")
        for f,q in r["questions"].items():
            check(q["parent_question_id"]==p["questions"][f]["question_id"] and
                  q["semantic_answer"]==p["questions"][f]["semantic_answer"],"J2 label")


def logs(root,data):
    reports={}
    for label,(panel,run) in RUNS.items():
        out = root/"runs"/run
        c,e = receipt(out,"train")
        check(c["label"]=="A2-"+label and tuple(c["fields"])==FIELDS and tuple(c["routes"])==ROUTES
              and c["seed"]==42 and c["lr"]==1e-4 and c["objects_per_step"]==8 and c["slots"]==[0]
              and c["ref_k"]==[16] and c["k"]==64 and not c.get("init") and not c.get("resume")
              and c["manifests"]=={str(root/"manifests"/(panel+".jsonl")):LOCKS[panel]},"protocol")
        for name in ("inputs.jsonl.gz","stdout.log"):
            check(digest((out/name).read_bytes())==e[name]["sha256"], "training evidence")
        models={x["saved"]:x["model"] for x in
                (json.loads(v) for v in (out/"stdout.log").read_text().splitlines() if v.startswith('{"saved":'))}
        raw=data[panel]
        check(len(raw)*c.get("epochs",1)==3072,"epoch count")
        steps=[]
        with gzip.open(out/"inputs.jsonl.gz","rb") as f:
            for j,(r,line) in enumerate(zip(raw*c.get("epochs",1),f,strict=True)):
                x=json.loads(line)
                check(x["epoch"]==j//len(raw) and x["i"]==j%len(raw) and x["step"]==j//8 and
                      x["route"]==ROUTES[j%3] and x["view_id"]==r["view_id"] and
                      x["qids"]==[r["questions"][f]["question_id"] for f in FIELDS] and
                      x["supports"]==r["support_view_ids"][:1] and x["lengths"]==[136,177,157] and
                      [len(s["idx"]) for s in x["slots"]]==[16,64],"stream mismatch")
                steps.append((digest(line),digest(json.dumps(x["slots"],sort_keys=True).encode())))
        layout=[digest("".join(x[1] for x in steps[i:i+768]).encode()) for i in range(0,3072,768)]
        if len(raw)==768:
            check(len(set(layout))==1, "repeated layout changed")
        reports[label]=dict(run=run,source=c["source_hash"],model=models,layouts=layout,
                            first=digest("".join(x[0] for x in steps[:768]).encode()))
    for a,b in (("original","repeat"),("stratified","stratrepeat")):
        check(reports[a]["first"]==reports[b]["first"] and
              reports[a]["model"]["step-00096.pt"]==reports[b]["model"]["step-00096.pt"],"branch mismatch")
    return reports


def visible(r):
    return r["visibility"]=="visible"


def example(r,field):
    q=r["questions"][field]
    return parse(q["prompt"],field)[1], q["options"][q["answer"]]


def modal(table,target):
    """Fractional credit among tied maxima. Empty cell contributes no votes."""
    top=max(table.values(),default=0)
    return (1/sum(v==top for v in table.values())) if top and table[target]==top else 0.


def pc_hits(rows,test):
    out={}
    for field in ("state","code","loc","joint"):
        def truth(r):
            if field=="state":
                return r["visibility"]
            return (r["code"],r["loc"]) if field=="joint" else r[field]
        def eligible(r):
            return field=="state" or visible(r)
        counts=defaultdict(Counter)
        for r in rows:
            if eligible(r):
                counts[pc(r)][truth(r)]+=1
        target=[(counts[pc(r)],truth(r)) for r in test if eligible(r)]
        out[field]=dict(n=len(target),available=sum(bool(t) for t,_ in target),
                        seen=sum(t[y]>0 for t,y in target),modal=sum(modal(t,y) for t,y in target))
    return out


def probes(rows,tests):
    output={}
    for f in rows[0]["questions"]:
        for forced in ([False] if f=="vis" else [False,True]):
            def obs(group):
                return [example(r,f) for r in group if not forced or visible(r)]
            items=obs(rows)
            exact=defaultdict(Counter)
            for menu,y in items:
                exact[menu][y]+=1
            model=Model(f,items,forced) if tests else None
            record=dict(n=len(items),menus=len(exact),sets=len({frozenset(m) for m in exact}),
                        answers=Counter(m.index(y) for m,y in items),truth=Counter(y for _,y in items))
            for name,test in tests.items():
                targets=obs(test)
                result=Counter()
                for m,y in targets:
                    for policy,value in model.predict(m).items():
                        result[policy]+=int(value==y)
                result["n"]=len(targets)
                result["seen_menu"]=sum(m in exact for m,y in targets)
                result["seen_menu_correct"]=sum(modal(exact[m],y) for m,y in targets if m in exact)
                record[name]=result
            output[f+("_positive" if forced else "")]=record
    return output


def dist(x,y):
    a,b=Counter(x),Counter(y)
    return .5*sum(abs(a[k]/a.total()-b[k]/b.total()) for k in sorted(a.keys()|b.keys()))


def contrast(new,old,tests):
    check(len(new)==len(old),"unequal exposure")
    def describe(rows):
        return dict(n=len(rows),objects=len({r["group_id"] for r in rows}),
                    visibility=Counter(r["visibility"] for r in rows),
                    cameras=Counter(r["camera"] for r in rows),
                    support_freq=Counter(Counter(r["support_view_ids"][0] for r in rows).values()),
                    tiny=sum(0<r["mask_pixels"]*400<1024**2 for r in rows),
                    type=Counter(r["code"] for r in rows if visible(r)),
                    loc=Counter(r["loc"] for r in rows if visible(r)),
                    letters={f:Counter(r["questions"][f]["answer"] for r in rows) for f in FIELDS},
                    **{d:pc_hits(rows,t) for d,t in tests.items()})
    def changes(rows):
        pos=[r for r in rows if visible(r)]
        return dict(state=[r["visibility"] for r in rows],product=[r["category"] for r in rows],
                    camera=[r["camera"] for r in rows],pc=[pc(r) for r in rows],
                    pc_state=[(*pc(r),r["visibility"]) for r in rows],
                    pc_joint=[(*pc(r),r["code"],r["loc"]) for r in pos],
                    code=[r["code"] for r in pos],loc=[r["loc"] for r in pos],
                    **{"letter_"+f:[r["questions"][f]["answer"] for r in rows] for f in FIELDS})
    x,y=changes(new),changes(old)
    return dict(fresh=describe(new),repeat=describe(old),tv={k:dist(x[k],y[k]) for k in x})


def common(old,new,test):
    """Restrict to test views with visible support in both training samples."""
    result={}
    for field in ("code","loc","joint"):
        def target(r):
            return (r["code"],r["loc"]) if field=="joint" else r[field]
        def hist(rows):
            c=defaultdict(Counter)
            for r in rows:
                if visible(r):
                    c[pc(r)][target(r)]+=1
            return c
        a,b=hist(old),hist(new)
        common=[(a[pc(r)],b[pc(r)],target(r)) for r in test if visible(r) and pc(r) in a and pc(r) in b]
        gains=[modal(y,t)-modal(x,t) for x,y,t in common]
        strict=[(x,y,t) for x,y,t in common if all(list(c.values()).count(max(c.values()))==1 for c in (x,y))]
        result[field]=dict(n=len(common),gain=sum(d for d in gains if d>0),loss=-sum(d for d in gains if d<0),
                           totals=[sum(modal(row[i],row[2]) for row in common) for i in (0,1)],
                           unique_n=len(strict),unique=[sum(modal(row[i],row[2]) for row in strict) for i in (0,1)])
    return result


def rearrange(menu,truth,rng):
    """Hold the correct letter fixed. Randomize only the remaining options."""
    others=[v for v in menu if v!=truth]
    rng.shuffle(others)
    others.insert(menu.index(truth),truth)
    return tuple(others)


def exact_rank(models,items):
    rows=[]
    for m,y in items:
        a,b=[model.by_menu.get(m) for model in models]
        if a and b:
            rows.append((a,b,y))
    unique=[r for r in rows if all(list(c.values()).count(max(c.values()))==1 for c in r[:2])]
    def total(group):
        return [sum(modal(r[i],r[2]) for r in group) for i in (0,1)]
    full=[sum(modal(m.by_menu.get(menu,m.sem),y) for menu,y in items) for m in models]
    return dict(n=len(rows),totals=total(rows),unique_n=len(unique),unique=total(unique),fallback_all=full)


def menu_null(old,new,test,field,draws=199):
    def samples(rows):
        return [example(r,field) for r in rows if visible(r)]
    models=[Model(field,samples(rows),True) for rows in (old,new)]
    items=samples(test)
    rng=Random(42)
    cache={}
    def vote(menu,y):
        if menu not in cache:
            cache[menu]=[m.predict(menu) for m in models]
        return cache[menu]
    metric="nb" if field=="type" else "exact"
    def scores(menus):
        return [sum(vote(m,y)[i][metric]==y for m,y in menus) for i in range(2)]
    obs=scores(items)
    runs=[]
    ranked=exact_rank(models,items)
    diffs=[]
    for _ in range(draws):
        perturbed=[(rearrange(m,y,rng),y) for m,y in items]
        runs.append(scores(perturbed))
        if field=="loc":
            left,right=exact_rank(models,perturbed)["fallback_all"]
            diffs.append(right-left)
    if diffs:
        target=ranked["fallback_all"][1]-ranked["fallback_all"][0]
        ranked.update(fallback_ge=sum(x>=target-1e-9 for x in diffs),fallback_mean=sum(diffs)/draws)

    delta=sorted(t-s for s,t in runs)
    return dict(exact_common=ranked,rule=metric,observed=obs,draws=draws,mean=[sum(x)/draws for x in zip(*runs)],
                interval=[delta[int(draws*q)] for q in (.025,.975)],
                ge=sum(x>=obs[1]-obs[0] for x in delta))


def audit(root):
    data={}
    for stem,h in LOCKS.items():
        blob=(root/"manifests"/(stem+".jsonl")).read_bytes()
        check(digest(blob)==h,"lock mismatch "+stem)
        data[stem]=list(map(json.loads,blob.splitlines()))
    identities=inspect(data)
    permutations(data)
    check(identities["queries"]==5760,"unexpected inter-panel overlap")
    trace=logs(root,data)
    tests={d:data[d] for d in DEV}
    menus={k:probes(data[k],{} if k in DEV else tests) for k in (W,O,"route","tune",T,J,*DEV)}
    for n in (1536,3072):
        menus["repeat"+str(n)]=probes(data[W]*(n//768),tests)
    menus["fresh1536"]=probes(data[O][:1536],tests)
    paired={}
    for n in (1536,3072):
        new,old=data[O][:n],data[W]*(n//768)
        paired[n]={d:dict(common=common(old,new,test),
                          **{f:menu_null(old,new,test,f) for f in ("type","loc")}) for d,test in tests.items()}
    tables={}
    for a,b in ((O,W),(R,R),(S,P)):
        for n in (1536,3072):
            new,old=data[a][:n],data[b][:768]*(n//768)
            report={"all":contrast(new,old,tests)}
            for i,route in enumerate(ROUTES):
                report[route]=contrast(new[i::3],old[i::3],tests)
            tables[a+"@"+str(n)]=report
    return dict(sources=LOCKS,script=digest(Path(__file__).read_bytes()),identities=identities,
                traces=trace,menus=menus,contrasts=tables,paired=paired)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    check(os.environ.get("CUDA_VISIBLE_DEVICES")=="" and __debug__, "CPU only, no -O")
    report=audit(Path(os.environ["LT_ROOT"]))
    with args.out.open("x") as f:
        print(json.dumps(report,sort_keys=True,indent=2),file=f)
    print(args.out,digest(args.out.read_bytes()))
