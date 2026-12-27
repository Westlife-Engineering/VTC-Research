"""Regenerate dated, immutable E003 review tables from checked compact exports only.

No sample-level outputs, experiment access, or proxy conversion into milliseconds.
Use after a formal timing run has returned its lease, under a shared timing lock.
"""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
import sys

E = Path(__file__).resolve().parent
BASE = E / "results"
CONFIG = E / "configs"
P, M = "P61-160510", "merger-only"
DB = ("VisA", "MVTec")
METRICS = ("tiny_recall", "recall", "fpr")
DEN = (506, 842, 674, 60, 629, 236)
ORIENT = (1, 1, -1, 1, 1, -1)
SLACK = (2, 2, 1, 2, 2, 1)
QKEYS = tuple(f"{d}_{k}_hits" for d in DB for k in METRICS)
MERGE = 576 * 3584 * 2
MID = 2304 * 1280 * 2


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def csvread(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def source(evidence, tag, key):
    root = BASE / tag
    src = root / "source.json"
    meta = json.loads(src.read_text())
    path = root / (key + ".csv")
    assert digest(path) == meta["tables"][path.name], path
    sid = meta.get("run", meta.get("source"))
    assert isinstance(sid, str) and (BASE / "runs" / (sid + ".json")).is_file(), tag
    reg = json.loads((BASE / "runs" / (sid + ".json")).read_text())
    assert reg["status"] == "passed" and reg["phase"] == tag, tag
    evidence[str(path.relative_to(E))] = dict(run=sid, sha256=digest(path), provenance=digest(src))
    return csvread(path)


def hit(row):
    assert row["dataset"] in DB
    d = DB.index(row["dataset"]) * 3
    nums = tuple(int(row[m + "_hits"]) for m in METRICS)
    for i, m in enumerate(METRICS):
        assert int(row[m+"_n"]) == DEN[d+i]
        assert 0 <= nums[i] <= DEN[d+i]
        assert abs(100*nums[i]/DEN[d+i] - float(row[m+"_point"])) < 1e-5
    assert nums[0] <= nums[1] <= nums[0] + DEN[d+1] - DEN[d]
    return nums


def gather(evidence, tags):
    q, paths = {}, {}
    for tag in tags:
        rows = source(evidence, tag, "quality")
        partial = {}
        for row in rows:
            a, d = row["arm"], row["dataset"]
            if d == "equal":
                continue
            assert d in DB and d not in partial.setdefault(a, {})
            partial[a][d] = hit(row)
        for a, counts in partial.items():
            point = counts["VisA"] + counts["MVTec"]
            assert q.setdefault(a, point) == point, (tag, a)
            paths.setdefault(a, []).append(tag)
    return q, paths


def guard(left, right):
    return all(100 * s * (x - y) >= -lim * n for x,y,n,s,lim in
               zip(left, right, DEN, ORIENT, SLACK, strict=True))


def vector(quality, *cost):
    return tuple(v*s for v,s in zip(quality, ORIENT, strict=True)) + tuple(-v for v in cost)


def witnesses(vectors):
    # Strict dominance needs one strict improvement. Equal endpoints are kept.
    return {a: sorted(b for b, other in vectors.items() if point != other and
                      all(x <= y for x,y in zip(point, other, strict=True)))
            for a, point in vectors.items()}


def qrows(q, paths):
    better = witnesses({a: vector(v) for a, v in q.items()})
    for a, values in sorted(q.items()):
        yield dict(arm=a, **dict(zip(QKEYS, values, strict=True)),
                   p61_guard=int(guard(values,q[P])), merger_guard=int(guard(values,q[M])),
                   quality_front=int(not better[a]), dominators=len(better[a]),
                   example=(better[a] or [""])[0], exports="|".join(paths[a]))


def timing(evidence, tag):
    scope = "scale" if tag == "TA00" else "A"
    payload = {r["arm"]: r for r in source(evidence,tag,"payload")}
    pairs = [r for r in source(evidence,tag,"passes") if r["pass_id"] == "both"]
    assert len(pairs) == len(payload) == len({r["arm"] for r in pairs})
    out = {}
    for r in pairs:
        a = r["arm"]
        p = payload[a]
        assert int(r["observed"]) == int(p["observed"]) == (104 if scope == "scale" else 400)
        assert float(r["p50_ms"]) == float(p["p50"])
        out[a] = dict(scope=scope, timing_run=tag, p50_ms=r["p50_ms"], p95_ms=r["p95_ms"],
                      peak_gpu=p["peak"], resident_all_products=p["resident"],
                      transfer_min=p["transfer_min"],transfer_mean=p["transfer_mean"],
                      transfer_max=p["transfer_max"])
    if scope == "A":
        # Use the official compact CPU export at its recorded display precision.
        # Check near ties against raw paired summaries before interpreting them.
        sq, _ = gather(evidence, ["S"+tag])
        assert set(sq) == set(out)
        rows = {r["arm"]:r for r in source(evidence, "S"+tag, "time") if r["dataset"]=="mixed"}
        assert set(rows) == set(out)
        for a,r in rows.items():
            for metric in ("p50","p95"):
                key = metric+"_ms"
                assert abs(float(r[metric+"_point"])-float(out[a][key])) <= 2e-4
                out[a][key] = r[metric+"_point"]
        return out,sq
    return out,{}


def estimate(entry):
    """Exact shape counts at a 32-image product. Not resident or measured runtime."""
    m = int(entry["merger_n32"])
    spec = entry["middle_8_16_24"]
    assert len(spec) == 3 and all(c in "-ftw" for c in spec)
    assert m in (0,8,32)
    edge,k = int(entry["edge"]),int(entry["k"])
    assert edge%28==0 and k <= (edge//28)**2
    assert (edge,k)=={"Full":(672,576),"resize616":(616,484),"resize532":(532,361)}.get(
        entry["arm"],(672,192)),entry["arm"]
    total = m * MERGE
    mpairs = 576 * 576 * m
    middles = inner = 0
    for i,c in enumerate(spec):
        if c == "-":
            continue
        queries = 8 if i == 1 and entry["modifier"] == "pin16" else 2304
        rows = 32 * (576 if c == "t" else 2304)
        dim = 320 if c == "w" else 1280
        total += rows * dim * 2
        middles += queries * rows
        inner += queries * rows * dim
    if entry["modifier"] == "extra_int8_low_only":
        # Keep the full BF16 search/gating source, plus an extra codebook on L.
        total += 32 * 576 * 3584
        mpairs += 576 * 576 * 32
    basis = "shape_at_n32"
    if entry["arm"]=="u09_early" or entry["arm"].startswith(("u20_","u31_")):
        basis="full_search_reference_only"
    elif entry["modifier"]=="extra_int8_low_only":
        basis="two_stores_if_low"
    return dict(vision_rows=(int(entry["edge"])//14)**2, retrieval_basis=basis,
                bank_features_B32=total, merger_pairs32=mpairs, middle_pairs32=middles,
                retrieval_MAC32=mpairs*3584 + inner)


def catalogue(catalog, q, time, paired):
    d = {r["arm"]: r for r in catalog}
    assert len(catalog) == len(d) and set(time).issubset(d)
    assert {a for a in q if guard(q[a],q[P])} <= {r["quality_id"] for r in catalog}
    for a, values in paired.items():
        assert values == q[d[a]["quality_id"]], (a, values)
    # Independent quality aliases keep their physical costs. No scale-only or missing
    # candidates can dominate measured A results; diagnostic controls do not enter.
    comparable = {a: q[r["quality_id"]] for a,r in d.items() if a in time and
                  time[a]["scope"]=="A" and r["path"] not in ("diagnostic","scale","replay")}
    quality_time, multi = {}, {}
    for a,v in comparable.items():
        t = time[a]
        costs = tuple(float(t[k]) for k in ("p50_ms","p95_ms"))
        quality_time[a] = vector(v,*costs)
        multi[a] = vector(v,*costs,*(float(t[k]) for k in ("resident_all_products","peak_gpu","transfer_mean")),
                          *(int(d[a][k]) for k in ("h_real","branches","actions")))
    front = witnesses(quality_time)
    extensive = witnesses(multi)
    for a,r in d.items():
        v = q.get(r["quality_id"])
        assert v is not None or r["path"] == "scale"
        row = dict(**r, **estimate(r))
        if v is not None:
            row.update(dict(zip(QKEYS, v, strict=True)),p61_guard=int(guard(v,q[P])),
                       merger_guard=int(guard(v,q[M])))
        if a in time:
            row.update(time[a])
        if a in comparable:
            row.update(a_front=int(not front[a]), a_dominated_by="|".join(front[a]),
                       resource_front=int(not extensive[a]), resource_dominated_by="|".join(extensive[a]))
        yield row


def write(root, name, rows):
    fields = list(dict.fromkeys(k for r in rows for k in r))
    path = root / (name+".csv")
    with path.open("x", newline="") as out:
        wr=csv.DictWriter(out,fieldnames=fields,lineterminator="\n")
        wr.writeheader()
        wr.writerows(rows)
    return digest(path)


def build(timing_tag, name):
    code = CONFIG/"ledger_b01.csv"
    listing = CONFIG/"ledger_b01.txt"
    tags = listing.read_text().split()
    assert len(tags)==len(set(tags))==53
    evidence = {}
    q, paths = gather(evidence,tags)
    stages = list(qrows(q,paths))
    time,paired = timing(evidence,timing_tag)
    detailed = list(catalogue(csvread(code), q,time,paired))
    summary = dict(exports=len(tags), exposures=sum(map(len,paths.values())), named=len(q),
                   unique_quality_vectors=len(set(q.values())), pass_against_P=sum(r["p61_guard"] for r in stages),
                   front=sum(r["quality_front"] for r in stages),
                   both=sum(r["quality_front"]*r["p61_guard"] for r in stages),
                   paired_A=len(paired), measured_front=sum(r.get("a_front",0) for r in detailed),
                   all_dimensions=sum(r.get("resource_front",0) for r in detailed))
    assert [summary[k] for k in ("exposures","named","pass_against_P","front","both")] == [856,406,53,27,12]
    print(name,summary,flush=True)
    assert name.isalnum()
    dest = BASE / name
    dest.mkdir(exist_ok=False)
    payload = {"inventory.csv":write(dest,"inventory",stages),
               "candidates.csv":write(dest,"candidates",detailed)}
    report = dict(counts=summary,sources=evidence,tables=payload,
                  config={p.name:digest(p) for p in (listing,code,Path(__file__))},
                  command=f'"$PY" -B frontier.py {timing_tag} {name}')
    (dest/"source.json").write_text(json.dumps(report,ensure_ascii=False,indent=2,sort_keys=True)+"\n")


if __name__ == "__main__":
    from control import lock
    with lock("timing",shared=True):
        build(*sys.argv[1:])
