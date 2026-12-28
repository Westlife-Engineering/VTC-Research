"""DScale10c. Post-hoc score decomposition on the six accepted A6 rechecks only."""
import argparse
import csv
import gzip
import hashlib
import io
import json
import os
from pathlib import Path
import socket
import sys

import numpy as np

from . import fit_choice as fc, fit_read as fr, product_direction as pd, scale_ranking as sr
from . import tilt_score as ts
from .locks import REAL, REVISION, ROOT, digest, disk
from .records import EXP, REGISTER, new, read, stamp
from .score_io import check, unique_keys

PARENT = ROOT/"scores/dscale10-recheck"
SHA = "c72d1f94a074d935b1efccf470f85fcf9f7f5dbcdaaa3b3f5e46e362b86186b6"
NETS = ("m512", "t320")
ARMS = ("soften", "sharpen", "new")
PAIRS = (ARMS[:2], ("soften", "new"), ("sharpen", "new"))
PANEL = "a6_recheck"
STEP = 672


def csv_rows(name):
    with (PARENT/(name+".csv")).open() as f:
        return list(csv.DictReader(f))


def replay(items, sha):
    stream = io.StringIO()
    writer = csv.DictWriter(stream, fieldnames=list(items[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(items)
    check(hashlib.sha256(stream.getvalue().encode()).hexdigest() == sha, "parent CSV drift")


def endpoint(source, rows, report):
    d = ROOT/"runs"/source["run"]
    check(d.resolve() == d == Path(source["artifact"]) and d.parent == ROOT/"runs"
          and digest(REGISTER/(d.name+".json")) == source["register"]
          and digest(d/"config.json") == source["config"]
          and digest(d/"evidence.json") == source["evidence"], "endpoint registration")
    c, files = fr.receipt(d, "eval")
    result = read(d/"result.json")
    check(c["fit_step"] == result["checkpoint"] == STEP and c["fit_stage"] == source["stage"] == "recheck"
          and c["label"] == source["label"] and c["arch"] == source["arch"]
          and c["init_sha256"] == source["checkpoint_sha256"] and result["weights"] == source["weights"]
          and c["init"] == str(ROOT/"runs"/source["parent"]/"step-00672.pt")
          and c["env_hash"] == report["env"] and c["panels"] == [PANEL]
          and c["manifests"] == {str(ROOT/"manifests"/(PANEL+".jsonl")): report["panel"]}
          and files["pred.jsonl"]["sha256"] == source["predictions_sha256"]
          and files["layouts.jsonl.gz"]["sha256"] == source["layouts_sha256"], "endpoint drift")
    # Only re-read the six archived layouts, answers and their common manifest.
    # Tokenizer, loaded weight and training checks are inherited from the pinned receipt.
    trace, items = [], []
    with gzip.open(d/"layouts.jsonl.gz", "rt") as layouts, (d/"pred.jsonl").open() as answers:
        for i, row in enumerate(rows):
            layout = json.loads(next(layouts), object_pairs_hook=unique_keys)
            triple = [json.loads(next(answers), object_pairs_hook=unique_keys) for _ in range(3)]
            route = fr.ROUTES[i % 3]
            check((layout["route"],layout["index"],layout["id"],layout["panel"],layout["view_id"]) ==
                  (route,i,i,PANEL,row["view_id"]), "layout drift")
            for field, p in zip(fr.SINGLES, triple, strict=True):
                q = row["questions"][field]
                check(p["run_id"] == d.name and p["adapter"] == c["adapter"] and p["field"] == field
                      and p["index"] == p["layout_id"] == i and p["route"] == route and p["panel"] == PANEL
                      and p["question_id"] == q["question_id"] and p["support_view_ids"] == row["support_view_ids"]
                      and all(p[k] == row[k] for k in ("group_id", "object_id", "view_id"))
                      and (p["kq"],p["kr"],p["kextra"]) == (64,[16],0)
                      and p["prompt_sha256"] == hashlib.sha256(q["prompt"].encode()).hexdigest(), "misaligned input")
            items.append(fr.observation(row, triple))
            key = fr.sha([row["view_id"],route,row["support_view_ids"],[p["question_id"] for p in triple],
                          [p["length"] for p in triple],layout["slots"]])
            trace.append((key,layout["positions"]))
        check(not answers.readline() and not layouts.readline(), "extra record")
    check(fr.sha(trace) == report["input_trace"], "input trace drift")
    print(c["label"], d.name, "verified", flush=True)
    return {k:np.asarray([r[k] for r in items],float) for k in items[0]}


def collect():
    path = PARENT/"summary.json"
    check(path.resolve() == path and digest(path) == SHA, "parent receipt")
    report = read(path)
    check((report["version"],report["step"],report["model"],report["dataset"]) ==
          ("tilt-recheck-v1", STEP, REVISION, REAL) and (fc.SEED,fc.DRAWS) ==
          (report["seed"],report["draws"]) == (20261228,2000) and digest(EXP/"configs/tilt-recheck.json")
          == report["config"], "recheck protocol")
    for module in ("tilt_score","fit_read","fit_choice","scale_ranking","product_direction","score_io","large_choice"):
        check(digest(EXP/"lt"/(module+".py")) == report["modules"][module], "scoring source "+module)
    for name, h in report["outputs"].items():
        check((PARENT/name).resolve() == PARENT/name and digest(PARENT/name) == h, "parent output "+name)
    rows, sha = fr.manifest(PANEL)
    check(sha == report["panel"], "manifest")
    sources = csv_rows("sources")
    keys = [(a,m,STEP) for a in NETS for m in ARMS]
    check(len(sources) == 6 and {(s["arch"],s["mode"],int(s["step"])) for s in sources} == set(keys)
          and all(len({s[k] for s in sources}) == 6 for k in ("run","parent","checkpoint_sha256","weights")),
          "six unique endpoints")
    data = {(s["arch"],s["mode"],STEP):endpoint(s,rows,report) for s in sources}
    replay([dict(arch=a,mode=m,step=t,**fc.line(rows,data[a,m,t],PANEL,"all"))
            for a,m,t in keys], report["outputs"]["metrics.csv"])
    replay(ts.paired(data,rows), report["outputs"]["comparisons.csv"])
    return report, rows, {(a,m):d["vis_score"] for (a,m,_),d in data.items()}


def parts(scores, product):
    """Use a common integer denominator so centering cannot break cross-product ties."""
    counts = np.bincount(product)
    check(scores.shape == product.shape and np.isfinite(scores).all() and
          np.all(counts == counts[0]) and counts[0] > 0, "unbalanced or invalid panel")
    scale = max(float(x).as_integer_ratio()[1] for x in scores)
    check(max(abs(scores))*scale*counts[0]*4 < 2**52, "unsafe fixed point")
    ticks = scores*scale
    raw = ticks*counts[0]
    center = np.bincount(product, weights=ticks)[product]
    residual = raw-center
    check(np.all(np.bincount(product, weights=residual) == 0), "nonzero product residual")
    return center, residual, scale*int(counts[0])


def decomposition(aa, bb, ab, ba):
    """First index is product center, second is item residual. Average both orders."""
    shift = ((ab-bb)+(aa-ba))*.5
    rest = ((ba-bb)+(aa-ab))*.5
    check(np.allclose(shift+rest, aa-bb, rtol=0, atol=1e-14, equal_nan=True), "nonadditive")
    return dict(raw=aa-bb, center=shift, residual=rest, center_first=ab-bb, center_last=aa-ba)


def evaluate(product, pos, neg, scores, reps, stratified):
    blocks = sr.pair_counts(product,pos,neg,scores)
    values = sr.resampled(*blocks,reps)
    direct, counts = pd.directions(product,pos,neg,scores,stratified)
    check(abs(values["all"][0]-fc.auroc(pos[pos|neg],scores[pos|neg])) < 1e-14, "pooled AUROC")
    return {**values,**direct}, blocks, counts


def intervals(base, effects):
    row = dict(base)
    for name, vec in effects.items():
        ci = pd.interval(vec)
        check(ci["value"] is not None and row.setdefault("draws",ci["draws"]) == ci["draws"],
              "unpaired intervals")
        row[name], row[name+"_lo"], row[name+"_hi"] = ci["value"], ci["lo"], ci["hi"]
    return row


def analyze(rows, data, groups, draws=fc.DRAWS):
    states, product = sr.panel(rows)
    pos = states == "visible"
    names = sorted({r["category"] for r in rows})
    high = np.isin(names, groups["H"])
    check(high.sum() == 9 and [n for i,n in enumerate(names) if not high[i]] == groups["L"], "H/L split")
    reps = np.vstack((np.ones(24),np.rint(24*fc.product_matrix(np.arange(24),draws))))
    stratified = pd.weights(high,draws)
    observations, effects, original, directions = [], [], [], []
    for arch in NETS:
        parts_by_arm = {m:parts(data[arch,m],product) for m in ARMS}
        # Restore a common scale across arms even when the minimal denominators differ.
        factor = max(t[2] for t in parts_by_arm.values())
        centers = {m:c*(factor//k) for m,(c,r,k) in parts_by_arm.items()}
        residuals = {m:r*(factor//k) for m,(c,r,k) in parts_by_arm.items()}
        check(max(np.abs(data[arch,m]).max() for m in ARMS)*factor*4 < 2**52, "exchange precision")
        centers["zero"] = np.zeros_like(product)
        for group in sr.NEGATIVES:
            neg = ~pos if group == "both" else states == group
            grid = {}
            base = dict(arch=arch,negatives=group,step=STEP)
            for center, offset in centers.items():
                for arm, residual in residuals.items():
                    vals, blocks, counts = evaluate(product,pos,neg,offset+residual,reps,stratified)
                    grid[center,arm] = vals
                    if center == arm:
                        original.extend(dict(**base,arm=arm,**r) for r in counts)
                    if center in (arm,"zero"):
                        observations.extend(dict(**r,transform="raw" if arm==center else "centered")
                                            for r in sr.observations(arch,arm,STEP,group,*blocks))
            for direction in (*pd.DIRECTIONS,"signed","absolute"):
                vec = {m:grid[m,m][direction] for m in ARMS}
                for a,b in PAIRS:
                    vec[a+"_minus_"+b] = vec[a]-vec[b]
                directions.extend(dict(**base,direction=direction,contrast=k,**pd.interval(v)) for k,v in vec.items())
            for a,b in PAIRS:
                for scope in grid[a,a]:
                    aa,bb,ab,ba,za,zb = [grid[k][scope] for k in ((a,a),(b,b),(a,b),(b,a),("zero",a),("zero",b))]
                    decomp = decomposition(aa,bb,ab,ba)
                    if scope.startswith("within"):
                        check(np.array_equal(aa,za) and np.array_equal(bb,zb) and
                              np.all(decomp["center"] == 0), "within changed")
                    effects.append(intervals(dict(**base,contrast=a+"_minus_"+b,scope=scope,
                                                  before=bb[0],after=aa[0],before_zero=zb[0],after_zero=za[0]),
                                             dict(**decomp,centered=za-zb)))
    return observations, effects, original, directions


def verify_pooled(effects):
    pooled = {(r["arch"],r["contrast"]):r for r in csv_rows("comparisons") if r["metric"]=="auroc"}
    subset = [r for r in effects if r["scope"]=="all" and r["negatives"]=="both"]
    check(len(subset) == len(pooled) == 6, "missing AUROC contrasts")
    for r in subset:
        ref = pooled[r["arch"],r["contrast"]]
        check(all(abs(r[k]-float(ref[t])) < 1e-13 for k,t in
                  (("raw","delta"),("raw_lo","lo"),("raw_hi","hi"),("draws","draws"))), "pooled replay")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, required=True)
    out = cli.parse_args().out
    start = stamp()
    check(__debug__ and os.getenv("CUDA_VISIBLE_DEVICES") == "" and out.parent == ROOT/"scores"
          and out.resolve() == out and out.name.startswith("dscale10c-") and not out.exists(), "fresh CPU run")
    free = disk(1<<22)
    report, rows, data = collect()
    obs, effects, raw, directions = analyze(rows,data,report["groups"])
    replay(raw,report["outputs"]["direction.csv"])
    replay(directions,report["outputs"]["effects.csv"])
    verify_pooled(effects)
    out.mkdir()
    fc.save(out,"observations",obs)
    fc.save(out,"effects",effects)
    fc.save(out,"tilt_identity",[r for r in effects if r["scope"] in ("all","across","within","LH","HL")])
    new(out/"summary.json",dict(kind="score-only",stage="post-hoc",status="passed",run=out.name,
        command=sys.orig_argv,start=start,end=stamp(),cpus=sorted(os.sched_getaffinity(0)),
        host=socket.gethostname(),gpu_hours=0,free_bytes=[free,disk()],python=sys.version,numpy=np.__version__,
        model=REVISION,dataset=REAL,env=report["env"],recheck=str(PARENT),recheck_sha256=SHA,
        parent_run_ids=[s["run"] for s in csv_rows("sources")],parent_tables=report["outputs"],
        seed=fc.SEED,draws=fc.DRAWS,panel=report["panel"],input_trace=report["input_trace"],
        groups=report["groups"],step=STEP,query_tokens=64,reference_tokens=16,
        modules={p.name:digest(p) for p in (Path(__file__),EXP/"tests/test_tilt_identity.py",
                 EXP/"lt/locks.py",EXP/"lt/records.py",EXP/"lt/dispatch.py")},
        outputs={f.name:digest(f) for f in out.iterdir()}))
    print(out,digest(out/"summary.json"),flush=True)


if __name__ == "__main__":
    main()
