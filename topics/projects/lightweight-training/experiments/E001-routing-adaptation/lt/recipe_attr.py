"""A11c. Paired native-answer errors on visible development items, k=64 to k=16."""
import argparse
from itertools import combinations
import os
from pathlib import Path
import socket
import sys
import time

import numpy as np

from . import recipe_deployment as rd
from .fit_choice import ci, DRAWS, SEED
from .fit_plot import table
from .locks import ROOT, digest
from .recipe_budget import A11, A11_SHA
from .score_io import check, load_predictions, NONE, FIELDS

MODES = ("base", "tail_cosine")
METRICS = ("vis_alarm", "type_hit", "loc_hit", "singles")
HIT, EMPTY, OTHER, INVALID = range(4)
STRICT, TIED, BEHIND, BEHIND_TIED = range(4)


def answer(q, pred):
    if pred == q["answer"]:
        return HIT
    choice = q["option_ids"].get(pred)
    if choice is None:
        return INVALID
    return EMPTY if choice == NONE else OTHER


def loc_rank(q, p):
    """Diagnostic among four concrete options only. Never used for native hits."""
    ids = [q["option_ids"][letter] for letter in q["letters"]]
    check(ids == p["option_order"] and len(set(ids)) == len(ids) == 5 and NONE in ids
          and q["semantic_answer"] != NONE, "location option mapping")
    scores = dict(zip(ids, p["logits"], strict=True))
    if answer(q, p["pred"]) == EMPTY:
        check(scores[NONE] == max(scores.values()), "empty prediction not top")
    del scores[NONE]
    best = max(scores.values())
    tied = sum(z == best for z in scores.values()) > 1
    if scores[q["semantic_answer"]] == best:
        return TIED if tied else STRICT
    return BEHIND_TIED if tied else BEHIND


def visible_rows(panels):
    rows = [(panel, row) for panel in rd.nr.PANELS for row in panels[panel]]
    check(all(row["role"] == "design" for _, row in rows)
          and all(len({row[key] for _, row in rows}) == len(rows)
                  for key in ("group_id", "object_id", "view_id", "image_sha256")), "unpaired items")
    return [(p, r) for p, r in rows if r["visibility"] == "visible"]


def collect(log):
    # Never call prepare/collect or vs.ingest here. They open training manifests,
    # choice locks or model checkpoints. The signed-off A11 receipt pins raw answers.
    files, weights, runs, observed, ranks = [], {}, [], {}, {}
    panels = rd.nr.load_panels(ROOT/"manifests", rd.nr.PANELS, 1, files)
    items = visible_rows(panels)
    check(files == log["files"][:2] and all(sum(p == name for p, _ in items) == 96
          for name in rd.nr.PANELS), "A11 development split")
    questions = {q["question_id"]: (r, f, q) for rows in panels.values()
                 for r in rows for f in FIELDS for q in (r["questions"][f],)}
    for cell in rd.cells(rd.recipes("fork")):
        a, mode, step, k = cell
        run, = [r for r in log["runs"] if r["label"] == rd.label(*cell)]
        check(cell == tuple(run[x] for x in ("arch","mode","step","k"))
              and (run["labels"],run["fields"],run["included"],run["batches"]) ==
              (list(rd.nr.PANELS),list(FIELDS),list(rd.nt.ROUTES),[4]), "A11 endpoint")
        d = ROOT/"runs"/run["run_id"]
        check(digest(rd.EXP/"results/runs"/(d.name+".json")) == run["registration"]
              and digest(d/"config.json") == run["config"], "changed registration")
        protocol = run["protocol"]
        rd.stable(weights, (a, mode), (run["parent"], protocol["init_sha256"],
                                      protocol["weights"]), "paired model")
        arms = load_predictions([d/"pred.jsonl"], questions, files)
        check(files[-1] in log["files"] and files[-1]["sha256"] == run["hashes"]["pred.jsonl"],
              "A11 prediction digest")
        for route in rd.nt.ROUTES:
            preds = arms[run["match_adapter"], route]
            check(list(preds) == list(questions) and all(
                  (p["run_id"],p["kq"],p["kr"],p["kextra"]) == (d.name,k,[16],0)
                  for p in preds.values()), "A11 pairing or budget")
            observed[a,mode,route,k] = np.array([
                [answer(q,preds[q["question_id"]]["pred"]) for f in FIELDS[:3]
                 for q in (r["questions"][f],)] for _,r in items])
            ranks[a,mode,route,k] = np.array([loc_rank(q,preds[q["question_id"]])
                for _,r in items for q in (r["questions"]["loc"],)])
        runs.append(run)
    check(len({r["run_id"] for r in runs}) == 8, "deployment coverage")
    return items, observed, ranks, dict(files=files, runs=runs)


def paired(before, after, products, draws=DRAWS):
    """Partition all-correct flips by exact error set. Positive is loss."""
    n = len(products)
    for x in (before, after):
        check(x.shape == (n,3) and np.isin(x,range(4)).all(), "unpaired or invalid answers")
    b, a = before != HIT, after != HIT
    good64, good16 = ~b.any(1), ~a.any(1)
    down, up = good64 & ~good16, ~good64 & good16
    hits64 = np.column_stack((~b, good64))
    hits16 = np.column_stack((~a, good16))
    change = hits64.astype(int) - hits16
    failed = np.where(down[:,None], after, np.where(up[:,None], before, HIT))
    wrong = failed != HIT
    shares = wrong * (change[:,3]/np.maximum(wrong.sum(1),1))[:,None]
    check(np.allclose(shares.sum(1),change[:,3]), "loss accounting")
    reps = rd.nr.bootstrap(np.column_stack((change, shares)), products, draws, SEED)
    effects, errors = [], []
    for j, metric in enumerate(METRICS):
        lo, hi = ci(reps[:,j])
        row = dict(metric=metric, hit64=int(hits64[:,j].sum()), hit16=int(hits16[:,j].sum()),
                   down=int((change[:,j]>0).sum()), up=int((change[:,j]<0).sum()),
                   net_loss=int(change[:,j].sum()), loss_lo=lo, loss_hi=hi)
        if j < 3:
            s_lo, s_hi = ci(reps[:,4+j])
            row.update(allocated=float(shares[:,j].sum()), allocated_lo=s_lo, allocated_hi=s_hi)
            for name, direction in (("lost",down), ("gained",up)):
                for key, code in (("empty",EMPTY),("other",OTHER),("invalid",INVALID)):
                    row[name+"_"+key] = int((direction & (failed[:,j] == code)).sum())
        effects.append(row)
    for size in (1,2,3):
        for indices in combinations(range(3),size):
            mask = np.isin(range(3),indices)
            bad64, bad16 = (b == mask).all(1), (a == mask).all(1)
            loss, gain = int((bad16 & down).sum()), int((bad64 & up).sum())
            errors.append(dict(errors="+".join(FIELDS[i] for i in indices),
                               n64=int(bad64.sum()), n16=int(bad16.sum()),
                               down=loss, up=gain, net_loss=loss-gain))
    for key in ("down","up","net_loss"):
        check(sum(r[key] for r in errors) == effects[-1][key], "error partition")
    return effects, errors


def location(before, after, rank64, rank16):
    for direction, good, bad, rank in (("down",before,after,rank16), ("up",after,before,rank64)):
        for metric, cols in (("singles",slice(None)), ("loc_hit",slice(2,3))):
            changed = (good[:,cols] == HIT).all(1) & (bad[:,cols] != HIT).any(1)
            empty = changed & (bad[:,2] == EMPTY)
            strict = empty & (rank == STRICT)
            both = (bad[:,:2] == HIT).all(1)
            yield dict(metric=metric,direction=direction,changed=int(changed.sum()),
                       loc_wrong=int((changed & (bad[:,2] != HIT)).sum()),empty=int(empty.sum()),
                       strict=int(strict.sum()),tied=int((empty & (rank == TIED)).sum()),
                       behind=int((empty & (rank >= BEHIND)).sum()),
                       behind_tied_max=int((empty & (rank == BEHIND_TIED)).sum()),
                       empty_alarm_hit=int((empty & (bad[:,0] == HIT)).sum()),
                       empty_both_hit=int((empty & both).sum()),strict_both_hit=int((strict & both).sum()))


def analyze(items, observed, ranks, counts):
    effects, errors, loc, overlap = [], [], [], []
    baseline = {(r["panel"],r["arch"],r["mode"],r["route"],int(r["k"]),r["metric"]):
                (int(r["n"]),int(r["products"]),int(r["count"])) for r in counts
                if r["subset"] == "visible" and r["metric"] in (*METRICS,"loc_strict") and r["step"] == "384"}
    for panel in ("pooled", *rd.nr.PANELS):
        idx = [i for i,(p,_) in enumerate(items) if panel in ("pooled",p)]
        products = np.array([items[i][1]["category"] for i in idx])
        changes = {}
        for arch in rd.NETS:
            for mode in MODES:
                for route in rd.nt.ROUTES:
                    meta = dict(panel=panel,arch=arch,mode=mode,route=route,n=len(idx),
                                products=len(set(products)))
                    before, after = (observed[arch,mode,route,k][idx] for k in (64,16))
                    rank64, rank16 = (ranks[arch,mode,route,k][idx] for k in (64,16))
                    rows, masks = paired(before,after,products)
                    for k,rank in ((64,rank64),(16,rank16)):
                        hits = {r["metric"]:r[f"hit{k}"] for r in rows}
                        hits["loc_strict"] = int((rank == STRICT).sum())
                        for metric,count in hits.items():
                            expected = baseline[panel,arch,mode,route,k,metric]
                            check((len(idx),meta["products"],count) == expected, "A11 count mismatch")
                    effects.extend(dict(**meta,**r) for r in rows)
                    errors.extend(dict(**meta,**r) for r in masks)
                    for r in location(before,after,rank64,rank16):
                        hit, = [e for e in rows if e["metric"] == r["metric"]]
                        check(r["changed"] == hit[r["direction"]] and
                              r["strict"]+r["tied"]+r["behind"] == r["empty"], "diagnostic scope")
                        loc.append(dict(**meta,**r))
                    for name,x,y in (("down",before,after),("up",after,before)):
                        changed = (x == HIT).all(1) & (y != HIT).any(1)
                        changes.setdefault((mode,route,name),[]).append(changed)
        for (mode,route,name),(left,right) in changes.items():
            overlap.append(dict(panel=panel,mode=mode,route=route,direction=name,
                                intersection=int((left & right).sum()),union=int((left | right).sum())))
    return dict(recipe_attr=effects,recipe_attr_errors=errors,recipe_attr_loc=loc), overlap


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, required=True)
    out = cli.parse_args().out
    start = time.monotonic()
    check(out.parent == ROOT/"scores" and out.name.startswith("a11c-") and not out.exists()
          and out.resolve() == out and not out.is_symlink(), "fresh score directory")
    cpus = sorted(os.sched_getaffinity(0))
    check(os.environ.get("CUDA_VISIBLE_DEVICES") == "" and set(cpus) <= set(range(40,44)), "CPU only")
    check(digest(A11/"summary.json") == A11_SHA, "A11 receipt")
    log = rd.read(A11/"summary.json")
    check((log["bootstrap"],log["seed"]) == (DRAWS, SEED) and
          all(digest(Path(__file__).with_name(name+".py")) == h
              for name,h in log["source"].items()), "A11 source or bootstrap drift")
    items, observed, ranks, meta = collect(log)
    tables, overlap = analyze(items,observed,ranks,table(A11,"counts"))
    rd.vs.save(out,tables,dict(**meta,overlap=overlap,a11=str(A11),a11_sha256=A11_SHA,
               source={name:digest(Path(__file__).with_name(name+".py"))
                       for name in ("recipe_attr","recipe_budget","fit_plot")},modules=log["source"],
               command=[sys.executable,"-B","-m","lt.recipe_attr",*sys.argv[1:]],host=socket.gethostname(),
               cpus=cpus,gpu_hours=0,numpy=np.__version__,python=sys.version,draws=DRAWS,seed=SEED,
               elapsed=time.monotonic()-start))
    print(out,digest(out/"summary.json"))


if __name__ == "__main__":
    main()
