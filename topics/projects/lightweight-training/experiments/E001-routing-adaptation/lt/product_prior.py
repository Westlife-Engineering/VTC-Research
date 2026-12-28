"""Training-only attribute guesses vs A1/E1, using only the two opened development sets."""
import argparse
from collections import Counter, defaultdict
import csv
import gzip
from hashlib import sha256
import json
import os
from pathlib import Path
import sys

import numpy as np

from . import exposure_audit as ea
from .score import bootstrap, interval
from .score_io import FIELDS, NAMES, NONE, check, load_manifest, load_predictions
from .text_audit import Model, parse

RUNS = {"A1": "20261227T221747Z-gpu41-36b5ce81886d454db1986e51c08cdf13",
        "E1": "20261227T213946Z-gpu41-5cacfb1162474f14a65bb32db8550804"}
LOCKS = {k: ea.LOCKS[k] for k in ("warm", "dev1", "dev2", "a2_original_3072")}
LOCKS.update(tune="05c72685647a7a05b99b97b0e51de083bfb8ef204669fca346fa280e1f5b447d",
             tune_plus_1536="237ee73f324d345222e72e541992e0499e4cc98e6ad5c7c4d21d40b04875c281")
CKPT = {"A1": "5e35563b2de117fdc8aa43f92b421bf94690a0bef1c8dfd44f65bb26461fb871",
        "E1": "f0fea9803dcc077e071e62515907f169abc8fc5afe29cf38c3235ddba4bc331d"}
ATTRS = ("type", "loc")
DRAWS = 4000
SEED = 20261228


def inputs(root):
    sets = {}
    qs = {}
    for name, lock in LOCKS.items():
        file = root/"manifests"/(name+".jsonl")
        files = []
        rows, questions, summary = load_manifest(file, FIELDS, files, 1)
        check(files[0]["sha256"] == lock, name)
        ea.expect(summary, role="design" if name in ea.DEV else "train", groups=len(rows), questions=4*len(rows))
        sets[name], qs[name] = rows, questions
    a2, plus = sets["a2_original_3072"], sets["tune_plus_1536"]
    check(a2[:768] == sets["warm"] and plus[:384] == sets["tune"], "training prefixes")
    all_rows = a2+plus+sets["dev1"]+sets["dev2"]
    check(len(all_rows) == len({r["group_id"] for r in all_rows}) == 4992, "identity leakage")
    supports = [{g for r in data for g in r["support_group_ids"]} for data in (a2+plus, all_rows[4608:])]
    check(supports[0].isdisjoint(supports[1]) and
          supports[0].union(supports[1]).isdisjoint(r["group_id"] for r in all_rows), "reference leakage")
    return sets, qs


def predictions(root, model, dev, sets, qs):
    path = root/"runs"/RUNS[model]
    c, result = ea.passed(path, "eval")
    adapter = "m512" if model == "A1" else "e1_map"
    ea.expect(c, adapter=adapter, fields=list(FIELDS), k=64, panels=list(ea.DEV), init_sha256=CKPT[model],
              manifests={str(root/"manifests"/(d+".jsonl")):LOCKS[d] for d in ea.DEV})
    check(c.get("micro_eval", 4) == 4 and c.get("feature") == (None if model == "A1" else "map"), "protocol")
    routes = c["routes"]
    ea.expect(result, processed=384, predictions=1536*len(routes), layouts=384*len(routes))
    ckpt = Path(c["init"])
    check(ckpt.parent.parent == root/"runs" and ea.digest(ckpt) == CKPT[model], "checkpoint lock")
    if model == "A1":
        ea.expect(c, label="R69-dev-1-m512")
        ea.exposure(root, ckpt.parent, "a1", 96, result["weights"])
    else:
        ea.expect(c, label="E1-dev-map")
        tr, status = ea.passed(ckpt.parent, "train")
        ea.expect(tr, label="E1-map", feature="map", init_sha256=CKPT["A1"], panels=["tune"],
                  manifests={str(root/"manifests/tune.jsonl"):LOCKS["tune"]}, fields=list(FIELDS[:3]),
                  objects_per_step=8, routes=["wide"], k=64)
        stream = ckpt.parent/"stream.json"
        ea.expect(status, step=48, stream=ea.digest(stream), model_hash=result["weights"])
        for i, (item, r) in enumerate(zip(ea.read(stream), sets["tune"], strict=True)):
            ea.expect(item, i=i, epoch=0, route="wide", k=64, view_id=r["view_id"],
                      supports=r["support_view_ids"], qids=[r["questions"][k]["question_id"] for k in FIELDS[:3]])
    file, hashes = path/f"panel-{dev}.jsonl", []
    p = load_predictions([file], qs[dev], hashes)[adapter, "wide"]
    ea.expect(ea.read(path/"evidence.json")[file.name], sha256=hashes[0]["sha256"])
    check(list(p) == list(qs[dev]), "prediction order")
    layout = sha256()
    with gzip.open(path/"layouts.jsonl.gz", "rt") as f:
        selected = (x for x in map(json.loads, f) if x["route"] == "wide")
        for i, (r, x) in enumerate(zip(sets["dev1"]+sets["dev2"], selected, strict=True)):
            ea.expect(x, view_id=r["view_id"], id=i*len(routes)+routes.index("wide"))
            for slot, size in zip(x["slots"], (16,64), strict=True):
                check(len(slot["idx"]) == size, "visual budget")
                layout.update(json.dumps([slot[k] for k in ("idx","sources","feature_sha256")]).encode())
            layout.update(json.dumps(x["positions"]).encode())
            if not 192*ea.DEV.index(dev) <= i < 192*(ea.DEV.index(dev)+1):
                continue
            for q in r["questions"].values():
                rec = p[q["question_id"]]
                ea.expect(rec, layout_id=x["id"], option_order=list(q["option_ids"].values()),
                          object_id=r["object_id"], run_id=path.name, kq=64, kr=[16], kextra=0)
                if rec["pred"] in q["letters"]:
                    check(rec["logits"][q["letters"].index(rec["pred"])] == max(rec["logits"]), "greedy")
    return p, dict(run=str(path), weights=result["weights"], config=ea.digest(path/"config.json"),
                   predictions=hashes[0]["sha256"], layout=layout.hexdigest())


def menu(row, field):
    _, options = parse(row["questions"][field]["prompt"], field)
    mapping = {v:k for k,v in NAMES[field].items()}
    return tuple(mapping[v] for v in options)


class Prior:
    """Independent single-question fits. No identity, image, other attribute or test label as input."""
    def __init__(self, train, field):
        check(field in ATTRS and all(r["role"] == "train" for r in train), "training data only")
        self.field = field
        self.counts = defaultdict(Counter)
        observations = []
        for r in train:
            if r["visibility"] != "visible":
                continue
            y = ea.semantic(r, field)
            category, camera = ea.cell(r)
            for k in ((), (category,), (None,camera), (category,camera)):
                self.counts[k][y] += 1
            opts = menu(r,field)
            observations.append((tuple(NAMES[field][s] for s in opts), NAMES[field][y]))
        self.text = Model(field, observations, forced=True)

    def predict(self, category, camera, opts):
        allowed = [s for s in opts if s != NONE]
        k = len(allowed)
        global_, prod, cam, local = (self.counts.get(x, Counter())
                                    for x in ((), (category,), (None,camera), (category,camera)))
        def winner(counts):
            return min(allowed, key=lambda s: (-counts[s], s))
        scores = {}
        for s in allowed:
            g = (global_[s]+0.5)/(global_.total()+0.5*k)
            p = (prod[s]+8*g)/(prod.total()+8)
            scores[s] = (local[s]+4*p)/(local.total()+4)
        slot = self.text.by_slot.get(opts.index(NONE), Counter())
        combined = {s: scores[s]*(slot[opts.index(s)]+1) for s in allowed}
        names = tuple(NAMES[self.field][s] for s in opts)
        text = self.text.predict(names)
        out = {k: opts[names.index(text[k])] for k in ("letter", "slot", "nb")}
        out.update(first_displayed=allowed[0], global_mode=winner(global_), product=winner(prod or global_),
                   camera=winner(cam or global_), cell=winner(local or global_),
                   hier=winner(scores), hier_slot=winner(combined))
        return out


B1 = "20261227T215041Z-gpu41-4f869ae0965a488aa2439fa1b922f168"
REVERSE = {"dev1_rev": "445aeebc4d60d27d2101b66583d92c48959293094493d594f9b55347c01c7cc7",
           "dev2_rev": "c562dfa4459125d81acd9d2a53f0050091c166dc8ebee186eddb8b432fb7cb01"}


def order_inputs(root, dev, weights):
    path = root/"runs"/B1
    c, result = ea.passed(path,"eval")
    ea.expect(c, label="E2-B1-map", adapter="e1_map", init_sha256=CKPT["E1"], feature="map",
              k=64, micro_eval=1, routes=["wide"], fields=list(FIELDS))
    ea.expect(result, weights=weights, processed=768, layouts=768, predictions=3072)
    with gzip.open(path/"layouts.jsonl.gz", "rt") as f:
        layouts = list(map(json.loads, f))
    both, digests = [], {}
    for name in (dev,dev+"_rev"):
        src = root/"manifests"/(name+".jsonl")
        check(ea.digest(src) == c["manifests"][str(src)] == (LOCKS | REVERSE)[name], "order digest")
        rows, qs, _ = load_manifest(src, FIELDS, [], 1)
        hashes, file = [], path/f"panel-{name}.jsonl"
        p = load_predictions([file],qs,hashes)["e1_map","wide"]
        digests[name] = hashes[0]["sha256"]
        ea.expect(ea.read(path/"evidence.json")[file.name], sha256=digests[name])
        check(list(p) == list(qs), "order qids")
        for r in rows:
            for q in r["questions"].values():
                rec = p[q["question_id"]]
                ea.expect(rec, option_order=list(q["option_ids"].values()), run_id=path.name, kq=64, kr=[16], kextra=0)
                ea.expect(layouts[rec["layout_id"]], view_id=r["view_id"], route="wide")
                if rec["pred"] in q["letters"]:
                    check(rec["logits"][q["letters"].index(rec["pred"])] == max(rec["logits"]), "greedy")
        both.append((rows,p))
    (rows,p), (other,s) = both
    for a,b in zip(rows,other,strict=True):
        check(all(a[k] == b[k] for k in ("group_id","image_sha256","support_view_ids","view_id")), "image drift")
        for field, shift in zip(FIELDS, (1,4,2,2), strict=True):
            x,y = a["questions"][field], b["questions"][field]
            ea.expect(y, parent_question_id=x["question_id"], semantic_answer=x["semantic_answer"], order_shift=shift)
            ids = list(x["option_ids"].values())
            check(list(y["option_ids"].values()) == ids[shift:]+ids[:shift], "menu drift")
            check(all(x["prompt"].splitlines()[k] == y["prompt"].splitlines()[k] for k in (0,-1)), "stem drift")
            i,j = p[x["question_id"]]["layout_id"],s[y["question_id"]]["layout_id"]
            check(layouts[i]["slots"] == layouts[j]["slots"], "changed visual input")
    return both,digests


def joint(a, b):
    return str(a)+"@"+str(b)


def predict(rows, fit):
    out = defaultdict(list)
    for r in rows:
        a,b = [fit[f].predict(*ea.cell(r), menu(r,f)) for f in ATTRS]
        for rule in a:
            out[rule].append((a[rule], b[rule], joint(a[rule],b[rule])))
    return {k:np.asarray(v) for k,v in out.items()}


def readout(rows, p):
    out = defaultdict(list)
    for r in rows:
        raw = [ea.answer(r,p,f,"first") for f in ATTRS]
        best, strict, split = [], [], []
        for f in ATTRS:
            q = r["questions"][f]
            rec = p[q["question_id"]]
            scores = {s:v for s,v in zip(rec["option_order"],rec["logits"],strict=True) if s != NONE}
            top = [s for s in scores if scores[s] == max(scores.values())]
            best.append(top[0])
            strict.append(top[0] if len(top)==1 else "?")
            split.append(float(ea.semantic(r,f) in top)/len(top))
        for mode, vals in (("raw",raw), ("specific",best), ("unique",strict)):
            out[mode].append((*vals, joint(*vals)))
        out["split"].append((*split, split[0]*split[1]))
    return {k:np.asarray(v) for k,v in out.items()}


def contrast(y, before, after):
    hit, ref = after == y, before == y
    return dict(**ea.counts(hit,ref), n=len(y), agree=int((after == before).sum()),
                same_wrong=int(((after == before) & ~hit).sum()))


def paired(rows, truth, before, after):
    cats = np.array([r["category"] for r in rows])
    data = (after == truth).astype(int) - (before == truth).astype(int)
    boot = bootstrap(data, cats, DRAWS, SEED)
    for j, field in enumerate((*ATTRS,"joint")):
        entries = {}
        for cat in sorted(set(cats)):
            sub = cats == cat
            entries[cat] = contrast(truth[sub,j], before[sub,j], after[sub,j])
        delta = [item["rescued"]-item["lost"] for item in entries.values()]
        res = contrast(truth[:,j],before[:,j],after[:,j])
        res.update(field=field, products_up=sum(x>0 for x in delta), products_down=sum(x<0 for x in delta),
                   **interval(None if boot is None else boot[:,j]))
        yield res, entries


def matched(rows, truth, predictions):
    for j,f in enumerate((*ATTRS,"joint")):
        pairs = list(ea.matched(rows, truth[:,j], f))
        for method, values in predictions.items():
            same, both, swapped = 0,0,0
            for i,k in pairs:
                a,b = values[i,j], values[k,j]
                same += int(a == b)
                both += int(a == truth[i,j] and b == truth[k,j])
                swapped += int(a == truth[k,j] and b == truth[i,j])
            yield dict(field=f, method=method, pairs=len(pairs), groups=len({i for p in pairs for i in p}),
                       same=same, both=both, swapped=swapped)


def robust(rows, truth, original, shifted):
    """Both menus must be correct; disjoint images, paired between methods."""
    def correct(method):
        return (original[method] == truth) & (shifted[method] == truth)
    ok = correct("specific")
    for rule in ("hier", "hier_slot", "nb"):
        baseline = correct(rule)
        for res,_ in paired(rows, np.ones_like(ok), baseline, ok):
            yield dict(rule=rule, **{k:v for k,v in res.items() if k not in ("agree", "same_wrong")})


def order_table(rows, both, fit):
    results = []
    for group,p in both:
        test = [r for r in group if r["visibility"] == "visible"]
        check([r["group_id"] for r in test] == [r["group_id"] for r in rows], "changed order panel")
        pred = readout(test,p)
        pred.pop("split")
        results.append({**predict(test,fit), **pred})
    truth = np.array([[ea.semantic(r,f) for f in (*ATTRS,"joint")] for r in rows])
    table = []
    for method, v in results[0].items():
        for j, f in enumerate((*ATTRS,"joint")):
            a,b = v[:,j], results[1][method][:,j]
            table.append(dict(field=f, method=method, **contrast(truth[:,j],a,b)))
    audits = []
    for j, f in enumerate((*ATTRS, "joint")):
        a,b = (v["specific"][:,j] for v in results)
        clean = (results[0]["unique"][:,j] == a) & (results[1]["unique"][:,j] == b)
        pairs = list(ea.matched(rows, truth[:,j], f))
        ok = (truth[:,j] == a) & (truth[:,j] == b)
        audits.append(dict(field=f, unique_both=int(clean.sum()), flip_unique=int(((a != b)&clean).sum()),
                           matched=len(pairs), pairs_ok_both=sum(int(ok[i] and ok[k]) for i,k in pairs)))
    return table, list(robust(rows,truth,*results)), audits


def run(root, out):
    sets, qs = inputs(root)
    pools = dict(A1=sets["warm"], E1=sets["warm"]+sets["tune"],
                 large=sets["a2_original_3072"]+sets["tune_plus_1536"])
    fits = {k:{f:Prior(v,f) for f in ATTRS} for k,v in pools.items()}
    tables, evidence = defaultdict(list), {}
    for dev in ea.DEV:
        rows = [r for r in sets[dev] if r["visibility"] == "visible"]
        check(Counter(Counter(r["category"] for r in rows).values()) == {4:24}, "product balance")
        truth = np.array([[ea.semantic(r,f) for f in (*ATTRS,"joint")] for r in rows])
        rules = {k:predict(rows,h) for k,h in fits.items()}
        visual = {}
        for model in RUNS:
            p, info = predictions(root, model, dev, sets, qs)
            evidence[dev,model] = info
            visual[model] = readout(rows,p)
            full = visual[model]
            for j,f in enumerate((*ATTRS,"joint")):
                tables["model"].append(dict(dev=dev, model=model, field=f, n=len(rows),
                    **{m:int((full[m][:,j]==truth[:,j]).sum()) for m in ("raw","specific","unique")},
                    split=float(full["split"][:,j].sum())))
            for k in (model,"large"):
                for rule, ref in rules[k].items():
                    for res, products in paired(rows,truth,ref,full["specific"]):
                        tables["contrasts"].append(dict(dev=dev,model=model,pool=k,rule=rule,**res))
                        if k==model and rule in ("hier","hier_slot"):
                            for cat, counts in products.items():
                                tables["products"].append(dict(dev=dev,model=model,rule=rule,field=res["field"],
                                                               category=cat,**counts))
            for i,r in enumerate(rows):
                for j,f in enumerate(ATTRS):
                    q = r["questions"][f]
                    tables["cases"].append(dict(dev=dev,model=model,field=f,group_id=r["group_id"],
                        category_id=r["category"],camera_id=r["camera"],qid=q["question_id"],truth=truth[i,j],
                        correct_letter=q["answer"], order="|".join(menu(r,f)), raw=full["raw"][i,j],
                        specific=full["specific"][i,j], unique=full["unique"][i,j],
                        **{k:v[i,j] for k,v in rules[model].items()}))
            preds = {k:rules[model][k] for k in ("hier","hier_slot","nb")}
            preds.update({k:full[k] for k in ("specific","raw")})
            tables["matched"].extend(dict(dev=dev,model=model,**x) for x in matched(rows,truth,preds))
        check(evidence[dev,"A1"]["layout"]==evidence[dev,"E1"]["layout"],"shared layout")
        for res,_ in paired(rows,truth,visual["A1"]["specific"],visual["E1"]["specific"]):
            tables["contrasts"].append(dict(dev=dev,model="E1",pool="A1",rule="model",**res))
        both, digests = order_inputs(root,dev,evidence[dev,"E1"]["weights"])
        evidence[dev,"B1"] = digests
        for name, entries in zip(("order","robust","order_pairs"),order_table(rows,both,fits["E1"]),strict=True):
            tables[name].extend(dict(dev=dev,**x) for x in entries)
    out.mkdir()
    outputs = {}
    for name, table in tables.items():
        file = out/(name+".csv")
        with file.open("x",newline="") as s:
            writer=csv.DictWriter(s,fieldnames=list(table[0]),lineterminator="\n")
            writer.writeheader()
            writer.writerows(table)
        outputs[file.name] = ea.digest(file)
    report = dict(inputs=LOCKS|REVERSE, runs={d+"_"+m:r for (d,m),r in evidence.items()}, B1=B1, checkpoints=CKPT,
                  seed=SEED, draws=DRAWS, outputs=outputs, python=sys.version, numpy=np.__version__,
                  sources={k:ea.digest(Path(__file__).with_name(k+".py")) for k in
                           ("product_prior","text_audit","exposure_audit","score_io","score")})
    with (out/"summary.json").open("x") as s:
        print(json.dumps(report,sort_keys=True,indent=2),file=s)
    print(out,ea.digest(out/"summary.json"))


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    check(__debug__ and os.environ.get("CUDA_VISIBLE_DEVICES") == "", "CPU only, assertions required")
    run(Path(os.environ["LT_ROOT"]),args.out)
