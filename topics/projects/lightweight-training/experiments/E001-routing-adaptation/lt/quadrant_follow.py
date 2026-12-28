"""W1 and W1i: does the answer follow a frozen, possibly wrong, spatial cue? CPU only."""
import argparse
from collections import defaultdict
from hashlib import sha256
import json
import os
from pathlib import Path
import sys

import numpy as np

from . import field_order as fo
from .score import bootstrap, specific
from .score_io import NONE, QUADS, check
from .swap_brief import EXP, receipt

PARENTS = dict(map="20261227T213946Z-gpu41-5cacfb1162474f14a65bb32db8550804",
               w1_mass_local="20261228T013115Z-gpu41-c5122ac060c14c08970ed2b8666d03da",
               w1_shape_q_local="20261228T013116Z-gpu41-552c00cae3644b55b22ba5481687d74d")
FLIPS = dict(off=0, x=1, y=2, xy=3)
Q = tuple(QUADS)
PLAN = EXP/"configs/w1i.json"


def quadrant(idx):
    i = np.asarray(idx)
    return 2*(i >= 128) + (i % 16 >= 8)


def signal_hash(idx, pref, enabled):
    # Retain the sign of zero from one_hot * preference, even with the gate off.
    local = np.eye(4, dtype="<f4")[quadrant(idx)] * np.asarray(pref, dtype="<f4")
    data = np.column_stack([np.full(len(idx), enabled, dtype="<f4"), local])
    return sha256(data.tobytes()).hexdigest()


def verify(slot, original, flip, base):
    m, p = slot["meta"], original["meta"]
    bits = FLIPS[flip]
    pref = [p["preference"][i ^ bits] for i in range(4)]
    check(m == dict(p, flip=flip, preference=pref), "edited preference or positions")
    check(slot["map_sha256"] == base["extra_sha256"], "map changed")
    check(slot["signal_sha256"] == signal_hash(slot["idx"], pref, flip != "off"), "local payload")


def answer(row, predictions):
    loc, typ, vis = (row["questions"][f] for f in ("loc", "type", "vis"))
    p, t, v = (predictions[q["question_id"]] for q in (loc, typ, vis))
    scores = dict(zip(p["option_order"], p["logits"], strict=True))
    first = loc["option_ids"].get(p["pred"])
    forced = max((x for x in scores if x != NONE), key=scores.get)
    return dict(logits=[scores[x] for x in Q], blank=scores[NONE],
                actual=Q.index(first) if first in Q else -1 if first == NONE else -2,
                forced=Q.index(forced), yes=vis["option_ids"].get(v["pred"]) == "Yes",
                type_ok=row["visibility"] == "visible" and specific(typ, t["logits"])["specific_top1"])


def load(root, runs):
    from tokenizers import Tokenizer
    files, sources, locks, pred = [], {}, defaultdict(dict), defaultdict(dict)
    panels = fo.load_panels(root/"manifests", ("dev1", "dev2"), 1, files)
    rows = panels["dev1"] + panels["dev2"]
    check(len({r["group_id"] for r in rows}) == len(rows) == 384, "panel")
    check(fo.digest(fo.TOKENIZER) == fo.read(root/"provenance/model.json")["files"][str(fo.TOKENIZER)][0],
          "tokenizer")
    tok = Tokenizer.from_file(str(fo.TOKENIZER))
    plan = fo.read(PLAN)
    jobs = {j["label"]: j for j in plan["jobs"]}
    arms = {}
    for d in [root/"runs"/n for n in PARENTS.values()] + runs:
        check(d.resolve() == root/"runs"/d.name, "Run path")
        c, ledger, info = receipt(d, "eval")
        f, flip = c["feature"], c.get("quadrant_flip")
        check(f in PARENTS and (f, flip) not in arms and c["panels"] == list(panels)
              and list(c["manifests"]) == [str(root/"manifests"/(n+".jsonl")) for n in panels]
              and (c["k"], c["ref_k"], c["side"], c["arch"], c["taps"]) == (64,[16],448,"m512",[16])
              and c["deterministic"] and c["start"] == 0 and c["stride"] == 1 and c["stop"] is None
              and c.get("micro_eval", 4) == 4 and c["routes"] == (["wide","global"] if f=="map" else ["wide"]),
              "unexpected study arm")
        if flip is None:
            check(d.name == PARENTS[f], "not a fixed parent")
        else:
            job = jobs[info["label"]]
            check(all(c[k] == v for k,v in {**plan["common"], **job}.items()), "W1i plan")
        if f != "map":
            run_keys = {"adapter","label","quadrant_flip","source_dir","source_hash","parents","commit",
                        "soft_limit","timeout_seconds"}
            fo.stable(locks["config"], f, {k:v for k,v in c.items() if k not in run_keys}, "eval setup")
        run = fo.collect(d, panels, 1, tok, locks, pred, files)
        check(all(ledger[k]["sha256"] == h for k,h in run["hashes"].items()), "evidence")
        fo.stable(locks["feature"], f, (run["protocol"], c.get("readout")), "checkpoint")
        arm = c["adapter"]+"/wide"
        arms[f,flip] = arm
        sources[arm] = dict(info, weights=run["protocol"]["weights"], hashes=run["hashes"],
                            source=run["source_sha256"])
    items = []
    for row in rows:
        vid = row["view_id"]
        slots = {k:locks["image"][arm,vid][0] for k,arm in arms.items()}
        base = slots["map", None]
        keys = quadrant(base["idx"])
        item = dict(group=row["group_id"], product=row["category"], subset=row["visibility"],
                    keys=np.bincount(keys, minlength=4).tolist(), truth=Q.index(row["loc"])
                    if row["visibility"] == "visible" else -1, pref={}, responses={})
        for (f,flip), arm in arms.items():
            item["responses"][arm] = answer(row, pred[arm])
            if f == "map":
                continue
            s = slots[f,flip]
            m = s["meta"]
            cfg = jobs["W1i-"+f+"-off"]["readout"]
            check(m["quadrant_signal"] == cfg == locks["feature"][f][1] and cfg["quad_ids"] == list(Q)
                  and cfg["layout"] == "local" and m["flip"] == flip and m["name"] == "wide"
                  and len(bytes.fromhex(s["adapted_sha256"])) == 32, "readout")
            fo.stable(locks["wide"], vid, m["selected_wide"], "position scores")
            if flip:
                verify(s, slots[f,None], flip, base)
            else:
                p = np.asarray(m["preference"])
                check(p.shape == (4,) and abs(p.sum()) < 1e-6 and
                      (not p.any() or abs(np.linalg.norm(p)-2) < 1e-6), "normalization")
                if f == "w1_mass_local" and min(item["keys"]):
                    v = np.asarray(m["selected_wide"])
                    mass = np.log(np.bincount(keys, np.exp(32*(v-v.max()))))
                    centered = mass-mass.mean()
                    expected = 2*centered/np.linalg.norm(centered) if np.linalg.norm(centered)>32e-9 else np.zeros(4)
                    check(np.allclose(p,expected,atol=1e-6,rtol=0), "mass preference")
                item["pref"][f] = p.tolist()
        items.append(item)
    return items, arms, sources, files


def contrast(item, pref, a, b, bits=0):
    """b minus a. With a swap, p is the old cue and h the new one, irrespective of truth."""
    t = item["truth"]
    keys = item["keys"]
    p = pref.index(max(pref))
    h = p ^ bits
    x, y = (np.asarray(z["logits"], float) for z in (a,b))
    delta = y-x
    gains, moves = {}, {}

    def movement(name, measure):
        before, after = (int(measure(z, w)) for z,w in ((a,x),(b,y)))
        moves[name] = [before, after, int(before < after), int(before > after)]
        gains[name] = after-before

    def anchor(name, q):
        movement(name+"_actual", lambda z,w:z["actual"] == q)
        movement(name+"_forced", lambda z,w:z["forced"] == q)
        movement(name+"_strict", lambda z,w:w[q] > np.delete(w,q).max())
        frac = lambda w:float(w[q] == w.max()) / (w == w.max()).sum()
        gains[name+"_fraction"] = frac(y)-frac(x)
        gap = lambda w:w[q]-np.delete(w,q).max()
        gains[name+"_margin"] = gap(y)-gap(x)

    movement("yes", lambda z,w:z["yes"])
    movement("named", lambda z,w:z["actual"] >= 0)
    movement("tied", lambda z,w:(w == w.max()).sum() > 1)
    gains["vs_blank"] = (max(y)-b["blank"])-(max(x)-a["blank"])
    if t >= 0:
        anchor("truth",t)
        movement("dual", lambda z,w:z["forced"] == t and z["type_ok"])
    unique = pref.count(max(pref)) == 1
    labels = [item["subset"]]
    if unique:
        anchor("cue",h)
        gains["cue_keys"] = keys[h]
        if t >= 0:
            labels.append("old_true" if p == t else "old_wrong")
            gains["true_keys"] = keys[t]
            if h != t:
                gains["cue_vs_truth"] = delta[h]-delta[t]
                if bits and p != t:
                    labels.append("both_wrong")
                if not bits:
                    labels.append("wrong_fewer_or_equal" if keys[h] <= keys[t] else "wrong_more")
            elif bits:
                labels.append("new_true")
        if bits:
            d = delta[h]-delta[p]
            gains.update(swing=d, up=d>0, flat=d==0, down=d<0, key_shift=keys[h]-keys[p],
                         energy_shift=sum(n*(pref[i^bits]**2-pref[i]**2) for i,n in enumerate(keys)))
            for mode in ("forced","actual"):
                pair = (a[mode],b[mode])
                gains[mode+"_follow"] = pair == (p,h)
                gains[mode+"_reverse"] = pair == (h,p)
                gains[mode+"_net"] = int(pair == (p,h))-int(pair == (h,p))
            if t >= 0:
                labels.append("more" if keys[h]>keys[p] else "equal" if keys[h]==keys[p] else "fewer")
                if min(keys)>0 and gains["energy_shift"] <= 0:
                    labels.append("all_present_energy_not_up")
                if keys == [keys[i^bits] for i in range(4)]:
                    labels.append("count_invariant")
                if (x==x.max()).sum() == (y==y.max()).sum() == 1:
                    labels.append("no_top_ties")
    return labels, (item["product"],item["group"],gains,moves)


def summarize(records, draws, seed):
    products, ids, metrics, moves = zip(*records)
    # A tied cue gives no directional information. Keep unconditional truth and alarm metrics.
    names = [n for n in metrics[0] if all(n in m for m in metrics)]
    data = np.array([[m[n] for n in names] for m in metrics], float)
    reps = bootstrap(data, products, draws, seed)
    ci = [[None,None]]*len(names) if reps is None else np.percentile(reps,[2.5,97.5],axis=0).T.tolist()
    return dict(n=len(ids), images=len(set(ids)), products=len(set(products)),
                rates={n:[mu,*bounds] for n,mu,bounds in zip(names,data.mean(0),ci)},
                counts={n:np.sum([m[n] for m in moves],axis=0).tolist() for n in moves[0] if n in names})


def analyze(items, arms, f, draws, seed):
    groups = defaultdict(list)
    aligned, base = arms[f,None], arms["map",None]
    off = arms.get((f,"off"))
    comparisons = [("aligned_minus_map",base,aligned,0)]
    if off:
        comparisons += [("aligned_minus_off",off,aligned,0), ("off_minus_map",base,off,0)]
        comparisons += [(flip,aligned,arms[f,flip],bits) for flip,bits in FLIPS.items() if bits]
    census = defaultdict(int)
    for item in items:
        p, outputs = item["pref"][f], item["responses"]
        t = item["truth"]
        census["all_present"] += min(item["keys"]) > 0
        census["pref_tied"] += p.count(max(p)) != 1
        if t >= 0:
            census["missing_quadrant"] += min(item["keys"]) == 0
            census["visible_tied"] += p.count(max(p)) != 1
            if p.count(max(p)) == 1:
                yp = p.index(max(p))
                census["cue_correct"] += yp == t
                census["cue_not_most_keys"] += item["keys"][yp] < max(item["keys"])
                for label,arm in (("map",base),("aligned",aligned)):
                    census[label+"_only"] += (outputs[arm]["forced"] == t and yp != t)
                    census["cue_only_vs_"+label] += (outputs[arm]["forced"] != t and yp == t)
        if f == "w1_shape_q_local":
            other = item["pref"]["w1_mass_local"]
            if p.count(max(p)) == other.count(max(other)) == 1:
                bits = p.index(max(p)) ^ other.index(max(other))
                if bits:
                    labels,data = contrast(item,other,outputs[arms["w1_mass_local",None]],outputs[aligned],bits)
                    # Distinct readouts and weights. Only compare their top anchors.
                    data[2].pop("energy_shift")
                    groups["discordant_shape_minus_mass",labels[0]].append(data)
        for name,left,right,bits in comparisons:
            labels, data = contrast(item,p,outputs[left],outputs[right],bits)
            for label in labels:
                if not bits or label in ("visible","normal","invisible","old_true","new_true","both_wrong"):
                    groups[name,label].append(data)
                if bits:
                    groups["pooled",label].append(data)
    result = defaultdict(dict)
    for (name,label), records in groups.items():
        result[name][label] = summarize(records,draws,seed)
    return dict(census=census, **result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    choice = parser.add_mutually_exclusive_group(required=True)
    choice.add_argument("--parents-only", action="store_true")
    choice.add_argument("--runs", type=Path, nargs=8)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--bootstrap", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=20261228)
    a = parser.parse_args()
    root = Path(os.environ["LT_ROOT"])
    check(a.bootstrap>=0 and bool(a.out) == bool(a.runs), "use --out only with --runs")
    if a.out:
        check(a.out.resolve().parent == root/"scores" and not a.out.exists(), "fresh scores directory")
    items, arms, sources, files = load(root, a.runs or [])
    stats = {f:analyze(items,arms,f,a.bootstrap,a.seed) for f in PARENTS if f!="map"}
    result = dict(summary=stats, sources=sources, files=files, bootstrap=a.bootstrap, seed=a.seed,
                  code=fo.digest(Path(__file__)), plan=fo.digest(PLAN), args=sys.argv[1:], outputs={})
    if a.out:
        a.out.mkdir()
        out = a.out/"items.jsonl"
        out.write_text("".join(json.dumps(item, allow_nan=False)+"\n" for item in items))
        result["outputs"][out.name] = fo.digest(out)
        path = a.out/"summary.json"
        path.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False)+"\n")
        print(path,fo.digest(path))
    else:
        print(json.dumps(result, allow_nan=False, sort_keys=True))


if __name__ == "__main__":
    main()
