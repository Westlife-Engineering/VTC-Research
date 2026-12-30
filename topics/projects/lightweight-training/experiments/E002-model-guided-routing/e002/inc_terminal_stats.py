"""M9. Paired product uncertainty for subtracting each final write and its rotations."""
import argparse
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path
import shlex
import sys

import numpy as np

from . import inc_camera_stats as camera, inc_stats as stats, inc_terminal_angle as angle
from .config import digest
from .inc_account import table
from .inc_cascade import X_MANIFEST
from .inc_fuse import require
from .inc_parent import auc
from .runlog import write_json

DRAWS, SEED = 4000, 42
MODELS, SUPPORTS = ("ad", "qwen"), ("R1", "R2")
MIXED = {"R1": (276, 773), "R2": (267, 766)}
IDENTITY = ("pair_id", "batch", "product", "camera", "bin", "code")
QUESTIONS = tuple(s+"_"+k for s in ("V", "N") for k in ("binary", "type", "location"))
RANK = ("h31", "selected31", "h32", "selected32")
CORRECT = (*QUESTIONS, "V_joint", "N_joint", "both_binary")
EVENTS = (*CORRECT, "N_yes", "rank",
          "hit10", "fp10", "hit5", "fp5")
QUALITY = ("yes_gap", "hit10", "within_auc", "hit5")
PRIMARY = ("loss", "net", "angle_net")
COMPONENTS = ("J", "A", "F")


def check_case(z):
    """Reject a missing trial silently converted to a wrong answer or a zero rank."""
    require(all(z[k] for k in IDENTITY), "case identity")
    mixed, selected = int(z["n_mixed"]), int(z["n_selected"])
    require(0 <= selected <= min(12, mixed) and mixed <= 576, "cell counts")
    for key in RANK:
        count = mixed if key.startswith("h") else selected
        present = count > 0 and (key.endswith("31") or z["arm"] in angle.NATURAL)
        require(bool(z[key]) == present and (not present or -1 <= float(z[key]) <= 1), "rank mask")
    v, n = float(z["v"]), float(z["n"])
    require(np.isfinite([v, n]).all() and v-n == float(z["D"]) and (v+n)/2 == float(z["C"])
            and int(v > n) == int(z["rank"]), "margin identity")
    for key in QUESTIONS:
        truth, pred = z[key+"_truth"], z[key+"_pred"]
        if key.endswith("binary"):
            require(truth == ("Yes" if key[0] == "V" else "No") and pred in ("Yes", "No", ""),
                    "binary labels")
        if truth:
            require(z[key] == str(int(pred == truth)) and
                    all(z[key+"_"+t] in ("0", "1") for t in ("tie", "library_changed")), "score")
        else:
            require(not z[key] and not pred and not z[key+"_tie"] and not z[key+"_library_changed"],
                    "missing trial")
    for k, a, b in (("both_binary", "V_binary", "N_binary"), ("V_joint", "V_type", "V_location"),
                    ("N_joint", "N_type", "N_location")):
        require(z[k] == (str(int(z[a])*int(z[b])) if z[a] and z[b] else ""), "joint mask")


def load(stream, model, support, index, selected):
    """Scan one model/support at a time. Share masks, ground truth and item order across scans."""
    data = {a: {} for a in angle.ARMS}
    reader = csv.DictReader(stream)
    require(len(set(reader.fieldnames)) == len(reader.fieldnames), "duplicate header")
    for z in reader:
        require(z["model"] in MODELS and z["support"] in SUPPORTS and z["arm"] in data, "case key")
        if (z["model"], z["support"]) != (model, support):
            continue
        a, i = z["arm"], z["pair_id"]
        require(i not in data[a] and None not in z and None not in z.values(), "duplicate/malformed case")
        check_case(z)
        item = tuple(z[k] for k in (*IDENTITY, "n_mixed", *(q+"_truth" for q in QUESTIONS)))
        require(index.setdefault(i, item) == item and
                selected.setdefault((support, i), z["n_selected"]) == z["n_selected"], "cohort drift")
        data[a][i] = z
    require(len(index) == 360 and all(rows.keys() == index.keys() for rows in data.values()), "coverage")
    ids = sorted(index)
    rows = {a: [group[i] for i in ids] for a, group in data.items()}
    base = rows["a"]
    for q in QUESTIONS:
        require(sum(bool(z[q]) for z in base) == (328 if q == "V_location" else 360), "X trial count")
    require(all(z[k] == ref[k] for group in rows.values() for z, ref in zip(group, base, strict=True)
                for k in RANK[:2]), "H31 changed")
    blocks = Counter((z["product"], z["batch"], z["camera"]) for z in base)
    require(len(blocks) == 180 and set(blocks.values()) == {2} and
            len({z["product"] for z in base}) == 18 and len({z["batch"] for z in base}) == 2
            and len({z["camera"] for z in base}) == 5, "unbalanced X")
    for k, expected in (("n_mixed", (355, 2067)), ("n_selected", MIXED[support])):
        counts = [int(z[k]) for z in base]
        require((sum(x > 0 for x in counts), sum(counts)) == expected, "M7 footprint")
    return rows


def measure(rows, g, batch, tiny, w):
    """Return per-pair events and corresponding draws. Refit both gates in every draw."""
    def column(k):
        return np.array([float(z[k]) if z[k] else np.nan for z in rows])
    v, n = column("v"), column("n")
    x = {k: column(k) for k in (*CORRECT, "D", "C", "rank", *RANK)}
    x["N_yes"] = np.array([z["N_binary_pred"] == "Yes" for z in rows], float)
    x["yes_gap"] = x["V_binary"] - x["N_yes"]
    limits = camera.thresholds(n, g, batch, w)
    rates, flags = camera.gates(n, v, g, batch, w, limits)
    for key in rates:
        x[key] = flags[key]
    for k in ("V_binary", "V_type", "V_location", "D"):
        x["tiny_"+k] = np.where(tiny, x[k], np.nan)
    if tiny.any():
        small, _ = camera.gates(n[tiny], v[tiny], g[tiny], batch[tiny], w, limits)
        for k in ("hit10", "hit5"):
            rates["tiny_"+k] = small[k]
            x["tiny_"+k] = np.where(tiny, x[k], np.nan)
    # Each visible member contributes its win probability over its product's normal images.
    p = np.empty(len(g))
    for j in range(w.shape[1]):
        mask = g == j
        diff = v[mask, None] - n[mask]
        p[mask] = ((diff > 0) + .5*(diff == 0)).mean(1)
        require(np.isclose(p[mask].mean(), auc(v[mask], n[mask])), "product AUROC")
    x["within_auc"] = p
    estimates = {}
    for k, values in x.items():
        count = int(np.isfinite(values).sum())
        if count:
            draws = rates[k] if k in rates else stats.weighted(values, g, w)
            require(np.isclose(draws[0], np.nanmean(values)), "point estimate")
            estimates[k] = (draws, count)
    return x, estimates


def subtract(left, right, scale=1.):
    require(left.keys() == right.keys(), "metric mismatch")
    require(all(left[k][1] == right[k][1] for k in left), "denominator mismatch")
    return {k: ((v-right[k][0])*scale, n) for k, (v, n) in left.items()}


def average(rows):
    return {k: (np.mean([r[k][0] for r in rows], axis=0), n) for k, (_, n) in rows[0].items()}


def effects(arms):
    # Take direct paired differences first so equal arms subtract to exactly zero.
    net = {}
    base = arms["a"]
    for k in ("h", "selected"):
        x, n = base[k+"32"]
        yield "a", "H32-H31", {k+"32": (x-base[k+"31"][0], n)}
    for c in COMPONENTS:
        slots = [c+str(j) for j in range(4)]
        natural = [{k: v for k, v in arms[a].items() if k not in RANK[:2]} for a in ["a", *slots]]
        angles = [subtract(arms[a+"-"], arms[a+"+"], .5) for a in slots]
        for prefix, direct, controls in (
                ("", subtract(natural[0], natural[1]), [subtract(natural[0], z) for z in natural[2:]]),
                ("angle_", angles[0], angles[1:])):
            yield c, prefix+"loss", direct
            yield c, prefix+"wrong", average(controls)
            differences = [subtract(direct, z) for z in controls]
            for j, d in enumerate(differences, 1):
                yield c, prefix+"net"+str(j), d
            net[c, prefix] = average(differences)
            yield c, prefix+"net", net[c, prefix]
    for prefix in ("", "angle_"):
        yield "A-F", prefix+"net", subtract(net["A", prefix], net["F", prefix])


def intervals(values, **head):
    for key, (v, n) in values.items():
        lo, hi = np.nanquantile(v[1:], (.025, .975))
        yield dict(head, metric=key, n=n, value=float(v[0]), lo=float(lo), hi=float(hi),
                   draws=int(np.isfinite(v[1:]).sum()))


def decision(contrasts, model, gates):
    """All requirements replicate across supports. The 2 pp endpoint must be the same one."""
    rows = {(z["support"], z["component"], z["effect"], z["metric"]): z for z in contrasts
            if z["model"] == model}
    result = []
    dose = all(gates[s] for s in SUPPORTS)
    for c in COMPONENTS:
        def both(e, k, field="lo", limit=0.):
            return all(rows[s, c, e, k][field] > limit for s in SUPPORTS)
        d = {e: both(e, "D") for e in PRIMARY}
        quality = [k for k in QUALITY if both("loss", k, "value", .02-1e-12)]
        rank = {e: both(e, "selected32") for e in ("loss", "net")}
        passed = dose and all(d.values()) and bool(quality)
        result.append(dict(model=model, component=c, dose=int(dose), **{"D_"+k: int(v) for k, v in d.items()},
                           quality=",".join(quality), passed=int(passed),
                           passed_without_hit5=int(passed and any(k != "hit5" for k in quality)),
                           **{"rank_"+k: int(v) for k, v in rank.items()},
                           auxiliary=int(passed and all(rank.values()))))
    priority = [rows[s, "A-F", e, "D"] for s in SUPPORTS for e in ("net", "angle_net")]
    sign = int(all(x["lo"] > 0 for x in priority))-int(all(x["hi"] < 0 for x in priority))
    ok = all(z["passed"] for z in result[1:]) and sign != 0
    result.append(dict(model=model, component="A-F", dose=int(dose), passed=int(ok), sign=sign,
                       priority=("A" if sign > 0 else "F") if ok else ""))
    return result


def answers(rows, **head):
    for q in QUESTIONS:
        usable = [z for z in rows if z[q]]
        yield dict(head, question=q, n=len(usable), correct=sum(int(z[q]) for z in usable),
                   invalid=sum(not z[q+"_pred"] for z in usable),
                   tie=sum(int(z[q+"_tie"]) for z in usable),
                   library_changed=sum(int(z[q+"_library_changed"]) for z in usable))


def changes(active, base, **head):
    for k in (*EVENTS, "tiny_hit10", "tiny_hit5"):
        y, x = active[k], base[k]
        usable = np.isfinite(x)
        require(np.array_equal(usable, np.isfinite(y)), "event mask")
        yield dict(head, metric=k, n=int(usable.sum()), before=int(x[usable].sum()), after=int(y[usable].sum()),
                   added=int((y > x).sum()), lost=int((y < x).sum()))


def detail(out, rows, points, **head):
    """Trace actual flips and counterexamples without copying answer text."""
    groups = defaultdict(list)
    for i, z in enumerate(rows):
        for axis in ("product", "camera", "batch"):
            groups[axis, z[axis]].append(i)
        groups["product_camera", z["product"]+"/"+z["camera"]].append(i)
        if z["bin"] == "tiny":
            groups["bin", "tiny"].append(i)
        groups["selected", str(int(int(z["n_selected"]) > 0))].append(i)
    base = points["a"]
    for c in COMPONENTS:
        active = points[c+"0"]
        key = dict(head, component=c)
        for i, z in enumerate(rows):
            changed = {k: int(active[k][i]-base[k][i]) if np.isfinite(base[k][i]) else None for k in EVENTS}
            if any(changed.values()):
                out["flips"].append(dict(key, **{k: z[k] for k in IDENTITY}, **changed,
                                         D_delta=active["D"][i]-base["D"][i]))
        metric = ("D", "yes_gap", "within_auc", "h32", "selected32", *EVENTS)
        loss = {k: base[k]-active[k] for k in metric}
        net = {k: np.mean([points[c+str(j)][k]-active[k] for j in (1, 2, 3)], axis=0)
               for k in ("D", "yes_gap", "h32", "selected32")}
        def angle_loss(j):
            a = c+str(j)
            return (points[a+"-"]["D"]-points[a+"+"]["D"])*.5
        net["angle_D"] = angle_loss(0)-np.mean([angle_loss(j) for j in (1, 2, 3)], axis=0)
        # Separate the two denominators before interpreting the auxiliary-target screen.
        # A nonzero marginal effect on each need not concern the same individual.
        for name, answer, change in (("loss", loss["D"], loss["selected32"]),
                                     ("net", net["D"], net["selected32"]),
                                     ("angle_net", net["angle_D"], net["selected32"])):
            valid = np.isfinite(change)
            dr = (change > 1e-12).astype(int)-(change < -1e-12).astype(int)
            da = (answer > 1e-12).astype(int)-(answer < -1e-12).astype(int)
            for r in (-1, 0, 1, None):
                take = ~valid if r is None else valid & (dr == r)
                out["joint"].append(dict(key, effect=name, rank="absent" if r is None else str(r),
                    n=int(take.sum()), improved=int((da[take]<0).sum()), unchanged=int((da[take]==0).sum()),
                    harmed=int((da[take]>0).sum()), D_loss=float(answer[take].mean()) if take.any() else None))
        for (axis, level), take in groups.items():
            d = dict(key, axis=axis, level=level, n=len(take))
            for name, cols in (("loss", loss), ("net", net)):
                for k, x in cols.items():
                    values = x[take]
                    valid = np.isfinite(values)
                    d[name+"_"+k] = values[valid].mean() if valid.any() else None
                    if not np.isfinite(x).all():
                        d["n_"+k] = int(valid.sum())
            out["strata"].append(d)


def summarize(rows, model, support, w, out):
    head = dict(model=model, support=support)
    base = rows["a"]
    _, g = np.unique([z["product"] for z in base], return_inverse=True)
    batch = np.array([z["batch"] for z in base])
    tiny = np.array([z["bin"] == "tiny" for z in base])
    require(tiny.any(), "missing tiny stratum")
    points, arms = {}, {}
    for a in angle.ARMS:
        points[a], arms[a] = measure(rows[a], g, batch, tiny, w)
        if a != "a":
            for k in RANK[:2]:
                del arms[a][k]
        out["arms"].extend(intervals(arms[a], **head, arm=a))
        out["answers"].extend(answers(rows[a], **head, arm=a))
        if a != "a":
            out["changes"].extend(changes(points[a], points["a"], **head, arm=a, reference="a"))
    for c in COMPONENTS:
        for j in (1, 2, 3):
            a, b = c+"0", c+str(j)
            out["changes"].extend(changes(points[a], points[b], **head, arm=a, reference=b))
        for j in range(4):
            a = c+str(j)
            out["changes"].extend(changes(points[a+"+"], points[a+"-"], **head, arm=a+"+", reference=a+"-"))
    detail(out, base, points, **head)
    compare = {("a", "baseline"): arms["a"]}
    for c, e, values in effects(arms):
        out["contrasts"].extend(intervals(values, **head, component=c, effect=e))
        if e in PRIMARY:
            compare[c, e] = values
    return {pair: {k: v for k, v in values.items() if k not in ("D", "C", "tiny_D")}
            for pair, values in compare.items()}


def analyze(path, gates, draws=DRAWS):
    require(set(gates) == set(MODELS) and all(set(z) == set(SUPPORTS) and
            all(type(v) is bool for v in z.values()) for z in gates.values()), "angle gates")
    index, selected, out = {}, {}, defaultdict(list)
    w = stats.bootstrap(18, draws, SEED)
    for s in SUPPORTS:
        compare = {}
        for model in MODELS:
            with path.open(newline="") as stream:
                rows = load(stream, model, s, index, selected)
            compare[model] = summarize(rows, model, s, w, out)
            del rows
        for (c, e), ad in compare["ad"].items():
            delta = subtract(ad, compare["qwen"][c, e])
            out["cross"].extend(intervals(delta, support=s, component=c, effect=e))
    for model in MODELS:
        out["decision"].extend(decision(out["contrasts"], model, gates[model]))
    return out


def run(root, out):
    require(__debug__ and not out.exists() and out == root/"summary/terminal-stats", "fresh M9 output only")
    folder = root/"summary/terminal"
    audit, path = folder/"audit.json", folder/"cases.csv"
    proof = {str(p): digest(p) for p in (audit, path)}
    meta = json.loads(audit.read_bytes())
    require(meta["manifest"] == X_MANIFEST and meta["n"] == 360 and
            meta["sha"][path.name] == proof[str(path)], "source audit")
    result = analyze(path, meta["gates"])
    require(all(digest(p) == proof[str(p)] for p in (audit, path)), "input changed")
    out.mkdir()
    for k, rows in result.items():
        if rows:
            table(out/(k+".csv"), rows)
    write_json(out/"audit.json", dict(command=shlex.join(sys.orig_argv), manifest=X_MANIFEST, inputs=proof,
        modules={str(p): digest(p) for p in (__file__, camera.__file__, stats.__file__, angle.__file__)},
        sha={p.name: digest(p) for p in sorted(out.glob("*.csv"))}, gates=meta["gates"], n=360,
        draws=DRAWS, seed=SEED, decision=result["decision"],
        inference="Exploratory paired percentile 95% intervals. Resample 18 products with replacement. "
                  "One vote per eligible pair. Refit each arm's m thresholds within batch on other products' "
                  "normals in every draw, strict >. Tiny hits use all calibration donors. Rates are fractions.",
        arms="V_binary is first-token Yes. N_yes counts normal Yes only. yes_gap = V_binary - N_yes. "
             "Invalid trials count as wrong. Absent questions omitted. within_auc pools batches per product. "
             "h and selected are within-cell wins V minus N on V coordinates, averaged within each item. "
             "H31 is invariant. H32-H31 is descriptive. Angular arms have no H32 intervention.",
        contrasts="loss = a - true. wrong = mean(a - rotated). net = loss - wrong. net1/2/3 subtract one "
                  "wrong loss each. angle_ uses (minus - plus)/2 as the loss for each slot. A-F compares net "
                  "losses. cross is AD minus Qwen, matched units only. Angle contrasts require the dose gates.",
        decisions="Both supports must clear the angular gate and the lower D bound for loss, net, angle_net. "
                  "Require the same quality metric to lose >=.02 on loss in both. Auxiliary also requires "
                  "positive lower bounds for selected32 loss and net. A-F requires both branches to pass and "
                  "both D net comparisons to exclude zero with the same sign across both supports.",
        detail="changes are counts from reference to arm. flips records true minus a on changed pairs only. "
               "Added N_yes or fp is harm. Strata are descriptive paired losses. within_auc in a stratum "
               "still compares each V with every normal of its product. Size bins describe V."))
    print(out, {k: len(v) for k, v in result.items()}, result["decision"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    run(args.root.resolve(), args.out.resolve())
