"""O4 wide. Semantic-order controls and conditional ranking by product and camera."""
import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
import sys

import numpy as np

from . import field_order as fo
from .control_score import digest, load_panels, read, semantic, stable
from .score import slices
from .score_io import check

DEVS = ("dev1", "dev2", "dev3a")
PANELS = tuple(n+s for n in DEVS for s in ("", "_rev"))
CHECKPOINT = {
    "m16": "4c75783e4585f2ddb1d8d6be546f4d1f5f5aad0252f2cf4e2d34ec08e23d9ac9",
    "m64": "53d29a818c858d73ebf65869d59555b2f2ccb7cfc112ae45cbe163bd2d9e2c8b",
    "p16": "b0d550de630296c78ba2059edbf364ec942c2411417a169fad6fe040749d9dc4",
    "p64": "f0fea9803dcc077e071e62515907f169abc8fc5afe29cf38c3235ddba4bc331d",
}
GRID = {f"o4q{k}_{code}": (k, code) for k in (16, 64) for code in CHECKPOINT}


def validate(c):
    ad = c["adapter"]
    check(ad in GRID, "unknown O4 arm")
    k, code = GRID[ad]
    check(c["k"] == k and c["ref_k"] == [16] and c["slots"] == [0] and c["taps"] == [16]
          and c["routes"] == ["wide"] and c["side"] == 448 and c["micro_eval"] == 1
          and c["arch"] == "m512" and c.get("feature") == ("map" if code[0] == "p" else None)
          and c.get("control", "aligned") == "aligned" and c["init_sha256"] == CHECKPOINT[code],
          "arm identity, weights or budget")
    check(tuple(c["panels"]) == PANELS and {Path(f).stem for f in c["manifests"]} == set(PANELS)
          and (c["start"], c["stop"], c["stride"]) == (0, None, 1), "O4 coverage")
    return ad


def contrasts():
    for ad, (k, code) in GRID.items():
        if code[0] == "p":
            yield "feature", ad, f"o4q{k}_m{code[1:]}"
        if code[1:] == "64":
            yield "train", ad, f"o4q{k}_{code[0]}16"
        if k == 64:
            yield "deploy", ad, f"o4q16_{code}"
            if code[1:] == "64":
                yield "both", ad, f"o4q16_{code[0]}16"


def inputs(root, dirs):
    from tokenizers import Tokenizer
    configs = [read(d/"config.json") for d in dirs]
    check(sorted(validate(c) for c in configs) == sorted(GRID), "missing or repeated O4 arm")
    files, runs, metadata = [], [], []
    panels = load_panels(root, PANELS, 1, files)
    token_hash = digest(fo.TOKENIZER)
    check(token_hash == read(root.parent/"provenance/model.json")["files"][str(fo.TOKENIZER)][0],
          "tokenizer mismatch")
    tok = Tokenizer.from_file(str(fo.TOKENIZER))
    shared, pred, locks = {}, defaultdict(dict), defaultdict(lambda: defaultdict(dict))
    # Shared reference signatures include both per-arm keys and cross-arm view IDs.
    locks[16]["reference"] = locks[64]["reference"] = {}
    for d, c in zip(dirs, configs):
        ad, k = c["adapter"], c["k"]
        lock = locks[k]
        run = fo.collect(d, panels, 1, tok, lock, pred, files)
        runs.append(dict(adapter=ad, **run))
        for key in ("model_revision", "dataset_revision", "env_hash", "precision", "attention",
                    "template_sha256", "seed"):
            stable(shared, key, run["protocol"][key], "shared protocol")
        weights = run["protocol"]["weights"]
        stable(shared, GRID[ad][1], weights, "loaded weights")
        metadata.append(dict(adapter=ad, route="wide", greedy_conflicts=0, weights=weights,
                             lengths=lock["budget"][ad+"/wide"]))
    return panels, {a: pred[a+"/wide"] for a in GRID}, dict(files=files, runs=runs, arms=metadata,
                                                            tokenizer=token_hash)


def aligned(panels, predictions, devs=DEVS):
    """Index by literal menu, independent of which prompt happened to be original."""
    rows, margins, alarms, invalid = [], [], [], []
    prompts, refs = {}, {}
    for name in devs:
        rev = fo.validate_menus(panels[name], panels[name+"_rev"])
        for v in panels[name]:
            r = rev[v["view_id"]]
            questions = [item["questions"]["vis"] for item in (v, r)]
            menu = {q["option_ids"]["A"]: q for q in questions}
            check(set(menu) == {"Yes", "No"}, "missing menu")
            for key, q in menu.items():
                stable(prompts, key, q["prompt"], "visibility prompt")
            cell = v["category"], v["camera"]
            stable(refs, cell, v["support_view_ids"], "support identity")
            rows.append(dict(panel=name, group=v["group_id"], product=cell[0], camera=cell[1],
                             support=v["support_view_ids"][0], visibility=v["visibility"],
                             tiny="tiny" in slices(v), first=questions[0]["option_ids"]["A"]))
            pairs = [[semantic(q, arm[q["question_id"]]) for q in (menu["Yes"], menu["No"])]
                     for arm in predictions.values()]
            margins.append([[val for _, val in p] for p in pairs])
            alarms.append([[ans == "Yes" for ans, _ in p] for p in pairs])
            invalid.append([[ans == "invalid" for ans, _ in p] for p in pairs])
    check(len({r["group"] for r in rows}) == len(rows), "repeated unit")
    return rows, np.asarray(margins), np.asarray(alarms, float), np.asarray(invalid, float)


def draws(labels, count, seed):
    _, ids = np.unique(labels, return_inverse=True)
    n = ids.max()+1
    sample = np.random.default_rng(seed).multinomial(n, np.full(n, 1/n), count)
    return np.vstack((np.ones(n), sample))[:, ids]


def mean(values, weights):
    den = weights.sum(1, keepdims=True)
    return (weights @ values) / np.where(den > 0, den, np.nan)


def cross(left, right, values):
    """Independent endpoint draws. values[i,j,a] scores pair i,j on arm a."""
    n, m, a = values.shape
    v = (left @ values.reshape(n, -1)).reshape(len(left), m, a)
    den = left.sum(1) * right.sum(1)
    return np.einsum("bma,bm->ba", v, right) / np.where(den > 0, den, np.nan)[:, None]


def matched(left, right, mask, values, product_draw):
    i, j = np.nonzero(mask)
    # A sampled product contributes its within-product pairs once per occurrence.
    w = left[:, i] if product_draw else left[:, i] * right[:, j]
    return mean(values[i, j], w)


def endpoints(left, right, mask, product_draw):
    if product_draw:
        return left * mask.sum(1), right * mask.sum(0)
    return left * (right @ mask.T), right * (left @ mask)


def auc(left, right, product, cell, d, product_draw):
    def rank(x):
        return (x > 0) + .5*(x == 0)
    values = rank(d.mean(-1))
    full = cross(left, right, values)
    within = matched(left, right, cell, values, product_draw)
    x, y = endpoints(left, right, cell, product_draw)
    remix = cross(x, y, values)
    return dict(all_auc=full, product_auc=matched(left, right, product, values, product_draw),
                cell_auc=within, remix_auc=remix, cell_minus_remix=within-remix, remix_minus_all=remix-full,
                cell_yes_A=matched(left, right, cell, rank(d[..., 0]), product_draw),
                cell_yes_B=matched(left, right, cell, rank(d[..., 1]), product_draw),
                cell_both_strict=matched(left, right, cell, (d > 0).all(-1), product_draw))


def repeat(left, right, cell, alarms1, alarms2, product_draw):
    """Same-menu joint alarms in different development panels, centered on matched marginals."""
    joint = (alarms1[:, None] * alarms2[None]).mean(-1)
    x, y = endpoints(left, right, cell, product_draw)
    obs = matched(left, right, cell, joint, product_draw)
    return dict(joint_alarm=obs, excess_joint_alarm=obs-cross(x, y, joint))


def coverage(rows, p, n):
    def key(k, idx):
        return np.asarray([rows[i][k] for i in idx])
    def same(k):
        return key(k, p)[:, None] == key(k, n)
    product = same("product")
    cell = product & same("camera")
    check(np.all(~cell | same("support")), "different support in same cell")
    ii, jj = np.nonzero(cell)
    meta = dict(left=len(p), right=len(n), all_pairs=len(p)*len(n), product_pairs=int(product.sum()),
                cell_pairs=len(ii), cell_left=len(set(ii)), cell_right=len(set(jj)),
                cell_products=len(set(key("product", p)[ii])), original_same=int((same("first") & cell).sum()))
    return product, cell, meta


def intervals(values, prefix):
    valid = np.isfinite(values[1:]).all(axis=1)
    bounds = np.percentile(values[1:][valid], [2.5, 97.5], axis=0) if valid.any() else [[None]*values.shape[1]]*2
    return [{prefix+"_lo": lo, prefix+"_hi": hi, prefix+"_valid": int(valid.sum())}
            for lo, hi in zip(*bounds)]


def tables(data, arms, pairs, count, seed, devs=DEVS):
    rows, margins, alarms, invalid = data
    tab = dict(arm=[], paired=[], coverage=[], views=[])
    ia, ib = ([arms.index(p[j]) for p in pairs] for j in (1, 2))

    def emit(info, unit, prod):
        for metric, x in unit.items():
            y = prod[metric]
            check(np.allclose(x[0], y[0], equal_nan=True), "resampling mismatch")
            for name, a, b in (("arm", x, y), ("paired", x[:, ia]-x[:, ib], y[:, ia]-y[:, ib])):
                if not a.shape[1]:
                    continue
                for i, (u, v) in enumerate(zip(intervals(a, "unit"), intervals(b, "product"))):
                    if name == "arm":
                        meta = dict(adapter=arms[i])
                    else:
                        family, ad, ref = pairs[i]
                        meta = dict(family=family, adapter=ad, base_adapter=ref)
                    value = a[0, i]
                    tab[name].append(dict(**info, metric=metric, **meta,
                                          **{("value" if name == "arm" else "delta"):
                                             None if not np.isfinite(value) else value}, **u, **v))

    def weights(idx, key, offset):
        return draws([rows[i][key] for i in idx], count, seed+offset)

    def select(dev, state):
        return [i for i, r in enumerate(rows) if r["panel"] == dev and
                (state == "negative" and r["visibility"] != "visible" or r["visibility"] == state
                 or r["visibility"] == "visible" and state == ("tiny" if r["tiny"] else "large"))]

    for i, row in enumerate(rows):
        for j, ad in enumerate(arms):
            tab["views"].append(dict(**row, adapter=ad, yes_A=margins[i, j, 0], yes_B=margins[i, j, 1],
                                     alarm_A=alarms[i, j, 0], alarm_B=alarms[i, j, 1],
                                     invalid=int(invalid[i, j].sum())))
    for d, dev in enumerate(devs):
        for state in ("visible", "tiny", "large", "normal", "invisible"):
            ix = select(dev, state)
            info = dict(panel=dev, left=state, right="")
            scores = dict(first_alarm=alarms[ix].mean(2), mean_alarm=(margins[ix].mean(2) > 0),
                          first_both_alarm=alarms[ix].all(2), first_invalid=invalid[ix].mean(2))
            w = [weights(ix, k, 3*d+t) for t, k in enumerate(("group", "product"))]
            emit(info, *[{k: mean(v, z) for k, v in scores.items()} for z in w])
        for state in ("normal", "invisible", "negative"):
            n = select(dev, state)
            for left in ("visible", "tiny", "large"):
                p = select(dev, left)
                product, cell, meta = coverage(rows, p, n)
                info = dict(panel=dev, left=left, right=state)
                tab["coverage"].append(dict(**info, **{k+"_n": v for k, v in meta.items()}))
                # Both semantic margins have the same weight after menu alignment.
                diff = margins[p, None] - margins[None, n]
                a = auc(weights(p, "group", 3*d), weights(n, "group", 3*d+1), product, cell, diff, False)
                w = weights(p+n, "product", 3*d+2)
                b = auc(w[:, :len(p)], w[:, len(p):], product, cell, diff, True)
                emit(info, a, b)
            if state == "negative":
                continue
            for second in devs[d+1:]:
                j = select(second, state)
                _, cell, meta = coverage(rows, n, j)
                info = dict(panel=dev+"+"+second, left=state, right=state)
                tab["coverage"].append(dict(**info, **{k+"_n": v for k, v in meta.items()}))
                a = repeat(weights(n, "group", 3*d), weights(j, "group", 3*d+1), cell,
                           alarms[n], alarms[j], False)
                w = weights(n+j, "product", 3*d+2)
                b = repeat(w[:, :len(n)], w[:, len(n):], cell, alarms[n], alarms[j], True)
                emit(info, a, b)
    return tab


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--runs", nargs="+", type=Path, required=True)
    cli.add_argument("--root", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--shot", type=int, choices=[1], default=1)
    cli.add_argument("--bootstrap", type=int, default=2000)
    cli.add_argument("--seed", type=int, default=20261228)
    args = cli.parse_args()
    check(args.bootstrap > 0 and args.seed >= 0, "bootstrap")
    panels, pred, meta = inputs(args.root, args.runs)
    data = aligned(panels, pred)
    report = tables(data, list(pred), list(contrasts()), args.bootstrap, args.seed)
    args.out.mkdir()
    outputs = {}
    for name, table in report.items():
        path = args.out / (name + ".csv")
        with path.open("x", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(table[0]), lineterminator="\n")
            w.writeheader()
            w.writerows(table)
        outputs[path.name] = digest(path)
    summary = dict(**meta, panel=dict(groups=len(data[0]), names=DEVS, orders=2, shot=1),
                   outputs=outputs, bootstrap=args.bootstrap, seed=args.seed, argv=sys.argv)
    with (args.out / "summary.json").open("x") as f:
        json.dump(summary, f, indent=2, allow_nan=False)


if __name__ == "__main__":
    main()
