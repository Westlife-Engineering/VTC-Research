"""C4. Discrimination of two specific options on reciprocal S10 edges, one task per call.

All rates are fractions. Main estimates weight edges equally. Each side's
truth is first in its own score contrast, even on the normal image, whose
correct *answer* is NONE. The caller checks the complete S10 edge inventory.
"""
from collections import defaultdict
from itertools import product
from numbers import Integral

import numpy as np

from .inc_fuse import require
from .inc_fuse_stats import SUPPORTS, bootstrap

MODELS = ("ad", "qwen")
MENUS = ("base", "shift")
ARMS = ("a", "t", "rt", "p", "rp")
TERMS = (*ARMS, "T", "P", "E")
MARGINS = {"V_m", "N_m", "F", "V_other", "N_other", "F_other"}


def design(groups, edges, scores, actual, meta):
    shape = (2, 2, len(edges), 2, 2, len(ARMS), 2)
    require(scores.shape[:-1] == shape and scores.shape[-1] in (5, 9)
            and scores.dtype == np.float64 and np.isfinite(scores).all(), "C4 scores")
    c = scores.shape[-1]-1
    require(actual.shape == shape and actual.dtype.kind == "i"
            and np.all((actual >= -1) & (actual <= c)), "C4 answers")
    labels, semantics, indices = {}, {}, {}
    for group, members in groups.items():
        require(len(members) == 4, "four items per product-camera")
        for i, a in members.items():
            z = meta[i]
            require(i not in labels and group == (z["product"], z["camera"]), "group identity")
            labels[i] = a
            item = z["code" if c == 8 else "quadrant"]
            if c == 4 and item == "":
                require(a is None, "missing location")
            else:
                require(isinstance(a, Integral) and not isinstance(a, bool) and 0 <= a < c
                        and semantics.setdefault(a, item) == item and indices.setdefault(item, a) == a,
                        "semantic label")
    require(labels.keys() == meta.keys() and len(set(edges)) == len(edges), "ID coverage or duplicate edge")
    keep = []
    for k, (i, j) in enumerate(edges):
        x, y = meta[i], meta[j]
        require(i < j and None not in (labels[i], labels[j]) and min(x["n_t"], y["n_t"]) > 0
                and (x["product"], x["camera"]) == (y["product"], y["camera"]), "invalid edge")
        if labels[i] != labels[j]:
            keep.append(k)
    require(keep, "no different-label edges")
    selected = [edges[k] for k in keep]
    truth = np.array([[labels[i], labels[j]] for i, j in selected])
    rows = [(meta[i], meta[j]) for i, j in selected]
    masks = dict(all=np.ones(len(rows), bool),
                 no_qs=np.array(["QS" not in (x["code"], y["code"]) for x, y in rows]),
                 same_windows=np.array([x["n_t"] == y["n_t"] for x, y in rows]),
                 same_bin=np.array([x["bin"] == y["bin"] for x, y in rows]))
    name, field = ("same_quadrant", "quadrant") if c == 8 else ("same_type", "code")
    masks[name] = np.array([x[field] == y[field] != "" for x, y in rows])
    masks[name+"_bin"] = masks[name] & masks["same_bin"]
    return keep, selected, truth, masks


def endpoints(scores, actual, truth):
    """Return [edge, direction, menu, arm] arrays. Never decide wins on an average."""
    a = truth[:, :, None, None, None, None]
    b = a[:, ::-1]
    margins = np.take_along_axis(scores, a, axis=-1) - scores[..., :-1]
    v, n = margins[..., 0, :], margins[..., 1, :]
    f = v-n
    out = {}
    for name, values in (("V", v), ("N", n), ("F", f)):
        m = np.take_along_axis(values, b[..., 0], axis=-1)[..., 0]
        out["F" if name == "F" else name+"_m"] = m
        out["W" if name == "F" else name+"_win"] = (1+np.sign(m))/2
        out[name+"_tie"] = m == 0
        # The true-vs-true difference is zero. Exclude it and NONE.
        out[name+"_other"] = values.sum(-1)/(values.shape[-1]-1)
        out[name+"_first"] = (values > 0).sum(-1) == values.shape[-1]-1
    out.update(V_correct=actual[..., 0] == a[..., 0, 0], N_correct=actual[..., 1] == scores.shape[-1]-1,
               V_invalid=actual[..., 0] == -1, N_invalid=actual[..., 1] == -1)
    return out


def terms(x):
    """Real endpoints and the three contrasts, computed before averaging."""
    a, t, rt, p, rp = np.moveaxis(x.astype(float, copy=False), -1, 0)
    return np.stack((a, t, rt, p, rp, rt-t, rp-p, (rt-t)-(rp-p)), -1)


def evidence(tabs, header, x, answers, edges, truth, meta, masks):
    """Changes count edge-end-menu opportunities, including invalid answers as wrong.

    'added' is out of before_wrong, 'lost' out of before. Neither is a
    unique-workpiece count. A difference of differences is not an answer change.
    """
    for k, edge in enumerate(edges):
        for d, u in product(range(2), range(2)):
            i, j = edge[d], edge[1-d]
            head = dict(header, pair_id=i, other_id=j, **meta[i], menu=MENUS[u],
                        target=int(truth[k, d]), other=int(truth[k, 1-d]))
            for r, arm in enumerate(ARMS):
                v, n = answers[k, d, u, r]
                tabs["examples"].append(dict(head, arm=arm, V_answer=int(v), N_answer=int(n),
                    **{name: float(z[k, d, u, r]) for name, z in x.items()}))
    for name, mask in masks.items():
        if not mask.any():
            continue
        for metric in ("V_correct", "N_correct"):
            z = x[metric][mask]
            for term, ref, arm in (("T", 1, 2), ("P", 3, 4), *((ARMS[r]+"-a", 0, r) for r in range(1, 5))):
                for u, menu in enumerate((*MENUS, "both")):
                    values = z if menu == "both" else z[:, :, u]
                    before, after = values[..., ref], values[..., arm]
                    tabs["changes"].append(dict(header, stratum=name, metric=metric, menu=menu, term=term,
                        reference=ARMS[ref], arm=ARMS[arm], n=before.size, before=int(before.sum()),
                        before_wrong=int((~before).sum()), after=int(after.sum()),
                        added=int((~before & after).sum()), lost=int((before & ~after).sum())))


def columns(tabs, scores, actual, keep, edges, truth, meta, masks):
    """Units remain directed until the separate edge and workpiece reductions."""
    cols = {}
    for m, model in enumerate(MODELS):
        for s, support in enumerate(SUPPORTS):
            answers = actual[m, s, keep]
            x = endpoints(scores[m, s, keep], answers, truth)
            evidence(tabs, dict(model=model, support=support), x, answers, edges, truth, meta, masks)
            values = {k: terms(v).mean(axis=2) for k, v in x.items()}
            for u, menu in enumerate(MENUS):
                values["W_"+menu] = terms(x["W"][:, :, u])
            # This is an edge event at each arm. Both members inherit the event.
            for metric, passed in (("W", x["F"] > 0), ("V_correct", x["V_correct"]),
                                   ("N_correct", x["N_correct"])):
                both = terms(passed.all(axis=(1, 2)))
                values["both_"+metric] = np.broadcast_to(both[:, None], values["W"].shape)
            for metric, z in values.items():
                for r, term in enumerate(TERMS):
                    cols[model, support, term, metric] = z[..., r]
    for (model, s, t, k), v in list(cols.items()):
        if model == "ad" and k not in MARGINS:
            cols["ad-qwen", s, t, k] = v-cols["qwen", s, t, k]
    values = np.stack(list(cols.values()), axis=-1)
    require(np.isfinite(values).all(), "nonfinite contrast")
    return list(cols), values


def workpieces(tabs, labels, values, edges, meta):
    ids = sorted({i for e in edges for i in e})
    pos = {i: j for j, i in enumerate(ids)}
    ix = [pos[i] for e in edges for i in e]
    degree = np.bincount(ix)
    means = np.zeros((len(ids), len(labels)))
    np.add.at(means, ix, values.reshape(len(ix), -1))
    means /= degree[:, None]
    fields = defaultdict(dict)
    for j, (m, s, t, k) in enumerate(labels):
        if m in MODELS and t in ("a", "T", "P", "E"):
            fields[m, s, t][k] = j
    for b, i in enumerate(ids):
        for (m, s, t), mapping in fields.items():
            tabs["pairs"].append(dict(model=m, support=s, term=t, pair_id=i, **meta[i], degree=int(degree[b]),
                **{k: float(means[b, j]) for k, j in mapping.items()}))
    return ids, means


def estimates(tabs, labels, values, owners, products, weights, stratum):
    """Use one shared product draw matrix, omitting draws with no eligible data."""
    counts = np.bincount(owners, minlength=len(products))
    totals = np.zeros((len(products), len(labels)))
    np.add.at(totals, owners, values)
    den = counts
    if stratum == "pair_product_equal":
        totals /= np.maximum(counts[:, None], 1)
        den = (counts > 0).astype(int)
    size = weights @ den
    w = weights[size > 0].astype(float)
    info = dict(stratum=stratum, n=len(values), products=int((counts > 0).sum()), draws=len(w)-1)
    for start in range(0, len(labels), 128):
        samples = (w @ totals[:, start:start+128])/size[size > 0, None]
        bounds = np.quantile(samples[1:], (.025, .975), axis=0) if len(w) > 1 else None
        for j, (m, s, t, k) in enumerate(labels[start:start+128]):
            head = dict(model=m, support=s, term=t, metric=k)
            lo, hi = map(float, bounds[:, j]) if bounds is not None else (None, None)
            tabs["main"].append(dict(head, **info, value=float(samples[0, j]), lo=lo, hi=hi))
            if stratum == "all" and t in ("a", "T", "P", "E"):
                v = totals[:, start+j]
                total = v.sum()
                for b, p in enumerate(products):
                    n = int(counts[b])
                    rest = len(values)-n
                    tabs["product"].append(dict(head, product=p, n=n, value=float(v[b]/n) if n else None,
                        omitted_n=rest, omitted_value=float((total-v[b])/rest) if rest else None))


def decisions(main, permutation, draws, seed):
    """Check the independent permutation path against the same observed W statistic."""
    cells = {(z["model"], z["support"], z["term"], z["metric"]): z for z in main if z["stratum"] == "all"}
    ps = {}
    for row in permutation:
        key = row["model"], row["support"]
        ref = cells.get((*key, "E", "W"))
        require(ref and key not in ps and row["n"] == ref["n"] and row["value"] == ref["value"]
                and row["p"] is not None and 0 < row["p"] <= 1, "permutation mismatch")
        if "ge" in row:
            require(row["requested_draws"] == draws and row["seed"] == seed
                    and 0 < row["draws"] <= draws and 0 <= row["ge"] <= row["draws"]
                    and row["p"] == (row["ge"]+1)/(row["draws"]+1), "permutation tail")
        ps[key] = row["p"]
    require(ps.keys() == set(product(MODELS, SUPPORTS)), "permutation coverage")

    def minimum(model, t, metric, field="lo"):
        return min(cells[model, s, t, metric][field] for s in SUPPORTS)

    rows = []
    for m in MODELS:
        checks = dict(E_W_size=minimum(m, "E", "W", "value") >= .05, E_W_lower=minimum(m, "E", "W") > 0,
                      T_W_lower=minimum(m, "T", "W") > 0, T_F_lower=minimum(m, "T", "F") > 0,
                      E_F_lower=minimum(m, "E", "F") > 0, E_V_m_point=minimum(m, "E", "V_m", "value") > 0,
                      E_base_point=minimum(m, "E", "W_base", "value") > 0,
                      E_shift_point=minimum(m, "E", "W_shift", "value") > 0,
                      upper_tail=max(ps[m, s] for s in SUPPORTS) <= .05)
        practical = dict(E_V_size=minimum(m, "E", "V_correct", "value") >= .02,
                         E_V_lower=minimum(m, "E", "V_correct") > 0,
                         T_V_point=minimum(m, "T", "V_correct", "value") > 0,
                         T_N_floor=minimum(m, "T", "N_correct", "value") >= -.02)
        cross = {t+"_W_diff_lower": minimum("ad-qwen", t, "W") > 0 for t in ("T", "E")}
        rows.append(dict(model=m, main=int(all(checks.values())), practical=int(all(practical.values())),
                         ad_stronger=int(all(cross.values())),
                         **{k: int(v) for k, v in {**checks, **practical, **cross}.items()}))
    return rows


def summarize(groups, edges, scores, actual, meta, permutation, *, draws=4000, seed=42):
    """Inputs use model, support, edge, direction, menu, arm, V/N, semantic class (NONE last).

    actual omits the class axis, -1 is invalid. The sensitivity row n counts
    distinct workpieces. Other main rows count eligible undirected edges.
    """
    keep, selected, truth, masks = design(groups, edges, scores, actual, meta)
    tabs = defaultdict(list)
    labels, values = columns(tabs, scores, actual, keep, selected, truth, meta, masks)
    ids, means = workpieces(tabs, labels, values, selected, meta)
    products = sorted({z["product"] for z in meta.values()})
    owners = {i: products.index(z["product"]) for i, z in meta.items()}
    weights = bootstrap(len(products), draws, seed)
    edge_owner = np.array([owners[i] for i, _ in selected])
    edge_values = values.mean(axis=1)
    for name, mask in masks.items():
        if mask.any():
            estimates(tabs, labels, edge_values[mask], edge_owner[mask], products, weights, name)
    estimates(tabs, labels, means, [owners[i] for i in ids], products, weights, "pair_product_equal")
    tabs["decision"] = decisions(tabs["main"], permutation, draws, seed)
    return dict(tabs)
