"""C01 paired scoring. Development-only: cutoffs come from 16 disjoint fit normals."""
import json
import numpy as np
from scipy.stats import rankdata
from common import OUT, PRODUCTS, EXPAND, auc, cutoff, metrics, paired, parent_file, product_rows, read_jsonl, save


def read_runs():
    groups = {}
    for run in json.loads((OUT/"config.json").read_text())["parent_run_ids"]:
        ctrl = json.loads(parent_file(run, "protocol.json").read_text())
        product, source = ctrl["arms"]["product"], ctrl["arms"]["source"]
        by = product_rows(product, "manifest" if product in PRODUCTS else "extension", seed="C01/42")
        ref = [r["id"] for r in by["ref"]]
        assert ref == ctrl["reference_ids"]
        pred = read_jsonl(parent_file(run, "predictions.jsonl"))
        queries = [r for role in ("fit", "dev") for r in by[role][1:]+by[role][:1]]
        paired(pred, queries)
        index = {r["id"]:i for i,r in enumerate(pred)}
        donor = np.array([index[r["donor"]] for r in pred])
        assert np.array_equal(np.sort(donor), np.arange(len(pred)))
        for i,j in enumerate(donor):
            assert i != j and pred[i]["role"] == pred[j]["role"]
            assert all(pred[i][key] == pred[j][key] for key in ("product", "width", "height"))
            for k in [72, 192]:
                d = np.asarray(pred[i]["maps"][source])
                ix = np.sort(np.argsort(-d, kind="stable")[:k])
                assert np.array_equal(ix, pred[i]["indices"][str(k)])
            for name, read in pred[i]["results"].items():
                k = 576 if name == "full" else 72 if name.endswith("72") else 192
                assert read["k"] == k and read["first_length"] == read["text"] + k and read["text"] == 37
                assert read["yes"] - read["no"] == read["score"]
        if product in groups:
            prev, control = next(iter(groups[product].values()))[:2]
            assert ctrl["fixed"] == control["fixed"]
            for x,y in zip(prev, pred, strict=True):
                assert all(x[q] == y[q] for q in ("id", "donor", "maps"))
                for name in ("full", "uniform72", "uniform192", "mean72", "mean192"):
                    assert x["results"][name] == y["results"][name]
        assert source not in groups.setdefault(product,{})
        groups[product][source] = (pred, ctrl, queries, donor, len(by["fit"]))
    if set(groups) == set(PRODUCTS):
        assert all(set(g) == {"m","b16"} for g in groups.values())
    else:
        assert set(groups) == set(EXPAND) and all(set(g) == {"b16"} for g in groups.values())
    return groups


def null_compare(s, y, rng):
    rank = rankdata(s)
    n1, n0 = int(y.sum()), int((~y).sum())
    shuffled = np.argsort(rng.random((4096, len(s))), axis=1)[:, :n1]
    null = (rank[shuffled].sum(axis=1) - n1*(n1+1)/2)/(n1*n0)
    return dict(shuffle_lo=float(np.quantile(null, .025)), shuffle_hi=float(np.quantile(null, .975)),
                p2_exploratory=(1+int((abs(null-.5) >= abs(auc(s, y)-.5) - 1e-12).sum()))/(len(null)+1))


def evaluate(pred, ctrl, queries, donor, nfit):
    src = ctrl["arms"]["source"]
    labels = np.array([r["label"] for r in queries[nfit:]], dtype=bool)
    tiny = np.array([r["tiny"] for r in queries[nfit:]], dtype=bool)
    assert all(r["role"]=="fit" and not r["label"] for r in queries[:nfit])
    assert all(r["role"]=="dev" for r in queries[nfit:])
    scores = {k:np.array([r["results"][k]["score"] for r in pred]) for k in pred[0]["results"]}
    for k in ("72","192"):
        scores["fixed_donor"+k] = scores["fixed"+k][donor]
        for stat in ("compact", "density", "outer", "peak", "mass"):
            scores[stat+k] = np.array([r["direct"][src+k][stat] for r in pred])
    assert np.array_equal(scores["peak72"],scores["peak192"])
    # Request more tokens when the observed score is above the 75th fit-normal percentile.
    # This gate pays for the full tower and matching. No query sorting in this policy.
    risk = scores["peak72"]
    cut = np.sort(risk[:nfit])[(3*nfit-1)//4]
    high = risk > cut
    amounts = {}
    for rule,mask in [("gate", high), ("donor", high[donor]), ("reverse", ~high)]:
        k = np.where(mask,192,72)
        amounts[rule] = dict(mean=float(k[nfit:].mean()), high=int(mask[nfit:].sum()), n=len(labels))
        scores[rule+"_k"] = k
        for op in ("uniform","top","mean"):
            scores[rule+"_"+op] = np.where(mask, scores[op+"192"], scores[op+"72"])
        scores[rule+"_template"] = np.where(mask,ctrl["fixed"]["192"]["score"],ctrl["fixed"]["72"]["score"])
    assert amounts["gate"] == amounts["donor"]
    results = {}
    alerts = {}
    rng = np.random.default_rng(42)
    for key,s in scores.items():
        d, a = metrics(s[nfit:],labels,tiny,s[:nfit],alerts.get("full"))
        d.update(mean=float(s[nfit:].mean()), sd=float(s[nfit:].std()), unique=len(np.unique(s[nfit:])),
                 above_zero=int((s[nfit:] > 0).sum()))
        if key in ("fixed72","fixed192","gate_k"):
            d.update(null_compare(s[nfit:], labels, rng))
        alerts[key] = a
        results[key] = d
    assert "full" in alerts
    links = {}
    for base,other in [(f"{a}{k}",f"{b}{k}") for k in ("72","192")
                       for a,b in [("top","mis"),("top","reset"),("fixed","fixed_donor"),("uniform","top"),
                                   ("uniform","mean")]] + [("uniform72","uniform192"), ("top72","top192"),
                                                          ("donor_uniform","gate_uniform"),("donor_top","gate_top")]:
        before = alerts[base]
        for kind,after in [("own",alerts[other]),("frozen",scores[other][nfit:]>results[base]["cut"])]:
            changes = {k:dict(up=int((mask & ~before & after).sum()),down=int((mask & before & ~after).sum()))
                       for k,mask in [("tiny",tiny),("positive",labels),("normal",~labels)]}
            links[f"{base}->{other}/{kind}"] = changes
    raw = {name: vals.tolist() for name, vals in scores.items()}
    return dict(nfit=nfit, controls=ctrl["fixed"], gate_cut=float(cut), gate=amounts, arms=results, paired=links), raw


if __name__=="__main__":
    summary={}
    for prod,arms in read_runs().items():
        summary[prod]={}
        for src,values in arms.items():
            summary[prod][src], x = evaluate(*values)
            save(f"scores-{prod}-{src}.json", dict(ids=[r["id"] for r in values[0]], scores=x))
            print(prod, src, summary[prod][src]["gate"])
            for key in ["full","uniform72","mean72","top72","fixed72","uniform192","top192","mis192","fixed192",
                        "peak192","compact192","gate_k","gate_uniform","donor_uniform","gate_top","donor_top"]:
                z = summary[prod][src]["arms"][key]
                print(key,round(z["auc"],3),z["micro"],z["fp"],round(z["sd"],4))
    save("summary.json", summary)
