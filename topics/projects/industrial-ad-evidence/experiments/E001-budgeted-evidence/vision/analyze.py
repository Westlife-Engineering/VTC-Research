"""Score grid measurements. Fit maxima are exploratory cuts, never official calibration."""
import csv
import json
import numpy as np
from common import OUT, PRODUCTS, cutoff, metrics, paired, parent_file, product_rows, read_jsonl, save


def load_grid(run):
    rows = read_jsonl(parent_file(run, "predictions.jsonl"))
    cfg = json.loads(parent_file(run, "selection.json").read_text())
    product, side = cfg["settings"]["product"], cfg["settings"]["side"]
    split = product_rows(product, "manifest" if product in PRODUCTS else "extension")
    assert cfg["ids"] == {k:[r["id"] for r in v] for k,v in split.items()}
    paired(rows, split["fit"] + split["dev"])
    channels = json.loads(parent_file(run, "channels.json").read_text())
    maps = np.load(parent_file(run,"distances.npy"), allow_pickle=False)
    assert maps.shape == (len(rows),len(channels),(side//28)**2)
    assert np.isfinite(maps).all()
    return product,side,split,rows,channels,maps


def reduce(x,k):
    return np.partition(x, -k, axis=-1)[..., -k:].astype(float).mean(-1)


def score_grid(run):
    product, side, split, rows, channels, x = load_grid(run)
    y = np.array([r["label"] for r in split["dev"]], dtype=bool)
    tiny = np.array([r["tiny"] for r in split["dev"]], dtype=bool)
    n = len(split["fit"])
    table, alarms, vector = [], {}, {}
    def collect(name, z, k):
        m,b = metrics(z[n:],y,tiny,z[:n],alarms.get("lm"))
        differences = z[n:][y,None] - z[n:][~y]
        # Interpolate empirical ROC at the same FPR. No operational threshold implied.
        neg = z[n:][~y]
        point = cutoff(neg)
        frac = (.05*len(neg) - (neg>point).sum()) / (neg==point).sum()
        assert 0 <= frac <= 1
        hit = (z[n:]>point).astype(float) + frac * (z[n:]==point)
        m.update(roc05_micro=float(hit[tiny].mean()) if tiny.any() else None,
                 roc05_all=float(hit[y].mean()), pair_ties=int((differences==0).sum()))
        alarms[name] = b
        vector[name] = z
        table.append(dict(product=product, side=side, name=name, k=k, **m))
    if rows[0]["lm"] is not None:
        assert all(r["lm"]["k"] == (side//28)**2 for r in rows)
        collect("lm",np.array([r["lm"]["score"] for r in rows]),0)
    bins = {"max":1,"top2":2,"frac":max(1,round(x.shape[-1]/288)),"top1pct":max(1,round(x.shape[-1]/100))}
    agg = {k: reduce(x,k) for k in set(bins.values())}
    for name,k in bins.items():
        for i,key in enumerate(channels):
            collect(key+"."+name,agg[k][:,i],k)
    return table, vector, rows


def main():
    runs = json.loads((OUT/"config.json").read_text())["parent_run_ids"]
    index = {}
    data = []
    for run in runs:
        table, vec, rows = score_grid(run)
        product, side = table[0]["product"], table[0]["side"]
        assert str(side) not in index.setdefault(product, {})
        index[product][str(side)] = run
        save(f"scores-{product}-{side}.json", dict(ids=[r["id"] for r in rows],
                                                  scores={k:v.tolist() for k,v in vec.items()}))
        data.extend(table)
        print(product, side, "AUROC/tiny/FP @fit-max")
        print("  ".join(f"{d['name']} {d['auc']:.3f}/{d['micro']}/{d['fp']}" for d in table if
                        d["name"] == "lm" or d["name"].endswith(".near.top2")))
    with (OUT/"grid.csv").open("w") as f:
        fields = list(dict.fromkeys(k for r in data for k in r))
        writer = csv.DictWriter(f,fieldnames=fields)
        writer.writeheader()
        writer.writerows(data)
    save("summary.json", dict(index=index, rows=len(data), metric="raw score, tie-half AUROC, strict > fit 95th",
                              unit="one C1 per object", deployment=False))


if __name__=="__main__":
    main()
