"""B06. Fixed score readback, compare marginal vs policy cutoffs."""
import json
import numpy as np

import common


def diagnose(rows, route):
    def fetch(k):
        return np.array([r[route]["scores"][k] for r in rows])
    a,b = fetch("stop"),fetch("full")
    call = np.array([r[route]["continue_to_merger"] for r in rows])
    assert np.array_equal(fetch("uncertain"),np.where(call,b,a))
    n = 16
    y = np.array([r["label"] for r in rows[n:]],bool)
    m = np.array([r["tiny"] for r in rows[n:]],bool)
    ta,tb = common.cutoff(a[:n]),common.cutoff(b[:n])
    tu = common.cutoff(fetch("uncertain")[:n])
    assert np.array_equal(call,(a>0)&(a<=ta))
    paths = {k:fetch(k) for k in ("stop","full","uncertain","gate_positive","gate_negative")}
    paths["margins"] = np.where(call,b-tb,a-ta)
    paths["mean"] = np.where(call,(a+b)/2,a)
    result = dict(thresholds=[ta,tb,tu],calls=int(call[n:].sum()))
    for experiment in ["fit","same_dev"]:
        base = None
        arm = {}
        for name,scores in paths.items():
            fit = scores[:n] if experiment=="fit" else scores[n:][~y]
            stats, pred = common.metrics(scores[n:],y,m,fit,base)
            arm[name]=stats
            if name=="stop":
                base=pred
        result[experiment]=arm
    # Two frozen branch thresholds, with no final policy refit.
    branch = paths["margins"][n:]>0
    first = a[n:]>ta
    assert np.array_equal(branch,first | (call[n:] & (b[n:]>tb)))
    result["preserve"] = dict(tp=int((branch&y).sum()),fp=int((branch&~y).sum()),
                              micro=int((branch&m).sum()))
    return result


def main():
    summary={}
    for run_id in json.loads((common.OUT/"config.json").read_bytes())["parent_run_ids"]:
        raw = json.loads(common.parent_file(run_id,"predictions.json").read_bytes())
        product = raw[0]["product"]
        assert product in common.EXPAND and product not in summary
        groups = common.product_rows(product,"extension")
        common.paired(raw,groups["fit"]+groups["dev"])
        summary[product] = {k:diagnose(raw,k) for k in ["I","II"]}
    assert set(summary)==set(common.EXPAND)
    common.save("summary.json",summary)


if __name__=="__main__":
    main()
