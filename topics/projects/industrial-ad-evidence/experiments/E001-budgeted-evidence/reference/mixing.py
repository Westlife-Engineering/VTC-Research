"""B08. Examine B06 averaging under the same FPR, counts and threshold drift."""
import json
import numpy as np

import common


def metrics(values, labels, tiny, threshold):
    got = values>threshold
    return dict(tp=int((got&labels).sum()),fp=int((got&~labels).sum()),
                micro=int((got&tiny).sum()),auc=common.auc(values,labels))


def evaluate(raw,route):
    first,second = (np.array([r[route]["scores"][kind] for r in raw]) for kind in ["stop","full"])
    n=16
    labels=np.array([r["label"] for r in raw[n:]],bool)
    tiny=np.array([r["tiny"] for r in raw[n:]],bool)
    trigger=np.array([r[route]["continue_to_merger"] for r in raw],bool)
    assert np.array_equal(trigger,(first>0)&(first<=max(first[:n])))
    assert len({(r["product"],r["role"]) for r in raw})==2
    blended=(first+second)/2
    def report(v):
        s=v[n:]
        return {k:metrics(s,labels,tiny,t) for k,t in
                dict(fit=max(v[:n]),second=sorted(v[:n])[-2],dev=common.cutoff(s[~labels])).items()}
    trials=dict(first=first,second=second,full=blended,mean=np.where(trigger,blended,first),
                level=first+trigger*np.median((blended-first)[:n][trigger[:n]]))
    results={k:report(s) for k,s in trials.items()}
    rng=np.random.default_rng(4708)
    permuted=[]
    for _ in range(512):
        calls=np.r_[rng.permutation(trigger[:n]),rng.permutation(trigger[n:])]
        permuted.append(report(np.where(calls,blended,first)))
    results["random"]={key:{metric:float(np.mean([d[key][metric] for d in permuted]))
                             for metric in ["tp","fp","micro","auc"]}
                       for key in ["fit","second","dev"]}
    return dict(arms=results,samples=permuted)


def main():
    summary={}
    for run in json.loads((common.OUT/"config.json").read_bytes())["parent_run_ids"]:
        raw=json.loads(common.parent_file(run,"predictions.json").read_bytes())
        product=raw[0]["product"]
        assert product in common.EXPAND and product not in summary
        groups=common.product_rows(product,"extension")
        common.paired(raw,groups["fit"]+groups["dev"])
        data={}
        for route in ["I","II"]:
            result=evaluate(raw,route)
            data[route]=result["arms"]
            common.save(product+"-"+route+".json",result["samples"])
        summary[product]=data
    assert set(summary)==set(common.EXPAND)
    common.save("summary.json",summary)


if __name__=="__main__":
    main()
