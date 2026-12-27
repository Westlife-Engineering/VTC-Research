"""B09. Is a second, deeper proposal necessary?"""
import json
import numpy as np
import common


def evaluate(rows):
    label=np.array([r["label"] for r in rows[16:]],bool)
    tiny=np.array([r["tiny"] for r in rows[16:]],bool)
    b,z,bm=[np.array([r[route]["scores"][arm] for r in rows]) for route,arm in
            [("I","stop"),("II","stop"),("II","full")]]
    mask=np.array([r["II"]["continue_to_merger"] for r in rows])
    assert np.array_equal(mask,(z>0)&(z<=z[:16].max()))
    scores=dict(cheap=np.where(mask,(b+z)/2,z),deep=np.where(mask,(bm+z)/2,z),
                cheap_all=(b+z)/2,deep_all=(bm+z)/2,b=b,z=z)
    def evaluate_phase(use_dev):
        result={}
        base=None
        for arm,s in scores.items():
            ref=s[16:][~label] if use_dev else s[:16]
            result[arm],alarm=common.metrics(s[16:],label,tiny,ref,base)
            if arm=="cheap":
                base=alarm
        return result
    raw={k:s.tolist() for k,s in scores.items()}
    raw["id"]=[r["id"] for r in rows]
    return dict(fit=evaluate_phase(False),dev=evaluate_phase(True)),raw


def main():
    summary={}
    for run in json.loads((common.OUT/"config.json").read_bytes())["parent_run_ids"]:
        rows=json.loads(common.parent_file(run,"predictions.json").read_bytes())
        p=rows[0]["product"]
        assert p in common.EXPAND and p not in summary
        groups=common.product_rows(p,"extension")
        common.paired(rows,groups["fit"]+groups["dev"])
        summary[p],raw=evaluate(rows)
        common.save(p+".json",raw)
    assert set(summary)==set(common.EXPAND)
    common.save("summary.json",summary)


if __name__=="__main__":
    main()
