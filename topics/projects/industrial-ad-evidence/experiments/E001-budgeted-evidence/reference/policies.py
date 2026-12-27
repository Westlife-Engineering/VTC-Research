"""B03. Paired evaluation of routes without re-running any model."""
from hashlib import sha256
import json
import os
from pathlib import Path

import numpy as np


def read_run(root,run,asset):
    path = root/"runs"/run
    index = path/"artifacts.json"
    record = json.loads((Path(os.environ["IED_EXP"])/"results/runs"/(run+".json")).read_text())
    assert record["status"]=="passed" and record["artifact_uri"]==str(path)
    assert sha256(index.read_bytes()).hexdigest() == next(
        entry["sha256"] for entry in record["evidence"] if entry["uri"]==str(index))
    assert record["samples"]["sha256"] == sha256((root/"roles"/"manifest.jsonl").read_bytes()).hexdigest()
    raw = (path/asset).read_bytes()
    assert sha256(raw).hexdigest() == json.loads(index.read_bytes())[asset]["sha256"]
    if asset.endswith(".jsonl"):
        return list(map(json.loads,raw.splitlines()))
    return json.loads(raw)


def trial(first, second, labels, tiny, name):
    n = 16
    def scale(values):
        low,median,high = np.percentile(values[:n],[25,50,75])
        assert high>low
        return (values-median)/(high-low)
    a,b = scale(first),scale(second)
    base = a[n:]>a[:n].max()
    cat = dict(normal=~labels,all=labels,tiny=tiny)
    def count(mask):
        return {k:int((mask&v).sum()) for k,v in cat.items()}
    def evaluate(s):
        x,y = s[:n],s[n:]
        pred = y>x.max()
        dif = y[labels,None]-y[~labels]
        return dict(auc=float(((dif>0)+0.5*(dif==0)).mean()), alarms=count(pred),
                    added=count(pred&~base),removed=count(~pred&base),
                    second_largest=count(y>np.sort(x)[-2]))
    mid = (a>0)&(a<=a[:n].max())
    actions = dict(stop=np.zeros_like(mid),full=np.ones_like(mid),
                   uncertain=mid,low=a<=0,high=a>a[:n].max())
    summary,raw = {},{}
    for route,mask in actions.items():
        rng = np.random.default_rng(4203)
        for method,extra in [("replace",b),("blend",(a+b)/2)]:
            if route=="stop" and method=="blend":
                continue
            s = np.where(mask,extra,a)
            stats = evaluate(s)
            stats["called"] = count(mask[n:])
            stats["calls"] = int(mask[n:].sum())
            key = f"{name}-{route}-{method}"
            raw[key] = dict(score=s.tolist(),call=mask.tolist())
            if route not in {"stop","full"}:
                # Preserve number of extra calls separately in each phase.
                draws = []
                for _ in range(256):
                    perm = np.r_[rng.permutation(mask[:n]),rng.permutation(mask[n:])]
                    draws.append(evaluate(np.where(perm,extra,a)))
                stats["shuffle"] = {k:float(np.mean([d["alarms"][k] for d in draws])) for k in cat}
                stats["shuffle_auc"] = float(np.mean([d["auc"] for d in draws]))
            summary[key] = stats
    return summary,raw


def analyze(root, product, parents, manifest, out):
    ids = {name:parents[f"B{batch}-{name}-{product}"] for batch,names in
           [("01",["m","b"]),("02",["verify","search"])] for name in names}
    records = {k:read_run(root,run,"predictions.jsonl") for k,run in ids.items()}
    order = [r["id"] for r in records["search"]]
    assert len(order)==len(set(order))==59 and set(order)==set(manifest)
    for key,rows in records.items():
        if key in ["m","b"]:
            rows[:] = rows[-1:]+rows[:-1]  # B01 closes circular mismatch by writing first item last
        assert [r["id"] for r in rows]==(order[16:] if key in ["m","b"] else order)
        for r in rows:
            meta = manifest[r["id"]]
            assert meta["product"]==product and (r["label"],r["tiny"])==(meta["label"],meta["tiny"])
            if "role" in r:
                assert r["role"]==meta["role"]
    assert [manifest[k]["role"] for k in order]==["fit"]*16+["dev"]*43
    def col(run,key):
        return np.array([r["scores"][key] for r in records[run]])
    repeat = {}
    for name,arm,source in [("m","b_mm","b_search"),("b","b_bb","b_search"),
                            ("b","b_b","b_stop"),("b","lm_ring","lm_ring"),
                            ("b","lm_stop","lm_stop"),("b","lm_swap1","lm_shuffle")]:
        branch = "verify" if arm.startswith("lm") else "search"
        repeat[arm] = float(abs(col(name,source)-col(branch,arm)[16:]).max())
    assert max(repeat.values())<1e-5
    labels = np.array([manifest[k]["label"] for k in order[16:]],dtype=bool)
    tiny = np.array([manifest[k]["tiny"] for k in order[16:]],dtype=bool)
    summary, raw = {},{}
    for a in ["b_stop","z_stop"]:
        for b in ["b_bm","z_mm","lm_stop","lm_ring","lm_ringlocal"]:
            metrics,samples = trial(col("search",a),col("search" if b[0]!="l" else "verify",b),
                                    labels,tiny,a+"-"+b)
            summary.update(metrics)
            raw.update(samples)
    (out/(product+".json")).write_text(json.dumps(dict(ids=order,routes=raw),allow_nan=False))
    return dict(parents=ids,repeated_max_delta=repeat,routes=summary)


def main():
    root,out = Path(os.environ["IED_ROOT"]),Path(os.environ["IED_OUT"])
    parents = {read_run(root,run,"config.json")["tag"]:run for run in
               json.loads((out/"config.json").read_bytes())["parent_run_ids"]
               if json.loads((root/"runs"/run/"config.json").read_bytes())["tag"].startswith(("B01-","B02-"))}
    assert len(parents)==8
    manifest = [r for r in map(json.loads,(root/"roles"/"manifest.jsonl").read_text().splitlines())
                if r["role"] in {"fit","dev"}]
    summary = {p:analyze(root,p,parents,{r["id"]:r for r in manifest if r["product"]==p},out)
               for p in ["bottle_cap","usb_adaptor"]}
    (out/"summary.json").write_text(json.dumps(summary,allow_nan=False))
    print({k:v["repeated_max_delta"] for k,v in summary.items()})


if __name__=="__main__":
    main()
