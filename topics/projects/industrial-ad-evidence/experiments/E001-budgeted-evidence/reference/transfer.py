"""B04. Preselected policies for four expansion products and P0 controls."""
import argparse
import json

import numpy as np
import torch

import common
from reference.pilot import fields, heatmap, sync_time
from reference.follow import search
from reference.policies import trial
from roles.data import load_rgb

ROUTES = {"I": ("b_stop","z_mm"), "II": ("z_stop","b_bm")}


def compare(records, expected):
    common.paired(records,expected)
    assert [r["role"] for r in records]==["fit"]*16+["dev"]*(len(records)-16)
    y = np.array([r["label"] for r in records[16:]],bool)
    tiny = np.array([r["tiny"] for r in records[16:]],bool)
    result = {}
    for key,(first,second) in ROUTES.items():
        a,b = [np.array([r["scores"][k] for r in records]) for k in (first,second)]
        metrics,data = trial(a,b,y,tiny,key)
        low,med,high = np.percentile(a[:16],[25,50,75])
        s = (a-med)/(high-low)
        called = (a>med)&(a<=a[:16].max())
        assert called.tolist()==data[key+"-uncertain-replace"]["call"]
        assert {r["width"] for r in expected}=={1024} and {r["height"] for r in expected}=={1024}
        paths = {act:np.asarray(data[key+"-"+act+"-replace"]["score"])
                 for act in ["stop","full","uncertain"]}
        paths.update(gate_positive=s+called,gate_negative=s-called,gate_only=called.astype(float))
        summary,base = {},None
        for arm,v in paths.items():
            summary[arm],pred = common.metrics(v[16:],y,tiny,v[:16],base)
            if arm=="stop":
                base=pred
            assert np.isfinite(v).all()
        result[key] = dict(metrics=summary,random=metrics[key+"-uncertain-replace"])
        for i,record in enumerate(records):
            record[key]=dict(continue_to_merger=bool(called[i]),scores={k:float(v[i]) for k,v in paths.items()})
    return result


@torch.inference_mode()
def run(product):
    from engine import Engine
    rows = common.product_rows(product,"extension")
    start = sync_time()
    engine = Engine()
    def encode(row):
        common.expired()
        return fields(engine.prepare(load_rgb(row),672,(16,)))
    support = [encode(r) for r in rows["ref"]]
    bank = {k:torch.stack([s[k] for s in support]) for k in ("m","b")}
    setup = sync_time()
    records = []
    with (common.OUT/"raw.jsonl").open("x") as stream:
        for role in ["fit","dev"]:
            data = []
            for row in rows[role]:
                q = encode(row)
                heat = {k:heatmap(q[k],bank[k]) for k in q}
                record = {key:row[key] for key in ["id","label","tiny","role","product"]}
                data.append(dict(heat=heat,record=record))
            if role=="fit":
                fit_heat = np.stack([r["heat"]["b"].cpu().numpy() for r in data])
                assert len(fit_heat)==16
            search(data,fit_heat,role=="fit")
            for item in data:
                rec = item["record"]
                rec["scores"] = {k:rec["scores"][k] for pair in ROUTES.values() for k in pair}
                rec["regions"] = {k:rec["regions"][k] for k in ["mm","bm"]}
                stream.write(json.dumps(rec,allow_nan=False)+"\n")
                records.append(rec)
            stream.flush()
            print(product,role,len(data),sync_time()-setup)
    end = sync_time()
    summary = compare(records,rows["fit"]+rows["dev"])
    common.save("predictions.json",records)
    common.save("summary.json",dict(product=product,reference_ids=[r["id"] for r in rows["ref"]],
                                    routes=summary, setup_s=setup-start, batch_s=end-setup,
                                    allocated=torch.cuda.max_memory_allocated()))


def reanalyze(parents):
    summary = {}
    for run_id in parents:
        rows = common.read_jsonl(common.parent_file(run_id,"predictions.jsonl"))
        params = json.loads(common.parent_file(run_id,"summary.json").read_bytes())["config"]
        assert params["test"]=="search"
        product=params["product"]
        assert product in common.PRODUCTS and product not in summary
        expected = common.product_rows(product)
        targets = {r["id"]:r for role in ["fit","dev"] for r in expected[role]}
        assert set(targets)=={r["id"] for r in rows}
        summary[product]=compare(rows,[targets[r["id"]] for r in rows])
        common.save(product+".json",rows)
    assert set(summary)==set(common.PRODUCTS)
    common.save("summary.json", summary)


if __name__=="__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--product",choices=common.EXPAND)
    args = ap.parse_args()
    if args.product:
        run(args.product)
    else:
        reanalyze(json.loads((common.OUT/"config.json").read_bytes())["parent_run_ids"])
