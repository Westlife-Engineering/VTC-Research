"""Check product-level averages from the accepted per-pair margins.

Some historical inc_score versions summed the two sides instead of taking
their mean in product.csv only. Never modify the old file. Derive a checked,
parallel product table from the same cases, with provenance for both inputs.
"""
import argparse
from collections import defaultdict
import csv
import math
from pathlib import Path

from .config import digest
from .inc_account import table
from .runlog import write_json


def read(f):
    with f.open(newline="") as stream:
        return list(csv.DictReader(stream))


def close(a,b):
    return math.isclose(float(a), float(b), rel_tol=1e-11, abs_tol=1e-11)


def corrected(products, cases, main):
    by = defaultdict(dict)
    for item in cases:
        if not item.get("v"):
            continue
        key = (item["arm"],item["product"])
        v,n = float(item["v"]),float(item["n"])
        assert close((v+n)/2,item["C"]) and close(v-n,item["D"])
        assert item["pair_id"] not in by[key]
        by[key][item["pair_id"]] = v,n
    seen, output, totals = set(), [], defaultdict(list)
    same = doubled = True
    for item in products:
        key = item["arm"],item["product"]
        assert key in by and key not in seen
        seen.add(key)
        rows = list(by[key].values())
        size = len(rows)
        assert size==int(item["n"]) and size
        avg = math.fsum((v+n)/2 for v,n in rows)/size
        assert close(item["mean_D"],math.fsum(v-n for v,n in rows)/size)
        same &= close(item["mean_C"],avg)
        doubled &= close(item["mean_C"],2*avg)
        output.append(dict(item,mean_C=avg))
        totals[item["arm"]].extend(rows)
    assert by and set(by)==seen and (same or doubled)
    overall = [item for item in main if item.get("mean_C")]
    assert len(overall)==len(totals)==len(set(x["arm"] for x in overall))
    for item in overall:
        rows = totals[item["arm"]]
        assert len(rows)==int(item["n"])
        assert close(item["mean_D"],math.fsum(v-n for v,n in rows)/len(rows))
        assert close(item["mean_C"],math.fsum((v+n)/2 for v,n in rows)/len(rows))
    return ("checked" if same else "sum-to-mean"),output


def run(root,out):
    summaries = root/"summary"
    assert not out.exists() and out.parent.is_dir()
    results = {}
    excluded = []
    for path in sorted(summaries.glob("*/product.csv")):
        tag = path.parent.name
        with path.open(newline="") as stream:
            header = next(csv.reader(stream))
        if "mean_C" not in header:
            excluded.append(tag)
            continue
        assert {"arm","product","mean_C","mean_D","n"} <= set(header)
        files = [path,path.with_name("cases.csv"),path.with_name("main.csv")]
        verdict,data = corrected(*(read(f) for f in files))
        results[tag] = ({"inputs":{str(f):digest(f) for f in files},"verdict":verdict,
                         "rows":len(data)}, data)
    assert results
    out.mkdir()
    for tag,(row,records) in results.items():
        folder = out/tag
        folder.mkdir()
        target = folder/"product.csv"
        table(target,records)
        row["output_sha256"] = digest(target)
    write_json(out/"audit.json",dict(module=digest(__file__),root=str(root),excluded=excluded,
        definition="mean_C = mean((v+n)/2). Recomputed per product from per-pair margins. "
        "Checked cases C, D and overall mean_C, mean_D. Other fields left as read.",
        tables={k:v[0] for k,v in results.items()}))
    print(len(results), "tables",sum(len(v[1]) for v in results.values()),"rows",
          sum(r["rows"] for r,_ in results.values() if r["verdict"]=="sum-to-mean"),"revised")


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    run(**vars(parser.parse_args()))
