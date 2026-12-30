"""D6.6. Immutable 28-row endpoints, high/low readers and an ordinal null.

The null moves only the four packed indices among different products.
Use one permutation of the dataset for every support, without matching on
questions, labels, outcomes, or either side's deviation values.
"""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

import torch

from .cohort import read_lines, view_key
from .config import digest
from .inc_rank import TAPS, agree
from .runlog import write_json
from .signals import topk_stable


def cycle(items):
    def key(value):
        return hashlib.sha256(("few-v1/"+value).encode()).hexdigest()
    order = sorted(items, key=lambda v:(key(items[v]["product"]),key(items[v]["resized_sha256"])))
    assert len(set(items[v]["resized_sha256"] for v in order))==len(order)
    assert len(order)%2==0
    shift = len(order)//2+11
    out = dict(zip(order,order[shift:]+order[:shift]))
    assert len(out)==len(set(out.values()))==len(order)
    for v,u in out.items():
        assert items[v]["product"]!=items[u]["product"] and items[v]["pair_id"]!=items[u]["pair_id"]
    return out


def partition(order):
    assert len(set(order))==len(order)==12 and min(order)>=0 and max(order)<576
    cells = sorted(order)
    high,low = [sorted(cells.index(i) for i in pick) for pick in (order[:4],order[-4:])]
    assert not set(high).intersection(low)
    return dict(cells=cells,high=high,low=low)


def run(root,support,out):
    assert not out.exists()
    x = (root/"dataset").is_dir()
    assert x or support=="R1"
    tag = "short" if x else "context"
    path = root/"summary"/tag/"audit.json"
    audit = json.loads(path.read_bytes())
    src = Path(audit["source"])
    data = src/"data"
    assert src==(root/"dataset" if x else root.parent/"20261229-gpu41-deep")
    assert digest(data/"MANIFEST.sha256")==audit["manifest"]
    for l in (data/"MANIFEST.sha256").read_text().splitlines():
        h,f = l.split("  ",1)
        assert digest(data/f)==h
    items = {i["view_id"]:i for i in read_lines(data/"items.jsonl")}
    pairs = {p["pair_id"]:p for p in read_lines(data/"pairs.jsonl")}
    donor = cycle(items)
    assert len(items)==len(pairs)*2==(720 if x else 360)
    parent = json.loads((root/'provenance/parent-cache.json').read_bytes()) if not x else {}
    rows,files = {},{}
    for view,it in items.items():
        cache = (root/"cache" if x else src)/("features" if support=="R1" else "features-r2")
        feature = cache/"qwen"/(view_key(view)+".pt")
        z = torch.load(feature,map_location="cpu",weights_only=True)
        assert z["view_id"]==view and z["support"]==support
        assert z["support_view_id"]==pairs[it["pair_id"]]["support"][support]
        assert tuple(z["taps"])==TAPS
        if x:
            assert z["manifest"]==audit["manifest"] and z["image"]==it["image_sha256"]
        else:
            assert parent[str(feature.relative_to(src))]==digest(feature)
        ranked = topk_stable(agree(z),12)
        rows[view] = dict(partition(ranked),feature=str(feature),feature_sha256=digest(feature),
                          donor=donor[view],questions={})
    for view,v in rows.items():
        v["blind"] = rows[v["donor"]]["high"]
    assert Counter(tuple(v["blind"]) for v in rows.values())==Counter(tuple(v["high"]) for v in rows.values())
    folder = root/"work"/("short01" if x else "mech07")
    label = "short"+support+"-" if x else "ctx-"
    variant = "base" if support=="R1" else "r2"
    total = 0
    for filename,evidence in audit["shards"].items():
        f = Path(filename)
        if f.parents[2]!=folder or not f.parents[1].name.startswith(label):
            continue
        assert digest(f)==evidence["sha256"]
        files[str(f)] = evidence["sha256"]
        source = read_lines(f)
        assert len(source)==evidence["rows"]
        for i,a in enumerate(source,1):
            if a["arm"]!="core12.pool":
                continue
            assert a["support"]==support and a["variant"]==variant and a["status"]=="passed"
            view = a["view_id"]
            z,sel,k = rows[view],a["selection"],a["kind"]
            assert sel["source_hash"]==z["feature_sha256"] and sel["source"]==z["feature"]
            assert sel["query_cells"]==z["cells"] and sel["ref_mode"]=="pool"
            assert a["question_id"]==view+"::"+k and k not in z["questions"]
            z["questions"][k] = dict(file=str(f),line=i,arm=a["arm"],variant=variant)
            total += 1
    expect = [(q["view_id"],q["kind"]) for q in read_lines(data/"questions.jsonl")
              if x or q["kind"]=="binary"]
    assert total==len(expect)==(2128 if x else 360)
    assert all(k in rows[v]["questions"] for v,k in expect)
    write_json(out,dict(source=str(src),manifest=audit["manifest"],support=support,rows=rows,
                        worker=digest(__file__),audit=digest(path),files=files))
    overlaps = Counter(len(set(v["high"]) & set(v["blind"])) for v in rows.values())
    print(out.name,len(rows),total,overlaps,digest(out))


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--support",choices=("R1","R2"),required=True)
    p.add_argument("--out",type=Path,required=True)
    run(**vars(p.parse_args()))
