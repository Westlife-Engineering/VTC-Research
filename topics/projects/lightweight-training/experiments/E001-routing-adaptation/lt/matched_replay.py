"""Exact B4 replay of chosen E001 controls between independent registered evaluations."""
import argparse
from functools import lru_cache
import gzip
import json

from .records import REGISTER, labels, read, digest

CASES = {
    "q0": [
        ("M1-16-map-0", "wide", "Q0-16-map", "wide"),
        ("R69-dev-1-e1_map", "lf", "Q0-64-map", "lf"),
        ("R69-dev-1-e1_map", "ub", "Q0-64-map", "ub"),
    ],
    "r5": [
        ("R69-dev-2-" + w, "wide", "R5-" + w + "-1", "fused_ab_2")
        for w in ("m512","e1_map")
    ] + [("R2-BA8", "wide", "R5-m512-2", "fused_ba_2")],
    "a2": [
        ("V0-m512", "wide", "A2-dev-original-96", "wide"),
        ("R69-dev-1-m512", "global", "A2-dev-original-96", "global"),
    ]
}


def _read_lines(path):
    with (gzip.open(path,"rt") if path.suffix==".gz" else path.open()) as stream:
        for line in stream:
            yield json.loads(line)


@lru_cache(maxsize=2)
def index(label, route):
    d=labels(label)[0]
    r=read(REGISTER/(d.name+".json"))
    assert r["status"]=="passed" and r["label"]==label
    assert r["evidence"][0]["sha256"]==digest(d/"evidence.json")
    ev=read(d/"evidence.json")
    for f in ("config.json","result.json","pred.jsonl","layouts.jsonl.gz"):
        assert digest(d/f)==ev[f]["sha256"]
    c=read(d/"config.json")
    res=read(d/"result.json")
    assert c["action"]=="eval" and c["fields"]==["vis","type","loc","binding"]
    assert c.get("micro_eval",4)==4 and route in c["routes"] and res["complete"]
    assert all(digest(p)==h for p,h in c["manifests"].items())
    meta={k:c[k] for k in ("side","model_revision","dataset_revision","fields","ref_k","slots")}
    layouts={}
    for x in _read_lines(d/"layouts.jsonl.gz"):
        if x["route"]!=route:
            continue
        blocks=[{k:v for k,v in b.items() if k!="meta"} for b in x["slots"]]
        assert x["id"] not in layouts
        layouts[x["id"]]=(x["view_id"],x["positions"],blocks)
    tx={}
    for x in _read_lines(d/"pred.jsonl"):
        if x["route"]!=route:
            continue
        assert x["run_id"]==d.name and x["adapter"]==c["adapter"]
        # R2-BA8 reverses the manifest order. R5 retains physical AB and renders BA.
        ids=x["support_view_ids"]
        if route=="fused_ba_2":
            ids=ids[::-1]
        if route.startswith("fused_"):
            assert x["physical_shot"]==2 and x["slot_kr"]==x["rendered_kr"]==x["kr"]==[8,8]
            assert x["rendered_weight"]==[8.,8.]
        key=x["view_id"],x["field"]
        assert key not in tx and layouts[x["layout_id"]][0]==x["view_id"]
        tx[key]=(x,ids,layouts[x["layout_id"]])
    assert len(layouts)==384 and len(tx)==1536 and len({v[0]["question_id"] for v in tx.values()})==1536
    return d.name,meta,res["weights"],tx


def audit(left,lr,right,rr):
    a,p,w,x=index(left,lr)
    b,q,y,z=index(right,rr)
    assert p==q and w==y and x.keys()==z.keys()
    fields=("group_id","object_id","view_id","field","length","option_order","target",
            "prompt_sha256","kq","kr","kextra","pred","first_id","logits")
    qid_changes=0
    for key,(u,ids,trace) in x.items():
        v,vs,tr=z[key]
        assert ids==vs, (key,"support")
        assert trace==tr, (key,"ordered inputs or positions")
        qid_changes+=int(u["question_id"]!=v["question_id"])
        for f in fields:
            assert u[f]==v[f], (key,f)
    if rr!="fused_ba_2":
        assert qid_changes==0
    return dict(left=a,left_route=lr,right=b,right_route=rr,n=len(x),
                exact=True,manifest_id_changes=qid_changes,weights=w)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("key",choices=list(CASES))
    args=parser.parse_args()
    for case in CASES[args.key]:
        print(json.dumps(audit(*case),sort_keys=True))


if __name__=="__main__":
    main()
