"""Verify the newly frozen discovery sample against the parent and export shard ID sets."""
from __future__ import annotations

from collections import Counter
import json
from .config import digest, run_dir, EXP
from .cohort import Sample, read_lines
from .inc_expand import hashed
from .inc_dispatch import initial
from .runlog import write_json,now
from pathlib import Path


def read(path):
    return json.loads(path.read_bytes())


def unique(rows,k):
    v=[row[k] for row in rows]
    assert len(v)==len(set(v))
    return set(v)


def check(root):
    cfg=initial(root)
    parent=Path(cfg["parent"])
    data=root/"dataset"
    old=parent/"data"
    a=read(data/"expansion.json")
    c=read(data/"expansion-candidates.lock")
    sample=Sample(data)
    qc=read(data/"data/qc.json")
    m=read(data/"data/manifest.json")
    assert a["parent"]==str(parent) and digest(old/"MANIFEST.sha256")==a["parent_sha256"]
    assert m["candidate_sha256"]==digest(data/"expansion-candidates.lock")==a["candidate_sha256"]
    assert qc["lock_sha256"]==digest(data/"expansion.json")==m["expansion_lock_sha256"]
    assert not qc["quarantine"]
    assert m["inputs"]==a["inputs"]==read(old/"manifest.json")["inputs"]
    pin=read(root/"provenance/expansion/source.json")
    # W calls the same independently pinned mapping "src"; X and Y used "source".
    assert ("source" in c) != ("src" in c)
    hashes = c["source"] if "source" in c else c["src"]
    assert hashes and all(v==pin["files"]["e002/"+k+".py"] for k,v in hashes.items())
    if "src" in c:
        assert {"inc_expand","inc_native","inc_cascade","inc_geom_fuse"} <= set(hashes)
        assert all(digest(EXP/("e002/"+k+".py"))==v for k,v in hashes.items())
        for name, expected in c["calibration"].items():
            assert digest(name)==expected
        for folder, expected in c["parent_chain"].items():
            assert digest(Path(folder)/"MANIFEST.sha256")==expected
    old_rows=read_lines(old/"items.jsonl")
    old_support=read_lines(old/"supports.jsonl")
    assert len(old_rows)==360
    assert a.get("history",[])==m.get("earlier_expansions",[])
    for spec in a.get("history",[]):
        previous=Path(spec["folder"])/"data"
        assert digest(previous/"MANIFEST.sha256")==spec["manifest"]
        records=read_lines(previous/"items.jsonl")
        assert len(records)==2*spec["pairs"]
        old_rows.extend(records)
    for field in ("group_id","object_id","view_id","image_sha256","rgb_sha256","resized_sha256"):
        unique(old_rows,field)
    rows=read_lines(data/"data/items.jsonl")
    support=read_lines(data/"data/supports.jsonl")
    assert {x["product"] for x in rows}==set(m["products"]["discovery"])
    assert {x["view_id"]:x["image_sha256"] for x in support}=={x["view_id"]:x["image_sha256"] for x in old_support}
    for k in ("group_id","object_id","view_id","image_sha256","rgb_sha256","resized_sha256"):
        assert not unique(rows,k) & {x[k] for x in old_rows+old_support}
    all_ids=unique(sample.pairs,"pair_id")
    row_by_view={v["view_id"]:v for v in rows}
    support_by_view={s["view_id"]:s for s in support}
    by_pair={v["pair_id"]:v for v in sample.pairs}
    cohorts, checked = {}, set()
    for batch, spec in a["cohorts"].items():
        ids=spec["pair_ids"]
        assert not set(ids)&checked and hashed(ids)==spec["pair_ids_sha256"]
        checked.update(ids)
        for pid in ids:
            pair=by_pair[pid]
            assert pair["batch"]==batch and set(pair["support"])=={"R1","R2"}
            for k,v in pair["support"].items():
                s=support_by_view[v]
                assert s["camera"]==pair["camera"] and s["label"]==k and s["product"]==pair["product"]
            for side in ("normal","visible"):
                item=row_by_view[pair[side]["view_id"]]
                assert item["pair_id"]==pid and item["role"]==side and item["camera"]==pair["camera"]
        questions=[q for q in sample.questions if q["pair_id"] in set(ids)]
        assert len(ids)==len(set(ids))==spec["pairs"] and len(unique(questions,"question_id"))==len(questions)
        cohorts[batch]=dict(**{k:v for k,v in spec.items() if k!="pair_ids"},by_kind=Counter(q["kind"] for q in questions),
                            by_product=Counter(by_pair[pid]["product"] for pid in ids))
        write_json(root/f"config/{batch}.json",ids)
    assert all_ids==checked and len(old_rows)==360+2*sum(s["pairs"] for s in a.get("history",[]))
    write_json(root/"config/all.json",[v["pair_id"] for v in sample.pairs])
    output=dict(utc=now(),run=root.name,metadata_name=m["run_id"],cohorts=cohorts,manifest=sample.manifest_sha256,
                parent_hash=a["parent_sha256"],history=a.get("history",[]),lock=qc["lock_sha256"],candidate=a["candidate_sha256"],
                n_comparisons=len(qc["comparisons"]),quarantine=qc["quarantine"],
                checks=["groups","views","screens","frozen controls","raw and resized bytes","questions","paired role","batches"],
                isolation=a["isolation"],counts=m["counts"], exposure=a["exposure"], code=digest(__file__))
    write_json(root/"acceptance/expansion.json",output)
    print(output["manifest"],output["counts"], "pair overlap",len(set(all_ids)&{i["pair_id"] for i in old_rows}))


if __name__=="__main__":
    check(run_dir())
