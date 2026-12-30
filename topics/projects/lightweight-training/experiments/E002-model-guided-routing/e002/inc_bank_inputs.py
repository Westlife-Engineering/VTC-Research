"""Locked X origins for J9. Selection is always R2, even on a0 and aa."""
from collections import defaultdict
import csv
import json
from pathlib import Path

import torch

from . import inc_few_readers as few
from .cohort import view_key
from .config import digest
from .extract import TAPS
from .inc_source_swap import allocation as j5, read, require
from .inc_source_swap_check import verify_map
from .runlog import tensor_digest

AUDIT = "e59eb894c34d9a5589fb6f0776d9ff5a19ffdb04e8ef2b864b5f06a6f692d3e9"
SOURCES = dict(c="00", d="01", e="10", f="11", a="r1")
ARMS = tuple(a+"0" for a in SOURCES) + tuple(a+b for a in "cdef" for b in "cdef") + ("ac","ca","aa")
BANK = "bank.all"
BASE = few.BASE
PARENTS = {"c0":BASE, "cc":BANK}
READERS = list(range(12))


def allocation(sample):
    donors = j5(sample.pairs)
    verify_map(sample, donors)
    out = {}
    for pid, assignment in donors.items():
        row = {a:assignment[b] for a,b in SOURCES.items()}
        objects = {a:tuple(sample.support_rows[r][k] for k in ("group_id","object_id")) for a,r in row.items()}
        require(len(set(row.values()))==5 and objects["c"]==objects["d"] and objects["e"]==objects["f"]
                and all(objects["a"][i]!=objects["c"][i] for i in (0,1)), "J5 entity mismatch")
        out[pid] = row
    return out


def prior(sample):
    """Resolve both raw diagonal answers and a library of 180 independent donor fingerprints.

    R1 records certify donor pools and prefixes only. Never borrow their
    outcomes for a question whose selector used R2.
    """
    root = sample.run.parent
    path = root/"summary/few/audit.json"
    require(digest(path)==AUDIT, "D6.7 audit changed")
    audit = read(path)
    require(audit["source"]==str(sample.run) and audit["manifest"]==sample.manifest_sha256==few.X_MANIFEST
            and audit["n"]==len(sample.pairs)==360 and audit["banks"]==180, "D6.7 cohort")
    indices = {}
    for sup in ("R1","R2"):
        file = root/f"config/few-v2-{sup}.json"
        require(audit["indices"][sup]==dict(path=str(file),sha256=digest(file)), "D6.7 index")
        index = read(file)
        few.verify_index(index,sample,sample.run,sup)
        indices[sup] = index
    questions = {q["question_id"]:q for q in sample.questions if q["kind"]=="binary"}
    pairs = {p["pair_id"]:p for p in sample.pairs}
    csv_file = path.with_name("questions.csv")
    require(digest(csv_file)==audit["sha"][csv_file.name], "D6.7 locators changed")
    requested = defaultdict(dict)
    with csv_file.open() as stream:
        for rec in csv.DictReader(stream):
            qid,arm,sup = rec["question_id"],rec["arm"],rec["support"]
            if qid not in questions or arm not in (BASE,BANK):
                continue
            number = int(rec["line"])
            group = requested[rec["file"]]
            require(number>0 and number not in group, "duplicate locator")
            group[number] = sup,arm,qid
    found, refs = {}, {}
    for name, wanted in requested.items():
        src = Path(name)
        sha = digest(src)
        require(src.resolve()==src and src.parents[3]==root/"work", "untrusted parent path")
        with src.open("rb") as f:
            for number,line in enumerate(f,1):
                if number not in wanted:
                    continue
                key = sup,arm,qid = wanted[number]
                q, row = questions[qid], json.loads(line)
                rid = pairs[q["pair_id"]]["support"][sup]
                entry = indices[sup]["rows"][q["view_id"]]
                s = row["selection"]
                require(key not in found and row["status"]=="passed" and row["key"]==[arm,few.VARIANT[sup],qid]
                        and row["support"]==s["support"]==sup and row["arm"]==arm and row["variant"]==few.VARIANT[sup]
                        and row["asked_id"]==qid and row["answer"]["decode_ok"] and s["support_view_id"]==rid
                        and all(row[k]==q[k] for k in ("pair_id","role","kind","view_id","question_id"))
                        and s["source_hash"]==entry["feature_sha256"] and s["source"]==entry["feature"]
                        and s["query_cells"]==entry["cells"], "wrong D6.7 record")
                proof = refs.setdefault(rid,{})
                pool = s["row_hashes"][0]
                require(proof.setdefault("pool",pool)==pool, "unstable normal pool")
                if arm==BANK:
                    shard = audit["shards"][name]
                    require(shard["sha256"]==sha and shard["meta"]==row["fingerprint"], "D6.7 bank shard")
                    tr = row["few"]
                    sig = dict(full_hash=tr["full_hash"],prefix_sha256=tr["prefix_sha256"])
                    require(proof.setdefault("bank",sig)==sig and tr["offsets"]==READERS, "unstable bank")
                else:
                    require(indices[sup]["files"][name]==sha and entry["questions"]["binary"]==
                            dict(file=name,line=number,arm=arm,variant=few.VARIANT[sup]), "D6.7 short shard")
                found[key] = row,dict(path=name,line=number,sha256=sha,key=row["key"],fingerprint=row["fingerprint"])
    require(len(questions)==720 and len(found)==2880 and refs.keys()==sample.support_rows.keys()
            and len({r["pool"] for r in refs.values()})==len({r["bank"]["full_hash"] for r in refs.values()})==180,
            "incomplete or duplicate parent endpoints")
    for sup in indices:
        for qid in questions:
            left,right = (found[sup,arm,qid][0] for arm in (BASE,BANK))
            require(left["input"]==right["input"] and all(right["selection"][k]==v for k,v in left["selection"].items()
                    if k not in ("query_stats","reference_stats")), "parent endpoints disagree")
    return found,refs,indices["R2"]["rows"]


def selector(sample, item, proof, entry, device):
    """Read only the original R2 feature file. Never regenerate a missing cache."""
    view = item["view_id"]
    file = sample.run.parent/"cache/features-r2/qwen"/(view_key(view)+".pt")
    require(str(file)==entry["feature"] and digest(file)==proof["file"]==entry["feature_sha256"], "R2 file")
    x = torch.load(file, map_location=device, weights_only=True)
    require(x["manifest"]==sample.manifest_sha256 and x["view_id"]==proof["view"]==view
            and x["support"]=="R2" and x["support_view_id"]==proof["support"]
            and x["pixels_sha256"]==proof["pixels"] and x["image"]==item["image_sha256"]
            and x["ref_z"]==proof["ref_z"] and tuple(x["taps"])==TAPS and x["z"].shape==(576,3584)
            and x["z"].dtype==torch.bfloat16 and torch.isfinite(x["z"]).all(), "bad R2 selector")
    few.groups(few.agree(x),entry)
    cells = torch.tensor(entry["cells"],device=device)
    return x["z"].index_select(0,cells),cells


def selection(base, arm, donors, refs, refhash, pixels, query):
    """Immutable query and anchors from the R2 endpoint plus both actual donor IDs."""
    a,b = arm
    rid = donors[a]
    bank = donors.get(b)
    old = base["selection"]
    require(arm in ARMS and old["support_view_id"]==donors["c"]==query["support"], "selector source")
    s = {k:v for k,v in old.items() if k not in ("query_stats","reference_stats")}
    return dict(s, selector_id=donors["c"], selector_support="R2", query_pixels=query["pixels"],
                support="R1" if a=="a" else "R2", support_view_id=rid, ref_z=refhash[rid], ref_pixels=pixels[rid],
                row_hashes=[refs[rid]["pool"],*old["row_hashes"][1:]], bank_id=bank,
                bank_z=refhash[bank] if bank else None, bank_pixels=pixels[bank] if bank else None)


def signature(bank):
    return dict(full_hash=bank["full_hash"],prefix_sha256=list(bank["prefix"]))


def check_bank(trace, rid, refs):
    actual = {k:trace[k] for k in ("full_hash","prefix_sha256") if k in trace}
    require(actual==(refs[rid]["bank"] if rid else {}), "wrong bank KV or prefix")


def keys(batch):
    return [(arm,"r2",pair[side]["view_id"]+"::binary") for pair in batch for side in ("normal","visible")
            for arm in ARMS]
