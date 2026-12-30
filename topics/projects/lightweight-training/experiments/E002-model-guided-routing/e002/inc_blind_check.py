"""CPU geometry audit for inc_blind. Run alongside inc_score for answer validation.

Query BF16 contents are reconstructed from the source cache. For support
substitutions the tower is never run here. We check the worker's separate
support slice witness, its consistency across arms, and the full reference
hash against the input cache when available (X/Y, absent from P).
"""
from __future__ import annotations

import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path

import torch

from .cohort import read_lines, view_key
from .config import digest
from .inc_blind import ARMS, Bank, TAPS, require
from .runlog import tensor_digest, write_json


def read(path):
    return json.loads(path.read_text())


def positions(cells, length):
    anchors = torch.arange(576).reshape(24, 24)[::6, ::6].flatten()
    def grid(first, idx):
        return first + torch.stack((torch.zeros_like(idx), idx//24, idx%24))
    pos = torch.cat((torch.arange(15).repeat(3, 1), grid(15, anchors),
                     torch.tensor([[39, 40]]).repeat(3, 1), grid(41, cells),
                     torch.arange(65, 65+length-57).repeat(3, 1)), dim=1)
    return anchors, pos[:, None, :]


def donor_for(item, bank):
    # Independently reconstruct eligibility and priority before looking up any cells.
    pool = bank.pool[item["product"], item["camera"]]
    ranks = {}
    for candidate in pool:
        if any(candidate[key] == item[key] for key in ("group_id", "pair_id", "resized_sha256", "image_sha256")):
            continue
        key = "/".join(("e002-blind-v1", item["resized_sha256"], candidate["resized_sha256"]))
        ranks[hashlib.sha256(key.encode()).hexdigest()] = candidate
    require(ranks, "empty P donor set")
    selected = ranks[min(ranks)]
    d = bank.get(item)
    require((d["donor_sha"], d["donor_pair"], d["draw"], d["eligible"]) ==
            (selected["resized_sha256"], selected["pair_id"], min(ranks), len(ranks)), "wrong donor")
    return d


def verify(row, f, donor):
    a, sel, raw = row["arm"], row["selection"], row["input"]
    require(a in ARMS, "unknown arm")
    mode = a.split(".")[0]
    proxy = a.endswith(".refvalue")
    d = f["dev"][TAPS.index(24)].float()
    require(d.shape == (576,) and torch.isfinite(d).all(), "H24 values")
    late = sorted(torch.argsort(d, descending=True, stable=True)[:24].tolist())
    choices = {"div24": sorted(f["div"][:24].tolist()),
               "late24": late, "blind24": donor["cells"]}
    choices["grid24"] = [24*y+x for y in range(1, 24, 4) for x in range(2, 24, 6)]
    expected = choices[mode]
    overlap = len(set(late) & set(expected))
    require(expected == sorted(set(expected)) and len(expected) == 24 and 0 <= expected[0] <= expected[-1] < 576
            and sel["query_cells"] == expected and sel["query_mode"] == mode
            and sel["blind"] == (donor if mode == "blind24" else None)
            and sel["diagnostic"] == (proxy or mode == "blind24") and sel["overlap_h24"] == overlap
            and sel["expression"] == ("refvalue" if proxy else None), "selector or assignment")
    cells = torch.tensor(expected)
    anchors, pos = positions(cells, raw["length"])
    require((raw["rows_ref"], raw["rows_query"], raw["length"]-raw["text_tokens"]) == (16, 24, 40)
            and raw["query_index"] == (cells+593).tolist() and sel["pos_sha256"] == tensor_digest(pos)
            and sel["ref_mode"] == "pool" and sel["ref_anchors"] == anchors.tolist()
            and sel["reference"] == {"source": "pool"}, "positions or budget")
    support_hash = sel["support_at_cells_sha"]
    original_hash = tensor_digest(f["z"][cells])
    require(len(support_hash) == len(sel["support_z_sha"]) == 64
            and ("ref_z" not in f or f["ref_z"] == sel["support_z_sha"])
            and sel["row_hashes"][1:] == [tensor_digest(anchors), support_hash if proxy else original_hash,
                                          tensor_digest(cells)]
            and 0 <= sel["changed_rows"] <= 24
            and (sel["changed_rows"] > 0) == (proxy and support_hash != original_hash), "row identity")
    return overlap


def audit(root, waves, bank_path, out):
    bank = Bank(bank_path)
    inputs, references, slices, cases, seen = {}, {}, {}, {}, set()
    for wave in waves:
        queue = read(root/"config"/(wave+".queue.json"))
        snap = root/"provenance"/wave/"source.json"
        require(queue["source_hash"] == digest(snap) and queue["stage"] == wave
                and queue["run"] == str(root), "wave provenance")
        for job in queue["jobs"]:
            cmd = job["cmd"]
            if cmd[0] != "e002.inc_blind":
                continue
            shard = Path(job["run"]).resolve()
            src = Path(cmd[cmd.index("--source")+1]).resolve()
            require(shard.is_relative_to(root/"work"/wave) and read(shard/"logs/latest.json")["passed"]
                    and Path(cmd[cmd.index("--bank")+1]).resolve() == bank_path, "shard/bank")
            meta_path = shard/"provenance/native.json"
            meta, sig = read(meta_path), digest(meta_path)
            require(meta["source"] == str(src) and meta["routes"] == read(snap)["files"]["e002/inc_blind.py"]
                    and meta["manifest"] == digest(src/"data/MANIFEST.sha256") == job["data_sha256"]
                    and meta["pairs_sha"] == digest(shard/"pairs.json") == job["pairs_sha256"], "input fingerprint")
            pids = set(read(shard/"pairs.json"))
            sup = meta["support"]
            variant = "shift" if meta["shift"] else ("base" if sup == "R1" else "r2")
            questions = {q["question_id"]: q for q in read_lines(src/"data/questions.jsonl")
                         if q["pair_id"] in pids and q["kind"] in meta["kinds"]}
            expected = {(a, variant, qid) for qid in questions for a in meta["arms"]}
            items = {i["view_id"]: i for i in read_lines(src/"data/items.jsonl")}
            supports = {p["pair_id"]: p["support"][sup] for p in read_lines(src/"data/pairs.jsonl")}
            path = shard/"answers/native.jsonl"
            inputs[str(path)] = digest(path)
            previous = None
            for row in read_lines(path):
                arm, qid, view = row["arm"], row["question_id"], row["view_id"]
                sel, item = row["selection"], items[view]
                key = (arm, row["variant"], qid)
                require(key in expected and (src, key) not in seen and row["key"] == list(key)
                        and row["fingerprint"] == sig and row["status"] == "passed"
                        and questions[qid]["view_id"] == view and row["pair_id"] == item["pair_id"]
                        and sel["support"] == sup == row["support"], "row identity")
                expected.remove(key)
                seen.add((src, key))
                fp = Path(sel["source"])
                if view != previous:
                    donor = donor_for(item, bank)
                    source_hash = digest(fp)
                    f = torch.load(fp, weights_only=True, map_location="cpu")
                    previous = view
                    previous_fp = fp
                ref = supports[item["pair_id"]]
                require(fp == previous_fp and fp.name == view_key(view)+".pt" and source_hash == sel["source_hash"]
                        and ref == f["support_view_id"] == sel["support_view_id"] and sup == f["support"]
                        and f["view_id"] == view and tuple(f["taps"]) == TAPS
                        and f.get("image", item["image_sha256"]) == item["image_sha256"], "source identity")
                n = verify(row, f, donor)
                proof = sel["support_z_sha"], sel["row_hashes"][0]
                location = ref, tuple(sel["query_cells"])
                control = sel["support_at_cells_sha"]
                require(references.setdefault(ref, proof) == proof and slices.setdefault(location, control) == control,
                        "inconsistent support rows")
                k = str(src), sup, arm, view
                info = dict(source=str(src), support=sup, arm=arm, view_id=view, pair_id=item["pair_id"],
                            product=item["product"], camera=item["camera"], overlap_h24=n,
                            changed_rows=sel["changed_rows"], diagnostic=sel["diagnostic"],
                            donor_sha=donor["donor_sha"] if sel["blind"] else "",
                            donor_pair=donor["donor_pair"] if sel["blind"] else "",
                            eligible=donor["eligible"] if sel["blind"] else "")
                require(cases.setdefault(k, info) == info, "selection changed across questions")
            require(not expected, "incomplete shard")
    require(cases, "no blind records")
    out.mkdir(parents=True, exist_ok=True)
    table = out/"overlap.csv"
    with table.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(next(iter(cases.values()))))
        writer.writeheader()
        writer.writerows(cases[k] for k in sorted(cases))
    counts = Counter((r["support"], r["arm"]) for r in cases.values())
    write_json(out/"audit.json", dict(answers=inputs, rows=len(seen), views=len(cases),
               anchors=16, query=24, references=len(references), bank=str(bank_path), waves=waves,
               overlap_sha=digest(table), checker=digest(__file__),
               by_support_arm=[dict(support=s, arm=a, views=n) for (s,a),n in sorted(counts.items())],
               support_verification="Worker slice witnesses and cross-arm hashes. No CPU tower replay.",
               passed=True))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--waves", nargs="+", required=True)
    parser.add_argument("--bank", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    audit(args.root.resolve(), args.waves, args.bank.resolve(), args.out)
