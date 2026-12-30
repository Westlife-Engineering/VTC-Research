"""B10 CPU acceptance. Decode every packet and bind each answer to X and M7."""
import argparse
from collections import Counter
from itertools import product
import json
import math
import os
from pathlib import Path
import re
import shlex
import sys

if __name__ == "__main__":
    os.environ.update(OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")

import torch

from . import inc_gram as worker, inc_gram_input as gram, inc_mlp_check as mlp
from . import inc_subspace as b8, inc_subspace_design as design
from .cohort import Sample
from .config import digest
from .inc_account import verify_source, table
from .inc_cascade import X_MANIFEST
from .inc_cascade_check import load, jobs
from .inc_fuse import require, read, sha, cohort
from .inc_gain_check import tokenizer, decode
from .runlog import write_json


def sources(root, proof):
    inventory = gram.index(root,complete=True)
    entries, design_meta = b8.index(root)
    summary = root/"summary"
    ticket = load(summary/"gram-complete/audit.json", proof)
    review = load(summary/"subspace-proof/audit.json", proof)
    accepted = load(summary/"mlp/audit.json", proof)
    require(accepted["stage"] == "mlp01" and accepted["manifest"] == X_MANIFEST, "M7 acceptance")
    for name,signature in ticket["sha"].items():
        # gram.index checked the bytes and the release gate.
        proof[str(summary/"gram-complete"/name)] = signature
    for name in ("audit.json","inputs.jsonl","rows.bin"):
        path = summary/"subspace-design"/name
        h = proof[str(path)] = digest(path)
        require(h == review["inputs"][str(path)] and
                (name == "audit.json" or h == design_meta["sha"][name]), "B8 design drift")
    # Bind the Qwen source bytes to both independent B8 and original M7
    # acceptance. B8's projector decision has no bearing on M7 identity.
    paths = {root/"work/mlp01"/z["shard"]/"answers/mlp.jsonl" for z in inventory.values()}
    for path in paths | {summary/"mlp/audit.json", summary/"mlp/cases.csv"}:
        h = proof[str(path)] = digest(path)
        require(h == review["inputs"][str(path)] == design_meta["inputs"][str(path)], "M7 source drift")
        if path in paths:
            require(h == accepted["inputs"][str(path)], "M7 answer hash")
    require(proof[str(summary/"mlp/cases.csv")] == accepted["sha"]["cases.csv"], "M7 cases")
    return inventory, entries, b8.parents(root, list(inventory.values()))


def check(row, packet, base, prior, lm, q, arm, first, fp):
    support = packet["support"]
    sel = row["selection"]
    cells = packet["query_cells"]
    inp, template, pos, endpoint = mlp.packet(lm, False, q, cells)
    rows = list(packet["row_hashes"])
    rows[2] = packet["arms"][arm]
    require(row["key"] == [arm,q["question_id"]] and row["status"] == "passed" and
            row["test"] == "inc-gram" and row["fingerprint"] == fp and row["arm"] == row["variant"] == arm and
            row["model"] == packet["model"] == "qwen" and row["support"] == support and
            row["seed"] == worker.SEED[arm] and row["packet_sha256"] == packet["sha"] and
            row["source_sha256"] == packet["row_sha"], "B10 raw identity")
    require(row["input"] == inp and sel["query_cells"] == cells and sel["ref_anchors"] == design.POOL and
            sel["row_hashes"] == rows and sel["support"] == support and sel["support_view_id"] == packet["ref"]
            and sel["comparison"] == "absent" and sel["template_sha256"] == template and
            sel["pos_sha256"] == pos and sel["endpoint"] == endpoint and
            re.fullmatch("[a-f0-9]{64}", sel["embeds_sha256"]), "B10 coordinates and rows")
    require(q["prefix"] == lm.prefix and q["kind"] == "binary" and
            row["question_id"] == row["asked_id"] == q["question_id"] == packet["view_id"]+"::binary"
            and all(row[k] == base[k] for k in worker.KEEP if k not in ("answer","scores","margin")),
            "B10 template drift")
    alias = next((a for a,r in prior.items() if r["selection"]["row_hashes"] == rows), None)
    require(row["alias"] == alias, "B10 alias")
    for other in prior.values():
        same = other["selection"]["row_hashes"] == rows
        require(same == (other["selection"]["embeds_sha256"] == sel["embeds_sha256"]), "B10 packed input drift")
    expected = ("replay" if first else "reuse") if arm == "a" else ("alias" if alias else "new")
    source = base if arm == "a" else prior.get(alias)
    require(row["origin"] == expected and 0 <= row["seconds"] < math.inf and
            (expected not in ("alias","reuse") or row["seconds"] == 0), "B10 generation provenance")
    if source is not None:
        require(all(row[k] == source[k] for k in worker.KEEP) and source["selection"]["embeds_sha256"] ==
                sel["embeds_sha256"], "B10 answer drift")
    return decode(row, q, lm)


def shard(folder, part, support, files, cmd, sample, proof):
    header = folder/"provenance/gram.json"
    meta = load(header, proof)
    expected = {"--source":str(sample.run), "--pairs":str(folder/"pairs.json"), "--support":support}
    require(part and len(cmd) == 7 and dict(zip(cmd[1::2],cmd[2::2],strict=True)) == expected, "B10 command")
    require(meta == worker.metadata(sample.run, folder/"pairs.json", support, files), "B10 source config")
    fp = proof[str(header)]
    latest = load(folder/"logs/latest.json", proof)
    log = folder/"logs"/(latest["attempt"]+".log")
    require(latest["code"] == 0 and latest["log"] == str(log) and
            latest == load(log.with_suffix(".json"), proof), "B10 worker")
    entry = json.loads(read(folder/"logs/timing.jsonl", proof).splitlines()[-1])
    path = folder/"answers/gram.jsonl"
    raw = read(path, proof).splitlines()
    require(entry["event"] == "end" and entry["status"] == "passed" and entry["name"] == "inc-gram"
            and entry["fingerprint"] == fp and entry["pid"] == latest["pid"]
            and entry["notes"] == {"answers":proof[str(path)], "n":len(raw)}
            and len(raw) == len(part)*10, "B10 ledger")
    return fp, raw, entry["counts"]


def validate(root, stage, out):
    require(__debug__ and stage == "gram02" and out == root/"summary/gram" and not out.exists(), "fresh B10 output")
    torch.set_num_threads(1)
    proof = {}
    sample = Sample(root/"dataset")
    pairs, _, manifest = cohort(sample.data, proof)
    require(manifest == sample.manifest_sha256 == X_MANIFEST and len(pairs) == 360, "B10 dataset")
    inventory, entries, accepted = sources(root, proof)
    lm = tokenizer("qwen")
    spec = load(root/f"config/{stage}.queue.json", proof)
    snap = verify_source(root, stage, spec)
    proof[str(root/f"provenance/{stage}/source.tar.gz")] = snap["tar_sha256"]
    rows, seen, meters = [], set(), {}
    with ((root/"summary/subspace-design/rows.bin").open("rb") as values,
          (root/"summary/gram-complete/packets.bin").open("rb") as packets):
        for folder,part,s,files,cmd in jobs(root, stage, X_MANIFEST, proof, "e002.inc_gram"):
            fp, raw, meter = shard(folder, part, s, files, cmd, sample, proof)
            counts = Counter(records=len(raw), pairs=len(part))
            stream = enumerate(raw, 1)
            for pid in part:
                require((s,pid) not in seen, "B10 shard overlap")
                seen.add((s,pid))
                pair = pairs[pid]
                for role,item in sample.sides(pair):
                    view = item["view_id"]
                    key = "qwen",s,view
                    packet = inventory[s,view]
                    require(packet["ref"] == pair["support"][s] and accepted[key]["role"] == role
                            and accepted[key]["pair_id"] == pid, "B10 pair join")
                    worker.unpack(root, values, packets, entries[key], packet)
                    q = sample.by_question[view+"::binary"]
                    prior = {}
                    for a in gram.ARMS:
                        j,b = next(stream)
                        r = json.loads(b)
                        data = check(r, packet, accepted[key], prior, lm, q, a, pid == part[0], fp)
                        counts[r["origin"]] += 1
                        generated = int(r["origin"] in ("new","replay"))
                        if generated:
                            counts["generations"] += 1
                            counts["generated_tokens"] += data["steps"]
                        prior[a] = r
                        rows.append(dict(model="qwen", support=s, arm=a, seed=r["seed"], pair_id=pid,
                            view_id=view, ref=packet["ref"], role=role, product=pair["product"], camera=pair["camera"],
                            batch=pair["batch"], code=pair["code"], bin=pair["bin"], origin=r["origin"], alias=r["alias"],
                            shard=folder.name, line=j, row_sha=sha(b), packet_sha=packet["sha"],
                            parent_sha=packet["row_sha"], parent_shard=packet["shard"], parent_line=packet["line"],
                            query_sha=r["selection"]["row_hashes"][2], embeds_sha=r["selection"]["embeds_sha256"],
                            seconds=r["seconds"], generations=generated, generated_tokens=generated*data["steps"], **data))
            require(next(stream,None) is None and dict(counts) == meter, "B10 counts")
            meters[folder.name] = meter
    require(seen == set(product(gram.SUPPORTS, pairs)) and len(rows) == 7200, "B10 coverage")
    out.mkdir()
    table(out/"cases.csv", rows)
    counts = dict(Counter(r["origin"] for r in rows))
    write_json(out/"audit.json", dict(command=shlex.join(sys.orig_argv), manifest=manifest, source=str(sample.run),
        stage=stage, n=len(pairs), inputs=proof, counts=counts, meters=meters,
        module=digest(__file__), sha={"cases.csv":digest(out/"cases.csv")},
        scope="Qwen 16 pooled support + 12 fixed query coordinates. M7 a, full residual Gram g/h, diagonal d/e. "
              "Only the query values change. No extra vision pass or latency claim."))
    print(out, len(rows), counts)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--stage", default="gram02")
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    validate(a.root.resolve(), a.stage, a.out.resolve())
