"""B9 CPU preflight. Distribute two packets per unchanged Qwen M7 endpoint.

Only packet bytes and support rows enter the receiver. The index identifies
the physical inputs and outputs. Per-arm geometry stays in a separate table.
"""
import argparse
import json
import math
from pathlib import Path
import shlex
import sys

import numpy as np
import torch

from . import inc_gram_op as op, inc_gram_audit as physical
from . import inc_subspace as b8, inc_subspace_design as design
from .config import digest
from .inc_account import table
from .inc_cascade import X_MANIFEST
from .inc_fuse import require, sha
from .runlog import tensor_digest, write_json

ARMS = tuple("agdhe")
SUPPORTS = ("R1", "R2")
SEEDS = {42: ("g", "d"), 43: ("h", "e")}
FULL, DIAG = 15464, 15200
LENGTH = FULL + DIAG
N = 720
IDENTITY = ("model", "support", "view_id", "ref", "shard", "line", "row_sha",
            "row_hashes", "ref_anchors", "query_cells")
FILES = ("inputs.jsonl", "packets.bin", "main.csv", "overview.csv", "decision.csv")
ERRORS = ("mean_rel", "norm_rel_max", "support_max", "expected_gram_rel")
NUMERIC = (ValueError, FloatingPointError, np.linalg.LinAlgError)


def source(root):
    base = root/"summary/subspace-design"
    proof = root/"summary/subspace-proof/audit.json"
    review = json.loads(proof.read_bytes())
    entries, meta = b8.index(root)
    # B8's risk gate applies to its projections, never to M7 a. Bind to
    # the completed independent replay without reading any AD activations.
    files = {str(base/"audit.json"): digest(base/"audit.json"),
             **{str(base/k): meta["sha"][k] for k in ("inputs.jsonl", "rows.bin")}}
    require(review["manifest"] == X_MANIFEST and review["packets"] == meta["packets"]
            and all(review["inputs"][k] == v for k,v in files.items())
            and review["gate"] == meta["gate"], "B8 proof does not cover design")
    selected = {(s,v): z for (m,s,v),z in entries.items() if m == "qwen"}
    views = {v for s,v in selected}
    require(len(views) == N and selected.keys() == {(s,v) for s in SUPPORTS for v in views},
            "both supports on all Qwen views required")
    header = dict(stage="gram-input", manifest=X_MANIFEST, module=digest(__file__),
                  dependencies={m.__name__:digest(m.__file__) for m in (op, physical, b8, design)},
                  inputs={str(proof):digest(proof), str(base/"audit.json"):files[str(base/"audit.json")]},
                  arms=list(ARMS), supports=list(SUPPORTS), seeds=list(SEEDS), length=LENGTH,
                  full_bytes=FULL, diag_bytes=DIAG, original_bytes=12*3584*2, packets=len(selected))
    return selected, header


B9_SHA = "cabe335d438913b9b2ff49cf490f0766c12855cb893e00ba0b269344e78869b7"


def protocol(root, complete):
    entries, header = source(root)
    if not complete:
        return entries, header
    from . import inc_gram_completion as solver
    folder = root/"summary/gram-input"
    old = folder/"audit.json"
    prior = json.loads(old.read_bytes())
    require(digest(old)==B9_SHA and prior["gate"] is False and
            [z["diag_undecoded"] for z in prior["decision"]]==[32,32,28,28] and
            all(digest(folder/k)==v for k,v in prior["sha"].items()), "B9 original gate or file changed")
    header["stage"] = "gram-complete"
    header["dependencies"][solver.__name__] = digest(solver.__file__)
    header.update(b9_sha=B9_SHA, b9_packet=prior["sha"]["packets.bin"],
                  criterion="PSD with fixed diagonal and row sums zero, minimum Frobenius norm")
    return entries, header


def _decode(full, diag, ref, complete=False):
    values, details, invalid = {}, {}, {}
    for seed, pair in SEEDS.items():
        for arm, packet, mode in zip(pair, (full,diag), (True,False), strict=True):
            try:
                rows, info = op.decode(packet, ref, full=mode, seed=seed, complete=complete)
                require(info["bytes"] == len(packet) and info["seed"] == seed
                        and info["full"] is mode, "unexpected decoder metadata")
                values[arm] = rows
                details[arm] = info
            except NUMERIC as exc:
                invalid[arm] = str(exc)
    return values, details, invalid


def packet(stream, entry, ref, query, complete=False):
    info = {k:entry[k] for k in IDENTITY}
    info.update(offset=stream.tell(), length=0, full_sha=None, diag_sha=None, sha=None,
                arms=dict.fromkeys(ARMS))
    info["arms"]["a"] = tensor_digest(query)
    require(info["arms"]["a"] == entry["row_hashes"][2] and
            tensor_digest(ref) == entry["row_hashes"][0], "M7 endpoint")
    details, invalid, stats = {}, {}, {}
    reason = ""
    try:
        full = op.encode(query, ref, full=True)
        diag = op.encode(query, ref, full=False)
        require((len(full),len(diag)) == (FULL,DIAG), "packet size")
        block = full + diag
        info.update(length=LENGTH, full_sha=sha(full), diag_sha=sha(diag), sha=sha(block))
        if stream.write(block) != LENGTH:
            raise OSError("short packet write")
        values, details, invalid = _decode(full, diag, ref, complete)
        info["arms"].update({a:tensor_digest(x) for a,x in values.items()})
        if invalid:
            reason = "incomplete decode: " + ",".join(invalid)
        else:
            stats = physical.audit(query, ref, full, diag, values, complete=complete)
    except NUMERIC as exc:
        reason = f"{type(exc).__name__}: {exc}"
    info["valid"] = not reason
    rows = []
    for seed, pair in SEEDS.items():
        for arm in pair:
            z = stats.get(arm, {})
            rows.append(dict(support=entry["support"], view_id=entry["view_id"], arm=arm,
                             seed=seed, full=arm==pair[0], offset=info["offset"],
                             decoded=arm in details, valid=info["valid"],
                             error=invalid.get(arm, reason),
                             fidelity=info["valid"] and all(z[k] <= .005 for k in ERRORS),
                             **{k:v for k,v in details.get(arm, {}).items() if k not in ("seed","full")},
                             **z))
    return info, rows


def summarize(rows, n):
    """Each view has 12 rows. Use all n views as the coverage denominator."""
    overview, decisions = [], []
    by_key = {(r["support"],r["arm"],r["view_id"]):r for r in rows}
    views = sorted({r["view_id"] for r in rows})
    require(len(views) == n and len(by_key) == len(rows) == n*8, "dose coverage")
    for support in SUPPORTS:
        for seed, pair in SEEDS.items():
            left, right = [[by_key[support,a,v] for v in views] for a in pair]
            require(all(x["valid"] == y["valid"] and x["seed"] == y["seed"] == seed
                        for x,y in zip(left,right,strict=True)), "unpaired audit")
            for group in (left, right):
                base = dict(support=support, seed=seed, arm=group[0]["arm"], total=n,
                            decoded=sum(r["decoded"] for r in group), invalid=sum(not r["valid"] for r in group),
                            failed=sum(not r["fidelity"] for r in group))
                metrics = sorted({k for r in group for k,v in r.items()
                                  if type(v) in (int,float) and k not in ("offset","seed")})
                if not metrics:
                    overview.append(dict(**base, metric="unavailable", n=0))
                for key in metrics:
                    vals = [r[key] for r in group if key in r]
                    require(np.isfinite(vals).all(), "nonfinite audit")
                    lo,p01,p05,p50,p95,p99,hi = np.quantile(vals, [0,.01,.05,.5,.95,.99,1])
                    overview.append(dict(**base, metric=key, n=len(vals), mean=np.mean(vals),
                                         min=lo,p01=p01,p05=p05,p50=p50,p95=p95,p99=p99,max=hi))
            valid = [x for x in left if x["valid"]]
            gap = math.fsum(x["pair_angle_gap_mean"] for x in valid)/len(valid) if valid else None
            changed = sum(x["actual_offdiag_rel"] >= .01 for x in valid)
            failed = sum(not (x["fidelity"] and y["fidelity"]) for x,y in zip(left,right,strict=True))
            decisions.append(dict(support=support, seed=seed, n=n, invalid=n-len(valid),
                                  full_undecoded=sum(not x["decoded"] for x in left),
                                  diag_undecoded=sum(not x["decoded"] for x in right),
                                  failed=failed, angle_gap_mean=gap, changed=changed,
                                  target_changed=sum(x["target_offdiag_rel"] >= .01 for x in valid),
                                  gate=failed==0 and gap <= .02 and changed*10 >= n*9))
    return overview, decisions


def index(root, complete=False):
    """Verify the B9 ticket, all artifacts and the full join to M7 before dispatch."""
    folder = root/"summary"/("gram-complete" if complete else "gram-input")
    ticket = json.loads((folder/"audit.json").read_bytes())
    parents, expected = protocol(root, complete)
    require(all(ticket[k] == v for k,v in expected.items()) and ticket["gate"] is True,
            "B9 provenance or gate")
    if complete:
        require(ticket["sha"]["packets.bin"]==expected["b9_packet"], "B10 transmitted bytes")
    decisions = ticket["decision"]
    require([(z["support"],z["seed"]) for z in decisions] == [(s,t) for s in SUPPORTS for t in SEEDS]
            and all(z["gate"] is True and z["n"] == N and z["invalid"] == z["failed"] == 0
                    and z["angle_gap_mean"] <= .02 and z["changed"]*10 >= N*9 for z in decisions),
            "B9 decision")
    require(ticket["sha"] == {name:digest(folder/name) for name in FILES}
            and (folder/"packets.bin").stat().st_size == len(parents)*LENGTH, "B9 artifact")
    entries = {}
    with (folder/"inputs.jsonl").open() as f:
        for i,line in enumerate(f):
            z = json.loads(line)
            key = z["support"], z["view_id"]
            require(key in parents and key not in entries and z["valid"] is True and
                    z["length"] == LENGTH and z["offset"] == i*LENGTH and
                    all(z[k] == parents[key][k] for k in IDENTITY) and
                    z["arms"].keys() == set(ARMS) and z["arms"]["a"] == z["row_hashes"][2] and
                    all(isinstance(h,str) and len(h)==64 and set(h)<=set("0123456789abcdef")
                        for h in (z["full_sha"],z["diag_sha"],z["sha"],*z["arms"].values())),
                    "B9 packet identity")
            entries[key] = z
    require(entries.keys() == parents.keys(), "incomplete B9 index")
    return entries


def read_rows(stream, info, ref, query, complete=False):
    """Use validated index entries. Never give the decoder the original query."""
    require(info["valid"] and info["offset"] >= 0 and info["offset"] % LENGTH == 0
            and info["length"] == LENGTH and ref.shape == (16,3584) and query.shape == (12,3584)
            and ref.dtype == query.dtype == torch.bfloat16 and ref.device.type == query.device.type == "cpu"
            and info["row_hashes"][0] == tensor_digest(ref)
            and info["row_hashes"][2] == tensor_digest(query), "B9 M7 identity")
    stream.seek(info["offset"])
    block = stream.read(LENGTH)
    full, diag = block[:FULL], block[FULL:]
    require(len(block) == LENGTH and sha(block) == info["sha"] and
            sha(full) == info["full_sha"] and sha(diag) == info["diag_sha"], "B9 packet bytes")
    values, _, invalid = _decode(full, diag, ref, complete)
    arms = dict(a=query, **values)
    require(not invalid and {a:tensor_digest(x) for a,x in arms.items()} == info["arms"],
            "B9 decoder drift")
    return arms


@torch.no_grad()
def run(root, out, complete=False):
    require(__debug__ and out == root/"summary"/("gram-complete" if complete else "gram-input") and not out.exists(), "fresh B9 output")
    torch.set_num_threads(1)
    entries, header = protocol(root, complete)
    out.mkdir()
    main = []
    with ((root/"summary/subspace-design/rows.bin").open("rb") as stream,
          (out/"packets.bin").open("xb") as packets, (out/"inputs.jsonl").open("x") as inputs):
        for entry in entries.values():
            ref, rows = design.read_rows(root, stream, entry)
            info, dose = packet(packets, entry, ref, rows["a"], complete=complete)
            design.jsonline(inputs, info)
            main.extend(dose)
    if complete:
        require(digest(out/"packets.bin")==header["b9_packet"], "not exactly B9 bytes")
        with ((root/"summary/gram-input/inputs.jsonl").open() as old,
              (out/"inputs.jsonl").open() as new):
            for v,w in zip(old,new,strict=True):
                a,b = json.loads(v),json.loads(w)
                require(all(a[k]==b[k] for k in (*IDENTITY,"sha","offset","length"))
                        and all(a["arms"][k]==b["arms"][k] for k in ("a","g","h")), "original full arm drift")
    overview, decision = summarize(main, N)
    gate = all(r["gate"] for r in decision)
    table(out/"main.csv", main)
    table(out/"overview.csv", overview)
    table(out/"decision.csv", decision)
    write_json(out/"audit.json", dict(**header, command=shlex.join(sys.orig_argv),
        sha={name:digest(out/name) for name in FILES}, gate=gate, decision=decision,
        scope="Qwen only. Per support and seed, both arms need every view audited and <=.005 "
              "mean relative error, max relative norm error, max support cosine error and relative "
              "error against the intended Gram. Mean absolute paired row angle gap <=.02 radians. "
              "Observed off-diagonal change divided by the original Gram norm >=.01 in >=90% of views. "
              "Invalid views fail the gate. Dose quantiles use available observations only."))
    print(out, gate, decision)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--complete", action="store_true")
    args = p.parse_args()
    run(args.root.resolve(), args.out.resolve(), args.complete)
