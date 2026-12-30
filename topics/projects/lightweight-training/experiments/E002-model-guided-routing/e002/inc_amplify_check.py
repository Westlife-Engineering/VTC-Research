"""CPU-only M6 audit. Geometry uses the BF16 vectors actually passed to Qwen.

Mask projection here is post hoc, including mixed cells, all-positive cells,
all-negative cells, and normal queries. The worker never uses a mask for routing.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F

from . import inc_amplify as m, inc_score as score
from .cohort import Sample, read_lines, view_key
from .config import digest
from .inc_order_check import validate_answer
from .inc_parent import emit
from .inc_subcell import project
from .main_table import candidates
from .runlog import tensor_digest, write_json


def positions(cells, length):
    def text(start, count):
        return torch.arange(start, start+count).repeat(3,1)
    def visual(start, indices):
        return start + torch.stack((torch.zeros_like(indices), indices//24, indices%24))
    anchors = torch.arange(576).reshape(24,24)[::3,::3].reshape(-1)
    pos = torch.cat((text(0,15), visual(15, anchors), text(39,2), visual(41, cells), text(65,length-105)), 1)
    return anchors, pos[:,None]


def validate(row, q, parent, query_hash):
    validate_answer(row, q)
    assert row["question_id"] == row["asked_id"] == q["question_id"]
    assert row["key"] == [row["arm"], m.VARIANT[parent["support"]], q["question_id"]]
    assert row["variant"] == row["key"][1] and row["support"] == parent["support"]
    assert row["answer"]["first_in_candidates"] == (row["answer"]["first_token"] in candidates(q))
    raw, sel = row["input"], row["selection"]
    assert raw == parent["input"] and raw["rows_ref"] == 64 and raw["rows_query"] == 24
    assert raw["length"] == raw["text_tokens"]+88
    cells = torch.tensor(sel["query_cells"])
    anchors, pos = positions(cells, raw["length"])
    assert raw["query_index"] == (cells+593).tolist()
    assert sel["ref_anchors"] == anchors.tolist() and sel["pos_sha256"] == tensor_digest(pos)
    assert row["answer"]["decode_first"] == (int(pos.max())+1 if row["answer"]["steps"]>1 else None)
    old = parent["selection"]
    assert sel["ref_mode"] == "avg64" and sel["query_mode"] == "late24"
    assert sel["support"] == row["support"] and sel["expression"] == (None if row["arm"] == m.BASE else row["arm"])
    assert sel["row_hashes"] == [old["row_hashes"][0], tensor_digest(anchors), query_hash, tensor_digest(cells)]
    assert sel == dict(old, expression=sel["expression"], query_stats=sel["query_stats"], row_hashes=sel["row_hashes"])
    return score.join(row, q)


def angle(a, b):
    return 2*torch.atan2((a-b).norm(dim=-1), (a+b).norm(dim=-1))


def geometry(raw, evidence, assignments, replay=None):
    """Independent FP64 check. BF16 norms, residuals and directions are computed after rounding."""
    h, replaced = evidence["h32"], evidence["replaced"]
    assert all(torch.isfinite(x).all() for x in evidence.values())
    assert h.dtype == replaced.dtype == raw.dtype == evidence["outputs"].dtype == torch.bfloat16
    assert evidence["ablated"].dtype == torch.bfloat16
    assert evidence["outputs"].shape == (4,*raw.shape) and replaced.shape == h.shape
    copies, valid = m.ablate(h)
    cpu = copies[:,range(4),range(4)]
    if replay is None:
        assert torch.equal(cpu, replaced)
    else:
        # The original CUDA kernel must replay every archived tensor exactly.
        # On CPU, permit only neighboring BF16 results at reduction boundaries.
        assert replay["tensors"]=={k:tensor_digest(t) for k,t in evidence.items()}
        mask = cpu!=replaced
        if mask.any():
            left,right = cpu[mask],replaced[mask]
            assert torch.equal(torch.nextafter(left,right),right)
            ideal = F.normalize(h.double().sum(1,keepdim=True)-h.double(), dim=2)*h.double().norm(dim=2,keepdim=True)
            units = (ideal[mask]-(left.double()+right.double())/2).abs()/(left.double()-right.double()).abs()
            assert units.max()<.001
            replay["midpoint_max"] = float(units.max())
        replay["total"] = cpu.numel()
        replay["elements"] = int(mask.sum())
        replay["slots"] = int(mask.any(2).sum())
    x = raw.double()
    u = F.normalize(x, dim=-1)
    y = evidence["ablated"].double()
    t = x[:,None]-y
    t -= (t*u[:,None]).sum(-1,keepdim=True)*u[:,None]
    valid &= (t.norm(dim=-1) > 1e-6*y.norm(dim=-1)).all(1)
    angles = angle(u[:,None], F.normalize(y, dim=-1))
    theta = torch.quantile(angles, .5, dim=1)/2
    theta[~valid] = 0
    assert torch.allclose(evidence["theta"].double(), theta, atol=1e-6, rtol=1e-6)
    assert torch.equal(evidence["theta"] == 0, ~valid)
    idx = torch.arange(len(raw))
    result = []
    for i,arm in enumerate(m.ARMS):
        out = evidence["outputs"][i].double()
        v = F.normalize(out, dim=-1)
        direction = F.normalize(t[idx, assignments[arm]], dim=-1)
        if arm == "reverse":
            direction.neg_()
        ideal = u*theta.cos()[:,None]+direction*theta.sin()[:,None]
        error = (out/x.norm(dim=-1,keepdim=True)-ideal).norm(dim=-1)
        actual = angle(v,u)
        norm_error = (out.norm(dim=-1)/x.norm(dim=-1)-1).abs()
        delta = (actual-theta).abs()
        changed = (out != x).any(1)
        assert error.max() < .005 and delta.max() < .005 and norm_error.max() < .005
        assert not changed[~valid].any()
        realized = F.normalize(v-(u*v).sum(1,keepdim=True)*u, dim=-1)
        if i == 0:
            target = realized
            reference_angle = actual
        for j in range(len(raw)):
            result.append(dict(arm=arm, index=j, theta=float(theta[j]), actual=float(actual[j]),
                               angle_error=float(delta[j]), norm_error=float(norm_error[j]),
                               vector_error=float(error[j]), angle_gap=float(abs(reference_angle[j]-actual[j])),
                               cos_target=float(target[j]@realized[j]) if changed[j] else None,
                               changed=int(changed[j]), zero=int(not valid[j]),
                               nonzero_static=int(valid[j] and not changed[j])))
    return result


def mask_mass(sample, item):
    if item["role"] == "normal":
        assert not item["mask"]
        return np.zeros((576,4), dtype=np.int64)
    with Image.open(sample.data/item["mask"]) as image:
        mass = project(np.asarray(image)>0)
    assert mass.sum() == 9*item["mask_pixels"]
    assert np.allclose(mass.sum(1)/128**2, np.ravel(item["coverage"]), atol=5.01e-7, rtol=0)
    return mass


def inspect(sample, pair, item, support, parent, trace, shard, witness=None):
    sel = parent["selection"]
    view = item["view_id"]
    path = Path(sel["source"])
    folder = sample.run if sample.manifest_sha256 == m.P else sample.run.parent/"cache"
    assert path == folder/("features" if support=="R1" else "features-r2")/"qwen"/(view_key(view)+".pt")
    assert digest(path) == trace["source_hash"] == sel["source_hash"]
    cache = torch.load(path, weights_only=True, map_location="cpu")
    assert tuple(cache["taps"]) == m.TAPS and cache["view_id"] == view and cache["support"] == support
    assert cache["support_view_id"] == sel["support_view_id"] == pair["support"][support]
    if sample.manifest_sha256 == m.X:
        assert cache["manifest"] == m.X and cache["image"] == item["image_sha256"]
    dev = cache["dev"][m.TAPS.index(24)]
    cells = sorted(m.signals.topk_stable(dev, 24))
    assert cells == trace["cells"] == sel["query_cells"]
    raw = cache["z"][cells]
    assert tensor_digest(raw) == trace["identity"] == sel["row_hashes"][2]
    file = shard/"evidence"/(view_key(view)+".pt")
    assert digest(file) == trace["sha256"]
    ev = torch.load(file, weights_only=True, map_location="cpu")
    assert ev["sub"].shape == (24,4) and ev["sub"].dtype == torch.float32
    assert ev["h32"].shape == (24,4,1280) and ev["ablated"].shape == (24,4,3584)
    assert torch.equal(ev["sub"].amax(1), dev[cells])
    assert all(len(bytes.fromhex(trace[k])) == 32 for k in ("h24","ref24","h32"))
    target = ev["sub"].argmax(1).tolist()
    choices, donor = m.slots(cells,target,item["resized_sha256"])
    assert choices == trace["slots"] and donor == trace["cycle_donor"]
    assert sorted(choices["cycle"]) == sorted(target) and all(i != j for i,j in enumerate(donor))
    assert all(a != b for a,b in zip(target,choices["sibling"]))
    if witness is not None:
        assert witness["sha"]==trace["sha256"]
    rows = geometry(raw, ev, choices,witness)
    mass = mask_mass(sample,item)
    for row in rows:
        arm, j = row["arm"], row["index"]
        c = cells[j]
        w = choices[arm][j]
        count = int((mass[c]>0).sum())
        row.update(view=view, role=item["role"], product=item["product"], pair_id=pair["pair_id"],
                   cell=c, slot=w, target=target[j], same_slot=int(target[j] == w), dev=float(dev[c]),
                   slot_dev=float(ev["sub"][j,w]), cycle_source=cells[donor[j]] if arm=="cycle" else None,
                   mixed=int(0<count<4), touched=count, hit=int(mass[c,w]>0), slot_mass=int(mass[c,w]),
                   cell_mass=int(mass[c].sum()), total_mass=int(mass.sum()), support=support)
    hashes = {a:tensor_digest(v) for a,v in zip(m.ARMS,ev["outputs"])}
    hashes[m.BASE] = trace["identity"]
    return rows, hashes


def summary(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[row["arm"],row["role"]].append(row)
    for (arm, role), group in groups.items():
        mixed = [r for r in group if r["mixed"]]
        totals = defaultdict(lambda: [0,0])
        for r in mixed:
            v = totals[r["view"]]
            v[0] += r["slot_mass"]
            v[1] += r["cell_mass"]
        yield dict(arm=arm, role=role, n=len(group), mixed_views=len(totals), mixed_cells=len(mixed),
                   mixed_hit=sum(r["hit"] for r in mixed), uniform_expected=sum(r["touched"] for r in mixed)/4,
                   mixed_mean_mass=np.mean([a/b for a,b in totals.values()]) if totals else None,
                   **{k:sum(r[k] for r in group) for k in ("changed","nonzero_static","zero","same_slot")},
                   **{"max_"+k:max(r[k] for r in group) for k in ("angle_gap","angle_error","norm_error","vector_error")},
                   **{"slot"+str(i):sum(r["slot"]==i for r in group) for i in range(4)})


def audit(root, wave, out, support="R1", replay=None):
    assert __debug__ and not out.exists()
    numerical = None
    if replay:
        from .inc_amp_replay import verified
        witnesses,numerical = verified(root,replay,wave,support)
    queue_path = root/"config"/(wave+".queue.json")
    queue = m.read(queue_path)
    snap = root/"provenance"/wave/"source.json"
    assert digest(snap) == queue["source_hash"] and queue["stage"] == wave and queue["run"] == str(root)
    files = m.read(snap)["files"]
    jobs = [(j,m.arguments(j["cmd"][1:])) for j in queue["jobs"] if j["cmd"][0] == "e002.inc_amplify"]
    jobs = [(j,a) for j,a in jobs if a.support == support]
    assert jobs
    sample = Sample(jobs[0][1].source)
    kinds = jobs[0][1].kinds
    wanted = {q["question_id"] for q in sample.questions if q["kind"] in kinds}
    pairs = {p["pair_id"]:p for p in sample.pairs}
    tables, shards, geo, refs = defaultdict(list), {}, {}, {}
    preds = defaultdict(dict)
    seen = set()
    replays = padded = 0
    for job,args in jobs:
        shard = Path(job["run"])
        assert shard.resolve() == root/"work"/wave/job["name"]
        assert args.source == sample.run and args.kinds == kinds
        latest = m.read(shard/"logs/latest.json")
        assert latest["passed"] and latest["argv"][-len(job["cmd"]):] == job["cmd"]
        assert latest["stage"] == wave and latest["name"] == job["name"]
        ids,meta = m.setup(args,sample,shard)
        assert meta["pairs_sha"] == job["pairs_sha256"] and meta["manifest"] == job["data_sha256"]
        assert not seen.intersection(ids) and len(ids) == job["n"]
        seen.update(ids)
        config = shard/"provenance/amplify.json"
        assert m.read(config) == meta and all(files[k] == v for k,v in meta["files"].items())
        if not shards:
            old = m.endpoints(meta, wanted)
            audit_sha = meta["audit_sha"]
        assert meta["audit_sha"] == audit_sha
        signature = digest(config)
        path = shard/"answers/amplify.jsonl"
        rows = read_lines(path)
        shards[str(path)] = dict(rows=len(rows), sha256=digest(path), fingerprint=signature)
        by_key = {(r["arm"],r["question_id"]):r for r in rows}
        expected = {(a,qid) for qid in wanted if sample.by_question[qid]["pair_id"] in ids
                    for a in (m.BASE,*m.ARMS) if a != m.BASE or sample.by_question[qid]["pair_id"] == ids[0]}
        assert len(rows) == len(by_key) and by_key.keys() == expected
        for pid in ids:
            pair = pairs[pid]
            for _, item in sample.sides(pair):
                view = item["view_id"]
                q0 = view+"::binary"
                trace = by_key["target",q0]["trace"]
                padded += int(trace["padded"])
                refid = pair["support"][support]
                assert refs.setdefault(refid, trace["ref24"]) == trace["ref24"]
                geom, hashes = inspect(sample,pair,item,support,old[q0][0],trace,shard,
                                       witnesses[view] if replay else None)
                tables["geometry"].extend(geom)
                geo[view] = trace["cells"]
                for q in sample.questions_of(view):
                    qid = q["question_id"]
                    if qid not in wanted:
                        continue
                    parent, location = old[qid]
                    assert parent["selection"]["row_hashes"] == old[q0][0]["selection"]["row_hashes"]
                    assert parent["selection"]["support_view_id"] == refid
                    preds[m.BASE][qid] = validate(parent,q,parent,hashes[m.BASE])
                    for arm in ((m.BASE,*m.ARMS) if pid == ids[0] else m.ARMS):
                        row = by_key[arm,qid]
                        assert row["trace"] == trace and row["fingerprint"] == signature
                        assert row["test"] == "inc-amplify" and row["baseline"] == location
                        pred = validate(row,q,parent,hashes[arm])
                        if arm == m.BASE:
                            assert m.native.same(row,parent)
                            replays += 1
                        else:
                            preds[arm][qid] = pred
    assert seen == pairs.keys() and all(set(preds[a]) == wanted for a in (m.BASE,*m.ARMS))
    assert len(tables["geometry"]) == len(sample.items)*24*len(m.ARMS)
    if replay:
        assert set(witnesses)==set(geo)
        tables["replay"] = [dict(view=key,**{k:v for k,v in row.items() if k!="tensors"})
                            for key,row in sorted(witnesses.items())]
    tables["geometry_summary"] = list(summary(tables["geometry"]))
    reports = {arm:score.metrics(arm,preds[arm],pairs,sample.items,geo) for arm in (m.BASE,*m.ARMS)}
    for arm,(report,cases,products) in reports.items():
        tables["main"].append(report)
        tables["cases"].extend(cases.values())
        tables["products"].extend(products)
        for ref in (m.BASE,"target"):
            if arm != ref:
                base = reports[ref][1]
                tables["flips"].extend(dict(reference=ref,arm=arm,**r) for r in score.compare(base,cases))
    for name,data in tables.items():
        emit(out/(name+".csv"), data)
    write_json(out/"audit.json", dict(wave=wave, source=str(sample.run), support=support, kinds=kinds,
                manifest=sample.manifest_sha256, queue=digest(queue_path), audit_sha=audit_sha, shards=shards,
                checker=digest(__file__), numerical=numerical, padded_retries=padded, replays=replays, reused=len(wanted), new_answers=len(m.ARMS)*len(wanted),
                tables={name:digest(out/(name+".csv")) for name in tables}))
    print(len(seen), "pairs", replays, "replays", len(m.ARMS)*len(wanted), "new answers")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--wave", required=True)
    parser.add_argument("--replay")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--support", choices=m.VARIANT, default="R1")
    audit(**vars(parser.parse_args()))
