"""R137. Bind both replay towers, original scores, active positions, anchors and columns."""
from collections import Counter
from math import isclose

from carrier_verify import Reads, comparable, donor_inputs, load_layouts, valid_hash
from control import digest, get, sha
from propagation_verify import accepted_pair, local_tensor
from runio import grouped, product, rows, sha_tensor


ARM = "offline_137"
SIDES = {"T": "treated", "C": "control"}
KEYS = ("QQ","QT","QC","TQ","CQ","TT","TC","CT","CC")
REPLAY = ("QQ","QT","QC","TQ","CQ")
MIX = ("TT","TC","CT","CC")


def validate(cfg):
    from launch import FROZEN
    from stage_anchor_mix import CODE, HISTORY
    from verify_run import state_for
    assert cfg["round"] == "R137" and cfg["stage"] == "anchor_mix"
    assert cfg["arms"] == [ARM] and cfg["k"] == 0 and cfg["size"] == 672
    level, prev = cfg["level"], cfg["repeat_parent"]
    assert cfg["samples"] == ["A" if level=="complete" else level]
    assert cfg["audit"] == (level!="complete") and cfg["max_workers"] <= (6 if level=="smoke" else 8)
    assert not cfg.get("cache_run") and not cfg.get("write_cache") and not cfg.get("reuse_index")
    assert cfg["reference_run"] == get(FROZEN/"R01.json")["run_id"]
    assert cfg["cpu_parents"] == ["D110i"] and {cfg["ranks"],"manifests/support.jsonl"} <= set(cfg["assets"])
    assert set(CODE) <= set(cfg["code"]) and cfg["decision"] == "records/R137.md"
    assert (prev is None) == (level == "smoke")
    assert cfg["requires"] == ["R01","R69",HISTORY[level]]+([prev] if prev else [])
    for tag in (HISTORY[level], prev):
        if tag is None:
            continue
        root, f, s = state_for(tag)
        other = f["config"]
        assert s["status"] == "verified" and s["receipt"] == sha(root/"review.json")
        assert all(other[k] == cfg[k] for k in ("tf32","backend","dtype","size","model","readout",
                                               "reference_run","ranks","cpu_parents"))
        if tag == prev:
            assert other["stage"] == "anchor_mix"
            assert other["level"] == ("smoke" if level == "regression" else "regression")
        else:
            assert other["stage"] == "propagation" and other["level"] == level


def records(cfg):
    data = rows(cfg["samples"])
    assert all(x["role"] == "A" for x in data)
    if not cfg["audit"]:
        data = [x for x in data if x["tiny"]]
        assert Counter(x["dataset"] for x in data) == {"VisA":506, "MVTec":60}
    assert len(data) == {"smoke":6, "regression":72, "complete":566}[cfg["level"]]
    return data


def history(cfg, ids):
    from stage_anchor_mix import HISTORY
    from study import select_paths
    from verify_run import readlines
    need, out = set(ids), {}
    assert len(need) == len(ids)
    for path in select_paths([HISTORY[cfg["level"]]]):
        for r in readlines(path):
            if r["id"] in need:
                assert r["id"] not in out and r["role"] == "A" and r["arm"] == "offline_114"
                out[r["id"]] = r
    assert set(out) == need
    return out


def part(x, rows):
    return sha_tensor(x[rows]) if rows else None


def blocks(new, anchors, inner, outer, q):
    """Verify every inner block and the unchanged-column/unchanged-row identities."""
    witness, score = new["blocks"], new["scores"]
    assert set(witness) == set(score) == set(KEYS)
    assert len(inner)+len(outer) == 192 and not set(inner).intersection(outer)
    for key in KEYS:
        a, b = key
        w = witness[key]
        assert set(w) == {"active","inner","outer"}
        assert w["active"] == score[key]["active_sha"] and valid_hash(w["active"])
        assert w["inner"] == part(anchors[a], inner)
        assert w["outer"] == witness["Q"+b]["outer"]
        if b == "Q":
            assert w["outer"] == part(q, outer)
        if outer:
            assert valid_hash(w["outer"])
        else:
            assert w["outer"] is None and w["active"] == witness[a+"Q"]["active"]
        if not inner:
            assert w["active"] == witness["Q"+b]["active"]
    # If both content blocks coincide the complete read must agree as well.
    known = {}
    for key in KEYS:
        w = witness[key]
        assert known.setdefault((w["inner"],w["outer"]), w["active"]) == w["active"]
    assert len(known) == len({w["active"] for w in witness.values()})


def bind_outer(witness, drop, length):
    """Anchor each column in R114/D133's independent, contiguous R-minus-union digest."""
    assert length == drop["k"]
    for key in KEYS:
        side = {"Q":"base", **SIDES}[key[1]]
        source = drop[side]
        assert (source is None) == (length == 0)
        assert witness[key]["outer"] == (source["active_sha"] if length else None)


def check_pair(new, old, donor, base, ids, q, reading):
    assert new["donor"] == old["donor"] == donor and new["status"] == old["status"]
    assert new["reference"] == digest(old)
    if new["status"] != "ok":
        assert new["status"] == "insufficient_controls" and set(new) == {"donor","status","reference"}
        return 0
    union = set(old["treated"]) | set(old["control"])
    inner, outer = ([i for i in ids if (i in union) == inside] for inside in (True,False))
    anchors = {"Q":q}
    original = {"QQ":base}
    assert set(new["towers"]) == set(SIDES)
    assert set(new["energy"]) == {"treated_energy","control_energy"}
    for letter, side in SIDES.items():
        assert len(set(ids).intersection(old[side]))*2 == len(inner)
        tower = old[side+"_tower"]
        assert new["towers"][letter] == digest(tower)
        anchor = anchors[letter] = local_tensor(tower, old[side], q)
        delta = anchor[ids].double()-q[ids].double()
        assert isclose((delta*delta).sum().item(), new["energy"][side+"_energy"], rel_tol=1e-12, abs_tol=0)
        scores = old[side+"_scores"]["R"]
        original[letter+"Q"], original["Q"+letter] = scores["local"], scores["common"]
    blocks(new, anchors, inner, outer, q)
    bind_outer(new["blocks"], old["drop"]["R"], len(outer))
    assert new["scores"]["QQ"] == base
    for key in KEYS[1:]:
        score = new["scores"][key]
        reading.check(score, ids, f"{donor}/{key}", anchors[key[0]] if key[1] == "Q" else None)
        if key in original:
            assert all(score[k] == original[key][k] for k in ("yes","no","score","position_hash","active_sha"))
    return 2


def signature(row):
    # Reference hashes are batch-specific as R114s/v run without read deduplication.
    return comparable({k:[{i:y for i,y in s.items() if i!="reference"} for s in v] if k=="swaps" else v
                       for k,v in row.items() if k!="reference"})


def check(root, f):
    from control import E
    from partition_verify import load_prompt
    from stage_anchor_mix import HISTORY
    from study import select_paths
    from verify_run import readlines, state_for
    from worker import get_cache
    cfg = f["config"]
    validate(cfg)
    data = records(cfg)
    ids = [x["id"] for x in data]
    ref = history(cfg, ids)
    layouts = load_layouts(cfg, ids)
    support = grouped(rows(["support"]))
    prompt = get_cache(cfg["reference_run"])
    prior = {}
    if cfg["repeat_parent"]:
        for path in select_paths([cfg["repeat_parent"]]):
            for old in readlines(path):
                if old["id"] in ref:
                    assert old["id"] not in prior
                    prior[old["id"]] = old
    repeated = len(prior)
    if cfg["repeat_parent"]:
        assert repeated == len(set(ids).intersection(x["id"] for x in rows(
            ["smoke" if cfg["level"]=="regression" else "regression"])))
    files = sorted(root.glob("attempt-001/shard-*/predictions.jsonl"))
    assert len(files) == len(get(root/"state.json")["workers"])
    parent, previous, _ = state_for(HISTORY[cfg["level"]])
    source_meta = {}
    from study import info
    assert info(HISTORY[cfg["level"]])[0] == parent
    # info binds every done.json to the accepted review; bind the auxiliary donor logs too.
    for log in sorted(parent.glob("attempt-001/shard-*/donors.jsonl")):
        assert sha(log) == get(log.parent/"done.json")["files"][str(log)]["sha256"]
        for item in readlines(log):
            assert source_meta.setdefault(item["product"],item) == item
    assert set(grouped(data)) <= source_meta.keys()
    for k in ("propagation_worker.py","propagation_input.py","propagation_verify.py",
              "carrier_worker.py","carrier_verify.py","swap_matched.py"):
        assert previous["code"][k] == f["code"][k] == sha(E/k)
    if cfg["repeat_parent"]:
        p = state_for(cfg["repeat_parent"])[1]
        for k in ("anchor_mix_worker.py","anchor_mix_verify.py","records/R137.md"):
            assert p["code"][k] == f["code"][k]
    total_calls = total_interventions = old_checks = skipped = 0
    donor_proof = {}
    for i, path in enumerate(files):
        subset = sorted(data[i::len(files)], key=product)
        log, metadata = get(path.parent/"done.json"), path.parent/"donors.jsonl"
        assert set(log["files"]) == {str(path),str(metadata)}
        assert log["study"] == "R137" and log["audit"] == cfg["audit"]
        assert log["images"] == log["rows"] == len(subset)
        assert log["id_hash"] == digest([s["id"] for s in subset])
        order = []
        for record in readlines(metadata):
            name = record["product"]
            order.append(name)
            assert record == source_meta[name]
            if name not in donor_proof:
                donor_inputs(name, record["donors"], support[name],"R111",[],[])
            assert donor_proof.setdefault(name,record)==record
        assert order == list(grouped(subset))
        count = interventions = 0
        for s,row in zip(subset, readlines(path), strict=True):
            sid = s["id"]
            old, g = ref.pop(sid), layouts.pop(sid)
            assert row["arm"] == ARM and row["reference"] == digest(old)
            assert all(row[k] == old[k] == s[k] for k in ("id","role","sha256"))
            assert old["branch"] == g["branch"] == row["branch"]
            assert g["sha256"] == prompt[sid]["image"] == row["sha256"]
            q,pos,qpos = load_prompt(sid, prompt[sid])
            reading = Reads(cfg["audit"],pos,qpos)
            ids_r = g["R"]
            reading.check(row["base"],ids_r,"R",q)
            assert all(row["base"][k] == old["base"]["R"][k]
                       for k in ("yes","no","score","position_hash","active_sha"))
            active = s["label"] if cfg["audit"] else s["tiny"]
            assert len(row["swaps"]) == len(old["swaps"]) == 2*int(active)
            for j, rec in enumerate(row["swaps"]):
                source = old["swaps"][j]
                ok = accepted_pair(source,set(ids_r),set(g["M"]),set(s["target"][0]))
                n = check_pair(rec, source, j, row["base"], ids_r, q, reading)
                assert n == 2*int(ok)
                interventions += n
                skipped += int(not ok)
            if sid in prior:
                assert signature(prior.pop(sid)) == signature(row)
            assert row["primary"] == reading.calls
            count += reading.calls
            old_checks += 1
        assert count == log["primary_forwards"] and interventions == log["interventions"]
        total_calls += count
        total_interventions += interventions
    assert not ref and not layouts and not prior
    if not cfg["audit"]:
        assert (old_checks,total_interventions,skipped)==(566,2260,2)
    return dict(images=len(data), repeated=repeated, products=len(donor_proof),
                primary_forwards=total_calls, interventions=total_interventions,
                original_matches=old_checks, source_replays=old_checks+2*total_interventions,
                crossed_readouts=2*total_interventions, insufficient_controls=skipped,
                block_checks=9*(total_interventions//2))
