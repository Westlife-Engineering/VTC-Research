"""Terminal E003 development snapshots. No new latency cohort and no timing imputation."""
from __future__ import annotations

import json
from pathlib import Path
import re
import sys

import control
import depth_plan as depth
import evidence_frontier as prev
import frontier as f
import packed_plan as packed
import phase_plan as phase


GROUPS = {"S138": (packed.QUALITY, packed.BASE),
          "S139": (depth.ARMS, [*depth.LAYOUTS.values(), *depth.EXTRA]),
          "S140": (phase.ARMS, phase.REFS)}
ALIASES = {prev.PARENT: prev.PHYSICAL, "r94_11": prev.PHYSICAL}
CLOCKS = {"TA01", "TA03", "TA05", "TA07"}
RETRIEVAL = ("h_real", "branches", "actions", "merger_n32", "middle_8_16_24", "selector", "edge",
             "vision_rows", "retrieval_basis", "bank_features_B32", "merger_pairs32", "middle_pairs32",
             "retrieval_MAC32", "vision_layer_rows", "vision_global_pairs")


def lm(segments, *, rewind=0, selection=0):
    """Each pair is visual width, layer evaluations. Count the 37 nonvisual rows each time."""
    assert all(0 <= v <= 576 and d > 0 for v, d in segments)
    assert sum(d for _, d in segments) == 28 + rewind
    last = segments[-1][0]
    return dict(k=last, initial_visual=segments[0][0], selection_steps=selection, rewind_layers=rewind,
                lm_visual_schedule="|".join(f"{v}x{d}" for v, d in segments),
                visual_layer_rows=sum(v*d for v, d in segments),
                lm_layer_rows=sum((v+37)*d for v, d in segments),
                lm_dense_pairs=sum((v+37)**2*d for v, d in segments), projected_rows=37+last)


def local(packed_windows):
    """Nominal dense QK plus AV dimensions. No claim about skipped instructions."""
    pairs = 28*(36*64**2 if packed_windows else 2304**2)
    return dict(vision_local_pairs=pairs, vision_local_QK_AV_MAC=2*1280*pairs,
                vision_dense_local_QK_AV_MAC=2*1280*28*2304**2)


def directed(arm):
    mode = arm.removeprefix("m105_")
    k = {"pre123":123, "pre124":124, "none":0}.get(mode, 48)
    extra = 4 if mode.startswith("rewind_") else 0
    segments = [(k,28)] if mode.startswith("pre") else [(576,4),(k,24+extra)]
    probe = mode in {"mass", "pos", "neg", "abs", "rewind_mass", "rewind_pos"}
    return dict(**lm(segments, rewind=extra), probe_queries=int(probe), probe_reference_bytes=14336*int(probe))


def path(arm):
    """Return layout parent, new protocol, variant, shape. In particular thin pays all 192 steps."""
    if arm in packed.QUALITY:
        base = packed.base(arm)
        n = 576 if base == "Full" else 192
        return base, "R138", "packed_windows", lm([(n,28)], selection=0 if n == 576 else 192)
    if arm in phase.ARMS:
        return phase.NATIVE, "R140", arm.split("_")[1], lm([(192,28)])
    assert arm in depth.ARMS
    _, layout, mode = arm.split("_")
    spec = depth.schedule(layout, mode)
    d = int(mode[4:])
    start = 576 if layout == "F" else 192
    segments = [(start,d), (0,28-d)] if mode.startswith("stop") else [(192*d//28,28)]
    schedule = lm(segments, selection=0 if layout == "F" else 192)
    assert spec["visual"] == schedule["initial_visual"] and spec["projected"] == schedule["projected_rows"]
    assert all(schedule[k] == spec[k] for k in ("visual_layer_rows", "lm_layer_rows", "lm_dense_pairs"))
    return depth.LAYOUTS[layout], "R139", mode, schedule


def cost(arm, q, candidates):
    base, protocol, mode, schedule = path(arm)
    # An inventory lacking TA05 has no r94 implementation row. R69 uses the identical physical bank.
    source = prev.PARENT if base == "r94_11" and base not in candidates else base
    parent = candidates[source]
    assert parent["quality_id"] == ALIASES.get(base, base)
    identity = q[parent["quality_id"]]
    assert tuple(int(parent[k]) for k in f.QKEYS) == identity
    row = {k:parent[k] for k in RETRIEVAL}
    assert (int(row["edge"]), row["vision_rows"], row["vision_layer_rows"]) == (672,2304,32*2304)
    n = 32 if base in ALIASES else 16 if base == "ag_random_16" else 0
    taps = 3 if base in ALIASES else 0
    assert int(row["merger_n32"]) == n and row["middle_8_16_24"] == ("ttt" if taps else "---")
    assert row["bank_features_B32"] == 2*n*576*(3584+taps*1280)
    assert row["merger_pairs32"] == n*576**2 and row["middle_pairs32"] == n*576*2304*taps
    assert row["retrieval_MAC32"] == row["merger_pairs32"]*3584 + row["middle_pairs32"]*1280
    if protocol == "R140":
        row["selector"] = "fixed_grid"
    row.update(arm=arm, quality_id=arm, path=protocol, layout=base if protocol != "R140" else "mod3",
               modifier=mode, **schedule, **local(protocol == "R138"))
    row.update(dict(zip(f.QKEYS, q[arm], strict=True)), p61_guard=int(f.guard(q[arm], q[f.P])),
               merger_guard=int(f.guard(q[arm], q[f.M])))
    return row


def join(tag, evidence, q, paths):
    new, parents = GROUPS[tag]
    scores, exports = f.gather(evidence, [tag])
    assert set(scores) == set(new) | set(parents) and not set(new).intersection(q)
    assert len(scores) == len(new)+len(parents)
    for a in parents:
        canonical = ALIASES.get(a, a)
        assert q[canonical] == scores[a], (tag, a, canonical)
    for a, hits in scores.items():
        canonical = ALIASES.get(a, a)
        assert q.setdefault(canonical, hits) == hits and exports[a] == [tag]
        assert tag not in paths.setdefault(canonical, [])
        paths[canonical].append(tag)


def family(tag, arms):
    """Membership of each published count, independent of repeated reference exposures."""
    if tag in GROUPS:
        return set(GROUPS[tag][0])
    groups = dict(S109=prev.BUDGET, S110=prev.TEMPLATE, S115=prev.ROTATE, S122=prev.RESOLUTION,
                  D107={"adjacent","nonadjacent","adjacent_AP192_and","nonadjacent_AP192_and"},
                  D118=prev.PEAK, D116=prev.TRANSPORT, D117a=prev.CASCADE, D121=prev.JOINT,
                  SV02={"resize532"})
    if tag in groups:
        return groups[tag]
    if tag in ("D112","D113a"):
        return {a for a in arms if a.startswith("e112_" if tag == "D112" else "e113_")
                or (tag == "D113a" and a == "pool69")}
    assert tag in ("S97", "S104", "S105", "S108"), tag
    return {a for a in arms if a.startswith("m"+tag[1:]+"_")}


def rerank(q, paths, binary, families):
    """All and sub-scope fronts are recomputed. Family counts refer to the all-method front."""
    rows = list(f.qrows(q, paths))
    language = list(f.qrows({a:v for a,v in q.items() if a not in binary}, paths))
    fixed = list(f.qrows({a:v for a,v in q.items() if a not in prev.BRACKET}, paths))
    lm_front = {r["arm"]:r["quality_front"] for r in language}
    unrestricted = {r["arm"]:r["quality_front"] for r in fixed}
    other = []
    for r in rows:
        a = r["arm"]
        r["no_bracket_front"] = unrestricted.get(a, "")
        if a in binary:
            r["scope"] = "independent_binary_replay"
            other.append({**binary[a], **r})
        else:
            r.update(scope="dataset_bracket" if a in prev.BRACKET else "language", language_front=lm_front[a])
    assert len(other) == len(binary) and len(other)+len(language) == len(rows)
    counts = {k:prev.counts(v) for k,v in (("language", language), ("binary", other),
                                           ("no_bracket", fixed), ("all", rows))}
    for tag, members in families.items():
        assert members and members <= q.keys()
        counts[tag] = prev.counts([r for r in rows if r["arm"] in members])
    return rows, other, counts


def inventory(tags, times):
    assert "S105" in tags and len(set(tags)) == len(tags)
    assert set(times) <= CLOCKS and len(set(times)) == len(times) > 0
    existing = [t for t in tags if t not in GROUPS]
    tables, evidence, summary, cohorts = prev.inventory(existing, times)
    initial = tables["inventory"]
    q = {r["arm"]:tuple(int(r[k]) for k in f.QKEYS) for r in initial}
    paths = {r["arm"]:r["exports"].split("|") for r in initial}
    binary = {r["arm"]:r for r in tables["binary"]}
    candidates = {r["arm"]:r for r in tables["candidates"]}
    assert len(initial) == len(q) and not q.keys() & ALIASES.keys() and prev.PHYSICAL in q
    assert set(cohorts) == set(times)
    members = {t:family(t, q) for t in [*existing, "D107"]}
    for tag, keys in members.items():
        assert summary[tag] == prev.counts([r for r in initial if r["arm"] in keys]), tag
    assert len(members["S105"]) == 13
    for a in members["S105"] | set(packed.BASE) | {prev.PARENT, phase.NATIVE}:
        if a == "r94_11" and "TA05" not in times:
            continue
        r = candidates[a]
        assert r["quality_id"] == ALIASES.get(a, a)
        sched = directed(a) if a in members["S105"] else lm([(int(r["k"]),28)],
                 selection=192 if a in ALIASES or a == phase.SIMPLE else 0)
        for k, value in {**sched, **local(False)}.items():
            if k in r:
                assert int(r[k]) == value, (a,k)
            else:
                r[k] = value
    for tag in tags:
        if tag not in GROUPS:
            continue
        join(tag, evidence, q, paths)
        members[tag] = family(tag, q)
        for a in sorted(members[tag]):
            assert a not in candidates
            record = cost(a, q, candidates)
            candidates[a] = record
            tables["candidates"].append(record)
    rows, other, counts = rerank(q, paths, binary, members)
    assert len(rows) == len(initial)+sum(len(members[t]) for t in GROUPS if t in tags)
    assert len(candidates) == len(tables["candidates"])
    assert not {r["arm"] for r in tables["measured"]} & (q.keys() - {r["arm"] for r in initial})
    summary.update(counts)
    tables.update(inventory=rows, binary=other)
    return tables, evidence, summary, cohorts


def provenance(tags):
    """Lock the previous source list, the added readers, and designs actually used."""
    files = [prev.old.B01, prev.old.REF, Path(__file__), f.E/"test_terminal_frontier.py",
             f.E/"TERMINAL_FRONTIER.md"]
    files.extend(Path(m.__file__) for m in (f, prev.old, prev.gl, prev.close, prev, control, packed, depth, phase))
    for tag in ["S105", *(t for t in tags if t in GROUPS)]:
        score_path = f.CONFIG/(tag+".json")
        score = json.loads(score_path.read_text())
        design_path = f.E/score["design"]
        job_path = f.CONFIG/(score["pred"][-1]+".json")
        job = json.loads(job_path.read_text())
        design = json.loads(design_path.read_text())
        assert score["name"] == tag and score["program"] == "paired.py"
        assert job["name"] == score["pred"][-1] and job["samples"] == ["A","calibration"]
        if tag == "S105":
            assert set(job["schedule"]) == set(job["arms"]) == family(tag, design["arms"])
            for arm, record in job["schedule"].items():
                info = directed(arm)
                assert all(info[k] == record[k] for k in ("k","lm_layer_rows","lm_dense_pairs","visual_layer_rows"))
                assert info["projected_rows"] == record["projected"]
        else:
            new, parents = GROUPS[tag]
            assert set(job["arms"]) == set(new) and set(design["arms"]) == set(new) | set(parents)
            if tag == "S139":
                assert job["schedule"] == {depth.arm(l,m):depth.schedule(l,m)
                                           for l in depth.LAYOUTS for m in depth.modes(l)}
            if tag == "S140":
                assert job["positions"] == phase.POSITIONS
        files.extend([score_path, design_path, job_path])
    stamps = {p.name:f.digest(p) for p in files}
    assert len(stamps) == len(files)
    return stamps


def publish(name, tags, times):
    assert name == "review" or re.fullmatch("GL[0-9]+", name)
    tables, evidence, summary, cohorts = inventory(tags, times)
    stamps = provenance(tags)
    print(summary, cohorts, flush=True)
    if name == "review":
        return
    folder = f.BASE/name
    folder.mkdir(exist_ok=False)
    payload = {k+".csv":f.write(folder,k,rows) for k,rows in tables.items()}
    command = '"$PY" -B terminal_frontier.py '+name+" "+",".join(tags)+" "+",".join(times)
    doc = dict(tables=payload, counts=summary, timing=cohorts, sources=evidence, config=stamps, command=command)
    (folder/"source.json").write_text(json.dumps(doc, indent=2, sort_keys=True)+"\n")


if __name__ == "__main__":
    with control.lock("timing", shared=True):
        publish(sys.argv[1], sys.argv[2].split(","), sys.argv[3].split(","))
