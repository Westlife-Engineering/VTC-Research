"""Independent CPU audit of AD comparator relay from grafted regions and output windows."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
import math
from pathlib import Path

from .config import digest
from .inc_paths import REGIONS, SIDES, BANDS, WHOLE, arguments, design, pair_list, parents, same
from .inc_relay_check import describe, read_jsonl, require
from .runlog import write_json
from .scoring import READINGS, binary_reading

CELLS = ("NN", "VN", "NV", "VV")


def validate(pid, data, graft, relay):
    require(set(data) == {x[0] for x in design()}, f"incomplete design {pid}")
    hashes = graft["end:NN"]["selection"]["hashes"]
    start = relay["entry:NN"]["query_start"] + 576
    for setting, receiver, trajectory, band in design():
        row = data[setting]
        a, b = trajectory.split(":")
        origin = graft[trajectory]
        prompt = origin if receiver is None else relay["entry:"+receiver+"N"]
        label = pid+" "+setting
        require(row["key"] == [pid, setting] and row["pair_id"] == pid and row["setting"] == setting
                and row["status"] == "passed" and row["arm"] == "ad-paths" and row["support"] == "R1"
                and "truth_letter" not in row and "truth_semantic" not in row, "key or label "+label)
        require(all(row[k] == prompt[k] for k in ("question_id", "kind", "view_id", "body_sha256",
                                                 "input", "product", "camera", "role")), "receiver "+label)
        require(row["selection"] == dict(receiver=receiver, trajectory=trajectory, band=list(band) if band else None,
                                         start=start, end=start+100, clamp="N", donor_raw=origin["selection"]["mixed"],
                                         cmp=hashes["cmp"]["N"], pos=hashes["positions"]), "slot "+label)
        hook, ans = row["intervention"], row["answer"]
        yes, no = row["scores"]["Yes"], row["scores"]["No"]
        require(abs(math.exp(yes)+math.exp(no)-1) < 1e-5 and row["margin"] == yes-no
                and hook["layers"] == 28 and hook["decode_steps"] == ans["steps"]-1
                and ans["decode_ok"] and 0 < len(ans["ids"]) == ans["steps"] <= 32
                and ans["ids"][0] == ans["first_token"]
                and (ans["bf16_tie"] or ans["library_token"] == ans["first_token"]), "decode "+label)
        if not receiver:
            require(same(row, origin) and len(hook["capture_sha256"]) == 64, "graft mismatch "+label)
            continue
        own = "end:"+receiver*2
        require(hook["receiver_sha256"] == data["capture:"+own]["intervention"]["capture_sha256"]
                and hook["donor_sha256"] == data["capture:"+trajectory]["intervention"]["capture_sha256"],
                "trajectory hash "+label)
        changes, diffs, gaps = hook["changed"], hook["from_receiver"], hook["max_abs"]
        require(len(changes) == len(diffs) == len(gaps) == 28 and not changes[0] and not diffs[0]
                and all(0 <= d <= 100 and 0 <= n <= 100 and g >= 0 and math.isfinite(g)
                        and (n == 0) == (g == 0) for n, d, g in zip(changes, diffs, gaps)), "layer counts "+label)
        if band == WHOLE and a == "end":
            prior = relay[f"cmp:{receiver}N<-{b[0]}N"]
            require(same(row, prior) and changes == prior["intervention"]["changed"], "relay mismatch "+label)
            if trajectory == own:
                require(not any(changes+diffs), "identity "+label)
        elif band != WHOLE:
            # Before a band the runs coincide. The first subsequent layer may
            # need to undo the residual update induced by the final donor layer.
            full = data["all:"+receiver+":"+trajectory]["intervention"]["from_receiver"]
            lo, hi = band
            require(diffs == [n if lo <= i <= hi else 0 for i, n in enumerate(full, 1)]
                    and not any(changes[:lo-1]) and not any(changes[hi+1:]), "window restoration "+label)


def decompose(values):
    nn, vn, nv, vv = values
    local = ((vn-nn)+(vv-nv))/2
    return dict(insert=vn-nn, remove=vv-nv, local=local, outside=vv-nn-local,
                interaction=vv-vn-nv+nn, total=vv-nn)


def detail(pid, rows, graft, cohort):
    info = graft["end:NN"]["pair_info"]
    first = {k: binary_reading(v["answer"], "first-token") or "invalid" for k, v in rows.items()}
    margin = {k: v["margin"] for k, v in rows.items()}
    effects, bands, changes, off = {}, {}, {}, []
    for r in SIDES:
        base = f"all:{r}:end:"
        own = base+r*2
        sign = 1 if r == "N" else -1
        for region in REGIONS:
            keys = [f"all:{r}:"+("end" if s[0] == s[1] else region)+":"+s for s in CELLS]
            e = decompose([margin[k] for k in keys])
            effects[r+"/"+region] = e
            changes[r+"/"+region] = [first[k] for k in keys]
        for alt in REGIONS[1:]:
            x, y = effects[r+"/mask"], effects[r+"/"+alt]
            effects[r+"/mask-"+alt] = {k: x[k]-y[k] for k in x}
        for lo, hi in BANDS:
            k = f"L{lo}-{hi}:{r}"
            bands[k] = sign*(margin[k]-margin[own])
            changes[k] = first[own]+"->"+first[k]
        bands["all:"+r] = effects[r+"/mask"]["total"]
        bands["residual:"+r] = bands["all:"+r]-sum(bands[f"L{lo}-{hi}:{r}"] for lo, hi in BANDS)
    for key, item in rows.items():
        sel = item["selection"]
        if (sel["receiver"] and sel["trajectory"] != "end:"+sel["receiver"]*2
                and not any(item["intervention"]["from_receiver"])):
            off.append(key)
    return dict(pair_id=pid, product=rows["capture:end:NN"]["product"], camera=rows["capture:end:NN"]["camera"],
                area=info["area"], defect=info["defect"], mask_size=info["mask_size"], batch=cohort.get(pid, "other"),
                match_mae=info["matching"]["mae"], effects=effects, bands=bands, first=changes, unchanged=off,
                ties=[k for k, v in rows.items() if v["answer"]["bf16_tie"]])


def summarize(cases):
    effects = {k: {metric: describe([x["effects"][k][metric] for x in cases]) for metric in e}
               for k, e in cases[0]["effects"].items()}
    bands = {k: describe([x["bands"][k] for x in cases]) for k in cases[0]["bands"]}
    first = {}
    for k, value in cases[0]["first"].items():
        seq = [x["first"][k] for x in cases]
        if isinstance(value, list):
            first[k] = {name: dict(Counter(x[i]+"->"+x[j] for x in seq))
                        for name, i, j in (("insert", 0, 1), ("restore", 2, 3))}
        else:
            first[k] = dict(Counter(seq))
    return dict(n=len(cases), effects=effects, bands=bands, first=first,
                unchanged=sum(len(x["unchanged"]) for x in cases), ties=sum(len(x["ties"]) for x in cases))


def audit(args):
    ids = pair_list(args.pairs)
    graft, relay, expected = parents(args, ids)
    found, files = defaultdict(dict), {}
    readings = {k: Counter() for k in READINGS}
    library_changes = 0
    for run in args.runs:
        path = run/"answers/paths.jsonl"
        hashes, shard = set(), set()
        for row in read_jsonl(path):
            pid = row["pair_id"]
            s = row["setting"]
            require(pid in ids and s not in found[pid], f"duplicate or unexpected {pid} {s}")
            p = row["provenance"]
            require(all(p[k] == expected[k] for k in ("implementation", "source", "manifest", "main"))
                    and all(p[t] and all(expected[t].get(k) == v for k, v in p[t].items()) for t in ("graft", "relay")),
                    "provenance mismatch")
            hashes.add(p["pairs"])
            shard.add(pid)
            found[pid][s] = row
            for reading, counts in readings.items():
                counts[binary_reading(row["answer"], reading) or "invalid"] += 1
            library_changes += row["answer"]["first_token"] != row["answer"]["library_token"]
        require(len(hashes) == 1 and all(len(found[k]) == len(list(design())) for k in shard), "incomplete shard")
        files[str(path)] = dict(sha256=digest(path), pairs=len(shard), pairs_sha256=hashes.pop())
    require(set(found) == set(ids), "pair coverage incomplete")
    cohorts = json.loads((args.source/"data/manifest.json").read_text())["cohorts"]
    batch = {pid: k for k in ("deep_1", "deep_2") for pid in cohorts[k]}
    cases = []
    for pid in ids:
        validate(pid, found[pid], graft[pid], relay[pid])
        cases.append(detail(pid, found[pid], graft[pid], batch))
    return dict(status="passed", files=files, provenance=expected, pairs=len(ids), rows=sum(map(len, found.values())),
                pairs_sha256=digest(args.pairs), readings=readings, library_changes=library_changes,
                definitions=dict(order=list(CELLS), first="local, outside donor; receiver fixed. No labels.",
                                 local="((VN-NN)+(VV-NV))/2", outside="VV-NN-local",
                                 interaction="VV-VN-NV+NN", insert="VN-NN", remove="VV-NV",
                                 bands="N: switched minus own. V: own minus switched. All other layers restore own.",
                                 residual="all minus sum of isolated bands, no additivity assumption",
                                 unchanged="nonidentity trajectory switches with zero changed rows vs receiver"),
                overall=summarize(cases), cases=cases,
                **{"by_"+field: {v: summarize([x for x in cases if x[field] == v])
                                 for v in sorted({x[field] for x in cases})} for field in ("batch", "area")})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    arguments(parser)
    parser.add_argument("--runs", type=Path, nargs="+", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    path = args.out.resolve()
    require(path.suffix == ".json" and path != args.pairs.resolve()
            and not any(x.resolve() in path.parents for x in (args.source, args.graft, args.relay)), "unsafe output path")
    result = audit(args)
    write_json(path, result)
    print(f"verified {result['pairs']} pairs / {result['rows']} rows")


if __name__ == "__main__":
    main()
