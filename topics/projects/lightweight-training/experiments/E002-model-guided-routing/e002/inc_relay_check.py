"""CPU-only coverage, provenance, controls and crossed-margin summaries for AD relay shards."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
import math
from pathlib import Path
import statistics

from . import inc_relay as relay
from .config import NO, YES, digest
from .runlog import write_json
from .scoring import READINGS, binary_reading


def require(test, reason):
    if not test:
        raise ValueError(reason)


def read_jsonl(path):
    with path.open() as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


def check_pair(pair, rows, parents):
    """Verify row counts, source endpoints, receiver and donor identities and actual intervention."""
    pid = pair["pair_id"]
    require(set(rows) == set(relay.SETTINGS), f"missing/extra cells {pid}")
    root = rows["entry:NN"]
    start = root["query_start"]
    bounds = dict(entry=(start, start + 676), raw=(start, start + 576), cmp=(start + 576, start + 676))
    views = {"N": pair["normal"]["view_id"], "V": pair["visible"]["view_id"]}
    for setting, row in rows.items():
        label = f"{pid} {setting}"
        slot, path = setting.split(":")
        receiver, _, donor = path.partition("<-")
        a, b = receiver
        answer, info = row["answer"], row["intervention"]
        parent = parents[views[a] + "::binary"]
        require(row["key"] == [pid, setting] and row["status"] == "passed" and row["test"] == "inc-relay"
                and row["setting"] == setting and row["pair_id"] == pid and row["views"] == views
                and row["support"] == "R1" and row["ref_view"] == pair["support"]["R1"]
                and row["query_start"] == start and row["area_visible"] == pair["visible"]["area_bin"],
                "bad ID or support " + label)
        require(all(row[x] == parent[x] for x in ("question_id", "body_sha256", "kind", "role", "view_id",
                                                 "camera", "product", "input", "truth_letter", "pair_id")),
                "prompt or receiver " + label)
        lo, hi = bounds[slot]
        require(row["selection"] == dict(receiver=receiver, donor=donor or None, slot=slot, start=lo, end=hi)
                and row["input"]["rows_query"] == row["input"]["rows_ref"] == 676
                and row["input"]["length"] > start + 676 and start >= 676
                and row["reference_sha256"] == root["reference_sha256"]
                and row["pos_sha256"] == root["pos_sha256"]
                and row["input_sha256"] == {"raw": rows["entry:"+a+a]["input_sha256"]["raw"],
                                            "cmp": rows["entry:"+b+b]["input_sha256"]["cmp"]},
                "slot, coordinates or input mismatch " + label)
        yes, no = row["scores"]["Yes"], row["scores"]["No"]
        require(abs(math.exp(yes) + math.exp(no) - 1) < 1e-5 and row["margin"] == yes - no
                and answer["first_token"] == answer["ids"][0] and answer["decode_ok"]
                and 0 < answer["steps"] == len(answer["ids"]) <= 32 and info["layers"] == 28
                and info["decode_steps"] == answer["steps"] - 1
                and answer["first_in_candidates"] == (answer["first_token"] in (YES, NO))
                and (answer["first_token"] == answer["library_token"] or answer["bf16_tie"]),
                "score or decode mismatch " + label)
        if slot == "entry":
            if a == b:
                require(relay.same(row, parent), "parent endpoint mismatch " + label)
            continue
        changed = info["changed"]
        require(len(changed) == len(info["max_abs"]) == 28 and
                all(0 <= n <= hi - lo and math.isfinite(d) and d >= 0 and (n > 0) == (d > 0)
                    for n, d in zip(changed, info["max_abs"])), "change accounting " + label)
        if donor == receiver or slot == "raw":
            require(not any(changed) and relay.same(row, rows["entry:"+receiver]), "negative control " + label)
        else:
            same_first = row["input_sha256"]["cmp"] == rows["entry:"+donor]["input_sha256"]["cmp"]
            require((changed[0] == 0) == same_first, "first-layer comparison donor " + label)
            if donor[1] == b:
                require(not changed[0], "fixed comparison changed at input " + label)


def tables(rows):
    yield "entry", [rows["entry:"+x] for x in ("NN", "NV", "VN", "VV")]
    for name, (x, y) in relay.TABLES.items():
        yield name, [rows[f"cmp:{a}<-{b}"] for a in (x, y) for b in (x, y)]


def effects(cells):
    """Row = raw donor, column = comparison donor, from N toward V."""
    nn, nv, vn, vv = [x["margin"] for x in cells]
    cmp_n, cmp_v = nv - nn, vv - vn
    raw_n, raw_v = vn - nn, vv - nv
    return dict(cmp_n=cmp_n, cmp_v=cmp_v, raw_n=raw_n, raw_v=raw_v,
                cmp_mean=(cmp_n+cmp_v)/2, raw_mean=(raw_n+raw_v)/2, interaction=cmp_v-cmp_n,
                D=vv-nn, D_cross=vn-nv, C=(vv+nn)/2, C_cross=(vn+nv)/2)


def describe(xs):
    return dict(median=statistics.median(xs), mean=statistics.mean(xs), positive=sum(x > 0 for x in xs),
                negative=sum(x < 0 for x in xs), zero=xs.count(0))


def summary(cases):
    result = {}
    for name in cases[0]["tables"]:
        cells = [x["tables"][name] for x in cases]
        readings = {}
        for reading in (*READINGS, "library"):
            counts = Counter()
            for item in cells:
                nn, nv, vn, vv = item[reading]
                for side, before, after in [("N", nn, nv), ("V", vv, vn)]:
                    counts[f"{side}/{before}->{after}"] += 1
            readings[reading] = dict(counts)
        result[name] = dict(n=len(cases), transitions=readings,
                            any_tie=sum(any(x["ties"]) for x in cells),
                            offdiag_unchanged=sum(x["unchanged"] for x in cells),
                            effects={key: describe([x["effects"][key] for x in cells])
                                     for key in cells[0]["effects"]})
    return result


def details(rows):
    out = {}
    for name, cells in tables(rows):
        answers = [x["answer"] for x in cells]
        readings = {r: [binary_reading(a, r) or "invalid" for a in answers] for r in READINGS}
        readings["library"] = [{YES: "Yes", NO: "No"}.get(a["library_token"], "invalid") for a in answers]
        out[name] = dict(readings, effects=effects(cells), ties=[a["bf16_tie"] for a in answers],
                                    margins=[x["margin"] for x in cells],
                                    unchanged=sum(not any(cells[i]["intervention"]["changed"])
                                                  for i in (1, 2)) if name != "entry" else 0)
    return out


def audit(source, ids, runs):
    expected = dict(source=str(source), schema=relay.SCHEMA, manifest_sha256=digest(source/"data/MANIFEST.sha256"),
                    relay_sha256=digest(relay.__file__), parent_sha256=digest(source/"answers/main.jsonl"))
    pairs = {p["pair_id"]: p for p in read_jsonl(source/"data/pairs.jsonl")}
    parents = relay.parent_bases(source, set(ids))
    manifest = json.loads((source/"data/manifest.json").read_text())
    cohort = {pid: label for label in ["deep_1", "deep_2"] for pid in manifest["cohorts"][label]}
    grouped, files = defaultdict(dict), []
    for run in runs:
        path = run/"answers/relay.jsonl"
        shard, hashes = set(), set()
        for row in read_jsonl(path):
            pid, key = row["pair_id"], row["setting"]
            require(all(row[k] == v for k, v in expected.items()), f"provenance mismatch {path}")
            require(pid in ids and key not in grouped[pid], f"unexpected or duplicate {pid} {key}")
            grouped[pid][key] = row
            shard.add(pid)
            hashes.add(row["pairs_sha256"])
        require(len(hashes) == 1 and all(len(grouped[pid]) == len(relay.SETTINGS) for pid in shard),
                f"mixed or incomplete shard {path}")
        files.append(dict(path=str(path), sha256=digest(path), pairs_sha256=hashes.pop(), pairs=len(shard)))
    require(set(grouped) == set(ids), "missing pairs")
    cases = []
    for pid in ids:
        rows, pair = grouped[pid], pairs[pid]
        check_pair(pair, rows, parents)
        cases.append(dict(pair_id=pid, product=pair["product"], camera=pair["camera"], area=pair["visible"]["area_bin"],
                          batch=cohort.get(pid, "other"), tables=details(rows)))
    return dict(status="passed", pairs=len(ids), rows=len(ids)*len(relay.SETTINGS), provenance=expected, files=files,
                definitions=dict(order=["NN", "NV", "VN", "VV"], directional="N normal to V visible",
                                 entry="row = input raw donor, column = input cmp donor",
                                 replay="row = raw donor, column = raw context of replayed cmp trajectory",
                                 natural="paired comparison input varies with its raw context",
                                 fixedN="comparison input from normal in both trajectories",
                                 fixedV="comparison input from visible in both trajectories",
                                 cmp_n="NV-NN", cmp_v="VV-VN", raw_n="VN-NN", raw_v="VV-NV",
                                 D="VV-NN", D_cross="VN-NV", C="(VV+NN)/2", C_cross="(VN+NV)/2",
                                 interaction="VV-VN-NV+NN", cmp_mean="(cmp_n+cmp_v)/2",
                                 raw_mean="(raw_n+raw_v)/2", transitions="N: NN to NV, V: VV to VN",
                                 offdiag_unchanged="off-diagonal interventions with zero changed rows in all layers",
                                 warning="Mixed donors used for diagnosis only, no new labels assigned."),
                overall=summary(cases), by_batch={b: summary([x for x in cases if x["batch"] == b])
                                                  for b in sorted({x["batch"] for x in cases})}, cases=cases)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--pairs", type=Path, required=True)
    parser.add_argument("--runs", type=Path, required=True, nargs="+")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    source = args.source.resolve(strict=True)
    out = args.out.resolve()
    require(out.suffix == ".json" and source not in out.parents and out != args.pairs.resolve(),
            "write a separate JSON summary outside the parent run")
    result = audit(source, relay.pair_list(args.pairs), args.runs)
    write_json(out, dict(result, pairs_sha256=digest(args.pairs)))
    print(f"verified {result['pairs']} pairs / {result['rows']} rows in {len(args.runs)} shards")


if __name__ == "__main__":
    main()
