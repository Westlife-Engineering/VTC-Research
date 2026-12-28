"""Freeze two disjoint A6 diagnostics from unused E001 train objects. CPU only."""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
from itertools import permutations
import json
import os
from pathlib import Path
import sys

from . import train_extension as base
from .data_build import LOCK, verify, key
from .score_io import check
from .tune_extension import A2

NAMES = ("a6_select", "a6_recheck")
N = 576
# Additional derivatives are checked against their parent by query AND support.
EXTRA = {
    "tune_plus_1536": "237ee73f324d345222e72e541992e0499e4cc98e6ad5c7c4d21d40b04875c281",
    "tune_random_384": "b118a785f2bd3fb4e3dddd9a43dd70b303eb07e80e7b767899734ab44d596de1",
    "tune_random_1536": "3f907ae9442769783430cf34374d8a6432de4c0bb9e497e8b52d5527a413a1e2",
    "tune_mixed_1536": "13dfc93d8a07eeda7d76285c0d97fd91d98ec143daedd37ced633b0ce87fc452",
    "j2_matched_384": "bd095af6457b287b9d9c438800ef870d078ba6ff3ef3ec21cecd454fb444b8f8",
    "j4_attribute_384": "68c4d7aae3739e836cd4880eca5b788d4e64799f5b84fcacd06cc21da5acc45c",
    "bind_warm": "6a77aca06f5118f3e568eadb5c70c873669c7269fcdab7e2d05117b577a3f606",
    "bind_tune": "d8b08b1b011914207171bccc8feacc778c5b6c52ba5863975cd4e87355feac04",
    "ip1_a": "f53c85776d4d5114a45ca7dd266095fdd4c94fc4e06688452e720bb74fc830d8",
    "ip1_b": "9045b70a7dffda127a8bc9ab6e1ab4b2f773107a1d4d3858d672acb391298f38",
    "ip1_m": "5a4675d1a9f79289834f5f78ab092043f74341d302ef2417deaa340ab161eea8",
    "ip1_n": "449d18e4abc280b18a21dbbd9ed70deaffe2870e21ae4e10752a2ac9a8b9b01e",
    "smoke": "944a56475ab1129beb5940417bed5254476589c6446cdb743d12337bfadb695a",
}
LOCKS = {**{k: base.LOCKS[k][1] for k in base.TRAIN}, **A2, **EXTRA}


def inputs(root):
    def read(name):
        data = (root/(name+".jsonl")).read_bytes()
        check(sha256(data).hexdigest() == LOCKS[name], name)
        rows = list(map(json.loads, data.splitlines()))
        check(len(rows) == len({r["group_id"] for r in rows}), name)
        if name == "pair_train":
            check(all(r["group_id"] == r["left"]["group_id"] == r["right"]["group_id"]
                      for r in rows), name)
            rows = [r[side] for r in rows for side in ("left", "right")]
        check(all(r["role"] == r["support_role"] == "train" for r in rows), name)
        return rows

    panels = {name: read(name) for name in base.TRAIN}
    a2, tune = read("a2_original_3072"), read("tune_plus_1536")
    check(a2[:768] == panels["warm"] and tune[:384] == panels["tune"], "prefix")
    parents = {"warm": panels["warm"], "tune": panels["tune"], "a2": a2, "plus": tune}
    fields = ("view_id", "image_sha256", "rgb_sha256", "support_group_ids", "support_view_ids",
              "support_sha256s")
    lookup = {n: {r["group_id"]: [r[k] for k in fields] for r in rs} for n, rs in parents.items()}
    for name in LOCKS:
        if name in panels or name in ("a2_original_3072", "tune_plus_1536"):
            continue
        parent = {"smoke": "warm", "bind_warm": "warm", "bind_tune": "tune"}.get(
            name, "a2" if name.startswith(("a2_", "ip1_")) else "plus")
        check(all(lookup[parent][r["group_id"]] == [r[k] for k in fields] for r in read(name)),
              "non-parent query/support in "+name)
    return dict(panels, a2_extra=a2[768:], tune_extra=tune[384:])


def ownership(groups):
    """Reject cross-object collisions anywhere in the train index, including unused siblings."""
    counts = {}
    for field in ("view_id", "source_sha256", "rgb_sha256"):
        owners = {}
        for gid, views in groups.items():
            for row in views.values():
                value = row[field]
                check(value and owners.setdefault(value, gid) == gid, "duplicate or missing "+field)
        counts[field] = len(owners)
    return counts


def eligible(panels):
    verify(base.DATA/"lock.json", LOCK)
    # No dev files. The original catalog lock covers cross-role ownership.
    groups, supports, left, info = base.pool({**panels, **{name: () for name in base.DEV}})
    info["train_distinct"] = ownership(groups)
    for name in ("a2_extra", "tune_extra"):
        for r in panels[name]:
            check(left.pop(r["group_id"])[r["camera"]]["view_id"] == r["view_id"], name)
        info[name] = len(panels[name])
    check(len(left) == 8210, "unused pool changed")
    for vid, item in base.image_index(panels, []).items():
        row, = [v for v in groups[item["group"]].values() if v["view_id"] == vid]
        check(row["source_sha256"] == item["sha"] and item["rgb"] in (None, row["rgb_sha256"]),
              "old query/support mismatch")
    availability = defaultdict(Counter)
    for views in left.values():
        for state in {r["visibility"] for r in views.values()}:
            availability[views["C1"]["category"]][state] += 1
    info.update(unused=len(left), states=base.available(left), products=availability)
    return groups, supports, left, info


def lanes(left):
    """Split positives and invisible views by product. Normal controls fill each product quota."""
    picked, skipped = base.select(left, 2*N)
    lanes = [defaultdict(list) for _ in range(6)]
    for state in ("visible", "invisible"):
        rows = [pair for pair in picked if pair[0]["visibility"] == state]
        rows.sort(key=lambda p: (key(state, p[0]["category"]), p[1][0], p[1][1],
                                 key("a6", p[0]["view_id"])))
        if state == "invisible":
            for i, pair in enumerate(rows):
                lanes[i % 6][state].append(pair)
            continue
        # Fixed alphabetical positions can otherwise predict the route. Permute
        # within each six, minimizing the increase in squared marginal counts.
        counts = [Counter() for _ in lanes]
        for start in range(0, len(rows), 6):
            chunk = rows[start:start+6]
            check(len({v["category"] for v, _ in chunk}) == 1, "positive product quota")
            features = [(facts[0], facts[1], v["camera"]) for v, facts in chunk]
            costs = [[2*c[t]+c[q]+c[cam] for t, q, cam in features] for c in counts]
            order = min(permutations(range(6)), key=lambda p: sum(costs[i][j] for i,j in enumerate(p)))
            for i, j in enumerate(order):
                counts[i].update(features[j])
                lanes[i][state].append(chunk[j])
    normals = defaultdict(list)
    for views in left.values():
        if all(r["visibility"] == "normal" for r in views.values()):
            normals[views["C1"]["category"]].append(views)
    for cat, entries in normals.items():
        entries.sort(key=lambda x: key("a6-normal", x["C1"]["group_id"]))
    check(len(normals) == 24, "missing normal product")
    for i, lane in enumerate(lanes):
        totals = Counter(v["category"] for rows in lane.values() for v, _ in rows)
        cams = Counter(v["camera"] for rows in lane.values() for v, _ in rows)
        cells = Counter((v["category"], v["camera"]) for rows in lane.values() for v, _ in rows)
        for cat in sorted(normals, key=lambda c: key("a6-fill", i, c)):
            check(totals[cat] <= 8, "product over capacity")
            for _ in range(8 - totals[cat]):
                views = normals[cat].pop()
                cam = min(views, key=lambda c: (cams[c], cells[cat, c], key("pick", views[c]["view_id"])))
                cams[cam] += 1
                cells[cat, cam] += 1
                lane["normal"].append((views[cam], base.labels(views[cam], views)))
        for rows in lane.values():
            rows.sort(key=lambda p: key("shuffle", p[0]["view_id"]))
    return lanes, skipped


def schedule(lanes, name):
    """Each block of 12 has 1:2:1 per route, and each contiguous aligned four has 1:2:1."""
    out = []
    for j in range(N//12):
        pattern = sorted(enumerate(("normal", "visible", "visible", "invisible")),
                         key=lambda p: key("a6-order", name, j, p[0]))
        for i, (_, state) in enumerate(pattern*3):
            out.append(lanes[i % 3][state].pop())
    check(not any(rows for lane in lanes for rows in lane.values()), "unused selections")
    return out


def build(selected, groups, supports):
    counts, seen, rows = Counter(), set(), []
    for j in range(0, N, 4):
        batch = [base.make_row(v, groups, supports, seen, set(), facts) for v, facts in selected[j:j+4]]
        pos = [r for r in batch if r["visibility"] == "visible"]
        for row, state in zip(pos, ("invisible", "normal"), strict=True):
            base.questions(row, next(r for r in batch if r["visibility"] == state), counts)
        rows.extend(batch)
    return rows


def audit(panels, additions, left):
    queries = [r for rows in additions.values() for r in rows]
    check(len({r["group_id"] for r in queries}) == 2*N and
          all(r["group_id"] in left for r in queries), "query reuse")
    base.image_index(panels, queries)
    for r in queries:
        src = left[r["group_id"]][r["camera"]]
        check(r["rgb_sha256"] == src["rgb_sha256"] and r["image_sha256"] == src["source_sha256"]
              and r["view_id"] == src["view_id"], "query mismatch")
    result = {}
    for name, rows in additions.items():
        base.validate_rows(rows)
        check(len(rows) == N, "wrong panel size")
        summary = base.summarize(rows)
        summary["routes"] = []
        for i in range(3):
            lane = rows[i::3]
            check(Counter(r["visibility"] for r in lane) == dict(normal=48, visible=96, invisible=48),
                  "route state balance")
            products = Counter(r["category"] for r in lane)
            check(len(products) == 24 and set(products.values()) == {8}, "route product balance")
            summary["routes"].append(dict(products=products,
                statuses=base.categorical(lane, ("category", "visibility")),
                cameras=Counter(r["camera"] for r in lane),
                codes=Counter(r["code"] for r in lane if r["visibility"] == "visible"),
                slots={f: Counter(r["questions"][f]["answer"] for r in lane) for f in base.FIELDS}))
        result[name] = summary
    return result


def publish(root, blobs):
    targets = {root/(name+".jsonl"): data for name, data in blobs.items()}
    check(all(not p.exists() and not p.is_symlink() for p in targets), "target exists")
    for path, data in targets.items():
        with path.open("xb") as f:
            f.write(data)
        check(path.read_bytes() == data, "published bytes changed")


def run(root, out, release=None):
    if not __debug__ or os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise RuntimeError("CPU-only with assertions required")
    out = out.resolve()
    check(out.parent == (root/"scores").resolve() and out.name.startswith("selection-data-"), "output")
    if release:
        verify(out/"summary.json", release)
    else:
        out.mkdir()
    panels = inputs(root/"manifests")
    groups, supports, left, info = eligible(panels)
    print(json.dumps(info, sort_keys=True), flush=True)
    source, skipped = lanes(left)
    additions = {name: build(schedule(source[i::2], name), groups, supports)
                 for i, name in enumerate(NAMES)}
    report = dict(revision=base.REV, catalog=base.CATALOG, identity=base.S0, data_lock=LOCK,
                  inputs=LOCKS, pool=info, skipped_ambiguous=skipped, python=sys.version,
                  use="step selection / recheck only; never train", outputs={},
                  stats=audit(panels, additions, left))
    modules = ("selection_data", "train_extension", "tune_extension", "data_build", "data", "score_io")
    report["sources"] = {n: sha256(Path(__file__).with_name(n+".py").read_bytes()).hexdigest()
                         for n in modules}
    blobs = {name: base.wire(rows) for name, rows in additions.items()}
    for name, data in blobs.items():
        path = out/(name+".jsonl")
        if not release:
            with path.open("xb") as f:
                f.write(data)
        check(path.read_bytes() == data, "replay mismatch")
        for shot in (1, 2):
            rows, qs, _ = base.load_manifest(path, base.FIELDS, [], shot)
            check(len(rows) == N and len(qs) == N*4, "schema mismatch")
        report["outputs"][name] = dict(bytes=len(data), sha256=sha256(data).hexdigest())
    encoded = (json.dumps(report, sort_keys=True, indent=2)+"\n").encode()
    if release:
        check(sha256(encoded).hexdigest() == release, "summary replay mismatch")
        publish(root/"manifests", blobs)
    else:
        with (out/"summary.json").open("xb") as f:
            f.write(encoded)
    print(report["outputs"], sha256(encoded).hexdigest())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--release", help="replay and publish after verification against summary SHA-256")
    args = parser.parse_args()
    run(Path(os.environ["LT_ROOT"]), args.out, args.release)
