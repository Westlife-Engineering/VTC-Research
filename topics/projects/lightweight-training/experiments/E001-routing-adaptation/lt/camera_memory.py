"""DScale3u. Read only train panels for a paired diagnostic on 192 original views."""
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import sys

import numpy as np

from . import score_io as io

ARCHES = ("m512", "t320")
MODES = ("replay", "camera", "new")
FIELDS = ("vis", "type", "loc")
STEPS = (576, 672)
SEED, DRAWS = 20261228, 2000
SOURCE = "dscale3-select-20261228T083421Z-gpu41-d9a4e6ae-99ad-4583-be10-d8eb74d4111c"
SUMMARY = "a9c8b65bbb091bd8aa055b7c48bcd6a62145b0ee81ed930e149911943b129830"
PLAN = "13dd7dda786a81b85b1cc1188921d8b21a950fbd11fcb4b237c86cd5b5725b02"
PREFIX, ANCHOR = "a2_original_3072", "fit_anchor192"
TRAIN = {
    PREFIX: "7c2b8f19c8626349275c6ccc2756e0d34f2f80576ec721fb2b87fdd9934f024a",
    "warm": "4556302aed5a38f9cdbd1a5b3267716c6e4ef7b5e4e697242a3dbd722f3c6632",
    ANCHOR: "651777d4cafd2fa9fe61835a487d178faba8fde5ad59b03a58c940fa6a5ff84b",
    "scale_camera_2304": "d0e8b55427f6193e30f5d54b664ff322386a2dd48ef012a5cf38c6e5d73e0e67",
    "scale_replay_2304": "cd73ab2a6cc753b001183fc8e5f1e64d0c1a34961a7efea594ed2b0d2c092573",
    "scale_new_2304": "d5696f8f64b635c4aff9b0178cff3c516cd607a665d2842abcbff7935dc595b1",
}


def digest(blob):
    return hashlib.sha256(blob).hexdigest()


def verified(path, sha):
    io.check(path.resolve() == path, f"unexpected path {path}")
    blob = path.read_bytes()
    io.check(digest(blob) == sha, f"digest mismatch {path}")
    return blob


def read_json(path, sha):
    return json.loads(verified(path, sha), object_pairs_hook=io.unique_keys)


def train_rows(root, name):
    files = []
    rows, qs, meta = io.load_manifest(root/"manifests"/(name+".jsonl"), FIELDS, files, shot=1)
    io.check(files[0]["sha256"] == TRAIN[name] and len(qs) == 3*len(rows)
             and meta["role"] == "train" and meta["groups"] == len(rows), name)
    for r in rows:
        if r["visibility"] == "visible":
            counts = r["quadrant_counts"]
            io.check(sum(counts) == r["mask_pixels"] and max(counts)*5 >= sum(counts)*3
                     and list(io.QUADS)[counts.index(max(counts))] == r["loc"], "mask quadrant")
    return rows


def training(root):
    base = train_rows(root, PREFIX)
    anchors = train_rows(root, ANCHOR)
    io.check(anchors == base[:192] == train_rows(root, "warm")[:192] and len(anchors) == 192,
             "warm prefix")
    index = {r["group_id"]: i for i, r in enumerate(base)}
    switches, visits = {}, {}
    suffix = [train_rows(root, f"scale_{m}_2304") for m in MODES]
    for pos, (r, c, n) in enumerate(zip(*suffix, strict=True)):
        i = index[r["group_id"]]
        io.check(r == base[i] and i % 3 == pos % 3 and c["group_id"] == r["group_id"]
                 and c["object_id"] == r["object_id"] and c["category"] == r["category"]
                 and c["camera"] != r["camera"] and c["code"] == r["code"]
                 and c["support_group_ids"] == r["support_group_ids"]
                 and c["support_view_ids"] != r["support_view_ids"]
                 and n["group_id"] not in index and (pos >= 1536 or n["category"] == r["category"])
                 and n["visibility"] == r["visibility"] == c["visibility"], "suffix identity")
        for f in FIELDS:
            prompts = [row["questions"][f]["prompt"] for row in (r, c, n)]
            io.check(len(set(prompts)) == 1, "prompt mismatch")
        if i < len(anchors):
            visits[i] = 385 + pos // 8
            if r["visibility"] == "visible" and c["loc"] != r["loc"]:
                switches[i] = c["loc"]
    io.check(len(visits) == 162, "anchor coverage")
    return anchors, visits, switches


def decode(q, p):
    """Semantic scores and the actual vocabulary winner, including invalid answers."""
    labels = [q["option_ids"][letter] for letter in q["letters"]]
    io.check(p["option_order"] == labels and p["target"] == q["target"]
             and p["question_id"] == q["question_id"]
             and p["prompt_sha256"] == digest(q["prompt"].encode()), "question mismatch")
    z = dict(zip(labels, p["logits"], strict=True))
    winner = q["option_ids"].get(p["pred"])
    high = max(z.values())
    io.check(all(math.isfinite(v) for v in z.values()) and (winner is None or z[winner] == high),
             "bad candidate scores")
    ce = math.log(sum(math.exp(v-high) for v in z.values())) - (z[q["semantic_answer"]]-high)
    io.check(abs(ce-p["ce"]) < 2e-5, "CE mismatch")
    return z, winner, ce


def anchor_panel(root, anchors, src, stats):
    d = root/"runs"/src["run"]
    c = read_json(d/"config.json", src["config"])
    e = read_json(d/"evidence.json", src["evidence"])
    parent = src["mode"] == "original"
    panel = PREFIX if parent else ANCHOR
    step = int(src["step"])
    io.check(c["arch"] == src["arch"] and c["label"] == src["label"] and c["fit_step"] == step
             and c["init_sha256"] == src["checkpoint_sha256"] and c["k"] == 64 and c["ref_k"] == [16]
             and c["slots"] == [0] and c["routes"] == ["global", "div", "pool"] and c["seed"] == 42
             and c["manifests"][str(root/"manifests"/(panel+".jsonl"))] == TRAIN[panel]
             and c["source_hash"] == src["source_hash"] and Path(c["init"]).parent.name == src["parent"]
             and c["model_revision"] == "cc594898137f460bfe9f0759e9844b3ce807cfb5"
             and c["dataset_revision"] == "6713deac4c5fb286c2139b2d674258a25af5ddde", "source config")
    # Never open the mixed prediction file. Hash the separate train file for the
    # archive audit, then decode only its first 192 triplets.
    path = d/f"panel-{panel}.jsonl"
    receipt = e[path.name]
    blob = verified(path, receipt["sha256"])
    io.check(len(blob) == receipt["size"], "panel size")
    lines = blob.split(b"\n", 576)
    io.check(len(lines) == 577 and bool(lines.pop()) == parent, "anchor extent")
    answers, losses = [], []
    for j, line in enumerate(lines):
        p = json.loads(line, object_pairs_hook=io.unique_keys)
        i, field = divmod(j, 3)
        row = anchors[i]
        io.check(p["panel"] == panel and p["index"] == i and p["layout_id"] == i+(0 if parent else 576)
                 and p["run_id"] == d.name and p["field"] == FIELDS[field] and p["adapter"] == c["adapter"]
                 and p["route"] == c["routes"][i % 3] and (p["kq"], p["kr"], p["kextra"]) == (64, [16], 0)
                 and all(p[k] == row[k] for k in ("group_id", "view_id", "object_id", "support_view_ids")),
                 "anchor alignment")
        z, winner, ce = decode(row["questions"][p["field"]], p)
        losses.append(ce)
        if p["field"] == "loc":
            answers.append((z, winner))
    for j, f in enumerate(FIELDS):
        io.check(abs(np.mean(losses[j::3])-float(stats[f+"_ce"])) < 1e-10, "archived CE")
    correct = sum(w == r["loc"] and r["visibility"] == "visible"
                  for (_, w), r in zip(answers, anchors, strict=True))
    io.check(correct == int(stats["visible_loc_hit"]), "archived location hits")
    return answers, dict(**src, train_file=str(path), train_receipt=receipt,
                         anchor_sha256=digest(b"\n".join(lines)+b"\n"))


def collect(root, anchors):
    source = root/"scores"/SOURCE
    audit = read_json(source/"summary.json", SUMMARY)
    io.check(digest(Path(io.__file__).read_bytes()) == audit["modules"]["score_io"], "validator version")
    hashes = audit["outputs"]
    branches = read_json(source/"branches.json", hashes["branches.json"])

    def keyed(name):
        records = csv.DictReader(verified(source/name, hashes[name]).decode().splitlines())
        return {(r["arch"], r["mode"], int(r["step"])): r for r in records}

    runs, metrics = keyed("sources.csv"), keyed("training.csv")
    provenance, data = [], {}
    for arch in ARCHES:
        parent = runs[arch, "original", 384]
        for mode in MODES:
            branch = branches[f"DScale3-{mode}-{arch}"]["evidence"]
            prefix = branch["prefix"]
            io.check(prefix["step"] == 384 and prefix["checkpoint"] == parent["checkpoint_sha256"]
                     and prefix["weights"] == parent["weights"] and prefix["parent"] == parent["parent"]
                     and branch["manifest"] == TRAIN[f"scale_{mode}_2304"], "common prefix or suffix")
            for step in STEPS:
                s = runs[arch, mode, step]
                point = branch["checkpoints"][str(step)]
                io.check(point["file"] == s["checkpoint_sha256"] and point["model"] == s["weights"]
                         and point["run"] == s["parent"], "training provenance")
        keys = [(arch, "original", 384)] + [(arch, m, t) for m in MODES for t in STEPS]
        for key in keys:
            data[key], trace = anchor_panel(root, anchors, runs[key], metrics[key])
            provenance.append(trace)
    return data, provenance


def contrasts(a, b, before, after):
    """B-A decomposes into (B-U) minus (A-U), with U the two unused quadrants."""
    unused = io.QUADS.keys() - {a, b}
    io.check(len(unused) == 2 and a in io.QUADS and b in io.QUADS, "quadrant switch")
    (x, p), (y, q) = before, after
    u = sum(y[k]-x[k] for k in unused)/2
    da, db = y[a]-x[a], y[b]-x[b]
    return dict(b_a=db-da, b_u=db-u, a_u=da-u,
                correct_before=p == a, correct_after=q == a, b_before=p == b, b_after=q == b,
                gain=p != a and q == a, loss=p == a and q != a, correct_to_b=p == a and q == b,
                wrong_to_b=p not in (a, b) and q == b, left_b=p == b and q != b,
                accuracy_pp=100*((q == a)-(p == a)), b_choice_pp=100*((q == b)-(p == b)))


def paired(products, records):
    names, idx = np.unique(products, return_inverse=True)
    n = len(names)
    io.check(n >= 2 and len(products) == len(records), "product sample")
    draws = np.random.default_rng(SEED).multinomial(n, np.full(n, 1/n), size=DRAWS)
    weights = draws[:, idx].astype(float)
    weights /= weights.sum(axis=1, keepdims=True)
    result = dict(n=len(products), products=n)
    for k in records[0]:
        x = np.array([v[k] for v in records])
        if x.dtype == bool:
            result[k] = int(x.sum())
        else:
            result[k] = float(x.mean())
            result[k+"_lo"], result[k+"_hi"] = np.quantile(weights @ x, [.025, .975])
    return result


def analyze(anchors, visits, switches, data):
    rows, counts = [], []
    for step in STEPS:
        seen = [i for i in visits if visits[i] <= step]
        visible = [i for i in seen if anchors[i]["visibility"] == "visible"]
        counts.append(dict(step=step, visited=len(seen), visible=len(visible),
                           changed=sum(i in switches for i in visible)))
        for group in (("early", "late") if step == 576 else ("all", "early", "late")):
            indices = sorted(i for i in switches if group == "all" or (visits[i] <= 576) == (group == "early"))
            products = [anchors[i]["category"] for i in indices]
            for arch in ARCHES:
                scores = {m: data[arch, m, step] for m in MODES}
                scores["parent"] = data[arch, "original", 384]
                for target, base in (("camera", "replay"), ("camera", "new"), ("camera", "parent"),
                                     ("replay", "parent"), ("new", "parent")):
                    obs = [contrasts(anchors[i]["loc"], switches[i], scores[base][i], scores[target][i])
                           for i in indices]
                    rows.append(dict(arch=arch, step=step, group=group, target=target, base=base,
                                     **paired(products, obs)))
    return rows, counts


def timing(anchors, visits, switches, data):
    """Post hoc sensitivity to pre-existing differences between early and late cohorts."""
    ids = sorted(switches)
    early = np.array([visits[i] <= 576 for i in ids])
    products, idx = np.unique([anchors[i]["category"] for i in ids], return_inverse=True)
    n = len(products)
    draws = np.random.default_rng(SEED).multinomial(n, np.full(n, 1/n), size=DRAWS)
    # One common draw per product across cohorts, checkpoints, arms and networks.
    weights = np.vstack((np.ones(n), draws))[:, idx]
    we, wl = weights*early, weights*~early
    io.check((we.sum(1) > 0).all() and (wl.sum(1) > 0).all(), "empty bootstrap group")
    we /= we.sum(1, keepdims=True)
    wl /= wl.sum(1, keepdims=True)
    rows = []
    for arch in ARCHES:
        for metric in ("b_a", "b_u", "a_u"):
            x, y = [np.array([contrasts(anchors[i]["loc"], switches[i], data[arch, "replay", t][i],
                                       data[arch, "camera", t][i])[metric] for i in ids]) for t in STEPS]
            for name, values in (("early_minus_late_576", (we-wl) @ x),
                                 ("early_change", we @ (y-x)),
                                 ("late_change", wl @ (y-x)),
                                 ("late_minus_early_change", (wl-we) @ (y-x))):
                lo, hi = np.quantile(values[1:], [.025, .975])
                rows.append(dict(arch=arch, contrast=name, metric=metric, estimate=values[0], lo=lo, hi=hi))
    return rows


def save(table, rows):
    with table.open("x") as f:
        writer = csv.DictWriter(f, list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main():
    root = Path(os.environ["LT_ROOT"])
    out = Path(sys.argv[1])
    io.check(out.resolve() == out and out.parent == root/"scores" and out.name.startswith("dscale3u-")
             and os.environ["CUDA_VISIBLE_DEVICES"] == "" and len(sys.argv) == 2, "output or device")
    verified(out/"plan.md", PLAN)
    anchors, visits, switches = training(root)
    data, trace = collect(root, anchors)
    rows, counts = analyze(anchors, visits, switches, data)
    table = out/"camera_memory.csv"
    extra = out/"camera_memory_timing.csv"
    save(table, rows)
    save(extra, timing(anchors, visits, switches, data))
    summary = dict(study="DScale3u", run=out.name, source=str(root/"scores"/SOURCE), source_sha256=SUMMARY,
                   plan=PLAN, train=TRAIN, parents=trace, counts=counts, seed=SEED, draws=DRAWS,
                   units="logits; changes in choice frequency in pp; transitions in pieces",
                   command=sys.orig_argv, host=platform.node(), cpu=sorted(os.sched_getaffinity(0)), gpu_hours=0,
                   python=sys.version, numpy=np.__version__, files={str(p): digest(p.read_bytes()) for p in
                       (Path(__file__), Path(io.__file__), Path("tests/test_camera_memory.py"), table, extra)})
    with (out/"summary.json").open("x") as f:
        json.dump(summary, f, indent=2, allow_nan=False)
        f.write("\n")
    print(counts, "sources", len(trace), "contrasts", len(rows), "summary", digest((out/"summary.json").read_bytes()))


if __name__ == "__main__":
    main()
