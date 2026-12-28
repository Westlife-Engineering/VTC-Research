"""Build train-only tune drafts and audit product/camera priors on opened design sets."""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
import os
from pathlib import Path
from random import Random
import sys

from . import train_extension as base
from .exposure_audit import cell, matched, prior, semantic

A2 = {
    "a2_original_1536": "9ac1aff2862099ac1e3f6fe7a750b9de485898a64573cdbb59c102e46b321216",
    "a2_original_3072": "7c2b8f19c8626349275c6ccc2756e0d34f2f80576ec721fb2b87fdd9934f024a",
    "a2_random_768": "74ed38a7004e533906f0e3cbe56d0094fa4c73d45426932aa65c3d0ed73579b9",
    "a2_random_1536": "b53a1f1f43cd442fdd4d5155a9059702e5d3084f9b6793013a0be1a4c4e8f993",
    "a2_random_3072": "5daf69c4983dc66df43c96bd9921282cffb026362a62e15cb981fec2d57f6387",
    "a2_stratified_768": "3d6a509baf9c2fcccd4c62599c6a3956fdb534e1ba999540456ad3e7cf5c74e0",
    "a2_stratified_1536": "d319160c528386da6b5e22552e5e4e5986cad53c44e1fc2f5ebf04de94405355",
    "a2_stratified_3072": "a1409ac7f8ff274676df7fdf3fd8017bf319c65a9e6288c78e57c17d1a54dee1",
}
N = 384
TOTAL = 4*N


def inputs(root):
    panels = base.existing(root)
    assert {p.stem for p in root.glob("a2_*.jsonl")} == A2.keys(), "unexpected A2 inventory"
    files = {}
    for name, digest in A2.items():
        data = (root/(name+".jsonl")).read_bytes()
        assert sha256(data).hexdigest() == digest, name
        files[name] = data.splitlines(keepends=True)
    full = files["a2_original_3072"]
    assert len(full) == 3072 and b"".join(full[:768]) == base.wire(panels["warm"])
    for name, lines in files.items():
        n = int(name.split("_")[-1])
        assert len(lines) == n and files[name.rsplit("_", 1)[0]+"_3072"][:n] == lines
        assert all(sorted(lines[i:i+4]) == sorted(full[i:i+4]) for i in range(0, n, 4))
    panels["a2_extra"] = list(map(json.loads, full[768:]))
    base.validate_rows(panels["warm"] + panels["a2_extra"])
    base.image_index(panels, [])
    return panels


def extend(panels):
    groups, supports, left, info = base.pool(panels)
    for row in panels["a2_extra"]:
        views = left.pop(row["group_id"])
        assert views[row["camera"]]["view_id"] == row["view_id"]
        assert supports["train", row["category"]] == row["support_group_ids"]
    info.update(a2_extra=len(panels["a2_extra"]), after_a2=len(left), eligible=base.available(left))
    source, pixels = base.fourier_fingerprints()
    assert all(r["source_sha256"] not in source for views in groups.values() for r in views.values())
    selected, skipped = base.select(left, TOTAL-N)
    info["skipped_views"] = skipped
    rows = base.assemble(selected, panels["tune"], groups, supports, pixels)
    assert len(rows) == TOTAL and base.wire(rows[:N]) == base.wire(panels["tune"])
    base.image_index(panels, rows[N:])
    return rows, info


def shuffle(size, window):
    """Shuffle complete 4-object blocks, then shuffle inside each block. No labels."""
    assert 0 < window <= size and size % window == window % 4 == 0
    rng, order = Random(42), []
    for start in range(0, size, window):
        blocks = list(range(start, start+window, 4))
        rng.shuffle(blocks)
        for i in blocks:
            block = list(range(i, i+4))
            rng.shuffle(block)
            order.extend(block)
    return order


def orders():
    original = list(range(TOTAL))
    staged = shuffle(TOTAL, N)
    return {"tune_plus_1536": original, "tune_random_384": staged[:N],
            "tune_random_1536": staged, "tune_mixed_1536": shuffle(TOTAL, TOTAL)}


def drafts(out, rows):
    assert len(rows) == TOTAL and sha256(base.wire(rows[:N])).hexdigest() == base.LOCKS["tune"][1]
    out.mkdir()
    digests = {}
    for name, order in orders().items():
        assert sorted(order) == list(range(len(order)))
        data = [rows[i] for i in order]
        for n in range(N, len(data)+1, N):
            if name != "tune_mixed_1536" or n == TOTAL:
                base.validate_rows(data[:n])
        path = out/(name+".jsonl")
        with path.open("xb") as f:
            f.write(base.wire(data))
        digests[path.name] = sha256(path.read_bytes()).hexdigest()
        for shot in (1, 2):
            validated, qs, _ = base.load_manifest(path, base.FIELDS, [], shot)
            assert len(validated) == len(data) and len(qs) == len(data)*4
        print(path.name, digests[path.name], flush=True)
    return digests


def tally(rows, fields):
    out = defaultdict(Counter)
    for r in rows:
        if r["visibility"] == "visible":
            out["|".join(r[f] for f in fields)][r["loc"]] += 1
    return out


def status(rows):
    summary = base.summarize(rows)
    summary["visibility_by_product"] = base.categorical(rows, ("category", "visibility"))
    summary["visibility_by_camera"] = base.categorical(rows, ("camera", "visibility"))
    for name, fields in (("product", ("category",)), ("camera", ("camera",)),
                         ("product_type", ("category", "code")),
                         ("product_camera", ("category", "camera")),
                         ("product_camera_type", ("category", "camera", "code"))):
        counts = tally(rows, fields)
        summary[name+"_locations"] = counts
        summary[name+"_sparsity"] = dict(cells=len(counts), singletons=sum(c.total() == 1 for c in counts.values()),
                                          varying=sum(len(c) > 1 for c in counts.values()))
    return summary


def comparison(train, rows, field):
    """A2 prior. Distinguish fallback and ties from well-supported disagreement."""
    test = [r for r in rows if field == "vis" or r["visibility"] == "visible"]
    guesses, seen = prior(train, test, field)
    truth = [semantic(r, field) for r in test]
    counts, by_cell = defaultdict(Counter), defaultdict(Counter)
    for r in train:
        if field == "vis" or r["visibility"] == "visible":
            counts[cell(r)][semantic(r, field)] += 1
    totals = Counter()
    for r, guess, answer in zip(test, guesses, truth, strict=True):
        c = counts[cell(r)]
        if not c:
            state = "fallback"
        elif c.total() == 1:
            state = "singleton"
        elif list(c.values()).count(max(c.values())) > 1:
            state = "tie"
        else:
            state = "unique"
        totals[state] += 1
        totals[state+"_correct"] += int(guess == answer)
        by_cell["|".join(cell(r))][answer] += 1
    assert sum(totals[k] for k in ("fallback", "singleton", "tie", "unique")) == len(test)
    return dict(n=len(test), correct=int((guesses == truth).sum()), seen=int(seen.sum()), strata=totals,
                actual=by_cell, training={"|".join(k): v for k, v in counts.items()})


def contrasts(rows, field):
    test = [r for r in rows if field == "vis" or r["visibility"] == "visible"]
    truth = [semantic(r, field) for r in test]
    pairs = list(matched(test, truth, field))
    return dict(pairs=len(pairs), distinct_objects=len({i for p in pairs for i in p}),
                same_type=sum(test[i]["code"] == test[j]["code"] for i, j in pairs),
                same_location=sum(test[i]["loc"] == test[j]["loc"] for i, j in pairs),
                identical_prompt=sum(test[i]["questions"][field]["prompt"] ==
                                     test[j]["questions"][field]["prompt"] for i, j in pairs)
                if field != "joint" else None)


def audit(panels, rows):
    stages = {f"tune_{n}": rows[:n] for n in range(N, TOTAL+1, N)}
    distributions = {k: status(v) for k, v in {**stages, "extra": rows[N:],
                     **{d: panels[d] for d in base.DEV}}.items()}
    exposure = {}
    for key, prefix in (("only", []), ("a1", panels["warm"]),
                        ("a2", panels["warm"]+panels["a2_extra"])):
        for name, data in {**stages, "extra": rows[N:]}.items():
            train = prefix+data
            assert len({r["group_id"] for r in train}) == len(train)
            exposure[key+"_"+name] = {d: {f: comparison(train, panels[d], f)
                                           for f in ("vis", "type", "loc", "joint")} for d in base.DEV}
    pairs = {d: {f: contrasts(panels[d], f) for f in ("vis", "type", "loc", "joint")} for d in base.DEV}
    return dict(distributions=distributions, exposure=exposure, contrasts=pairs)


def disagreements(train, expanded, test, field, condition=None):
    """Count same-object disagreement before and after scaling, optionally given a true attribute."""
    def key(r):
        return cell(r) + ((r[condition],) if condition else ())

    def fit(rows):
        by_key = defaultdict(Counter)
        for r in rows:
            if r["visibility"] == "visible":
                by_key[key(r)][semantic(r, field)] += 1
        return by_key

    a, b = fit(train), fit(expanded)
    counts = Counter()
    for r in test:
        if r["visibility"] != "visible":
            continue
        x, y = a[key(r)], b[key(r)]
        assert x <= y
        counts["positive"] += 1
        if any(c.total() < 2 or list(c.values()).count(max(c.values())) != 1 for c in (x, y)):
            continue
        actual = semantic(r, field)
        old, new = (max(c, key=c.get) for c in (x, y))
        counts["both_unique"] += 1
        counts[f"correct_{int(old == actual)}{int(new == actual)}"] += 1
        counts["same_and_wrong"] += int(old == new != actual)
    return counts


def diagnose(panels, rows):
    results = {}
    for name, prefix in (("only", []), ("a1", panels["warm"]),
                         ("a2", panels["warm"]+panels["a2_extra"])):
        by_dev = results[name] = {}
        for d in base.DEV:
            by_dev[d] = {f if k is None else f+"_given_"+k:
                         disagreements(prefix+rows[:N], prefix+rows, panels[d], f, k)
                         for f, k in (("loc", None), ("type", None), ("joint", None),
                                      ("loc", "code"), ("type", "loc"))}
    return results


def run(action, root, workspace):
    if not __debug__ or os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise RuntimeError("CPU-only, validation requires assertions")
    root, out = Path(root), Path(workspace).resolve()
    if out.parent != (root/"scores").resolve() or not out.name.startswith("tune-extension-"):
        raise ValueError("use a dedicated scores/tune-extension-* directory")
    out.mkdir(exist_ok=True)
    panels = inputs(root/"manifests")
    if action == "generate":
        rows, pool = extend(panels)
        outputs = drafts(out/"draft", rows)
        report = dict(pool=pool, inputs=base.LOCKS, a2=A2, outputs=outputs, indices=orders(),
                      catalog=base.CATALOG, historical=base.S0, **audit(panels, rows))
    elif action in ("screen", "review", "diagnose"):
        name = "tune_plus_1536.jsonl"
        data = (out/"draft"/name).read_bytes()
        digest = sha256(data).hexdigest()
        assert digest == json.loads((out/"generate.json").read_bytes())["outputs"][name]
        rows = list(map(json.loads, data.splitlines()))
        assert len(rows) == TOTAL and rows[:N] == panels["tune"]
        if action == "diagnose":
            report = diagnose(panels, rows)
        elif action == "screen":
            report = base.screen(panels, rows[N:])
        else:
            raw = (out/"screen.json").read_bytes()
            screen = json.loads(raw)
            assert digest == screen["input_sha256"]
            report = base.cv_review(panels, rows[N:], screen)
            report["screen_sha256"] = sha256(raw).hexdigest()
        report["input_sha256"] = digest
    else:
        raise ValueError(action)
    names = ("tune_extension", "train_extension", "data_build", "data", "exposure_audit",
             "score_io", "text_audit")
    files = [Path(__file__).with_name(k+".py") for k in names]
    report.update(python=sys.version, sources={p.name: sha256(p.read_bytes()).hexdigest() for p in files})
    path = out/(action+".json")
    with path.open("x") as f:
        print(json.dumps(report, sort_keys=True, indent=2), file=f)
    print(path, sha256(path.read_bytes()).hexdigest())
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("generate", "screen", "review", "diagnose"))
    parser.add_argument("--workspace", type=Path, required=True)
    args = parser.parse_args()
    run(args.action, Path(os.environ["LT_ROOT"]), args.workspace)
