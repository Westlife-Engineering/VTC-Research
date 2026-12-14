"""Private, offline same-image comparisons. Every gallery choice has a denominator."""

from __future__ import annotations
from shared.evidence import *
from shared.scoring import *
from shared.statistics_utils import read, write
from analysis_core import derived, verified_file
from collections import defaultdict, Counter
from pathlib import Path
from urllib.parse import quote
from PIL import Image
import cv2, sys, json, os
import numpy as np

cv2.setNumThreads(1)
cv2.ocl.setUseOpenCL(False)
EVENTS = ("loss", "gain", "both_wrong")
TYPES = ("exact", "leading", "point", "numeric_only")
GROUPS = ("classified", "anomaly", "normal", "micro", "low_contrast", "high_texture", "highlight")


def rank(sid):
    return shash("42|case|" + sid)


def dev_rows(raw, d):
    # Use the audited annotation for display. Swaps and alternative geometries
    # are excluded from this native-grid demo, including the two disputed pilots.
    samples = prepared(d, "pilot")
    if d == "TRODO":
        samples = reviewed_trodo(samples)
    index = {x["id"]: x for x in samples}
    arms = defaultdict(dict)
    for s, by in groups(raw, d):
        i = s["id"]
        ref = index[i]
        for l, r in by.items():
            if l not in MAIN + M2 + M3 + M4 + PRESSURE + EXTEND:
                continue
            if d == "TRODO":
                event = reading(dict(r, gold=ref["gold"]))
            else:
                event = defect(r)
                event.update(ok=event["natural"], alarm=event["natural_yes"])
            event.update(coverage(ref, r))
            arms[l][i] = dict(event, id=i, raw=r["raw"], k=r["k"], n=r["n"])
    return samples, {l: [table[s["id"]] for s in samples] for l, table in arms.items()}


def cohorts(s):
    if s["source"] == "TRODO":
        if not s.get("gold"):
            return ["numeric_only"]
        return ["exact"] + (["leading"] if s["leading"] else []) + (["point"] if s["point"] else [])
    if s["gold"]:
        return (
            ["classified", "anomaly"]
            + (["micro"] if s["micro"] else [])
            + (["low_contrast"] if s["contrast_bin"] == "low" else [])
        )
    return (
        ["classified", "normal"]
        + (["high_texture"] if s["texture"] == "high" else [])
        + (["highlight"] if s["bright"] else [])
    )


def key_for(scope):
    return "numeric_ok" if scope == "numeric_only" else "ok"


def sample_cases(rows, arms, model, src, category):
    labels = [k for k in arms if k != "D"]
    index = {s["id"]: i for i, s in enumerate(rows)}
    groups = defaultdict(list)
    for s in rows:
        if s["category"] != category:
            continue
        for scope in cohorts(s):
            groups[scope].append(s["id"])
    cells = []
    selected = []
    records = []
    for scope, ids in groups.items():
        ids.sort(key=lambda i: (rank(i), i))
        key = key_for(scope)
        for arm in labels:
            buckets = defaultdict(list)
            for i in ids:
                rr = index[i]
                pair = (arms["D"][rr][key], arms[arm][rr][key])
                buckets[
                    {(1, 1): "both_right", (1, 0): "loss", (0, 1): "gain", (0, 0): "both_wrong"}[pair]
                ].append(i)
            assert sum(len(x) for x in buckets.values()) == len(ids)
            for event in EVENTS:
                hits = buckets[event]
                take = hits[:5]
                header = dict(
                    scale=model,
                    source=src,
                    category=category,
                    scope=scope,
                    arm=arm,
                    vs="D",
                    event=event,
                    n=len(ids),
                    eligible=len(hits),
                    taken=len(take),
                )
                cells.append(header)
                records.extend(
                    dict(**header, id=i, within_event=j, sha=rank(i)) for j, i in enumerate(take, 1)
                )
                selected.append(
                    dict(scope=scope, arm=arm, event=event, n=len(ids), eligible=len(hits), items=take)
                )
    return cells, records, selected


def display(r, score):
    assert r["raw"] == score["raw"] and r["k"] == score["k"]
    fields = (
        "ok",
        "numeric_ok",
        "valid",
        "coverage",
        "union_coverage",
        "all_hit",
        "point_coverage",
        "alarm",
        "s",
        "threshold",
        "edits",
        "chars",
        "prediction",
    )
    data = {k: score[k] for k in fields if k in score}
    data.update(k=r["k"], n=r["n"], raw=r["raw"], nt=r["nt"], stop=r["stop"])
    if r["n"] != r["k"]:
        data["keep"] = r.get("focus", r["selected"])
        if "focus" in r:
            data["anchors"] = sorted(set(r["selected"]) - set(data["keep"]))
    if "region_budgets" in r:
        g = r["grid"]
        data.update(edges=[round(i * 24 / g) for i in range(g + 1)], quotas=r["region_budgets"])
        assert sum(data["quotas"]) == r["k"]
    return data


def diagnostic_mask(s, dest):
    path = Path(s["mask_path"])
    assert digest(path) == s["annotation_sha256"]
    raw = cv2.imdecode(np.frombuffer(path.read_bytes(), dtype=np.uint8), cv2.IMREAD_UNCHANGED)
    if raw.ndim == 3:
        raw = np.max(raw[:, :, :3], axis=2)
    binary = np.uint8(raw != 0)
    assert list(binary.shape[::-1]) == s["size"] and int(binary.sum()) == s["area"]
    f = dest / "masks" / (rank(s["id"]) + ".png")
    # One palette index per original annotated pixel. Index 0 is transparent.
    overlay = Image.fromarray(binary, mode="P")
    overlay.putpalette([0, 0, 0, 255, 54, 104] + [0] * 762)
    overlay.save(f, transparency=0, optimize=True)
    with Image.open(f) as x:
        assert np.array_equal(np.asarray(x), binary)
    return str(f.relative_to(dest))


def include(s, by, arms, idx, dest):
    image = Path(s["image_path"]).resolve()
    assert image.is_relative_to(R) and digest(image) == s["sha256"]
    shown = {
        k: s[k]
        for k in (
            "id",
            "group_id",
            "category",
            "size",
            "source",
            "numeric",
            "gold",
            "box",
            "verified_chars",
            "contrast",
            "micro",
            "texture",
            "bright",
            "subtype",
            "review",
        )
        if k in s
    }
    shown.update(sha=s["sha256"], image=quote(os.path.relpath(image, dest)), arms={})
    if s["source"] != "TRODO" and s["gold"]:
        shown["mask"] = diagnostic_mask(s, dest)
    for l, entries in arms.items():
        assert entries[idx]["id"] == s["id"]
        shown["arms"][l] = display(by[l], entries[idx])
    return shown


def dump_asset(path, content, variable):
    text = json.dumps(content, separators=(",", ":"), ensure_ascii=True, allow_nan=False)
    path.write_text("window." + variable + "=" + text + ";\n", encoding="utf8")


def main():
    dest = Path(sys.argv[1])
    (dest / "data").mkdir()
    (dest / "masks").mkdir()
    parents = parentruns()
    raw = parents[0]
    cfg = verify_config(raw)
    demo = cfg["kind"] == "dev"
    assert demo or cfg["kind"] == "test"
    template = Path(os.environ["E3"]) / "gallery.html"
    assert digest(template) == load(dest.parent / "config.json")["files"][str(template)]
    (dest / "index.html").write_bytes(template.read_bytes())
    scale = cfg["scale"]
    catalog = []
    counts = []
    choices = []
    ds = ["KSDD2", "TRODO"] if demo else ["KSDD2", "TRODO", "MVTec", "VisA"]
    for d in ds:
        if demo:
            samples, arms = dev_rows(raw, d)
        else:
            samples, arms = derived(parents[1], d)
            stats = read(verified_file(parents[2], d + "/transitions.csv"))
            canonical = {
                (x["arm"], x["slice"], e): int(x[e])
                for x in stats
                if x["reference"] == "D"
                for e in EVENTS
            }
        assert len(samples) == len({r["id"] for r in samples})
        index = {r["id"]: i for i, r in enumerate(samples)}
        chunks = {}
        subtotal = Counter()
        selected = set()
        for cat in sorted({s["category"] for s in samples}):
            summary, items, events = sample_cases(samples, arms, scale, d, cat)
            for r in summary:
                subtotal[r["arm"], r["scope"], r["event"]] += r["eligible"]
            counts.extend(summary)
            choices.extend(items)
            selected.update(t["id"] for t in items)
            chunks[cat] = dict(events=events, images={})
        if not demo:
            for (l, scope, e), n in subtotal.items():
                slice_name = {"exact": "verified", "classified": "all", "anomaly": "positive"}.get(
                    scope, scope
                )
                if slice_name == "numeric_only":
                    continue
                target = canonical.get((l, slice_name, e), 0)
                assert n == target, (d, l, scope, e, n, target)
        completed = set()
        for row, by in groups(raw, d):
            sid = row["id"]
            if sid not in selected:
                continue
            idx = index[sid]
            s = samples[idx]
            assert sid not in completed
            completed.add(sid)
            chunks[s["category"]]["images"][sid] = include(s, by, arms, idx, dest)
        assert completed == selected
        for cat, obj in chunks.items():
            name = "data/" + str(len(catalog)).zfill(2) + ".js"
            labels = [l for l in ["C", "V", "Q", "N", "B", "L", "U", "A", "Z"] if l in arms]
            labels += [l for l in arms if l not in labels and l != "D"]
            catalog.append(dict(set=d, category=cat, asset=name, arms=labels, n=len(obj["images"])))
            dump_asset(dest / name, obj, "routingCases")
        print(scale, d, "classes", len(chunks), "unique examples", len(completed), flush=True)
    assert sum(r["taken"] for r in counts) == len(choices)
    write(dest / "denominators.csv", counts)
    write(dest / "sampled.csv", choices)
    content = dict(
        catalog=catalog,
        split="DEV" if demo else "TEST",
        model=scale,
        raw=raw.name,
        cases=len(choices),
        unique=sum(r["n"] for r in catalog),
        groups=len(counts),
        recipe="SHA256(42|case|id)",
        focus_only=True,
    )
    dump_asset(dest / "catalog.js", content, "routingCatalog")
    atomic(dest / "manifest.json", content)
    print("private gallery", len(choices), content["unique"], flush=True)


if __name__ == "__main__":
    main()
