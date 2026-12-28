"""A2 training-only expansion with an exact warm prefix and frozen support assignments."""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import sys

from .data_build import CAMERAS, DATA, REV, key, labels, make_row, questions
from .score_io import FIELDS, load_manifest
from .text_audit import LOCKS as BASE

LOCKS = {**BASE,
         "route": (768, "0d34b6ea2ae1b87f2a7548a88be6148354255776f19f73f456517dc433c0e43a"),
         "pair_train": (768, "eb83eda4d0e3ab8315c72212f82f7b744234e6d45cbc590f37e90c8c17a1a150")}
CATALOG = "f99d73e3b2cce6613627473c97d7a2068556b41db986c99571e7e56f773c40da"
S0 = "01c0d9bccc02789966e245351eb315b1cff699e65918c6b9fca098379d541b69"
TRAIN = ("warm", "tune", "route", "pair_train")
DEV = ("dev1", "dev2")
ROLE = re.compile(rb'"role"\s*:\s*"([^"]+)"')
CATEGORY = re.compile(rb'"category"\s*:\s*"([^"]+)"')


def existing(root):
    panels, seen = {}, set()
    for name, (size, digest) in LOCKS.items():
        raw = (root / (name+".jsonl")).read_bytes()
        assert sha256(raw).hexdigest() == digest
        records = list(map(json.loads, raw.splitlines()))
        assert len(records) == size
        groups = {r["group_id"] for r in records}
        assert len(groups) == size and groups.isdisjoint(seen)
        seen.update(groups)
        if name == "pair_train":
            assert all(r["group_id"] == r["left"]["group_id"] == r["right"]["group_id"] for r in records)
            records = [r[k] for r in records for k in ("left", "right")]
        assert all(r["role"] == ("train" if name in TRAIN else "design") for r in records)
        panels[name] = records
    return panels


def allowed(raw, categories):
    if ROLE.search(raw).group(1) != b"train":
        return False
    return CATEGORY.search(raw).group(1).decode("ascii") in categories


def training_rows(path, categories):
    sig = sha256()
    with path.open("rb") as stream:
        for raw in stream:
            sig.update(raw)
            if not allowed(raw, categories):
                continue
            row = json.loads(raw)
            assert row["role"] == "train" and row["category"] in categories
            yield row
    assert sig.hexdigest() == CATALOG


def pool(panels):
    cats = {r["category"] for r in panels["warm"]}
    raw = (DATA.parent / "cache/train/identity.json").read_bytes()
    assert sha256(raw).hexdigest() == S0
    identity = json.loads(raw)
    assert identity["role"] == "train" and identity["dataset"] == REV
    assert cats == set(identity["categories"]) and len(cats) == 24
    old_views = set(identity["ids"])
    assert len(old_views) == len(set(identity["objects"])) == 4096
    groups = defaultdict(dict)
    old = set()
    for r in training_rows(DATA / "catalog.jsonl", cats):
        g = r["group_id"]
        assert r["object_id"] == g and r["camera"] not in groups[g]
        groups[g][r["camera"]] = r
        if r["view_id"] in old_views:
            old.add(g)
    assert len(old) == 4096 and len(groups) == 18499
    bad, normal = set(), defaultdict(list)
    for g, views in groups.items():
        assert sorted(views) == CAMERAS and len({v["capture_timestamp"] for v in views.values()}) == 1
        if any("filename_code" in r for r in views.values()):
            bad.add(g)
        if g not in old and g not in bad and all(r["visibility"] == "normal" for r in views.values()):
            normal[views["C1"]["category"]].append(g)
    supports = {("train", cat): sorted(ids, key=lambda g: key(cat, g))[:2] for cat, ids in normal.items()}
    refs = {g for ids in supports.values() for g in ids}
    assert len(refs) == 48
    reserved = {r["group_id"] for n in TRAIN for r in panels[n]}
    exclusions = old | bad | refs | reserved
    assert len(reserved) == 2688 and reserved <= groups.keys() and reserved.isdisjoint(old | bad | refs)
    for n in TRAIN:
        for row in panels[n]:
            assert supports["train", row["category"]] == row["support_group_ids"]
            assert row["support_view_ids"] == [groups[g][row["camera"]]["view_id"] for g in row["support_group_ids"]]
    remaining = {g: v for g, v in groups.items() if g not in exclusions}
    assert set(remaining).isdisjoint(r["group_id"] for name in DEV for r in panels[name])
    audit = dict(groups=len(groups), historical=len(old), conflicts_only=len(bad-old), train_refs=len(refs),
                 reserved=len(reserved), remaining=len(remaining))
    return groups, supports, remaining, audit


def available(remaining):
    states = Counter()
    for views in remaining.values():
        flags = sorted({r["visibility"] for r in views.values() if r["visibility"] != "excluded"})
        states["+".join(flags) or "excluded"] += 1
    return states


def counting(prefix):
    result = Counter()
    for r in prefix:
        for f, q in r["questions"].items():
            result[f, q["target"]] += 1
            result[f, q["semantic_answer"], q["target"]] += 1
    return result


def select(remaining, size=2304):
    """Retain E001 warm stratification. One camera per object, never use a development statistic."""
    assert size > 0 and size % 8 == 0
    buckets = defaultdict(lambda: defaultdict(list))
    for views in remaining.values():
        for r in views.values():
            if r["visibility"] == "excluded":
                continue
            area = r["mask_pixels"] or 0
            bucket = (r["category"], r["camera"], 0 if not area else 1 if area <= 1048 else 2)
            buckets[r["visibility"]][bucket].append(r)
    for part in buckets.values():
        for entries in part.values():
            entries.sort(key=lambda r: key("pick", r["view_id"]))
    counts, used, selected = Counter(), set(), []

    def draw(vis):
        candidates = buckets[vis]
        while candidates:
            b = min(candidates, key=lambda b: (counts[vis, b[0]], counts[vis, b[1]], counts[vis, b[2]],
                                                key("A2", vis, len(selected), *b)))
            while candidates[b]:
                raw = candidates[b].pop()
                g = raw["group_id"]
                if g in used:
                    continue
                facts = labels(raw, remaining[g])
                if facts is None:
                    counts["ambiguous"] += 1
                    continue
                used.add(g)
                for value in b:
                    counts[vis, value] += 1
                selected.append((raw, facts))
                return
            del candidates[b]
        raise ValueError(f"insufficient {vis} candidates")

    while len(selected) < size:
        for state in ("invisible", "normal"):
            draw(state)
            draw("visible")
        if len(selected) % 384 == 0:
            print("selected", len(selected), "excluded ambiguous views", counts["ambiguous"], flush=True)
    assert len(used) == size
    return selected, counts["ambiguous"]


def assemble(selected, prefix, groups, supports, external_rgb):
    seen, counts, output = set(), counting(prefix), prefix.copy()
    for j in range(0, len(selected), 4):
        rows = [make_row(r, groups, supports, seen, external_rgb, facts) for r, facts in selected[j:j+4]]
        questions(rows[1], rows[0], counts)
        questions(rows[3], rows[2], counts)
        output.extend(sorted(rows, key=lambda r: key("shuffle", r["view_id"])))
        if len(output) % 384 == 0:
            print("assembled", len(output), flush=True)
    return output


def wire(rows):
    return b"".join(json.dumps(r, separators=(",", ":")).encode()+b"\n" for r in rows)


def fourier_fingerprints():
    """Historical fingerprints only. No image, target or prediction fields are decoded."""
    from .data_build import FOURIER

    raw = FOURIER.read_bytes()
    assert sha256(raw).hexdigest() == "f5b8a9cf714217b91d8785e3502b909f80a236503e2044a1b4fc9e137fe6147c"
    lock = json.loads(raw)
    source, pixels = set(), set()
    for stem in ("support", "calibration", "scale", "latency_warm", "A", "B"):
        path = Path(lock["manifest_dir"]) / (stem + ".jsonl")
        sig = sha256()
        with path.open("rb") as fh:
            for line in fh:
                sig.update(line)
                source.add(re.search(rb'"sha256"\s*:\s*"([0-9a-f]{64})"', line).group(1).decode())
                pixels.add(re.search(rb'"pixel_sha"\s*:\s*"([0-9a-f]{64})"', line).group(1).decode())
        assert sig.hexdigest() == lock["files"][path.name]["sha256"]
    assert len(pixels) == 14633
    return source, pixels


def validate_rows(rows):
    for f in FIELDS:
        letters = Counter(r["questions"][f]["answer"] for r in rows)
        assert len(letters) == len(rows[0]["questions"][f]["letters"])
        assert max(letters.values())-min(letters.values()) <= 1, (f, letters)
    assert len(rows) == len({r["group_id"] for r in rows}) == len({r["view_id"] for r in rows})
    for j in range(0, len(rows), 8):
        assert Counter(r["visibility"] for r in rows[j:j+8]) == dict(normal=2, visible=4, invisible=2)
    for pos in (True, False):
        same = Counter(r["questions"]["binding"]["prompt"] for r in rows if (r["visibility"] == "visible") == pos)
        if pos:
            positive = same
        else:
            assert positive == same


def write_panels(out, panels, all_rows):
    assert wire(all_rows[:768]) == wire(panels["warm"])
    assert sha256(wire(panels["warm"])).hexdigest() == LOCKS["warm"][1]
    reserved = {r["group_id"] for n in ("tune", "route", "pair_train", *DEV) for r in panels[n]}
    assert reserved.isdisjoint(r["group_id"] for r in all_rows)
    digests = {}
    out.mkdir(parents=True, exist_ok=True)
    for n in (768, 1536, 3072):
        rows = all_rows[:n]
        assert len(rows) == n
        validate_rows(rows)
        data = wire(rows)
        path = out / f"a2_{n}.jsonl"
        if not path.exists():
            with path.open("xb") as f:
                f.write(data)
        assert path.read_bytes() == data
        digests[path.name] = sha256(data).hexdigest()
        for shot in (1, 2):
            validated, qs, _ = load_manifest(path, FIELDS, [], shot)
            assert len(validated) == n and len(qs) == 4*n
        print(path.name, digests[path.name], flush=True)
    return digests


def image_index(panels, additions):
    items, lookup = {}, {}
    for name, rows in list(panels.items()) + [("additional", additions)]:
        train = name not in DEV
        for r in rows:
            assert r["role"] == ("train" if train else "design")
            assert r["support_role"] == ("train" if train else "bank")
            assert r["scope"] == "per-camera" and r["seed"] == 42
            support = tuple(r["support_view_ids"])
            assert lookup.setdefault((train, r["category"], r["camera"]), support) == support
            images = [(name, r["group_id"], r["view_id"], r["image"], r["image_sha256"], r["rgb_sha256"])]
            images.extend(("reference" if train else "bank", g, vid, path, digest, None)
                          for g, vid, path, digest in zip(r["support_group_ids"], support, r["supports"],
                                                          r["support_sha256s"], strict=True))
            for panel, g, vid, path, digest, rgb in images:
                info = dict(panel=panel, category=r["category"], group=g, uri=path, sha=digest, rgb=rgb)
                assert items.setdefault(vid, info) == info and path.endswith("#"+digest)
    owner, digests = {}, {}
    for vid, info in items.items():
        assert owner.setdefault(info["group"], info["panel"]) == info["panel"]
        assert digests.setdefault(info["sha"], vid) == vid
    return items


def screen(panels, additions):
    import numpy as np
    from PIL import Image
    from .data import load_image

    items = image_index(panels, additions)
    once, near, minima, tested = {}, [], {}, 0
    for cat in sorted({item["category"] for item in items.values()}):
        names = [vid for vid in items if items[vid]["category"] == cat]
        images = []
        for vid in names:
            info = items[vid]
            im = load_image(info["uri"])
            rgb = sha256(b"1024x1024\n" + im.tobytes()).hexdigest()
            assert info["rgb"] in (None, rgb) and once.setdefault(rgb, vid) == vid
            images.append(np.asarray(im.convert("L").resize((96, 96), Image.Resampling.BOX)))
        # Exact squared grayscale differences: the sums of pixel products are integers below 2**53.
        x = np.stack(images).reshape(len(names), -1).astype(np.float64)
        gram = x @ x.T
        norm = np.diag(gram)
        rmse = np.sqrt((norm[:, None] + norm[None] - 2*gram) / (96*96))
        candidate = np.array([items[n]["panel"] == "additional" for n in names])
        mask = np.triu(candidate[:, None] | candidate[None, :], 1)
        tested += int(mask.sum())
        minima[cat] = float(rmse[mask].min())
        for i, j in zip(*np.where(mask & (rmse <= 3))):
            a, b = names[i], names[j]
            near.append(dict(left=a, right=b, panels=[items[a]["panel"], items[b]["panel"]],
                             rmse=float(rmse[i, j])))
        print("screen", cat, len(names), minima[cat], flush=True)
    return dict(images=len(items), by_panel=Counter(v["panel"] for v in items.values()),
                checked_pairs=tested, minima=minima, rmse_le_3=near)


def cv_review(panels, additions, near):
    import cv2
    import numpy as np
    from .data import read_member

    items = image_index(panels, additions)
    cv2.setNumThreads(1)

    def thumb(vid):
        bgr = cv2.imdecode(np.frombuffer(read_member(items[vid]["uri"]), np.uint8), cv2.IMREAD_COLOR)
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        x = cv2.resize(gray, (96, 96), interpolation=cv2.INTER_AREA).astype(np.float32)
        spectrum = cv2.dct(cv2.resize(gray, (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32))
        ac = spectrum[:8, :8].ravel()[1:]
        return x, ac > np.median(ac)

    checks = []
    for pair in near["rmse_le_3"]:
        a, ah = thumb(pair["left"])
        b, bh = thumb(pair["right"])
        checks.append(dict(**pair, cv_rmse=float(np.linalg.norm(a-b)/96), hamming=int((ah != bh).sum())))
    assert all(p["cv_rmse"] > 1.5 and p["rmse"] > 1.5 for p in checks)
    return dict(cv=cv2.__version__, verified=checks)


def categorical(rows, fields):
    return Counter("|".join(str(r[f]) for f in fields) for r in rows)


def summarize(rows):
    pos = [r for r in rows if r["visibility"] == "visible"]
    labeled = [r for r in pos if r["loc"] is not None]
    slots = {f: Counter(r["questions"][f]["answer"] for r in rows) for f in rows[0]["questions"]}
    specs = {"type": ("code",), "loc": ("loc",), "product_type": ("category", "code"),
             "product_camera_type": ("category", "camera", "code"),
             "product_camera_loc": ("category", "camera", "loc"),
             "product_camera_joint": ("category", "camera", "code", "loc")}
    cells = {k: categorical(labeled if "loc" in fields else pos, fields) for k, fields in specs.items()}
    return dict(objects=len({r["group_id"] for r in rows}), views=len(rows),
                products=len({r["category"] for r in rows}), cameras=Counter(r["camera"] for r in rows),
                vis=Counter(r["visibility"] for r in rows), slots=slots,
                unanswered_loc=len(pos)-len(labeled),
                tiny=sum(0 < r["mask_pixels"]*400 < 1024**2 for r in pos),
                support_photos=[len({s for r in rows for s in r["support_view_ids"][:j]}) for j in (1, 2)],
                support_objects=len({g for r in rows for g in r["support_group_ids"]}),
                product_camera=categorical(rows, ("category", "camera")),
                product_camera_visibility=categorical(rows, ("category", "camera", "visibility")),
                cells=cells, distinct_cells={k: len(c) for k, c in cells.items()})


def priors(train, test, condition):
    """Metadata shortcut probe. Never used to select or render a training item."""
    def keys(r):
        return tuple(r[k] for k in condition)

    def label(r):
        return r["visibility"] == "visible"

    def mode(c):
        return min(c, key=lambda v: (-c[v], v))

    states, types, locs, joint = (defaultdict(Counter) for _ in range(4))
    for r in train:
        for k in {(), keys(r)}:
            states[k][label(r)] += 1
            if label(r):
                types[k][r["code"]] += 1
                locs[k][r["loc"]] += 1
                joint[k][r["code"], r["loc"]] += 1
    score = Counter()
    for r in test:
        k = keys(r)
        state = states.get(k, states[()])
        score["visible_correct"] += mode(state) == label(r)
        if not label(r):
            continue
        score["missing"] += k not in joint
        c, l = types.get(k, types[()]), locs.get(k, locs[()])
        j = joint.get(k, joint[()])
        score["type"] += mode(c) == r["code"]
        score["loc"] += mode(l) == r["loc"]
        score["joint"] += mode(j) == (r["code"], r["loc"])
        for key_, counter, answer in (("type", types, r["code"]), ("loc", locs, r["loc"]),
                                      ("joint", joint, (r["code"], r["loc"]))):
            score[key_+"_seen"] += answer in counter.get(k, {})
    return score


def audit(panels, rows):
    scaled = {f"a2_{n}": rows[:n] for n in (768, 1536, 3072)}
    stats = {k: summarize(v) for k, v in {**panels, **scaled, "additional": rows[768:]}.items()}
    prior, exposure = {}, {}
    for name, training in scaled.items():
        exposure[name] = {}
        for j, route in enumerate(("global", "div", "pool")):
            subset = training[j::3]
            exposure[name][route] = dict(count=len(subset), visibility=Counter(r["visibility"] for r in subset),
                                          cameras=Counter(r["camera"] for r in subset))
        prior[name] = {}
        for n in DEV:
            test = panels[n]
            probes = {"global": (), "category": ("category",), "camera": ("camera",),
                      "category_camera": ("category", "camera")}
            prior[name][n] = {k: priors(training, test, fields) for k, fields in probes.items()}
    for f in FIELDS:
        templates = {role: {r["questions"][f]["prompt"].splitlines()[0] for name in sources
                            for r in panels[name] if f in r["questions"]}
                     for role, sources in (("train", TRAIN), ("dev", DEV))}
        assert all(len(v) == 1 for v in templates.values()) and templates["train"].isdisjoint(templates["dev"])
        assert {r["questions"][f]["prompt"].splitlines()[0] for r in rows} == templates["train"]
    return dict(panels=stats, metadata_probes=prior, route_schedule=exposure)


def generate(root, out):
    panels = existing(root)
    groups, support, fresh, info = pool(panels)
    info["eligibility_before_mask_check"] = available(fresh)
    source, pixels = fourier_fingerprints()
    assert all(r["source_sha256"] not in source for v in groups.values() for r in v.values())
    selected, skipped = select(fresh)
    info["skipped_ambiguous_views"] = skipped
    rows = assemble(selected, panels["warm"], groups, support, pixels)
    digests = write_panels(out, panels, rows)
    image_index(panels, rows[768:])
    report = audit(panels, rows)
    sources = [Path(__file__), *(Path(__file__).with_name(k+".py") for k in ("data", "data_build", "score_io", "text_audit"))]
    report.update(pool=info, outputs=digests, inputs=LOCKS, catalog=CATALOG, historical_identity=S0,
                  python=sys.version, sources={p.name: sha256(p.read_bytes()).hexdigest() for p in sources})
    return report


def schedule_audit(rows, draws=1999):
    """Reference distribution: preserve each original 4-workpiece block, shuffle within it."""
    import numpy as np

    routes = ("global", "div", "pool")
    state = dict(visible=2, normal=1, invisible=1)
    assert draws > 0 and len(rows) % 12 == 0
    assert all(Counter(r["visibility"] for r in rows[j:j+4]) == state for j in range(0, len(rows), 4))
    rng = np.random.default_rng(42)
    ids = np.arange(len(rows), dtype=np.int32)
    blocks = ids.reshape(-1, 4)
    # route_for_workpiece holds i%3 for each original observation after a within-block shuffle.
    allocations = np.empty((draws+1, len(rows)), dtype=np.int32)
    allocations[0] = ids % 3
    for j in range(1, draws+1):
        allocations[j] = rng.permuted(blocks, axis=1).ravel() % 3
    output, pvalues = {}, []
    for n in (768, 1536, 3072):
        if n > len(rows):
            break
        current = rows[:n]
        out = output[str(n)] = {}
        for key_ in ("visibility", "category", "camera", "code", "loc"):
            mask = np.array([key_ not in ("code", "loc") or r["visibility"] == "visible" for r in current])
            values, y = np.unique([r[key_] for r, use in zip(current, mask) if use], return_inverse=True)
            k = len(values)
            table = np.zeros((draws+1, 3, k), dtype=np.int32)
            for j, assignment in enumerate(allocations[:, :n][:, mask]):
                table[j] = np.bincount(assignment*k + y, minlength=3*k).reshape(3, k)
            assert (table.sum((1, 2)) == mask.sum()).all()
            joint = table.sum(1, keepdims=True)
            totals = table.sum(2, keepdims=True)
            assert (totals > 0).all()
            expected = totals * joint / mask.sum()
            chi2 = (((table-expected)**2)/expected).sum((1, 2))
            probs = table / totals
            tv = .5 * np.abs(probs-joint/mask.sum()).sum(2).max(1)
            gain = table.max(2).sum(1) - joint.max(2)[:, 0]
            entry = dict(counts={route: dict(zip(map(str, values), t.tolist())) for route, t in zip(routes, table[0])},
                         n=int(mask.sum()), chi2=float(chi2[0]), tv=float(tv[0]),
                         tv_q95=float(np.quantile(tv[1:], .95)), mode_gain=int(gain[0]),
                         null_mode_gain_q95=float(np.quantile(gain[1:], .95)),
                         p=float((chi2 >= chi2[0]-1e-10).mean()))
            out[key_] = entry
            pvalues.append(entry)
    adjusted = 0.
    for i, entry in enumerate(sorted(pvalues, key=lambda x: x["p"])):
        adjusted = max(adjusted, min(1., (len(pvalues)-i)*entry["p"]))
        entry["holm"] = adjusted
    return dict(seed=42, draws=draws, numpy=np.__version__, allocations=output)


def uniform_order(n):
    """No label, identifier, or pixel data are passed to this control."""
    from random import Random

    assert n % 4 == 0
    rng = Random(42)
    return [idx for i in range(0, n, 4) for idx in rng.sample(range(i, i+4), 4)]


def stratified_order(rows):
    """Choose the first minimum-cost permutation of each four in a seeded random order."""
    from itertools import permutations
    from random import Random

    assert len(rows) % 4 == 0
    rng, totals, order = Random(42), Counter(), []
    for base in range(0, len(rows), 4):
        items = {}
        for i in range(base, base+4):
            r = rows[i]
            fields = ["visibility", "category", "camera"]
            if r["visibility"] == "visible":
                fields += ["code", "loc"]
            items[i] = [(f, r[f]) for f in fields]
        candidates = list(permutations(items))
        rng.shuffle(candidates)
        best = None
        for candidate in candidates:
            increments = Counter(((base+j)%3, f, value) for j, idx in enumerate(candidate)
                                 for f, value in items[idx])
            cost = sum((2 if k[1] in ("visibility", "code") else 1)*v*(2*totals[k]+v)
                       for k, v in increments.items())
            if best is None or cost < best[0]:
                best = cost, candidate, increments
        totals.update(best[2])
        order.extend(best[1])
    return order


def order_report(rows):
    assert len(rows) == 3072
    reports = {}
    for name, ordinals in (("original", list(range(len(rows)))), ("random", uniform_order(len(rows))),
                           ("stratified", stratified_order(rows))):
        assert all(sorted(ordinals[i:i+4]) == list(range(i, i+4)) for i in range(0, len(rows), 4))
        arranged = [rows[i] for i in ordinals]
        schedule = schedule_audit(arranged, draws=1)["allocations"]
        for n, summary in schedule.items():
            for field, result in list(summary.items()):
                summary[field] = {k: result[k] for k in ("n", "counts", "chi2", "tv", "mode_gain")}
            group = arranged[:int(n)]
            summary["extra"] = dict(hash=sha256(wire(group)).hexdigest(),
                                    moved=sum(i != v for i, v in enumerate(ordinals[:int(n)])),
                                    route_changed=sum((i-v)%3 != 0 for i, v in enumerate(ordinals[:int(n)])),
                                    letters={f: [Counter(r["questions"][f]["answer"] for r in group[j::3])
                                                 for j in range(3)] for f in FIELDS})
        reports[name] = dict(indices=ordinals, counts=schedule)
    return dict(seed=42, python=sys.version, source=sha256(Path(__file__).read_bytes()).hexdigest(),
                input_sha256=sha256(wire(rows)).hexdigest(), orders=reports)


if __name__ == "__main__":
    if not __debug__ or os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise RuntimeError("source env.sh and run without -O")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["generate", "screen", "review", "stats", "schedule", "orders"])
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    root = Path(os.environ["LT_ROOT"])
    if args.workspace.resolve().parent != (root / "scores").resolve() or not args.workspace.name.startswith("training-extension-"):
        parser.error("use a dedicated scores/training-extension-* draft directory")
    if not args.report.resolve().is_relative_to(args.workspace.resolve()):
        parser.error("keep reports in the draft workspace")
    draft = args.workspace / "draft"
    if args.action == "generate":
        report = generate(root / "manifests", draft)
    else:
        panels = existing(root / "manifests")
        rows = [json.loads(v) for v in (draft / "a2_3072.jsonl").read_bytes().splitlines()]
        assert len(rows) == 3072 and rows[:768] == panels["warm"]
        if args.action == "screen":
            report = screen(panels, rows[768:])
        elif args.action == "orders":
            report = order_report(rows)
        elif args.action == "schedule":
            report = schedule_audit(rows)
        elif args.action == "review":
            report = cv_review(panels, rows[768:], json.loads((args.workspace / "near.json").read_bytes()))
        else:
            report = audit(panels, rows)
    with args.report.open("x") as output:
        output.write(json.dumps(report, sort_keys=True, indent=2)+"\n")
    print(args.report, sha256(args.report.read_bytes()).hexdigest())
