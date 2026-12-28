"""Change only the ordered reference assignment of E001 dev1/dev2, preserving every question."""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
import os
from pathlib import Path
import sys

from .data import load_image
from .data_build import CAMERAS, DATA, uri
from .score_io import FIELDS, load_manifest
from .train_extension import CATALOG, CATEGORY, ROLE, DEV, LOCKS, existing, image_index, training_rows, wire

VERSION = "lt-reference-v1"
A2_SHA = "7c2b8f19c8626349275c6ccc2756e0d34f2f80576ec721fb2b87fdd9934f024a"
SLOTS = ("support_group_ids", "support_view_ids", "supports", "support_sha256s")
MODES = {"refswap": 42, "ref2027": 2027}


def rank(seed, category, gid):
    return sha256(f"{seed}/{category}/{gid}".encode()).hexdigest()


def validate_bank(views):
    assert sorted(views) == CAMERAS
    first = views["C1"]
    for camera, v in views.items():
        assert v["role"] == "bank" and v["camera"] == camera
        assert v["category"] == first["category"] and v["capture_timestamp"] == first["capture_timestamp"]
        assert v["object_id"] == v["group_id"] == first["group_id"]
        assert v["visibility"] == "normal" and v["visibility_evidence"]
        assert v["official_view_code"] == v["object_defect_code"] == "OK"
        assert v["mask_member"] is None and v["mask_sha256"] is None and not v["mask_pixels"]
        assert "filename_code" not in v and v["source_sha256"] and v["rgb_sha256"]


def bank_groups(cats):
    bank = defaultdict(dict)
    h = sha256()
    with (DATA / "catalog.jsonl").open("rb") as stream:
        for line in stream:
            h.update(line)
            if ROLE.search(line).group(1) != b"bank" or CATEGORY.search(line).group(1).decode() not in cats:
                continue
            v = json.loads(line)
            item = bank[v["group_id"]]
            assert v["camera"] not in item and v["category"] in cats
            item[v["camera"]] = v
    assert h.hexdigest() == CATALOG
    assert len(cats) == 24 and len(bank) == len(cats)*32
    for views in bank.values():
        validate_bank(views)
    assert Counter(v["C1"]["category"] for v in bank.values()) == {cat: 32 for cat in cats}
    return bank


def allocation(bank, seed):
    candidates = defaultdict(list)
    for g, views in bank.items():
        candidates[views["C1"]["category"]].append(g)
    return {c: sorted(groups, key=lambda g: rank(seed, c, g))[:2] for c, groups in candidates.items()}


def slots(row, groups, bank):
    assert len(set(groups)) == len(groups) == 2
    views = [bank[g][row["camera"]] for g in groups]
    assert all(v["category"] == row["category"] and v["group_id"] != row["group_id"] for v in views)
    return dict(support_group_ids=list(groups), support_view_ids=[v["view_id"] for v in views],
                supports=[uri(v) for v in views], support_sha256s=[v["source_sha256"] for v in views])


def replace(row, panel, mode, ordered, bank):
    assert row["role"] == "design" and row["support_role"] == "bank" and row["scope"] == "per-camera"
    assert row["version"] == "lt-real-v1" and row["seed"] == 42 and panel in DEV
    refs = slots(row, ordered[row["category"]], bank)
    return dict(row, **refs, seed=MODES[mode], version=VERSION, question_seed=42,
                support_order="reversed" if mode == "refswap" else "ranked",
                control=f"{panel}_{mode}")


def verify(old, new, panel, mode, bank):
    assert len(old) == len(new)
    original = allocation(bank, 42)
    ranked = allocation(bank, MODES[mode])
    groups, seen, agreement = {}, {}, Counter()
    for a, b in zip(old, new, strict=True):
        assert b["control"] == panel+"_"+mode and b["seed"] == MODES[mode]
        assert b["question_seed"] == 42 and b["version"] == VERSION
        assert b["support_order"] == ("reversed" if mode == "refswap" else "ranked")
        assert set(b) == set(a) | {"control", "question_seed", "support_order"}
        assert all(a[k] == b[k] for k in a if k not in (*SLOTS, "seed", "version"))
        assert wire([a["questions"]]) == wire([b["questions"]])
        cat, cam = a["category"], a["camera"]
        assert slots(a, original[cat], bank) == {k: a[k] for k in SLOTS}
        refs = ranked[cat][::-1] if mode == "refswap" else ranked[cat]
        assert slots(b, refs, bank) == {k: b[k] for k in SLOTS}
        assert groups.setdefault(cat, refs) == refs
        assert seen.setdefault((cat, cam), b["supports"]) == b["supports"]
        same = a["support_view_ids"][0] == b["support_view_ids"][0]
        agreement["same_first"] += same
        agreement["changed_first"] += not same
        agreement["same_second"] += a["support_view_ids"][1] == b["support_view_ids"][1]
        n = len(set(a["support_view_ids"]) & set(b["support_view_ids"]))
        agreement["shared_"+str(n)] += 1
    shots = [len({v for r in new for v in r["support_view_ids"][:k]}) for k in (1, 2)]
    return dict(n=len(new), query_overlap=agreement, products=len(groups), distinct_support_photos=shots,
                unchanged_questions=sum(len(r["questions"]) for r in new))


def read_inputs(root):
    panels = existing(root / "manifests")
    raw = (root / "scores/training-extension-v1/draft/a2_3072.jsonl").read_bytes()
    assert sha256(raw).hexdigest() == A2_SHA
    additions = list(map(json.loads, raw.splitlines()))[768:]
    assert len(additions) == 2304 and len({r["group_id"] for r in additions}) == 2304
    bank = bank_groups({r["category"] for r in panels["dev1"]})
    items = image_index(panels, additions)
    # Manifests carry a raw SHA for the support image but only a query RGB hash.
    missing = {vid for vid, v in items.items() if v["panel"] == "reference"}
    assert len(missing) == 240
    for v in training_rows(DATA / "catalog.jsonl", {r["category"] for r in panels["warm"]}):
        if v["view_id"] in missing:
            item = items[v["view_id"]]
            assert item["sha"] == v["source_sha256"] and v["visibility"] == "normal"
            item["rgb"] = v["rgb_sha256"]
            missing.remove(v["view_id"])
    assert not missing
    queries = {x["group"] for x in items.values() if x["panel"] != "bank"}
    assert queries.isdisjoint(bank)
    for n in DEV:
        original, qids, _ = load_manifest(root / f"manifests/{n}.jsonl", FIELDS, [], 2)
        assert original == panels[n] and len(qids) == 768
    return panels, additions, bank, items


def make(panels, bank):
    old, other = allocation(bank, 42), allocation(bank, 2027)
    rev = {k: g[::-1] for k, g in old.items()}
    panels_out, report = {}, {}
    for name in DEV:
        for mode, refs in (("refswap", rev), ("ref2027", other)):
            stem = name+"_"+mode
            rows = [replace(row, name, mode, refs, bank) for row in panels[name]]
            report[stem] = verify(panels[name], rows, name, mode, bank)
            panels_out[stem] = rows
    cross = {f"old_{i+1}_new_{j+1}": sorted(k for k in old if old[k][i] == other[k][j])
             for i in (0, 1) for j in (0, 1)}
    return panels_out, dict(panels=report, seed42=old, seed2027=other, cross=cross)


def write_drafts(draft, panels, report):
    draft.mkdir(parents=True, exist_ok=True)
    for name, rows in panels.items():
        path = draft / (name+".jsonl")
        encoded = wire(rows)
        if path.exists():
            assert path.read_bytes() == encoded
        else:
            with path.open("xb") as f:
                f.write(encoded)
        for shot in (1, 2):
            checked, lookup, meta = load_manifest(path, FIELDS, [], shot)
            assert meta["support_seed"] == rows[0]["seed"]
            assert len(lookup) == len(rows)*4 and meta["distinct_support_views"] == report["panels"][name]["distinct_support_photos"][shot-1]
            for original, item in zip(rows, checked, strict=True):
                assert original["questions"] == item["questions"]
                assert item["support_view_ids"] == original["support_view_ids"][:shot]
        report["panels"][name].update(sha256=sha256(encoded).hexdigest(), size=len(encoded))
        print(name, report["panels"][name], flush=True)


def add_references(items, bank, report):
    result = {k: dict(v) for k, v in items.items()}
    refs = {g for seed in ("seed42", "seed2027") for pair in report[seed].values() for g in pair}
    for gid in sorted(refs):
        for cam in CAMERAS:
            v = bank[gid][cam]
            vid = v["view_id"]
            info = dict(group=gid, category=v["category"], uri=uri(v), sha=v["source_sha256"], panel="bank")
            if vid in result:
                assert all(result[vid][k] == value for k, value in info.items())
            result[vid] = dict(**info, rgb=v["rgb_sha256"])
    assert {v["group"] for v in result.values() if v["panel"] == "bank"} == refs
    assert len({item["sha"] for item in result.values()}) == len(result)
    return result


def screen(items):
    import numpy as np
    from PIL import Image
    from .train_extension import fourier_fingerprints

    source, external_rgb = fourier_fingerprints()
    unique, near, minima, checked = set(), [], {}, 0
    for category in sorted({v["category"] for v in items.values()}):
        names = [vid for vid, v in items.items() if v["category"] == category]
        thumbnails = []
        for vid in names:
            v = items[vid]
            image = load_image(v["uri"])
            data = image.tobytes()
            decoded = sha256(b"1024x1024\n" + data).hexdigest()
            assert decoded == v["rgb"] and decoded not in unique
            unique.add(decoded)
            if v["panel"] == "bank":
                assert v["sha"] not in source and sha256(data).hexdigest() not in external_rgb
            thumbnails.append(np.asarray(image.convert("L").resize((96, 96), Image.Resampling.BOX)))
        x = np.stack(thumbnails).reshape(len(names), -1).astype(np.float64)
        gram = x @ x.T
        norms = np.diag(gram)
        rmse = np.sqrt((norms[:, None]+norms[None, :]-2*gram)/(96**2))
        ref = np.asarray([items[v]["panel"] == "bank" for v in names])
        groups = np.asarray([items[v]["group"] for v in names])
        mask = np.triu((ref[:, None] | ref[None, :]) & (groups[:, None] != groups[None, :]), 1)
        minima[category] = float(rmse[mask].min())
        checked += int(mask.sum())
        for i, j in zip(*np.where(mask & (rmse <= 3)), strict=True):
            a, b = names[i], names[j]
            near.append(dict(left=a, right=b, sources=[items[a]["panel"], items[b]["panel"]],
                             rmse=float(rmse[i, j])))
        print(category, len(names), minima[category], flush=True)
    return dict(images=len(items), by_panel=Counter(v["panel"] for v in items.values()),
                checked_pairs=checked, minima=minima, rmse_le_3=near)


def review(items, report):
    import cv2
    import numpy as np
    from .data import read_member

    cv2.setNumThreads(1)

    def convert(vid):
        data = read_member(items[vid]["uri"])
        gray = cv2.cvtColor(cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR), cv2.COLOR_BGR2GRAY)
        thumb = cv2.resize(gray, (96, 96), interpolation=cv2.INTER_AREA).astype(np.float32)
        small = cv2.resize(gray, (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32)
        ac = cv2.dct(small)[:8, :8].ravel()[1:]
        return thumb, ac > np.median(ac)

    checked = []
    for p in report["rmse_le_3"]:
        a, ah = convert(p["left"])
        b, bh = convert(p["right"])
        checked.append(dict(**p, hamming=int((ah != bh).sum()), cv_rmse=float(np.linalg.norm(a-b)/96)))
    assert all(p["cv_rmse"] > 1.5 and p["rmse"] > 1.5 for p in checked)
    return dict(cv=cv2.__version__, verified=checked)


def main():
    if not __debug__ or os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise RuntimeError("source env.sh and run without -O")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["generate", "screen", "review"])
    parser.add_argument("--archive", default="reference-v1")
    args = parser.parse_args()
    root = Path(os.environ["LT_ROOT"])
    assert Path(args.archive).name == args.archive and args.archive.startswith("reference-v1")
    workspace = root / "scores" / args.archive
    workspace.mkdir(parents=True, exist_ok=True)
    panels, _, bank, existing_items = read_inputs(root)
    new, report = make(panels, bank)
    items = add_references(existing_items, bank, report)
    if args.action == "generate":
        write_drafts(workspace / "draft", new, report)
        print("cross", report["cross"])
        report.update(python=sys.version, catalog=CATALOG, bank_groups=len(bank),
                      selected_bank_views=sum(v["panel"] == "bank" for v in items.values()),
                      original=LOCKS, extension=A2_SHA,
                      sources={p: sha256(Path(__file__).with_name(p).read_bytes()).hexdigest() for p in
                               ("reference_panels.py", "score_io.py", "data.py", "data_build.py", "train_extension.py")})
    elif args.action == "screen":
        report = screen(items)
    else:
        report = review(items, json.loads((workspace / "screen.json").read_bytes()))
    path = workspace / f"{args.action}.json"
    data = json.dumps(report, sort_keys=True, indent=2)+"\n"
    if not path.exists():
        with path.open("x") as f:
            f.write(data)
    assert path.read_text() == data
    print(path, sha256(data.encode()).hexdigest(), flush=True)


if __name__ == "__main__":
    main()
