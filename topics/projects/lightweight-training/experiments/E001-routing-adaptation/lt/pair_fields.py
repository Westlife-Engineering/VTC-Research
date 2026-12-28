"""Derive P3 single questions only from the frozen P1/P2 training pairs."""
from collections import Counter, defaultdict
from hashlib import sha256
from io import BytesIO
import json
import os
from pathlib import Path
from zipfile import ZipFile

from PIL import Image

from .data import load_rows
from .data_audit import validate_pairs
from .data_build import LOC, NEG, NONE, TYPES, key, render, require
from .score_io import validate_question

LOCK = "eb83eda4d0e3ab8315c72212f82f7b744234e6d45cbc590f37e90c8c17a1a150"
SIDES = ("left", "right")
FIELDS = ("vis", "type", "loc")
MENUS = {"type": TYPES | NEG, "loc": LOC | NEG}


def fingerprint(rows):
    h = sha256()
    for p in rows:
        h.update((json.dumps(p, separators=(",", ":")) + "\n").encode())
    return h.hexdigest()


def _facts(v):
    state, gid, vid = v["visibility"], v["group_id"], v["view_id"]
    require(v["role"] == v["support_role"] == "train" and v["object_id"] == gid and
            gid.startswith(v["category"]+"/") and vid.startswith(gid+"/") and
            vid.split("_")[-2] == v["camera"], "training identity")
    require(v["scope"] == "per-camera" and v["seed"] == 42 and
            v["image"].endswith("!"+vid+"#"+v["image_sha256"]), "view provenance")
    q = v["questions"]["vis"]
    validate_question(v, "vis", q)
    require(q["question_id"] == key("v1", vid, "vis"), "question identity")
    counts, area, sibling = v["quadrant_counts"], v["mask_pixels"], v["positive_sibling"]
    if state == "visible":
        require(v["code"] in TYPES and gid.split("/")[1:3] == ["NG", v["code"]]
                and v["mask_sha256"] and sibling is None, "type or mask")
        require(len(counts) == 4 and all(type(n) is int and n >= 0 for n in counts)
                and sum(counts) == area > 0, "quadrant counts")
        peak = max(counts)
        loc = list(LOC)[counts.index(peak)] if 5*peak >= 3*area else None
        require(v["loc"] == loc, "ambiguous or inconsistent dominant quadrant")
    else:
        require(state in ("normal", "invisible") and v["code"] == v["loc"] == NONE
                and counts == [] and area == 0 and v["mask_sha256"] is None, "negative drift")
        if state == "normal":
            require(sibling is None and gid.split("/")[1] == "OK", "non-normal")
        else:
            require(gid.split("/")[1] == "NG" and sibling and sibling.startswith(gid+"/")
                    and sibling != vid, "unverified invisible")


def _source(rows):
    require(len(rows) == 768 and fingerprint(rows) == LOCK, "expected full locked pair_train")
    validate_pairs(rows)
    groups = {p["group_id"] for p in rows}
    banks, views = {}, set()
    for p in rows:
        require(p["field"] == "vis", "wrong original task")
        for s in SIDES:
            v = p[s]
            _facts(v)
            require(v["view_id"] not in views and groups.isdisjoint(v["support_group_ids"]),
                    "duplicate view or support overlap")
            views.add(v["view_id"])
            bank = (v["support_view_ids"], v["support_group_ids"], v["support_sha256s"], v["supports"])
            require(banks.setdefault((v["category"], v["camera"]), bank) == bank, "bank drift")


def menu(field, index):
    """Rotate a seeded semantic order over whole bundles, without consulting any answer."""
    width = len(MENUS[field])
    block, offset = divmod(index, width)
    order = sorted(MENUS[field], key=lambda a: key("p3-menu", field, block, a))
    return order[offset:] + order[:offset]


def pair_fields(rows, mode="strict"):
    """Use full source rows before any slicing. Return derived copies in original order."""
    require(mode in ("strict", "masked"), "unknown P3 policy")
    _source(rows)
    result = []
    for i in range(0, len(rows), 8):
        batch = rows[i:i+8]
        require(len({p["bundle_id"] for p in batch}) == 1, "incomplete source bundle")
        if mode == "strict" and any(p[s]["loc"] is None for p in batch for s in SIDES):
            continue
        for p in batch:
            out = dict(p, p3_mode=mode)
            for side in SIDES:
                v = dict(p[side], questions=p[side]["questions"].copy())
                for field, choices in MENUS.items():
                    truth = v["code" if field == "type" else "loc"]
                    if truth is None:
                        require(mode == "masked" and field == "loc" and v["visibility"] == "visible",
                                "unlicensed missing target")
                        continue
                    render(v, field, choices, menu(field, i//8), truth)
                    validate_question(v, field, v["questions"][field])
                out[side] = v
            result.append(out)
    require(len(result) == (592 if mode == "strict" else 768), "P3 cohort")
    return result


def examples(batch, permuted=False):
    """Yield actual views. The negative control swaps right views of change pairs only."""
    require(batch and len(batch)%8 == 0, "need complete bundles")
    for start in range(0, len(batch), 8):
        group = batch[start:start+8]
        index = {p["group_id"]: p for p in group}
        require(len(index) == 8 and len({p["bundle_id"] for p in group}) == 1, "split bundle")
        for p in group:
            target = p["permuted_group_id"] if permuted and p["relation"] == "change" else p["group_id"]
            require(target in index, "missing mate")
            other = index[target]
            left, right = p["left"], other["right"]
            require(right["visibility"] == p["right"]["visibility"] and
                    right["camera"] == p["right"]["camera"] and
                    right["support_view_ids"] == p["right"]["support_view_ids"] and
                    left["category"] == right["category"], "unmatched controls")
            if permuted and p["relation"] == "change":
                require(target != p["group_id"] and other["permuted_group_id"] == p["group_id"]
                        and other["relation"] == "change", "not a change derangement")
            else:
                require(left["group_id"] == right["group_id"], "invalid same-object pair")
            yield left, right


def pair_aux_fields(batch):
    """Use the same individual views for auxiliary comparisons in both pairings.

    A missing positive quadrant masks both changes in its two-object permutation orbit.
    Independent per-view Task CE still uses every valid question.
    """
    index = {p["group_id"]: p for p in batch}
    fields = {}
    for p in batch:
        mate = index[p["permuted_group_id"]] if p["relation"] == "change" else p
        fields[p["group_id"]] = tuple(f for f in FIELDS if all(
            f in r[s]["questions"] for r in (p, mate) for s in SIDES))
    return fields


def identity(rows):
    modes = {r["p3_mode"] for r in rows}
    require(len(modes) == 1, "mixed policies")
    return dict(source=LOCK, mode=modes.pop(), sha256=fingerprint(rows), groups=len(rows),
                questions=sum(len(p[s]["questions"]) for p in rows for s in SIDES))


def check_masks(rows):
    """Read only the masks of the locked training views and their named positive siblings."""
    files = defaultdict(list)
    for p in rows:
        for s in SIDES:
            v = p[s]
            files[v["image"].removeprefix("zip://").split("!")[0]].append(v)
    checks = Counter()
    for path, views in files.items():
        with ZipFile(path) as archive:
            for v in views:
                name = v["view_id"][:-4]+".png"
                require(archive.getinfo(v["view_id"]).file_size > 0, "missing view")
                if v["visibility"] != "visible":
                    require(name not in archive.NameToInfo, "negative with mask")
                    checks["absent"] += 1
                    if v["visibility"] == "invisible":
                        with Image.open(BytesIO(archive.read(v["positive_sibling"][:-4]+".png"))) as im:
                            require(im.size == (1024, 1024) and im.mode in ("1", "L")
                                    and im.getbbox() is not None, "empty sibling mask")
                        checks["invisible_siblings"] += 1
                    continue
                raw = archive.read(name)
                require(sha256(raw).hexdigest() == v["mask_sha256"], "mask checksum")
                with Image.open(BytesIO(raw)) as im:
                    require(im.size == (1024, 1024) and im.mode in ("1","L") and im.format == "PNG",
                            "unexpected mask")
                    counts = [512**2-im.crop((x,y,x+512,y+512)).histogram()[0]
                              for y in (0,512) for x in (0,512)]
                require(counts == v["quadrant_counts"], "source quadrant counts")
                checks["visible"] += 1
    return checks


def audit(rows):
    info = identity(rows)
    views = [p[s] for p in rows for s in SIDES]
    qs = [q["question_id"] for v in views for q in v["questions"].values()]
    require(len(set(qs)) == len(qs) == info["questions"], "duplicate question")
    info.update(states=Counter(v["visibility"] for v in views),
                products=len({v["category"] for v in views}),
                tiny=sum(0 < v["mask_pixels"]*400 < 1024**2 for v in views),
                codes=Counter(v["code"] for v in views if v["visibility"]=="visible"),
                locations=Counter(v["loc"] or "missing" for v in views if v["visibility"]=="visible"),
                letters={f:Counter(v["questions"][f]["answer"] for v in views if f in v["questions"])
                         for f in FIELDS})
    exposures, auxiliary = [], []
    for permuted in (False, True):
        h = sha256()
        usage = []
        for i in range(0,len(rows),8):
            batch = rows[i:i+8]
            pairs = list(examples(batch, permuted))
            original = [p[s] for p in batch for s in SIDES]
            actual = [v for pair in pairs for v in pair]
            require(sorted(map(id, original)) == sorted(map(id, actual)), "changed view exposure")
            require(Counter(v["visibility"] for v in actual) == dict(visible=4,invisible=4,normal=8),
                    "changed balance")
            for f in FIELDS:
                prompts = {v["questions"][f]["prompt"] for v in actual if f in v["questions"]}
                require(len(prompts)==1, "different menus within bundle")
            fields = pair_aux_fields(batch)
            for left,right in pairs:
                for f in fields[left["group_id"]]:
                    for v in (left, right):
                        usage.append((i, v["visibility"] == "normal", f, v["questions"][f]["question_id"]))
                change = {left["visibility"],right["visibility"]} == {"visible","invisible"}
                require((left["group_id"] != right["group_id"]) == (permuted and change),
                        "invalid control identity")
            for v in sorted(actual,key=lambda x:x["view_id"]):
                h.update(bytes.fromhex(fingerprint([v])))
        exposures.append(h.hexdigest())
        auxiliary.append(sorted(usage))
    require(auxiliary[0] == auxiliary[1], "changed per-view auxiliary exposure")
    info["change_aux_pairs"] = {f:sum(1 for _, stable, field, _ in auxiliary[0]
                                      if not stable and field == f)//2 for f in FIELDS}
    require(exposures[0] == exposures[1], "permutation exposure")
    info["per_batch_exposure_sha256"] = exposures[0]
    return info


def main():
    file = Path(os.environ["LT_ROOT"])/"manifests/pair_train.jsonl"
    require(sha256(file.read_bytes()).hexdigest()==LOCK, "pair_train hash")
    rows = load_rows(file)
    _source(rows)
    report = dict(masks=check_masks(rows))
    for mode in ("strict","masked"):
        report[mode] = audit(pair_fields(rows,mode))
    print(json.dumps(report,sort_keys=True,indent=2))


if __name__ == "__main__":
    main()
