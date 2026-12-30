"""L10. Freeze the full W donor-by-receiver design before any charge answers."""
from __future__ import annotations

import argparse
from collections import defaultdict
import csv
from datetime import datetime
from fractions import Fraction
from io import StringIO
from itertools import combinations
import json
import math
from pathlib import Path
import shlex
import sys

from . import inc_fuse as f
from .config import digest
from .inc_fuse import require
from .runlog import write_json

MANIFEST = "5a7779058177611b2fd39e69795eedb853375e5b42ed38937ece6d048991ee21"
GEOM = "0586cdc0a86b0aa864d882588515481721818bb4532e62f3345c89b1e5b4407f"
ACCEPTED = "ff733541bd8498e675c3926a33551d9c4bc07260533cf763db71e06e6108f998"
STRATA = ("no_qs", "no_overlap", "area_reverse", "time_reverse", "strength_reverse")
SCHEMA = "e002/L10-charge-design-v1"


def rank(pid):
    return f.sha(("L10-charge-"+pid).encode("ascii"))


def allocate(pairs):
    groups = defaultdict(lambda: defaultdict(list))
    for pid, p in pairs.items():
        groups[p["product"], p["camera"]][p["code"]].append(pid)
    result = {}
    for key, codes in sorted(groups.items()):
        result[key] = {code: sorted(ids, key=rank)[:2] for code, ids in sorted(codes.items()) if len(ids) >= 2}
    return result


def population(root, hashes):
    pairs, _, manifest = f.cohort(root/"dataset/data", hashes)
    require(manifest == MANIFEST and len(pairs) == 1080, "W cohort")
    groups = allocate(pairs)
    require(len(groups) == 90 and all(2 <= len(g) <= 4 for g in groups.values()), "camera coverage")
    require(sum(map(len, groups.values())) == 265, "eligible codes")
    return pairs, groups


def eligible_ids(root):
    _, groups = population(Path(root), {})
    return sorted(r for g in groups.values() for _, r in g.values())


def separation(rows, pairs):
    values = defaultdict(dict)
    for row in rows:
        if row["key"] != "full.full":
            continue
        pid, s = row["pair_id"], row["support"]
        require(pid in pairs and s in ("R1", "R2") and s not in values[pid]
                and pairs[pid]["support"][s] == row["support_view"], "wrong full.full endpoint")
        d = float(row["v"]) - float(row["n"])
        require(math.isfinite(d), "nonfinite separation")
        values[pid][s] = d
    require(values.keys() == pairs.keys() and all(len(v) == 2 for v in values.values()), "missing full.full")
    return values


def questions(rows, items):
    seen, templates = set(), {}
    for q in rows:
        if q["kind"] != "binary":
            continue
        view = q["view_id"]
        item = items[view]
        require(view not in seen and q["question_id"] == view+"::binary"
                and all(item[k] == q[k] for k in ("product", "camera", "role", "pair_id"))
                and q["truth_letter"] == ("Yes" if item["role"] == "visible" else "No"), "binary identity")
        seen.add(view)
        key = q["product"], q["camera"]
        body = tuple(q[k] for k in ("prefix", "stem", "body", "prompt", "max_new_tokens", "options", "menu"))
        require(templates.setdefault(key, body) == body, "binary template differs")
    require(seen == items.keys(), "missing binary question")


def annotate(item, scores):
    coverage = item["coverage"]
    require(len(coverage) == 24 and all(len(row) == 24 for row in coverage)
            and all(0 <= v <= 1 for row in coverage for v in row), "invalid coverage")
    cells = {24*y+x for y, row in enumerate(coverage) for x, v in enumerate(row) if v > 0}
    require(cells and item["mask_pixels"] > 0, "empty visible mask")
    stamp = datetime.strptime(Path(item["view_id"]).stem[-14:], "%Y%m%d%H%M%S")
    return dict(area=item["mask_pixels"], time=stamp, cells=cells, strength=(scores["R1"]+scores["R2"])/2)


def contrast(key, a, b, group, data):
    da, ra = group[a]
    db, rb = group[b]
    require(a < b and len({da, db, ra, rb}) == 4, "invalid code block")
    result = dict(product=key[0], camera=key[1], a=a, b=b, da=da, db=db, ra=ra, rb=rb,
                  no_qs="QS" not in (a, b))
    # Compare sums of log distances via exact products of area ratios to preserve ties.
    ratios, seconds, overlaps = [], [], []
    for label, d, r in (("aa", da, ra), ("bb", db, rb), ("ab", da, rb), ("ba", db, ra)):
        x, y = data[d], data[r]
        area = sorted((x["area"], y["area"]))
        ratios.append(Fraction(area[1], area[0]))
        seconds.append(int(abs(x["time"]-y["time"]).total_seconds()))
        overlaps.append(len(x["cells"] & y["cells"]))
        result["touch_"+label] = overlaps[-1]
    same, cross = ratios[0]*ratios[1], ratios[2]*ratios[3]
    t, u = sum(seconds[:2]), sum(seconds[2:])
    d = data[da]["strength"]-data[db]["strength"]
    r = data[ra]["strength"]-data[rb]["strength"]
    result.update(no_overlap=not any(overlaps), area_reverse=same >= cross, area_tie=same == cross,
                  time_reverse=t >= u, time_tie=t == u, strength_reverse=d*r < 0, strength_tie=d*r == 0,
                  log_area_same=math.log(same), log_area_cross=math.log(cross),
                  seconds_same=t, seconds_cross=u, donor_strength_gap=d, receiver_strength_gap=r)
    return result


def summary(blocks):
    for key in ("all", *STRATA):
        rows = [b for b in blocks if key == "all" or b[key]]
        products = len({b["product"] for b in rows})
        cameras = len({(b["product"], b["camera"]) for b in rows})
        yield dict(stratum=key, blocks=len(rows), products=products, product_cameras=cameras,
                   interval_eligible=products >= 10 and cameras >= 30,
                   **{k:sum(b[k] for b in rows) for k in (*STRATA, "time_tie", "area_tie", "strength_tie")})


def design(root):
    hashes = {}
    pairs, groups = population(root, hashes)
    base = root/"dataset/data"
    known = {name:sig for sig, name in (s.split() for s in f.read(base/"MANIFEST.sha256", hashes).decode().splitlines())}

    def records(name):
        raw = f.read(base/name, hashes)
        require(f.sha(raw) == known[name], name)
        return map(json.loads, raw.splitlines())

    items = {i["view_id"]:i for i in records("items.jsonl")}
    questions(records("questions.jsonl"), items)
    directory = root/"summary/geom-fuse"
    meta = f.read(directory/"audit.json", hashes)
    require(f.sha(meta) == GEOM, "W geom-fuse audit")
    info = json.loads(meta)
    raw = f.read(directory/"inputs.csv", hashes)
    require(info["manifest"] == MANIFEST and info["root"] == str(root)
            and f.sha(raw) == info["sha"]["inputs.csv"], "W geom-fuse inputs")
    scores = separation(csv.DictReader(raw.decode().splitlines()), pairs)
    accepted = f.read(root/"acceptance/inputs.json", hashes)
    require(f.sha(accepted) == ACCEPTED, "W processor acceptance")
    proof = json.loads(accepted)
    expected = {i["view"]:i["pixels"] for i in proof["inputs"]}
    require(proof["manifest"] == MANIFEST and len(expected) == len(proof["inputs"]) == 2340, "W pixels")
    for path, sig in proof["assets"].items():
        require(f.sha(f.read(Path(path), hashes)) == sig, "processor asset")

    trials, pixels, data = {}, {}, {}
    assignments, combinations_table, blocks = [], [], []
    for key, group in groups.items():
        for code, (donor, receiver) in group.items():
            trials[receiver] = [d for d, _ in group.values()]
            for role, pid in (("donor", donor), ("receiver", receiver)):
                pair = pairs[pid]
                v, n = pair["visible"]["view_id"], pair["normal"]["view_id"]
                for view in (v, n):
                    item = items[view]
                    require(view not in pixels, "reused view")
                    pixels[view] = dict(image=item["image_sha256"], rgb=item["resized_sha256"], sha0=expected[view])
                z = data[pid] = annotate(items[v], scores[pid])
                assignments.append(dict(product=key[0], camera=key[1], code=code, role=role, pair_id=pid,
                                        rank_sha=rank(pid), visible=v, normal=n, time=z["time"].isoformat(),
                                        mask_pixels=z["area"], touched=len(z["cells"]), d_r1=scores[pid]["R1"],
                                        d_r2=scores[pid]["R2"], strength=z["strength"]))
            for donor_code, (d, _) in group.items():
                require(pairs[d]["support"] == pairs[receiver]["support"], "different camera supports")
                combinations_table.append(dict(product=key[0], camera=key[1], receiver_code=code, receiver=receiver,
                                               donor_code=donor_code, donor=d, same=code == donor_code))
        blocks.extend(contrast(key, a, b, group, data) for a, b in combinations(group, 2))
    require((len(trials), len(pixels), len(combinations_table), len(blocks)) == (265, 1060, 813, 274), "design counts")
    require(sum(b["time_reverse"] for b in blocks) == 10 and sum(b["time_tie"] for b in blocks) == 7,
            "W timestamp check")
    tables = {"main.csv":list(summary(blocks)), "blocks.csv":blocks, "assignments.csv":assignments,
              "trials.csv":combinations_table, "pixels.csv":[dict(view_id=v, **pixels[v]) for v in sorted(pixels)]}
    return (trials, pixels, blocks), tables, hashes, items


def verify_image(base, item, pixel):
    import torch
    from . import images
    from .runlog import tensor_digest

    path = base/item["image"]
    require(path.resolve().is_relative_to(base) and digest(path) == pixel["image"], "original file")
    rgb = images.rgb(path)
    require(images.resized_digest(rgb) == pixel["rgb"], "resized RGB")
    x, grid = images.pixels([rgb])
    require(x.dtype == torch.bfloat16 and x.shape == (2304, 1176) and grid.tolist() == [[1, 48, 48]]
            and tensor_digest(x) == pixel["sha0"], "BF16 processor mismatch")


def encode(rows):
    out = StringIO(newline="")
    w = csv.DictWriter(out, fieldnames=list(rows[0]), lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    return out.getvalue().encode()


def index(root):
    """Re-derive the assignment and verify its accepted files without decoding images again."""
    root = Path(root).resolve()
    out = root/"summary/charge-design"
    audit = json.loads((out/"audit.json").read_bytes())
    require(audit["schema"] == SCHEMA and audit["root"] == str(root) and audit["manifest"] == MANIFEST
            and audit["module"] == digest(__file__) and audit["verified_views"] == 1060, "charge design audit")
    result, tables, hashes, _ = design(root)
    require(hashes == audit["inputs"] and tables.keys() == audit["sha"].keys(), "design sources")
    for name, rows in tables.items():
        require(digest(out/name) == audit["sha"][name] == f.sha(encode(rows)), f"design mismatch {name}")
    return result


def main():
    import torch
    torch.set_num_threads(1)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    root, out = args.root.resolve(), args.out.resolve()
    require(not out.exists(), "use a fresh output directory")
    (_, pixels, _), tables, inputs, items = design(root)
    for i, view in enumerate(sorted(pixels), 1):
        verify_image(root/"dataset/data", items[view], pixels[view])
        if i % 200 == 0:
            print(i, "verified", flush=True)
    out.mkdir(parents=True)
    sha = {}
    for name, rows in tables.items():
        raw = encode(rows)
        (out/name).write_bytes(raw)
        sha[name] = f.sha(raw)
        require(digest(out/name) == sha[name], "write mismatch")
    write_json(out/"audit.json", dict(schema=SCHEMA, root=str(root), manifest=MANIFEST, sha=sha, inputs=inputs,
        command=shlex.join(sys.orig_argv), cwd=str(Path.cwd()), module=digest(__file__), verified_views=len(pixels),
        roles="Ascending SHA256 of ASCII L10-charge- + pair_id within product/camera/code. First donor, second receiver.",
        diagnostics="Visible filename clock seconds, log native mask area, shared positive coverage cells, "
                    "mean full.full separation over both supports. Filename times unverified as capture times.",
        counts={name:len(rows) for name, rows in tables.items()}))
    print(tables["main.csv"][0], flush=True)


if __name__ == "__main__":
    main()
