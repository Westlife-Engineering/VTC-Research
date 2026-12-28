"""DScale4. Training-only suffix transforms and CPU audit of cached visual inputs."""
from collections import Counter
from copy import deepcopy
from hashlib import sha256
from io import BytesIO
import json
import os
from pathlib import Path

from .data_build import key, render
from .score_io import NAMES, check, load_manifest, validate_question

PREFIX = "7c2b8f19c8626349275c6ccc2756e0d34f2f80576ec721fb2b87fdd9934f024a"
REPLAY = "cd73ab2a6cc753b001183fc8e5f1e64d0c1a34961a7efea594ed2b0d2c092573"
FIELDS = ("vis", "type", "loc")
ROUTES = ("global", "div", "pool")
ARMS = ("replay", "route_plus", "route_minus", "support2", "options")
WINDOW = 96 * 8
N = 3 * WINDOW


def settings(arm):
    """Apply to a *suffix-local* learn.stream config after validating the original rows."""
    check(arm in ARMS, "unknown view arm")
    shift = {"route_plus": 1, "route_minus": -1}.get(arm, 0)
    return dict(routes=list(ROUTES[shift:] + ROUTES[:shift]), slots=[int(arm == "support2")])


def read_train(path, size, lock):
    check(path.resolve() == path and sha256(path.read_bytes()).hexdigest() == lock, "train lock")
    files = []
    rows, _, meta = load_manifest(path, FIELDS, files, shot=2)
    check(files[0]["sha256"] == lock and meta["role"] == "train" and
          meta["groups"] == meta["views"] == meta["objects"] == size and
          meta["questions"] == 3 * size and all(r["version"] == "lt-real-v1" and
          r["group_id"] == r["object_id"] for r in rows), "train identity")
    return rows


def paired_train(root):
    folder = root / "manifests"
    prefix = read_train(folder / "a2_original_3072.jsonl", 3072, PREFIX)
    rows = read_train(folder / "scale_replay_2304.jsonl", N, REPLAY)
    old = {r["group_id"]: (i, r) for i, r in enumerate(prefix)}
    for i, r in enumerate(rows):
        j, source = old[r["group_id"]]
        check(r == source and j % 3 == i % 3, "changed replay or original route")
        if i % 24 == 0:
            for offset in range(3):
                check(Counter(x["visibility"] for x in rows[i+offset:i+24:3]) ==
                      dict(normal=2, visible=4, invisible=2), "route composition")
    return rows


def minimal_support(rows):
    """First hit per product/camera, leaving both support slots and source order intact."""
    cells, by_product, hashes = {}, {}, {}
    for r in rows:
        cat, camera = r["category"], r["camera"]
        check(r["role"] == r["support_role"] == "train" and camera in ("C1","C2","C3","C4","C5"),
              "train references only")
        groups = r["support_group_ids"]
        check(len(set(groups)) == len(groups) == 2 and by_product.setdefault(cat, groups) == groups,
              "normal support identity")
        first = cells.setdefault((cat, camera), r)
        for field in ("support_view_ids", "support_sha256s", "supports"):
            check(first[field] == r[field], "inconsistent support")
        for group, view, h, uri in zip(groups, r["support_view_ids"], r["support_sha256s"],
                                       r["supports"], strict=True):
            check(group.startswith(cat + "/OK/") and view.startswith(group + "/") and
                  f"_{camera}_" in view.split("/")[-1] and uri.endswith(f"!{view}#{h}") and
                  hashes.setdefault(h, view) == view, "wrong support product, camera or hash")
    refs = {g for groups in by_product.values() for g in groups}
    check(len(by_product) == 24 and len(cells) == 120 and len(refs) == 48 and
          len(set(hashes.values())) == len(hashes) == 240 and
          not refs.intersection(r["group_id"] for r in rows), "incomplete or overlapping references")
    return list(cells.values())


def emit(folder, name, records):
    path = folder / name
    with path.open("x") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False, separators=(",", ":"), allow_nan=False) + "\n")
    return sha256(path.read_bytes()).hexdigest()


def visual(root, rows, refs, folder):
    """Replay the real train cache on CPU. Never instantiate Host or create cache entries."""
    import torch
    from .host import freeze_key, tensor_hash
    from .routes import Routes

    cache = {}
    def get(view, h, optional=False):
        spec = freeze_key(448, view, h, [16])
        ident = sha256(json.dumps(spec, sort_keys=True).encode()).hexdigest()
        path = root / "cache/vision-448" / (ident + ".pt")
        check(path.resolve() == path, "cache path")
        if optional and not path.exists():
            return None
        raw = path.read_bytes()
        entry = torch.load(BytesIO(raw), map_location="cpu", weights_only=True)
        check(entry["key"] == spec and entry["id"] == ident, "cache key")
        data = entry["data"]
        check(tuple(data["hw"]) == (16, 16) and all(data[k].shape == size and
              data[k].dtype == torch.bfloat16 and torch.isfinite(data[k]).all()
              for k,size in (("z",(256,3584)), ("h16",(256,4,1280)))), "cache data")
        cache[ident] = sha256(raw).hexdigest()
        return data

    supports = {}
    ref_hash = {}
    for r in refs:
        for slot, (v, h) in enumerate(zip(r["support_view_ids"], r["support_sha256s"], strict=True)):
            value = get(v, h, optional=slot == 1)
            if value is not None:
                supports[v] = value
                ref_hash[v] = tensor_hash(Routes(value, []).route("pool", 16)["z"])

    hashes = []
    distinct = {arm: set() for arm in ARMS[:3]}
    for i,r in enumerate(rows):
        q = get(r["view_id"], r["image_sha256"])
        first, second = r["support_view_ids"]
        routes = Routes(q, [supports[first]])
        slots = {name: routes.route(name, 64) for name in ROUTES}
        digests = {name: tensor_hash(s["z"]) for name,s in slots.items()}
        for arm in distinct:
            distinct[arm].add(digests[settings(arm)["routes"][i%3]])
        record = dict(i=i, view=r["view_id"], parent=ROUTES[i%3], query=digests,
                      reference=ref_hash[first], overlap=len(set(slots["global"]["idx"].tolist())
                                                           & set(slots["div"]["idx"].tolist())))
        if second in supports:
            record["reference2"] = ref_hash[second]
            if record["parent"] == "global":
                record["global2"] = tensor_hash(Routes(q,[supports[second]]).route("global",64)["z"])
        hashes.append(record)
        if (i+1) % 384 == 0:
            print("CPU train views", i+1, flush=True)
    return dict(cache_sha256=emit(folder, "cache.jsonl", [cache]),
                views_sha256=emit(folder, "views.jsonl", hashes),
                references=len(supports), distinct_references=len(set(ref_hash.values())),
                second_rows=sum("reference2" in r for r in hashes),
                global_second=sum("global2" in r for r in hashes),
                global_changed=sum("global2" in r and r["global2"] != r["query"]["global"] for r in hashes),
                unique={arm:len(group) for arm,group in distinct.items()},
                both={arm:len(distinct["replay"] | group) for arm,group in distinct.items()},
                unique_all=len(set.union(*distinct.values())),
                triple_distinct=sum(len(set(r["query"].values())) == 3 for r in hashes),
                overlap=Counter(r["overlap"] for r in hashes))


def rows_hash(rows):
    """Same compact JSONL serialization as DScale2. Preserve insertion order."""
    h = sha256()
    for row in rows:
        h.update((json.dumps(row, ensure_ascii=False, separators=(",", ":"), allow_nan=False)+"\n").encode())
    return h.hexdigest()


def targets(old, width, offset):
    """Give each letter floor/ceil count, then minimize unchanged targets by pair swaps."""
    size = len(old)
    result = [(offset + j) % width for j in range(size)]
    for i, label in enumerate(old):
        if label == result[i]:
            for j, previous in enumerate(old):
                if previous != label and result[j] != label:
                    result[i], result[j] = result[j], result[i]
                    break
    # A label with a+b occurrences across the two lists forces at least a+b-size coincidences.
    unavoidable = max(0, max(Counter(old + result).values()) - size)
    check(sum(a == b for a,b in zip(old,result,strict=True)) == unavoidable, "avoidable label tie")
    return result


def reorder(rows):
    """Hash-shuffle independently within each route and 96-update window. No process RNG."""
    result = deepcopy(rows)
    for start in range(0, len(rows), WINDOW):
        for route in range(3):
            for field in FIELDS:
                ids = sorted(range(start + route, start + WINDOW, 3),
                             key=lambda i: key("DScale4-v1", field, rows[i]["view_id"]))
                old = [rows[i]["questions"][field]["target"] for i in ids]
                offset = start + route * len(ids)
                # Each 256-row type block has four extra letters mod 9. These starts
                # balance by route and window, including all three cumulative checkpoints.
                if field == "type":
                    offset = ((0,2,5), (4,7,1), (6,3,8))[start // WINDOW][route]
                labels = targets(old, len(NAMES[field]), offset)
                for i, target in zip(ids, labels, strict=True):
                    row = result[i]
                    q = rows[i]["questions"][field]
                    truth = q["semantic_answer"]
                    order = sorted(NAMES[field].keys() - {truth},
                                   key=lambda x: key("DScale4-v1", q["question_id"], x))
                    order.insert(target, truth)
                    render(row, field, NAMES[field], order, truth)
                    new = row["questions"][field]
                    validate_question(row, field, new)
                    check(new["question_id"] == q["question_id"] and new["letters"] == q["letters"]
                          and new["target"] == target and new["semantic_answer"] == truth and
                          all(new["prompt"].splitlines()[j] == q["prompt"].splitlines()[j] for j in (0,-1)),
                          "question identity, target or stem drift")
    return result


def transform(rows, arm):
    """Validate complete original suffix. Apply settings(arm) separately for stream and host."""
    settings(arm)
    check(len(rows) == N and rows_hash(rows) == REPLAY, "requires locked DScale2 replay")
    return reorder(rows) if arm == "options" else deepcopy(rows)


def presentation(row, i, arm):
    """Expected suffix-local stream entry. The prefix ends at 3,072, a multiple of three."""
    spec = settings(arm)
    return dict(i=i, epoch=0, view_id=row["view_id"], route=spec["routes"][i%3], k=64,
                supports=[row["support_view_ids"][spec["slots"][0]]],
                qids=[row["questions"][f]["question_id"] for f in FIELDS])


def comparison(rows, changed):
    report = {}
    for field in FIELDS:
        before = [r["questions"][field] for r in rows]
        after = [r["questions"][field] for r in changed]
        for q, p in zip(before, after, strict=True):
            check(all(q[k] == p[k] for k in ("question_id", "semantic_answer", "letters")) and
                  (q["prompt"] != p["prompt"]) == (q["answer"] != p["answer"]) ==
                  (q["target"] != p["target"]), "unexpected prompt or target change")
        report[field] = dict(old_letters=Counter(q["answer"] for q in before),
                             new_letters=Counter(q["answer"] for q in after),
                             prompts=len(set(q["prompt"] for q in after)),
                             changed=sum(q["target"] != p["target"] for q,p in zip(before, after, strict=True)))
    return report


def audit(rows):
    from .learn import stream

    result = {}
    for arm in ARMS:
        updated = transform(rows, arm)
        order = stream(updated, dict(**settings(arm), fields=list(FIELDS), k=64))
        check(order == [presentation(r,i,arm) for i,r in enumerate(updated)], "stream drift")
        result[arm] = dict(settings=settings(arm), rows_hash=rows_hash(updated), order_hash=rows_hash(order),
                           routes=Counter(v["route"] for v in order),
                           changed_route=sum(v["route"] != ROUTES[i%3] for i,v in enumerate(order)),
                           changed_support=sum(v["supports"] != r["support_view_ids"][:1]
                                               for v,r in zip(order,rows,strict=True)))
        if arm != "options":
            check(rows == updated, "changed source")
            continue
        segments = {}
        for end in range(WINDOW, N+1, WINDOW):
            for start in sorted({0,end-WINDOW}):
                for route in (None,0,1,2):
                    name = "all" if route is None else ROUTES[route]
                    subset = slice(start,end) if route is None else slice(start+route,end,3)
                    stats = comparison(rows[subset],updated[subset])
                    for field, values in stats.items():
                        counts = values["new_letters"].values()
                        check(len(counts) == len(NAMES[field]) and max(counts)-min(counts) <= 1,
                              "letter balance")
                    segments[f"{start//8}-{end//8}-{name}"] = stats
        result[arm]["segments"] = segments
    check(rows_hash(rows) == REPLAY and result["options"]["order_hash"] == result["replay"]["order_hash"],
          "expected identical source and semantic stream")
    return result


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("--visual", action="store_true")
    args = parser.parse_args()
    root, d = Path(os.environ["LT_ROOT"]), args.folder
    check(os.environ.get("CUDA_VISIBLE_DEVICES") == "" and d.parent == root/"scores" and
          d.resolve() == d and d.name.startswith("view-diversity-"), "CPU and fresh scores folder only")
    d.mkdir()
    rows = paired_train(root)
    refs = minimal_support(rows)
    print("support120", emit(d,"support120.jsonl",refs), flush=True)
    summary = audit(rows)
    print("arms", emit(d, "arms.jsonl", [summary]), flush=True)
    if args.visual:
        print("visual", emit(d, "visual.jsonl", [visual(root,rows,refs,d)]), flush=True)


if __name__ == "__main__":
    main()
