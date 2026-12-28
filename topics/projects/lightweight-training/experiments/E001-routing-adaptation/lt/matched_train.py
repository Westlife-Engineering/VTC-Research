"""J2 train-only pairs. Rebuild from one pinned source, never read an evaluation split."""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path

from .score_io import NAMES, STEMS_V1, check, validate_question

SOURCE = "237ee73f324d345222e72e541992e0499e4cc98e6ad5c7c4d21d40b04875c281"
NAME = "j2_matched_384.jsonl"
VERSION = "lt-j2-v1"
FIELDS = ("vis", "type", "loc")
KINDS = ("VV", "NI", "VN", "VI")


def key(*values):
    return sha256(json.dumps([VERSION, 42, *values], separators=(",", ":")).encode()).hexdigest()


def shuffled(items, *salt):
    return sorted(items, key=lambda v: key(*salt, v))


def menus(field):
    """Latin cycles shared across strata. No labels or image IDs enter the menu."""
    ids = sorted(NAMES[field])
    n = len(ids)
    orders = []
    for i in range(0, 48, n):
        base = shuffled(ids, field, "cycle", i)
        orders.extend(base[j:] + base[:j] for j in range(min(n, 48-i)))
    return [orders[j] for j in shuffled(range(48), field, "assign")]


def kind_of(a, b):
    states = sorted(r["visibility"][0].upper() for r in (a, b))
    return next((k for k in KINDS if sorted(k) == states), None)


def select(rows):
    """Prefer camera coverage, then global balance. Use no menu or prediction."""
    by_key = defaultdict(list)
    for r in rows:
        by_key[r["category"], r["camera"], r["support_view_ids"][0]].append(r)
    candidates = defaultdict(list)
    for (category, _, _), pool in by_key.items():
        for a, b in combinations(pool, 2):
            kind = kind_of(a, b)
            if not kind or (kind == "VV" and (a["code"] == b["code"] or a["loc"] == b["loc"])):
                continue
            if kind == "VV":
                a, b = sorted((a, b), key=lambda r: r["image_sha256"])
            elif a["visibility"][0].upper() != kind[0]:
                a, b = b, a
            candidates[category, kind].append((a, b))

    picked = defaultdict(list)
    counts = Counter()
    categories = {r["category"] for r in rows}
    for category in sorted(categories, key=lambda p: (len(candidates[p, "NI"]), p)):
        local, used = Counter(), set()
        # Spend scarce invisible views first. No fallback to draws with replacement.
        for kind in ("NI", "VI", "VV", "VN"):
            for _ in range(2):
                valid = [(a,b) for a,b in candidates[category, kind]
                         if a["group_id"] not in used and b["group_id"] not in used]
                check(valid, f"insufficient distinct {category} {kind}")
                def rank(pair):
                    a, b = pair
                    c = a["camera"]
                    return (local[c], counts[c], key("edge", a["image_sha256"], b["image_sha256"]))
                a, b = min(valid, key=rank)
                used.update((a["group_id"], b["group_id"]))
                local[a["camera"]] += 1
                counts[a["camera"]] += 1
                picked[category, kind].append((a,b))
    return picked, {k: sum(len(v) for (_, t), v in candidates.items() if k == t) for k in KINDS}


def remenu(q, field, order, pair_id):
    letters = q["letters"]
    ids = dict(zip(letters, order, strict=True))
    names = {l:NAMES[field][v] for l,v in ids.items()}
    start, *_, end = q["prompt"].splitlines()
    check(start == STEMS_V1["train"][field] and end == "Answer with one option letter only.", "stem")
    prompt = "\n".join([start, *(f"{l}. {v}" for l,v in names.items()), end])
    t = order.index(q["semantic_answer"])
    parent = q["question_id"]
    return dict(q, prompt=prompt, options=names, option_ids=ids, target=t, answer=letters[t],
                parent_question_id=parent, question_id=key(pair_id, field, parent, prompt))


def grouped_pairs(rows):
    """Read a complete, contiguous 48-step J2 stream. Return a flat list of 192 pairs."""
    check(len(rows) == 384, "expected all 384 J2 rows")
    for attr in ("group_id", "view_id", "image_sha256", "rgb_sha256"):
        check(len({r[attr] for r in rows}) == len(rows), f"duplicate {attr}")
    check({r["group_id"] for r in rows}.isdisjoint(g for r in rows for g in r["support_group_ids"]),
          "query reused as support")
    orders = {f:menus(f) for f in FIELDS}
    pairs = list(zip(rows[::2], rows[1::2], strict=True))
    seen, parents, qids, coverage = set(), set(), set(), Counter()
    for j, (a,b) in enumerate(pairs):
        if j % 4 == 0:
            batch = pairs[j:j+4]
            check({x["pair_kind"] for x,_ in batch} == set(KINDS) and
                  len({x["category"] for x,_ in batch}) == 4, "unbalanced batch")
            visible = [r for pair in batch for r in pair if r["visibility"]=="visible"]
            check(len(visible)==4 and all(len({r[f] for r in visible})>=2 for f in ("code","loc")),
                  "inadequate visible diversity")
        kind = kind_of(a,b)
        pid = key("pair", kind, a["view_id"], b["view_id"])
        check(kind in KINDS and pid not in seen and a["category"] == b["category"] and
              a["camera"] == b["camera"], "pair context")
        for attr in ("support_view_ids", "support_group_ids", "support_sha256s", "supports"):
            check(a[attr] and a[attr] == b[attr], "support mismatch")
        seen.add(pid)
        coverage[a["category"],kind] += 1
        if kind == "VV":
            check(a["code"] != b["code"] and a["loc"] != b["loc"], "VV requires both changes")
        for side, r in enumerate((a,b)):
            check(r["pair_id"] == pid and r["pair_side"] == side and r["pair_kind"] == kind
                  and r["pair_batch"] == j//4, "pair metadata")
            check(r["role"] == r["support_role"] == "train" and r["version"] == VERSION
                  and r["group_id"] == r["object_id"] and tuple(r["questions"]) == FIELDS, "row schema")
            for f in FIELDS:
                q = r["questions"][f]
                validate_question(r, f, q)
                if f != "vis":
                    check(q["semantic_answer"] == r["code" if f=="type" else "loc"], "truth drift")
                parent = sha256(f"42/v1/{r['view_id']}/{f}".encode()).hexdigest()
                check(q["parent_question_id"] == parent and parent not in parents and
                      q["question_id"] == key(pid, f, parent, q["prompt"]) and q["question_id"] not in qids,
                      "question identity")
                order = orders[f][j//4]
                expected = [STEMS_V1["train"][f], *(f"{l}. {NAMES[f][v]}" for l,v in
                            zip(q["letters"], order, strict=True)), "Answer with one option letter only."]
                check(q["prompt"] == "\n".join(expected), "unmatched prompt")
                parents.add(parent)
                qids.add(q["question_id"])
    check(len(coverage)==96 and set(coverage.values())=={2}, "product coverage")
    return pairs


def build(path):
    path = Path(path)
    check(path.name == "tune_plus_1536.jsonl", "unexpected source")
    raw = path.read_bytes()
    check(sha256(raw).hexdigest() == SOURCE, "wrong tune_plus_1536 digest")
    source = list(map(json.loads,raw.splitlines()))
    check(len(source) == len({r["group_id"] for r in source}) == 1536, "source size")
    for row in source:
        check(row["role"] == row["support_role"] == "train" and row["version"] == "lt-real-v1",
              "train-only source")
        for f in FIELDS:
            validate_question(row, f, row["questions"][f])
    picked, counts = select(source)
    categories = {c for c,_ in picked}
    check(len(categories)==24, "expected 24 products")
    orders = {f:menus(f) for f in FIELDS}
    flips = {k:set(shuffled(range(48), k, "sides")[:24]) for k in KINDS}
    rows = []
    for batch in range(48):
        round_id, j = divmod(batch,24)
        products = shuffled(categories, "products", round_id)
        shifts = shuffled(range(24), "shifts", round_id)
        for k in shuffled(KINDS, "layer", batch):
            product = products[(j + shifts[KINDS.index(k)]) % 24]
            pair = picked[product,k][round_id]
            a,b = pair[::-1] if batch in flips[k] else pair
            pid = key("pair", k, a["view_id"], b["view_id"])
            for side,r in enumerate((a,b)):
                questions = {f:remenu(r["questions"][f], f, orders[f][batch], pid) for f in FIELDS}
                rows.append(dict(r, version=VERSION, questions=questions, pair_id=pid,
                                 pair_kind=k, pair_side=side, pair_batch=batch))
    grouped_pairs(rows)
    return rows, counts


def serialize(rows):
    return b"".join((json.dumps(r, separators=(",",":"), ensure_ascii=False)+"\n").encode() for r in rows)


def summary(rows, counts):
    pairs = grouped_pairs(rows)
    stats = {}
    for layer in (*KINDS, "all"):
        p = [(a,b) for a,b in pairs if layer in ("all",a["pair_kind"])]
        items = [r for ab in p for r in ab]
        slots = {}
        for f in FIELDS:
            for option in NAMES[f]:
                hits = Counter(l for a,_ in p for l,v in a["questions"][f]["option_ids"].items()
                               if v == option)
                slots[f, option] = [hits[l] for l in p[0][0]["questions"][f]["letters"]]
        limit = 4 if layer == "all" else 1
        check(all(max(v)-min(v)<=limit for v in slots.values()), "menu imbalance")
        stats[layer] = dict(pairs=len(p), slots={f+"/"+o:v for (f,o),v in slots.items()},
                            cameras=Counter(a["camera"] for a,_ in p),
                            products=Counter(a["category"] for a,_ in p),
                            visibility=Counter(r["visibility"] for r in items),
                            answers={f:Counter(r["questions"][f]["answer"] for r in items) for f in FIELDS},
                            types=Counter(r["code"] for r in items), loc=Counter(r["loc"] for r in items),
                            tiny=sum(0 < r["mask_pixels"]*400 < 1024**2 for r in items))
    visible = [[r for r in rows[i:i+8] if r["visibility"] == "visible"] for i in range(0,384,8)]
    diversity = {f:Counter(len({r[f] for r in batch}) for batch in visible) for f in ("code","loc")}
    return dict(name=NAME, source=SOURCE, diversity=diversity, manifest=sha256(serialize(rows)).hexdigest(), candidates=counts,
                product_cameras=len({(r["category"], r["camera"]) for r in rows}), stats=stats)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--out", type=Path, help="create a new manifest at this path")
    action.add_argument("--verify", type=Path, help="compare an existing manifest byte for byte")
    args = parser.parse_args()
    rows, counts = build(args.source)
    result = summary(rows, counts)
    if args.out:
        with args.out.open("xb") as file:
            file.write(serialize(rows))
    else:
        check(args.verify.read_bytes() == serialize(rows), "J2 replay mismatch")
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
