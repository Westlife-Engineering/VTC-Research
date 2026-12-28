"""Reassign only binding menus, preserving per-view inputs and labels in four E001 panels."""
import argparse
from collections import Counter, defaultdict, deque
from hashlib import sha256
from itertools import combinations, combinations_with_replacement, product
import json
import os
from pathlib import Path
import sys

from .score_io import CODES, QUADS, NONE, NAMES, FIELDS, STEMS_V1, load_manifest
from .text_audit import LOCKS

TYPES, LOCS = tuple(CODES), tuple(QUADS)
CELLS = tuple(product(TYPES, LOCS))
FULL = [tuple(product(ts, qs)) for ts in combinations(TYPES, 2) for qs in combinations(LOCS, 2)]
PAIRS = [g for g in combinations(CELLS, 2) if g[0][0] != g[1][0] and g[0][1] != g[1][1]]
OPTIONS = FULL + PAIRS


def load(root):
    result = {}
    seen = set()
    for name, (n, digest) in LOCKS.items():
        raw = (root / f"{name}.jsonl").read_bytes()
        assert sha256(raw).hexdigest() == digest
        rows = list(map(json.loads, raw.splitlines()))
        assert len(rows) == n and all(r["version"] == "lt-real-v1" for r in rows)
        assert Counter(r["visibility"] for r in rows) == dict(visible=n//2, normal=n//4, invisible=n//4)
        for r in rows:
            assert r["group_id"] not in seen
            seen.add(r["group_id"])
        result[name] = rows
    return result


def counts(rows):
    return Counter((r["code"], r["loc"]) for r in rows if r["visibility"] == "visible")


def solve(freq):
    """Maximize complete blocks, then distinct complete grids."""
    import numpy as np
    from scipy.optimize import Bounds, LinearConstraint, milp
    from scipy.sparse import csr_matrix

    m, n = len(OPTIONS), len(FULL)
    incidence = np.array([[int(cell in option) for option in OPTIONS] for cell in CELLS])
    matrix = np.zeros((len(CELLS)+n, m+n))
    matrix[:len(CELLS), :m] = incidence
    matrix[len(CELLS):, :n] = np.eye(n)
    matrix[len(CELLS):, m:] = -np.eye(n)
    supply = [freq[x] for x in CELLS]
    constraints = LinearConstraint(csr_matrix(matrix), supply+[0]*n, supply+[np.inf]*n)
    burden = [0]*n + [n+1]*(m-n) + [-1]*n
    result = milp(burden, constraints=constraints, bounds=Bounds(0, [np.inf]*m+[1]*n),
                  integrality=1, options={"time_limit": 120, "mip_rel_gap": 0.0})
    print(result.message, result.fun, result.mip_dual_bound, result.mip_gap, flush=True)
    assert result.success and result.mip_gap == 0
    indices = [j for j, value in enumerate(result.x[:m]) for _ in range(round(value))]
    assert Counter(cell for j in indices for cell in OPTIONS[j]) == freq
    return indices


# Zero-gap integer witnesses from solve(), sorted by option index.
WITNESS = {
    "warm": [9, 10, 12, 12, 12, 13, 14, 15, 16, 17, 18, 23, 24, 25, 26, 27, 28, 29, 36, 37, 38, 39, 40,
            41, 41, 41, 41, 60, 76, 77, 79, 90, 93, 95, 103, 104, 105, 106, 107, 111, 114, 115, 117, 117,
            117, 118, 118, 119, 126, 127, 127, 127, 128, 128, 129, 130, 131, 133, 135, 145, 146, 148,
            149, 153, 156, 157, 158, 158, 158, 158, 158, 158, 158, 158, 158, 158, 158, 159, 159, 159,
            159, 159, 160, 160, 160, 160, 160, 160, 160, 161, 161, 161, 161, 161, 337, 399, 500, 500],
    "tune": [0, 8, 12, 12, 13, 14, 15, 24, 26, 27, 28, 36, 37, 37, 38, 48, 72, 82, 94, 95, 104, 106, 107,
            114, 117, 118, 119, 126, 127, 127, 128, 129, 131, 136, 145, 148, 149, 156, 157, 158, 159,
            159, 159, 159, 160, 161, 164, 342, 470],
    "dev1": [16, 24, 26, 38, 40, 90, 92, 102, 112, 118, 119, 127, 129, 130, 131, 131, 132, 145, 146, 156,
            157, 158, 189, 189, 340, 411],
    "dev2": [13, 16, 17, 24, 25, 28, 38, 40, 41, 86, 90, 91, 92, 111, 114, 115, 117, 118, 123, 135, 159,
            160, 267, 378, 406, 485],
}


def slot_plan(full, residual):
    """Keep full-block null counts within one. Optimize all/visible/negative letter spreads."""
    f = [full//5 + int(j < full%5) for j in range(5)]
    choices = [(j, pair) for j in range(5) for pair in combinations([k for k in range(5) if k != j], 2)]
    best = None
    for plan in combinations_with_replacement(choices, residual):
        pos = [full-v for v in f]
        neg = [4*v for v in f]
        for null, (a, b) in plan:
            neg[null] += 2
            pos[a] += 1
            pos[b] += 1
        total = [a+b for a, b in zip(pos, neg)]
        score = tuple(max(x)-min(x) for x in (total, pos, neg)) + (-len(set(plan)),)
        if best is None or score < best[0]:
            best = score, plan, pos, neg
    return best


def key(*parts):
    return sha256(json.dumps([42, "lt-balanced-binding-v1", *parts], separators=(",", ":")).encode()).hexdigest()


def flow_roles(groups, rows):
    """Choose half the positives in each block to receive a normal mate.

    Maximize common category, then common category and camera. A unit at a
    category-camera node represents a normal mate, the remaining units have
    invisible mates. Rewards are marginal changes in overlap with supply.
    """
    graph = defaultdict(list)

    def edge(u, v, cap, cost=0):
        fwd = [v, cap, cost, len(graph[v])]
        rev = [u, 0, -cost, len(graph[u])]
        graph[u].append(fwd)
        graph[v].append(rev)
        return fwd

    assignments = {}
    targets = [(r["category"], r["camera"]) for r in rows if r["visibility"] == "visible"]
    unit = len(targets) + 1
    for j, block in enumerate(groups):
        edge("source", j, len(block)//2)
        for r in block:
            if r["visibility"] == "visible":
                assignments[r["view_id"]] = edge(j, (r["category"], r["camera"]), 1)
    for level in (2, 1):
        supply = Counter((r["visibility"], (r["category"], r["camera"])[:level]) for r in rows)
        for g, n in sorted(Counter(t[:level] for t in targets).items()):
            normal, invisible = supply["normal", g], supply["invisible", g]
            for k in range(n):
                benefit = int(k < normal) - int(n-k <= invisible)
                edge(g, g[:1] if level == 2 else "sink", 1, -benefit * (unit if level == 1 else 1))
    # Unit-capacity augmenting paths with negative-cost reverse edges.
    for _ in range(len(targets)//2):
        distance = {"source": 0}
        parent, queue = {}, deque(["source"])
        while queue:
            u = queue.popleft()
            for i, (v, cap, cost, _) in enumerate(graph[u]):
                if cap and distance.get(v, float("inf")) > distance[u]+cost:
                    distance[v], parent[v] = distance[u]+cost, (u, i)
                    queue.append(v)
        node = "sink"
        while node != "source":
            u, i = parent[node]
            e = graph[u][i]
            e[1] -= 1
            graph[node][e[3]][1] += 1
            node = u
    return {vid: "normal" if edge[1] == 0 else "invisible" for vid, edge in assignments.items()}


def pair_mates(rows, positives, roles):
    """Match within each negative role without sacrificing any exact location match."""
    pairs = {}
    for role in ("normal", "invisible"):
        left = [r for r in positives if roles[r["view_id"]] == role]
        right = sorted((r for r in rows if r["visibility"] == role), key=lambda r: key("mate", r["view_id"]))
        for fields in (("category", "camera"), ("category",), ("camera",), ()):
            def matches(a, b):
                return all(a[k] == b[k] for k in fields)
            for a in left[:]:
                b = next((x for x in right if matches(a, x)), None)
                if b is not None:
                    pairs[a["view_id"]] = b
                    left.remove(a)
                    right.remove(b)
        assert not left and not right
    return pairs


def menus(name, indices):
    """A full block has four correct cells. A residual block has two opposite cells."""
    n = sum(i < len(FULL) for i in indices)
    assert list(indices) == sorted(indices)
    letters = sorted(range(5), key=lambda j: key("letters", name, j))
    full = [(j % 5, None) for j in range(n)]
    plan = sorted(enumerate(full), key=lambda p: key("full", name, p[0]))
    slots = [s for _, s in plan] + sorted(slot_plan(n, len(indices)-n)[1], key=lambda x: key("pair", name, x))
    seen = set()
    for b, (idx, (null, chosen)) in enumerate(zip(indices, slots, strict=True)):
        positives = ["@".join(cell) for cell in OPTIONS[idx]]
        ts, qs = zip(*OPTIONS[idx])
        grid = sorted(t+"@"+q for t in set(ts) for q in set(qs))
        assert len(set(grid)) == 4
        for attempt in range(256):
            order = [None]*5
            order[letters[null]] = NONE
            if chosen is not None:
                candidates = sorted(positives, key=lambda v: key("true", name, b, attempt, v))
                for j, value in zip(chosen, candidates, strict=True):
                    order[letters[j]] = value
            others = sorted(set(grid)-set(order), key=lambda v: key("other", name, b, attempt, v))
            for j in range(5):
                if order[j] is None:
                    order[j] = others.pop()
            if tuple(order) not in seen:
                break
        else:
            raise ValueError("unable to create distinct menus")
        seen.add(tuple(order))
        yield order


def replace_binding(name, row, menu, size, mate):
    old = row["questions"]["binding"]
    truth = old["semantic_answer"]
    assert truth == (row["code"]+"@"+row["loc"] if row["visibility"] == "visible" else NONE)
    ids = dict(zip("ABCDE", menu, strict=True))
    display = {k: NAMES["binding"][v] for k, v in ids.items()}
    lines = old["prompt"].splitlines()
    assert lines[0] == STEMS_V1[row["role"]]["binding"] and lines[-1] == "Answer with one option letter only."
    prompt = "\n".join([lines[0], *(f"{k}. {v}" for k, v in display.items()), lines[-1]])
    q = dict(question_id=key("qid", name, row["view_id"], menu), prompt=prompt,
             letters=list(ids), target=menu.index(truth), answer="ABCDE"[menu.index(truth)],
             option_ids=ids, options=display, semantic_answer=truth, parent_question_id=old["question_id"])
    pair = sorted((row["view_id"], mate["view_id"]))
    return dict(row, version="lt-balanced-binding-v1", control="bind_"+name,
                block_id=key("block", name, menu), block_size=size, pair_id=key("pair", name, pair),
                mate_view_id=mate["view_id"], questions=dict(row["questions"], binding=q))


def overlap(rows, fields):
    a, b = (Counter(tuple(r[f] for f in fields) for r in rows if (r["visibility"] == "visible")==flag)
            for flag in (True, False))
    return sum((a & b).values())


def make(name, rows):
    indices = WITNESS[name]
    assert Counter(cell for j in indices for cell in OPTIONS[j]) == counts(rows)
    target = tuple(overlap(rows, fields) for fields in (("category",), ("category", "camera")))
    for attempt in range(64):
        pools = defaultdict(list)
        for row in sorted(rows, key=lambda r: key("pool", name, *([attempt] if attempt else []), r["view_id"])):
            if row["visibility"] == "visible":
                pools[row["code"], row["loc"]].append(row)
        blocks = [[pools[cell].pop() for cell in OPTIONS[j]] for j in indices]
        assert not any(pools.values())
        roles = flow_roles(blocks, rows)
        positives = [p for block in blocks for p in block]
        mates = pair_mates(rows, positives, roles)
        got = tuple(sum(all(p[k] == mates[p["view_id"]][k] for k in fields) for p in positives)
                    for fields in (("category",), ("category", "camera")))
        if got == target:
            print(name, "allocation attempt", attempt, "overlap", got, flush=True)
            break
    else:
        raise ValueError(f"joint overlap target unattainable for {name}")
    outputs = {}
    for block, menu in zip(blocks, menus(name, indices), strict=True):
        for pos in block:
            neg = mates[pos["view_id"]]
            for a, b in ((pos, neg), (neg, pos)):
                assert a["view_id"] not in outputs
                outputs[a["view_id"]] = replace_binding(name, a, menu, 2*len(block), b)
    return [outputs[r["view_id"]] for r in rows]


def planned_stats(rows):
    positive = [r for r in rows if r["visibility"] == "visible"]
    letter = lambda r: r["questions"]["binding"]["answer"]
    return dict(n=len(rows), positive=len(positive), types=Counter(r["code"] for r in positive),
                quadrants=Counter(r["loc"] for r in positive), letters=Counter(map(letter, rows)),
                positive_letters=Counter(map(letter, positive)),
                negative_letters=Counter(letter(r) for r in rows if r["visibility"] != "visible"),
                categories=len(set(r["category"] for r in positive)))


def verify(name, originals, rows):
    blocks, pairs = defaultdict(list), defaultdict(list)
    unique = set()
    for old, r in zip(originals, rows, strict=True):
        for k, v in old.items():
            if k not in ("version", "questions"):
                assert r[k] == v
        assert set(r["questions"]) == set(old["questions"]) == set(FIELDS)
        assert all(r["questions"][f] == old["questions"][f] for f in FIELDS[:-1])
        q, prior = r["questions"]["binding"], old["questions"]["binding"]
        assert q["parent_question_id"] == prior["question_id"] != q["question_id"]
        assert q["semantic_answer"] == prior["semantic_answer"]
        assert q["question_id"] not in unique
        unique.add(q["question_id"])
        assert r["control"] == "bind_"+name and r["version"] == "lt-balanced-binding-v1"
        blocks[r["block_id"]].append(r)
        pairs[r["pair_id"]].append(r)
    full = []
    menus_seen = set()
    for block in blocks.values():
        n = len(block)
        assert n in (4, 8) and all(r["block_size"] == n for r in block)
        assert Counter(r["visibility"] for r in block) == dict(visible=n//2, normal=n//4, invisible=n//4)
        prompts = {r["questions"]["binding"]["prompt"] for r in block}
        assert len(prompts) == 1 and prompts.isdisjoint(menus_seen)
        menus_seen.update(prompts)
        selected = [r for r in block if r["visibility"] == "visible"]
        cells = {(r["code"], r["loc"]) for r in selected}
        assert len(cells) == n//2
        assert sorted(Counter(t for t, _ in cells).values()) == [n//4]*2
        assert sorted(Counter(q for _, q in cells).values()) == [n//4]*2
        ids = set(block[0]["questions"]["binding"]["option_ids"].values())
        assert ids == {t+"@"+q for t, _ in cells for _, q in cells} | {NONE}
        if n == 8:
            full.extend(block)
    assert len(full) == 8*sum(i<len(FULL) for i in WITNESS[name])
    matches = Counter()
    for a, b in pairs.values():
        assert a["block_id"] == b["block_id"] and (a["visibility"]=="visible") != (b["visibility"]=="visible")
        assert (a["mate_view_id"], b["mate_view_id"]) == (b["view_id"], a["view_id"])
        matches["category"] += a["category"] == b["category"]
        matches["same_camera_and_product"] += (a["category"], a["camera"]) == (b["category"], b["camera"])
    for k, fields in (("category", ["category"]), ("same_camera_and_product", ["category", "camera"])):
        matches[k+"_max_without_blocks"] = overlap(rows, fields)
        assert matches[k] == matches[k+"_max_without_blocks"]
    stats = planned_stats(rows)
    assert len(stats["letters"]) == 5 and max(stats["letters"].values()) - min(stats["letters"].values()) <= 1
    return dict(all=stats, full=planned_stats(full), pairs=matches, full_blocks=len(full)//8,
                diagonal_blocks=len(blocks)-len(full)//8, ordered_menus=len(menus_seen),
                visible_text_ceiling=len(blocks))


def encode(rows):
    return b"".join((json.dumps(r, separators=(",", ":"))+"\n").encode() for r in rows)


def prior_check(panels):
    """Apply the published text baselines again, fitting the new training panels only."""
    from .text_audit import Model, parse

    def item(r):
        q = r["questions"]["binding"]
        return parse(q["prompt"], "binding")[1], q["options"][q["answer"]]

    train = [item(r) for p in ("warm", "tune") for r in panels[p]]
    forced = Model("binding", train, True)
    all_items = Model("binding", train)
    seen = {m for m, _ in train}
    output = {}
    for name in ("dev1", "dev2"):
        data = panels[name]
        output[name] = {}
        for scope in ("all", "full"):
            subset = [r for r in data if scope == "all" or r["block_size"] == 8]
            obs = [item(r) for r in subset]
            visible = [(m, t) for m, t in obs if t != NAMES["binding"][NONE]]
            tally = Counter()
            for m, t in obs:
                for method, v in all_items.predict(m).items():
                    tally[method] += v == t
            assert max(tally.values()) == len(visible)
            results = {}
            for key in forced.predict(visible[0][0]):
                answers = [(forced.predict(m)[key], truth) for m, truth in visible]
                joint = sum(x == y for x, y in answers)
                t, q = [sum(x.split(" in the ")[j] == y.split(" in the ")[j] for x, y in answers)
                        for j in (0, 1)]
                assert t*2 == q*2 == len(visible)
                assert joint <= len({m for m, _ in visible})
                if scope == "full":
                    assert joint*4 == len(visible)
                results[key] = [joint, t, q]
            output[name][scope] = dict(ordered_train_match=sum(m in seen for m, _ in obs),
                                       all_hits=tally, forced_joint_type_loc=results)
    return output


def generate(root, out, archive):
    originals = load(root)
    panels = {n: make(n, rows) for n, rows in originals.items()}
    qids = [r["questions"]["binding"]["question_id"] for panel in panels.values() for r in panel]
    assert len(set(qids)) == len(qids)
    assert set(qids).isdisjoint(q["question_id"] for rows in originals.values()
                                 for r in rows for q in r["questions"].values())
    result = {}
    for name, rows in panels.items():
        stats = verify(name, originals[name], rows)
        print(name, stats, flush=True)
        raw = encode(rows)
        result[name] = dict(stats=stats, parent=LOCKS[name][1], sha256=sha256(raw).hexdigest(), size=len(raw))
    priors = prior_check(panels)
    out.mkdir(parents=True, exist_ok=True)
    for name, rows in panels.items():
        path = out / ("bind_"+name+".jsonl")
        raw = encode(rows)
        if path.exists():
            assert path.read_bytes() == raw, f"refusing to replace {path}"
    for name, rows in panels.items():
        path = out / ("bind_"+name+".jsonl")
        if not path.exists():
            with path.open("xb") as stream:
                stream.write(encode(rows))
        for shot in (1, 2):
            files = []
            checked, questions, _ = load_manifest(path, ["binding"], files, shot)
            assert files[0]["sha256"] == result[name]["sha256"]
            assert len(checked) == len(questions) == len(rows)
            assert [r["view_id"] for r in rows] == [r["view_id"] for r in checked]
            assert [r["questions"]["binding"]["question_id"] for r in rows] == list(questions)
        print(path.name, result[name]["sha256"], "validated shots 1 and 2")
    provenance = {p.name: sha256(p.read_bytes()).hexdigest() for p in (
        Path(__file__), Path(__file__).with_name("score_io.py"), Path(__file__).with_name("text_audit.py"))}
    archive.mkdir(parents=True, exist_ok=False)
    (archive / "summary.json").write_text(json.dumps(dict(python=sys.version, sources=provenance, seed=42,
                                                      panels=result, priors=priors), indent=2, sort_keys=True)+"\n")


if __name__ == "__main__":
    if not __debug__ or os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise RuntimeError("source env.sh and run without -O")
    parser = argparse.ArgumentParser(description=__doc__)
    root = Path(os.environ["LT_ROOT"]) / "manifests"
    parser.add_argument("--out", type=Path, default=root)
    parser.add_argument("--archive", type=Path)
    parser.add_argument("--verify-optimum", action="store_true")
    args = parser.parse_args()
    if args.verify_optimum:
        for name, rows in load(root).items():
            solution = solve(counts(rows))

            def objective(values):
                return sum(j >= len(FULL) for j in values), -len({j for j in values if j < len(FULL)})
            assert objective(solution) == objective(WITNESS[name])
            print(name, "optimal objective", objective(solution))
    elif not args.archive:
        parser.error("--archive required for manifest generation")
    else:
        generate(root, args.out, args.archive)
