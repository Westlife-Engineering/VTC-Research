"""PB02. Exchange photographs and the corresponding roster letters together."""
from collections import defaultdict
import torch
from batchlogic.names import question, MAPS, MODES
from batchlogic.design import parse
from batchlogic.swap import ARMS, ORDERS
from common import expired, save
from engine import tensor_hash
from fruitqa.read import setup
from locofields.freeze import dump
from scorecard import parents, read, table
from slotqa.read import spatial
from temporalqa.freeze import image, restore, COLORS
from temporalqa.reader import prepare, language, assemble, run_batch, WORDS, CAP


def placed(s, order):
    return "".join(s[int(i)-1] for i in order)


def infer(e, rd, group, anchor, first):
    p = prepare(e, [image(r) for r in group["frames"]], "images", False)
    out = {a: {} for a in ARMS}
    names = MAPS[COLORS.index(group["color"])]
    for a in ARMS:
        expired()
        parts = [spatial(v, a) for v in p["visual"].reshape(3, 196, -1)]
        assert all(torch.equal(ix, parts[0][1]) for v, ix in parts)
        ix = torch.cat([pair[1]+196*i for i, pair in enumerate(parts)])
        assert tensor_hash(torch.cat([v for v, _ in parts])) == anchor["visual"][a]["content"]
        for order in ORDERS if first else ORDERS[1:]:
            s = placed(names, order)
            v = torch.cat([parts[int(i)-1][0] for i in order])
            by_pos = {}
            for j, letter in enumerate(s):
                i = names.index(letter)
                if j == i and order != "123":
                    continue
                ts = [language(e, p, question(s, m, j), False) for m in MODES]
                assert all(t["ids"].shape[1] == 588+68 for t in ts)
                assert question(s, "name", j, "inline") == question(names, "name", i, "inline")
                pair = [assemble(e, t, p, v, ix, False) for t in ts]
                answers = run_batch(rd, pair)
                by_pos[str(i)] = dict(zip(MODES, answers, strict=True))
                if order == "123":
                    assert all(anchor["named"][a][s][m][i] == by_pos[str(i)][m] for m in MODES)
            out[a][order] = by_pos
    return out


def evaluate(rows, labels, named, bare):
    stats, tabled = defaultdict(list), {}
    for row, y in zip(rows, labels, strict=True):
        key = row["key"]
        assert key == y["key"]
        c, r = y["color"], y["record"]
        names = MAPS[COLORS.index(c)]
        for a in ARMS:
            for order in ORDERS[1:]:
                for idx, answers in row["out"][a][order].items():
                    i = int(idx)
                    j = order.index(str(i+1))
                    role = "enter" if j == 1 else "leave"
                    assert i != j and 1 in (i, j)
                    for m in ("bare", *MODES):
                        if m == "bare":
                            orig, after = bare[key][a]["123"][i], bare[key][a][order][j]
                        else:
                            orig, after = named[key][a][names][m][i], answers[m]
                        pair = parse(orig, True), parse(after, True)
                        stats[a, m, role, r[i]].append(pair)
                        tabled[c, r, a, m, order, i] = pair
    table("moved.csv", [dict(arm=a, mode=m, move=k, stickers=n, events=len(vs),
        before=sum(u == n for u, v in vs), after=sum(v == n for u, v in vs),
        gain=sum(u != n == v for u, v in vs), loss=sum(u == n != v for u, v in vs),
        valid=sum(None not in pair for pair in vs))
        for (a, m, k, n), vs in sorted(stats.items())])
    flips = defaultdict(list)
    for (c, r, a, m, order, i), (u, v) in tabled.items():
        if r[i] == "1":
            other = r[:i] + "2" + r[i+1:]
            x, y = tabled[c, other, a, m, order, i]
            flips[a, m, "leave" if i == 1 else "enter"].append((u == "1" and x == "2", v == "1" and y == "2"))
    table("boundary.csv", [dict(arm=a, mode=m, move=k, pairs=len(vs),
         before=sum(u for u, v in vs), after=sum(v for u, v in vs),
         gain=sum(v and not u for u, v in vs), loss=sum(u and not v for u, v in vs))
         for (a, m, k), vs in sorted(flips.items())])


@torch.inference_mode()
def main():
    ids = parents()
    cfg, weights, one, two, score, verified = ids
    assert read(verified)["tests"] == 5 and read(verified)["prompts"] == read(cfg)["prompts"]
    freeze, swap = read(cfg)["inputs"]
    assert read(score)["inputs"][-2:] == [one, two]
    visual = {z["key"]: z["arms"] for uid in (one, two) for z in restore(read(uid)["inputs"][2], "outputs")}
    named = {z["key"]: z["answers"] for uid in (one, two) for z in restore(uid, "outputs")}
    bare = {z["key"]: z["outputs"] for z in restore(swap, "outputs")}
    assert len(visual) == len(named) == len(bare) == 24
    e, rd = setup("7B", ids, WORDS)
    rows, seen = [], set()
    for group in restore(freeze, "queries"):
        key = group["key"]
        ref = dict(named=named[key], visual=visual[key])
        z = infer(e, rd, group, ref, group["color"] not in seen)
        seen.add(group["color"])
        rows.append(dict(key=key, out=z))
        print(len(rows), rd.calls, flush=True)
    evaluate(rows, restore(freeze, "targets"), named, bare)
    save("summary.json", dict(inputs=ids, calls=rd.calls, cap=CAP, n=len(rows), replay=12*len(seen),
        outputs=dump("outputs", rows), peak=[torch.cuda.max_memory_allocated(i) for i in range(2)]))


if __name__ == "__main__":
    main()
