"""PB. Roster, image and question contrasts over the same complete three-bit cubes."""
from itertools import combinations
from batchlogic.design import parse, RECORDS, edges
from batchlogic.names import MAPS, MODES, inventory
from batchlogic.swap import ARMS
from common import save
from scorecard import read, parents, table
from temporalqa.freeze import restore


def unpack(q):
    assert set(q) == set(MAPS)
    assert all(set(a) == set(MODES) and all(len(b) == 3 for b in a.values()) for a in q.values())
    return {s: {m: [parse(z, True) for z in a] for m, a in v.items()} for s, v in q.items()}


def calc(d, scope, arms, measures, deltas, rotation):
    for a in arms:
        for mode in d[scope[0], RECORDS[0], a][MAPS[0]]:
            meta = dict(scope=scope, arm=a, mode=mode)
            def get(c, r, s, j, m=mode):
                return d[c, r, a][s][m][j]
            for j in range(3):
                count = [(get(c, r, s, j), r[j]) for c in scope for r in RECORDS for s in MAPS]
                target, other = [], []
                for c in scope:
                    for s in MAPS:
                        for x, y, p in edges():
                            bx, by = get(c, x, s, j), get(c, y, s, j)
                            if j == p:
                                target.append((bx, by))
                            else:
                                other.append(bx != by)
                measures.append(dict(**meta, pos=j+1, n=len(count), valid=sum(v is not None for v, _ in count),
                    one=sum(v == y == "1" for v, y in count), two=sum(v == y == "2" for v, y in count),
                    correct=sum(v == y for v, y in count), both=sum(x == "1" and y == "2" for x, y in target),
                    pairs=len(target), drift=sum(other), stable=len(other)))
                if mode == "bare":
                    continue
                if scope == "T":
                    continue
                for ref in (["bare", "number"] if mode == "name" else ["bare"]):
                    pairs = [(get(c, r, s, j, ref), get(c, r, s, j), r[j])
                             for c in scope for r in RECORDS for s in MAPS]
                    deltas.append(dict(**meta, pos=j+1, ref=ref, n=len(pairs),
                        gain=sum(x != y == z for x, y, z in pairs), loss=sum(x == z != y for x, y, z in pairs),
                        change=sum(x != y for x, y, z in pairs)))
            if mode == "bare":
                continue
            for name in "XYZ":
                flip, same, fixed = [], [], []
                for c in scope:
                    for r in RECORDS:
                        for s, t in combinations(MAPS, 2):
                            i, j = s.index(name), t.index(name)
                            u, v = get(c, r, s, i), get(c, r, t, j)
                            if r[i] != r[j]:
                                flip.append((u == r[i], v == r[j]))
                            else:
                                same.append(u != v)
                        j = "XYZ".index(name)
                        fixed.append(len({get(c, r, s, j) for s in MAPS}) > 1)
                rotation.append(dict(**meta, name=name, both=sum(x and y for x, y in flip),
                    pairs=len(flip), drift=sum(same), stable=len(same), fixed_pos=j+1,
                    varied=sum(fixed), batches=len(fixed)))


def main():
    ids = parents()
    config, word, *runs = ids
    cfg = read(config)
    freeze, swap = cfg["inputs"]
    assert cfg["prompts"] == inventory() and read(word)["inputs"][0] == config
    raw = read(word, "outputs.json")
    data = {("T", r, "text"): unpack(raw[r]) for r in RECORDS}
    labels = restore(freeze, "targets")
    bare = {z["key"]: z["outputs"] for z in restore(swap, "outputs")}
    assert len(bare) == len(labels) == 24
    colors = ""
    layouts = set()
    for uid in runs:
        summary = read(uid)
        assert summary["inputs"][0] == config
        phase = summary["phase"]
        layouts.add(summary["layout"])
        colors += phase
        for x, y in zip(restore(uid, "outputs"), [t for t in labels if t["color"] in phase], strict=True):
            assert x["key"] == y["key"] and set(x["answers"]) == set(ARMS)
            for a in ARMS:
                key = y["color"], y["record"], a
                assert key not in data
                data[key] = unpack(x["answers"][a])
                for s in MAPS:
                    data[key][s]["bare"] = [parse(z, True) for z in bare[y["key"]][a]["123"]]
    assert len(layouts) == 1 and colors in ("Y", "YWR")
    measures, deltas, rotation = [], [], []
    # Perfect records use the same roster. Omit the visual-only no-roster baseline for them.
    calc(data, "T", ("text",), measures, deltas, rotation)
    for scope in ["Y"] + (["WR", "YWR"] if len(colors) > 1 else []):
        calc(data, scope, ARMS, measures, deltas, rotation)
    table("readout.csv", measures)
    table("delta.csv", deltas)
    table("rotation.csv", rotation)
    save("summary.json", dict(inputs=ids, layout=next(iter(layouts)), phase=colors, n=len(colors)*8))


if __name__ == "__main__":
    main()
