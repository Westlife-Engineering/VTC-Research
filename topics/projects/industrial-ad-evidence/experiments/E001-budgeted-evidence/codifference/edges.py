"""PR01. Within-context interventions from agreement to disagreement."""
from specqa.design import BITS, SIDES


def contrasts(cases, meta, plates):
    i = meta["i"]
    assert set(cases) == set(range(4))
    for side in (0, 1):
        for j in range(4):
            if BITS[j][side] != BITS[i][side]:
                continue
            k = j ^ (2 >> side)
            (before, q, p), mask = cases[j]
            (after, r, s), mask2 = cases[k]
            assert before["gold_codes"][:2] == after["gold_codes"][:2]
            common = dict(**meta, j=j, k=k, side=SIDES[side], other_diff=before["changed"],
                          eight=int(before["all4"] and after["all4"]),
                          copy8=int(before["copy4"] and after["copy4"]),
                          external8=int(before["external"] and after["external"]),
                          ref_changes=sum(a != b for a, b in zip(mask, mask2, strict=True)),
                          ref_target=int(mask[plates[side]] != mask2[plates[side]]),
                          ref_other=int(mask[plates[1-side]] != mask2[plates[1-side]]))
            active = side+6
            assert before["gold_codes"][active-4] != after["gold_codes"][active-4]
            common["copy_active"] = int(p[active] == before["gold_codes"][active-4] and
                                        s[active] == after["gold_codes"][active-4])
            common["ref_copy_change"] = int(p[4:6] != s[4:6])
            for rev in range(2):
                idx = 2*side+rev
                u, v, a, b = q[idx], r[idx], q[idx ^ 2], r[idx ^ 2]
                assert u["gold"] != v["gold"] and a["gold"] == b["gold"]
                right = u["correct"] and v["correct"]
                wrong = u["legal"] and v["legal"] and not u["correct"] and not v["correct"]
                valid = a["legal"] and b["legal"]
                yield dict(**common, reverse=rev, right=int(right), wrong=int(wrong),
                       false_flip=int(valid and a["output"] != b["output"]),
                       isolated=int(right and valid and a["output"] == b["output"]),
                       four=int(right and a["correct"] and b["correct"]),
                       up=int(u["margin"]+v["margin"] > 0), shift=u["margin"]+v["margin"],
                       spill=abs(a["score"]-b["score"]))


def locations(cases, meta):
    i = meta["i"]
    for rev in (0, 1):
        def diff(j):
            q = cases[j][0][1]
            return (1-2*rev)*(q[rev]["score"]-q[rev+2]["score"])
        left, right = diff(i ^ 2), diff(i ^ 1)
        yield dict(**meta, reverse=rev, left=left, right=right, dd=int(right > left),
                   located=int(left < 0 < right))


def visual_edges(data, plates):
    """Post-hoc only. The distance trace is for same-angle selections."""
    index = {(x["context"], x["j"]):x for x in data}
    assert len(index) == 12
    for (c, j), x in index.items():
        for side in range(2):
            if BITS[x["i"]][side] != BITS[j][side]:
                continue
            k = j ^ (2 >> side)
            y = index[c, k]
            for arm in ("C", "A", "X", "P"):
                def read(z, u):
                    tile = plates[u]
                    angle = z["picks"][arm][0][tile]
                    return z["score"][tile][angle]
                old, new = read(x, side), read(y, side)
                drift = abs(read(y, 1-side)-read(x, 1-side))
                yield dict(product=x["product"], context=c, arm=arm, j=j, k=k,
                           side=SIDES[side], old=old, new=new, drift=drift,
                           grows=int(new > old), specific=int(new-old > drift))
