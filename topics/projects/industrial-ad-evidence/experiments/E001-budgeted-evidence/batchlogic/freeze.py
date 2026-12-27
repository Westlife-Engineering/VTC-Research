"""OY00. The same photographic pair is always used at a given position and color."""
import unittest
from batchlogic.design import prompts, text, RECORDS
from common import OUT, save, sha
from locofields.freeze import dump
from scorecard import parents, read
from slotqa.design import panel
from temporalqa.freeze import image, restore, COLORS


def build(atlas, verify):
    assert read(verify)["inputs"][0] == atlas
    src = {r["ticket"]: r for r in panel(atlas)}
    codes = restore(verify, "labels")
    assert len(codes) == 60 and set(src) == {r["ticket"] for r in codes}
    queries, targets = [], []
    for color in COLORS:
        sets = {n: sorted(r["ticket"] for r in codes if r["color"] == color and r["slots"] == s)[:3]
                for n, s in zip("12", ("FE", "FT"))}
        for record in RECORDS:
            ids = [sets[n][i] for i, n in enumerate(record)]
            key = sha(("OY00/" + ",".join(ids)).encode())
            queries.append(dict(key=key, color=color, frames=[src[t] for t in ids]))
            targets.append(dict(key=key, color=color, record=record))
    assert len({g["key"] for g in queries}) == 24
    assert len({r["sha256"] for g in queries for r in g["frames"]}) == 18
    return tuple(sorted(v, key=lambda u: u["key"]) for v in (queries, targets))


def main():
    ids = parents()
    tests = unittest.defaultTestLoader.discover(str(OUT/"source/tests"), pattern="test_batchlogic.py")
    result = unittest.TextTestRunner().run(tests)
    assert result.testsRun >= 3 and result.wasSuccessful()
    q, y = build(*ids[:2])
    for v in {r["ticket"]: r for group in q for r in group["frames"]}.values():
        assert image(v).size == (392, 392)
    save("summary.json", dict(inputs=ids, n=len(q), tests=result.testsRun, queries=dump("queries", q),
        targets=dump("targets", y), prompts=prompts(), records={x: text(x) for x in RECORDS}))


if __name__ == "__main__":
    main()
