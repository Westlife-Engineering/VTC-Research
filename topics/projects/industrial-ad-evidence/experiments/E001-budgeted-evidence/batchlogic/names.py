"""PB00. Rotate the mapping from name to position without moving a photo."""
from batchlogic.design import prompts, text, RECORDS
from batchlogic.freeze import build
from common import OUT, save
from scorecard import read, parents
from temporalqa.freeze import restore

MAPS = ("XYZ", "YZX", "ZXY")
MODES = ("number", "name")


def question(names, mode, pos, layout="post"):
    assert sorted(names) == list("XYZ") and mode in MODES and pos in range(3)
    assert layout in ("post", "inline")
    q = prompts()[str(pos+1)]
    if mode == "name":
        q = q.replace(f"For bottle number {pos+1}", f"For the bottle named {names[pos]}")
    if layout == "post":
        q = f"In order, the bottles are named {', '.join(names)}. " + q
    return q


def inventory():
    return {names: {mode: [question(names, mode, j) for j in range(3)]
                    for mode in MODES} for names in MAPS}


def main():
    import unittest
    ids = parents()
    freeze, swap = ids[:2]
    tests = unittest.defaultTestLoader.discover(str(OUT/"source/tests"), pattern="test_batchname.py")
    result = unittest.TextTestRunner().run(tests)
    assert result.testsRun >= 3 and result.wasSuccessful()
    if len(ids) > 2:
        old = read(read(ids[2])["inputs"][0])
        assert old["queries"] == read(freeze)["queries"] and old["targets"] == read(freeze)["targets"]
        assert old["prompts"] == inventory() and result.testsRun == 5
    assert read(swap)["inputs"][0] == freeze
    q, y = build(*read(freeze)["inputs"])
    assert q == restore(freeze, "queries") and y == restore(freeze, "targets")
    previous = restore(swap, "outputs")
    assert [v["key"] for v in previous] == [v["key"] for v in q]
    save("summary.json", dict(inputs=ids, n=len(q), prompts=inventory(), tests=result.testsRun,
        queries=read(freeze)["queries"], targets=read(freeze)["targets"],
        text={r: text(r) for r in RECORDS}))


if __name__ == "__main__":
    main()
