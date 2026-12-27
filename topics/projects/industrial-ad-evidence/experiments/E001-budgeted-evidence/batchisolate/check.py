"""PP00. Check matrix invariants and OY parentage."""
import unittest
from batchlogic.freeze import build, prompts
from batchisolate.mask import MODES
from common import OUT, save
from scorecard import parents, read
from temporalqa.freeze import restore

if __name__ == "__main__":
    tests = unittest.defaultTestLoader.discover(str(OUT/"source/tests"), pattern="test_batchisolate.py")
    result = unittest.TextTestRunner().run(tests)
    assert result.testsRun == 2 and result.wasSuccessful()
    ids = parents()
    freeze, swap = ids[:2]
    assert read(swap)["inputs"][0] == freeze and read(freeze)["prompts"] == prompts()
    q, y = build(*read(freeze)["inputs"])
    assert q == restore(freeze, "queries") and y == restore(freeze, "targets")
    assert [r["key"] for r in q] == [r["key"] for r in restore(swap, "outputs")]
    save("summary.json", dict(inputs=ids, tests=result.testsRun, modes=MODES, prompts=prompts(), n=len(q)))
