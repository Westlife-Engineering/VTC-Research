"""Run the isolated CPU invariants within the experiment wrapper."""
import unittest
from pathlib import Path
from common import save

if __name__=="__main__":
    here=Path(__file__).resolve().parents[1]
    suite=unittest.defaultTestLoader.discover(str(here/"tests"),pattern="test_prefixreuse*.py")
    result=unittest.TextTestRunner(verbosity=2).run(suite)
    assert result.wasSuccessful() and result.testsRun>=7
    save("summary.json",dict(tests=result.testsRun))
