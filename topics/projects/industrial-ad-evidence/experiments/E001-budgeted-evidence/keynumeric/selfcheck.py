"""Snapshot-based synthetic test launcher, without image access."""
from pathlib import Path
import unittest
from common import save

if __name__=="__main__":
    suite=unittest.defaultTestLoader.discover(str(Path(__file__).resolve().parents[1]/"tests"),pattern="test_keynumeric*.py")
    result=unittest.TextTestRunner(verbosity=2).run(suite)
    assert result.wasSuccessful() and result.testsRun==4
    save("summary.json",dict(tests=result.testsRun))
