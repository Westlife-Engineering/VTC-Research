import unittest
from common import save
from pathlib import Path

suite=unittest.defaultTestLoader.discover(str(Path(__file__).resolve().parents[1]/"tests"),pattern="test_crossdensity.py")
result=unittest.TextTestRunner(verbosity=2).run(suite)
assert result.wasSuccessful() and result.testsRun==7
save("summary.json",dict(tests=result.testsRun))
