import unittest
from pathlib import Path
from common import save

suite=unittest.defaultTestLoader.discover(str(Path(__file__).resolve().parents[1]/"tests"),pattern="test_repairqa.py")
result=unittest.TextTestRunner(verbosity=2).run(suite)
assert result.wasSuccessful() and result.testsRun==16
save("summary.json",dict(tests=result.testsRun))
