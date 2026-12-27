"""PM00. Record CPU test receipts, including the PI02 mask partition check."""
import unittest
from pathlib import Path
from common import save
from scorecard import parents


if __name__=="__main__":
    tests = Path(__file__).resolve().parents[1]/"tests"
    runs = {}
    for name in ("test_reportbank.py","test_extentmass.py"):
        suite = unittest.defaultTestLoader.discover(str(tests),pattern=name)
        result = unittest.TextTestRunner(verbosity=2).run(suite)
        assert result.wasSuccessful() and result.testsRun and not result.skipped
        runs[name] = result.testsRun
    save("summary.json",dict(inputs=parents(),passed=runs))
