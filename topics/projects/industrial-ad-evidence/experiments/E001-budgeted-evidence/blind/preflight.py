from pathlib import Path
import unittest
from common import save
from blind.guard import digest
from blind.launcher import PROGRAM


def main():
    checks = unittest.defaultTestLoader.discover(str(Path(__file__).parents[1]/"tests"),pattern="test_blind*.py")
    result = unittest.TextTestRunner(verbosity=2).run(checks)
    if not result.wasSuccessful() or result.testsRun<6:
        raise SystemExit(1)
    save("summary.json",dict(tests=result.testsRun,worker=digest(PROGRAM.read_bytes()),simulation="only synthetic tests"))


if __name__=="__main__":
    main()
