"""C6. A change in a reachable function may never use the C2 driver exception."""
import unittest

from e002.inc_cast_check import shared_tree


class Driver(unittest.TestCase):
    source = """
def run():
    one_image()

def one_image():
    return 1

def anchor(i):
    return i+1

if __name__ == "__main__":
    run()
"""

    def test_only_command(self):
        before = shared_tree(self.source)
        self.assertEqual(before,shared_tree(self.source.replace("return 1","return 2")))
        self.assertNotEqual(before,shared_tree(self.source.replace("i+1","i-1")))

    def test_driver_references(self):
        for excerpt in ("return run()","return one_image","return (lambda:run)()"):
            with self.assertRaises(ValueError):
                shared_tree(self.source.replace("return i+1",excerpt))
        with self.assertRaises(ValueError):
            shared_tree(self.source.replace("==","!="))
        with self.assertRaises(ValueError):
            shared_tree(self.source+"else:\n    run()\n")


if __name__=="__main__":
    unittest.main()
