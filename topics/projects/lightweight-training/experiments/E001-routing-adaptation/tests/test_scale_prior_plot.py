import csv
from pathlib import Path
import unittest
from xml.etree import ElementTree as ET

from lt import scale_prior_plot as plot


class PriorFigure(unittest.TestCase):
    def setUp(self):
        def read(name):
            path = Path(__file__).resolve().parents[1]/"results"/("scale_prior_"+name+".csv")
            with path.open() as f:
                return list(csv.DictReader(f))
        self.products, self.effects = read("products"), read("effects")

    def test_points(self):
        svg = plot.render(plot.extract(self.products, self.effects))
        root = ET.fromstring(svg)
        self.assertEqual(len(root.findall(".//{*}circle")), 2*24*4)
        self.assertIn("r = +0.902", svg)
        self.assertIn("r = +0.905", svg)

    def test_duplicate(self):
        self.products[1]["product"] = self.products[0]["product"]
        with self.assertRaisesRegex(ValueError, "24 products"):
            plot.extract(self.products, self.effects)

    def test_wrong_arm(self):
        self.products[0]["new_minus_camera_change"] = "0"
        with self.assertRaisesRegex(ValueError, "inconsistent"):
            plot.extract(self.products, self.effects)

    def test_reversed_inputs(self):
        self.products[0]["replay_change"] = "19"
        with self.assertRaisesRegex(ValueError, "contrast identity"):
            plot.extract(self.products, self.effects)

