"""The report is rendered, never typed: every placeholder of the template must name a method
of the renderer, and the number check must recognise the rounded and percentage forms that the
tables are printed in."""
from __future__ import annotations

import re
import unittest

from e007 import report
from e007.common import EXP, HERE

RESULTS = EXP / "results"


class Template(unittest.TestCase):
    def test_every_placeholder_names_a_method(self):
        text = (HERE / "report.md.in").read_text(encoding="utf-8")
        names = {name for name, _ in report.PLACEHOLDER.findall(text)}
        self.assertIn("table1", names)
        for name in names:
            self.assertTrue(callable(getattr(report.Tables, name, None)), name)

    def test_the_configuration_order_is_the_plan_list_without_repeats(self):
        self.assertEqual(len(set(report.ORDER)), len(report.ORDER))
        self.assertEqual(report.ORDER[:7], ("P61_160510", "P61_36231", "P61_160690", "P61_36096", "P58_95916", "P58_15776", "P53_72463"))
        self.assertEqual(report.ORDER[-4:], ("AP192", "ST", "AN", "D"))
        self.assertEqual(report.ORDER[7:13], ("X_RO_2_LR", "X_RO_2_FO", "X_OO_8_FR", "X_OO_8_FO", "A5_side_3", "A5_side_5"))


    def test_relative_links_in_the_experiment_notes_resolve(self):
        missing = []
        notes = [file for file in EXP.rglob("*.md") if ".tmp" not in file.parts]
        for file in notes:
            base = EXP / "results" if file.name == "report.md.in" else file.parent  # the template renders into results/
            for target in re.findall(r"\]\(([^)\s]+)\)", file.read_text(encoding="utf-8")):
                path = target.split("#")[0]
                if path and not re.match(r"[a-z]+:", path) and not (base / path).exists():
                    missing.append((file.name, target))
        self.assertEqual(missing, [])


class Numbers(unittest.TestCase):
    def test_rounded_and_percentage_forms_are_recognised(self):
        for printed, source in (("82.61", "0.82612345"), ("+38", "38.0"), ("-0.4", "-0.0042"), ("1,944", "1944"),
                                ("0.5", "0.4999"), ("12.3", "0.1231")):
            self.assertTrue(report.forms(float(printed.replace(",", "").lstrip("+"))) & report.forms(float(source)), (printed, source))
        self.assertFalse(report.forms(82.61) & report.forms(0.70))

    def test_the_committed_report_quotes_only_numbers_that_a_table_holds(self):
        path = RESULTS / "REPORT.md"
        if not path.exists():
            self.skipTest("no report yet")
        self.assertEqual(report.verify(path, (RESULTS, EXP / "runs", EXP / "configs")), [])


if __name__ == "__main__":
    unittest.main()
