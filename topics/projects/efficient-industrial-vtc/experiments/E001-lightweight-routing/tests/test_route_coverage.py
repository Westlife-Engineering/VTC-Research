from types import SimpleNamespace
import unittest

from route_coverage import check_partitions, exposure, outcome_table, question_counts


class RouteCoverageTest(unittest.TestCase):
    def test_exposure_weights_partial_cells_by_mask_area(self):
        coverage = [0.] * 576
        coverage[0], coverage[1] = .25, .75
        regions = SimpleNamespace(target={0, 1}, near1={2}, near2={3}, coverage=coverage)
        far = list(range(100, 172))
        none = exposure(regions, far)
        partial = exposure(regions, [1, 2, 3, *far[:69]])
        complete = exposure(regions, [0, 1, *far[:70]])
        self.assertEqual((none.state, partial.state, complete.state), ("none", "partial", "complete"))
        self.assertEqual((partial.d, partial.c1, partial.c2, partial.other), (1, 1, 1, 69))
        self.assertEqual((partial.recall, partial.area, complete.area), (.5, .75, 1))
        self.assertEqual(exposure(regions, range(576)).recall, 1)
        with self.assertRaises(ValueError):
            exposure(regions, [far[0], *far[:-1]])
        with self.assertRaises(ValueError):
            exposure(SimpleNamespace(**(vars(regions) | {"near1": {0, 2}})), far)

    def test_normal_invalid_is_neither_false_alarm_nor_true_negative(self):
        truth = {i: SimpleNamespace(truth="No") for i in range(4)}
        ref = {i: SimpleNamespace(generated=x) for i, x in enumerate([None, "Yes", "No", "No"])}
        use = {i: SimpleNamespace(generated=x) for i, x in enumerate(["Yes", "No", None, "No"])}
        r = question_counts(ref, use, "binary", "generated", list(truth), truth, "false_alarm")
        self.assertEqual((r["n"], r["fp"], r["tn"], r["invalid_negative"]), (4, 1, 2, 1))
        self.assertEqual((r["gained"], r["lost"], r["full"], r["original"]), (1, 1, 1, 1))

    def test_location_denominator_and_matched_tiny_normal(self):
        def question(view, visibility, kind, truth):
            return SimpleNamespace(view=view, visibility=visibility, kind=kind, truth=truth)

        questions = {"a": question("visible-a", "visible", "binary", "Yes"),
                     "b": question("visible-b", "visible", "binary", "Yes"),
                     "c": question("visible-b", "visible", "location", "A"),
                     "d": question("normal-a", "normal", "binary", "No")}
        area = {"visible-a": "tiny", "visible-b": "larger", "normal-a": "tiny"}

        def readings(answers):
            return {qid: SimpleNamespace(generated=answer, period=answer, zero=answer, common=answer)
                    for qid, answer in zip(questions, answers, strict=True)}

        study = {"full": readings(["Yes", "Yes", "B", "No"]),
                 "uniform-8": readings(["No", "Yes", "A", "Yes"])}
        states = {"full": {"visible-a": SimpleNamespace(state="complete"),
                           "visible-b": SimpleNamespace(state="complete")},
                  "uniform-8": {"visible-a": SimpleNamespace(state="none"),
                                "visible-b": SimpleNamespace(state="partial")}}
        outcomes = outcome_table(questions, study, states, area)
        check_partitions(outcomes)
        selected = {(r["scope"], r["visibility"], r["d_state"], r["kind"], r["rule"]): r
                    for r in outcomes if r["arm"] == "uniform-8"}
        self.assertEqual(selected["tiny", "visible", "none", "location", "generated"]["n"], 0)
        r = selected["all", "visible", "partial", "location", "generated"]
        self.assertEqual((r["eligible_views"], r["n"], r["gained"], r["failed"]), (1, 1, 1, 0))
        r = selected["tiny", "normal", "all", "binary", "common"]
        self.assertEqual((r["n"], r["fp"], r["gained"]), (1, 1, 1))

if __name__ == "__main__":
    unittest.main()
