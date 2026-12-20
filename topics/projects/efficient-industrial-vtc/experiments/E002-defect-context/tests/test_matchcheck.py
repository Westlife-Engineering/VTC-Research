"""Synthetic E002 match designs and paired reads on the locked grid."""
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from diagnostics import editplan, matchcheck
from diagnostics.effects import BASELINE, COMPARISONS, analyze as primary_analyze
from diagnostics.operators import SEEDS, budget
from diagnostics.panel import replay_plan

import test_editplan
from test_effects import _load, _result, _row


LABELS = ("Yes", "No")
SHAPE = (24, 24)
D = 24 * 10 + 10
C = D + 1
D_CONTROL = D + 3
C_CONTROL = D_CONTROL + 24
B = D + 5
B_CONTROL = D + 6
FILLER = D + 7
LIMIT = matchcheck.LIMITS["norm_delta_per_sqrt_width"] * matchcheck.NORM_SCALE


def _match(i, j, norm, cosine=None):
    yi, xi = divmod(i, 24)
    yj, xj = divmod(j, 24)

    def edge(y, x):
        return min(y, x, 23 - y, 23 - x)

    def distance(y, x):
        return max(abs(y - 10), abs(x - 10))

    return dict(target=i, ordinary=j, row_delta=yj-yi, column_delta=xj-xi, edge_delta=edge(yj, xj)-edge(yi, xi),
                distance_delta=distance(yj, xj)-distance(yi, xi), norm_delta=norm, cosine_gap=cosine)


def _item(index, visibility, norm, *, outside_seed=None, missing=False, dose_varies=False):
    view_id = f"{visibility}-{index}"
    case = dict(image=view_id, piece=f"piece-{view_id}", category="widget", view="C1", visibility=visibility,
                split="design", revision="fixture", annotation="automatic-proxy", grid={"shape": SHAPE})
    plan = dict(schema=editplan.SCHEMA, view_id=view_id, pair_id=f"pair-{index}", cohort_sha256="synthetic",
                design_pair_count=4, code_sha256={"editplan.py": "fixture"}, seeds=SEEDS, selectors=["uniform"],
                case=case, annotation_gaps={"far": "missing-part-annotation"},
                pair=dict(pair_id=f"pair-{index}", category="widget", camera="C1",
                          visible_view_id=f"visible-{index}", normal_view_id=f"normal-{index}",
                          visible_group_id=f"piece-visible-{index}", normal_group_id=f"piece-normal-{index}",
                          visible_area_bin="tiny" if index % 2 == 0 else "larger"),
                regions={"target": [D], "geometry_coverage": [float(i == D) for i in range(576)]})
    unique, starts, trace, favored = {"full": None}, [], [], set()
    withheld = set()

    def register(keep):
        ids = sorted(keep)
        path = "r-" + sha256(json.dumps(ids, separators=(",", ":")).encode()).hexdigest()
        unique[path] = ids
        return path

    for divisor in editplan.DIVISORS:
        k = budget(576, divisor)
        base = set(range(k - 2))
        selection = base | {B, B_CONTROL}
        original = register(selection)
        starts.append(dict(selector="uniform", divisor=divisor, path_id=original))
        for seed in SEEDS:
            for name in COMPARISONS:
                matches, doses, factors, rows = [], [], {}, {}
                if name == BASELINE:
                    rows = {"original": selection}
                elif name == "background-remove":
                    gap = LIMIT + 1 if seed == outside_seed else norm
                    matches = [_match(B, B_CONTROL, gap, .125)]
                    rows = {"ordinary": base | {B, FILLER}, "high-similarity": base | {B_CONTROL, FILLER}}
                    favored.add(register(rows["high-similarity"]))
                    if missing:
                        withheld.add(register(rows["ordinary"]))
                elif name == "defect-add":
                    common = selection - {B}
                    matches = [_match(D, D_CONTROL, norm)]
                    rows = {"ordinary": common | {D_CONTROL}, "target": common | {D}}
                elif name == "context-dose-near1":
                    common = selection - {B}
                    offset = int(dose_varies and seed == 44)
                    matches = [_match(C, C_CONTROL, norm)]
                    doses = [("dose-0", offset), ("dose-1", offset + 1)]
                    rows = {"dose-0": common | {C_CONTROL}, "dose-1": common | {C}}
                elif name == "factorial-near1":
                    matches = [_match(D, D_CONTROL, norm), _match(C, C_CONTROL, -norm)]
                    factors = {"d": 1, "c": 1}
                    rows = {label: base | {d, c} for label, d, c in (
                        ("neither", D_CONTROL, C_CONTROL), ("d", D, C_CONTROL), ("c", D_CONTROL, C), ("both", D, C))}
                arms = [dict(name=label, path_id=register(keep), target_kept=int(D in keep),
                             target_remove_fraction=None) for label, keep in rows.items()]
                trace.append(dict(selector="uniform", divisor=divisor, name=name, seed=seed, arms=arms,
                                  m=len(matches), k=k, n=576, actual_doses=doses, factor_rows=factors,
                                  original_path_id=original, full_path_id="full", matches=matches,
                                  stratum={"intervention_rows": k} if rows else None,
                                  reason=None if rows else "fixture-no-edit"))
    plan.update(unique=unique, trace=trace, starts=starts)
    answers = {path: _result(keep, SHAPE, LABELS, "Yes", 2.) if path in favored
               else _result(keep, SHAPE, LABELS, "No", -1.) for path, keep in unique.items()}
    replay = replay_plan(plan, answers, LABELS, 1., .125)
    replays = {path: [deepcopy(answers[path]) for _ in range(3)] for path in replay["paths"] if path not in withheld}
    for path in withheld:
        del answers[path]
    question = dict(question_id=f"question-{view_id}", kind="binary", labels=LABELS,
                    truth="Yes" if visibility == "visible" else "No", answers=answers, replays=replays)
    return dict(plan=plan, category="widget", micro=index % 2 == 0, questions=[question])


class MatchCheckTests(unittest.TestCase):
    def setUp(self):
        work = TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.root = Path(work.name)
        self.output = self.root / "matchcheck"

    def test_signed_differences_and_all_seeds_membership(self):
        items = [_item(0, "visible", LIMIT), _item(1, "visible", -LIMIT),
                 _item(2, "visible", -LIMIT, outside_seed=43), _item(0, "normal", LIMIT)]
        result = matchcheck.analyze(iter(items), 1., .125, self.output)
        identifier = dict(selector="uniform", divisor=8, comparison="background-remove",
                          visibility="visible", area="all", scope=None)
        balance = _row(_load(self.output / "imbalance.jsonl"), **identifier)
        tight = balance["tight"]["background"]
        self.assertEqual(tight["norm_delta"]["views"], 2)
        self.assertEqual(tight["norm_delta"]["seeds"], 6)
        self.assertEqual(tight["norm_delta"]["pairs"], 6)
        self.assertEqual(tight["norm_delta"]["mean_signed"], 0.)
        self.assertAlmostEqual(tight["norm_delta_per_sqrt_width"]["mean_absolute"], .1)
        self.assertEqual(tight["edge_delta"]["mean_signed"], -1.)
        self.assertEqual(tight["distance_delta"]["mean_signed"], 1.)
        self.assertEqual(tight["cosine_gap"]["mean_signed"], .125)
        coverage = _row(_load(self.output / "coverage.jsonl"), **identifier)
        self.assertEqual((coverage["eligible"], coverage["tight"], coverage["frozen_views"]), (3, 2, 4))
        self.assertEqual(coverage["tight_views_with_tight_mate"], 1)
        self.assertEqual(coverage["failures"], {"norm_delta_per_sqrt_width": 1})
        for filename, evidence in result["files"].items():
            self.assertEqual(sha256((self.output / filename).read_bytes()).hexdigest(), evidence["sha256"])
        main = self.root / "effects"
        primary_analyze(items, 1., .125, main)
        primary = _row(_load(main / "effects.jsonl"), **identifier, kind="binary", subset="available",
                       contrast="high-similarity-vs-ordinary")
        checked = _row(_load(self.output / "effects.jsonl"), **identifier, kind="binary",
                       contrast="high-similarity-vs-ordinary")
        self.assertEqual(primary["first"], checked["eligible"]["first"])
        self.assertEqual(checked["tight"]["first"]["transitions"]["strict"]["wrong_to_right"], 2.)

    def test_missing_paths_and_varying_doses_have_independent_denominators(self):
        items = [_item(0, "visible", LIMIT, missing=True, dose_varies=True),
                 _item(1, "visible", LIMIT, outside_seed=44)]
        matchcheck.analyze(items, 1., .125, self.output)
        identify = dict(selector="uniform", divisor=3, visibility="visible", area="all", scope=None)
        effects = _load(self.output / "effects.jsonl")
        result = _row(effects, **identify, comparison="background-remove", kind="binary")
        self.assertEqual((result["eligible"]["eligible"], result["eligible"]["missing_initial"]), (2, 1))
        self.assertEqual((result["tight"]["eligible"], result["tight"]["first"]["n"]), (1, 0))
        coverage = _load(self.output / "coverage.jsonl")
        dose = _row(coverage, **identify, comparison="context-dose-near1")
        self.assertEqual((dose["eligible"], dose["tight"], dose["varying_seed_scope"]), (2, 2, 1))
        dose_effects = [r for r in effects if r["comparison"] == "context-dose-near1"]
        self.assertTrue(dose_effects)
        self.assertTrue(all(r["eligible"]["eligible"] == 1 for r in dose_effects))
        nothing = _row(coverage, **identify, comparison="context-dose-far")
        self.assertEqual((nothing["eligible"], nothing["tight"], nothing["tight_rate_eligible"]), (0, 0, None))
        self.assertEqual(nothing["excluded_reasons"], {"fixture-no-edit": 2})

    def test_factorial_components_keep_opposite_norm_directions(self):
        matchcheck.analyze([_item(0, "visible", LIMIT)], 1., .125, self.output)
        identifier = dict(selector="uniform", divisor=3, comparison="factorial-near1",
                          visibility="visible", area="all", scope=None)
        values = _row(_load(self.output / "imbalance.jsonl"), **identifier)["tight"]
        self.assertEqual(values["defect"]["norm_delta"]["mean_signed"], LIMIT)
        self.assertEqual(values["context"]["norm_delta"]["mean_signed"], -LIMIT)
        self.assertIsNone(values["context"]["cosine_gap"]["mean_signed"])
        interaction = _row(_load(self.output / "effects.jsonl"), **identifier, kind="binary", contrast="interaction")
        self.assertEqual(set(interaction["tight"]["first"]["arms"]), {"neither", "d", "c", "both"})

    def test_invalid_frozen_delta_aborts_without_publishing(self):
        item = _item(0, "visible", LIMIT)
        row = next(r for r in item["plan"]["trace"] if r["name"] == "background-remove")
        row["matches"][0]["row_delta"] += 1
        with self.assertRaisesRegex(ValueError, "inconsistent geometry"):
            matchcheck.analyze([item], 1., .125, self.output)
        self.assertFalse(self.output.exists())

    def test_accepts_actual_editor_matches_from_synthetic_features(self):
        fixture = test_editplan.EditPlanTests
        fixture.setUpClass()
        self.addCleanup(fixture.doClassCleanups)
        compiler = fixture()
        items = []
        for image, mate in ((fixture.visible, fixture.normal), (fixture.normal, fixture.visible)):
            plan = compiler.build(image, mate)
            truth = "Yes" if image["visibility"] == "visible" else "No"
            question = dict(question_id=image["view_id"] + "-binary", kind="binary", labels=LABELS,
                            truth=truth, answers={}, replays={})
            items.append(dict(plan=plan, category="part", micro=True, questions=[question]))
        summary = matchcheck.analyze(items, 1., .125, self.output)
        self.assertEqual((summary["views"], summary["pairs"]), (2, 1))
        coverage = _load(self.output / "coverage.jsonl")
        full = _row(coverage, comparison="background-full-remove", selector="uniform",
                    divisor=8, visibility="visible", area="all", scope=None)
        self.assertEqual(full["eligible"], 1)


if __name__ == "__main__":
    unittest.main()
