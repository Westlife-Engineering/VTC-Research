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


def _item(index, visibility, norm, *, selector="uniform", outside_seed=None, missing=False,
          dose_change_seed=None, dose_offset=0, score=2., unstable=False, missing_replay=False):
    view_id = f"{visibility}-{index}"
    case = dict(image=view_id, piece=f"piece-{view_id}", category="widget", view="C1", visibility=visibility,
                split="design", revision="fixture", annotation="automatic-proxy", grid={"shape": SHAPE})
    plan = dict(schema=editplan.SCHEMA, view_id=view_id, pair_id=f"pair-{index}", cohort_sha256="synthetic",
                design_pair_count=8, code_sha256={"editplan.py": "fixture"}, seeds=SEEDS, selectors=[selector],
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
        if selector != "uniform":
            base.remove(0)
            base.add(500 + editplan.SELECTORS.index(selector))
        selection = base | {B, B_CONTROL}
        original = register(selection)
        starts.append(dict(selector=selector, divisor=divisor, path_id=original))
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
                    offset = dose_offset + int(seed == dose_change_seed)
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
                trace.append(dict(selector=selector, divisor=divisor, name=name, seed=seed, arms=arms,
                                  m=len(matches), k=k, n=576, actual_doses=doses, factor_rows=factors,
                                  original_path_id=original, full_path_id="full", matches=matches,
                                  stratum={"intervention_rows": k} if rows else None,
                                  reason=None if rows else "fixture-no-edit"))
    plan.update(unique=unique, trace=trace, starts=starts)
    answers = {path: _result(keep, SHAPE, LABELS, "Yes", score) if path in favored
               else _result(keep, SHAPE, LABELS, "No", -1.) for path, keep in unique.items()}
    replay = replay_plan(plan, answers, LABELS, 1., .125)
    replays = {path: [deepcopy(answers[path]) for _ in range(3)] for path in replay["paths"] if path not in withheld}
    for path in favored & replays.keys():
        if missing_replay:
            del replays[path]
        elif unstable:
            replays[path][0] = _result(unique[path], SHAPE, LABELS, "No", -1.)
    for path in withheld:
        del answers[path]
    question = dict(question_id=f"question-{view_id}", kind="binary", labels=LABELS,
                    truth="Yes" if visibility == "visible" else "No", answers=answers, replays=replays)
    return dict(plan=plan, category="widget", micro=index % 2 == 0, questions=[question])


def _joint_item(index, *, overrides=None, location=True):
    options = overrides or {}
    parts = [_item(index, "visible", LIMIT, selector=s, **options.get(s, {})) for s in editplan.SELECTORS]
    item = parts[0]
    plan, question = item["plan"], item["questions"][0]
    for part in parts[1:]:
        other, answers = part["plan"], part["questions"][0]
        for field in ("selectors", "trace", "starts"):
            plan[field].extend(other[field])
        for field in ("answers", "replays"):
            question[field].update(answers[field])
        plan["unique"].update(other["unique"])
    if location:
        labels = ("A", "B")
        answers = {path: _result(plan["unique"][path], SHAPE, labels,
                                 "A" if value["s"] > 0 else "B", value["s"])
                   for path, value in question["answers"].items()}
        replays = {path: [deepcopy(value) for _ in range(3)] for path, value in answers.items()}
        item["questions"].append(dict(question_id=f"location-{index}", kind="location", labels=labels,
                                      truth="A", answers=answers, replays=replays))
    return item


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
        self.assertEqual((coverage["eligible"], coverage["tight"], coverage["frozen_views"]), (3, 2, 8))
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
        del identifier["selector"], identifier["scope"]
        group = _row(_load(self.output / "common-effects.jsonl"), **identifier)
        self.assertEqual(group["status"], "insufficient-selectors")
        self.assertEqual(group["contrasts"], [])

    def test_missing_paths_and_varying_doses_have_independent_denominators(self):
        items = [_item(0, "visible", LIMIT, missing=True, dose_change_seed=44),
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

    def test_common_effects_use_identical_truth_initial_and_stable_rosters(self):
        items = [
            _joint_item(0, overrides={"visionselector": {"score": 3.}, "s0": {"score": 4.}}),
            _joint_item(1, overrides={"uniform": {"score": 5.}, "visionselector": {"score": 6., "unstable": True},
                                      "s0": {"score": 7., "missing_replay": True}}),
            _joint_item(2, overrides={"s0": {"missing": True}}),
            _joint_item(3, location=False),
            _joint_item(4, overrides={"s0": {"outside_seed": 43}}),
        ]
        items[3]["questions"][0]["answers"].clear()
        items[3]["questions"][0]["replays"].clear()
        matchcheck.analyze(items, 1., .125, self.output)
        key = dict(divisor=8, comparison="background-remove", visibility="visible", area="all")
        joint = _row(_load(self.output / "common-effects.jsonl"), **key)
        self.assertEqual(joint["selectors"], list(editplan.SELECTORS))
        self.assertEqual(joint["common_eligible"], 5)
        self.assertEqual(joint["tight_view_ids"], [f"visible-{i}" for i in range(4)])
        self.assertEqual(joint["tight_by_selector"], {"uniform": 5, "visionselector": 5, "s0": 4})

        binary = _row(joint["contrasts"], kind="binary")
        self.assertEqual(binary["initial_view_ids"], ["visible-0", "visible-1"])
        self.assertEqual(binary["stable_view_ids"], ["visible-0"])
        self.assertEqual(binary["missing_initial"], 2)
        for selector, first, stable in zip(editplan.SELECTORS, (4.5, 5.5, 6.5), (3., 4., 5.), strict=True):
            effect = binary["by_selector"][selector]
            self.assertEqual((effect["first"]["n"], effect["stable"]["n"]), (2, 1))
            self.assertEqual(effect["first"]["effects"]["margin"]["mean"], first)
            self.assertEqual(effect["stable"]["effects"]["margin"]["mean"], stable)
        self.assertEqual(binary["by_selector"]["visionselector"]["replay_audit"]["unstable_n"], 1)
        self.assertEqual(binary["by_selector"]["s0"]["replay_audit"]["missing_replay_n"], 1)

        location = _row(joint["contrasts"], kind="location")
        self.assertEqual(location["truth_view_ids"], ["visible-0", "visible-1", "visible-2"])
        self.assertEqual((location["eligible"], location["with_truth"], location["missing_truth"]), (4, 3, 1))
        self.assertEqual((location["missing_initial"], location["first_n"], location["stable_n"]), (1, 2, 2))
        self.assertIsNone(location["by_selector"]["s0"]["stable"])
        own = _row(_load(self.output / "effects.jsonl"), **key, selector="s0", kind="location", scope=None)
        self.assertEqual((own["eligible"]["eligible"], own["eligible"]["with_truth"]), (5, 4))
        self.assertEqual((own["eligible"]["missing_truth"], own["eligible"]["missing_initial"]), (1, 1))
        self.assertEqual(own["eligible"]["first"]["n"], 3)

    def test_common_scope_keeps_seed_doses_and_area_limits(self):
        items = [_joint_item(0),
                 _joint_item(1, overrides={"s0": {"dose_offset": 1}}),
                 _joint_item(2, overrides={s: {"dose_change_seed": 44} for s in editplan.SELECTORS}),
                 _joint_item(3, overrides={"s0": {"outside_seed": 42}}),
                 _joint_item(4, overrides={"uniform": {"dose_change_seed": 43},
                                           "visionselector": {"dose_change_seed": 43},
                                           "s0": {"dose_change_seed": 44}})]
        matchcheck.analyze(items, 1., .125, self.output)
        rows = _load(self.output / "common-effects.jsonl")
        key = dict(divisor=8, visibility="visible", comparison="context-dose-near1")
        fixed = _row(rows, **key, area="all", status="ok")
        self.assertEqual(fixed["tight_view_ids"], ["visible-0", "visible-3"])
        larger = _row(rows, **key, area="larger", status="ok")
        self.assertEqual(larger["tight_view_ids"], ["visible-3"])
        no_shared = _row(rows, **key, area="larger", status="no-common-eligible-edits")
        self.assertEqual(no_shared["scope"]["dose_offset"], 1)
        self.assertEqual(no_shared["common_tight"], 0)
        varying = _row(rows, **key, area="tiny", status="no-fixed-contrast")
        self.assertEqual(varying["tight_view_ids"], ["visible-2"])
        self.assertEqual(varying["scope"]["by_seed"]["44"]["dose_offset"], 1)
        self.assertEqual(varying["contrasts"], [])
        reordered = _row(rows, **key, area="tiny", status="no-common-eligible-edits")
        self.assertEqual(reordered["scope"]["by_seed"]["43"]["dose_offset"], 1)
        self.assertEqual(reordered["scope"]["by_seed"]["44"]["dose_offset"], 0)
        self.assertEqual(reordered["common_tight"], 0)
        far = _row(rows, **(key | {"comparison": "context-dose-far"}), area="tiny")
        self.assertEqual(far["status"], "no-eligible-edits")

    def test_common_empty_tight_initial_and_stable_are_explicit(self):
        items = [_joint_item(0, overrides={"s0": {"outside_seed": 42}}),
                 _joint_item(1, overrides={"s0": {"missing": True}}),
                 _joint_item(3, overrides={"visionselector": {"unstable": True}})]
        matchcheck.analyze(items, 1., .125, self.output)
        rows = _load(self.output / "common-effects.jsonl")
        key = dict(divisor=8, visibility="visible", comparison="background-remove")
        tiny = _row(rows, **key, area="tiny")
        self.assertEqual(tiny["status"], "no-common-tight-matches")
        self.assertEqual((tiny["common_eligible"], tiny["common_tight"]), (1, 0))
        larger = _row(rows, **key, area="larger")
        binary = _row(larger["contrasts"], kind="binary")
        self.assertEqual(binary["status"], "no-common-stable")
        self.assertEqual(binary["initial_view_ids"], ["visible-3"])
        self.assertEqual(binary["stable_view_ids"], [])
        self.assertEqual(binary["by_selector"]["uniform"]["stable"]["n"], 0)

    def test_common_empty_truth_and_initial_are_distinct(self):
        items = [_joint_item(0, overrides={"s0": {"missing": True}}, location=False), _joint_item(1)]
        matchcheck.analyze(items, 1., .125, self.output)
        rows = _load(self.output / "common-effects.jsonl")
        tiny = _row(rows, divisor=8, visibility="visible", comparison="background-remove", area="tiny")
        self.assertEqual(tiny["status"], "ok")
        binary = _row(tiny["contrasts"], kind="binary")
        self.assertEqual(binary["status"], "no-common-initial")
        self.assertEqual((binary["with_truth"], binary["missing_initial"]), (1, 1))
        location = _row(tiny["contrasts"], kind="location")
        self.assertEqual(location["status"], "no-common-truth")
        self.assertEqual((location["missing_truth"], location["missing_initial"]), (1, 0))

    def test_exact_dose_with_no_location_truth_still_has_an_endpoint(self):
        # Only the binary-only view has the same exact dose at all three seeds.
        items = [_joint_item(0, location=False),
                 _joint_item(1, overrides={s: {"dose_change_seed": 44} for s in editplan.SELECTORS})]
        matchcheck.analyze(items, 1., .125, self.output)
        entries = _load(self.output / "effects.jsonl")
        key = dict(divisor=8, comparison="context-dose-near1", visibility="visible",
                   area="all", contrast_role="dose-endpoint", selector="s0")
        binary = _row(entries, **key, kind="binary")
        location = _row(entries, **key, kind="location")
        self.assertEqual(binary["scope"], location["scope"])
        for subset in ("eligible", "tight"):
            self.assertEqual(binary[subset]["first"]["n"], 1)
            stat = location[subset]
            self.assertEqual((stat["eligible"], stat["missing_truth"], stat["missing_initial"]), (1, 1, 0))
            self.assertEqual(stat["first"]["n"], 0)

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
