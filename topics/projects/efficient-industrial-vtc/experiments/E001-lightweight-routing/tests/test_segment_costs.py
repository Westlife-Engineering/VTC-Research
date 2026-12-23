"""Stage clocks and exact request denominators, entirely synthetic."""
from itertools import product
import unittest

import numpy as np

import segment_costs as c


def request(arm, direction="forward", branch=None):
    spans = dict(preprocess=1., vision=16., embed=2., compact=0., prefill=17., projection=2.,
                 decode=0., residual=.4)
    route = {}
    if arm != "full":
        spans.update(select=.3, prefill=11., compact=.2)
    if arm.startswith(("AP192", "P61")):
        spans.update(features=2., bank_transfer=.5, patch_search=.1)
    if arm.startswith("P61"):
        spans.update(merger_search=1., risk=.1)
        route["branch"] = branch
        if branch == "B":
            spans.update(window_transfer=2., window=.9)
        else:
            spans.update(neighbors=1., residual_gram=.9)
    return dict(arm=arm, projection="last", direction=direction, parts=spans,
                route=route, nt=1, fixed=1, e2e=sum(spans.values()))


def fixture():
    paired = []
    for d, q in product(c.ts.DIRECTIONS, range(142)):
        i = q % 48
        common = dict(id=str(q), group=str(i), category=str(i//2))
        paired.append((request("full", d) | common, request("uniform-3", d) | common))
    stats = dict(categories=24, objects=48, requests=284, repeats=2000, unique_questions=142)
    for role, example in zip(c.ROLES, paired[0], strict=True):
        stats[role] = dict(segments={k:dict(p50=v, p95=v) for k,v in example["parts"].items()},
                           e2e=dict.fromkeys(("p50","p95"), example["e2e"]))
    return paired, stats


class SegmentCostTest(unittest.TestCase):
    def test_partial_sum_not_a_sum_of_medians(self):
        rows = [request("AP192-8") for _ in range(3)]
        # The large step comes from a different stage on each request.
        for row, key in zip(rows, ("features", "bank_transfer", "patch_search"), strict=True):
            row["parts"][key] += 12
            row["e2e"] += 12
        by_request = [c.vector(r)[c.FIELDS.index("selector")] for r in rows]
        by_part = sum(np.median([r["parts"].get(k,0.) for r in rows]) for k in c.SELECT)
        self.assertAlmostEqual(np.median(by_request)-by_part, 12.)

    def test_mutually_exclusive_bank_paths(self):
        expected = {"L":5.9,"U":5.9,"B":6.9}
        for branch, cost in expected.items():
            row = request("P61-160510-3", branch=branch)
            self.assertAlmostEqual(c.vector(row)[1], cost)
            row["parts"].pop("window" if branch == "B" else "neighbors")
            with self.assertRaisesRegex(ValueError, "segment"):
                c.vector(row)

    def test_stage_set_and_total(self):
        for arm in ("prefix-3", "resize-0.9"):
            row = request("full") | {"arm":arm}
            self.assertEqual(c.vector(row)[1],0)
        for bad in ("negative", "duplicated", "missing", "total"):
            row = request("uniform-8")
            if bad == "negative":
                row["parts"]["residual"] = -1.
            elif bad == "duplicated":
                row["parts"]["selector"] = .3
            elif bad == "missing":
                del row["parts"]["select"]
            else:
                row["e2e"] += 1
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                c.vector(row)

    def test_padded_cluster_sampling(self):
        x = np.array([[1., 4.], [2., 2.], [12., 6.]])
        draws = np.array([[0, 1, -1], [2, -1, -1], [2, 1, 2]])
        expected = np.quantile([[1.5,3.], [12.,6.], [26./3,14./3]], [.025,.975], axis=0)
        np.testing.assert_allclose(c.paired_means(x, draws), expected)
        with self.assertRaisesRegex(ValueError, "Empty"):
            c.paired_means(x, np.array([[-1, -1]]))

    def test_two_directions_and_aggregate_closure(self):
        paired, source = fixture()
        row = c.summarize("uniform-3","last",1,paired,source)
        self.assertAlmostEqual(row["lm_plus_selection_mean_diff"], -5.5)
        self.assertAlmostEqual(row["selector_candidate_p50"], .3)
        for key in ("e2e_lo", "e2e_hi", "e2e_mean_diff"):
            self.assertAlmostEqual(row[key], -5.5)
        self.assertAlmostEqual(sum(row[name+"_mean_diff"] for name in c.STAGES), row["e2e_mean_diff"])
        paired[0][0]["direction"] = "reverse"
        paired[0][1]["direction"] = "reverse"
        with self.assertRaisesRegex(ValueError, "direction"):
            c.summarize("uniform-3","last",1,paired,source)

    def test_source_quartiles_are_bound(self):
        paired, stats = fixture()
        stats["candidate"]["segments"]["select"]["p95"] = 1.
        with self.assertRaisesRegex(ValueError, "select"):
            c.summarize("uniform-3","last",1,paired,stats)

    def test_require_all_slots_and_fixed_lengths(self):
        report = dict(schema=c.SCHEMA, design_sha256=c.DESIGN_SHA, provenance="local-measurement", issues=[],
                      pair_groups=[dict(candidate=h, projection=p, fixed=f, scope="main", edge=672,
                                        suite="segments", complete=True, missing=[], timing_schedules=[1],
                                        pairs=[dict(shard=i,direction=d) for i,d in c.slots("main")])
                                   for h,p,f in product(c.ARMS, c.PROJECTIONS, c.LENGTHS)])
        self.assertEqual(len(c.accepted_groups(report)), 138)
        dropped = report["pair_groups"].pop()
        with self.assertRaisesRegex(ValueError, "all instrumented"):
            c.accepted_groups(report)
        dropped["pairs"].pop()
        report["pair_groups"].append(dropped)
        with self.assertRaisesRegex(ValueError, "slot"):
            c.accepted_groups(report)
