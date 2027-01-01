import unittest

import torch
from lt.routes import Routes
from torch.nn import functional as F

import routing
import routing_extra as extra
from test_routing import dot, oracle_features, unit


def periphery_oracle(query, ref, hw):
    query, _ = oracle_features(query, hw)
    ref, _ = oracle_features(ref, hw)
    height, width = hw

    def neighbors(blocks):
        centers = [unit([sum(channel) / 4 for channel in zip(*patches)]) for patches in blocks]
        candidates = []
        for i in range(len(blocks)):
            row, col = divmod(i, width)
            candidates.append({
                (dy, dx): centers[(row + dy) * width + col + dx]
                for dy in (-1, 0, 1) for dx in (-1, 0, 1) if (dy or dx)
                and 0 <= row + dy < height and 0 <= col + dx < width
            })
        return candidates

    output = []
    for q in neighbors(query):
        costs = []
        for r in neighbors(ref):
            common = q.keys() & r.keys()
            costs.append(sum(1 - dot(q[key], r[key]) for key in common) / len(common)
                         if common else None)
        active = [value for value in costs if value is not None]
        fallback = sum(active) / len(active) if active else 0
        output.append([fallback if value is None else value for value in costs])
    return torch.tensor(output)


class FormalRoutingTests(unittest.TestCase):
    def setUp(self):
        self.deterministic = torch.are_deterministic_algorithms_enabled()
        torch.use_deterministic_algorithms(True)
        self.addCleanup(torch.use_deterministic_algorithms, self.deterministic)
        rng = torch.Generator().manual_seed(19)
        query, *refs = (torch.randn((9, 4, 13), generator=rng).bfloat16() for _ in range(5))
        self.query, self.refs = query, refs
        self.q = routing.prepare(query)
        self.r = [routing.prepare(ref) for ref in refs]
        self.qp = extra.prepare_periphery(self.q)
        self.rp = [extra.prepare_periphery(ref) for ref in self.r]

    def test_global_matches_e001_and_mean_preserves_reference_count(self):
        def inputs(h16):
            return dict(hw=(3, 3), z=h16[:, 0], h16=h16)

        expected_local = torch.stack([
            torch.tensor(Routes(inputs(self.query), [inputs(ref)]).deviation)
            for ref in self.refs
        ])
        expected_wide = routing.diagnose(self.q, self.r, "wide").patch_cost.amax(-1)
        for count in (1, 2, 4):
            with self.subTest(count=count):
                refs = self.r[:count]
                result = extra.diagnose(self.q, refs, "global")
                self.assertTrue(torch.equal(result.per_ref, expected_local[:count]))
                self.assertTrue(torch.equal(result.scores, expected_local[:count].amin(0)))
                self.assertTrue(torch.equal(extra.score(self.q, refs, "global"), result.scores))
                self.assertTrue(torch.equal(extra.score(self.q, refs, "average"),
                                            expected_wide[:count].mean(0)))

    def test_local_nearest_ties_do_not_leave_stencil(self):
        q = routing.prepare(torch.tensor([1.0, 0]).repeat(9, 4, 1))
        nearest = extra.diagnose(q, [q], "global").nearest
        expected = 4 * torch.tensor([0, 0, 1, 0, 0, 1, 3, 3, 4])
        self.assertTrue(torch.equal(nearest[0], expected[:, None].expand(-1, 4)))

    def test_peripheral_and_joint_controls_match_exhaustive_formula(self):
        appearance = torch.stack([periphery_oracle(self.query, ref, (3, 3)) for ref in self.refs])
        wide = routing.diagnose(self.q, self.r, "wide").patch_cost.amax(-1)
        for count in (1, 2, 4):
            with self.subTest(count=count):
                refs = self.r[:count]
                peripheral = dict(q_periphery=self.qp, ref_peripheries=self.rp[:count])
                weighted = extra.diagnose(self.q, refs, "r2_periphery_weight", **peripheral)
                expected = (-appearance[:count].amin(2) / 0.1).softmax(0)
                torch.testing.assert_close(weighted.ref_weights, expected)
                torch.testing.assert_close(weighted.periphery_minimum, appearance[:count].amin(2))
                torch.testing.assert_close(weighted.scores, (expected * wide[:count]).sum(0))
                self.assertTrue(torch.equal(weighted.empty_pairs, torch.full((count,), 4)))
                torch.testing.assert_close(extra.score(self.q, refs, "r2_periphery_weight"),
                                           weighted.scores, rtol=0, atol=0)
                expected_joint = []
                for ref, distance in zip(refs, appearance[:count]):
                    sim = self.q.blocks.flatten(0, 1) @ ref.blocks.flatten(0, 1).T
                    combined = 1 - sim.view(9, 4, 9, 4) + 0.25 * distance[:, None, :, None]
                    expected_joint.append(combined.flatten(2).amin(-1))
                expected_joint = torch.stack(expected_joint)
                joint = extra.diagnose(self.q, refs, "r2_periphery_joint", **peripheral)
                torch.testing.assert_close(joint.patch_cost, expected_joint)
                torch.testing.assert_close(joint.patch_cost, joint.center + 0.25 * joint.relation)
                torch.testing.assert_close(joint.scores, expected_joint.amax(-1).amin(0))
                torch.testing.assert_close(extra.score(self.q, refs, "r2_periphery_joint", weight=0),
                                           routing.score(self.q, refs, "wide"), rtol=0, atol=0)
        self.assertEqual(self.qp.cache_bytes(), 9 * (13 * 4 + 8 * 8 + 8))

    def test_shuffle_repeats_and_keeps_boundary_and_center(self):
        self.assertEqual(extra.shuffle_relations(self.q, "support-a").singletons, tuple(range(9)))
        query = torch.randn((16, 4, 13), generator=torch.Generator().manual_seed(21))
        q = routing.prepare(query)
        shuffled = extra.shuffle_relations(q, "support-a")
        self.assertEqual(shuffled.singletons, (0, 3, 12, 15))
        self.assertEqual(shuffled.permutation, extra.shuffle_relations(q, "support-a").permutation)
        self.assertEqual(sorted(shuffled.permutation), list(range(16)))
        order = torch.tensor(shuffled.permutation)
        self.assertEqual(shuffled.prepared.blocks.data_ptr(), q.blocks.data_ptr())
        self.assertEqual(shuffled.prepared.mask.data_ptr(), q.mask.data_ptr())
        self.assertTrue(torch.equal(q.mask[order], q.mask))
        self.assertTrue(torch.equal(shuffled.prepared.relations, q.relations[order]))
        self.assertTrue(all(old != new for old, new in enumerate(order.tolist())
                            if old not in shuffled.singletons))
        wide = routing.score(q, [q], "wide")
        self.assertTrue(torch.equal(extra.score(q, [shuffled.prepared], "r2_shuffle", weight=0),
                                    wide))
        actual = extra.diagnose(q, [shuffled.prepared], "r2_shuffle")
        expected = routing.diagnose(q, [shuffled.prepared], "r2")
        self.assertTrue(torch.equal(actual.scores, expected.scores))
        self.assertTrue(torch.equal(actual.nearest, expected.nearest))

    def test_overlap_and_boundary_diagnostics(self):
        same = extra.compare_wide_r2(self.q, self.r, 4, weight=0)
        self.assertEqual(same.nearest_changed.count_nonzero().item(), 0)
        self.assertEqual(same.intersection.item(), 4)
        self.assertEqual(same.jaccard.item(), 1)
        report = extra.compare_wide_r2(self.q, self.r, 4)
        a, b = set(report.wide_selected.tolist()), set(report.r2_selected.tolist())
        self.assertEqual(report.intersection.item(), len(a & b))
        self.assertAlmostEqual(report.jaccard.item(), len(a & b) / len(a | b))
        self.assertEqual(report.wide_boundary_rate.item(), len(a - {4}) / 4)
        self.assertEqual(report.r2_boundary_rate.item(), len(b - {4}) / 4)

    def test_r3_input_costs_and_stable_runner_up_match_exhaustive_ranking(self):
        full = extra.r3_inputs(self.q, self.r, q_periphery=self.qp, ref_peripheries=self.rp)
        ablated = extra.r3_inputs(self.q, self.r, "r2_center")
        wide = extra.r3_inputs(self.q, self.r, "wide")
        for i, ref in enumerate(self.r):
            content = 1 - self.q.blocks.flatten(0, 1) @ ref.blocks.flatten(0, 1).T
            geometry, _ = routing._relation_distance(self.q, ref)
            periphery = periphery_oracle(self.query, self.refs[i], (3, 3))
            costs = content.view(9, 4, 9, 4) + 0.25 * geometry[:, None, :, None]
            costs = costs.flatten(2)
            for cell in range(len(self.q.blocks)):
                for evidence, candidates in ((full, costs[cell]), (wide, content.view(9, 4, -1)[cell])):
                    table = candidates.tolist()
                    rankings = [sorted(range(len(row)), key=lambda j: (row[j], j)) for row in table]
                    patch = max(range(4), key=lambda p: min(table[p]))
                    first, second = rankings[patch][:2]
                    self.assertEqual(evidence.worst_patch[i, cell].item(), patch)
                    self.assertEqual(evidence.nearest[i, cell].item(), first)
                    self.assertEqual(evidence.second[i, cell].item(), second)
                    first_cost = table[patch][first]
                    self.assertAlmostEqual(evidence.distances[i, cell].item(), first_cost)
                    self.assertAlmostEqual(evidence.features[i, cell, 3].item(),
                                           table[patch][second] - first_cost)
                    self.assertAlmostEqual(evidence.features[i, cell, 0].item(),
                                           content[4 * cell + patch, first].item())
                    if evidence is full:
                        self.assertAlmostEqual(evidence.features[i, cell, 1].item(),
                                               geometry[cell, first // 4].item())
                        self.assertAlmostEqual(evidence.features[i, cell, 2].item(),
                                               periphery[cell, first // 4].item(), places=6)
        self.assertTrue(torch.equal(ablated.features, full.without_geometry().features))
        self.assertTrue(torch.equal(ablated.distances, full.distances))
        self.assertTrue(torch.equal(ablated.nearest, full.nearest))
        self.assertEqual(wide.features[..., 1:3].count_nonzero().item(), 0)
        self.assertTrue(torch.equal(full.distances.amin(0), routing.score(self.q, self.r, "r2")))
        self.assertTrue(torch.equal(wide.distances.amin(0), routing.score(self.q, self.r, "wide")))

    def test_r3_exact_ties_and_zero_gaps(self):
        q = routing.prepare(torch.tensor([1.0, 0]).repeat(9, 4, 1))
        for mode in ("r2", "r2_center", "wide"):
            found = extra.r3_inputs(q, [q], mode)
            self.assertEqual(found.worst_patch.count_nonzero().item(), 0)
            self.assertEqual(found.nearest.count_nonzero().item(), 0)
            self.assertTrue(torch.equal(found.second, torch.ones_like(found.second)))
            self.assertEqual(found.features[..., 3].count_nonzero().item(), 0)

    def test_r3_head_and_mask_loss(self):
        head = extra.R3Head()
        reversed_index = [3, 2, 1, 0]
        full = extra.r3_inputs(self.q, self.r)
        reordered = extra.r3_inputs(self.q, [self.r[i] for i in reversed_index])
        positive = torch.tensor([False, True, False, False, True, True, False, True, False])
        for count in (1, 2, 4):
            inputs = extra.r3_inputs(self.q, self.r[:count])
            score, weight = head(inputs, return_weights=True)
            self.assertTrue(torch.equal(weight, torch.full_like(weight, 1 / count)))
            torch.testing.assert_close(score, inputs.distances.mean(0))

        scores = head(full)
        reference_loss = F.softplus((scores[~positive][None, :] - scores[positive][:, None]) / 0.1).mean()
        loss = extra.pair_loss(scores, positive)
        torch.testing.assert_close(loss, reference_loss)
        self.assertEqual(extra.pair_loss(scores, ~torch.zeros_like(positive)).item(), 0)
        self.assertEqual(extra.pair_loss(scores, torch.zeros_like(positive)).item(), 0)
        loss.backward()
        self.assertTrue(torch.isfinite(head.network[-1].weight.grad).all())
        self.assertGreater(head.network[-1].weight.grad.abs().sum().item(), 0)
        optimizer = torch.optim.SGD(head.parameters(), lr=0.1)
        optimizer.step()
        with torch.autocast("cpu", dtype=torch.bfloat16):
            scores, weights = head(full, return_weights=True)
            permutation_scores, permutation_weights = head(reordered, return_weights=True)
        self.assertEqual(scores.dtype, torch.float32)
        torch.testing.assert_close(scores, permutation_scores)
        torch.testing.assert_close(weights, permutation_weights[reversed_index])
