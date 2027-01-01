import math
from types import SimpleNamespace
import unittest

import torch
from lt.routes_map import spatial_evidence

import routing


def unit(vector):
    norm = max(math.sqrt(sum(x * x for x in vector)), 1e-12)
    return [x / norm for x in vector]


def dot(a, b):
    return sum(x * y for x, y in zip(a, b))


def oracle_features(h16, hw):
    blocks = [[unit(patch) for patch in cell] for cell in h16.tolist()]
    centers = [unit([sum(z) / 4 for z in zip(*cell)]) for cell in blocks]
    height, width = hw
    relations = []
    for i, center in enumerate(centers):
        row, col = divmod(i, width)
        directions = {}
        for dr in (-1, 0, 1):
            for dc in (-1, 0, 1):
                if (dr or dc) and 0 <= row + dr < height and 0 <= col + dc < width:
                    directions[dr, dc] = dot(center, centers[(row + dr) * width + col + dc])
        relations.append(directions)
    return blocks, relations


def oracle(q, refs, hw, weight=0):
    query, query_relations = oracle_features(q, hw)
    per_ref, nearest, empty_counts = [], [], []
    for h16 in refs:
        normal, normal_relations = oracle_features(h16, hw)
        distances, indices, empty = [], [], 0
        for qblock, qrel in zip(query, query_relations):
            relation = []
            for rrel in normal_relations:
                common = qrel.keys() & rrel.keys()
                relation.append(
                    math.sqrt(sum((qrel[d] - rrel[d]) ** 2 for d in common) / len(common))
                    if common else None
                )
            valid = [distance for distance in relation if distance is not None]
            fallback = sum(valid) / len(valid) if valid else 0
            empty += len(relation) - len(valid)
            relation = [fallback if distance is None else distance for distance in relation]
            costs = [[1 - dot(patch, normal_patch) + weight * relation[j]
                      for j, ref_block in enumerate(normal) for normal_patch in ref_block]
                     for patch in qblock]
            distances.append([min(row) for row in costs])
            indices.append([row.index(min(row)) for row in costs])
        per_ref.append(distances)
        nearest.append(indices)
        empty_counts.append(empty)
    return torch.tensor(per_ref), torch.tensor(nearest), torch.tensor(empty_counts)


class RoutingTests(unittest.TestCase):
    def setUp(self):
        rng = torch.Generator().manual_seed(42)
        self.query = torch.randn((9, 4, 11), generator=rng).bfloat16()
        self.refs = [torch.randn((9, 4, 11), generator=rng).bfloat16() for _ in range(2)]
        self.q = routing.prepare(self.query)
        self.r = [routing.prepare(ref) for ref in self.refs]

    def test_exhaustive_subpatch_reductions_and_relations(self):
        baseline, nearest, _ = oracle(self.query, self.refs, (3, 3))
        for mode, expected in (
            ("wide", baseline.amax(-1).amin(0)),
            ("mixed", baseline.amin(0).amax(-1)),
        ):
            with self.subTest(mode=mode):
                actual = routing.diagnose(self.q, self.r, mode)
                torch.testing.assert_close(actual.patch_cost, baseline)
                torch.testing.assert_close(actual.nearest, nearest)
                torch.testing.assert_close(actual.scores, expected)
                torch.testing.assert_close(routing.score(self.q, self.r, mode), actual.scores,
                                           rtol=0, atol=0)
        rel, nearest, empty = oracle(self.query, self.refs, (3, 3), weight=0.25)
        actual = routing.diagnose(self.q, self.r, "r2")
        torch.testing.assert_close(actual.patch_cost, rel)
        torch.testing.assert_close(actual.nearest, nearest)
        torch.testing.assert_close(actual.empty_pairs, empty)
        self.assertTrue((empty > 0).all())
        torch.testing.assert_close(actual.patch_cost, actual.center + 0.25 * actual.relation)
        torch.testing.assert_close(actual.scores, rel.amax(-1).amin(0))
        torch.testing.assert_close(routing.score(self.q, self.r, "r2"), actual.scores, rtol=0, atol=0)

    def test_wide_replays_parent_and_zero_weight(self):
        q = routing.prepare(self.query, relations=False)
        refs = [routing.prepare(ref, relations=False) for ref in self.refs]
        parent_scores = []
        for ref, prepared in zip(self.refs, refs):
            args = SimpleNamespace(
                q={"h16": self.query}, refs=[{"h16": ref}], n=len(self.query), z=self.query,
            )
            _, expected = spatial_evidence(args, "wide")
            parent_scores.append(expected)
            self.assertTrue(torch.equal(routing.score(q, [prepared], "wide"), expected))
        wide = routing.score(q, refs, "wide")
        self.assertTrue(torch.equal(wide, torch.stack(parent_scores).amin(0)))
        self.assertTrue(torch.equal(wide, routing.score(q, refs, "r2", weight=0)))
        complete = routing._evaluate(self.q, self.r, mixed=False, relation_weight=0.0,
                                     diagnostics=False)
        self.assertTrue(torch.equal(wide, complete))
        self.assertEqual(q.cache_bytes(), self.query.numel() * 4)
        self.assertEqual(routing.cache_bytes(self.q), {
            "blocks": q.cache_bytes(), "relations": 9 * 8 * 4, "mask": 9 * 8,
            "total": q.cache_bytes() + 9 * 8 * 5,
        })
        with self.assertRaisesRegex(ValueError, "relations=True"):
            routing.score(q, refs, "r2")

    def test_reference_order_and_repeated_supports(self):
        wide = routing.score(self.q, self.r, "wide")
        mixed = routing.score(self.q, self.r, "mixed")
        self.assertTrue((mixed <= wide).all())
        self.assertTrue(torch.equal(routing.score(self.q, self.r[:1], "mixed"),
                                    routing.score(self.q, self.r[:1], "wide")))
        for mode in ("wide", "mixed", "r2"):
            with self.subTest(mode=mode):
                base = routing.score(self.q, self.r, mode)
                self.assertTrue(torch.equal(base, routing.score(self.q, self.r[::-1], mode)))
                self.assertTrue(torch.equal(routing.score(self.q, self.r[:1], mode),
                                            routing.score(self.q, self.r[:1] * 2, mode)))
                self.assertTrue(torch.equal(base, routing.score(self.q, self.r + self.r[:1], mode)))

    def test_mixed_bank_can_find_different_normal_images(self):
        a, b = torch.eye(2)
        query = torch.stack((a, a, b, b)).repeat(4, 1, 1)
        refs = [v.repeat(4, 4, 1) for v in (a, b)]
        q = routing.prepare(query)
        r = [routing.prepare(ref) for ref in refs]
        self.assertTrue(torch.equal(routing.score(q, r, "wide"), torch.ones(4)))
        self.assertTrue(torch.equal(routing.score(q, r, "mixed"), torch.zeros(4)))

    def test_boundary_fill_and_degenerate_grid(self):
        shared = self.q.mask[:, None] & self.r[0].mask[None, :]
        distance, empty = routing._relation_distance(self.q, self.r[0])
        self.assertFalse(shared[0, -1].any())
        self.assertFalse(shared[2, 6].any())
        self.assertEqual(empty.sum().item(), 4)
        torch.testing.assert_close(distance[0, -1], distance[0, ~empty[0]].mean())
        self.assertGreater(distance[0, -1].item(), 0.0)
        alone = routing.prepare(torch.ones(1, 4, 3))
        rel = routing.diagnose(alone, [alone], "r2")
        self.assertEqual(rel.empty_pairs.item(), 1)
        self.assertEqual(rel.relation.count_nonzero().item(), 0)
        self.assertTrue(torch.equal(rel.scores, routing.score(alone, [alone], "wide")))

    def test_nearest_ties_and_raster_top_k(self):
        constant = torch.tensor([1.0, 0]).repeat(9, 4, 1)
        q = routing.prepare(constant)
        for mode in ("wide", "mixed", "r2"):
            diag = routing.diagnose(q, [q], mode)
            self.assertEqual(diag.scores.count_nonzero().item(), 0)
            self.assertEqual(diag.nearest.count_nonzero().item(), 0)
            self.assertTrue(torch.equal(routing.select(diag.scores, 3), torch.arange(3)))
        scores = torch.tensor([0.1, 0.3, 0.1, 0.5, 0.3, 0.7, 0.3])
        self.assertTrue(torch.equal(routing.select(scores, 4), torch.tensor([1, 3, 4, 5])))
        values = torch.randn(256, 3, generator=torch.Generator().manual_seed(7))
        order = routing.select(torch.linspace(2, -2, 256), 256)
        self.assertTrue(torch.equal(values[order], values))

    def test_normalization_and_precision(self):
        expected = self.query.float() / self.query.float().norm(dim=-1, keepdim=True)
        self.assertTrue(torch.equal(self.q.blocks, expected))
        with torch.autocast("cpu", dtype=torch.bfloat16):
            prepared = routing.prepare(self.query)
            r2 = routing.score(prepared, self.r, "r2")
        self.assertEqual(r2.dtype, torch.float32)
        self.assertTrue(torch.equal(r2, routing.score(self.q, self.r, "r2")))
        zero = routing.prepare(torch.zeros(6, 4, 11), hw=(2, 3))
        self.assertEqual(zero.blocks.count_nonzero().item(), 0)
        self.assertEqual(zero.relations.count_nonzero().item(), 0)
        self.assertTrue(torch.isfinite(routing.score(zero, [zero], "r2")).all())
