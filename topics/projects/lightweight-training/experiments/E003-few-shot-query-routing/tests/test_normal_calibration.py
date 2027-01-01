import hashlib
import json
import math
import unittest

import torch

import normal_calibration as r5
import routing


def distance(a, b):
    return 1 - sum(x * y for x, y in zip(a, b))


def calibration_oracle(query, refs):
    def normalize(patch):
        denom = max(math.sqrt(sum(x * x for x in patch)), 1e-12)
        return [x / denom for x in patch]

    query = [[normalize(patch) for patch in cell] for cell in query.tolist()]
    normals = [[normalize(patch) for patch in ref.flatten(0, 1).tolist()] for ref in refs]
    wide, penalty = [], []
    for cell in query:
        costs, penalties = [], []
        for normal, other in (normals, normals[::-1]):
            distances = [[distance(patch, candidate) for candidate in normal] for patch in cell]
            nearest = [min(enumerate(row), key=lambda pair: pair[1]) for row in distances]
            index, cost = max(nearest, key=lambda pair: pair[1])
            costs.append(cost)
            penalties.append(min(distance(normal[index], candidate) for candidate in other))
        best = min(costs)
        winners = [value for cost, value in zip(costs, penalties) if cost == best]
        wide.append(best)
        penalty.append(sum(winners) / len(winners))
    return tuple(torch.tensor(values) for values in (wide, penalty))


def oracle_offset(ids, segment):
    key = json.dumps(["e003-r5-shuffle", *sorted(ids), segment], separators=(",", ":"))
    seed = int(hashlib.sha256(key.encode()).hexdigest()[:16], 16)
    rng = torch.Generator(device="cpu").manual_seed(seed)
    return int(torch.randint(1, 16, (), generator=rng, device="cpu"))


def control_oracle(wide, penalty, ids, k):
    by_wide = sorted(range(len(wide)), key=lambda i: (-wide[i], i))
    corrected = sorted(range(len(wide)), key=lambda i: (-(wide[i] - penalty[i]), i))
    targets = set(corrected[:k])
    shuffle, rank = [], []
    for first in range(0, len(wide), 16):
        segment = by_wide[first:first + 16]
        count = len(targets.intersection(segment))
        offset = oracle_offset(ids, first // 16)
        sources = segment[-offset:] + segment[:-offset]
        assert set(sources) == set(segment)
        assert all(i != j for i, j in zip(segment, sources))
        scores = {i: wide[i] - penalty[j] for i, j in zip(segment, sources)}
        shuffle.extend(sorted(scores, key=lambda i: (-scores[i], i))[:count])
        rank.extend(segment[:count])
    return torch.tensor(sorted(shuffle)), torch.tensor(sorted(rank))


class NormalCalibrationTests(unittest.TestCase):
    ids = ("support-4", "support-2")

    @staticmethod
    def prepare(values):
        return routing.prepare(values, relations=False)

    def setUp(self):
        rng = torch.Generator().manual_seed(380)
        self.query = torch.randn(32, 4, 9, generator=rng).bfloat16()
        self.refs = [torch.randn(cells, 4, 9, generator=rng).bfloat16() for cells in (5, 7)]
        self.q = self.prepare(self.query)
        self.r = [self.prepare(ref) for ref in self.refs]

    def test_matches_independent_loop_and_wide(self):
        expected_wide, expected_penalty = calibration_oracle(self.query, self.refs)
        with torch.autocast("cpu", dtype=torch.bfloat16):
            actual = r5.details(self.q, self.r)
        torch.testing.assert_close(actual.wide, routing.score(self.q, self.r, "wide"), atol=0, rtol=0)
        torch.testing.assert_close(actual.wide, expected_wide)
        torch.testing.assert_close(actual.penalty, expected_penalty)
        torch.testing.assert_close(actual.corrected, expected_wide - expected_penalty)
        self.assertEqual(actual.corrected.dtype, torch.float32)
        self.assertEqual(actual.corrected.shape, (32,))

    def test_reference_tie_averages_penalty_with_first_nearest(self):
        e1, e2, e3 = torch.eye(3)
        query = self.prepare(e1.repeat(16, 4, 1))
        a = self.prepare(torch.stack([e2, e3, e2, e3]).unsqueeze(0))
        b = self.prepare(e3.repeat(1, 4, 1))
        actual = r5.details(query, [a, b])
        torch.testing.assert_close(actual.wide, torch.ones(16))
        torch.testing.assert_close(actual.penalty, torch.full((16,), 0.5))
        torch.testing.assert_close(actual.corrected, torch.full((16,), 0.5))
        torch.testing.assert_close(actual.penalty, r5.details(query, [b, a]).penalty)

    def test_first_worst_subpatch_and_signed_correction(self):
        e1, e2 = torch.eye(2)
        a = self.prepare(torch.stack([e1, e2, e1, e2]).unsqueeze(0))
        b = self.prepare(e2.repeat(1, 4, 1))
        first = self.prepare(torch.stack([-e2, -e1, e1, e2]).repeat(16, 1, 1))
        second = self.prepare(torch.stack([-e1, -e2, e1, e2]).repeat(16, 1, 1))
        torch.testing.assert_close(r5.details(first, [a, b]).penalty, torch.ones(16))
        torch.testing.assert_close(r5.details(second, [a, b]).penalty, torch.zeros(16))

        all_e1 = self.prepare(e1.repeat(16, 4, 1))
        normal_e1 = self.prepare(e1.repeat(1, 4, 1))
        torch.testing.assert_close(r5.details(all_e1, [normal_e1, b]).corrected, -torch.ones(16))

    def test_swap_and_repeated_references(self):
        for mode in ("r5", "r5_shuffle", "r5_rank"):
            with self.subTest(mode=mode):
                a = r5.score(self.q, self.r, self.ids, mode, 11)
                b = r5.score(self.q, self.r[::-1], self.ids[::-1], mode, 11)
                torch.testing.assert_close(a, b)
        wide = routing.score(self.q, self.r[:1], "wide")
        repeated = r5.details(self.q, self.r[:1] * 2)
        torch.testing.assert_close(repeated.penalty, torch.zeros_like(wide), rtol=0, atol=2e-7)
        torch.testing.assert_close(repeated.corrected, wide)
        for mode in ("r5", "r5_shuffle", "r5_rank"):
            scores = r5.score(self.q, self.r[:1] * 2, ("same", "same"), mode, 11)
            torch.testing.assert_close(routing.select(scores, 11), routing.select(wide, 11))

    def test_segment_matching_and_cpu_determinism(self):
        rng = torch.Generator().manual_seed(412)
        wide = torch.arange(64).div(8)[torch.randperm(64, generator=rng)].floor()
        penalty = torch.randint(0, 6, (64,), generator=rng).float()
        state = torch.random.get_rng_state().clone()
        for k in (1, 20, 33, len(wide)):
            with self.subTest(k=k):
                actual = r5.controls(wide, penalty, self.ids, k)
                replay = r5.controls(wide, penalty, self.ids[::-1], k)
                expected = control_oracle(wide.tolist(), penalty.tolist(), self.ids, k)
                real = set(routing.select(wide - penalty, k).tolist())
                for scores, again, indices in zip(actual, replay, expected):
                    torch.testing.assert_close(scores, again, atol=0, rtol=0)
                    self.assertEqual(scores.dtype, torch.float32)
                    self.assertEqual(scores.count_nonzero().item(), k)
                    torch.testing.assert_close(routing.select(scores, k), indices)
                    for segment in wide.argsort(descending=True, stable=True).split(16):
                        self.assertEqual(int(scores[segment].sum()), len(real.intersection(segment.tolist())))
        torch.testing.assert_close(torch.random.get_rng_state(), state)
        offsets = r5._shuffle_offsets(tuple(sorted(self.ids)), 4)
        self.assertEqual(offsets, [oracle_offset(self.ids, i) for i in range(4)])
        for offset in offsets:
            self.assertTrue(all(i != (i - offset) % 16 for i in range(16)))

    def test_shuffled_ties_use_global_raster_order(self):
        wide = torch.arange(32, dtype=torch.float32)
        penalty = torch.empty_like(wide)
        segments = wide.argsort(descending=True).view(-1, 16)
        for i, segment in enumerate(segments):
            penalty[segment.roll(oracle_offset(self.ids, i))] = wide[segment]
        k = 8
        reference = set(routing.select(wide - penalty, k).tolist())
        expected = []
        for segment in segments.tolist():
            count = len(reference.intersection(segment))
            expected.extend(sorted(segment)[:count])
        self.assertTrue(0 < len(reference.intersection(segments[0].tolist())) < 16)
        actual = r5.controls(wide, penalty, self.ids, k)
        self.assertEqual(routing.select(actual.shuffle, k).tolist(), sorted(expected))

    def test_score_controls_replay_details(self):
        actual = r5.details(self.q, self.r)
        controls = r5.controls(actual.wide, actual.penalty, self.ids, 11)
        for mode, expected in zip(("r5", "r5_shuffle", "r5_rank"), (actual.corrected, *controls)):
            with self.subTest(mode=mode):
                result = r5.score(self.q, self.r, self.ids, mode, 11)
                torch.testing.assert_close(result, expected, rtol=0, atol=0)

    def test_invalid_inputs(self):
        cases = (
            ("exactly two", lambda: r5.details(self.q, self.r[:1])),
            ("exactly two", lambda: r5.details(self.q, self.r + self.r[:1])),
            ("multiple of 16", lambda: r5.details(self.prepare(self.query[:15]), self.r)),
            ("widths and devices", lambda: r5.details(self.q, [self.r[0], self.prepare(self.refs[1][..., :3])])),
            ("unknown R5 mode", lambda: r5.score(self.q, self.r, self.ids, "wide", 11)),
            ("identifiers", lambda: r5.score(self.q, self.r, ("id", 2), "r5", 11)),
            ("identifiers", lambda: r5.controls(torch.ones(16), torch.ones(16), "ab", 3)),
            ("1 <= k", lambda: r5.score(self.q, self.r, self.ids, "r5", 0)),
            ("1 <= k", lambda: r5.controls(torch.ones(16), torch.ones(16), self.ids, 17)),
            ("matching one-dimensional", lambda: r5.controls(torch.ones(16), torch.ones(32), self.ids, 3)),
            ("matching one-dimensional", lambda: r5.controls(torch.ones(16, 1), torch.ones(16, 1), self.ids, 3)),
            ("multiple of 16", lambda: r5.controls(torch.empty(0), torch.empty(0), self.ids, 1)),
        )
        for message, call in cases:
            with self.subTest(message=message):
                with self.assertRaisesRegex(ValueError, message):
                    call()
