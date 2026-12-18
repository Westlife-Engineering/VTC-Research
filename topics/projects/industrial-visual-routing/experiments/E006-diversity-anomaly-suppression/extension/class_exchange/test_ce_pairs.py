import unittest

import numpy as np

from ce_pairs import CLASS_RULES, RULES, STRICT_STREAM, assignments
from tx_pairs import assignments as p28d_assignments


def rows_for(products):
    return [dict(category=product, group_id=f"img{index:03d}")
            for index, product in enumerate(products)]


def scalar_pairings(anchors, candidates, risk, wanted=None):
    """Reference greedy traversal for one draw with an optional target class."""
    pairs = []
    for ordering in ("near", "far", "random"):
        available = list(candidates)
        route = []
        for i, anchor in enumerate(anchors):
            eligible = available if wanted is None else [
                item for item in available if wanted[0][item] == wanted[1][i]
            ]
            gap = lambda item: abs(risk[anchor] - risk[item])
            if ordering == "near":
                choice = min(eligible, key=gap)
            elif ordering == "far":
                choice = max(eligible, key=gap)
            else:
                choice = eligible[0]
            route.append((anchor, choice, gap(choice), len(eligible)))
            available.remove(choice)
        pairs.append(route)
    return pairs


class TestClassExchange(unittest.TestCase):
    def check_scalar(self, outcome, actual, draw, paired, prefixes, first_dose=0):
        routes, diag = outcome
        for strategy, records in enumerate(paired):
            for dose, length in enumerate(prefixes, start=first_dose):
                expected = actual.copy()
                diagnostics = [[], [], []]
                for record, random_record in zip(records[:length], paired[2][:length]):
                    anchor, chosen, distance, choices = record
                    expected[[anchor, chosen]] ^= True
                    diagnostics[0].append(distance)
                    diagnostics[1].append(choices)
                    diagnostics[2].append(chosen == random_record[1])
                np.testing.assert_array_equal(routes[strategy, dose, draw], expected)
                self.assertEqual(diag["changed"][strategy, dose, draw], 2 * length)
                for key, values in zip(("distance", "choices", "same"), diagnostics):
                    self.assertEqual(diag[key][strategy, dose, draw], np.mean(values) if values else 0)

    def test_free_replays_p28d_and_target_matches_random_composition(self):
        rng = np.random.default_rng(27)
        order = rng.permutation(97)
        rows = rows_for(["a"] * 40 + ["b"] * 57)
        rows = [rows[i] for i in order]
        h = rng.random(len(order)) < .91
        actual = h & (rng.random(len(order)) < .48)
        risk = rng.integers(0, 10, len(order)).astype(float)
        risk[~h] = np.nan
        labels = rng.integers(0, 3, len(order), dtype=np.uint8)
        g = rng.integers(0, 11, len(order))
        ranks = np.searchsorted(np.sort(g[h]), g)
        for level in range(8):
            with self.subTest(level=level):
                extra = None if level == 0 else ranks if level == 7 else ranks * (1 << level) // h.sum()
                seed = np.random.SeedSequence(42, spawn_key=(1855, 2, 1, level))
                args = (rows, h, actual, risk)
                routes, diag, _ = p28d_assignments(*args, 11, seed, extra)
                result = assignments(*args, labels, 11, seed, extra)
                self.assertEqual(tuple(result), RULES)
                np.testing.assert_array_equal(result["free"][0], routes)
                for key in ("changed", "distance"):
                    np.testing.assert_array_equal(result["free"][1][key], diag[key])
                target, target_diag = result["target"]
                np.testing.assert_array_equal(target[2], routes[2])
                np.testing.assert_array_equal(target_diag["distance"][2], diag["distance"][2])
                np.testing.assert_array_equal(target_diag["changed"], diag["changed"])
                product = np.array([row["category"] for row in rows])
                levels = np.zeros(h.shape, dtype=int) if extra is None else extra
                for p in np.unique(product):
                    for q in np.unique(levels[h]):
                        for label in range(3):
                            take = h & (product == p) & (levels == q) & (labels == label)
                            composition = target[..., take].sum(axis=-1)
                            np.testing.assert_array_equal(
                                composition, np.broadcast_to(composition[2], composition.shape)
                            )

    def test_free_and_target_diagnostics_against_scalar(self):
        rows = rows_for(["x"] * 14)
        h = np.ones(14, dtype=bool)
        actual = np.arange(14) < 5
        risk = np.array([2, 2, 4, 5, 0, 1, 3, 5, 4, 5, 0, 3, 6, 6], dtype=float)
        labels = np.array([0, 2, 0, 0, 1, 1, 1, 2, 0, 1, 0, 1, 2, 0])
        seed = np.random.SeedSequence(42, spawn_key=(1855, 2, 1, 0))
        draws = 19
        result = assignments(rows, h, actual, risk, labels, draws, seed)
        rng = np.random.default_rng(seed)
        anchors = rng.permuted(np.tile(np.arange(5), (draws, 1)), axis=1)
        candidates = rng.permuted(np.tile(np.arange(5, 14), (draws, 1)), axis=1)
        for draw, (a, c) in enumerate(zip(anchors, candidates)):
            self.check_scalar(result["free"], actual, draw, scalar_pairings(a, c, risk), [1, 2, 3, 5])
            targeted = scalar_pairings(a, c, risk, (labels, labels[c[:5]]))
            self.check_scalar(result["target"], actual, draw, targeted, [1, 2, 3, 5])

    def test_strict_unions_keep_exact_class_counts_and_same_volume_anchors(self):
        lower = np.repeat([0, 1, 2], [5, 11, 2])
        upper = np.repeat([0, 1, 2], [5, 3, 14])
        labels = np.tile(np.concatenate((lower, upper)), 4)
        actual = np.tile(np.arange(lower.size + upper.size) >= lower.size, 4)
        rows = rows_for(np.repeat(["x", "y"], labels.size // 2))
        h = np.ones(len(rows), dtype=bool)
        risk = (np.arange(len(rows)) % 17).astype(float)
        extra = np.repeat([0, 1, 0, 1], len(lower) + len(upper))
        seed = np.random.SeedSequence(42, spawn_key=(1855, 2, 1, 7), pool_size=8)
        result = assignments(rows, h, actual, risk, labels, 19, seed, extra)
        again = assignments(rows, h, actual, risk, labels, 19, seed, extra)
        self.assertEqual(seed.n_children_spawned, 0)
        for rule, (routes, diag) in result.items():
            np.testing.assert_array_equal(routes, again[rule][0])
            changed = routes != actual
            self.assertFalse(np.any(changed[:, :-1] & ~changed[:, 1:]))
            np.testing.assert_array_equal(changed.sum(axis=-1), diag["changed"])
            np.testing.assert_array_equal(routes.sum(axis=-1), int(actual.sum()))
            for key, values in diag.items():
                np.testing.assert_array_equal(values, again[rule][1][key])
            np.testing.assert_array_equal(diag["same"][2], 1)
        for label, rule in enumerate(("normal", "micro", "other")):
            selected_only = result[rule][0]
            unaffected = selected_only[..., labels != label]
            np.testing.assert_array_equal(unaffected, np.broadcast_to(actual[labels != label], unaffected.shape))
            np.testing.assert_array_equal(selected_only[..., labels == label].sum(-1),
                                          int(actual[labels == label].sum()))
        normal, micro, other, positive, strict, relaxed = [
            result[rule][0] != actual for rule in ("normal", "micro", "other", "positive", "all", "same_volume")
        ]
        np.testing.assert_array_equal(positive, micro | other)
        np.testing.assert_array_equal(strict, normal | micro | other)
        np.testing.assert_array_equal(result["all"][1]["changed"], result["same_volume"][1]["changed"])
        for start in range(0, len(rows), len(lower) + len(upper)):
            take = slice(start, start + len(lower) + len(upper))
            np.testing.assert_array_equal(strict[..., take].sum(-1), relaxed[..., take].sum(-1))
            np.testing.assert_array_equal(result["same_volume"][0][..., take].sum(-1), len(upper))
            anchor = (((labels == 0) | (labels == 2)) & ~actual) | ((labels == 1) & actual)
            in_stratum = np.zeros_like(h)
            in_stratum[take] = True
            at = anchor & in_stratum
            np.testing.assert_array_equal(strict[..., at], relaxed[..., at])
        self.assertTrue(np.any(strict != relaxed))

    def test_strict_and_relaxed_diagnostics_against_scalar(self):
        y = np.array([0, 0, 0, 1, 1, 1, 1, 1, 2, 0, 0, 0, 0, 1, 1, 2, 2, 2, 2])
        actual = np.arange(len(y)) >= 9
        risk = (np.arange(len(y)) % 4).astype(float)
        h = np.ones(len(y), dtype=bool)
        seed = np.random.SeedSequence(42, spawn_key=(1855, 2, 1, 0))
        draws = 9
        result = assignments(rows_for(["x"] * len(y)), h, actual, risk, y, draws, seed)
        anchors = ([0, 1, 2, 8], [13, 14])
        candidates = ([9, 10, 11, 12, 15, 16, 17, 18], [3, 4, 5, 6, 7])
        counts = ((2, 2, 3, 4), (1, 1, 1, 2))
        streams = [np.random.default_rng(np.random.SeedSequence(
            42, spawn_key=(*seed.spawn_key, STRICT_STREAM, direction)
        )) for direction in (0, 1)]
        orders = [
            (rng.permuted(np.tile(a, (draws, 1)), axis=1),
             rng.permuted(np.tile(c, (draws, 1)), axis=1))
            for rng, a, c in zip(streams, anchors, candidates)
        ]
        for draw in range(draws):
            by_dose = {rule: [[[] for _ in range(3)] for _ in range(4)] for rule in RULES[2:]}
            for side, (aa, cc) in enumerate(orders):
                aa, cc = aa[draw], cc[draw]
                # The L-anchored class 2 enters dose 0, as does the first class 0 anchor.
                dose_by_class = {0: iter((0, 2, 3)), 1: iter((0, 3)), 2: iter((0,))}
                first_dose = {anchor: next(dose_by_class[y[anchor]]) for anchor in aa}
                scheduled = sorted(aa, key=first_dose.__getitem__)
                paired = scalar_pairings(scheduled, cc, risk)
                for dose, count in enumerate(counts[side]):
                    for strategy in range(3):
                        by_dose["same_volume"][dose][strategy].extend(paired[strategy][:count])
                for label in set(y[aa]):
                    class_anchors = aa[y[aa] == label]
                    class_candidates = cc[y[cc] == label]
                    paired = scalar_pairings(class_anchors, class_candidates, risk)
                    rules = [CLASS_RULES[label], "all"]
                    if label:
                        rules.append("positive")
                    for dose in range(4):
                        count = sum(first_dose[anchor] <= dose for anchor in class_anchors)
                        for rule in rules:
                            for strategy in range(3):
                                by_dose[rule][dose][strategy].extend(paired[strategy][:count])
            for rule, doses in by_dose.items():
                for dose, paired in enumerate(doses):
                    self.check_scalar(result[rule], actual, draw, paired, [len(paired[0])], dose)

    def test_ties_one_sided_bins_and_empty_h(self):
        rows = rows_for(["x"] * 10)
        labels = np.array([0, 0, 0, 0, 0, 0, 0, 1, 2, 1])
        h = np.arange(10) < 9
        actual = h & (np.arange(10) >= 4)
        risk = np.where(h, 0., np.nan)
        extra = np.array([0, 0, 0, 0, 0, 0, 0, 1, 2, 1])
        seed = np.random.SeedSequence(0)
        result = assignments(rows, h, actual, risk, labels, 5, seed, extra)
        for rule, (routes, diag) in result.items():
            np.testing.assert_array_equal(routes[0], routes[1])
            np.testing.assert_array_equal(routes[0], routes[2])
            np.testing.assert_array_equal(routes[..., 7:], np.broadcast_to(actual[7:], routes[..., 7:].shape))
            np.testing.assert_array_equal(diag["distance"], 0)
            np.testing.assert_array_equal(diag["same"], (diag["changed"] > 0).astype(float))
        for name in ("micro", "other", "positive"):
            routes, diag = result[name]
            np.testing.assert_array_equal(routes, np.broadcast_to(actual, routes.shape))
            for values in diag.values():
                np.testing.assert_array_equal(values, 0)
        result = assignments(rows, ~np.ones_like(h), ~np.ones_like(actual), risk, labels, 1, seed)
        for routes, diag in result.values():
            self.assertFalse(routes.any())
            for values in diag.values():
                self.assertFalse(values.any())

    def test_invalid_labels_and_non_single_image_groups(self):
        rows = rows_for(["x"] * 2)
        h = np.ones(2, dtype=bool)
        actual = np.array([True, False])
        risk = np.array([1., 2.])
        seed = np.random.SeedSequence(4)
        for labels in (np.array([1., 2.]), np.array([0, 3]), np.array([-1, 0]), np.array([[0, 1]])):
            with self.subTest(labels=labels), self.assertRaisesRegex(ValueError, "Labels"):
                assignments(rows, h, actual, risk, labels, 1, seed)
        with self.assertRaisesRegex(ValueError, "one H image"):
            assignments([rows[0], rows[0]], h, actual, risk, np.array([0, 1]), 1, seed)


if __name__ == "__main__":
    unittest.main()
