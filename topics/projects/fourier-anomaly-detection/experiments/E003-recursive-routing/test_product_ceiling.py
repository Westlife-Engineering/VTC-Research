"""D135. Synthetic products, including a direct rate-based powerset oracle."""
from fractions import Fraction
from itertools import combinations
import json
import unittest

import product_ceiling as pc


def row(name, counts, r, x, p=None, ds="D"):
    result = dict(dataset=ds, product=name)
    result.update(zip(("positive", "normal", "tiny", "timed"), counts, strict=True))
    for arm, scores in (("r", r), ("x", x), ("p", p if p is not None else r)):
        result.update(zip((arm+"_"+k for k in ("tp", "tiny_tp", "fp")), scores, strict=True))
    return result


def select(out, table, rule="guard", **where):
    hit, = (r for r in out[table] if r["rule"] == rule and all(r[k] == v for k, v in where.items()))
    return hit


def direct(rows, rule):
    """Independently assign each product, then compare rational rates to each reference."""
    def alarm(r, arm):
        return tuple(r[arm+"_"+field] for field in ("tp", "tiny_tp", "fp"))

    def total(triples):
        return tuple(map(sum, zip(*triples)))

    names = sorted(r["product"] for r in rows)
    den = [sum(r[k] for r in rows) for k in ("positive", "tiny", "normal")]
    outcomes = []
    for count in range(len(rows)+1):
        for chosen in combinations(names, count):
            triplet = total([alarm(r, "x" if r["product"] in chosen else "r") for r in rows])
            if rule == "local":
                good = all(r["x_tp"] >= r["r_tp"] and r["x_tiny_tp"] >= r["r_tiny_tp"]
                           and r["x_fp"] <= r["r_fp"] for r in rows if r["product"] in chosen)
            else:
                good = True
                for arm in (("r", "p") if rule == "guard" else ("r",)):
                    ref = total([alarm(r, arm) for r in rows])
                    for j, n in enumerate(den):
                        if n:
                            gap = Fraction(triplet[j], n)-Fraction(ref[j], n)
                            loss = gap if j == 2 else -gap
                            good &= loss <= Fraction((2, 2, 1)[j] if rule == "guard" else 0, 100)
            saved = [r for r in rows if r["product"] in chosen]
            outcomes.append(dict(names=chosen, valid=good, mask=sum(2**names.index(p) for p in chosen),
                                 A=sum(r["positive"]+r["normal"] for r in saved),
                                 timed=sum(r["timed"] for r in saved), quality=triplet))
    return outcomes


class ProductCeiling(unittest.TestCase):
    def test_two_distinct_optima(self):
        rows = [row("z", (40, 55, 40, 80), (20, 20, 0), (18, 18, 0)),
                row("a", (60, 105, 60, 20), (20, 20, 0), (18, 18, 0))]
        out = pc.analyze(rows)
        s = select(out, "summary")
        self.assertEqual((s["min_tp"], s["min_tiny_tp"], s["max_fp"]), (38, 38, 1))
        self.assertEqual((s["feasible"], s["total"], s["quarter"], s["half"]), (3, 4, 1, 1))
        for obj, expected in zip(pc.OBJECTIVES, ((1, 165, 20), (2, 95, 80), (2, 95, 80)), strict=True):
            r = select(out, "witness", objective=obj)
            self.assertEqual((r["mask"], r["saved_A"], r["saved_timed"]), expected)
        self.assertEqual(select(out, "witness", objective="max_A")["names"], '["a"]')
        self.assertEqual(select(out, "frequency", product="a")["frequency"], 1/3)
        self.assertEqual(select(out, "frequency", product="a")["best_A_frequency"], 1.)
        self.assertEqual(select(out, "frequency", product="z")["best_A_frequency"], 0.)
        for rule in ("exact", "local"):
            r = select(out, "witness", rule, objective="max_A_quarter")
            self.assertEqual((r["feasible"], r["total"], r["mask"], r["saved_A"]), (0, 2, None, None))
            self.assertEqual(select(out, "witness", rule, objective="max_A")["mask"], 0)

    def test_individual_floors_and_both_references(self):
        # Two lost tiny positives exceed 2% of 99. One extra FP exceeds 1% of 99.
        for x in ((80, 78, 0), (80, 80, 1), (78, 78, 0)):
            out = pc.analyze([row("a", (110, 99, 99, 10), (80, 80, 0), x)])
            self.assertEqual(select(out, "summary")["feasible"], 1)
        # All-positive recall loss alone rejects the sole change.
        out = pc.analyze([row("a", (99, 100, 30, 10), (80, 25, 0), (78, 25, 1))])
        self.assertEqual(select(out, "summary")["feasible"], 1)
        # Both the original and changed arm miss the stricter of the two reference lines.
        out = pc.analyze([row("a", (100, 100, 50, 8), (20, 15, 4), (25, 15, 4), (23, 15, 2))])
        self.assertEqual(select(out, "summary")["feasible"], 0)
        self.assertIsNone(select(out, "witness", objective="max_A")["names"])
        self.assertIsNone(select(out, "frequency", product="a")["frequency"])
        self.assertEqual(select(out, "summary", "exact")["feasible"], 2)

    def test_compensation_and_empty_denominators(self):
        rows = [row("a", (20, 0, 0, 0), (10, 0, 0), (9, 0, 0)),
                row("b", (20, 0, 0, 0), (10, 0, 0), (11, 0, 0))]
        out = pc.analyze(rows)
        exact = select(out, "witness", "exact", objective="max_A")
        self.assertEqual((exact["mask"], exact["recall"], exact["tiny_recall"], exact["fpr"]), (3, .5, None, None))
        self.assertEqual(select(out, "witness", "local", objective="max_A")["mask"], 2)
        self.assertIsNone(select(out, "summary")["quarter"])
        self.assertIsNone(select(out, "witness", objective="max_A_quarter")["feasible"])
        self.assertIsNone(exact["saved_timed_fraction"])

    def test_ties_and_integer_boundaries(self):
        # The two single changes fit exactly one tiny loss. Both together cost two.
        for timed, other, mask in ((25, (20, 9, 0), 2), (50, (20, 9, 0), 1),
                                    (50, (21, 9, 0), 2), (50, (20, 9, 1), 1)):
            out = pc.analyze([row("b", (50, 50, 25, 100-timed), (20, 10, 0), other),
                              row("a", (50, 50, 25, timed), (20, 10, 0), (20, 9, 0))])
            s = select(out, "summary")
            self.assertEqual((s["quarter"], s["half"], s["best_A_count"]), (2, int(timed < 50), 2))
            self.assertEqual(select(out, "witness", objective="max_A")["mask"], mask)
            self.assertEqual(select(out, "frequency", product="a")["best_A_frequency"], .5)
        # Both spend the full FP tolerance, so prefer the single change
        # retaining one more tiny positive even if it loses an extra TP.
        out = pc.analyze([row("a", (50, 50, 25, 50), (20, 10, 0), (21, 9, 1)),
                          row("b", (50, 50, 25, 50), (20, 10, 0), (19, 10, 1))])
        self.assertEqual(select(out, "witness", objective="max_timed")["mask"], 2)

    def test_powerset_crosscheck_by_dataset(self):
        rows = [row("z", (52, 41, 21, 30), (35, 15, 3), (34, 14, 4), (36, 16, 2)),
                row("a,b", (30, 31, 8, 25), (20, 4, 2), (22, 6, 1)),
                row("d", (26, 12, 8, 20), (18, 5, 0), (19, 4, 2)),
                row("b", (15, 19, 4, 15), (11, 2, 2), (8, 1, 3)),
                row("e", (11, 11, 9, 10), (9, 8, 1), (6, 5, 0))]
        both = rows + [dict(r, dataset="Y") for r in rows[:3]]
        out = pc.analyze(both)
        self.assertEqual(out, pc.analyze(both[::-1]))
        self.assertEqual(tuple(out), pc.TABLES)
        json.dumps(out, allow_nan=False)
        for records in out.values():
            self.assertTrue(all(list(r) == list(records[0]) for r in records))
        for ds in ("D", "Y"):
            subset = [r for r in both if r["dataset"] == ds]
            timed = sum(r["timed"] for r in subset)
            for rule in pc.RULES:
                all_ = direct(subset, rule)
                good = [p for p in all_ if p["valid"]]
                s = select(out, "summary", rule, dataset=ds)
                self.assertEqual((s["total"], s["feasible"]), (len(all_), len(good)))
                for k in range(len(subset)+1):
                    q = select(out, "by_k", rule, dataset=ds, k=k)
                    matches = [p for p in good if len(p["names"]) == k]
                    self.assertEqual(q["feasible"], len(matches))
                    self.assertEqual(q["fraction"], len(matches)/sum(len(p["names"]) == k for p in all_))
                for r in subset:
                    f = select(out, "frequency", rule, dataset=ds, product=r["product"])
                    self.assertEqual(f["included"], sum(r["product"] in p["names"] for p in good))
                for obj in pc.OBJECTIVES:
                    pool = [p for p in good if obj != "max_A_quarter" or Fraction(p["timed"], timed) >= Fraction(1,4)]
                    w = select(out, "witness", rule, dataset=ds, objective=obj)
                    self.assertEqual(w["feasible"], len(pool))
                    if not pool:
                        self.assertIsNone(w["mask"])
                        continue
                    first, second = ("timed", "A") if obj == "max_timed" else ("A", "timed")
                    expected = min(pool, key=lambda p: (-p[first], -p[second], -p["quality"][1],
                                                         -p["quality"][0], p["quality"][2], p["mask"]))
                    self.assertEqual(tuple(json.loads(w["names"])), expected["names"])
                    self.assertEqual((w["tp"], w["tiny_tp"], w["fp"]), expected["quality"])
                    self.assertEqual((w["saved_A"], w["saved_timed"]), (expected["A"], expected["timed"]))

    def test_rejections_and_stop(self):
        base = row("p", (20, 10, 3, 10), (12, 2, 0), (10, 2, 1))
        for rows in ([], [base, base], [dict(base, p_fp=-1)], [dict(base, timed=31)],
                     [dict(base, tiny=True)], [dict(base, x_tp=20)], [dict(base, r_tp=10.)]):
            with self.assertRaises(ValueError):
                pc.analyze(rows)

        def stop():
            raise InterruptedError
        with self.assertRaises(InterruptedError):
            pc.analyze([base], stop)


if __name__ == "__main__":
    unittest.main()
