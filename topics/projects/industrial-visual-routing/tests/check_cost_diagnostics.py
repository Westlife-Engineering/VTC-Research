"""CPU-only unit tests for the exploratory cost diagnostics."""

import unittest
from sensitivity import term, paired, front_matrix


def request(n, ms, rate, overhead=2):
    return dict(nt=n, ttft=ms, e2e=ms + (n - 1) * rate + overhead, tpot=rate if n > 1 else None)


class Costs(unittest.TestCase):
    def test_order(self):
        a = request(7, 300, 20)
        b = request(5, 245, 30, 4)
        self.assertEqual(term(a, b), (-55, -50, 50, 0, 2, -53))
        self.assertEqual(term(b, a), tuple(-t for t in term(a, b)))
        single = request(1, 240, 0)
        self.assertEqual(term(single, b), (5, 0, 0, 120, 2, 127))
        self.assertEqual(term(single, single), (0, 0, 0, 0, 0, 0))

    def test_matched_ids(self):
        data = []
        cohort = {}
        for i in range(8):
            ref = request(3, 130, 10)
            c = request(3, 110, 10)
            # Mean difference is -20 for seven, -40 for one. Identical times
            # can correspond to different tokens and equal decoded lengths.
            if i == 0:
                c = request(1, 110, 0)
            for h in (0, 1):
                for j, (arm, out) in enumerate([("D", ref), ("V", c)]):
                    data.append(
                        dict(
                            **out,
                            id=str(i),
                            source="TRODO",
                            arm=arm,
                            phase=h,
                            warm=False,
                            fixed=0,
                            order=j ^ h,
                            iteration=i if not h else 7 - i,
                            gpu="cpu-fixture",
                            pid=1,
                            generated_ids=[1 if i % 2 else j] * out["nt"],
                        )
                    )
            cohort[str(i)] = {"D": dict(source="TRODO", category="analog" if i % 2 else "digital")}
        meta = dict(
            shorter=2,
            longer=0,
            scale="7B",
            task="reading",
            scope="pooled",
            tag="fixture",
            job="mock",
            card=0,
            e2e_ratio=132 / 152,
        )
        result = paired(list(reversed(data)), "V", cohort, meta)
        self.assertEqual((result["equal_ids"], result["same_generated_ids"]), (7, 4))
        self.assertEqual(result["total_value"], -22.5)
        self.assertEqual(result["unmatched_value"], -2.5)
        with self.assertRaises(AssertionError):
            paired(data + [data[0]], "V", cohort, meta)

    def test_dominated(self):
        pts = [
            dict(
                arm=a,
                score=0.8 if a != "C" else 0.75,
                recall=r,
                fpr=f,
                peak=1,
                ttft=t,
                ttft_reverse=u,
                decision=t,
                e2e=t,
            )
            for a, r, f, t, u in [
                ("D", 0.5, 0.04, 1, 1),
                ("U", 0.5, 0.04, 1, 1),
                ("C", 0.8, 0.04, 1.01, 0.75),
                ("A", 0.5, 0.08, 1.02, 1.2),
            ]
        ]
        self.assertEqual(front_matrix(pts, "joint"), ["D", "U"])
        self.assertEqual(front_matrix(pts, "ttft", "_reverse"), ["D", "U", "C"])
        self.assertEqual(front_matrix(pts, "decision", alarms=True), ["D", "U", "C"])


if __name__ == "__main__":
    unittest.main()
