"""Check timing sequences independently, without CUDA calls."""

from shared.specs import *
from measure import schedule
from dispatch import paired
from choose import choose
from collections import Counter, defaultdict
import unittest


class TestClock(unittest.TestCase):
    def setUp(self):
        self.table = load(R / "inputs/timing.json")

    def test_order(self):
        for task in ["reading", "defect"]:
            for suite in ["main", "segments"]:
                job = paired(0, "C", task, suite, self.table)
                plan = list(schedule(job, self.table))
                assert len(plan) == job["predictions"] == (1880 if suite == "main" else 220)
                seen = defaultdict(list)
                for typ, im, phase, j, k, warm, fixed, arm in plan:
                    assert typ == task and arm in {"C", "D"}
                    assert (
                        im
                        in self.table["real"][task]["fixed" if fixed else "warm" if warm else "timed"]
                    )
                    seen[warm, fixed, phase].append((im["id"], arm, j, k))
                for (warm, fixed, phase), items in seen.items():
                    count = (20 if fixed else 10) if warm else 100
                    assert len(items) == count * 2
                    for x, y in zip(items[::2], items[1::2], strict=True):
                        assert (
                            x[0] == y[0] and x[2] == y[2] and x[1] != y[1] and x[3] == 0 and y[3] == 1
                        )
                    assert Counter(v[1] for v in items[::2]) == {"D": count // 2, "C": count // 2}
                    if suite == "segments" or phase:
                        continue
                    other = seen[warm, fixed, 1]
                    if fixed:
                        assert all(
                            x[0] == y[0] and x[1] != y[1] and x[2] == y[2]
                            for x, y in zip(items, other, strict=True)
                        )
                    else:
                        assert len({x[0] for x in items}) == count
                        assert [(x[0], x[1]) for x in items] == [(x[0], x[1]) for x in other[::-1]]

    def test_group(self):
        observed = set()
        labels = [zlabel(x) for x in SIZES] + ["V", "Q", "C"]
        for g in range(8):
            job = dict(cohort="iso", labels=labels, group=g)
            plan = list(schedule(job, self.table))
            assert len(plan) == 340
            p = defaultdict(list)
            for typ, it, phase, j, k, warm, fixed, arm in plan:
                assert fixed == 0 and warm == (phase < 0)
                p[phase].append((typ, it["group"], arm))
            assert p[0] == p[1][::-1]
            assert len(set(p[0])) == len(p[0]) == 120
            assert not observed.intersection(p[0])
            observed.update(p[0])
        assert len(observed) == 960
        assert len({v[1] for v in observed}) == 96

    def test_select(self):
        values = {zlabel(n): n for n in SIZES}
        for ms, wanted in [(342, [308, 392]), (606, [616]), (704, [672]), (780, [616, 672])]:
            select, err, code = choose(dict(values, C=ms), "C")
            assert select == wanted and all(math.isfinite(v) for v in err.values())


if __name__ == "__main__":
    unittest.main()
