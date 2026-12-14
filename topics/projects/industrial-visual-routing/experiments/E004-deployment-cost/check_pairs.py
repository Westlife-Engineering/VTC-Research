"""CPU tests of formal order, pairing, sensitivity and tamper detection. No real estimates."""

import unittest, copy
from timing_results import *
from retest import subset
from dispatch import paired


class TestFormal(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cohort = frozen_cohort()
        cls.table = load(SAMPLE)
        cls.refs = {
            "cases": {
                x["id"]: {"D": x}
                for group in cls.cohort.values()
                for x in group["timed"] + group["warm"]
            }
        }

    @staticmethod
    def request(job, item, p, j, k, l, warm):
        n = p["fixed"]
        dense = l == "D"
        factor = 1 if dense else 0.75
        # Synthetic constant effect, with small deterministic heterogeneity.
        x = (100 + j) * factor
        return dict(
            task=job["task"],
            job=job["name"],
            id=item["id"],
            sha=item["sha"],
            source=item["source"],
            arm=l,
            phase=p["phase"],
            fixed=n,
            iteration=j,
            warm=warm,
            order=k,
            nt=n or 3,
            empty=False,
            stop="fixed" if n else "eos",
            decision=x + 1,
            ttft=x,
            e2e=x * 2,
            tpot=x / 10 if n != 1 else None,
            peak=200 if dense else 150,
            reserved=250,
            nvml=260,
            cache_prompt=100,
            cache_final=105,
        )

    def generated(self, t):
        from measure import schedule

        return [
            self.request(t, im, dict(fixed=n, phase=z), j, k, l, warm)
            for _, im, z, j, k, warm, n, l in schedule(t, self.table)
        ]

    def test_fresh_pair(self):
        for part in ("defect", "reading"):
            for suite in ("main", "segments"):
                t = paired(7, "Q", part, suite, self.table)
                seq = self.generated(t)
                verify_order(t, seq, suite, self.cohort)
                seq[1], seq[0] = seq[0], seq[1]
                with self.assertRaises(AssertionError):
                    verify_order(t, seq, suite, self.cohort)
                if suite == "main":
                    for ns in ((0, 1, 64), (16,), (0, 64)):
                        (m,) = subset([t], {(part, "Q", n) for n in ns})
                        assert m["name"] == t["name"] and sum(
                            p["count"] for p in m["protocols"]
                        ) == 200 * len(ns)
                        expected = [r for r in self.generated(t) if r["fixed"] in ns]
                        assert self.generated(m) == expected
                        verify_order(m, expected, suite, self.cohort)

    def test_interval(self):
        for part in ("defect", "reading"):
            job = paired(3, "C", part, "main", self.table)
            seq = self.generated(job)
            for n in FIXED:
                val = [x for x in seq if x["fixed"] == n and not x["warm"]]
                for scope, rows in group_filter(val, part, n):
                    tables = defaultdict(list)
                    pair_time(
                        dict(task=part, scale="7B", suite="main", fixed=n, arm="C", scope=scope),
                        rows,
                        self.refs,
                        tables,
                    )
                    res = tables["fixed" if n else "natural"][0]
                    assert (
                        res["ttft_ratio"] == 0.75
                        and res["e2e_ratio"] == 0.75
                        and res["peak_ratio"] == 0.75
                    )
                    assert res["ttft_reverse"] == res["ttft_forward"] == 0.75
                    if not n:
                        assert res["ttft_low"] == res["ttft_high"] == 0.75
                    else:
                        assert res["ids"] == 1

    def test_flags(self):
        # Eligibility depends only on the prespecified hardware readings.
        cfg = verify_config(idrun("iso7"))
        t, p = next(iter(tasks(idrun("iso7"))))
        a = list(raw_rows(p))
        m = load(p.with_name(t["name"] + ".done"))
        proc = next(
            load(f)
            for f in (idrun("iso7") / m["attempt"]).glob("[0-7].json")
            if load(f)["pid"] == m["pid"]
        )
        for r in a:
            for k in ("before", "after"):
                r[k]["reasons"] = 4 | 1024 | 512
        cnt = {k: 0 for k in (*THERMAL, "sw_power_cap")}
        m.update(counters_before=cnt, counters_after=dict(cnt, sw_power_cap=125))
        job = dict(t, task="dev")

        def review():
            return health(a, m, "dev", "dev", "7B", job, proc)["status"]

        assert review() == "clean"
        for bit in (8, 32, 64, 128):
            a[0]["before"]["reasons"] = bit
            assert review() == "instant"
        m["counters_after"]["hw_thermal_slowdown"] = 1
        assert review() == "instant+counter"
        a[0]["before"]["reasons"] = 0
        assert review() == "counter"
        a[0]["before"]["pids"].append(-1)
        with self.assertRaises(AssertionError):
            review()

    def test_current_seal(self):
        check_seal()
        for model, n in (("7B", 14), ("3B", 4)):
            assert len(required(model, "main")) == n * 8
            assert len(required(model, "segments")) == n * 2


if __name__ == "__main__":
    unittest.main(verbosity=2)
