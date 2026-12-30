"""Synthetic N2 checks. No discovery manifest, score file or image access."""
import unittest

from e002.inc_days import aggregate


def cohort():
    # C0 has four same-day crosses, all tied in m. C1 has one (a loss)
    # versus two wins and one tie on different dates. C2..4 have no overlap.
    for p in range(18):
        for c in range(5):
            for i in range(2):
                v = ("20240229120000", "20240229120500")[i]
                n = ("20240229110000", "20240229115000")[i]
                if c == 1 and i == 1:
                    v, n = "20240302120000", "20240301000000"
                if c > 1:
                    n = "20240301115000"
                pid = f"{p}/{c}/{i}"
                for s in ("R1", "R2"):
                    scores = dict(m=(1.,1.) if c != 1 else ((0.,1.), (1.,-1.))[i])
                    if s == "R1":
                        scores["ad"] = (2.,1.)
                    yield dict(product=str(p), camera=str(c), batch=i, support=s, pair_id=pid,
                               view_v=f"{pid}/v_{v}.jpg", view_n=f"{pid}/n_{n}.jpg", scores=scores)


def pick(rows, **filters):
    result, = [r for r in rows if all(r[k] == v for k, v in filters.items())]
    return result


class Days(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tables = aggregate(list(reversed(list(cohort()))))

    def test_camera_weight_and_paired_reference(self):
        self.assertEqual(len(self.tables), 6)
        self.assertTrue(all(k.startswith("days-") and rows for k, rows in self.tables.items()))
        main = self.tables["days-main"]
        z = pick(main, signal="m", scope="same", support="R2")
        self.assertEqual((z["products"], z["cameras"], z["crosses"], z["v"], z["n"]),
                         (18, 36, 90, 54, 54))
        self.assertEqual(z["value"], .25)
        self.assertEqual(z["base"], (.5 + 2.5/4)/2)
        self.assertEqual(z["all_crosses"], 144)
        self.assertEqual(z["delta"], -2.5/8)
        self.assertEqual((z["lo"], z["hi"], z["valid_draws"]), (z["delta"], z["delta"], 4000))
        self.assertEqual(pick(main, support="R1", signal="ad", scope="same")["value"], 1.)
        self.assertFalse(any(r["signal"] == "ad" and r["support"] == "R2" for r in main))
        self.assertIsNone(pick(main, support="R1", signal="m", scope="unparsed")["value"])

    def test_counts_and_order(self):
        cov = self.tables["days-coverage"]
        self.assertEqual(len(cov), 90)
        a = pick(cov, product="0", camera="0")
        self.assertEqual((a["same"], a["different"], a["m60"], a["m10"]), (4,0,3,1))
        self.assertEqual((a["gap_s"], a["order"], a["time_auc"]), (600, "V_later", 1.))
        b = pick(cov, product="0", camera="1")
        self.assertEqual((b["same"], b["different"], b["time_auc"], b["same_time_auc"]), (1,3,.75,1.))
        self.assertEqual((b["order"], b["same_order"]), ("mixed_or_tied", "V_later"))
        c = pick(cov, product="0", camera="2")
        self.assertIsNone(c["same_order"])
        self.assertEqual(c["time_auc"], 0.)
        t = pick(self.tables["days-time"], product="all")
        self.assertEqual((t["V_later"], t["V_earlier"], t["same_V_later"]), (18,54,36))
        self.assertEqual(t["same_cameras_valid"], 36)
        self.assertAlmostEqual(t["time_auc"], 1.75/5)
        self.assertAlmostEqual(t["separation"], 4.75/5)
        cal = pick(self.tables["days-calendar"], product="0", camera="1", date="2024-02-29")
        self.assertEqual((cal["v"], cal["n"], cal["crosses"]), (1,1,1))

    def test_missing_dates_midnight_and_timestamp_tie(self):
        cases = list(cohort())
        for z in cases:
            z["view_v"] = "bad_20230229120000.jpg"
            z["view_n"] = "bad_20240101246000.jpg"
            if z["product"] == "0" and z["camera"] == "0":
                z["view_v"] = "x_20240301000500.jpg"
                z["view_n"] = ("n_20240229235500.jpg", "n_20240301000500.jpg")[z["batch"]]
        tables = aggregate(cases)
        t = pick(tables["days-time"], product="all")
        self.assertEqual((t["unparsed"], t["m10"], t["same"], t["different"]), (356,4,2,2))
        self.assertEqual((t["time_auc"], t["same_time_auc"]), (.75,.5))
        self.assertEqual((t["bad_v"], t["bad_n"], t["each_day_separate"]), (178,178,0))
        z = pick(tables["days-main"], signal="m", scope="same", support="R1")
        self.assertEqual(z["products"], 1)
        self.assertIsNone(z["lo"])
        self.assertTrue(0 < z["valid_draws"] < 4000)
        self.assertEqual(pick(tables["days-calendar"], product="1", camera="0", date="unparsed")["v"], 2)

    def test_refuse_bad_inputs(self):
        cases = list(cohort())
        for altered in (cases[:-1], cases + [cases[0]], [dict(cases[0], view_v="other")] + cases[1:],
                        [dict(cases[0], scores={"m":(0.,0.)})] + cases[1:],
                        [dict(cases[0], scores={"m":(float("nan"),0.), "ad":(0.,0.)})] + cases[1:]):
            with self.assertRaises(ValueError):
                aggregate(altered)

    def test_unequal_number_of_cameras_per_product(self):
        cases = list(cohort())
        for z in cases:
            if int(z["product"]) >= 9 and z["camera"] == "1":
                z["view_n"] = "n_20240305000000.jpg"
        tables = aggregate(cases)
        main = pick(tables["days-main"], signal="m", support="R1", scope="same")
        self.assertEqual((main["products"], main["cameras"]), (18,27))
        self.assertAlmostEqual(main["delta"], -.625 * 9/27)
        self.assertLess(main["lo"], main["delta"])
        self.assertGreater(main["hi"], main["delta"])
        self.assertEqual(main["valid_draws"], 4000)
        self.assertEqual(pick(tables["days-product"], product="9", signal="m",
                              support="R1", scope="same")["delta"], 0.)

    def test_opposite_directions_on_two_shared_days(self):
        cases = list(cohort())
        for z in cases:
            if z["batch"] == 1 and z["camera"] == "0":
                z.update(view_v="v_20240301110000.jpg", view_n="n_20240301120000.jpg")
        rows = aggregate(cases)["days-coverage"]
        row = pick(rows, product="0", camera="0")
        self.assertEqual(row["same_order"], "mixed_or_tied")
        self.assertEqual((row["shared_days"], row["separated_days"], row["same_time_auc"]), (2,2,.5))

    def test_variable_number_of_queries_per_camera(self):
        sizes = [4, 8, 9, 12, 17]
        cases = []
        for row in cohort():
            if row["batch"] != 0:
                continue
            c = int(row["camera"])
            for i in range(sizes[c]):
                pid = f"{row['pair_id']}/{i}"
                cases.append(dict(row, pair_id=pid,
                                  view_v=f"{pid}/v_20240229112000.jpg",
                                  view_n=f"{pid}/n_20240229111000.jpg",
                                  scores={"m": (float(c == 0), .5)}))
        z = pick(aggregate(cases)["days-main"], signal="m", support="R2", scope="same")
        self.assertEqual(z["crosses"], 18 * sum(n*n for n in sizes))
        self.assertEqual((z["v"], z["n"]), (900, 900))
        self.assertAlmostEqual(z["value"], .2)
        self.assertEqual((z["delta"], z["lo"], z["hi"]), (0., 0., 0.))
