"""A10 synthetic checks with matched native controls and deliberately malformed rows."""
import json
import unittest

import numpy as np

from e002 import inc_carrier_stats as stats


def example():
    return dict(VV=8., VN=4., NV=3., NN=1., VT=2., NT=-1., TV=6., TN=-2.,
                TT=0., v=3., n=2.)


def fixture():
    """Three independent products. Each has three pairs sharing a camera."""
    ids = list("abcdefghi")
    base = {p: dict(product="ABC"[j//3], camera="C2", code="QS", bin="tiny")
            for j, p in enumerate(ids)}
    a8, rows = {}, []
    for s, suffix in zip(stats.SUPPORTS, ("", ".r2")):
        for ref in stats.REFERENCES:
            scale = (1 if s == "R1" else 2) * (2 if ref == "full" else 1)
            dense, short = {}, {}
            a8["full."+ref+suffix], a8["core12."+ref+suffix] = dense, short
            for j, pid in enumerate(ids):
                offset = j//3*3
                following = offset + (j+1) % 3
                previous = offset + (j-1) % 3
                native = dict(**base[pid], V_binary_pred="Yes", N_binary_pred="No")
                dense[pid] = dict(**native, v=8*scale+j, n=-scale-j)
                short[pid] = dict(**native, v=3*scale, n=-2*scale, coverage=.3)
                for mask in stats.MASKS:
                    start = previous if mask == "B" else j+(100 if mask == "N" else 0)
                    m = {k: val*scale for k, val in example().items()}
                    m.update(VV=8*scale+j, NN=-scale-j, TT=-scale-following)
                    m["n"] = (-2 if mask == "N" else -1)*scale
                    m["v"] = (3 if mask == "V" else 1)*scale
                    if mask == "B":
                        m["VN"] -= 2*scale
                    for mode in stats.MODES:
                        rows.append(dict(**base[pid], support=s, reference=ref,
                            mask=mask, mode=mode, pair_id=pid, batch="expand_1",
                            donor_id=ids[following], blind_id=ids[previous],
                            core=json.dumps(list(range(start, start+12))), coverage=".3",
                            m=str(m[mode]), valid="1", pred="Yes" if m[mode] > 0 else "No"))
    return rows, ids, ["expand_1"]*len(ids), a8


class CarrierTests(unittest.TestCase):
    def test_signs_common_carrier_and_seam(self):
        z = stats.decompose(example(), 6., 2.)
        self.assertEqual([z[k] for k in ("K_insert", "K_removed", "K", "O")], [3, 5, 4, 3])
        self.assertEqual([z[k] for k in ("K_on_T", "O_on_T")], [3, 8])
        self.assertEqual([z[k] for k in ("joint_VN", "joint_NT", "joint_net")], [2, 4, -2])
        self.assertEqual([z[k] for k in ("D", "D_S", "D_self", "A8_D")], [7, 1, 4, 3])
        self.assertEqual([z[k] for k in ("K_minus_D_S", "O", "D_S_minus_D_self")], [3, 3, -3])
        self.assertEqual(z["A8_C"], .5)

    def test_common_offset_and_normal_seam_cancel(self):
        scores = {}
        for ref in stats.REFERENCES:
            for mask in stats.MASKS:
                z = example()
                for key in z:
                    seam = len(key) == 2 and key[0] != key[1]
                    z[key] += (5+2*seam) if ref == "full" else 0
                scores[ref, mask] = z
        out = stats.effects(scores)
        x = out["delta", "V"]
        self.assertEqual((x["K_insert"], x["K_removed"], x["K"], x["O"]), (2, -2, 0, 0))
        self.assertEqual((x["C"], x["A8_C"], x["A8_D"]), (5, 0, 0))
        self.assertEqual((x["joint_VN"], x["joint_NT"], x["joint_net"]), (-4, -4, 0))
        self.assertFalse(any(out["delta", "V-B"].values()))

    def test_paired_products_and_invalids(self):
        keep = np.array([True, False, True, True, True])
        g = np.array([0, 0, 0, 1, 2])
        w = np.array([[1, 1, 1], [0, 2, 1], [2, 0, 1]])
        x = np.array([2., 100., 6., -1., 0.])
        summary, groups = stats.summarize(x, keep, g, w)
        np.testing.assert_equal(groups, [4, -1, 0])
        self.assertEqual((summary["value"], summary["positive"], summary["negative"]), (1.75, 1, 1))
        lo, hi = np.quantile([-2/3, 16/5], [.025, .975])
        np.testing.assert_allclose([summary["lo"], summary["hi"]], [lo, hi])
        z = stats.changes(np.array(["No", "Yes", "invalid", "Yes"]),
                          np.array(["Yes", "invalid", "Yes", "No"]))
        self.assertEqual([z[k] for k in ("yes_before", "yes_after", "No_to_Yes", "Yes_to_No",
                                         "invalid_to_Yes", "Yes_to_invalid")], [2, 2, 1, 1, 1, 1])

    def test_end_to_end_arrays(self):
        rows, ids, labels, a8 = fixture()
        data, layout = stats.parse(reversed(rows), ids, labels, a8)
        g = np.repeat(np.arange(3), 3)
        subsets = dict(all=g >= 0, test=np.arange(len(ids)) % 3 == 0)
        result = stats.estimate(data, layout, ids, list("ABC"), g, subsets,
                                stats.inc_stats.bootstrap(3, 100, 42))
        self.assertEqual(len(result["paired"]), 2*3*len(ids))
        self.assertEqual(len(result["main"]), 2*2*len(stats.MODES)*2*3)
        for row in result["effects"]:
            self.assertEqual(row["n"], 9 if row["stratum"] == "all" else 3)
            if (row["reference"], row["mask"], row["metric"]) == ("delta", "V-B", "K"):
                self.assertEqual(row["value"], 1 if row["support"] == "R1" else 2)
                self.assertEqual(row["positive"], 3)
        for row in result["main"]:
            self.assertEqual(row["yes"]+row["no"]+row["invalid"], row["n"])
        for row in result["flips"]:
            self.assertEqual(sum(v for k,v in row.items() if "_to_" in k), row["n"])

    def test_reject_missing_duplicate_foreign_or_mutated(self):
        rows, ids, labels, a8 = fixture()
        for bad in (rows[:-1], rows + [rows[0]]):
            with self.assertRaises(ValueError):
                stats.parse(bad, ids, labels, a8)
        for patch in (dict(m="nan"), dict(m="-7"), dict(donor_id="c"), dict(valid="0"),
                      dict(batch="expand_4"), dict(core="[1,1]"), dict(product="other")):
            with self.subTest(patch=patch), self.assertRaises(ValueError):
                stats.parse([dict(rows[0], **patch)] + rows[1:], ids, labels, a8)
        for mode in ("TT", "v", "n"):
            bad = [dict(z, m="1234") if z["mode"] == mode else z for z in rows]
            with self.subTest(mode=mode), self.assertRaisesRegex(ValueError, "A8 mismatch"):
                stats.parse(bad, ids, labels, a8)
        bad = [dict(z, core=json.dumps(list(range(12)))) if z["mask"] == "B" else z for z in rows]
        with self.assertRaisesRegex(ValueError, "blind core"):
            stats.parse(bad, ids, labels, a8)


if __name__ == "__main__":
    unittest.main()
