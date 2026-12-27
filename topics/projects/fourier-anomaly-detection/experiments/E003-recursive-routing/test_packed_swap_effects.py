"""D144j synthetic tests. No run tree, image inputs or model imports."""
from copy import deepcopy
import json
import unittest

import numpy as np

import packed_swap_effects as s


# Eight raw scores in protocol order OO,OP,PO,PP,OC1,OU1,OC2,OU2.
POS = (0., 3., -1., 1., -5., -3., 2., 6.)       # S-F = +1
NEG = (0., 1., 5., 4., 0., 2., 2., -3.)          # S-F = -3
SAME = (0., 0., 2., 2., 0., 0., 0., 0.)          # no selection change, S-F = -2
BASE = s.BASE["R"]


def item(sid, scores=POS, *, m=1, size="tiny", group=None, prod="p", ds="X"):
    r = dict(id=sid, role="A", dataset=ds, product=prod, group_id=group or sid,
             sha256=sid*64, label=int(size != "normal"), tiny=size == "tiny")
    return r, m, scores


def fixture(*items):
    samples, records, index, products = [], [], dict(trigger=True, rows={}), {}
    for r, m, scores in items:
        sid = r["id"]
        samples.append(r)
        products.setdefault((r["dataset"], r["product"]), []).append((r, scores))
        src = index["rows"][sid] = dict(sha256=r["sha256"], arms={})
        o = list(range(192))
        packed = o[m:]+list(range(192, 192+m))
        masks = [o, packed, o, packed]
        for start in (384, 576-m):
            add = list(range(start, start+m))
            masks.extend([o[m:]+add, o[:192-m]+add])
        for code, base in s.BASE.items():
            src["arms"][base] = dict(O=dict(score=scores[0], selected=o),
                                     P=dict(score=scores[3], selected=packed))
            for cond, sel, val in zip(s.CONDITIONS, masks, scores, strict=True):
                records.append(dict(id=sid, role="A", sha256=r["sha256"], base=base, k=192,
                                    m=m, selected=sel, score=val, condition=cond, arm=f"w144_{code}_{cond}"))
    details = dict(products=[])
    for (ds, prod), part in products.items():
        row = dict(dataset=ds, product=prod, quality=[], thresholds={}, pairs=[])
        for b in s.BASE.values():
            t = 0. if b == BASE else 1.
            row["thresholds"][b] = dict(point=t)
            numer, denom, fixed = {}, {}, {}
            for metric in ("tiny_recall", "recall", "fpr"):
                vals = [v for q, v in part if dict(tiny_recall=q["tiny"], recall=q["label"],
                                                    fpr=not q["label"])[metric]]
                denom[metric] = n = len(vals)
                numer[metric] = sum(v[0] > t for v in vals)
                fixed[metric] = dict(point=100*sum((v[3] > t)-(v[0] > t) for v in vals)/n if n else None)
            row["quality"].append(dict(arm=b, numerator=numer, denominator=denom))
            row["pairs"].append(dict(candidate="packed__"+b, reference=b, fixed_threshold=fixed))
        details["products"].append(row)
    return samples, records, index, details


def one(out, table="effects", group="all", base=BASE, **match):
    selected, = [r for r in out[table] if r["group"] == group and r["base"] == base
                 and all(r[k] == v for k, v in match.items())]
    return selected


class PackedSwapTest(unittest.TestCase):
    def test_distance_edges_seeds_and_fixed_alarms(self):
        out = s.analyze(*fixture(item("a", m=4), item("b", m=4, size="normal")))
        json.dumps(out, allow_nan=False)
        for metric, answer in {"S": 2.5, "F": 1.5, "S-F": 1., "S_O": 3., "S_P": 2., "F_O": 1.,
                              "F_P": 2., "C-N": .5, "C1-N": 2., "C2-N": -1., "U-C": 1.,
                              "U1-C1": -2., "U2-C2": 4., "total": 1.}.items():
            r = one(out, measure=metric)
            self.assertEqual((r["point"], r["lo"], r["hi"], r["valid"]), (answer, answer, answer, 2000))
            self.assertEqual((r["n"], r["mean_m"], r["changed_pct"]), (2, 4., 100.))
        for metric in ("tiny_recall", "recall", "fpr"):
            r = one(out, "alarms", condition="PP", metric=metric)
            self.assertEqual((r["ref_alarm"], r["alarm"], r["alarm_pp"], r["lo"]), (0, 1, 100., 100.))
            self.assertEqual((r["rescued"], r["lost"]), (0, 1) if metric == "fpr" else (1, 0))
            tied = one(out, "alarms", base=s.BASE["A"], condition="PP", metric=metric)
            self.assertEqual(tied["alarm"], 0)

    def test_resample_groups_and_sparse_selection_independent_reference(self):
        data = fixture(item("c", SAME, group="g2", m=0), item("b", NEG, group="g1"),
                       item("a", POS, group="g1"))
        out = s.analyze(*data)
        # Two physical groups, [1,-3] and [-2]. Both members of the first
        # group receive exactly the same multiplicity. A-only RNG stream.
        rng = np.random.default_rng(np.random.SeedSequence(42).spawn(2)[0])
        draws = rng.integers(2, size=(2000, 2))
        first = (draws == 0).sum(axis=1)
        direct = (-2*first-2*(2-first))/(2*first+2-first)
        r = one(out, measure="S-F")
        self.assertEqual((r["groups"], r["point"]), (2, -4/3))
        np.testing.assert_allclose([r["lo"], r["hi"]], np.percentile(direct, [2.5, 97.5]))
        c = one(out, group="changed", measure="S-F")
        self.assertEqual((c["n"], c["valid"], c["lo"], c["hi"]), (2, int(sum(first > 0)), -1., -1.))
        a = one(out, "alarms", group="changed", condition="PP", metric="tiny_recall")
        self.assertEqual(a["valid"], c["valid"])
        empty = one(out, "alarms", condition="OU1", metric="fpr")
        self.assertEqual((empty["n"], empty["alarm_pp"], empty["valid"]), (0, None, 0))
        self.assertEqual(out, s.analyze(data[0][::-1], reversed(data[1]), *data[2:]))

    def test_omission_full_and_empty_swaps(self):
        full = (2., -1., 1., 0., -2., -2., -2., -2.)
        out = s.analyze(*fixture(item("a"), item("b", NEG, prod="q"),
                                 item("c", full, ds="Y", m=192, size="normal"),
                                 item("d", SAME, ds="Z", m=0)))
        r = one(out, "leave_one", dataset="X", omitted="q")
        self.assertEqual((r["S-F"], r["S-F_reversed"], r["removed"]), (1., 1, 1))
        self.assertEqual(one(out, dataset="Y", measure="U-C")["swapped_pct"], 100.)
        f = one(out, "alarms", dataset="Y", metric="fpr", condition="PP")
        self.assertEqual((f["alarm_pp"], f["rescued"], f["lost"]), (-100., 1, 0))
        e = one(out, dataset="Z", group="changed", measure="C-N")
        self.assertEqual((e["point"], e["changed_pct"], e["valid"]), (None, None, 0))
        self.assertEqual(one(out, dataset="Z", measure="S-F")["point"], -2.)

    def test_reject_misalignment(self):
        source = fixture(item("f"))
        for j, change in [(0, dict(score=-1.)), (0, dict(k=191)), (0, dict(m=0)),
                          (1, dict(selected=list(range(192)))), (2, dict(score=float("inf"))),
                          (3, dict(condition="OO")), (4, dict(selected=list(range(1, 193)))),
                          (5, dict(selected=list(range(191))+[440])), (6, dict(role="calibration")),
                          (7, dict(sha256="other")), (8, dict(base=BASE))]:
            data = deepcopy(source)
            data[1][j].update(change)
            with self.subTest(j=j, change=change), self.assertRaises(ValueError):
                s.analyze(*data)
        for rows in (source[1][:-1], source[1]+source[1][:1]):
            with self.assertRaises(ValueError):
                s.analyze(source[0], rows, *source[2:])
        data = fixture(item("f", SAME, m=0))
        data[1][4]["score"] = 1.
        with self.assertRaises(ValueError):
            s.analyze(*data)
        source[3]["products"][0]["pairs"][0]["fixed_threshold"]["recall"]["point"] = -100.
        with self.assertRaises(ValueError):
            s.analyze(*source)

    def test_config(self):
        cfg = s.config()
        self.assertEqual(cfg["parents"], ["D144i", "S138", "R144"])
        self.assertEqual((cfg["samples"], cfg["pred"]), (["A"], ["R144"]))
        self.assertEqual(len(s.ARMS), 16)


if __name__ == "__main__":
    unittest.main()
