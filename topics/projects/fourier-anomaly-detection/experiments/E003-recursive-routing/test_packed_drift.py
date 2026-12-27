"""Synthetic joins and an in-memory cross-check against the paired scorer."""
from io import StringIO
import json
import unittest
from unittest.mock import patch

import paired as p
import packed_drift as d


def fake():
    ids = {}
    streams = {tag: [] for tag in (*d.BASE, "packed")}
    for product in ("a", "b"):
        rows = [("n"+str(i), "calibration", 0, False, min(i, 18), min(i, 18)+1) for i in range(20)]
        rows.extend([("x", "A", 1, product == "a", 18, 19),
                     ("y", "A", 1, product == "a", 19, 20),
                     ("z", "A", 1, False, 18, 20),
                     ("q", "A", 1, False, 19, 19),
                     ("m", "A", 0, False, 20, 18),
                     ("j", "A", 0, False, 18, 20)])
        for tag, role, label, tiny, old, new in rows:
            sid = product + tag
            ids[sid] = dict(id=sid, role=role, dataset="ds", product=product, label=label, tiny=tiny,
                            group_id=sid, target=[[0], [1]] if label else None, sha256="1"*64)
            for source, ref in d.BASE.items():
                for packed, score in enumerate((old, new)):
                    full = ref == d.FULL
                    arm = "packed__"+ref if packed else ref
                    first = int(packed and tag in ("x", "y"))
                    high = bool(packed and tag == "x")
                    selected = [] if full else list(range(first, first+192))
                    r = dict(arm=arm, id=sid, role=role, sha256="1"*64, text_rows=37, n=576, grid=[24,24],
                             visual_hash=("2" if packed else "3")*64, ids_hash="4"*64, mask_hash="5"*64,
                             position_hash_full="6"*64, position_hash="6"*64 if full else str(7+first)*64,
                             selected=selected, k=576 if full else 192, score=float(score), yes=-1.,
                             no=-1.-score, hit=int(full or not first) if label else None,
                             defect=1 if label else None, branch="single", action=ref)
                    if ref == d.ROUTE:
                        r.update(branch="H" if high else "L", signals=dict(cut=10., pool=10. if high else 9.),
                                 action="X_OO_8_FO" if high else "X_RO_2_FO")
                    if ref == d.AG:
                        r.update(action="ag", r=.5, original_r=.5)
                    if packed:
                        r.update(active_sha=r["visual_hash"] if full else "9"*64)
                    streams["packed" if packed else source].append(r)
    return ids, streams


def scored(ids, streams):
    # Exercise the actual S138 selection/coverage and fixed-parent conventions.
    design = dict(arms=[v for pair in reversed(d.PAIRS) for v in pair], pairs=d.PAIRS)
    with patch.object(p, "records", return_value=(r for src in streams.values() for r in src)):
        values, _, _ = p.predictions(ids, design, [], False)
    return p.quality(ids, values, design, StringIO())


class TestDrift(unittest.TestCase):
    def test_protocol(self):
        c = d.config()
        self.assertEqual(c["parents"], ["R01", "R03", "R94", "R138", "S138"])
        self.assertEqual(c, json.loads(json.dumps(c)))

    def test_paired(self):
        ids, streams = fake()
        summary, details = scored(ids, streams)
        values = d.collect(ids, streams)
        result = d.analyze(ids, values, summary, details)
        json.dumps(result, allow_nan=False)
        for r in result["cuts"]:
            self.assertEqual((r["ref_cut"], r["cut"], r["ref_tied"], r["above"]), (18., 19., 2, 0))
        get = lambda group: d._one(result["drift"], reference=d.ROUTE, role="A", product="ALL", group=group)
        all_rows = get("all")
        self.assertEqual((all_rows["images"], all_rows["visual_changed"], all_rows["low_to_high"],
                          all_rows["set_changed"], all_rows["displaced"]), (12, 12, 2, 4, 4))
        self.assertEqual(get("same_branch_changed_set")["images"], 2)
        self.assertEqual(get("changed_branch")["images"], 2)
        self.assertEqual(get("same_branch")["images"], 10)
        self.assertEqual(get("changed_set")["mean_displaced"], 1.)
        full = d._one(result["drift"], reference=d.FULL, role="A", product="ALL", group="all")
        self.assertEqual((full["position_changed"], full["score_changed"], full["max_displaced"]), (0, 10, 0))
        self.assertEqual((full["score_sum_abs"], full["fixed_flips"], full["own_flips"]), (16., 8, 8))
        lookup = lambda prod, size: d._one(result["alarms"], reference=d.FULL, product=prod, group="all", size=size)
        x = lookup("a", "tiny")
        self.assertEqual((x["ref_alarm"], x["fixed_alarm"], x["cut_only_alarm"], x["own_alarm"]), (1, 2, 0, 1))
        self.assertEqual((x["fixed_canceled"], x["fixed_pp"], x["own_pp"]), (1, 50., 0.))
        z = lookup("a", "other")
        self.assertEqual((z["own_rescued"], z["own_lost"], z["cut_after_score"]), (1, 1, 1))
        self.assertIsNone(lookup("b", "tiny")["own_pp"])
        # Tamper with fixed parent results while preserving both independent points.
        summary["pairs"][0]["fixed_threshold"]["fpr"]["point"] = 99.
        with self.assertRaises(ValueError):
            d.analyze(ids, values, summary, details)

    def test_normal_strict(self):
        rows = [d.Change("normal", None, None, (True, False, True, False)),
                d.Change("normal", None, None, (True, True, False, False)),
                d.Change("normal", None, None, (False, False, False, True))]
        r = d.alarms(rows, "normal")
        self.assertEqual((r["own_rescued"], r["own_lost"]), (2, 1))
        self.assertAlmostEqual(r["own_pp"], -100/3)
        self.assertEqual(r["interaction"], 1)
        self.assertEqual(r["cut_after_score"], 2)

    def test_evidence(self):
        for key, value in (("sha256", "a"*64), ("role", "A"), ("score", float("nan")),
                           ("action", "bad"), ("position_hash", "a"*64), ("k", 576),
                           ("selected", [0]*192), ("visual_hash", "a"*64),
                           ("mask_hash", "a"*64), ("signals", dict(pool=10, cut=10))):
            with self.subTest(key=key):
                ids, streams = fake()
                streams["R94"][0][key] = value
                with self.assertRaises(ValueError):
                    d.collect(ids, streams)
        ids, streams = fake()
        r = streams["packed"].pop()
        with self.assertRaises(ValueError):
            d.collect(ids, streams)
        streams["packed"].extend([r, r])
        with self.assertRaises(ValueError):
            d.collect(ids, streams)


if __name__ == "__main__":
    unittest.main()
