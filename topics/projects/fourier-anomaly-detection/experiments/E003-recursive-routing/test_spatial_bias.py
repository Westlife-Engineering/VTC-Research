"""Synthetic CPU checks for D89. No manifests, predictions or fitted records."""
from collections import defaultdict
from copy import deepcopy
from hashlib import sha256
import unittest
from unittest.mock import patch

import numpy as np

import spatial_bias as sb


def bits(order):
    return sum(1 << i for i in order)


def sample(i, role, anomaly=False):
    item = dict(id=str(i), group_id="g"+str(i), role=role, dataset="demo", product="p",
                sha256=str(i), label=int(anomaly), tiny=anomaly)
    if anomaly:
        item["target"] = [[0, 575], [1, 3]]
    return item


BASE = list(range(192))
NEW = [575]+BASE[1:]
ARM = "r71_direction"


def reading(item, score, high, child=False):
    order = NEW if child and not high else BASE
    anomaly = item["label"] == 1
    r = dict(item, arm=ARM if child else sb.PARENT, order=order, selected=sorted(order), k=192,
             action="j12_joint" if high else "X_RO_2_FO", branch="H" if high else "L",
             maps_sha="maps", merger_sha="merger", gram_sha="gram", ids_hash="ids",
             visual_hash="v", mask_hash="m", position_hash_full="p", grid=[24, 24],
             n=576, text_rows=37, steps=192, signals={"gate_value": 2. if high else 0.},
             gate_arm="e17_p_no_mean", x=None, score=score, yes=score, no=0,
             position_hash="new" if order == NEW else "ref", hit=1 if anomaly else None,
             defect=2 if anomaly else None, coverage=(.75 if order == NEW else .25) if anomaly else None)
    if child:
        r["original_sha"] = sha256(np.array(BASE, np.int64).tobytes()).hexdigest()
        if not high:
            r.update(method="direction", diagnostic={"shared": 191})
    return r


def inputs():
    ids, old, new = {}, [], []
    for i in range(22):
        row = sample(i, "calibration" if i < 20 else "A", i == 20)
        high = i in (18, 19, 21)
        y = 4 if i == 19 else (3 if i in (18, 21) else 2)
        x = y if high else 3
        ids[row["id"]] = row
        old.append(reading(row, y, high))
        new.append(reading(row, x, high, True))
    return ids, old, new


def parse(ids, old, new):
    with patch.object(sb.p, "records", side_effect=[iter(old), iter(new)]):
        parent = sb.read("R19", [], ids, {}, lambda: None)
        obs = sb.read("R71", [], ids, parent, lambda: None)
    obs.update(parent)
    return obs


class SpatialBias(unittest.TestCase):
    def test_configuration(self):
        cfg = sb.config()
        self.assertEqual(len(cfg["pairs"]), 11)
        self.assertEqual(cfg["decision"], "records/D89.md")
        self.assertEqual(cfg["samples"], ["A", "calibration"])
        self.assertEqual(cfg["pred"], ["R19", "R27", "R71", "R74", "R79", "R46"])
        self.assertEqual(len(set(cfg["parents"])), len(cfg["parents"]))
        self.assertTrue(all([a, sb.PARENT] in cfg["pairs"] for a in sb.RUNS["R74"]))

    def test_order_only_and_delayed_exits(self):
        y, x = (0, 1, 2, 3, 4), (1, 0, 575, 2, 3)
        events = sb.trace(y, x, bits(y), bits(x))
        self.assertEqual(events, {"ref_div": (1, 0), "div": (1, 1),
                                  "ref_exit": (5, 4), "exit": (3, 575)})
        diff = dict(set_change=True, displaced=1, rescued=1, lost=0, fixed_rescued=1, fixed_lost=0)
        out = dict(sb.event_counts(events, diff, 1 << 575))
        self.assertEqual(out["div", "top2", 1]["lag_sum"], 2)
        self.assertEqual(out["exit", "bottom2", 3]["on_mask"], 1)
        self.assertEqual(out["ref_exit", "top2", 5]["immediate"], 0)
        swapped = y[::-1]
        events = sb.trace(y, swapped, bits(y), bits(swapped))
        self.assertEqual(set(events), {"div", "ref_div"})
        self.assertEqual(sb.trace(y, y, bits(y), bits(y)), {})
        grid = sb.indicators(y, swapped, bits(y), bits(y), 0, events)
        totals = dict(zip(sb.FIELDS, grid.sum(1)))
        self.assertEqual((totals["removed"], totals["ref_div_removed"], totals["exit"]), (0, 0, 0))

    def test_coordinate_oracle(self):
        rng = np.random.default_rng(89)
        for _ in range(8):
            y, x = (rng.choice(576, 192, replace=False).tolist() for _ in range(2))
            mask = set(rng.choice(576, 27, replace=False).tolist())
            events = sb.trace(y, x, bits(y), bits(x))
            grid = sb.indicators(y, x, bits(y), bits(x), bits(mask), events)
            for axis, name, size, values in sb.axes(grid):
                if axis == "row":
                    zone = {i for i in range(576) if i//24 == int(name)}
                elif axis == "column":
                    zone = {i for i in range(576) if i % 24 == int(name)}
                else:
                    zone = {"top2": set(range(48)), "bottom2": set(range(528, 576)),
                            "left2": {i for i in range(576) if i%24 < 2},
                            "right2": {i for i in range(576) if i%24 >= 22}}[name]
                self.assertEqual(size, len(zone))
                row = dict(zip(sb.FIELDS, values))
                left, right = set(y), set(x)
                self.assertEqual(row["ref_selected"], len(zone & left))
                self.assertEqual(row["selected"], len(zone & right))
                self.assertEqual(row["removed"], len(zone & (left-right)))
                self.assertEqual(row["added_hit"], len(zone & (right-left) & mask))
                self.assertEqual(row["first"], int(x[0] in zone))
                self.assertEqual(row["ref_first"], int(y[0] in zone))
                for key, (_, cell) in events.items():
                    self.assertEqual(row[key], int(cell in zone))
        self.assertEqual([sb.region(i) for i in (47, 48, 527, 528)],
                         ["top2", "middle", "middle", "bottom2"])

    def test_score_witness(self):
        ids, old, new = inputs()
        # The two highest scores of the twenty normal images are 3,4 in the
        # parent and 3,4 in the child. Use a 2,3 upper tail for the parent.
        old[19]["score"] = old[19]["yes"] = 2
        new[19]["score"] = new[19]["yes"] = 2
        obs = parse(ids, old, new)
        names = ("tiny_recall", "recall", "fpr")
        pair = dict(candidate=ARM, reference=sb.PARENT, dataset="demo",
                    transitions={k: dict(n=1, rescued=int(k == "fpr"), lost=0) for k in names},
                    fixed_threshold={k: dict(point=0 if k == "fpr" else 100) for k in names},
                    **{k: dict(point=-100 if k == "fpr" else 0) for k in names})
        summary = dict(pairs=[pair])
        product = dict(summary, dataset="demo", product="p", calibration=20,
                       thresholds={sb.PARENT: dict(point=2), ARM: dict(point=3)})
        tables = defaultdict(list)
        for name, row in sb.analyze(ids, obs, ARM, summary, {"products": [product]}, lambda: None):
            tables[name].append(row)
        self.assertEqual(tables["checks"], [6])
        self.assertEqual(tables["thresholds"][0]["H_same_score_flip"], 1)
        axes = {r["index"]: r for r in tables["axes"] if r["role"] == "A"
                and r["size"] == "tiny" and r["axis"] == "band"}
        self.assertEqual((axes["top2"]["removed_hit"], axes["bottom2"]["added_hit"]), (1, 1))
        self.assertEqual((axes["top2"]["cells"], axes["top2"]["available"]), (48, 0))
        self.assertEqual(axes["bottom2"]["div_added"], 1)
        flows = {(r["branch"], r["zone"]): r for r in tables["flows"]
                 if r["product"] == "ALL" and r["size"] == "all" and r["role"] == "A"}
        low, high = flows["L", "both"], flows["H", "all"]
        self.assertEqual((low["fixed_rescued"], low["rescued"], low["threshold_lost"]), (1, 0, 1))
        self.assertEqual((low["ref_coverage_sum"], low["coverage_sum"]), (.25, .75))
        self.assertEqual((high["same_score_flip"], high["rescued"], high["fixed_rescued"]), (1, 1, 0))

    def test_reject_source_or_alignment_drift(self):
        ids, old, new = inputs()
        for field, value in (("original_sha", "different"), ("method", "random"), ("order", BASE),
                             ("sha256", "other"), ("diagnostic", {"shared": 191+1})):
            bad = deepcopy(new)
            bad[0][field] = value
            with self.assertRaises(ValueError):
                parse(ids, old, bad)
        for bad in (new[:-1], new+[new[0]]):
            with self.assertRaises(ValueError):
                parse(ids, old, bad)
        for i, field in ((0, "gram_sha"), (19, "position_hash")):
            bad = deepcopy(new)
            bad[i][field] = "changed"
            obs = parse(ids, old, bad)
            with self.assertRaises(ValueError):
                sb.aggregate(ids, obs, ARM, {("demo/p", a): 2 for a in (ARM, sb.PARENT)}, lambda: None)


if __name__ == "__main__":
    unittest.main()
