"""G41 CPU fixtures. No model, study or registered data needed."""
from collections import Counter
from copy import deepcopy
from types import SimpleNamespace
import unittest

import numpy as np

import band_partial as bp


def fixture(branch="L", *, dense=False, role="A", anomaly=False):
    item = dict(id="fixture", sha256="1"*64, dataset="synthetic", product="part", role=role,
                tiny=anomaly, label=int(anomaly), group_id="g")
    if anomaly:
        item["target"] = [[0, 3, 12], [2, 1, 3]]
    maps = np.full((4, 576), 2. if branch == "H" else 0., dtype=np.float32)
    pos = np.arange(3*613, dtype=np.int64).reshape(3, 1, 613)
    qpos = np.arange(13, 13+576)
    image = "2"*64
    signature = dict(grid=[24, 24], n=576, text_rows=37, visual_hash=image,
                     ids_hash="3"*64, mask_hash="4"*64, position_hash_full=bp.g.sha_array(pos))
    norm = dict(layers=(np.zeros((1, 4, 1)), np.ones((1, 4, 1))))
    stats = dict(no_mean=dict(mad=(np.array([0.]), np.array([1.]))))
    order = list(range(192) if dense else range(0, 576, 3))
    table = {image: dict(branch=branch, order=order, donor=image)}

    def prediction(arm, seq, score, **meta):
        selected = sorted(seq)
        live = np.ones(613, bool)
        live[qpos] = False
        live[qpos[selected]] = True
        hit = defect = coverage = None
        if anomaly:
            ids, areas = item["target"]
            kept = [i for i, j in enumerate(ids) if j in selected]
            hit, defect, coverage = len(kept), len(ids), sum(areas[i] for i in kept) / sum(areas)
        return dict(id=item["id"], role=role, sha256=item["sha256"], arm=arm, k=192,
                    selected=selected, order=seq, readout_arm=arm, yes=score, no=0., score=score,
                    position_hash=bp.g.sha_array(pos[:, :, live]), hit=hit, defect=defect, coverage=coverage,
                    **signature, **meta)

    gate = float(maps[0, 0]) / bp.g.old.MAD_TO_SD
    parent = prediction(bp.PARENT, order, 1., action="j12_joint" if branch == "H" else bp.bi.LOW,
                        gate_arm=bp.GATE, merger_sha=bp.g.sha_array(maps[0]), maps_sha=bp.g.sha_array(maps),
                        branch=branch, signals=dict(gate_value=gate), steps=192, x=None)
    alt, meta = bp.swap.select(bp.BIN, image, table, maps[0])
    row = prediction(bp.BIN, alt.tolist(), 1. if dense else 3., **meta)
    return item, parent, row, table, (maps, pos, qpos, signature), (norm, stats)


class Bands(unittest.TestCase):
    def test_four_corners_and_missing_gate_fields(self):
        for branch in ("L", "H"):
            for role in ("A", "calibration"):
                args = fixture(branch, role=role, anomaly=role=="A")
                item, parent, raw, _, cached, _ = args
                merged = bp.verify(*args)
                self.assertNotIn("signals", raw)
                self.assertNotIn("maps_sha", raw)
                children = list(bp.cross(parent, merged))
                metrics = bp.detail(parent, merged, children, cached[0][0])
                self.assertEqual(metrics["changed_set"], 1)
                self.assertEqual(metrics["bin_max_displaced"], 192)
                self.assertEqual(metrics["expected_displaced_x24"], 128*24)
                for r in children:
                    active = bp.SPECS[r["arm"]] == branch
                    expected = raw if active else parent
                    self.assertTrue(all(r[k] == expected[k] for k in bp.bi.SOURCE))
                    self.assertEqual(r["selection_source"], "R23" if active else "R19")
                    self.assertEqual(r["source_arm"], expected["arm"])
                    self.assertEqual(r["gate_source"], "R19")
                    self.assertEqual(metrics[r["arm"]+"_bin"], int(active))
                    self.assertEqual(bp.with_gate(raw, r), merged)
                    bp.one_side.parse(r, item, 192)

    def test_full_bands_reorder_but_never_replace(self):
        args = fixture("H", dense=True)
        parent = args[1]
        merged = bp.verify(*args)
        children = list(bp.cross(parent, merged))
        c = bp.detail(parent, merged, children, args[4][0][0])
        self.assertGreater(c["moved_slots"], 0)
        self.assertEqual(c["changed_order"], 1)
        self.assertEqual((c["shared"], c["full_bin_rows"]), (192, 192))
        for key in ("changed_set", "bin_max_displaced", "displaced", "score_changed", "position_changed"):
            self.assertEqual(c[key], 0)
        records = list(bp.bands({("ds", "p", "A", "H", "normal"): Counter(c)}))
        self.assertEqual(len(records), 8)
        self.assertEqual(sum(r["images"] for r in records), 1)
        self.assertEqual(sum(r["r41_bin_h_bin"] for r in records), 1)

    def test_untouched_branch_can_flip_only_on_recalibration(self):
        args = fixture("H")
        item, parent = args[:2]
        unchanged, active = list(bp.cross(parent, bp.verify(*args)))
        old = bp.one_side.parse(parent, item, 192)
        same = bp.one_side.parse(unchanged, item, 192)
        new = bp.one_side.parse(active, item, 192)
        threshold = bp.one_side.compare(item, same, old, 0., 1., "L")
        self.assertFalse(threshold["fixed_alarm_flip"])
        self.assertTrue(threshold["threshold_only_flip"] and threshold["lost"])
        changed = bp.one_side.compare(item, new, old, 1., 1., "H")
        self.assertTrue(changed["fixed_alarm_flip"] and changed["lost"])
        self.assertFalse(changed["threshold_effect"])

    def test_reject_drift(self):
        seed = fixture("L")
        for idx, field, bad in ((1, "signals", {"gate_value": 100.}), (1, "maps_sha", "bad"),
                                (2, "maps_sha", "bad"), (2, "id", "other"), (2, "branch", "H"),
                                (2, "position_hash", "bad"), (2, "mask_hash", "bad"), (2, "shared", -1),
                                (2, "source_visual", "bad"), (2, "score", 0.), (2, "steps", 192)):
            args = deepcopy(seed)
            args[idx][field] = bad
            with self.subTest(field=field), self.assertRaises(ValueError):
                bp.verify(*args)
        args = deepcopy(seed)
        args[2]["order"].reverse()
        with self.assertRaises(ValueError):
            bp.verify(*args)
        args = fixture(dense=True)
        args[2].update(score=2., yes=2.)
        with self.assertRaises(ValueError):
            bp.verify(*args)

    def test_owner_and_configuration(self):
        args = fixture()
        raw = args[2]
        bp.owner({bp.BIN: raw}, raw)
        payload = {k: raw[k] for k in ("score", "yes", "no", "position_hash")}
        index = SimpleNamespace(lookup=lambda *unused: ("A192", payload))
        with self.assertRaises(ValueError):
            bp.owner({bp.BIN: raw}, raw, index)
        raw["readout_arm"] = "@R01/A192"
        bp.owner({bp.BIN: raw}, raw, index)
        child = next(bp.cross(args[1], bp.verify(*args)))
        self.assertEqual((child["selection_source"], child["readout_source"]), ("R23", "R01"))
        cfg = bp.config()
        self.assertEqual(cfg["pred"], ["R19", "R23"])
        self.assertEqual(cfg["arms"], ["r41_bin_l", "r41_bin_h"])
        self.assertEqual(cfg["samples"], ["A", "calibration"])


if __name__ == "__main__":
    unittest.main()
