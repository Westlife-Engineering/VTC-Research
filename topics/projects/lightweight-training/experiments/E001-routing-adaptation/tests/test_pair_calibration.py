import unittest

import numpy as np

from lt import pair_calibration as pc


def record(group, view, state, a, b):
    return dict(group_id=group, view_id=view, visibility=state,
                tiny=state == "visible", truth="Yes" if state == "visible" else "No",
                original_margin=a, reverse_margin=b, mean_margin=(a+b)/2)


def synthetic(adapter, offset):
    dev = []
    for i, states in enumerate((("visible", "invisible"), ("invisible", "visible"),
                                ("normal", "normal"), ("normal", "normal"))):
        for j, state in enumerate(states):
            score = dict(visible=1., invisible=-1., normal=-2.)[state]
            dev.append(record(str(i), f"{i}/{j}", state, score+offset, score+offset))
    cal = [record(f"c{i}", f"cv{i}", "normal", i/480-1+offset, i/480-1+offset) for i in range(480)]
    thresholds = list(pc.cs.threshold_table(dev, cal, 0, 0))
    obs = {}
    for target in pc.TARGETS:
        cuts = np.array([x["threshold"] for x in thresholds if x["target"] == target])
        m = np.array([[r[k+"_margin"] for k in pc.cs.ORDERS] for r in dev])
        for mode, s in (("ordered", slice(2)), ("mean", slice(2, 3))):
            for key, value in pc.outcomes(dev, m[:, s], cuts[s]).items():
                obs[(mode, target, *key)] = value
    return obs, dict(adapter=adapter, route="wide"), thresholds, dev, cal


class PairCalibrationTest(unittest.TestCase):
    def test_translation(self):
        arms = [synthetic("p1_task", -2), synthetic("p2_binary_task", 0)]
        tables = pc.comparisons(arms, "p1_task", 24, 42)
        pairs = [v for v in tables["paired"] if v["family"] == "weight" and v["subset"] == "change"
                 and v["metric"] == "both_images_two_orders"]
        self.assertEqual([r["delta"] for r in pairs], [1., 0., 0.])
        self.assertEqual((pairs[1]["gap_lo"], pairs[1]["gap_hi"]), (-1., -1.))
        self.assertEqual((pairs[1]["joint_lo"], pairs[1]["joint_hi"]), (0., 0.))
        normals = next(v for v in tables["arm"] if v["subset"] == "normal")
        self.assertEqual((normals["n"], normals["groups"]), (4, 2))

    def test_ties_strict_and_mean_not_two_orders(self):
        _, _, _, dev, cal = synthetic("m512", 0)
        for r in cal:
            r["reverse_margin"] = 0.
        table = {(r["mode"], r["target"]): r for r in pc.cs.threshold_table(dev, cal, 0, 0)}
        self.assertEqual(table["original", "5%"]["threshold"], 455/480-1)
        self.assertEqual(table["original", "10%"]["threshold"], 431/480-1)
        self.assertEqual(table["reverse", "5%"]["cal_alarms"], 0)
        m = np.array([[r[k+"_margin"] for k in pc.cs.ORDERS[:2]] for r in dev])
        m[0] = [1., 0.]
        m[2] = [1., -1.]
        obs = pc.outcomes(dev, m, np.zeros(2))
        mean = pc.outcomes(dev, m.mean(1, keepdims=True), np.zeros(1))
        self.assertEqual(obs["change", "both_images_two_orders"][1].tolist(), [0., 0.])
        self.assertEqual(obs["change", "ranked_but_failed"][1].tolist(), [1., 0.])
        self.assertEqual(mean["change", "both_images_mean"][1].tolist(), [1., 1.])

    def test_joint_resampling_shared_between_arms(self):
        arms = [synthetic("p1_task", 0), synthetic("p2_panel_task", 0)]
        for _, _, _, dev, _ in arms:
            for r in dev:
                if r["visibility"] == "invisible":
                    r.update(original_margin=-.05, reverse_margin=-.05, mean_margin=-.05)
        key = "ordered", "5%", "change", "both_images_two_orders"
        draws = pc.joint_draws(arms, 128, 42)[key]
        self.assertGreater(np.std(draws[:, 0]), 0)
        np.testing.assert_array_equal(draws[:, 0], draws[:, 1])
        np.testing.assert_array_equal(draws, pc.joint_draws(arms, 128, 42)[key])

    def test_protocol(self):
        root = pc.Path("/home/test/manifests")
        c = dict(panels=["pair_dev"], manifests={str(root / "pair_dev.jsonl"): pc.PAIR_SHA},
                 fields=["vis"], adapter="m512", routes=["wide"], slots=[0], k=64, ref_k=[16],
                 side=448, seed=42, model_revision=pc.REVISION, dataset_revision=pc.REAL,
                 start=0, stop=None, stride=1, pair_mode="eval", pair_orders="both")
        self.assertEqual(pc.check_config(c, root), "m512/wide")
        for change in (dict(k=32), dict(ref_k=[8]), dict(pair_orders="first"),
                       dict(model_revision="x"), dict(panels=["unknown"])):
            with self.assertRaises(ValueError):
                pc.check_config(dict(c, **change), root)

    def test_drift_rejected(self):
        arm = synthetic("p2_binary_task", 0)
        dev, cal = arm[3:]
        cal[0]["group_id"] = dev[0]["group_id"]
        with self.assertRaisesRegex(ValueError, "independent"):
            list(pc.cs.threshold_table(dev, cal, 0, 0))
        dev[1]["group_id"] = "wrong"
        with self.assertRaisesRegex(ValueError, "identity"):
            pc.outcomes(dev, np.zeros((8, 2)), np.zeros(2))
        with self.assertRaisesRegex(ValueError, "unweighted"):
            list(pc.contrasts(["m512", "p2_binary_task"], "m512"))


if __name__ == "__main__":
    unittest.main()
