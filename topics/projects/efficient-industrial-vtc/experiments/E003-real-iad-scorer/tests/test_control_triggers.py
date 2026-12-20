import unittest

from analysis4096.triggers import decline, inspect, oscillation


class Triggers(unittest.TestCase):
    def test_degradation_floor_combined_and_each_step(self):
        self.assertTrue(decline([3,2,1],[.90,.8975,.89],[20,30,40])["trigger"])
        self.assertFalse(decline([3,2,1],[.90,.898,.88],[20,30,40])["trigger"])
        self.assertFalse(decline([3,2,1],[.90,.895,.891],[20,30,40])["trigger"])
        self.assertFalse(decline([3,2,2],[.90,.89,.88],[20,30,40])["trigger"])

    def test_extension_uses_only_validated_checkpoints(self):
        loss = [1/i for i in range(1,41)]
        scores = {**dict.fromkeys(range(1,21), .90), 30:.89,40:.88}
        self.assertTrue(inspect(loss, scores, [.1]*40)["expanded"])
        self.assertFalse(inspect(loss, scores, [.1]*40)["overfit_windows"][0]["trigger"])
        with self.assertRaises(ValueError):
            inspect(loss, scores|{21:.899}, [.1]*40)

    def test_loss_or_preclip_oscillation_and_missing_values(self):
        self.assertEqual(oscillation([1]*9 + [2]), [])
        self.assertTrue(oscillation([1,2]*5))
        self.assertFalse(oscillation([1,1.04]*5))
        self.assertTrue(inspect([.1]*20,dict.fromkeys(range(1,21),.9),[1,2]*10)["reduced_lr"])
        with self.assertRaises(ValueError):
            oscillation([float("nan")])
