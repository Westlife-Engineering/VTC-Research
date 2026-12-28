import copy
import unittest

from lt.tune_order import CASES, confirm, unadapted


class OrderCheck(unittest.TestCase):
    def setUp(self):
        self.raw = {k:({"a":1} if k.endswith("repeat") else {"a":1, "b":2}) for k in CASES}
        self.sigs = {k:dict(init="a", weights_0="b", opt_0="c", scheduler_0="d",
                            weights_48=k.split("-")[0] if k != "V3-mixed" else k) for k in CASES}

    def test_match_and_different_learned_states(self):
        confirm(self.sigs, self.raw)

    def test_changed_prefix(self):
        self.sigs["V3-repeat"]["weights_48"] = "other"
        with self.assertRaisesRegex(ValueError, "prefix"):
            confirm(self.sigs, self.raw)

    def test_mixed_starts_together(self):
        self.sigs["V3-mixed"]["weights_0"] = "other"
        with self.assertRaisesRegex(ValueError, "initialization"):
            confirm(self.sigs, self.raw)

    def test_changed_inputs(self):
        self.raw["V3-mixed"]["a"] = 3
        with self.assertRaisesRegex(ValueError, "inputs"):
            confirm(self.sigs, self.raw)

    def test_static_layout(self):
        item = dict(qids=["a", "b", "c"], lengths=[1,2,3], supports=["ref"], slots=[
            dict(meta=dict(name="pool"), idx=list(range(16)), feature_sha256="a"*64),
            dict(meta=dict(name="quad"), idx=list(range(64)), feature_sha256="b"*64,
                 extra_sha256="c"*64, adapted_sha256="d"*64)])
        other = copy.deepcopy(item)
        other["slots"][1]["adapted_sha256"] = "e"*64
        self.assertEqual(unadapted(item), unadapted(other))
        other["slots"][1]["extra_sha256"] = "f"*64
        self.assertNotEqual(unadapted(item), unadapted(other))
        other["slots"][0]["idx"].pop()
        with self.assertRaisesRegex(ValueError, "layout"):
            unadapted(other)

