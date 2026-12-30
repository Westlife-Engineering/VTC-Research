"""Check support-, batch- and product-specific cutoffs, including ties."""
import unittest

from e002.inc_transitions import enrich
from e002.inc_link import refit, verify


def sample(offset=0):
    result = {}
    for b in range(2):
        for j in range(18):
            i = "id"+str(18*b+j+offset)
            result[i] = dict(batch=str(b), product=str(j), n=100*b+j, v=100*b+16,
                             V_binary_pred="Yes", N_binary_pred="No")
    return result


class Transitions(unittest.TestCase):
    def test_held_product_and_ties(self):
        rows = sample()
        keys = enrich(rows,{i:r["batch"] for i,r in rows.items()},None)
        self.assertEqual(len(keys),6)
        # 17 donors leave the second-largest score as the 10% cutoff.
        self.assertEqual(rows["id0"]["batch_t10"],16)
        self.assertEqual(rows["id0"]["batch_hit10"],0)
        self.assertEqual(rows["id17"]["batch_t10"],15)
        self.assertEqual(rows["id17"]["batch_hit10"],1)
        self.assertEqual(rows["id35"]["batch_t10"],115)
        self.assertEqual(rows["id17"]["batch_hit5"],0)
        self.assertEqual(rows["id17"]["batch_fp5"],1)

    def test_frozen_uses_external_observations_only(self):
        old = sample(offset=36)
        for z,t in zip(old.values(),refit(list(old.values()))):
            z.update(t)
        rows = sample()
        b = {i:r["batch"] for i,r in rows.items()}
        self.assertEqual(len(enrich(rows,b,old)),10)
        self.assertEqual(rows["id17"]["fixed_t10"],old["id53"]["t10"])
        with self.assertRaises(AssertionError):
            enrich(rows,b,rows)
        old["id53"]["t10"] += 1.
        with self.assertRaises(AssertionError):
            enrich(rows,b,old)

    def test_two_conventions_and_mixed_rejection(self):
        rows = list(sample().values())
        for i in (0,18):
            for z,v in zip(rows[i:i+18],refit(rows[i:i+18])):
                z.update(v)
        self.assertEqual(verify(rows),"batch")
        self.assertEqual(verify(rows),"pooled")
        rows[0]["fp10"] = 1-rows[0]["fp10"]
        with self.assertRaises(AssertionError):
            verify(rows)
