"""Audit an old ledger, the repaired ledger and a mismatched ledger."""
import unittest

from e002.inc_product_audit import corrected
from e002.inc_mid_compare import length
from e002.inc_few_index import cycle, partition


class ProductTest(unittest.TestCase):
    def test_doubled(self):
        rows = [dict(arm="a",product="G",pair_id=i,v=str(i),n="1",C=(1+i)/2,D=i-1)
                for i in (2,4)]
        overall = [dict(arm="a",n=2,mean_C=2.,mean_D=2.)]
        products = [dict(overall[0],product="G",mean_C=4.)]
        code,new = corrected(products,rows,overall)
        self.assertEqual(code,"sum-to-mean")
        self.assertEqual(new[0]["mean_C"],2.)
        self.assertEqual(corrected(new,rows,overall)[0],"checked")
        self.assertEqual(products[0]["mean_C"],4.)
        products[0]["mean_C"] = 3.
        with self.assertRaises(AssertionError):
            corrected(products,rows,overall)
        rows[0]["C"] = 99
        with self.assertRaises(AssertionError):
            corrected(new,rows,overall)

    def test_fixed_totals(self):
        self.assertEqual(length("q16.raw196"),268)
        self.assertEqual(length("late24.avg225"),249)

    def test_ordinal_controls(self):
        items={k:dict(product=str(k//20),resized_sha256=str(k),pair_id=k//2) for k in range(360)}
        f=cycle(items)
        self.assertEqual(set(f),set(f.values()))
        self.assertTrue(all(i//20!=j//20 for i,j in f.items()))
        self.assertEqual(partition(list(reversed(range(12))))["high"],[8,9,10,11])
        self.assertEqual(partition(list(reversed(range(12))))["low"],[0,1,2,3])
