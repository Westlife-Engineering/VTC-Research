"""Z7 training locks, split stability and leakage controls."""
import os
from pathlib import Path
import unittest

import torch

from lt import context_field as field
from lt.data import load_rows


class Field(unittest.TestCase):
    def test_halves_and_exclusion(self):
        sums={f"p{i:02}":torch.tensor([i*5.],dtype=torch.float64) for i in reversed(range(24))}
        omitted="p12"
        sums[omitted].fill_(float("nan"))
        even,odd=field.halves(sums,omitted)
        self.assertEqual((len(even),len(odd)),(12,11))
        self.assertFalse(set(even)&set(odd))
        self.assertEqual(set(even+odd),set(sums)-{omitted})
        t,a,b=field.combine(sums,omitted)
        self.assertEqual(t.item(),(sum(range(24))-12)/23)
        self.assertEqual(t.item(),((60*a+55*b)/115).item())
        self.assertNotEqual(t.item(),((a+b)/2).item())

    def test_equal_direction_and_shift(self):
        grid=torch.randn(256,8,generator=torch.Generator().manual_seed(811),dtype=torch.float64)
        for offset,fieldname in ((0,"same"),(136,"quadrant"),(68,"within")):
            s=field.similarity(grid,grid[torch.arange(256)^offset])
            self.assertAlmostEqual(s[fieldname],1.)
            self.assertEqual(s["passes"],offset==0)
        with self.assertRaises(ValueError):
            field.similarity(grid,grid*0)

    def test_strict_average(self):
        data=torch.randn(24,5,256,3,generator=torch.Generator().manual_seed(991),dtype=torch.float64)
        sums={str(i):x.sum(0) for i,x in enumerate(data)}
        out,report=field.aggregate(sums)
        self.assertEqual(len(report),96)
        for i in range(24):
            expected=data[torch.arange(24)!=i].mean((0,1)).float()
            self.assertTrue(torch.equal(out[str(i)],expected))
        with self.assertRaises(ValueError):
            field.unit(torch.zeros(1,2,dtype=torch.bfloat16))

    @unittest.skipUnless(os.environ.get("Z7_TRAIN_AUDIT")=="1","local locked train manifest")
    def test_originals(self):
        rows=load_rows(Path(os.environ["LT_ROOT"])/"manifests/tune_plus_1536.jsonl")
        first=field.support_rows(rows)
        self.assertEqual(field.wire_hash(first),field.SELECTED_SHA)
        self.assertEqual(len(set(r["support_view_ids"][0] for r in first)),120)
        self.assertEqual(len(set(r["support_group_ids"][0] for r in first)),24)
        for r in first:
            self.assertIs(r,next(x for x in rows if (r["category"],r["camera"])==(x["category"],x["camera"])))
        for bad in (rows[:384],rows[::-1],rows[:1]+rows[:-1],[dict(rows[0],support_role="bank")]+rows[1:]):
            with self.assertRaises(ValueError):
                field.support_rows(bad)


if __name__=="__main__":
    unittest.main()
