"""D79 byte, row and scale invariance tests on CPU."""
import json
import unittest
import torch
import code_bank as cb


class TestCodeBank(unittest.TestCase):
    def test_contract(self):
        x=torch.randn((13,3584),generator=torch.Generator().manual_seed(42)).bfloat16()
        x[0].zero_()
        for m in cb.mc.MODES:
            first=cb.material(x,m,cb.sha_tensor(x))
            y=x*2
            other=cb.material(y,m,cb.sha_tensor(y))
            self.assertEqual(json.loads(json.dumps(first)),first)
            self.assertEqual(first["zero_rows"],1)
            self.assertEqual(first["packed_sha"],other["packed_sha"])
            self.assertEqual(first["decoded_sha"],other["decoded_sha"])
            self.assertNotEqual(first["raw_sha"],other["raw_sha"])
            self.assertEqual(first["bytes"],13*3584*cb.mc.bits(m)//8)

    def test_source(self):
        unit=torch.ones((2,3584),dtype=torch.bfloat16)
        with self.assertRaises(AssertionError):
            cb.material(unit,"raw8","wrong")
        with self.assertRaises(AssertionError):
            cb.material(unit.float(),"raw4",cb.sha_tensor(unit))


if __name__=="__main__":unittest.main()
